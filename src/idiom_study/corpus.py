"""UN corpus preparation (document-level splits, lexical idiom matching, review candidates)
and the JSONL and CSV helpers shared by the study."""
import csv
import hashlib
import itertools
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def write_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Matcher:
    """Return the lexicon labels whose multiword forms occur as whole-word runs in a byte string.

    Lexicon lines are `label` or `label<TAB>variant`. Matching uses an Aho-Corasick automaton
    when pyahocorasick is installed and falls back to an equivalent first-word scan.
    """

    def __init__(self, lexicon):
        forms = defaultdict(dict)
        for line in lexicon.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            label, _, variant = line.partition("\t")
            tokens = normalized(variant or label).encode().split()
            if len(tokens) >= 2:
                forms[tokens[0]][tuple(tokens)] = label
        if not forms:
            raise ValueError("No multiword expressions in the lexicon")
        self.forms = forms
        self.words = re.compile(rb"[a-z0-9]+")
        try:
            import ahocorasick
        except ImportError:
            self.index = None
        else:
            self.index = ahocorasick.Automaton()
            for variants in forms.values():
                for tokens, label in variants.items():
                    self.index.add_word(" " + b" ".join(tokens).decode() + " ", label)
            self.index.make_automaton()

    def __call__(self, text):
        words = self.words.findall(text.lower())
        if self.index is not None:
            sequence = " " + b" ".join(words).decode() + " "
            return sorted({label for _, label in self.index.iter(sequence)})
        matches = set()
        for index, word in enumerate(words):
            for tokens, label in self.forms.get(word, {}).items():
                if tuple(words[index:index + len(tokens)]) == tokens:
                    matches.add(label)
        return sorted(matches)


class Reservoir:
    """Seeded uniform sample of at most `capacity` rows from a stream (reservoir sampling)."""

    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.random = random.Random(seed)
        self.count = 0
        self.rows = []

    def add(self, row):
        self.count += 1
        if len(self.rows) < self.capacity:
            self.rows.append(row)
        else:
            index = self.random.randrange(self.count)
            if index < self.capacity:
                self.rows[index] = row


def quotas(years, capacity):
    """Split capacity across years in proportion to their counts.

    Largest remainders make the parts sum exactly to min(capacity, total).
    """
    total = sum(years.values())
    if not total:
        return {}
    capacity = min(total, capacity)
    result = {year: count * capacity // total for year, count in years.items()}
    ranked = sorted(years, key=lambda year: (-(years[year] * capacity % total), year))
    for year in ranked[:capacity - sum(result.values())]:
        result[year] += 1
    return result


def unpack(record):
    number, doc, year, en, fr, links, hits = record
    return dict(id=f"un:{number}", document=doc.decode(), year=int(year),
                en=en.decode().strip(), fr=fr.decode().strip(),
                links=links.decode().split(), hits=hits, source="un")


def prepare(args):
    """Split the UN corpus and write the study's sampled inputs.

    A seeded hash assigns whole documents to memory, dev, or test (80/10/10), and each split is
    sampled in proportion to its rows per year. One-to-one aligned test rows of five or more
    words feed the source review: lexicon hits become audit and candidate rows, and the rest are
    controls. Writes the split JSONL files, candidates.jsonl, source-review.csv, and corpus.json.
    """
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    paths = [args.corpus / f"UNv1.0.en-fr.{ext}" for ext in ("en", "fr", "ids")]
    matcher = Matcher(args.lexicon)

    @lru_cache(maxsize=200_000)
    def locate(doc):
        year = doc.split(b"/", 1)[0]
        if not re.fullmatch(rb"[0-9]{4}", year):
            raise ValueError(f"Invalid document path {doc!r}")
        digest = hashlib.blake2b(str(args.seed).encode() + b":" + doc, digest_size=8)
        bucket = int.from_bytes(digest.digest()) % 100
        return ("memory" if bucket < 80 else "dev" if bucket < 90 else "test"), year

    counts = {name: Counter() for name in ("memory", "dev", "test")}
    with paths[-1].open("rb") as metadata:
        for line in metadata:
            split, year = locate(line.split(b" ", 1)[0])
            counts[split][year] += 1
    sizes = dict(memory=args.memory, dev=args.dev, test=args.test)
    targets = {name: quotas(counts[name], limit) for name, limit in sizes.items()}
    # Dev and test pools keep twice their quota so rows dropped as duplicates can be replaced.
    pools = {
        (name, year): Reservoir(min(counts[name][year], cap * 2 if name != "memory" else cap),
                                f"{args.seed}:{name}:{year!r}")
        for name, years in targets.items() for year, cap in years.items() if cap
    }
    audit = Reservoir(args.audit, f"{args.seed}:audit")
    candidates = {}
    controls = Reservoir(args.candidates, f"{args.seed}:controls")
    totals = Counter()
    hashes = [hashlib.sha256() for _ in paths]
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in paths]
        for number, lines in enumerate(itertools.zip_longest(*streams), 1):
            if None in lines:
                raise ValueError(f"Corpus files differ in length at row {number}")
            for digest, line in zip(hashes, lines):
                digest.update(line)
            en, fr, ids = lines
            doc, separator, links = ids.partition(b" ")
            tags = links.split()
            if (not separator or not any(tag.startswith(b"en:") for tag in tags)
                    or not any(tag.startswith(b"fr:") for tag in tags)):
                raise ValueError(f"Invalid alignment at row {number}")
            split, year = locate(doc)
            totals["rows"] += 1
            if not en.strip() or not fr.strip():
                totals["blank"] += 1
                continue
            hits = matcher(en)
            totals["lexical_hits"] += bool(hits)
            record = (number, doc, year, en, fr, links, hits)
            pool = pools.get((split, year))
            if pool:
                pool.add(record)
            if split != "test" or len(tags) != 2 or len(en.split()) < 5:
                continue
            if hits:
                audit.add(record)
                for label in hits:
                    if label not in candidates:
                        candidates[label] = Reservoir(4, f"{args.seed}:{label}")
                    candidates[label].add(record)
            else:
                controls.add(record)

    if totals["rows"] != sum(sum(years.values()) for years in counts.values()):
        raise ValueError("Metadata changed during the corpus scan")
    # Splits fill in this order, and dev and memory skip English already used by an evaluation
    # split. Memory may repeat its own English. Each selected() generator is consumed within its
    # loop iteration, so it closes over the current name and year_counts.
    seen = set()
    retained = {}
    for name in ("test", "dev", "memory"):
        year_counts = Counter()

        def selected():
            for year, cap in sorted(targets[name].items()):
                pool = pools.pop((name, year), None)
                if pool is None:
                    continue
                for record in pool.rows:
                    row = unpack(record)
                    key = normalized(row["en"])
                    if not key or key in seen:
                        continue
                    if name != "memory":
                        seen.add(key)
                    year_counts[row["year"]] += 1
                    yield row
                    if year_counts[row["year"]] >= cap:
                        break

        write_rows(out / f"{name}.jsonl", selected())
        retained[name] = year_counts

    unique = {row[0]: row for sample in candidates.values() for row in sample.rows}
    enriched = sorted(unique.values(), key=lambda row: row[0])
    random.Random(args.seed).shuffle(enriched)
    audit_ids = {row[0] for row in audit.rows}
    rows = []
    dev_sources = {normalized(row["en"]) for row in read_rows(out / "dev.jsonl")}
    review_sources = set(dev_sources)
    # Audit rows skip only dev overlaps so the audit stays a uniform sample of lexical hits.
    for role, pool in (("audit", audit.rows), ("candidate", enriched[:args.candidates]),
                       ("control", controls.rows)):
        for record in pool:
            if role == "candidate" and record[0] in audit_ids:
                continue
            row = unpack(record)
            key = normalized(row["en"])
            if key in dev_sources or (role != "audit" and key in review_sources):
                continue
            review_sources.add(key)
            rows.append(dict(row, role=role))
    write_rows(out / "candidates.jsonl", rows)
    write_review(out / "source-review.csv", rows,
                 ["id", "role", "en", "fr", "hits", "sense", "idiom", "meaning"])
    write_json(out / "corpus.json", dict(seed=args.seed, split="document BLAKE2b 80/10/10",
               rows=totals, candidate_types=len(candidates), retained_by_year=retained,
               source_rows_by_year={name: {year.decode(): count for year, count in years.items()}
                                    for name, years in counts.items()},
               files={path.name: digest.hexdigest() for path, digest in zip(paths, hashes)},
               lexicon=dict(path=str(args.lexicon), sha256=sha256(args.lexicon))))


def write_review(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_review(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))
