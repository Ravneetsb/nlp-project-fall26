#!/usr/bin/env python3
"""
Idiom finder on a random sample of the UN Parallel Corpus (English side),
spread equally across the years the corpus covers.

The year of each line comes from UNv1.0.en-fr.ids, which has one line per
corpus line starting with the source document's year (e.g. "2005/...").

How the sample is drawn:
  1. Count the usable lines (20+ characters, the same rule the idiom finder
     uses to skip headers) for each year.
  2. Give every year an equal share of the sample. Years with fewer usable
     lines than their share (1990 and 1992) contribute all of their lines, and
     the remainder is split equally among the other years.
  3. Pick that many lines at random within each year, then run the idiom
     finder on the picked lines in file order.

The same --seed always gives the same sample.

Run from the repository root in an isolated Python 3.11 environment:
    uv run --no-project --python 3.11 --with idiomatch==0.2.14 \
        python src/find_idioms.py --out data/idiom-sample.tsv
Add --sample-size N for a smaller sample, --seed N for a different one, or
--unique to list each distinct idiom once. --en and --ids select other copies
of the corpus files.
"""
import argparse
import os
import random
import sys
from collections import Counter
from pathlib import Path

from loguru import logger
from idiomatch import Idiomatcher
from idiomatch.configs import TARGET_IDIOM_MIN_LENGTH, TARGET_IDIOM_MIN_WORD_COUNT

MIN_CHARS = 20  # skip headers like "UNITED NATIONS", "Distr."
# spaCy worker processes; leave a couple of cores for the main process and the OS.
WORKERS = max(1, (os.cpu_count() or 1) - 2)
# Lines handed to each worker at a time; larger batches mean less hand-off overhead.
BATCH_SIZE = 1000


def positive_int(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return n


def usable_lines(en_path, ids_path):
    """Yield (line_number, year, english) for every line of 20+ characters."""
    with open(en_path, encoding="utf-8", errors="replace") as en, \
            open(ids_path, encoding="utf-8", errors="replace") as ids:
        for lineno, (en_line, id_line) in enumerate(zip(en, ids), start=1):
            en_line = en_line.strip()
            if len(en_line) >= MIN_CHARS:
                yield lineno, id_line[:4], en_line


def year_quotas(counts, sample_size):
    """Split sample_size equally across years, capping each year at what it has.

    Years that can't fill an equal share give all their lines, and the rest is
    re-split among the remaining years until every share fits.
    """
    quotas, remaining, open_years = {}, sample_size, sorted(counts)
    while open_years:
        share = remaining // len(open_years)
        small = [y for y in open_years if counts[y] <= share]
        if not small:
            extra = remaining - share * len(open_years)  # leftover from integer division
            for i, y in enumerate(open_years):
                quotas[y] = share + (1 if i < extra else 0)
            break
        for y in small:
            quotas[y] = counts[y]
            remaining -= counts[y]
            open_years.remove(y)
    return quotas


def draw_sample(en_path, ids_path, sample_size, seed):
    """Return (picked, counts, quotas): picked maps year -> set of chosen indices."""
    print("Counting usable lines per year (one pass over the corpus)...", file=sys.stderr)
    counts = Counter(year for _, year, _ in usable_lines(en_path, ids_path))
    total = sum(counts.values())
    if sample_size > total:
        sys.exit(f"--sample-size {sample_size:,} is larger than the {total:,} usable lines in the corpus.")
    quotas = year_quotas(counts, sample_size)
    rng = random.Random(seed)
    # Indices are positions among that year's usable lines (0 = its first usable line).
    picked = {y: set(rng.sample(range(counts[y]), quotas[y])) for y in sorted(counts)}
    return picked, counts, quotas


def sampled_lines(en_path, ids_path, picked):
    """Yield (english, (line_number, year)) for the picked lines, in file order."""
    seen_per_year = Counter()
    for lineno, year, en_line in usable_lines(en_path, ids_path):
        index = seen_per_year[year]
        seen_per_year[year] += 1
        if index in picked[year]:
            yield en_line, (lineno, year)


def main():
    ap = argparse.ArgumentParser(description="Find idioms in a year-balanced random sample of the English UN corpus.")
    ap.add_argument("--sample-size", type=positive_int, default=1_000_000,
                    help="how many lines to sample in total (default 1,000,000)")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed; the same seed gives the same sample (default 0)")
    ap.add_argument("--unique", action="store_true",
                    help="list each distinct idiom only once (default: every occurrence)")
    ap.add_argument("--out", help="optional TSV output file")
    ap.add_argument("--en", type=Path, default=Path("data/en-fr/UNv1.0.en-fr.en"),
                    help="English side of the UN corpus (default data/en-fr/UNv1.0.en-fr.en)")
    ap.add_argument("--ids", type=Path, default=Path("data/en-fr/UNv1.0.en-fr.ids"),
                    help="matching UN document IDs (default data/en-fr/UNv1.0.en-fr.ids)")
    args = ap.parse_args()

    picked, counts, quotas = draw_sample(args.en, args.ids, args.sample_size, args.seed)
    print("Sample per year (sampled / usable lines):", file=sys.stderr)
    for y in sorted(counts):
        print(f"  {y}: {quotas[y]:>9,} / {counts[y]:>10,}", file=sys.stderr)

    logger.remove()  # silence idiomatch's info logging
    print("Loading idiomatch (spaCy + 2,000+ idiom patterns)...", file=sys.stderr)
    matcher = Idiomatcher.from_pretrained(n=1)
    definitions = {i.lemma: (i.senses[0].content if i.senses else "") for i in matcher.idioms}

    # Stop searching for idioms that is_good() would always reject (too short).
    for i in matcher.idioms:
        if (len(i.lemma) < TARGET_IDIOM_MIN_LENGTH or len(i.lemma.split()) < TARGET_IDIOM_MIN_WORD_COUNT) \
                and i.lemma in matcher:
            matcher.remove(i.lemma)
    idiom_len = {i.lemma: len(matcher.nlp.tokenizer(i.lemma)) for i in matcher.idioms}

    def is_good(match):
        """Drop matches that are likely noise rather than real idioms.

        Uses idiomatch's own thresholds for what counts as a target idiom
        (>= 3 words, >= 14 characters), which removes phrasal verbs and short
        connectives like "sit on", "in fact", "so far"; and requires the span
        to have the same number of tokens as the idiom, which removes loose
        slop matches like "to Governments dated" for "to date".
        """
        idiom = match["idiom"]
        _, start, end = match["meta"]
        if len(idiom) < TARGET_IDIOM_MIN_LENGTH or len(idiom.split()) < TARGET_IDIOM_MIN_WORD_COUNT:
            return False
        return (end - start) == idiom_len.get(idiom, end - start)

    out = open(args.out, "w", encoding="utf-8") if args.out else None
    if out:
        cols = ["n", "line", "year", "idiom", "definition", "english_sentence"]
        out.write("\t".join(cols) + "\n")

    # Feed the sampled sentences through spaCy across several worker processes,
    # carrying the line number and year along. Results come back in file order.
    # The parser and NER are skipped: the idiom patterns only use word forms,
    # lemmas and part-of-speech tags.
    print(f"Finding idioms in {args.sample_size:,} sampled lines...", file=sys.stderr)
    docs = matcher.nlp.pipe(sampled_lines(args.en, args.ids, picked), as_tuples=True,
                            batch_size=BATCH_SIZE, n_process=WORKERS,
                            disable=["ner", "parser"])

    seen, found, scanned = set(), 0, 0
    found_per_year = Counter()
    try:
        for doc, (lineno, year) in docs:
            scanned += 1
            for match in sorted(matcher(doc), key=lambda m: m["meta"][1]):
                idiom = match["idiom"]
                if not is_good(match):
                    continue
                if args.unique and idiom in seen:
                    continue
                seen.add(idiom)
                found += 1
                found_per_year[year] += 1
                definition = definitions.get(idiom, "")
                print(f"[{found}] Idiom: \"{idiom}\"")
                print(f"     Matched:    \"{match['span']}\"   (line {lineno}, {year})")
                if definition:
                    print(f"     Definition: {definition}")
                print(f"     EN: {doc.text}")
                print(flush=True)
                if out:
                    row = [str(found), str(lineno), year, idiom, definition, doc.text]
                    out.write("\t".join(c.replace("\t", " ").replace("\n", " ") for c in row) + "\n")
        print(f"Scanned {scanned:,} sampled lines: found {found} idioms.")
        print("Idioms found per year:")
        for y in sorted(counts):
            print(f"  {y}: {found_per_year[y]:,}")
    finally:
        if out:
            out.close()


if __name__ == "__main__":
    main()
