# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "torch",
#     "transformers==4.44.2",  # same pins as direct_marian.py, so both conditions run the same model code
#     "sentencepiece<0.2.1",
#     "numpy<2",
#     "sacremoses",
#     "sacrebleu>=2.4,<3",
#     "idiomatch==0.2.14",
#     "langcodes",  # imported by idiomatch but not declared by it
#     "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
# ]
# ///
"""
Glossary-guided Marian translation (see glossary-guided.md).

Same model, checkpoint, tokenizer and decoding settings as direct_marian.py (Direct
Marian). The difference: when Idiomatch flags an English expression that the
frozen glossary (glossary.tsv) covers, beam search is constrained so the French
output must contain one of that entry's vetted French forms. Inputs with no
covered expression are decoded exactly as Direct Marian decodes them. If the
constrained search fails or its output lacks an allowed form, the failure is
recorded and the input falls back to ordinary decoding.

    # translate the held-out UN test or the written diagnostic
    uv run --python 3.11 src/glossary_guided_marian.py translate data/shared/test-set.csv -o data/study/marian/un.glossary.csv
    uv run --python 3.11 src/glossary_guided_marian.py translate data/shared/idiom-test-set.csv --add-fr -o data/study/marian/written.glossary.csv

    # translate a file that already has Direct Marian's 'marian' column, so the
    # output holds both systems and both are scored side by side
    uv run --python 3.11 src/glossary_guided_marian.py translate data/study/marian/un.direct.csv -o data/study/marian/un.comparison.csv

    # glossary building: candidate French phrases from the aligned UN lines of
    # idioms.tsv, to choose the French forms for glossary.tsv
    uv run --python 3.11 src/glossary_guided_marian.py mine "take into account" "in the long run"

Output columns added to a copy of the input CSV:
    glossary_guided_marian         French translation ('fr' with --add-fr)
    glossary_guided_marian_status  ok / empty_input / input_too_long / ...
    idiomatch_flags                every expression Idiomatch flagged (candidates)
    glossary_expressions           flagged expressions the glossary covers
    glossary_forms                 French forms supplied as constraints
    constraint_satisfied           yes / no ('' when no constraint was attempted)
    constraint_method              already_in_unconstrained_output (ordinary output already had a
                                   form, kept as is) or constrained_beam_search
    fallback                       yes when ordinary decoding replaced the constrained output
    fallback_reason                why it fell back
"""
import argparse
import csv
import json
import platform
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import direct_marian as marian  # Direct Marian: shared model, decoding settings, CSV and scoring helpers

ROOT = Path(__file__).resolve().parents[1]
CONDITION = "glossary_guided_marian"
GLOSSARY = ROOT / "data/shared/glossary.tsv"
IDIOMS_TSV = ROOT / "data/shared/idioms.tsv"
UN_FR = ROOT / "data/en-fr/UNv1.0.en-fr.fr"

# A constrained output this many times longer than the unconstrained one (plus 10
# tokens of slack for the inserted form) counts as a failed constraint.
MAX_LENGTH_RATIO = 2.0

# Beam size for constrained beam search only. Constrained search splits its beams between
# hypotheses at different stages of producing the required form, so with Direct Marian's
# 4 beams too few are left to follow a natural translation (forms get tacked on after the
# sentence or garble it). Ordinary decoding, including fallbacks, keeps marian.DECODING's
# beam size, so rows without a constraint stay identical to Direct Marian.
CONSTRAINED_NUM_BEAMS = 12

EXTRA_COLUMNS = ["idiomatch_flags", "glossary_expressions", "glossary_forms",
                 "constraint_satisfied", "constraint_method", "fallback", "fallback_reason"]


# ---------------------------------------------------------------- glossary

def load_glossary(path):
    """English idiom (Idiomatch lemma) -> list of allowed French forms."""
    glossary = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            forms = [x.strip() for x in row["french_forms"].split("|") if x.strip()]
            if forms:
                glossary[row["idiom"].strip()] = forms
    return glossary


# ---------------------------------------------------------------- idiom flagging

class IdiomFlagger:
    """Idiomatch with the same noise filter as find_idioms.py, so flags match idioms.tsv."""

    def __init__(self):
        from loguru import logger
        logger.remove()  # silence idiomatch's info logging
        from idiomatch import Idiomatcher
        from idiomatch.configs import TARGET_IDIOM_MIN_LENGTH, TARGET_IDIOM_MIN_WORD_COUNT

        print("Loading Idiomatch (spaCy + idiom patterns)...", file=sys.stderr)
        self.matcher = Idiomatcher.from_pretrained(n=1)
        self.min_len, self.min_words = TARGET_IDIOM_MIN_LENGTH, TARGET_IDIOM_MIN_WORD_COUNT
        self.idiom_len = {i.lemma: len(self.matcher.nlp.tokenizer(i.lemma)) for i in self.matcher.idioms}

    def _good(self, match):
        idiom = match["idiom"]
        _, start, end = match["meta"]
        if len(idiom) < self.min_len or len(idiom.split()) < self.min_words:
            return False
        return (end - start) == self.idiom_len.get(idiom, end - start)

    def __call__(self, text):
        if not text or not text.strip():
            return []
        doc = self.matcher.nlp(text)
        found = []
        for m in sorted(self.matcher(doc), key=lambda m: m["meta"][1]):
            if self._good(m) and m["idiom"] not in found:
                found.append(m["idiom"])
        return found


# ---------------------------------------------------------------- constrained translator

def contains_form(text, form):
    """Case-insensitive whole-word match of a French form in the output."""
    pattern = (r"(?<!\w)" if form[:1].isalnum() else "") + re.escape(form.lower()) \
        + (r"(?!\w)" if form[-1:].isalnum() else "")
    return re.search(pattern, text.lower()) is not None


class GlossaryMarianTranslator(marian.MarianTranslator):
    """Direct Marian plus lexically constrained beam search for glossary forms."""

    def form_token_ids(self, forms):
        """Target-side token ids per form, with a capitalized variant for sentence starts.

        Forms that extend another allowed form are dropped: satisfying the shorter
        one already satisfies the entry, and DisjunctiveConstraint rejects them.
        """
        variants = []
        for form in forms:
            for v in (form, form[:1].upper() + form[1:]):
                if v not in variants:
                    variants.append(v)
        seqs = []
        for v in variants:
            ids = self.tokenizer(text_target=v, add_special_tokens=False)["input_ids"]
            if ids and ids not in seqs:
                seqs.append(ids)
        seqs.sort(key=len)
        kept = []
        for s in seqs:
            if not any(s[:len(k)] == k for k in kept):
                kept.append(s)
        return kept

    def generate_constrained(self, text, form_groups, num_beams=CONSTRAINED_NUM_BEAMS):
        """One constraint per glossary entry: the output must contain one form of each."""
        from transformers import DisjunctiveConstraint, PhrasalConstraint

        constraints = []
        for forms in form_groups:
            seqs = self.form_token_ids(forms)
            constraints.append(DisjunctiveConstraint(seqs) if len(seqs) > 1 else PhrasalConstraint(seqs[0]))
        batch = self.tokenizer([text], return_tensors="pt", padding=True, truncation=False)
        with self.torch.inference_mode():
            out = self.model.generate(**batch, **{**marian.DECODING, "num_beams": num_beams},
                                      constraints=constraints)
        ids = out[0].tolist()
        # A constrained beam that never found a natural place for the form runs to the
        # length limit and appends it at the end; such a beam has no end-of-sentence token.
        finished = self.model.config.eos_token_id in ids[1:]
        n_tokens = sum(t not in (self.model.config.pad_token_id, self.model.config.eos_token_id) for t in ids)
        return self.tokenizer.decode(out[0], skip_special_tokens=True), finished, n_tokens


def translate_rows(sentences, flagger, glossary, translator, batch_size, constrained_beams=CONSTRAINED_NUM_BEAMS):
    """Return per-row dicts: translation, status, and the constraint record."""
    records = []
    plain_idx = []
    for i, text in enumerate(sentences):
        flags = flagger(text)
        covered = [e for e in flags if e in glossary]
        records.append({
            "idiomatch_flags": " | ".join(flags),
            "glossary_expressions": " | ".join(covered),
            "glossary_forms": " || ".join(" | ".join(glossary[e]) for e in covered),
            "constraint_satisfied": "", "constraint_method": "", "fallback": "", "fallback_reason": "",
            "_covered": covered,
        })
        if not covered:
            plain_idx.append(i)
        if (i + 1) % 25 == 0 or i + 1 == len(sentences):
            print(f"\r  flagged {i + 1:,}/{len(sentences):,}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    # Inputs without a covered expression: ordinary decoding, identical to Direct Marian.
    print(f"Ordinary decoding for {len(plain_idx):,} inputs without a glossary expression...", file=sys.stderr)
    for i, (status, out) in zip(plain_idx, translator.translate([sentences[i] for i in plain_idx],
                                                                batch_size=batch_size)):
        records[i]["status"], records[i]["output"] = status, out

    # Inputs with a covered expression: constrained decoding, falling back when it fails.
    constrained_idx = [i for i in range(len(sentences)) if records[i]["_covered"]]
    print(f"Constrained decoding for {len(constrained_idx):,} inputs with a glossary expression...",
          file=sys.stderr)
    for n, i in enumerate(constrained_idx, start=1):
        rec, text = records[i], sentences[i]
        groups = [glossary[e] for e in rec["_covered"]]
        if translator.n_tokens(text) > marian.MAX_INPUT_TOKENS:
            rec.update(status="input_too_long", output="", constraint_satisfied="no",
                       fallback="no", fallback_reason="input_too_long")
            continue
        # Ordinary decoding first: it is the fallback, and its length is the yardstick
        # for spotting a degenerate constrained output.
        (plain_status, plain_out), = translator.translate([text], progress=False)
        plain_len = translator.n_tokens(plain_out) if plain_out else 0
        # If ordinary decoding already produced an allowed form for every entry, it already
        # satisfies the constraint and is the model's best-scoring hypothesis, so keep it:
        # forcing a constrained search on top of it can only lower its quality.
        if plain_status == "ok" and all(any(contains_form(plain_out, f) for f in forms) for forms in groups):
            rec.update(status="ok", output=plain_out, constraint_satisfied="yes",
                       constraint_method="already_in_unconstrained_output", fallback="no")
            print(f"\r  constrained {n:,}/{len(constrained_idx):,}", end="", file=sys.stderr, flush=True)
            continue
        rec["constraint_method"] = "constrained_beam_search"
        reason = ""
        try:
            out, finished, out_len = translator.generate_constrained(text, groups, num_beams=constrained_beams)
            missing = [e for e, forms in zip(rec["_covered"], groups)
                       if not any(contains_form(out, f) for f in forms)]
            if not out.strip():
                reason = "empty constrained output"
            elif missing:
                reason = "no allowed form for: " + ", ".join(missing)
            elif not finished:
                reason = "constrained output hit the length limit (form forced at the end)"
            elif out_len > MAX_LENGTH_RATIO * plain_len + 10:
                reason = f"degenerate constrained output ({out_len} tokens vs {plain_len} unconstrained)"
        except Exception as e:  # noqa: BLE001 - recorded, then fall back
            reason = f"constrained decoding error: {type(e).__name__}: {e}"
        if reason:
            status, out = plain_status, plain_out
            rec.update(constraint_satisfied="no", fallback="yes", fallback_reason=reason)
        else:
            status = "ok"
            rec.update(constraint_satisfied="yes", fallback="no")
        rec["status"], rec["output"] = status, out
        print(f"\r  constrained {n:,}/{len(constrained_idx):,}", end="", file=sys.stderr, flush=True)
    if constrained_idx:
        print(file=sys.stderr)
    return records


# ---------------------------------------------------------------- subcommands

def cmd_translate(args):
    in_path = Path(args.input)
    out_path = Path(args.out) if args.out else in_path.with_suffix(".glossary.csv")
    if out_path.resolve() == in_path.resolve():
        sys.exit("The output file must be different from the input file; the input is never modified.")
    fieldnames, rows = marian.read_csv(in_path)
    if args.column not in fieldnames:
        sys.exit(f"{in_path} has no {args.column!r} column (columns: {', '.join(fieldnames)})")
    if args.add_fr and "fr" in fieldnames:
        sys.exit(f"{in_path} already has an 'fr' column; --add-fr would overwrite it. "
                 f"Run without --add-fr to translate into a {CONDITION!r} column.")
    clash = [c for c in [CONDITION, f"{CONDITION}_status"] + EXTRA_COLUMNS if c in fieldnames]
    if clash:
        sys.exit(f"{in_path} already has column(s) {', '.join(clash)}; use the original input file.")
    out_col = "fr" if args.add_fr else CONDITION

    glossary_path = Path(args.glossary)
    glossary = load_glossary(glossary_path)
    sentences = [row[args.column] or "" for row in rows]

    import torch
    import transformers

    started = datetime.now(timezone.utc)
    flagger = IdiomFlagger()
    translator = GlossaryMarianTranslator(threads=args.threads)
    records = translate_rows(sentences, flagger, glossary, translator, args.batch_size,
                             constrained_beams=args.constrained_beams)
    finished = datetime.now(timezone.utc)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    status_counts = Counter()
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + [out_col, f"{CONDITION}_status"] + EXTRA_COLUMNS)
        writer.writeheader()
        for row, rec in zip(rows, records):
            row[out_col], row[f"{CONDITION}_status"] = rec["output"], rec["status"]
            row.update({c: rec[c] for c in EXTRA_COLUMNS})
            writer.writerow(row)
            status_counts["error" if rec["status"].startswith("error") else rec["status"]] += 1

    attempted = [r for r in records if r["_covered"]]
    constraint_summary = {
        "inputs": len(records),
        "inputs_with_idiomatch_flag": sum(bool(r["idiomatch_flags"]) for r in records),
        "inputs_with_glossary_expression": len(attempted),
        "constraints_satisfied": sum(r["constraint_satisfied"] == "yes" for r in attempted),
        "already_in_unconstrained_output": sum(r["constraint_method"] == "already_in_unconstrained_output"
                                               for r in attempted),
        "constrained_beam_search": sum(r["constraint_method"] == "constrained_beam_search" for r in attempted),
        "fallbacks": sum(r["fallback"] == "yes" for r in attempted),
        "glossary_expressions_used": dict(Counter(e for r in attempted for e in r["_covered"])),
    }
    manifest = {
        "condition": CONDITION,
        "model": marian.MODEL_NAME,
        "model_revision": marian.MODEL_REVISION,
        "device": "cpu",
        "decoding": marian.DECODING,
        "constrained_num_beams": args.constrained_beams,
        "constrained_decoding": "transformers constrained beam search (DisjunctiveConstraint per glossary entry)",
        "constraint_failure_rules": ["no allowed form in output", "no end-of-sentence before the length limit",
                                     f"more than {MAX_LENGTH_RATIO}x the unconstrained length + 10 tokens"],
        "batch_size": args.batch_size,
        "max_input_tokens": marian.MAX_INPUT_TOKENS,
        "glossary_file": str(glossary_path),
        "glossary_sha256": marian.sha256(glossary_path),
        "glossary_entries": len(glossary),
        "idiom_flagger": "idiomatch 0.2.14, Idiomatcher.from_pretrained(n=1), find_idioms.py filter",
        "input_file": str(in_path),
        "input_sha256": marian.sha256(in_path),
        "input_column": args.column,
        "output_column": out_col,
        "n_inputs": len(sentences),
        "status_counts": dict(status_counts),
        "constraints": constraint_summary,
        "output_file": str(out_path),
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(sentences):,} translations to {out_path}\nStatus: {dict(status_counts)}\n"
          f"Constraints: {json.dumps(constraint_summary, ensure_ascii=False)}\nManifest: {manifest_path}",
          file=sys.stderr)

    if args.add_fr:
        print("--add-fr: translations are in the 'fr' column; no reference, so no BLEU/chrF scores.",
              file=sys.stderr)
    elif args.ref in fieldnames:
        systems = [s for s in [marian.CONDITION] if s in fieldnames] + [CONDITION]
        marian.report_scores(marian.score_systems(rows, systems, args.ref), out_path.with_suffix(".scores.json"))
    else:
        print(f"No {args.ref!r} reference column, so no BLEU/chrF scores.", file=sys.stderr)


def idiom_tsv_lines(idioms):
    """idiom -> sorted corpus line numbers in idioms.tsv."""
    lines = defaultdict(set)
    with open(IDIOMS_TSV, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        for line in f:
            row = dict(zip(header, line.rstrip("\n").split("\t")))
            if row.get("idiom") in idioms or not idioms:
                lines[row["idiom"]].add(int(row["line"]))
    return {k: sorted(v) for k, v in lines.items()}


def french_lines(wanted):
    """Aligned French corpus lines for the wanted line numbers (one pass, stops early)."""
    found, last = {}, max(wanted)
    with open(UN_FR, encoding="utf-8", errors="replace") as fr:
        for lineno, line in enumerate(fr, start=1):
            if lineno in wanted:
                found[lineno] = line.strip()
            if lineno >= last:
                break
    return found


def ngrams(text, n_max=4):
    words = re.findall(r"[\w'’-]+", text.lower())
    return {" ".join(words[i:i + n]) for n in range(1, n_max + 1) for i in range(len(words) - n + 1)}


def cmd_mine(args):
    """Candidate French equivalents: n-grams frequent in an idiom's aligned French lines
    but rare in the French lines of the other idioms.tsv rows (the background)."""
    all_lines = idiom_tsv_lines(set())
    wanted = set(args.idioms)
    unknown = wanted - set(all_lines)
    if unknown:
        sys.exit(f"Not in idioms.tsv: {', '.join(sorted(unknown))}")
    print("Reading aligned French lines from the UN corpus...", file=sys.stderr)
    fr = french_lines({ln for ls in all_lines.values() for ln in ls})
    background = Counter()
    for text in fr.values():
        background.update(ngrams(text))
    n_bg = len(fr)

    for idiom in args.idioms:
        texts = [fr[ln] for ln in all_lines[idiom] if ln in fr]
        df = Counter()
        for t in texts:
            df.update(ngrams(t))
        scored = []
        for g, c in df.items():
            if c < 2:
                continue
            share, bg_share = c / len(texts), (background[g] - c) / max(1, n_bg - len(texts))
            scored.append((share - bg_share, c, g))
        scored.sort(reverse=True)
        print(f"\n== {idiom}  ({len(texts)} aligned French lines)")
        for score, c, g in scored[:args.top]:
            print(f"  {score:6.3f}  {c:5d}/{len(texts):<5d}  {g}")


def main():
    ap = argparse.ArgumentParser(description="Glossary-guided Marian English->French translation.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("translate", help="translate the English column of a CSV")
    p.add_argument("input", help="CSV file with an English column, e.g. test-set.csv")
    p.add_argument("-o", "--out", help="output CSV (default: <input>.glossary.csv)")
    p.add_argument("--glossary", default=str(GLOSSARY), help="frozen glossary TSV (default: data/shared/glossary.tsv)")
    p.add_argument("--column", default="en", help="column holding the English sentences (default: en)")
    p.add_argument("--ref", default="fr", help="column holding the French references (default: fr)")
    p.add_argument("--add-fr", action="store_true",
                   help="write the translation into a new 'fr' column (for inputs without French references); "
                        "skips scoring")
    p.add_argument("--batch-size", type=int, default=1, help="for ordinary decoding; same default as direct_marian.py")
    p.add_argument("--constrained-beams", type=int, default=CONSTRAINED_NUM_BEAMS,
                   help=f"beam size for constrained search only (default {CONSTRAINED_NUM_BEAMS}; "
                        f"ordinary decoding uses {marian.DECODING['num_beams']} like Direct Marian)")
    p.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    p.set_defaults(func=cmd_translate)

    p = sub.add_parser("mine", help="candidate French forms for idioms, from idioms.tsv + aligned UN French")
    p.add_argument("idioms", nargs="+", help="idiom names exactly as in idioms.tsv")
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(func=cmd_mine)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
