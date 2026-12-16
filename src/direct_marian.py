# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers==4.44.2",  # pinned: 4.49 corrupts padded batches, 4.50+ needs torch>=2.6 (Intel macOS stops at 2.2)
#     "sentencepiece<0.2.1",  # 0.2.1+ ships no Intel-macOS wheels
#     "numpy<2",  # torch on Intel macOS tops out at 2.2.x, built against numpy 1
#     "sacremoses",
#     "sacrebleu>=2.4,<3",
# ]
# ///
"""
Direct Marian translation baseline (see direct-marian.md).

Reads a CSV such as test-set.csv, translates the English in its "en" column
as-is with the pinned Helsinki-NLP/opus-mt-en-fr checkpoint on CPU, and writes
a NEW output file (the input is never modified): a copy of the CSV with two
added columns:
    marian         the French translation
    marian_status  "ok", or why there is no translation (empty_input,
                   input_too_long, empty_output, error: ...)
Every input row is kept, in the same order, so rows can be joined by "id".

    uv run --python 3.11 src/direct_marian.py data/shared/test-set.csv -o data/study/marian/un.direct.csv
    uv run --python 3.11 src/direct_marian.py data/shared/test-set.csv -o translations.csv

For a set with no French references (e.g. idiom-test-set.csv), --add-fr writes
the translation into a new "fr" column instead of "marian" (status stays in
marian_status). Nothing is scored, since there is no reference:

    uv run --python 3.11 src/direct_marian.py data/shared/idiom-test-set.csv --add-fr -o data/study/marian/written.direct.csv

After translating, the output is scored against the French reference column
("fr") with corpus-level SacreBLEU and chrF. Rows without a translation count
as empty output, so the scores cover every row; coverage is reported alongside.

To score an already-translated CSV without loading the model, e.g. to compare
several systems' columns side by side:

    uv run --python 3.11 src/direct_marian.py --score-only data/study/marian/un.direct.csv
    uv run --python 3.11 src/direct_marian.py --score-only results.csv --systems marian glossary_guided_marian

By default --score-only scores every column that has a matching <name>_status
column. Next to the output are written <output>.manifest.json (checkpoint
revision, decoding settings, input hash) and <output>.scores.json.
"""
import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

CONDITION = "marian"
MODEL_NAME = "Helsinki-NLP/opus-mt-en-fr"
MODEL_REVISION = "dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18"

# Fixed decoding settings, shared with the glossary-guided condition.
DECODING = {
    "num_beams": 4,
    "max_new_tokens": 512,
    "do_sample": False,
}
MAX_INPUT_TOKENS = 512  # model's position limit; longer inputs are recorded as failures, never truncated


class MarianTranslator:
    """Pinned English->French Marian model on CPU. Reusable by other conditions."""

    def __init__(self, model_name=MODEL_NAME, revision=MODEL_REVISION, threads=None):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = MarianTokenizer.from_pretrained(model_name, revision=revision)
        self.model = MarianMTModel.from_pretrained(model_name, revision=revision).to("cpu").eval()

    def n_tokens(self, text):
        return len(self.tokenizer(text, truncation=False)["input_ids"])

    def _generate(self, texts):
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=False)
        with self.torch.inference_mode():
            out = self.model.generate(**batch, **DECODING)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)

    def translate(self, texts, batch_size=1, progress=True):
        """Return one (status, output) pair per input text, in input order.

        status is "ok", "empty_input", "input_too_long", "empty_output" or "error: ...".
        """
        results = [None] * len(texts)
        todo = []
        for i, text in enumerate(texts):
            if not text or not text.strip():
                results[i] = ("empty_input", "")
            elif self.n_tokens(text) > MAX_INPUT_TOKENS:
                results[i] = ("input_too_long", "")
            else:
                todo.append(i)

        # Sort by length so batches pad less; order is restored through the indices.
        todo.sort(key=lambda i: len(texts[i]))
        done = 0
        for start in range(0, len(todo), batch_size):
            idx = todo[start:start + batch_size]
            try:
                outs = self._generate([texts[i] for i in idx])
            except Exception:
                # Retry one at a time so a single bad input does not sink the batch.
                outs = []
                for i in idx:
                    try:
                        outs.extend(self._generate([texts[i]]))
                    except Exception as e:  # noqa: BLE001 - recorded as a failure status
                        outs.append(e)
            for i, out in zip(idx, outs):
                if isinstance(out, Exception):
                    results[i] = (f"error: {type(out).__name__}: {out}", "")
                elif not out.strip():
                    results[i] = ("empty_output", "")
                else:
                    results[i] = ("ok", out)
            done += len(idx)
            if progress:
                print(f"\r  translated {done:,}/{len(todo):,}", end="", file=sys.stderr, flush=True)
        if progress and todo:
            print(file=sys.stderr)
        return results


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def score_systems(rows, systems, ref_col):
    """Corpus SacreBLEU and chrF for each system column against ref_col.

    Rows with an empty reference are skipped. Rows whose <system>_status is not
    "ok" are scored as empty output, so a system cannot gain by failing on hard inputs.
    """
    from sacrebleu.metrics import BLEU, CHRF

    scored = [r for r in rows if (r.get(ref_col) or "").strip()]
    refs = [[r[ref_col] for r in scored]]
    results = {}
    for system in systems:
        status_col = f"{system}_status"
        ok = [(r.get(status_col, "ok") or "ok") == "ok" and bool((r.get(system) or "").strip()) for r in scored]
        hyps = [r[system] if good else "" for r, good in zip(scored, ok)]
        bleu, chrf = BLEU(), CHRF()
        b, c = bleu.corpus_score(hyps, refs), chrf.corpus_score(hyps, refs)
        results[system] = {
            "n_scored": len(scored),
            "n_translated": sum(ok),
            "coverage": round(sum(ok) / len(scored), 4) if scored else 0.0,
            "bleu": round(b.score, 2),
            "chrf": round(c.score, 2),
            "bleu_signature": str(bleu.get_signature()),
            "chrf_signature": str(chrf.get_signature()),
        }
    return {"reference_column": ref_col, "n_rows": len(rows),
            "n_rows_without_reference": len(rows) - len(scored), "systems": results}


def report_scores(scores, path):
    path.write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    width = max([6] + [len(s) for s in scores["systems"]])
    print(f"\nScores vs {scores['reference_column']!r} ({scores['n_rows'] - scores['n_rows_without_reference']:,} rows)")
    print(f"  {'system':<{width}}  {'BLEU':>6}  {'chrF':>6}  coverage")
    for system, sc in scores["systems"].items():
        print(f"  {system:<{width}}  {sc['bleu']:>6.2f}  {sc['chrf']:>6.2f}  {sc['n_translated']}/{sc['n_scored']}")
    first = next(iter(scores["systems"].values()), None)
    if first:
        print(f"  BLEU signature: {first['bleu_signature']}\n  chrF signature: {first['chrf_signature']}")
    print(f"Scores: {path}")


def score_only(args):
    in_path = Path(args.input)
    fieldnames, rows = read_csv(in_path)
    if args.ref not in fieldnames:
        sys.exit(f"{in_path} has no reference column {args.ref!r} (columns: {', '.join(fieldnames)})")
    systems = args.systems or [c for c in fieldnames if f"{c}_status" in fieldnames]
    missing = [s for s in systems if s not in fieldnames]
    if missing or not systems:
        sys.exit(f"No system column(s) {', '.join(missing) or '(none found)'} in {in_path}; "
                 f"pass --systems (columns: {', '.join(fieldnames)})")
    report_scores(score_systems(rows, systems, args.ref), in_path.with_suffix(".scores.json"))


def main():
    ap = argparse.ArgumentParser(description="Translate the English column of a CSV to French with Marian.")
    ap.add_argument("input", help="CSV file with an English column, e.g. test-set.csv")
    ap.add_argument("-o", "--out", help="output CSV (default: <input>.marian.csv)")
    ap.add_argument("--column", default="en", help="column holding the English sentences (default: en)")
    ap.add_argument("--ref", default="fr", help="column holding the French references (default: fr)")
    ap.add_argument("--add-fr", action="store_true",
                    help="write the translation into a new 'fr' column (for inputs without French references); "
                         "skips scoring")
    ap.add_argument("--score-only", action="store_true",
                    help="don't translate; score the system columns of an already-translated CSV")
    ap.add_argument("--systems", nargs="+", help="with --score-only: the columns to score "
                                                 "(default: every column with a matching <name>_status column)")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="default 1 so each output is independent of what it is batched with; "
                         "larger is faster but padding can change a few words")
    ap.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    args = ap.parse_args()
    if args.score_only:
        return score_only(args)

    in_path = Path(args.input)
    out_path = Path(args.out) if args.out else in_path.with_suffix(".marian.csv")
    if out_path.resolve() == in_path.resolve():
        sys.exit("The output file must be different from the input file; the input is never modified.")
    fieldnames, rows = read_csv(in_path)
    if args.column not in fieldnames:
        sys.exit(f"{in_path} has no {args.column!r} column (columns: {', '.join(fieldnames)})")
    if args.add_fr and "fr" in fieldnames:
        sys.exit(f"{in_path} already has an 'fr' column; --add-fr would overwrite it. "
                 "Run without --add-fr to translate into a 'marian' column and score against 'fr'.")
    out_col = "fr" if args.add_fr else CONDITION
    sentences = [row[args.column] or "" for row in rows]

    import torch
    import transformers

    started = datetime.now(timezone.utc)
    translator = MarianTranslator(threads=args.threads)
    results = translator.translate(sentences, batch_size=args.batch_size)
    finished = datetime.now(timezone.utc)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    status_counts = {}
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames + [out_col, f"{CONDITION}_status"])
        writer.writeheader()
        for row, (status, french) in zip(rows, results):
            row[out_col], row[f"{CONDITION}_status"] = french, status
            writer.writerow(row)
            key = "error" if status.startswith("error") else status
            status_counts[key] = status_counts.get(key, 0) + 1

    manifest = {
        "condition": CONDITION,
        "model": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "device": "cpu",
        "decoding": DECODING,
        "batch_size": args.batch_size,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "input_file": str(in_path),
        "input_sha256": sha256(in_path),
        "input_column": args.column,
        "output_column": out_col,
        "n_inputs": len(sentences),
        "status_counts": status_counts,
        "output_file": str(out_path),
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
    }
    manifest_path = out_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(sentences):,} translations to {out_path}\nStatus: {status_counts}\nManifest: {manifest_path}",
          file=sys.stderr)

    if args.add_fr:
        print("--add-fr: translations are in the 'fr' column; no reference, so no BLEU/chrF scores.",
              file=sys.stderr)
    elif args.ref in fieldnames:
        report_scores(score_systems(rows, [CONDITION], args.ref), out_path.with_suffix(".scores.json"))
    else:
        print(f"No {args.ref!r} reference column, so no BLEU/chrF scores.", file=sys.stderr)


if __name__ == "__main__":
    main()
