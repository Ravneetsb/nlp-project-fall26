# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers==4.44.2",  # pinned: 4.49 corrupts padded batches, 4.50+ needs torch>=2.6 (Intel macOS stops at 2.2)
#     "sentencepiece<0.2.1",  # 0.2.1+ ships no Intel-macOS wheels
#     "numpy<2",  # torch on Intel macOS tops out at 2.2.x, built against numpy 1
#     "sacremoses",
# ]
# ///
"""
Direct Marian translation baseline (see direct-marian.md).

Reads a text file with one English sentence per line, translates each one as-is
with the pinned Helsinki-NLP/opus-mt-en-fr checkpoint on CPU, and writes one
French output per line. Inputs that cannot be translated keep their row with a
failure status, so the output always lines up with the input.

    uv run marian.py sentences.txt                      # writes sentences.marian.tsv
    uv run marian.py sentences.txt -o translations.tsv

Output TSV columns: id (input line number), condition, status, english, french.
A run manifest (checkpoint revision, decoding settings, input hash) is written
next to the output as <output>.manifest.json.
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser(description="Translate English sentences (one per line) to French with Marian.")
    ap.add_argument("input", help="text file, one English sentence per line")
    ap.add_argument("-o", "--out", help="output TSV (default: <input>.marian.tsv)")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="default 1 so each output is independent of what it is batched with; "
                         "larger is faster but padding can change a few words")
    ap.add_argument("--threads", type=int, help="torch CPU threads (default: torch's choice)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.out) if args.out else in_path.with_suffix(".marian.tsv")
    with open(in_path, encoding="utf-8") as f:
        sentences = [line.rstrip("\r\n") for line in f]

    import torch
    import transformers

    started = datetime.now(timezone.utc)
    translator = MarianTranslator(threads=args.threads)
    results = translator.translate(sentences, batch_size=args.batch_size)
    finished = datetime.now(timezone.utc)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = lambda s: s.replace("\t", " ").replace("\n", " ")  # noqa: E731
    status_counts = {}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("id\tcondition\tstatus\tenglish\tfrench\n")
        for lineno, (sentence, (status, french)) in enumerate(zip(sentences, results), start=1):
            f.write("\t".join([str(lineno), CONDITION, status, clean(sentence), clean(french)]) + "\n")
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


if __name__ == "__main__":
    main()
