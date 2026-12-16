"""Command-line entry point for the idiom study (`python -m idiom_study`)."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .amr import translate_amr
from .corpus import normalized, prepare, sha256
from .evaluation import compare_memory_ngrams, freeze, inference, review_packets, score
from .systems import build_memory


def lexicon(args):
    """Write the multiword idiom lexicon from MAGPIE.

    Each canonical label gets its own line. Inflected variants seen at least twice add
    `label<TAB>variant` lines.
    """
    aliases = Counter()
    labels = set()
    with args.magpie.open() as stream:
        for line in stream:
            row = json.loads(line)
            label = normalized(row["idiom"])
            if len(label.split()) < 2:
                continue
            labels.add(label)
            if row["variant_type"] != "inflection":
                continue
            sentence = row["context"][len(row["context"]) // 2]
            offsets = row["offsets"]
            if all(0 <= a < b <= len(sentence) for a, b in offsets):
                alias = normalized(sentence[offsets[0][0]:offsets[-1][1]])
                if len(alias.split()) == len(label.split()):
                    aliases[label, alias] += 1
    args.lexicon.parent.mkdir(parents=True, exist_ok=True)
    with args.lexicon.open("w") as stream:
        stream.write(f"# MAGPIE SHA-256 {sha256(args.magpie)}\n")
        for label in sorted(labels):
            stream.write(label + "\n")
        for (label, alias), count in sorted(aliases.items()):
            if alias != label and count >= 2:
                stream.write(f"{label}\t{alias}\n")


def main():
    cli = argparse.ArgumentParser(description="English–French idiom translation pilot")
    cli.add_argument("--out", type=Path, default=Path("data/study"))
    commands = cli.add_subparsers(required=True)

    command = commands.add_parser("lexicon")
    command.add_argument("magpie", type=Path)
    command.add_argument("--lexicon", type=Path, default=Path("data/idioms/lexicon.tsv"))
    command.set_defaults(run=lexicon)

    command = commands.add_parser("prepare")
    command.add_argument("--corpus", type=Path, default=Path("data/en-fr"))
    command.add_argument("--lexicon", type=Path, default=Path("data/idioms/lexicon.tsv"))
    for option, default in (("memory", 1_000_000), ("dev", 100), ("test", 200),
                            ("audit", 40), ("candidates", 120), ("seed", 42)):
        command.add_argument(f"--{option}", type=int, default=default)
    command.set_defaults(run=prepare)

    command = commands.add_parser("memory")
    command.set_defaults(run=build_memory)

    command = commands.add_parser("memory-ngrams", help="Compare phrase queries with single-word BM25")
    command.set_defaults(run=compare_memory_ngrams)

    command = commands.add_parser("amr-translate", help="Translate English to French through an AMR graph")
    command.add_argument("--models-dir", type=Path, default=Path("data/models/amr"))
    amr_mode = command.add_mutually_exclusive_group()
    amr_mode.add_argument("--smoke", action="store_true")
    amr_mode.add_argument("--sense-csv", type=Path, help="Compare plain and sense-guided AMR on a labeled CSV")
    command.add_argument("--references", type=Path, help="French reference CSV for the sense experiment")
    command.set_defaults(run=translate_amr)

    command = commands.add_parser("freeze")
    command.add_argument("labels", type=Path)
    command.add_argument("--tide", type=Path)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(run=freeze)

    command = commands.add_parser("infer")
    command.add_argument("--backend", choices=("openrouter", "local"), default="openrouter")
    command.add_argument("--local-translator-url", default="http://127.0.0.1:8080/v1")
    command.add_argument("--local-rewriter-url", default="http://127.0.0.1:8081/v1")
    command.add_argument("--local-translator-model", default="qwen2.5-3b-instruct-q4_k_m")
    command.add_argument("--local-rewriter-model", default="qwen2.5-1.5b-instruct-q4_k_m")
    command.add_argument("--marian-revision", default="dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18")
    command.add_argument("--smoke", action="store_true")
    mode = command.add_mutually_exclusive_group()
    mode.add_argument("--memory-only", action="store_true")
    mode.add_argument("--llm-only", action="store_true")
    mode.add_argument("--llm-few-shot", action="store_true", help="Run System 4 with three development examples")
    command.set_defaults(run=inference)

    command = commands.add_parser("review")
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--standalone", action="store_true")
    command.add_argument("--second-review-pairs", type=int,
                         help="Create a shorter second review sheet from existing standalone TIDE packets")
    command.set_defaults(run=review_packets)

    command = commands.add_parser("score")
    command.add_argument("--reviews", type=Path, nargs=2)
    mode = command.add_mutually_exclusive_group()
    mode.add_argument("--memory-only", action="store_true")
    mode.add_argument("--llm-only", action="store_true")
    mode.add_argument("--llm-few-shot", action="store_true", help="Compare few-shot and zero-shot System 4")
    mode.add_argument("--standalone", action="store_true")
    command.set_defaults(run=score)

    args = cli.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
