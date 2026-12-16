"""Train and evaluate the sense-conditioned AMR parser.

`targets` drafts graph targets for manual review, `fit` fine-tunes on the reviewed targets, and
`evaluate` compares flag conditions on the held-out idiom test. Each stage runs
amr_runtime/sense_training.py in the AMR container.
"""
import argparse
import json
import subprocess
from pathlib import Path

from idiom_study.amr import IMAGE, model_assets, read_sense_csv
from idiom_study.corpus import normalized, read_rows, sha256, write_json, write_rows
from idiom_study.evaluation import translation_metrics


def training_rows(args):
    """Build training rows from the TIDE pairs listed in the paraphrase CSV.

    Figurative targets come from the paraphrase and literal targets from the literal sentence.
    Raises if an idiom type or sentence repeats, or overlaps the held-out test or the earlier
    diagnostic.
    """
    tide = read_sense_csv(args.tide, ("idiom", "s_f", "s_l"))
    edits = read_sense_csv(args.paraphrases, ("tide_row", "idiom", "split", "paraphrase_en"))
    held_out = read_sense_csv(args.test, ("idiom", "en"))
    if args.previous_test.exists():
        held_out.extend(read_rows(args.previous_test))
    test_types = {normalized(row["idiom"]) for row in held_out}
    test_sentences = {normalized(row["en"]) for row in held_out}
    rows = []
    types = set()
    sentences = set()
    for entry in edits:
        number = int(entry["tide_row"])
        if not 1 <= number <= len(tide):
            raise ValueError(f"TIDE row number is outside the file: {number}")
        pair = tide[number - 1]
        idiom = normalized(pair["idiom"])
        if pair["idiom"] != entry["idiom"] or idiom in test_types or idiom in types:
            raise ValueError(f"Invalid, repeated, or held-out idiom in TIDE row {number}")
        types.add(idiom)
        for sense, field in (("figurative", "s_f"), ("literal", "s_l")):
            english = pair[field].strip()
            target = entry["paraphrase_en"].strip() if sense == "figurative" else english
            key = normalized(english)
            if not key or key in test_sentences or key in sentences or not target:
                raise ValueError(f"Missing or overlapping text in TIDE row {number}")
            sentences.add(key)
            rows.append(dict(id=f"tide:{number}:{sense}", idiom=pair["idiom"], split=entry["split"],
                             sense=sense, en=english, target_en=target))
    return rows


def run_stage(args, rows):
    """Run one sense_training.py stage in the container and return its AMR_RESULT payload."""
    command = ["podman", "run", "--rm", "-i", "--pull=never",
               "-v", f"{args.models_dir.resolve()}:/models:Z",
               "-v", f"{args.out.resolve()}:/pilot:Z",
               "--entrypoint", "python", IMAGE, "/opt/amr/sense_training.py", args.stage]
    completed = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE,
                               input="".join(json.dumps(row) + "\n" for row in rows))
    result, = [json.loads(line.removeprefix("AMR_RESULT ")) for line in completed.stdout.splitlines()
               if line.startswith("AMR_RESULT ")]
    return result


def evaluate(args):
    """Score the fine-tuned parser's flag conditions against the references.

    Raises unless the checkpoint and test file match the training record.
    """
    rows = read_sense_csv(args.test, ("id", "en", "sense"))
    references = read_sense_csv(args.references, ("id", "fr"))
    french = {row["id"]: row["fr"] for row in references}
    ids = [row["id"] for row in rows]
    if len(french) != len(references) or len(set(ids)) != len(ids) or french.keys() != set(ids):
        raise ValueError("Expected one reference and test sentence per ID")
    if any(row["sense"] not in {"figurative", "literal"} for row in rows):
        raise ValueError("Every test sentence needs a literal or figurative label")
    checkpoint = args.out / "sense-parser.safetensors"
    trained = json.loads((args.out / "training.json").read_text())
    if sha256(checkpoint) != trained["checkpoint_sha256"]:
        raise ValueError("The fine-tuned checkpoint differs from the training record")
    if sha256(args.test) != trained["test_sha256"]:
        raise ValueError("The test set differs from the held-out file recorded at training time")
    result = run_stage(args, [{key: row[key] for key in ("id", "en", "sense")} for row in rows])
    predictions = result["predictions"]
    scores = {}
    for condition in ("trained_correct_flag", "trained_no_flag", "trained_swapped_flag"):
        outputs = [row for row in predictions if row["group"] == condition]
        if [row["id"] for row in outputs] != ids:
            raise ValueError(f"{condition} did not return the expected test IDs")
        scores[condition] = {}
        for sense in ("all", "figurative", "literal"):
            subset = [out for row, out in zip(rows, outputs) if sense == "all" or row["sense"] == sense]
            if subset:
                scores[condition][sense] = translation_metrics(subset, [french[row["id"]] for row in subset])
    write_rows(args.out / "test-predictions.jsonl", predictions)
    write_json(args.out / "test-results.json", dict(scores=scores, runtime=result["runtime"],
              test_sha256=sha256(args.test), references_sha256=sha256(args.references),
              checkpoint_sha256=sha256(checkpoint)))


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a sense-conditioned AMR parser")
    parser.add_argument("stage", choices=("targets", "fit", "evaluate"))
    parser.add_argument("--out", type=Path, default=Path("data/study/amr-sense-training"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models/amr"))
    parser.add_argument("--tide", type=Path, default=Path("data/idioms/TIDE.csv"))
    parser.add_argument("--paraphrases", type=Path, default=Path("data/shared/amr-training-paraphrases.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/shared/idiom-test-set.csv"))
    parser.add_argument("--previous-test", type=Path, default=Path("data/study/diagnostic.jsonl"))
    parser.add_argument("--references", type=Path,
                        default=Path("data/study/idiom-csv-rerun/draft-french-references.csv"))
    args = parser.parse_args()
    assets = model_assets(args.models_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        evaluate(args)
        return
    rows = training_rows(args)
    if args.stage == "targets":
        candidates = run_stage(args, rows)
        write_rows(args.out / "target-candidates.jsonl", candidates)
        print(f"Saved {len(candidates)} silver AMR targets for review")
        return

    reviewed = args.out / "reviewed-targets.jsonl"
    targets = read_rows(reviewed)
    if [row | {"graph": None} for row in targets] != [dict(row, graph=None) for row in rows]:
        raise ValueError("The reviewed targets must preserve the original training and development inputs")
    if any(not row["graph"] for row in targets):
        raise ValueError("Every reviewed training example needs an AMR graph")
    result = run_stage(args, targets)
    write_json(args.out / "training.json", result | dict(
        tide_sha256=sha256(args.tide), paraphrases_sha256=sha256(args.paraphrases),
        test_sha256=sha256(args.test), targets_sha256=sha256(reviewed),
        models={path.name: sha256(path) for path in assets},
        checkpoint_sha256=sha256(args.out / "sense-parser.safetensors"),
        counts={split: sum(row["split"] == split for row in targets) for split in ("train", "development")},
    ))


if __name__ == "__main__":
    main()
