"""System 5: English to AMR to French through the Podman runtime in src/amr_runtime/, plus the
sense-flag experiment."""
import csv
import hashlib
import json
import subprocess

from .corpus import read_rows, sha256, write_json, write_rows
from .evaluation import translation_metrics, validate_split

IMAGE = "localhost/idiom-amr:1"
PARSER = "model_parse_t5-v0_2_0"


def model_assets(models):
    assets = [
        models / f"{PARSER}.tar.gz",
        models / "m_amr_to_text.pt",
        models / "m_amr_to_text.spm",
        models / "dict.merge_source.txt",
        models / "dict.merge_target.txt",
    ]
    for path in [*assets, models / PARSER / "amrlib_meta.json"]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing AMR asset {path}. See the System 5 setup in README.md.")
    return assets


def run_amr(models, inputs):
    """Send inputs to the AMR container and return (predictions, runtime versions).

    The container reads JSON lines on stdin and prints one `AMR_RESULT <json>` line. Predictions
    must come back in input order.
    """
    expected = [(row["group"], row["id"]) for row in inputs]
    if len(set(expected)) != len(expected):
        raise ValueError("Duplicate AMR input IDs within a split")
    command = ["podman", "run", "--rm", "-i", "--pull=never",
               "-v", f"{models}:/models:Z", IMAGE]
    run = subprocess.run(command, input="".join(json.dumps(row) + "\n" for row in inputs),
                         stdout=subprocess.PIPE, text=True, check=True)
    payloads = [line.removeprefix("AMR_RESULT ") for line in run.stdout.splitlines()
                if line.startswith("AMR_RESULT ")]
    if len(payloads) != 1:
        raise ValueError("Expected one result from the AMR runtime")
    result = json.loads(payloads[0])
    predictions = result["predictions"]
    if [(row["group"], row["id"]) for row in predictions] != expected:
        raise ValueError("AMR predictions do not match the input IDs")
    return predictions, result["runtime"]


def translate_amr(args):
    """Translate dev, test, and the diagnostic set through AMR and score dev and test.

    --smoke uses five development inputs and two spill-the-beans probes. --sense-csv runs the
    sense-flag experiment instead.
    """
    out = args.out
    models = args.models_dir.resolve()
    assets = model_assets(models)
    if getattr(args, "sense_csv", None):
        sense_experiment(args, models, assets)
        return
    if getattr(args, "references", None):
        raise ValueError("--references requires --sense-csv")

    development = read_rows(out / "dev.jsonl")
    diagnostic = read_rows(out / "diagnostic.jsonl")
    test = read_rows(out / "test.jsonl")
    validate_split(out, diagnostic)
    if not all((development, test, diagnostic)):
        raise ValueError("System 5 requires nonempty development, test, and diagnostic sets")

    if args.smoke:
        groups = {
            "development": development[:5],
            "probe": [
                {"id": "probe:literal", "en": "The cook spilled the beans onto the floor."},
                {"id": "probe:figurative", "en": "The witness spilled the beans about the surprise party."},
            ],
        }
    else:
        groups = {"development": development, "general": test, "diagnostic": diagnostic}
    inputs = [dict(id=row["id"], en=row["en"], group=group)
              for group, rows in groups.items() for row in rows]
    predictions, runtime = run_amr(models, inputs)

    prefix = "amr-smoke" if args.smoke else "amr"
    manifest = dict(pipeline="English → AMR → French", runtime=runtime, image=IMAGE,
                    models={path.name: sha256(path) for path in assets}, parser_beam=1,
                    parser_precision="dynamic int8 linear layers",
                    generator_beam=5, seed=1, target="fr_token", counts={k: len(v) for k, v in groups.items()},
                    inputs={name: hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                            for name, rows in groups.items()})
    if args.smoke:
        write_rows(out / f"{prefix}-predictions.jsonl", predictions)
        write_json(out / f"{prefix}-manifest.json", manifest)
        failures = [row["id"] for row in predictions if row["error"]]
        if failures:
            raise RuntimeError(f"AMR smoke failed for {', '.join(failures)}")
        print("AMR smoke passed")
        return

    report = {}
    for group in ("development", "general"):
        rows = [row for row in predictions if row["group"] == group]
        report[group] = translation_metrics(rows, [row["fr"] for row in groups[group]])
        report[group]["input_truncated"] = sum(row["input_truncated"] for row in rows)
    write_rows(out / "amr-predictions.jsonl", (row for row in predictions if row["group"] != "diagnostic"))
    write_rows(out / "amr-diagnostic.jsonl", (row for row in predictions if row["group"] == "diagnostic"))
    write_json(out / "amr-manifest.json", manifest)
    write_json(out / "amr-results.json", report)
    for group, scores in report.items():
        print(f"{group}: BLEU {scores['bleu']:.2f}, chrF {scores['chrf']:.2f}, coverage {scores['coverage']:.1%}")


def read_sense_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required) <= set(reader.fieldnames or ()):
            raise ValueError(f"{path} must include columns {', '.join(required)}")
        return list(reader)


def sense_experiment(args, models, assets):
    """Compare plain input, an English sense prefix, and, when given, figurative paraphrases.

    Literal rows reuse the plain output in the paraphrase condition. --references adds
    automatic scores; without it the report counts outputs only.
    """
    rows = read_sense_csv(args.sense_csv, ("id", "en", "sense"))
    if not rows:
        raise ValueError("The sense CSV is empty")
    sources = {}
    for row in rows:
        key = (row["id"] or "").strip()
        english = (row["en"] or "").strip()
        sense = (row["sense"] or "").strip()
        paraphrase = (row.get("paraphrase_en") or "").strip()
        if not key or key in sources or not english or sense not in {"literal", "figurative"}:
            raise ValueError(f"Expected a unique ID, English text, and a literal or figurative flag for {key!r}")
        if sense == "literal" and paraphrase:
            raise ValueError(f"{key} is literal and should have an empty paraphrase")
        sources[key] = (english, sense, paraphrase)
    conditions = ["plain", "flag_only"]
    if any(paraphrase for _, _, paraphrase in sources.values()):
        if any(sense == "figurative" and not paraphrase for _, sense, paraphrase in sources.values()):
            raise ValueError("Provide a contextual English paraphrase for every figurative row in the comparison")
        conditions.append("flag_with_paraphrase")

    references = {}
    if args.references:
        reference_rows = read_sense_csv(args.references, ("id", "fr"))
        references = {(row["id"] or "").strip(): (row["fr"] or "").strip() for row in reference_rows}
        if len(references) != len(reference_rows) or references.keys() != sources.keys() or not all(references.values()):
            raise ValueError("Provide one nonempty French reference for every sense CSV ID")

    inputs = []
    for key, (english, sense, paraphrase) in sources.items():
        inputs.append(dict(id=key, group="plain", en=english))
        inputs.append(dict(id=key, group="flag_only", en=f"{sense.capitalize()} sense: {english}"))
        if paraphrase:
            inputs.append(dict(id=key, group="flag_with_paraphrase", en=paraphrase))
    results, runtime = run_amr(models, inputs)
    by_key = {(row["group"], row["id"]): row for row in results}
    predictions = {}
    for condition in conditions:
        predictions[condition] = []
        for key, (english, sense, paraphrase) in sources.items():
            reused = condition == "flag_with_paraphrase" and sense == "literal"
            row = by_key[("plain" if reused else condition, key)]
            parser_input = (
                f"{sense.capitalize()} sense: {english}" if condition == "flag_only"
                else paraphrase if condition == "flag_with_paraphrase" and paraphrase else english
            )
            predictions[condition].append(dict(row, group=condition, sense=sense, parser_input=parser_input))

    report = {}
    for condition, outputs in predictions.items():
        report[condition] = {}
        for sense in ("all", "figurative", "literal"):
            subset = [row for row in outputs if sense == "all" or row["sense"] == sense]
            if not subset:
                continue
            stats = dict(inputs=len(subset), outputs=sum(bool(row["output"]) for row in subset))
            if references:
                stats |= translation_metrics(subset, [references[row["id"]] for row in subset])
            report[condition][sense] = stats

    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "amr-sense-predictions.jsonl", (row for outputs in predictions.values() for row in outputs))
    write_json(args.out / "amr-sense-manifest.json", dict(
        sense_csv=str(args.sense_csv), sense_csv_sha256=sha256(args.sense_csv), image=IMAGE,
        runtime=runtime, models={path.name: sha256(path) for path in assets},
        references=str(args.references) if args.references else None,
        references_sha256=sha256(args.references) if args.references else None,
    ))
    write_json(args.out / "amr-sense-results.json", report)
