"""Diagnostic freezing, inference runs, blind review sheets, and automatic and human scoring."""
import csv
import hashlib
import json
import random
import time
from collections import Counter
from contextlib import closing
from urllib.error import HTTPError

from .corpus import normalized, read_review, read_rows, sha256, write_json, write_review, write_rows
from .systems import CONDITIONS, MARIAN, PARAPHRASER, REWRITE, TRANSLATE, TRANSLATOR, Chat, Marian, Memory
from .systems import DIRECT_BUDGET_USD, DIRECT_PRICE_CEILING, DIRECT_PROVIDER


def freeze(args):
    """Freeze the idiom diagnostic set from adjudicated source labels.

    Picks up to 60 figurative, 20 literal, and 20 ordinary UN inputs, spreading the picks across
    idiom types and documents. Ordinary inputs are matched to the figurative ones by length and
    five-year period. With fewer than 40 figurative inputs or 15 idiom types, --tide adds up to
    20 external figurative and literal pairs. Writes diagnostic.jsonl and audit.json.
    """
    out = args.out
    inputs = {row["id"]: row for row in read_rows(out / "candidates.jsonl")}
    reviewed = {}
    for label in read_review(args.labels):
        if not label["sense"]:
            continue
        record = inputs[label["id"]]
        sense = label["sense"].strip().lower()
        if sense not in {"figurative", "literal", "ordinary", "uncertain"}:
            raise ValueError(f"Invalid source label for {label['id']}")
        if sense in {"figurative", "literal"} and not label["idiom"].strip():
            raise ValueError(f"Missing idiom type for {label['id']}")
        if label["id"] in reviewed:
            raise ValueError(f"Duplicate source judgment for {label['id']}")
        reviewed[label["id"]] = dict(record, sense=sense, idiom=label["idiom"].strip(),
                                     meaning=label["meaning"].strip())

    selected = []
    seen_text = set()
    for sense, limit in (("figurative", 60), ("literal", 20), ("ordinary", 20)):
        candidates = [row for row in reviewed.values() if row["sense"] == sense]
        types, docs = Counter(), Counter()
        for _ in range(limit):
            candidates = [row for row in candidates if normalized(row["en"]) not in seen_text]
            if not candidates:
                break

            def rank(row):
                length = len(row["en"].split())
                distance = min((abs(length - len(other["en"].split()))
                                + 4 * (row["year"] // 5 != other["year"] // 5)
                                for other in selected if other["sense"] == "figurative"), default=0)
                return types[row["idiom"].casefold()], docs[row["document"]], distance if sense == "ordinary" else 0, row["id"]

            row = min(candidates, key=rank)
            selected.append(row)
            seen_text.add(normalized(row["en"]))
            types[row["idiom"].casefold()] += 1
            docs[row["document"]] += 1

    figurative = [row for row in selected if row["sense"] == "figurative"]
    type_count = len({normalized(row["idiom"]) for row in figurative})
    use_tide = len(figurative) < 40 or type_count < 15
    if use_tide and args.tide:
        with args.tide.open(newline="") as stream:
            tide = list(enumerate(csv.DictReader(stream), 1))
        random.Random(args.seed).shuffle(tide)
        blocked = seen_text | {normalized(row["en"]) for row in read_rows(out / "dev.jsonl")}
        count = 0
        pair_limit = min(20, (100 - len(selected)) // 2)
        for number, row in tide:
            sources = normalized(row["s_f"]), normalized(row["s_l"])
            if count >= pair_limit:
                break
            if any(text in blocked for text in sources) or sources[0] == sources[1]:
                continue
            for sense, field in (("figurative", "s_f"), ("literal", "s_l")):
                key = f"tide:{number}"
                selected.append(dict(id=f"{key}:{sense}", en=row[field], fr="", source="tide",
                                     document=key, idiom=row["idiom"], sense=sense,
                                     meaning=row["meaning"] if sense == "figurative" else "",
                                     hits=[row["idiom"]]))
            blocked.update(sources)
            count += 1
    write_rows(out / "diagnostic.jsonl", selected)
    audit_ids = {row["id"] for row in inputs.values() if row["role"] == "audit"}
    audit = [row for key, row in reviewed.items() if key in audit_ids]
    figurative_hits = sum(row["sense"] == "figurative" for row in audit)
    write_json(out / "audit.json", dict(audit_candidates=len(audit_ids), audited=len(audit),
               audit_figurative=figurative_hits, audited_figurative_fraction=figurative_hits / len(audit) if audit else None,
               reviewed=len(reviewed), confirmed_un=len(figurative), figurative_types=type_count,
               tide_triggered=use_tide, tide_sha256=sha256(args.tide) if use_tide and args.tide else None,
               selected=dict(Counter(row["source"] + ":" + row["sense"] for row in selected))))


def validate_split(out, diagnostic):
    """Raise if dev shares documents or English with test or the UN diagnostic rows."""
    dev, test = (read_rows(out / f"{name}.jsonl") for name in ("dev", "test"))
    test += [row for row in diagnostic if row["source"] == "un"]
    dev_docs = {row["document"] for row in dev}
    test_docs = {row["document"] for row in test}
    dev_text = {normalized(row["en"]) for row in dev}
    if dev_docs & test_docs or dev_text & {normalized(row["en"]) for row in test}:
        raise ValueError("Development and test overlap")
    return dev_docs | test_docs


def memory_predictions(memory, inputs, group, max_ngram):
    predictions = []
    for row in inputs:
        start = time.perf_counter()
        output, match = memory.translate(row["en"], max_ngram=max_ngram)
        predictions.append(dict(id=row["id"], group=group, max_ngram=max_ngram,
                                output=output, match=match,
                                error=None if match is not None else "retrieval_miss",
                                elapsed_ms=1000 * (time.perf_counter() - start)))
    return predictions


def compare_memory_ngrams(args):
    """Score BM25 queries with maximum n-gram widths 1-4 on dev and test.

    The best phrase width (2-4) by development chrF becomes selected_max_ngram, with ties going
    to the shorter width.
    """
    out = args.out
    settings = json.loads((out / "memory-selection.json").read_text())["selected"]
    dev = read_rows(out / "dev.jsonl")
    test = read_rows(out / "test.jsonl")
    if not dev or not test:
        raise ValueError("N-gram comparison requires nonempty development and test sets")
    diagnostic_path = out / "diagnostic.jsonl"
    diagnostic = read_rows(diagnostic_path) if diagnostic_path.exists() else []
    validate_split(out, diagnostic)

    report = dict(memory=settings, development={}, general={},
                  counts=dict(development=len(dev), general=len(test), diagnostic=len(diagnostic)))
    predictions = []
    diagnostic_predictions = []
    widths = (1, 2, 3, 4)
    memory = Memory(out / settings["file"], read_only=True)
    with closing(memory.db):
        for group, inputs in (("development", dev), ("general", test)):
            references = [row["fr"] for row in inputs]
            for max_ngram in widths:
                rows = memory_predictions(memory, inputs, group, max_ngram)
                predictions.extend(rows)
                metrics = translation_metrics(rows, references)
                metrics["lookup_ms"] = sum(row["elapsed_ms"] for row in rows) / len(rows)
                report[group][max_ngram] = metrics
            if group == "development":
                report["selected_max_ngram"] = max(
                    widths[1:], key=lambda width: (report[group][width]["chrf"], -width)
                )

        for max_ngram in widths:
            diagnostic_predictions.extend(memory_predictions(memory, diagnostic, "diagnostic", max_ngram))

    write_rows(out / "memory-ngrams-predictions.jsonl", predictions)
    write_rows(out / "memory-ngrams-diagnostic.jsonl", diagnostic_predictions)
    write_json(out / "memory-ngrams-results.json", report)


def few_shot_examples(development, diagnostic):
    """Pick the three development pairs used as System 4 examples.

    Candidates exclude the five smoke inputs and any diagnostic English, and are ordered by an
    ID hash so every run picks the same pairs. Each example has 5-40 words and comes from its
    own document.
    """
    excluded = {normalized(row["en"]) for row in [*development[:5], *diagnostic]}
    docs = {row["document"] for row in development[:5]}
    examples = []
    candidates = sorted(development[5:], key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    for row in candidates:
        english = normalized(row["en"])
        if (english in excluded or row["document"] in docs or not row["fr"].strip()
                or not 5 <= len(english.split()) <= 40):
            continue
        examples.append({key: row[key] for key in ("id", "en", "fr")})
        docs.add(row["document"])
        excluded.add(english)
        if len(examples) == 3:
            return examples
    raise ValueError("The development split needs three eligible examples outside the smoke inputs")


def inference(args):
    """Run the conditions selected by the CLI flags and write predictions, rewrites, and a manifest.

    Smoke runs translate five development inputs and record a pass or fail report. A full run
    that calls a chat model requires a passing smoke report with identical settings. When a
    rewrite leaves the English unchanged, its paraphrase condition reuses the direct output.
    """
    out = args.out
    prefix, conditions = run_conditions(args)
    memory_settings = None
    memory = None
    if "memory" in conditions:
        settings = json.loads((out / "memory-selection.json").read_text())
        memory_settings = settings["selected"]
        memory = Memory(out / memory_settings["file"])
    general = read_rows(out / ("dev.jsonl" if args.smoke else "test.jsonl"))
    diagnostic_path = out / "diagnostic.jsonl"
    few_shot = getattr(args, "llm_few_shot", False)
    if few_shot and args.backend != "openrouter":
        raise ValueError("Use the OpenRouter backend for comparison with the zero-shot System 4 run")
    diagnostic = []
    if (few_shot or not args.smoke) and (diagnostic_path.exists() or prefix == "test-run"):
        diagnostic = read_rows(diagnostic_path)
    validate_split(out, diagnostic if few_shot or not args.smoke else [])
    examples = few_shot_examples(read_rows(out / "dev.jsonl"), diagnostic) if few_shot else []
    if args.smoke:
        diagnostic = []
    groups = [("development" if args.smoke else "general", general[:5] if args.smoke else general),
              ("diagnostic", diagnostic)]
    if args.smoke and prefix == "test-run":
        candidate = next((row for row in general if row["hits"]), None)
        if candidate is None:
            candidate = dict(id="smoke:figurative", en="The council gave the proposal the green light.",
                             hits=["give the green light"])
        groups[0][1].append(candidate)
    chat = Chat(args, out / "chat.sqlite") if "llm" in conditions or few_shot else None
    marian = Marian(args.marian_revision) if "marian" in conditions else None
    smoke_name = "smoke" if prefix == "test-run" else f"{prefix}-smoke"
    run_name = smoke_name if args.smoke else prefix
    manifest = dict(backend=args.backend, memory_only=args.memory_only,
                    conditions=conditions, marian=MARIAN if marian else None,
                    marian_revision=args.marian_revision if marian else None,
                    translator=TRANSLATOR if chat else None,
                    paraphraser=PARAPHRASER if marian else None,
                    translate_prompt=TRANSLATE if chat else None, rewrite_prompt=REWRITE if marian else None,
                    local_models=chat.local_settings if chat and chat.local else None,
                    providers=({"translator": "OpenAI", "paraphraser": "DeepInfra"} if marian
                               else {"translator": DIRECT_PROVIDER}) if chat and not chat.local else None,
                    price_ceiling=DIRECT_PRICE_CEILING if chat and chat.direct_run else None,
                    budget_usd=DIRECT_BUDGET_USD if chat and chat.direct_run else None,
                    temperature=0, max_chat_tokens=512, memory=memory_settings,
                    inputs={name: hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
                            for name, rows in groups})
    if few_shot:
        manifest["examples"] = examples
    if chat and not args.smoke:
        smoke = out / f"{smoke_name}-report.json"
        check = json.loads(smoke.read_text()) if smoke.exists() else {}
        fingerprint = {key: value for key, value in manifest.items() if key != "inputs"}
        if check.get("settings") != json.loads(json.dumps(fingerprint)) or not check.get("passed"):
            raise ValueError("Run a successful smoke test with the same inference settings")
    predictions, rewrites = [], {}
    for group, rows in groups:
        for row in rows:
            input_id = row["id"]
            if marian and input_id not in rewrites:
                try:
                    text, sense = chat.rewrite(row) if chat else (row["en"], "unused")
                    rewrites[input_id] = dict(id=input_id, text=text, sense=sense)
                except Exception as error:
                    rewrites[input_id] = dict(id=input_id, text=row["en"], sense="failed",
                                              error=type(error).__name__)
            rewritten = rewrites[input_id]["text"] if marian else row["en"]
            translated = {}
            for condition in conditions:
                start = time.perf_counter()
                source = rewritten if condition.startswith("paraphrase_") else row["en"]
                system = condition.removeprefix("paraphrase_")
                match, error = None, None
                try:
                    if system == "memory":
                        output, match = memory.translate(source)
                        if not output:
                            error = "retrieval_miss"
                    elif (system, source) in translated:
                        output = translated[system, source]
                    else:
                        output = marian.translate(source) if system == "marian" else chat.complete(
                            "translate", source, examples=examples
                        )
                        if not output:
                            raise ValueError("Empty translation")
                        translated[system, source] = output
                except HTTPError as failure:
                    output, error = "", f"HTTP {failure.code}"
                except Exception as failure:
                    output, error = "", type(failure).__name__
                predictions.append(dict(id=input_id, group=group, condition=condition, output=output,
                                        error=error, match=match, elapsed_ms=1000 * (time.perf_counter() - start)))
    write_rows(out / f"{run_name}-predictions.jsonl", predictions)
    write_rows(out / f"{run_name}-rewrites.jsonl", rewrites.values())
    spending = {"spend": chat.direct_spend()} if chat and chat.direct_run else {}
    write_json(out / f"{run_name}-manifest.json", manifest | spending)
    if args.smoke:
        passed = (bool(chat) and all(row["error"] in (None, "retrieval_miss") for row in predictions)
                  and all(row["sense"] != "failed" for row in rewrites.values()))
        write_json(out / f"{smoke_name}-report.json",
                   dict(passed=passed, settings={key: value for key, value in manifest.items() if key != "inputs"}))
        if not passed:
            raise RuntimeError(f"Smoke test failed. See {smoke_name}-predictions.jsonl")
    if memory:
        memory.db.close()


def run_conditions(args):
    if args.memory_only:
        return "memory-only", ("memory",)
    if args.llm_only:
        return "llm-only", ("llm",)
    if getattr(args, "llm_few_shot", False):
        return "llm-few-shot", ("llm_few_shot",)
    return "test-run", CONDITIONS


def review_packets(args):
    """Write blinded reviewer-1.csv and reviewer-2.csv sheets and the private review-key.jsonl.

    Item keys are shuffled, and each sheet has its own order. Raises if any output is missing or
    came from a different frozen diagnostic set.
    """
    out = args.out
    if args.second_review_pairs is not None:
        if not args.standalone:
            raise ValueError("Use --standalone with --second-review-pairs")
        short_second_review(out, args.second_review_pairs, args.seed)
        return
    diagnostic = read_rows(out / "diagnostic.jsonl")
    inputs = {row["id"]: row for row in diagnostic}
    if not inputs:
        raise ValueError("Freeze a nonempty diagnostic set before generating review sheets")
    prefixes = ("memory-only", "llm-only") if args.standalone else ("test-run",)
    conditions = ("memory", "llm") if args.standalone else CONDITIONS
    diagnostic_hash = hashlib.sha256(json.dumps(diagnostic, sort_keys=True).encode()).hexdigest()
    for prefix in prefixes:
        manifest = json.loads((out / f"{prefix}-manifest.json").read_text())
        if manifest["inputs"]["diagnostic"] != diagnostic_hash:
            raise ValueError(f"Rerun {prefix} on the current frozen diagnostic set")
    predictions = [
        row for prefix in prefixes for row in read_rows(out / f"{prefix}-predictions.jsonl")
        if row["group"] == "diagnostic"
    ]
    expected = {(key, condition) for key in inputs for condition in conditions}
    if len(predictions) != len(expected) or {(p["id"], p["condition"]) for p in predictions} != expected:
        raise ValueError("Expected one prediction per diagnostic input and condition")
    mapping, items = [], []
    for prediction in predictions:
        row = inputs[prediction["id"]]
        key = f"item-{len(items) + 1:04}"
        mapping.append(dict(key=key, id=row["id"], condition=prediction["condition"]))
        items.append(dict(key=key, en=row["en"], idiom=row["idiom"], sense=row["sense"], meaning=row["meaning"],
                          output=prediction["output"]))
    order = list(range(len(items)))
    random.Random(args.seed).shuffle(order)
    for number, index in enumerate(order, 1):
        items[index]["key"] = mapping[index]["key"] = f"item-{number:04}"
    for reviewer in (1, 2):
        random.Random(args.seed + reviewer).shuffle(items)
        write_review(out / f"reviewer-{reviewer}.csv", items,
                     ["key", "en", "idiom", "sense", "meaning", "output", "adequate",
                      "literal_error", "appropriate_french_idiom", "notes"])
    write_rows(out / "review-key.jsonl", mapping)


def short_second_review(out, pair_count, seed):
    """Write reviewer-2-short.csv from reviewer 2's rows for `pair_count` random TIDE pairs.

    Only pairs with both senses translated by both systems qualify. An existing short sheet is
    never overwritten.
    """
    inputs = {row["id"]: row for row in read_rows(out / "diagnostic.jsonl")}
    mapping = read_rows(out / "review-key.jsonl")
    sheet = read_review(out / "reviewer-2.csv")
    pairs = {}
    for item in mapping:
        row = inputs[item["id"]]
        if row["source"] == "tide":
            pairs.setdefault(row["document"], []).append(item)
    expected = {(sense, system) for sense in ("figurative", "literal") for system in ("memory", "llm")}
    complete = sorted(document for document, items in pairs.items()
                      if len(items) == len(expected)
                      and {(inputs[item["id"]]["sense"], item["condition"]) for item in items} == expected)
    if not 0 < pair_count <= len(complete):
        raise ValueError(f"Choose between 1 and {len(complete)} complete TIDE pairs")
    selected = random.Random(seed).sample(complete, pair_count)
    keys = {item["key"] for document in selected for item in pairs[document]}
    subset = [row for row in sheet if row["key"] in keys]
    if len(subset) != len(keys) or {row["key"] for row in subset} != keys:
        raise ValueError("The second review sheet does not match the review key")
    path = out / "reviewer-2-short.csv"
    if path.exists():
        raise FileExistsError(f"Preserve or rename the existing review sheet before regenerating: {path}")
    write_review(path, subset, list(subset[0]))


def token_f1(outputs, references):
    """Return case-sensitive token F1 (0-100) pooled over all segments with the 13a tokenizer.

    An empty output still adds its reference tokens to the total.
    """
    from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

    tokenize = Tokenizer13a()
    matched = total = 0
    for output, reference in zip(outputs, references, strict=True):
        predicted = Counter(tokenize(output).split())
        expected = Counter(tokenize(reference).split())
        matched += (predicted & expected).total()
        total += predicted.total() + expected.total()
    return 200 * matched / total if total else 0.0


def translation_metrics(rows, references):
    from sacrebleu.metrics import BLEU, CHRF

    outputs = [row["output"] for row in rows]
    bleu, chrf = BLEU(), CHRF()
    return dict(bleu=bleu.corpus_score(outputs, [references]).score,
                chrf=chrf.corpus_score(outputs, [references]).score,
                token_f1=token_f1(outputs, references),
                bleu_signature=str(bleu.get_signature()), chrf_signature=str(chrf.get_signature()),
                coverage=sum(bool(text) for text in outputs) / len(outputs),
                failures=dict(Counter(row["error"] for row in rows if row["error"])))


def score(args):
    """Score general UN outputs for the selected mode and write <prefix>-results.json and .md.

    Few-shot scoring also scores the zero-shot llm-only run, after checking that both used the
    same model, prompt, settings, and inputs. --reviews adds human results.
    """
    out = args.out
    if args.standalone:
        if not args.reviews:
            raise ValueError("Supply both completed review sheets with --reviews")
        write_json(out / "standalone-idiom-results.json", human_results(out, args.reviews, standalone=True))
        return
    test = read_rows(out / "test.jsonl")
    general = {row["id"]: row["fr"] for row in test}
    prefix, conditions = run_conditions(args)
    runs = {condition: prefix for condition in conditions}
    if getattr(args, "llm_few_shot", False):
        few = json.loads((out / "llm-few-shot-manifest.json").read_text())
        zero = json.loads((out / "llm-only-manifest.json").read_text())
        paired_keys = ("backend", "translator", "translate_prompt", "providers", "temperature", "max_chat_tokens", "inputs")
        if any(few[key] != zero[key] for key in paired_keys):
            raise ValueError("System 4 runs must use the same model, prompt, settings, and evaluation inputs")
        test_hash = hashlib.sha256(json.dumps(test, sort_keys=True).encode()).hexdigest()
        if few["inputs"]["general"] != test_hash:
            raise ValueError("System 4 predictions must match the current frozen UN test set")
        runs = {"llm": "llm-only"} | runs
    predictions = {run: read_rows(out / f"{run}-predictions.jsonl") for run in dict.fromkeys(runs.values())}
    metrics = {}
    for condition, run in runs.items():
        rows = {row["id"]: row for row in predictions[run] if row["group"] == "general"
                and row["condition"] == condition}
        if rows.keys() != general.keys() or not rows:
            raise ValueError(f"Missing general test outputs for {condition}")
        metrics[condition] = translation_metrics([rows[key] for key in general], list(general.values()))
    report = dict(general=metrics)
    if args.reviews:
        report["human"] = human_results(out, args.reviews)
    write_json(out / f"{prefix}-results.json", report)
    lines = ["# General UN translation", "", "| Condition | SacreBLEU | chrF | Token F1 | Coverage |",
             "|---|---:|---:|---:|---:|"]
    for condition, row in metrics.items():
        lines.append(f"| {condition} | {row['bleu']:.2f} | {row['chrf']:.2f} | "
                     f"{row['token_f1']:.2f} | {row['coverage']:.1%} |")
    for group, systems in report.get("human", {}).items():
        if group == "agreement":
            continue
        lines.extend(["", f"## {group}", "", "| Condition | Adequacy | Literalization |",
                      "|---|---:|---:|"])
        for condition, row in systems.items():
            lines.append(f"| {condition} | {row['adequacy']:.1%} | {row['literal_error']:.1%} |")
    (out / f"{prefix}-results.md").write_text("\n".join(lines) + "\n")


def human_results(out, paths, standalone=False):
    """Summarize binary review ratings by source and sense, with raw agreement and Cohen's kappa.

    When reviewer 2 rated only a subset, system scores use reviewer 1 and agreement uses the
    shared items. Paired differences compare llm with memory in standalone mode, and otherwise
    each paraphrase condition with its direct condition.
    """
    inputs = {row["id"]: row for row in read_rows(out / "diagnostic.jsonl")}
    mapping = {row["key"]: row for row in read_rows(out / "review-key.jsonl")}
    labels = ("adequate", "literal_error", "appropriate_french_idiom") if standalone else ("adequate", "literal_error")
    if standalone and {item["condition"] for item in mapping.values()} != {"memory", "llm"}:
        raise ValueError("Generate the review sheets with review --standalone")
    reviews = []
    for index, path in enumerate(paths):
        ratings = {}
        for row in read_review(path):
            key = row["key"]
            if key not in mapping or key in ratings or any(row.get(field) not in {"0", "1"} for field in labels):
                raise ValueError(f"Invalid or incomplete rating for {key} in {path}")
            ratings[key] = tuple(int(row[field]) for field in labels)
        if (not standalone or index == 0) and ratings.keys() != mapping.keys():
            raise ValueError(f"Missing ratings in {path}")
        if not ratings and mapping:
            raise ValueError(f"No ratings in {path}")
        reviews.append(ratings)
    summary = {}
    if not mapping:
        return summary
    overlap = reviews[0].keys() & reviews[1].keys()
    full_review = len(overlap) == len(mapping)
    agreement = {}
    for index, label in enumerate(labels):
        observed = sum(reviews[0][key][index] == reviews[1][key][index] for key in overlap) / len(overlap)
        left, right = (sum(ratings[key][index] for key in overlap) / len(overlap) for ratings in reviews)
        expected = left * right + (1 - left) * (1 - right)
        agreement[label] = dict(raw=observed, kappa=(observed - expected) / (1 - expected) if expected < 1 else None)
    summary["agreement"] = agreement
    if standalone:
        summary["review_counts"] = dict(reviewer_1=len(reviews[0]), reviewer_2=len(reviews[1]),
                                        overlap=len(overlap),
                                        system_scores_use="both_reviewers" if full_review else "reviewer_1")
    scoring_reviews = reviews if full_review else reviews[:1]
    grouped = {}
    for key, item in mapping.items():
        row = inputs[item["id"]]
        group = row["source"] + ":" + row["sense"]
        systems = grouped.setdefault(group, {})
        systems.setdefault(item["condition"], {})[row["id"]] = tuple(
            sum(ratings[key][i] for ratings in scoring_reviews) / len(scoring_reviews) for i in range(len(labels)))
    for group, systems in grouped.items():
        summary[group] = {
            system: dict(n=len(rows), **{
                "adequacy" if label == "adequate" else label: sum(row[i] for row in rows.values()) / len(rows)
                for i, label in enumerate(labels)
            })
            for system, rows in systems.items()
        }
        if standalone:
            before, after = systems["memory"], systems["llm"]
            if before.keys() != after.keys():
                raise ValueError("Unpaired human judgments")
            summary[group]["llm_minus_memory"] = {
                "adequacy" if label == "adequate" else label:
                    sum(after[key][i] - before[key][i] for key in before) / len(before)
                for i, label in enumerate(labels)
            }
            continue
        for direct in ("llm", "marian"):
            before, after = systems[direct], systems[f"paraphrase_{direct}"]
            if before.keys() != after.keys():
                raise ValueError("Unpaired human judgments")
            summary[group][f"{direct}_paired_delta"] = dict(
                adequacy=sum(after[key][0] - before[key][0] for key in before) / len(before),
                literal_error=sum(after[key][1] - before[key][1] for key in before) / len(before))
    return summary
