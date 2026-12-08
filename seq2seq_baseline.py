import argparse
import hashlib
import heapq
import json
import os
from pathlib import Path

from idiom_study.amr import read_sense_csv
from idiom_study.corpus import normalized, read_rows, sha256, write_json, write_rows
from idiom_study.evaluation import translation_metrics, validate_split

MODEL = "facebook/mbart-large-cc25"
REVISION = "f417e5563320b2cc8aabe4329d986b238809067f"
SEED = 42
TRAIN_BATCH = 4
INFERENCE_BATCH = 8
MAX_INPUT_TOKENS = 512
MAX_OUTPUT_TOKENS = 384
LEARNING_RATE = 0.0003
CHECKPOINT = "seq2seq-weights.safetensors"


def load_inputs(args):
    study = args.study
    diagnostic = read_rows(study / "diagnostic.jsonl")
    validate_split(study, diagnostic)
    groups = {
        "development": read_rows(study / "dev.jsonl"),
        "general": read_rows(study / "test.jsonl"),
        "tide": diagnostic,
    }
    if args.idiom_csv:
        groups["written"] = read_sense_csv(args.idiom_csv, ("id", "en", "sense"))
        if any(row["sense"] not in {"figurative", "literal"} for row in groups["written"]):
            raise ValueError("Each written diagnostic row needs a literal or figurative sense")
    if args.paraphrases:
        paraphrases = [
            row for row in read_sense_csv(args.paraphrases, ("id", "en", "sense", "paraphrase_en"))
            if row["paraphrase_en"]
        ]
        figurative = {row["id"]: row["en"] for row in groups.get("written", []) if row["sense"] == "figurative"}
        if len(figurative) != len(paraphrases) or {row["id"]: row["en"] for row in paraphrases} != figurative:
            raise ValueError("Provide one paraphrase for every figurative written diagnostic input")
        groups["paraphrased"] = [row | {"en": row["paraphrase_en"]} for row in paraphrases]
    for group, rows in groups.items():
        if not rows or len({row["id"] for row in rows}) != len(rows):
            raise ValueError(f"Expected nonempty, unique IDs in {group}")
    return groups


def sample_training(path, groups, count):
    held_out = {normalized(row["en"]) for rows in groups.values() for row in rows}
    test_docs = {row.get("document") for rows in groups.values() for row in rows}

    def candidates():
        seen = set()
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if (row["document"] in test_docs or not 5 <= len(row["en"].split()) <= 40
                        or not 5 <= len(row["fr"].split()) <= 48):
                    continue
                key = normalized(row["en"])
                if not key or key in seen or key in held_out:
                    continue
                seen.add(key)
                yield row

    def rank(row):
        return hashlib.blake2b(f"{SEED}:{row['id']}".encode(), digest_size=8).digest(), row["id"]

    sample = heapq.nsmallest(count, candidates(), key=rank)
    if len(sample) != count:
        raise ValueError(f"Expected {count} eligible UN training pairs, found {len(sample)}")
    return sample


def open_model(args):
    from transformers import MBartForConditionalGeneration, MBartTokenizerFast

    options = dict(revision=REVISION, cache_dir=args.cache_dir)
    tokenizer = MBartTokenizerFast.from_pretrained(MODEL, src_lang="en_XX", tgt_lang="fr_XX", **options)
    model = MBartForConditionalGeneration.from_pretrained(MODEL, **options)
    return model, tokenizer


def fit(args, groups):
    import torch
    from safetensors.torch import save_file

    rows = sample_training(args.study / "memory.jsonl", groups, args.train_pairs)
    model, tokenizer = open_model(args)
    model.requires_grad_(False)
    parameters = {}
    for name, parameter in model.named_parameters():
        if name.startswith(("model.decoder.layers.10.", "model.decoder.layers.11.")) and name.endswith(
            ("encoder_attn.q_proj.weight", "encoder_attn.v_proj.weight")
        ):
            parameters[name] = parameter.requires_grad_(True)
    if len(parameters) != 4:
        raise ValueError("Expected four query and value weight matrices from mBART-25")
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=LEARNING_RATE)
    model.train()
    history = []
    for start in range(0, len(rows), TRAIN_BATCH):
        batch = rows[start:start + TRAIN_BATCH]
        inputs = tokenizer([row["en"] for row in batch], text_target=[row["fr"] for row in batch],
                           padding=True, return_tensors="pt")
        inputs["labels"] = inputs["labels"].masked_fill(inputs["labels"].eq(tokenizer.pad_token_id), -100)
        optimizer.zero_grad()
        loss = model(**inputs, use_cache=False).loss
        if not torch.isfinite(loss):
            raise ValueError("mBART training loss is not finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0)
        optimizer.step()
        history.append(loss.item())
        if len(history) % 8 == 0 or start + TRAIN_BATCH >= len(rows):
            print(f"mBART training {min(start + TRAIN_BATCH, len(rows))}/{len(rows)} · loss {loss.item():.3f}", flush=True)
    checkpoint = args.out / CHECKPOINT
    temporary = checkpoint.with_suffix(".tmp")
    save_file({name: weight.detach().contiguous() for name, weight in parameters.items()}, temporary)
    temporary.replace(checkpoint)
    write_json(args.out / "seq2seq-training.json", dict(
        model=MODEL, revision=REVISION, seed=SEED, batch_size=TRAIN_BATCH, learning_rate=LEARNING_RATE,
        epochs=1, losses=history, trainable_parameters=sum(p.numel() for p in parameters.values()),
        training_ids=[row["id"] for row in rows], checkpoint_sha256=sha256(checkpoint),
        inputs=input_hashes(groups),
    ))


def input_hashes(groups):
    return {group: hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            for group, rows in groups.items()}


def translate(model, tokenizer, groups, torch):
    predictions = []
    start_token = tokenizer.lang_code_to_id["fr_XX"]
    with torch.inference_mode():
        for group, rows in groups.items():
            lengths = [len(tokens) for tokens in tokenizer([row["en"] for row in rows],
                                                           truncation=False)["input_ids"]]
            pending = [i for i, length in enumerate(lengths) if length <= MAX_INPUT_TOKENS]
            pending.sort(key=lengths.__getitem__)
            outputs = {}
            for start in range(0, len(pending), INFERENCE_BATCH):
                indices = pending[start:start + INFERENCE_BATCH]
                inputs = tokenizer([rows[i]["en"] for i in indices], padding=True, return_tensors="pt")
                tokens = model.generate(**inputs, decoder_start_token_id=start_token, forced_bos_token_id=None,
                                        num_beams=1, max_new_tokens=MAX_OUTPUT_TOKENS)
                outputs.update(zip(indices, tokenizer.batch_decode(tokens, skip_special_tokens=True), strict=True))
            for index, row in enumerate(rows):
                output = outputs.get(index, "").strip()
                predictions.append(dict(id=row["id"], group=group, output=output,
                                        error=None if output else
                                        ("input_too_long" if index not in outputs else "empty_generation")))
            print(f"mBART {group} · {sum(bool(text.strip()) for text in outputs.values())}/{len(rows)} translations",
                  flush=True)
    return predictions


def evaluate(args, groups):
    import torch
    from safetensors.torch import load_file

    checkpoint = args.out / CHECKPOINT
    training = json.loads((args.out / "seq2seq-training.json").read_text())
    if training["checkpoint_sha256"] != sha256(checkpoint) or training["inputs"] != input_hashes(groups):
        raise ValueError("The checkpoint and evaluation splits must match the training manifest")
    french = {}
    if args.references:
        refs = read_sense_csv(args.references, ("id", "fr"))
        french = {row["id"]: row["fr"] for row in refs}
        if (len(refs) != len(french) or set(french) != {row["id"] for row in groups.get("written", [])}
                or not all(text.strip() for text in french.values())):
            raise ValueError("Expected one nonempty French reference per written diagnostic input")
    model, tokenizer = open_model(args)
    parameters = load_file(checkpoint)
    if model.load_state_dict(parameters, strict=False).unexpected_keys:
        raise ValueError("The fine-tuned weights do not match mBART-25")
    model.eval()
    torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    predictions = translate(model, tokenizer, groups, torch)
    scores = {}
    for group, rows in groups.items():
        outputs = [row for row in predictions if row["group"] == group]
        assert [row["id"] for row in outputs] == [row["id"] for row in rows]
        if group in {"development", "general"}:
            scores[group] = translation_metrics(outputs, [row["fr"] for row in rows])
        elif group in {"written", "paraphrased"} and french:
            scores[group] = {}
            for sense in ("all", "figurative", "literal"):
                subset = [out for row, out in zip(rows, outputs) if sense == "all" or row["sense"] == sense]
                if subset:
                    scores[group][sense] = translation_metrics(subset, [french[row["id"]] for row in subset])
        else:
            scores[group] = dict(inputs=len(rows), outputs=sum(bool(row["output"]) for row in outputs))
    write_rows(args.out / "seq2seq-predictions.jsonl", predictions)
    write_json(args.out / "seq2seq-results.json", dict(
        scores=scores, model=MODEL, revision=REVISION, checkpoint_sha256=sha256(checkpoint),
        inputs=input_hashes(groups), references_sha256=sha256(args.references) if args.references else None,
        num_beams=1, max_input_tokens=MAX_INPUT_TOKENS, max_output_tokens=MAX_OUTPUT_TOKENS,
        inference_precision="dynamic int8 linear layers",
    ))


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate the direct mBART-25 baseline for System 5")
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--study", type=Path, default=Path("data/study"))
    parser.add_argument("--out", type=Path, default=Path("data/study/amr-seq2seq"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/models/huggingface"))
    parser.add_argument("--train-pairs", type=int, default=256)
    parser.add_argument("--idiom-csv", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--paraphrases", type=Path)
    args = parser.parse_args()
    if args.train_pairs < 1:
        parser.error("--train-pairs must be positive")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    groups = load_inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    {"fit": fit, "evaluate": evaluate}[args.stage](args, groups)


if __name__ == "__main__":
    main()
