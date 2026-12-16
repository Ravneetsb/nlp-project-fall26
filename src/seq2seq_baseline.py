"""Direct baseline for System 5: fine-tune mBART-25 on UN English-French pairs and translate the
same evaluation inputs as the AMR pipeline."""
import argparse
import hashlib
import heapq
import json
import os
import random
import time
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
CUDA_TARGET_TOKENS_PER_MICROBATCH = 1536
LEARNING_RATE = 0.0003
CHECKPOINT = "seq2seq-weights.safetensors"
RESUME_STATE = "seq2seq-resume.pt"


def load_inputs(args):
    """Load the frozen UN splits and TIDE diagnostic, plus the written idiom test and its
    figurative paraphrases when given."""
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
    """Pick `count` memory pairs for the CPU pilot in a fixed seeded order.

    Skips evaluation documents and English, duplicates, and pairs outside 5-40 English or 5-48
    French words.
    """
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


def full_training_sample(path, groups):
    """Return every eligible memory pair in seeded order for the full run.

    Sorting each block of 1,024 pairs by length reduces padding while keeping the blocks shuffled.
    """
    held_out = {normalized(row["en"]) for rows in groups.values() for row in rows}
    held_out_documents = {row.get("document") for rows in groups.values() for row in rows}
    sample = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            source = normalized(row["en"])
            if (row["document"] not in held_out_documents and source
                    and source not in held_out and row["fr"].strip()):
                sample.append({field: row[field] for field in ("id", "en", "fr")})
    random.Random(SEED).shuffle(sample)
    for start in range(0, len(sample), 1024):
        sample[start:start + 1024] = sorted(sample[start:start + 1024],
                                           key=lambda row: max(len(row["en"]), len(row["fr"])))
    return sample


def open_model(args):
    import torch
    from transformers import MBartForConditionalGeneration, MBartTokenizerFast

    options = dict(revision=REVISION, cache_dir=args.cache_dir)
    tokenizer = MBartTokenizerFast.from_pretrained(MODEL, src_lang="en_XX", tgt_lang="fr_XX", **options)
    if args.device == "cuda":
        options.update(torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = MBartForConditionalGeneration.from_pretrained(MODEL, **options)
    return model.to(args.device), tokenizer


def backward_batch(model, inputs, device, torch):
    """Accumulate gradients for one batch and return its token-weighted loss.

    On CUDA the batch is split into microbatches of about CUDA_TARGET_TOKENS_PER_MICROBATCH padded
    label tokens. Weighting each loss by its share of label tokens keeps the gradient equal to a
    single full-batch step.
    """
    labels = inputs["labels"]
    token_counts = labels.ne(-100).sum(dim=1).tolist()
    total_tokens = sum(token_counts)
    rows = len(token_counts)
    microbatch = CUDA_TARGET_TOKENS_PER_MICROBATCH // labels.shape[1] if device == "cuda" else rows
    loss_total = 0
    for start in range(0, rows, microbatch):
        end = start + microbatch
        batch = {key: value[start:end].to(device) for key, value in inputs.items()}
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = model(**batch, use_cache=False).loss * (sum(token_counts[start:end]) / total_tokens)
        loss.backward()
        loss_total = loss_total + loss.detach()
    if not torch.isfinite(loss_total):
        raise ValueError("mBART training loss is not finite")
    return loss_total.item()


def fit(args, groups):
    """Fine-tune the query and value weights of the last two decoder cross-attention blocks.

    Trains for one epoch and writes the weights and seq2seq-training.json. The full run also
    saves resumable state every --checkpoint-every batches.
    """
    import torch
    from safetensors.torch import save_file

    path = args.study / "memory.jsonl"
    checkpoint = args.out / CHECKPOINT
    manifest_path = args.out / "seq2seq-training.json"
    resume_path = args.out / RESUME_STATE
    if resume_path.exists() and not args.resume:
        raise ValueError(f"Existing training state in {args.out}. Use --resume or choose a new output directory.")
    if args.resume and not resume_path.exists():
        raise ValueError(f"No training state to resume in {args.out}")
    if args.all_training_pairs and not args.resume and (manifest_path.exists() or checkpoint.exists()):
        raise ValueError(f"Existing baseline in {args.out}. Use a new output directory for the full sample.")
    rows = full_training_sample(path, groups) if args.all_training_pairs else sample_training(path, groups, args.train_pairs)
    if not rows:
        raise ValueError("No eligible UN training pairs remain after excluding the evaluation data")
    config = dict(
        model=MODEL, revision=REVISION, seed=SEED, batch_size=args.batch_size, learning_rate=LEARNING_RATE,
        epochs=1, inputs=input_hashes(groups), training_sample="full" if args.all_training_pairs else "pilot",
        training_pairs=len(rows), corpus_sha256=sha256(path), device=args.device,
        training_precision="bfloat16" if args.device == "cuda" else "float32",
        training_max_tokens=MAX_INPUT_TOKENS if args.all_training_pairs else None,
        cuda_target_tokens_per_microbatch=CUDA_TARGET_TOKENS_PER_MICROBATCH if args.device == "cuda" else None,
    )
    print(f"mBART training on {len(rows):,} UN pairs · {args.device} · batch {args.batch_size}", flush=True)
    model, tokenizer = open_model(args)
    model.requires_grad_(False)
    parameters = {}
    for name, parameter in model.named_parameters():
        if name.startswith(("model.decoder.layers.10.", "model.decoder.layers.11.")) and name.endswith(
            ("encoder_attn.q_proj.weight", "encoder_attn.v_proj.weight")
        ):
            # Trainable weights stay float32 even when the rest of the model runs in bfloat16.
            parameter.data = parameter.float()
            parameters[name] = parameter.requires_grad_(True)
    if len(parameters) != 4:
        raise ValueError("Expected four query and value weight matrices from mBART-25")
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=LEARNING_RATE)
    model.train()
    history = []
    next_row = 0
    if args.resume:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume requires the original training data, evaluation splits, device, and batch size")
        with torch.no_grad():
            for name, weight in parameters.items():
                weight.copy_(state["weights"][name])
        optimizer.load_state_dict(state["optimizer"])
        history, next_row = state["losses"], state["next_row"]
        torch.set_rng_state(state["cpu_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resuming at {next_row:,}/{len(rows):,} pairs", flush=True)

    started = time.monotonic()
    batch_size = args.batch_size
    length_options = dict(truncation=True, max_length=MAX_INPUT_TOKENS) if args.all_training_pairs else {}
    for start in range(next_row, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        inputs = tokenizer([row["en"] for row in batch], text_target=[row["fr"] for row in batch],
                           padding=True, return_tensors="pt", **length_options)
        inputs["labels"] = inputs["labels"].masked_fill(inputs["labels"].eq(tokenizer.pad_token_id), -100)
        optimizer.zero_grad()
        history.append(backward_batch(model, inputs, args.device, torch))
        torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0)
        optimizer.step()
        done = start + len(batch)
        if start == next_row or len(history) % args.log_every == 0 or done == len(rows):
            rate = (done - next_row) / (time.monotonic() - started)
            print(f"mBART {done:,}/{len(rows):,} · loss {history[-1]:.3f} · {rate:.1f} pairs/s", flush=True)
        if args.all_training_pairs and (len(history) % args.checkpoint_every == 0 or done == len(rows)):
            temporary = resume_path.with_suffix(".tmp")
            torch.save(dict(config=config, losses=history, next_row=done, optimizer=optimizer.state_dict(),
                            weights={name: weight.detach().cpu() for name, weight in parameters.items()},
                            cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if args.device == "cuda" else None), temporary)
            temporary.replace(resume_path)
    temporary = checkpoint.with_suffix(".tmp")
    save_file({name: weight.detach().cpu().contiguous() for name, weight in parameters.items()}, temporary)
    temporary.replace(checkpoint)
    write_json(manifest_path, config | dict(
        losses=history, trainable_parameters=sum(p.numel() for p in parameters.values()),
        training_ids=[row["id"] for row in rows], checkpoint_sha256=sha256(checkpoint),
    ))
    resume_path.unlink(missing_ok=True)


def input_hashes(groups):
    return {group: hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            for group, rows in groups.items()}


def translate(model, tokenizer, groups, torch):
    """Greedy-decode each group in length-sorted batches.

    Inputs longer than MAX_INPUT_TOKENS are skipped and recorded as input_too_long.
    """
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
                inputs = tokenizer([rows[i]["en"] for i in indices], padding=True,
                                   return_tensors="pt").to(model.device)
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
    """Translate every group with the trained weights and score them.

    Dev and test are always scored, and the written groups only with --references. Raises
    unless the checkpoint and inputs match the training manifest. CPU runs quantize linear
    layers to int8.
    """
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
    if args.device == "cpu":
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
        inference_precision="bfloat16" if args.device == "cuda" else "dynamic int8 linear layers",
    ))


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate the direct mBART-25 baseline for System 5")
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("--study", type=Path, default=Path("data/study"))
    parser.add_argument("--out", type=Path, help="Run directory for checkpoints, predictions, and scores")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/models/huggingface"))
    sample = parser.add_mutually_exclusive_group()
    sample.add_argument("--train-pairs", type=int, default=256)
    sample.add_argument("--all-training-pairs", action="store_true", help="Use the full eligible UN memory sample")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, help="Training batch size (CPU default 4, CUDA default 32)")
    parser.add_argument("--checkpoint-every", type=int, default=250, help="Save full-run state every N batches")
    parser.add_argument("--log-every", type=int, help="Report training progress every N batches")
    parser.add_argument("--resume", action="store_true", help="Continue a full training run from its latest checkpoint")
    parser.add_argument("--idiom-csv", type=Path)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--paraphrases", type=Path)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 32 if args.device == "cuda" else TRAIN_BATCH
    if args.log_every is None:
        args.log_every = 100 if args.all_training_pairs else 8
    if min(args.train_pairs, args.batch_size, args.checkpoint_every, args.log_every) < 1:
        parser.error("Pair counts, batch sizes, and batch intervals must be positive")
    if args.resume and (args.stage != "fit" or not args.all_training_pairs):
        parser.error("--resume requires fit --all-training-pairs")
    if args.out is None:
        args.out = Path("data/study/amr-seq2seq-full" if args.all_training_pairs else "data/study/amr-seq2seq")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    if args.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        parser.error("CUDA with bfloat16 support is required. Check the NVIDIA driver and CUDA-enabled PyTorch.")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    groups = load_inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    {"fit": fit, "evaluate": evaluate}[args.stage](args, groups)


if __name__ == "__main__":
    main()
