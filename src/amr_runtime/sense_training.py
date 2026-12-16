"""Runs inside the AMR container for amr_train_sense.py. Builds candidate graph targets,
fine-tunes the parser on sense-flagged English, and evaluates correct, missing, and swapped
flags."""
import json
import sys
from pathlib import Path

import torch
from amrlib.models.parse_xfm.penman_serializer import PenmanSerializer
from safetensors.torch import load_file, save_file

from worker import load_parser, translate

MODELS = Path("/models")
CHECKPOINT = Path("/pilot/sense-parser.safetensors")
SEED = 42
EPOCHS = 3
BATCH_SIZE = 4
LEARNING_RATE = 0.0003


def flag_input(english, sense):
    """Prefix the English with its sense, as in "Figurative sense: ...", unless sense is None."""
    return f"{sense.capitalize()} sense: {english}" if sense else english


def targets(rows):
    """Parse each row's target_en into a candidate graph for manual review."""
    parser = load_parser(MODELS, beams=2)
    graphs = parser.parse_sents([row["target_en"] for row in rows],
                                add_metadata=False, disable_progress=False)
    return [dict(row, graph=graph) for row, graph in zip(rows, graphs, strict=True)]


def graph_batch(parser, batch):
    sentences = [flag_input(row["en"], row["sense"]) for row in batch]
    serialized = [PenmanSerializer(row["graph"]).get_graph_string() for row in batch]
    inputs = parser.tokenizer(sentences, padding=True, return_tensors="pt")
    targets = parser.tokenizer(text_target=serialized, padding=True, return_tensors="pt")
    if inputs["input_ids"].shape[1] > parser.max_sent_len or targets["input_ids"].shape[1] > parser.max_graph_len:
        raise ValueError("A training example exceeds the parser checkpoint's token limits")
    inputs["labels"] = targets["input_ids"].masked_fill(targets["attention_mask"].eq(0), -100)
    return inputs


def loss_for_split(model, batches):
    model.eval()
    total_loss = 0
    total_tokens = 0
    with torch.inference_mode():
        for batch in batches:
            tokens = batch["labels"].ne(-100).sum().item()
            total_loss += model(**batch, use_cache=False).loss.item() * tokens
            total_tokens += tokens
    return total_loss / total_tokens


def fit(rows):
    """Fine-tune the query and value weights of the last two decoder cross-attention blocks.

    Saves the epoch with the lowest development loss to CHECKPOINT and returns the training
    record.
    """
    parser = load_parser(MODELS)
    model = parser.model
    model.requires_grad_(False)
    trainable = {}
    for name, param in model.named_parameters():
        if name.startswith(("decoder.block.10.", "decoder.block.11.")) and name.endswith(
            ("EncDecAttention.q.weight", "EncDecAttention.v.weight")
        ):
            param.requires_grad_(True)
            trainable[name] = param
    if len(trainable) != 4:
        raise ValueError("Could not find the four expected T5 decoder attention weights")
    train = [row for row in rows if row["split"] == "train"]
    dev = [row for row in rows if row["split"] == "development"]
    if not train or not dev or len(train) + len(dev) != len(rows):
        raise ValueError("Expected training and development rows")
    dev_batches = [graph_batch(parser, dev[start:start + BATCH_SIZE])
                   for start in range(0, len(dev), BATCH_SIZE)]
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=LEARNING_RATE)
    rng = torch.Generator().manual_seed(SEED)
    baseline = loss_for_split(model, dev_batches)
    print(f"Baseline development loss: {baseline:.4f}", file=sys.stderr, flush=True)
    best = float("inf")
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train), generator=rng).tolist()
        losses = []
        for start in range(0, len(order), BATCH_SIZE):
            batch = graph_batch(parser, [train[index] for index in order[start:start + BATCH_SIZE]])
            optimizer.zero_grad()
            loss = model(**batch, use_cache=False).loss
            if not torch.isfinite(loss):
                raise ValueError("The training loss is not finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0)
            optimizer.step()
            losses.append(loss.item())
        validation = loss_for_split(model, dev_batches)
        metrics = dict(epoch=epoch, train_loss=sum(losses) / len(losses), development_loss=validation)
        history.append(metrics)
        print(json.dumps(metrics), file=sys.stderr, flush=True)
        if validation < best:
            temporary = CHECKPOINT.with_suffix(".tmp")
            save_file({name: param.detach().cpu().contiguous() for name, param in trainable.items()}, temporary)
            temporary.replace(CHECKPOINT)
            best, selected = validation, epoch
    return dict(baseline_development_loss=baseline, history=history, selected_epoch=selected,
                batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, seed=SEED,
                trainable_parameters=sum(param.numel() for param in trainable.values()))


def evaluate(rows):
    """Translate each test row with its correct sense flag, no flag, and the swapped flag."""
    parser = load_parser(MODELS)
    weights = load_file(CHECKPOINT)
    result = parser.model.load_state_dict(weights, strict=False)
    if result.unexpected_keys or len(weights) != 4:
        raise ValueError("The fine-tuned weights do not match the parser")
    inputs = [dict(id=row["id"], group=group, en=flag_input(row["en"], sense))
              for row in rows for group, sense in (
                  ("trained_correct_flag", row["sense"]),
                  ("trained_no_flag", None),
                  ("trained_swapped_flag", "figurative" if row["sense"] == "literal" else "literal"),
              )]
    return translate(MODELS, parser, inputs)


def main():
    torch.manual_seed(SEED)
    actions = {"targets": targets, "fit": fit, "evaluate": evaluate}
    rows = [json.loads(line) for line in sys.stdin]
    result = actions[sys.argv[1]](rows)
    print("AMR_RESULT " + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
