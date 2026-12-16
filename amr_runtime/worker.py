"""Runs inside the AMR container. Parses English JSON lines from stdin with amrlib, generates
French with the m-amr2text fairseq model, and prints one `AMR_RESULT <json>` line."""
import json
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import amrlib
import penman
import sentencepiece
import torch


def linearize(graph):
    """Flatten a PENMAN graph into the generator's bracketed token format.

    Variables become their concepts, sense suffixes such as -01 are dropped, and quotes are
    stripped from constants.
    """
    tree = penman.parse(graph)
    concepts = penman.decode(graph).instances()
    labels = {node.source: re.sub(r"-\d{2}$", "", node.target) for node in concepts}

    def visit(node):
        variable, branches = node
        tokens = ["(", labels[variable]]
        for role, value in branches[1:]:
            tokens.extend((":", role[1:]))
            if isinstance(value, tuple):
                tokens.extend(visit(value))
            else:
                tokens.append(labels.get(value, value).strip('"'))
        return [*tokens, ")"]

    return " ".join(visit(tree.node))


def generate(models, graphs):
    """Generate French for linearized graphs and return {graph index: text}.

    An index is missing when fairseq produced no hypothesis for that graph.
    """
    if not graphs:
        return {}
    processor = sentencepiece.SentencePieceProcessor(model_file=str(models / "m_amr_to_text.spm"))
    # The leading language token selects French from the multilingual generator.
    data = "".join(f"fr_token {graph}\n" for graph in graphs)
    result = subprocess.run(
        ["fairseq-interactive", str(models), "--path", str(models / "m_amr_to_text.pt"),
         "--source-lang", "merge_source", "--target-lang", "merge_target", "--beam", "5",
         "--nbest", "1", "--batch-size", "8", "--buffer-size", "32", "--cpu",
         "--model-overrides", '{"checkpoint_activations": True}'],
        input=data, capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr + result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    translations = {}
    for line in result.stdout.splitlines():
        if line.startswith("H-"):
            index, _, pieces = line.split("\t", 2)
            translations[int(index[2:])] = processor.decode(pieces.split()).strip()
    return translations


def load_parser(models, *, beams=1):
    return amrlib.load_stog_model(
        model_dir=str(models / "model_parse_t5-v0_2_0"), device="cpu", batch_size=8, num_beams=beams,
    )


def translate(models, parser, rows):
    """Parse rows to AMR, generate French, and return predictions with runtime versions.

    Quantizes the parser's linear layers to int8 in place for CPU speed. Unparseable graphs get
    error invalid_amr, and input_truncated marks inputs over the parser's token limit.
    """
    torch.ao.quantization.quantize_dynamic(parser.model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    outputs = []
    inputs = []
    sentences = [row["en"] for row in rows]
    lengths = [len(ids) for ids in parser.tokenizer(sentences, truncation=False)["input_ids"]]
    graphs = parser.parse_sents(sentences, add_metadata=False, disable_progress=False)
    if len(graphs) != len(rows):
        raise ValueError("AMR parser returned an unexpected number of graphs")
    for row, graph, length in zip(rows, graphs, lengths):
        output = dict(id=row["id"], group=row["group"], graph=graph, output="", error=None,
                      input_truncated=length > parser.max_sent_len)
        outputs.append(output)
        try:
            if not graph:
                raise ValueError("Empty AMR graph")
            graph_input = linearize(graph)
        except (penman.PenmanError, ValueError, IndexError, KeyError):
            output["error"] = "invalid_amr"
            continue
        inputs.append((output, graph_input))
    translations = generate(models, [graph for _, graph in inputs])
    for index, (output, _) in enumerate(inputs):
        output["output"] = translations.get(index, "")
        if not output["output"]:
            output["error"] = "empty_generation"
    runtime = {name: version(name) for name in ("torch", "transformers", "fairseq", "amrlib", "sentencepiece", "penman")}
    return dict(runtime=runtime, predictions=outputs)


def main():
    torch.manual_seed(1)
    models = Path("/models")
    rows = [json.loads(line) for line in sys.stdin]
    result = translate(models, load_parser(models), rows)
    print("AMR_RESULT " + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
