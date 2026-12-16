# English–French idiom translation pilot

How well do machine translation systems preserve the intended meaning of an
idiom? This study compares retrieval, direct translation, and translation
through a semantic graph on held-out United Nations sentences and diagnostic
sets with both figurative and literal uses.

## Systems

| System | What the study compares |
| --- | --- |
| **System 1 · Direct Marian** | Translates the original English sentence with Marian as the baseline for glossary guidance. |
| **System 2 · Glossary-guided Marian** | Uses Idiomatch to flag expressions and constrain Marian to glossary-supplied French forms. |
| **System 3 · Translation memory** | BM25 retrieval of aligned French sentences, using single words and progressively longer phrases in the English query. |
| **System 4 · Hosted LLM** | GPT-4.1 mini through OpenRouter, with zero or three translation examples. |
| **System 5 · AMR and mBART** | English → Abstract Meaning Representation (AMR) → French versus direct mBART-25 translation. The AMR runs also test sense labels and English paraphrases. |

The combined runner also tests automatic English rewrites before translation
with Marian or the LLM.

## Results

On the [200 held-out UN segments](data/shared/test-set.csv), GPT-4.1 mini
scored **39.87 SacreBLEU and 65.51 chrF** without examples, compared with
**39.41 and 65.34** with three examples. AMR scored **13.48 SacreBLEU and 47.73
chrF**, and direct mBART-25 trained on the full sample scored **12.18 and
34.65**. [Results summary](docs/results.md)

In the BM25 sweep, adding bigrams to the unigram queries raised held-out chrF
from **27.35 to 29.97**. [Translation memory
experiments](docs/results.md#translation-memory-experiments)

The [written idiom set](data/shared/idiom-test-set.csv) has 20 figurative and
20 literal sentences. Its automatic scores use provisional French references,
so they measure reference overlap. The [saved Marian
comparison](data/shared/results/marian/idiom-test-set.joined.csv) covers the
original 20 figurative items. See the [score tables](docs/scores.md) and the
project presentation slides for additional results.

## Get started

Install [uv](https://docs.astral.sh/uv/) and use Python 3.11–3.13. From the
repository root, install the project and list the available commands.

```sh
uv sync --locked
uv run --locked python -m idiom_study --help
```

Use Python 3.11 for the standalone Marian comparison. System 5 runs AMR through
Podman. The [usage guide](usage.md) covers model downloads, smoke tests,
scoring, and bilingual review.

> [!IMPORTANT]
> System 4 requires an OpenRouter API key. Set `OPENROUTER_API_KEY` in your
> shell or in an untracked `.env` file. The combined OpenRouter runner also
> requires a dedicated key with a non-resetting limit of $5 or less.

## Prepare the corpus

Place `UNv1.0.en-fr.en`, `UNv1.0.en-fr.fr`, and `UNv1.0.en-fr.ids` in
`data/en-fr/`. To reproduce the original study, use a fresh output directory
with the [split reproduction command](usage.md#prepare-the-evaluation-splits).
To build a new split, download MAGPIE and TIDE, then generate the lexicon and
corpus samples.

```sh
mkdir -p data/idioms
curl -fL https://raw.githubusercontent.com/hslh/magpie-corpus/7fa677b82b9a772dfa54bbdd0fb414412d73db3b/MAGPIE_filtered_split_typebased.jsonl -o data/idioms/magpie.jsonl
curl -fL https://raw.githubusercontent.com/jaechan-repo/mt-ambiguity/master/TIDE.csv -o data/idioms/TIDE.csv
uv run --locked python -m idiom_study lexicon data/idioms/magpie.jsonl
uv run --locked python -m idiom_study prepare
```

The pipeline assigns whole UN documents to splits before sampling by year. Have
reviewers label the English inputs in `data/study/source-review.csv` as
figurative, literal, ordinary, or uncertain. Record the idiom type for
figurative and literal uses, and the intended meaning for figurative uses. Save
the reconciled labels as `data/study/source-adjudicated.csv` and freeze the
diagnostic set. The freeze step adds a separate TIDE diagnostic when the UN
sample has too few figurative examples or idiom types.

```sh
uv run --locked python -m idiom_study freeze data/study/source-adjudicated.csv --tide data/idioms/TIDE.csv
```

The study uses the [United Nations Parallel
Corpus](https://aclanthology.org/L16-1561/),
[MAGPIE](https://aclanthology.org/2020.lrec-1.35/), and
[TIDE](https://aclanthology.org/2023.findings-emnlp.302/). The AMR pipeline
adapts the semantic-pivot approach of [Gao et al.
(2026)](https://aclanthology.org/2026.slide-1.6/).

## Translate and score

- [Build and score the BM25 translation memory](usage.md#system-3--bm25-translation-memory)
- [Run the zero- and few-shot OpenRouter comparison](usage.md#system-4--openrouter-translation)
- [Run AMR and the direct mBART baseline](usage.md#system-5--amr-and-direct-mbart)
- [Compare direct and glossary-guided Marian](usage.md#compare-direct-and-glossary-guided-marian)
- [Generate and score bilingual review sheets](usage.md#generate-and-score-human-review-sheets)

For the [combined rewrite
experiment](usage.md#run-marian-and-the-automatic-rewrite-comparison), you can
use local Qwen models. Start two `llama-server` processes with the Q4_K_M GGUF
weights. Use port 8080 and alias `qwen2.5-3b-instruct-q4_k_m` for translation,
and port 8081 and alias `qwen2.5-1.5b-instruct-q4_k_m` for rewriting. Add
`--backend local` to both the smoke and full inference commands. [3B
weights](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) · [1.5B
weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Study CLI, standalone translation and evaluation scripts, and the AMR Podman runtime. |
| [`data/shared/`](data/shared/) | Tracked test sets, idiom matches, AMR paraphrases, and the Marian glossary. |
| [`data/shared/results/marian/`](data/shared/results/marian/) | Saved direct and glossary-guided predictions. [Original inputs](data/shared/archive/marian/) |
| [`docs/`](docs/) | Results, score tables, and review examples. |
| `data/study/` | Local run outputs. Some links in the results docs point to these files and resolve after the corresponding runs. |
