# English–French idiom translation pilot

The study measures how English–French machine translation handles idioms. Each system translates held-out UN Parallel Corpus segments and idiom test sets with figurative and literal uses.

- **System 3** retrieves French from a BM25 translation memory built on the UN corpus.
- **System 4** prompts GPT-4.1 mini through OpenRouter, with and without three examples. Running this system requires an OpenRouter API key. Set `OPENROUTER_API_KEY` in your shell or in an untracked `.env` file.
- **System 5** translates through an Abstract Meaning Representation (AMR) graph and is compared with a direct mBART-25 baseline.

The study compares direct and glossary-guided Marian on the same English inputs. Direct Marian translates the original sentence, and the glossary-guided condition uses Idiomatch and a bilingual glossary to guide French decoding. The combined runner also evaluates automatic English idiom rewrites before translation with Marian or the LLM. [Marian run instructions](usage.md#compare-direct-and-glossary-guided-marian)

[usage.md](usage.md) lists the commands for every system. [docs/results.md](docs/results.md) summarizes the findings, and [docs/scores.md](docs/scores.md) has every scored configuration.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/idiom_study/` | Main CLI (`python -m idiom_study`): corpus preparation, translation memory, LLM and Marian inference, AMR translation, review sheets, and scoring |
| `src/amr_runtime/` | Podman image and in-container workers for AMR parsing, French generation, and parser fine-tuning |
| `src/reproduce_split.py` | Rebuilds the original evaluation split and checks its hashes |
| `src/seq2seq_baseline.py` | Direct mBART-25 baseline for System 5 |
| `src/amr_train_sense.py` | Sense-conditioned AMR parser fine-tuning |
| `src/direct_marian.py`, `src/glossary_guided_marian.py` | Direct and glossary-guided Marian translation |
| `src/find_idioms.py` | Optional Idiomatch sampler for the English UN corpus |
| `data/shared/` | Small datasets tracked in git (below) |
| `data/` (other folders) | Local only and ignored by git: `en-fr/` UN corpus, `idioms/` MAGPIE and TIDE, `models/`, `study/` run outputs, `reproduced-split/` |
| `docs/` | Results, score tables, the human review sheet, and the Marian experiment plans |

Tracked datasets in `data/shared/`:

- `test-set.csv`: the 200 held-out UN test segments with their French references.
- `idiom-test-set.csv`: 40 written sentences, 20 figurative and 20 literal, with idiom, sense, and intended meaning.
- `amr-sense-test.csv`: the same 40 inputs, with contextual English paraphrases for the figurative rows.
- `amr-training-paraphrases.csv`: English paraphrases of TIDE figurative sentences, used for AMR parser training targets.
- `idioms.tsv`: Idiomatch hits from `src/find_idioms.py` on a 1,000,000-line year-balanced sample of the English UN corpus.
- `glossary.tsv`: French equivalents used by glossary-guided Marian.

The original Marian comparison is in [data/shared/results/marian/](data/shared/results/marian/). Its archived inputs are in [data/shared/archive/marian/](data/shared/archive/marian/).

Links from `docs/` into `data/study/` resolve only in a checkout that has the local run outputs.

## Day 1 · Prepare the corpus

Install uv and put the three UN v1.0 English–French files (`.en`, `.fr`, and `.ids`) under `data/en-fr/`. The pipeline reads them in lockstep. It assigns whole documents to splits before sampling proportionally by year. The corpus manifest records the counts and file hashes.

```sh
uv sync --locked
mkdir -p data/idioms
curl -fL https://raw.githubusercontent.com/hslh/magpie-corpus/7fa677b82b9a772dfa54bbdd0fb414412d73db3b/MAGPIE_filtered_split_typebased.jsonl -o data/idioms/magpie.jsonl
curl -fL https://raw.githubusercontent.com/jaechan-repo/mt-ambiguity/master/TIDE.csv -o data/idioms/TIDE.csv
uv run --locked python -m idiom_study lexicon data/idioms/magpie.jsonl
uv run --locked python -m idiom_study prepare
uv run --locked python -m idiom_study memory
```

The memory command selects among nested 100k, 500k, and up-to-1M pair indexes using development chrF. It excludes exact normalized English overlaps with evaluation inputs. Use `--out data/pilot` before any subcommand to keep a separate run.

Give each bilingual reviewer a copy of `data/study/source-review.csv`. Review the random `audit` rows first, then the enriched `candidate` rows and ordinary `control` rows. Label each reviewed input `figurative`, `literal`, `ordinary`, or `uncertain`. For figurative and literal cases, enter the idiom type. For figurative cases, enter the intended English meaning. Flag mismatched or unusable French references as uncertain. Reconcile disagreements into `data/study/source-adjudicated.csv` and freeze the diagnostic set.

```sh
uv run --locked python -m idiom_study freeze data/study/source-adjudicated.csv --tide data/idioms/TIDE.csv
```

The audit's confirmed fraction describes reviewed lexical hits. It gives no estimate of missed idioms. If the UN sample falls below the agreed threshold, the freeze step adds a separate external TIDE diagnostic.

## Day 2 · Translate and score

Install the Marian extra. Set `OPENROUTER_API_KEY` to a dedicated key with a non-resetting limit of $5 or less. Use the same backend and settings for the smoke and test runs.

```sh
uv sync --locked --extra inference
uv run --locked --extra inference python -m idiom_study infer --smoke
uv run --locked --extra inference python -m idiom_study infer
uv run --locked python -m idiom_study review
uv run --locked python -m idiom_study score
```

If the hosted smoke test fails, start two local `llama-server` processes using the official Qwen2.5 3B and 1.5B Instruct Q4_K_M GGUFs. Use port 8080 and alias `qwen2.5-3b-instruct-q4_k_m` for translation, and port 8081 and alias `qwen2.5-1.5b-instruct-q4_k_m` for rewriting. Add `--backend local` to both inference commands and keep the model files fixed. [3B weights](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) · [1.5B weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)

Give each bilingual reviewer their own `reviewer-N.csv`. Keep `review-key.jsonl` private until scoring. Mark `adequate` as 1 if the output preserves the intended meaning, including a natural French paraphrase. Mark `literal_error` as 1 if an inappropriate word-for-word rendering changes the intended meaning. Count empty outputs as inadequate without a literalization error. Put register issues, wrong-sense rewrites, and representative errors in `notes`.

```sh
uv run --locked python -m idiom_study score --reviews data/study/reviewer-1.csv data/study/reviewer-2.csv
```

Report general UN SacreBLEU and chrF from `test-run-results.json`. Report bilingual accuracy, literalization, agreement, and paired changes for the UN and external diagnostics. Keep the corpus, memory-selection, audit, and test-run manifests with the results. The public UN text may have appeared in checkpoint pretraining. A document split controls access within this experiment.

### Run translation memory and OpenRouter independently

After corpus preparation, build and score the memory baseline.

```sh
uv run --locked python -m idiom_study memory
uv run --locked python -m idiom_study infer --memory-only
uv run --locked python -m idiom_study score --memory-only
```

For direct OpenRouter translation, use a funded key. The standalone runner pins GPT-4.1 mini to Azure and reserves cost against a $5 budget in the run directory’s `chat.sqlite` before each request. Keep that database when retrying or resuming. The manifest records reported charges and the amount reserved. If you keep the key in `.env`, load it with uv.

```sh
uv run --locked --env-file .env python -m idiom_study infer --llm-only --smoke
uv run --locked --env-file .env python -m idiom_study infer --llm-only
uv run --locked python -m idiom_study score --llm-only
```

The standalone runs save separate `memory-only-*` and `llm-only-*` outputs. Both score the same general UN test and include diagnostic predictions once the diagnostic set is frozen.

### Compare System 4 with and without examples

The few-shot run adds the same three English–French development pairs to each request and records them in the manifest. It uses the existing System 4 model, provider, and translation instruction.

```sh
uv run --locked --env-file .env python -m idiom_study infer --llm-few-shot --smoke
uv run --locked --env-file .env python -m idiom_study infer --llm-few-shot
uv run --locked python -m idiom_study score --llm-few-shot
```

`llm-few-shot-results.json` reports both conditions on the shared UN test set. The few-shot prediction file includes the separate idiom diagnostic outputs for bilingual review.

After running both systems on the frozen diagnostic set, generate blind sheets with `uv run --locked python -m idiom_study review --standalone`. In addition to `adequate` and `literal_error`, mark `appropriate_french_idiom` as 1 when the output uses a natural French idiom that fits the context and 0 otherwise. Score the two completed sheets together:

```sh
uv run --locked python -m idiom_study score --standalone --reviews data/study/reviewer-1.csv data/study/reviewer-2.csv
```

The idiom report separates figurative and literal cases by corpus and includes reviewer agreement and paired differences.

### Compare phrase queries for translation memory

After running `memory`, run `uv run --locked python -m idiom_study memory-ngrams` to compare four BM25 configurations with maximum n-gram lengths of one through four words. Each configuration includes all shorter n-grams. The command scores all four on the development and held-out UN sets and identifies the phrase variant with the highest development chrF.

The run directory contains `memory-ngrams-results.json` with scores, coverage, and lookup times, `memory-ngrams-predictions.jsonl` with the retrieved IDs and translations, and `memory-ngrams-diagnostic.jsonl` with the idiom diagnostic outputs for bilingual review.

For a shorter second review, run `uv run --locked python -m idiom_study review --standalone --second-review-pairs 4` after generating the full sheets. This creates `reviewer-2-short.csv` with both systems’ outputs for four matched TIDE pairs. Pass the short sheet as the second file in the scoring command. The report uses reviewer 1’s full set for system scores and the shared items for reviewer agreement.

Acknowledge the United Nations as the corpus source. See [the corpus paper](https://aclanthology.org/L16-1561/), [MAGPIE](https://aclanthology.org/2020.lrec-1.35/), and [TIDE](https://aclanthology.org/2023.findings-emnlp.302/).

## System 5 · Translate through a semantic graph

System 5 parses each English segment into Abstract Meaning Representation (AMR), then generates French from that graph. It adapts the semantic-pivot method in [Gao et al. (2026)](https://aclanthology.org/2026.slide-1.6/) using an [AMRLib parser](https://github.com/bjascob/amrlib-models) and [Fan and Gardent’s multilingual generator](https://github.com/facebookresearch/m-amr2text).

### Direct seq2seq baseline

The direct baseline fine-tunes the same mBART-25 checkpoint used by Gao et al. on aligned UN English–French text. English goes into the encoder and French comes directly from the decoder. The CPU pilot selects 256 pairs from the project's translation-memory partition, then updates the query and value weights in the final two decoder cross-attention blocks for one epoch. The paper used 640,000 pairs. See [Section 4.3 of Gao et al.](https://aclanthology.org/2026.slide-1.6.pdf#page=6).

```sh
uv sync --locked --extra inference
uv run --locked --extra inference python src/seq2seq_baseline.py fit \
  --idiom-csv data/shared/idiom-test-set.csv --paraphrases data/shared/amr-sense-test.csv
uv run --locked --extra inference python src/seq2seq_baseline.py evaluate \
  --idiom-csv data/shared/idiom-test-set.csv --paraphrases data/shared/amr-sense-test.csv \
  --references data/study/idiom-csv-rerun/draft-french-references.csv
```

The results and training manifest are in `data/study/amr-seq2seq/`. Both System 5 variants use the frozen UN and idiom test inputs. The written figurative comparison also uses the same 20 English paraphrases and draft French references. The project’s AMR and direct baseline use different training histories, so the comparison measures these two systems as implemented.

Set up the CPU runtime and download the published model files.

```sh
podman build -t localhost/idiom-amr:1 src/amr_runtime
mkdir -p data/models/amr
cd data/models/amr
curl -fLO https://github.com/bjascob/amrlib-models/releases/download/model_parse_t5-v0_2_0/model_parse_t5-v0_2_0.tar.gz
tar -xzf model_parse_t5-v0_2_0.tar.gz
for asset in m_amr_to_text.pt m_amr_to_text.spm dict.merge_source.txt dict.merge_target.txt; do
  curl -fLO "https://dl.fbaipublicfiles.com/amr_mtext/$asset"
done
cd ../../..
uv run --locked python -m idiom_study amr-translate --smoke
uv run --locked python -m idiom_study amr-translate
```

The first run also fetches the AMR parser’s base tokenizer from Hugging Face. The CPU parser uses greedy decoding and dynamically quantizes its linear layers to int8. Use `--models-dir` to point to a different model directory. The smoke run saves graphs and translations for five development segments and one probe for each sense of an idiom.

The full run saves scores in `amr-results.json`, development and test predictions in `amr-predictions.jsonl`, and idiom diagnostic outputs in `amr-diagnostic.jsonl`. Each prediction records whether the input exceeded the parser’s token limit. The manifest records checkpoint hashes and runtime versions. Review the diagnostic French for meaning preservation, literalization, and appropriate idiom use. Inspect the graph to locate where meaning was lost.

### AMR with literal and figurative flags

The sense experiment compares plain AMR with an English sense prefix such as `Figurative sense:`. The input CSV needs `id`, `en`, and `sense` (`literal` or `figurative`). To add a third condition, give each figurative input a contextual English rewrite in `paraphrase_en`. The paraphrase condition uses the original English for literal inputs. The experiment uses the diagnostic’s correct sense labels to measure what happens when the sense is supplied.

```sh
uv run --locked python -m idiom_study --out data/study/amr-sense amr-translate --sense-csv data/shared/amr-sense-test.csv
```

Add `--references PATH` to score against a French CSV with `id` and `fr` columns. The results separate figurative and literal inputs. The prediction file records the exact English text sent to the parser, its graph, and the French generated from that graph.

To train a parser to use the flag directly, fine-tune it on flagged English sentences paired with sense-correct AMR graphs. For figurative examples, obtain candidate graphs from contextual English paraphrases and review them for meaning preservation. For literal examples, use graphs that preserve the physical or compositional reading. Split training and evaluation by idiom type, then compare the trained parser with and without the flag. Use the same French generator for both.

### Train the sense-conditioned AMR parser

The CPU pilot uses 24 TIDE idiom types for training and six for development. The data loader checks for overlap with the current idiom test and the earlier TIDE diagnostic. Figurative graph targets come from contextual English paraphrases. Literal graph targets come from the original literal sentences.

```sh
podman build -t localhost/idiom-amr:1 src/amr_runtime
uv run --locked python src/amr_train_sense.py targets
```

Review the graphs in `data/study/amr-sense-training/target-candidates.jsonl`. Save the reviewed rows as `reviewed-targets.jsonl` in the same directory, editing the `graph` fields where needed.

```sh
uv run --locked python src/amr_train_sense.py fit
uv run --locked python src/amr_train_sense.py evaluate
```

Training selects the lowest development-loss checkpoint over three epochs. It updates the query and value weights in the final two decoder cross-attention blocks. Evaluation compares correct, absent, and swapped flags on the same 40 test sentences with the same French generator. The default reference file contains provisional French drafts. Use `--references` to select another reference file with the same test IDs.
