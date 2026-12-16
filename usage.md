# Run the English–French idiom study

Run the commands from the repository root. Install uv and use Python 3.11–3.13. System 5's AMR pipeline also requires Podman.

```sh
uv sync --locked
uv run --locked python -m idiom_study --help
```

The main CLI reads and writes `data/study/` by default. For another run directory, put `--out PATH` before the subcommand and use that path for every step of the run.

## Prepare the evaluation splits

Place the three aligned UN Parallel Corpus v1.0 files in `data/en-fr/`: `UNv1.0.en-fr.en`, `UNv1.0.en-fr.fr`, and `UNv1.0.en-fr.ids`. If you already have `dev.jsonl`, `test.jsonl`, `diagnostic.jsonl`, and `memory.jsonl` in the study directory, use those files for the runs below.

To reproduce the original split, use a new output directory. The script fetches MAGPIE and TIDE when needed and checks the corpus and split hashes.

```sh
uv run --locked python reproduce_split.py --corpus data/en-fr --out data/study
```

The original split has 100 UN development segments and 200 held-out UN test segments. The TIDE diagnostic and the written `data/shared/idiom-test-set.csv` are separate evaluation inputs. The standard `score` command computes SacreBLEU, chrF, and token F1 against the French references in `test.jsonl`. The written test needs its own French references for automatic scoring.

To build a new split with bilingual source labels, follow the corpus preparation steps in [README.md](README.md#day-1--prepare-the-corpus). The commands for that workflow are `lexicon`, `prepare`, and `freeze`.

## System 3 · BM25 translation memory

Build the translation memory, run the single-word BM25 baseline, and compare query widths from one through four words.

```sh
uv run --locked python -m idiom_study memory
uv run --locked python -m idiom_study infer --memory-only
uv run --locked python -m idiom_study score --memory-only
uv run --locked python -m idiom_study memory-ngrams
```

Read `memory-only-results.md` for the baseline and `memory-ngrams-results.json` for the development and held-out results at each width. `memory-ngrams-diagnostic.jsonl` contains translations of the frozen idiom diagnostic set.

## System 4 · OpenRouter translation

Set `OPENROUTER_API_KEY` in your shell or in an untracked `.env` file. The hosted standalone runner uses GPT-4.1 mini through Azure and records spending against a $5 run budget in `chat.sqlite`. Keep that file when resuming. If the key is in your shell, omit `--env-file .env`.

```sh
uv run --locked --env-file .env python -m idiom_study infer --llm-only --smoke
uv run --locked --env-file .env python -m idiom_study infer --llm-only
uv run --locked python -m idiom_study score --llm-only

uv run --locked --env-file .env python -m idiom_study infer --llm-few-shot --smoke
uv run --locked --env-file .env python -m idiom_study infer --llm-few-shot
uv run --locked python -m idiom_study score --llm-few-shot
```

The few-shot run supplies three development examples. `llm-few-shot-results.md` compares the two runs on the same held-out UN segments. Their diagnostic translations are in the corresponding prediction JSONL files.

## System 5 · AMR and direct mBART

### Translate through AMR

Build the CPU runtime and download the English parser and French generator.

```sh
podman build -t localhost/idiom-amr:1 amr_runtime
mkdir -p data/models/amr
(
  cd data/models/amr
  curl -fLO https://github.com/bjascob/amrlib-models/releases/download/model_parse_t5-v0_2_0/model_parse_t5-v0_2_0.tar.gz
  tar -xzf model_parse_t5-v0_2_0.tar.gz
  for asset in m_amr_to_text.pt m_amr_to_text.spm dict.merge_source.txt dict.merge_target.txt; do
    curl -fLO "https://dl.fbaipublicfiles.com/amr_mtext/$asset"
  done
)
uv run --locked python -m idiom_study amr-translate --smoke
uv run --locked python -m idiom_study amr-translate
```

The first run also fetches the parser tokenizer. Use `--models-dir PATH` after `amr-translate` to select a different model directory. The full run writes `amr-results.json`, `amr-predictions.jsonl`, and `amr-diagnostic.jsonl` in the study directory.

### Compare literal and figurative flags

The sense CSV needs `id`, `en`, and `sense` (`literal` or `figurative`). Use `data/shared/idiom-test-set.csv` to compare plain input with sense-prefixed input. Use `data/shared/amr-sense-test.csv` to also compare contextual English paraphrases for the figurative rows. With `--references`, supply a CSV containing one `id,fr` reference per input. The example points to the study's draft French references in the local data directory. Use your own reference path if you keep them elsewhere.

```sh
uv run --locked python -m idiom_study --out data/study/amr-sense amr-translate \
  --sense-csv data/shared/amr-sense-test.csv \
  --references data/study/idiom-csv-rerun/draft-french-references.csv
```

Read `amr-sense-results.json` in the specified output directory. Omit `--references` to generate translations and report coverage.

### Train the sense-conditioned parser

Use the AMR image above. The commands read `data/idioms/TIDE.csv`, `data/shared/amr-training-paraphrases.csv`, and `data/shared/idiom-test-set.csv` by default. Get the study's TIDE file using the corpus preparation commands in [README.md](README.md#day-1--prepare-the-corpus).

```sh
uv run --locked python amr_train_sense.py targets
```

Review the graphs in `data/study/amr-sense-training/target-candidates.jsonl`. Save the reviewed rows as `reviewed-targets.jsonl` in the same directory, editing the `graph` fields as needed.

```sh
uv run --locked python amr_train_sense.py fit
uv run --locked python amr_train_sense.py evaluate \
  --references data/study/idiom-csv-rerun/draft-french-references.csv
```

`data/study/amr-sense-training/test-results.json` compares correct, omitted, and swapped flags.

### Train and evaluate the direct mBART baseline

The baseline trains on 256 UN sentence pairs by default. The first run downloads the mBART checkpoint. Both stages need the same study directory and evaluation inputs.

```sh
uv sync --locked --extra inference
uv run --locked --extra inference python seq2seq_baseline.py fit \
  --idiom-csv data/shared/idiom-test-set.csv --paraphrases data/shared/amr-sense-test.csv
uv run --locked --extra inference python seq2seq_baseline.py evaluate \
  --idiom-csv data/shared/idiom-test-set.csv --paraphrases data/shared/amr-sense-test.csv \
  --references data/study/idiom-csv-rerun/draft-french-references.csv
```

To run only on the frozen UN and TIDE inputs, omit the CSV options from both commands. Use `--study PATH` to read a different study directory. Predictions and scores are in `data/study/amr-seq2seq/`.

#### Train on the full UN sample with an RTX 5080

Install CUDA 12.8 PyTorch in a separate environment. `nvidia-smi` should list the GPU.

```sh
uv venv --python 3.13 data/models/mbart-cuda-venv
uv pip install --python data/models/mbart-cuda-venv/bin/python \
  --index https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128' \
  'transformers==4.55.4' 'sentencepiece==0.2.1' 'sacrebleu==2.6.0' \
  'pyahocorasick>=2.3.1' sacremoses
```

The full run trains the same four mBART attention weights for one epoch. It uses every eligible row in `memory.jsonl`, excludes overlaps with the evaluation inputs, and splits long batches into smaller GPU microbatches.

```sh
mbart_python=data/models/mbart-cuda-venv/bin/python
mbart_run=data/study/amr-seq2seq-full
"$mbart_python" seq2seq_baseline.py fit --device cuda --all-training-pairs \
  --out "$mbart_run" --checkpoint-every 100 \
  --idiom-csv data/shared/idiom-test-set.csv --paraphrases data/shared/amr-sense-test.csv
"$mbart_python" seq2seq_baseline.py evaluate --device cuda --out "$mbart_run" \
  --idiom-csv data/shared/idiom-test-set.csv --paraphrases data/shared/amr-sense-test.csv \
  --references data/study/idiom-csv-rerun/draft-french-references.csv
```

If interrupted after a checkpoint, rerun the same `fit` command with `--resume`. The run directory contains `seq2seq-training.json`, `seq2seq-predictions.jsonl`, and `seq2seq-results.json` after evaluation.

## Run Marian and the automatic rewrite comparison

Build the translation memory and freeze the diagnostic set first. Set `OPENROUTER_API_KEY` in the shell or use `--env-file .env` as above. The combined runner includes direct Marian (`marian`) and rewrite-then-translate Marian (`paraphrase_marian`) alongside the memory and LLM conditions.

```sh
uv run --locked --extra inference python -m idiom_study infer --smoke
uv run --locked --extra inference python -m idiom_study infer
uv run --locked python -m idiom_study score
```

Read `test-run-results.md` and `test-run-predictions.jsonl`. For local LLMs, see the two-server setup in [README.md](README.md#day-2--translate-and-score).

### Compare direct and glossary-guided Marian

Use the same CPU Marian checkpoint for both conditions. Glossary-guided Marian uses Idiomatch to find candidate expressions and [the study glossary](glossary.tsv) to constrain the French output. It falls back to ordinary decoding if a constraint cannot be satisfied. Use Python 3.11 for these commands. uv reads the dependencies declared in each script.

Run direct Marian on the held-out UN segments, then pass its output to the glossary-guided run.

```sh
uv run --python 3.11 direct_marian.py data/shared/test-set.csv \
  --out data/study/marian/un.direct.csv
uv run --python 3.11 glossary_guided_marian.py translate data/study/marian/un.direct.csv \
  --out data/study/marian/un.comparison.csv
```

`data/study/marian/un.comparison.scores.json` reports SacreBLEU, chrF, and coverage for both conditions against the same French references. To rescore that CSV without loading the model, run:

```sh
uv run --python 3.11 direct_marian.py --score-only data/study/marian/un.comparison.csv
```

Use the 40 written idiom sentences to compare how the two conditions handle figurative and literal uses. This input has no French references. The `--add-fr` flag puts each system's predictions in a new `fr` column. Join the outputs by input ID to inspect them side by side with their glossary and fallback details.

```sh
uv run --python 3.11 direct_marian.py data/shared/idiom-test-set.csv \
  --add-fr --out data/study/marian/written.direct.csv
uv run --python 3.11 glossary_guided_marian.py translate data/shared/idiom-test-set.csv \
  --add-fr --out data/study/marian/written.glossary.csv
python3 join_results.py --marian data/study/marian/written.direct.csv \
  --glossary data/study/marian/written.glossary.csv \
  --glossary-info --out data/study/marian/written.comparison.csv
```

The [saved written comparison](idiom-test-set.joined.csv) covers the original 20 figurative inputs.

## Generate and score human review sheets

After running `--memory-only` and `--llm-only` on the frozen diagnostic set, generate blind sheets for Systems 3 and 4.

```sh
uv run --locked python -m idiom_study review --standalone
```

Give each reviewer their own `reviewer-N.csv` and keep `review-key.jsonl` private. Reviewers mark `adequate`, `literal_error`, and `appropriate_french_idiom` as 0 or 1. Score the completed sheets together.

```sh
uv run --locked python -m idiom_study score --standalone \
  --reviews data/study/reviewer-1.csv data/study/reviewer-2.csv
```

`standalone-idiom-results.json` contains bilingual accuracy, literalization, appropriate French idiom use, and reviewer agreement. To give reviewer 2 a smaller packet, run `review --standalone --second-review-pairs 4` after generating the full sheets and pass `reviewer-2-short.csv` as the second file.

For the combined Marian and rewrite run, generate and score the sheets without `--standalone`. Use separate run directories or save the review files before switching modes. Both modes use the same review filenames.

## Sample idioms from the UN corpus

`find_idioms.py` reads `data/en-fr/UNv1.0.en-fr.en` and `data/en-fr/UNv1.0.en-fr.ids` by default. Use `--en` and `--ids` to read other copies. Run this optional sampler in an isolated Python 3.11 environment with [Idiomatch](https://pypi.org/project/idiomatch/). `data/shared/idioms.tsv` holds the output for a 1,000,000-line sample.

```sh
uv run --no-project --python 3.11 --with idiomatch==0.2.14 \
  python find_idioms.py --sample-size 10000 --seed 42 --out data/idiom-sample.tsv
```

### Mine French glossary candidates

The optional `mine` command reads the sampled matches from `idioms.tsv` at the repository root and looks up their aligned French lines in `corpus/UNv1.0.en-fr.fr`. If you use the layout above, link those paths to the shared sample and the downloaded corpus before mining.

```sh
mkdir -p corpus
ln -s data/shared/idioms.tsv idioms.tsv
ln -s ../data/en-fr/UNv1.0.en-fr.fr corpus/UNv1.0.en-fr.fr
uv run --python 3.11 glossary_guided_marian.py mine "take into account" "in the long run"
```

The command prints candidate French phrases and their frequencies. Review the phrases before adding them to the glossary.
