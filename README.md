# English–French idiom translation pilot

The study compares direct Marian translation, a UN translation memory, and direct LLM translation. It repeats both neural conditions with the same automatic English idiom rewrite. See [the research report](deep-research-report.md) for the rationale.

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

Acknowledge the United Nations as the corpus source. See [the corpus paper](https://aclanthology.org/L16-1561/), [MAGPIE](https://aclanthology.org/2020.lrec-1.35/), and [TIDE](https://aclanthology.org/2023.findings-emnlp.302/).
