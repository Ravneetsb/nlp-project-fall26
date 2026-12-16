# Translation scores

SacreBLEU, chrF, and token F1 use a 0–100 scale. Token F1 pools case-sensitive token overlap across aligned sentences using the SacreBLEU 13a tokenizer. Output counts include each nonempty translation. The saved review sheets contain no completed ratings, so bilingual accuracy is unavailable for every configuration. A dash marks an unavailable score.

## General UN translation

The development split has 100 segments and the held-out test has 200. Both use the original UN French references. The standalone System 3 baseline and the 1-gram sweep produced identical held-out translations. System 4 used GPT-4.1 mini through OpenRouter's Azure provider for both prompt configurations. [UN test set](../data/shared/test-set.csv)

| System and configuration | Dev BLEU | Dev chrF | Dev token F1 | Dev outputs | Test BLEU | Test chrF | Test token F1 | Test outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 · BM25, unigrams | 9.26 | 27.79 | 26.00 | 100/100 | 8.07 | 27.35 | 24.65 | 199/200 |
| 3 · BM25, up to 2-grams | 11.19 | 29.04 | 29.40 | 100/100 | 10.75 | 29.97 | 29.06 | 199/200 |
| 3 · BM25, up to 3-grams | 12.34 | 28.96 | 28.88 | 100/100 | 10.59 | 29.31 | 28.29 | 199/200 |
| 3 · BM25, up to 4-grams | 12.58 | 29.60 | 28.29 | 100/100 | 11.09 | 29.75 | 28.60 | 199/200 |
| 3 · BM25, up to 5-grams | 12.80 | 29.95 | 28.64 | 100/100 | 11.28 | 30.44 | 28.62 | 199/200 |
| 3 · BM25, up to 6-grams | 12.83 | 29.88 | 28.73 | 100/100 | 11.67 | 30.89 | 28.79 | 199/200 |
| 4 · GPT-4.1 mini, zero-shot | — | — | — | — | 39.87 | 65.51 | 66.38 | 200/200 |
| 4 · GPT-4.1 mini, three examples | — | — | — | — | 39.41 | 65.34 | 66.16 | 200/200 |
| 5 · AMR | 13.33 | 48.57 | 42.29 | 100/100 | 13.48 | 47.73 | 42.73 | 200/200 |
| 5 · Direct mBART-25, 256 pairs | 1.03 | 10.85 | 6.92 | 100/100 | 0.84 | 11.07 | 6.96 | 197/200 |
| 5 · Direct mBART-25, 997,125 pairs | 12.55 | 34.80 | 35.57 | 100/100 | 12.18 | 34.65 | 35.03 | 200/200 |

[BM25 sweep](../data/study/memory-ngrams-results.json) · [5–6-gram extension](../data/study/memory-ngrams-extension-results.json) · [System 4](../data/study/llm-few-shot-results.json) · [AMR](../data/study/amr-results.json) · [mBART pilot](../data/study/amr-seq2seq/seq2seq-results.json) · [Full-sample mBART](../data/study/amr-seq2seq-full/seq2seq-results.json)

AMR truncated 0 development inputs and 3 test inputs. Both direct mBART-25 runs trained the same four attention matrices for one epoch. The 256-pair pilot used a batch of 4 and decoded with dynamic int8 quantization on CPU. The 997,125-pair run used a batch of 32 and decoded in bfloat16 on an RTX 5080. Both used the same evaluation inputs. [AMR manifest](../data/study/amr-manifest.json) · [Pilot training manifest](../data/study/amr-seq2seq/seq2seq-training.json) · [Full-sample training manifest](../data/study/amr-seq2seq-full/seq2seq-training.json)

### System 3 index size

These runs used unigram queries on the 100 development inputs. Lookup times come from the original index selection run. SacreBLEU and token F1 were computed from the saved indexes, and chrF and coverage matched the original report. [Index selection](../data/study/memory-selection.json)

| Indexed pairs | SacreBLEU | chrF | Token F1 | Outputs | Mean lookup (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 5.92 | 22.96 | 21.56 | 100/100 | 7.7 |
| 500,000 | 8.10 | 25.80 | 24.57 | 100/100 | 46.4 |
| 997,073 | 9.26 | 27.79 | 26.00 | 100/100 | 95.0 |

### System 3 query length and lookup time

Each wider BM25 query includes the shorter n-grams. Development chrF peaked at 29.95 with up to 5-grams, then fell to 29.88 with up to 6-grams. The 6-gram run had the highest test chrF at 30.89.

| Maximum n-gram length | Dev lookup (ms) | Test lookup (ms) |
| --- | ---: | ---: |
| 1 | 143.5 | 125.8 |
| 2 | 195.5 | 167.9 |
| 3 | 259.7 | 234.0 |
| 4 | 343.2 | 327.1 |
| 5 | 439.5 | 409.6 |
| 6 | 533.4 | 540.3 |

## Written idiom test

The test contains 20 figurative and 20 literal sentences. Scores use one provisional draft French reference per sentence. The separate AMR sense experiment reran plain AMR, so its plain scores have their own row. [Written inputs](../data/shared/idiom-test-set.csv) · [Draft French references](../data/study/idiom-csv-rerun/draft-french-references.csv)

| System and configuration | All BLEU | All chrF | All token F1 | Figurative BLEU | Figurative chrF | Figurative token F1 | Literal BLEU | Literal chrF | Literal token F1 | All outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 · BM25, unigrams | 1.65 | 21.73 | 15.68 | 2.78 | 24.46 | 17.28 | 0.60 | 19.25 | 14.29 | 40/40 |
| 3 · BM25, up to 2-grams | 1.55 | 22.34 | 16.82 | 2.59 | 24.80 | 18.75 | 0.54 | 20.08 | 15.06 | 40/40 |
| 3 · BM25, up to 3-grams | 1.56 | 21.55 | 16.45 | 2.20 | 23.59 | 18.44 | 0.85 | 19.48 | 14.29 | 40/40 |
| 3 · BM25, up to 4-grams | 1.73 | 21.36 | 15.11 | 2.43 | 22.83 | 16.35 | 0.82 | 19.87 | 13.75 | 40/40 |
| 3 · BM25, up to 5-grams | 2.10 | 21.02 | 15.02 | 3.08 | 22.21 | 16.34 | 0.81 | 19.87 | 13.66 | 40/40 |
| 3 · BM25, up to 6-grams | 2.10 | 21.02 | 15.02 | 3.08 | 22.21 | 16.34 | 0.81 | 19.87 | 13.66 | 40/40 |
| 4 · GPT-4.1 mini, zero-shot | 44.38 | 68.47 | 70.72 | 47.47 | 71.98 | 70.71 | 41.72 | 65.29 | 70.74 | 40/40 |
| 4 · GPT-4.1 mini, three examples | 45.33 | 69.23 | 72.29 | 45.36 | 70.91 | 71.10 | 44.79 | 67.71 | 73.31 | 40/40 |
| 5 · AMR, original run | 10.66 | 41.18 | 37.71 | 12.84 | 45.76 | 38.99 | 8.85 | 37.08 | 36.66 | 40/40 |
| 5 · Direct mBART-25, 256 pairs | 0.45 | 14.12 | 10.09 | 0.88 | 15.72 | 13.74 | 0.32 | 12.65 | 7.34 | 40/40 |
| 5 · Direct mBART-25, 997,125 pairs | 5.55 | 25.09 | 29.81 | 5.92 | 24.74 | 29.96 | 5.17 | 25.47 | 29.68 | 40/40 |
| 5 · AMR, plain rerun | 9.81 | 41.35 | 37.66 | 13.94 | 46.94 | 42.19 | 6.20 | 36.33 | 33.88 | 40/40 |
| 5 · AMR, correct sense prefix | 5.81 | 38.10 | 32.68 | 6.49 | 41.31 | 34.36 | 5.19 | 35.18 | 31.22 | 40/40 |
| 5 · AMR, contextual paraphrase for figurative inputs | 8.31 | 39.76 | 35.40 | 10.90 | 43.56 | 37.27 | 6.20 | 36.33 | 33.88 | 40/40 |
| 5 · Trained AMR, correct flag | 5.01 | 37.63 | 32.62 | 4.50 | 40.85 | 32.99 | 5.31 | 34.76 | 32.30 | 40/40 |
| 5 · Trained AMR, no flag | 7.14 | 39.80 | 36.22 | 9.73 | 44.81 | 39.62 | 4.87 | 35.33 | 33.39 | 40/40 |
| 5 · Trained AMR, swapped flag | 5.56 | 37.34 | 30.76 | 6.93 | 40.61 | 33.04 | 4.36 | 34.37 | 28.82 | 40/40 |

[Written test results](../data/study/idiom-csv-rerun/provisional-reference-scores.json) · [AMR sense results](../data/study/amr-sense/amr-sense-results.json) · [Trained AMR results](../data/study/amr-sense-training/test-results.json) · [mBART pilot](../data/study/amr-seq2seq/seq2seq-results.json) · [Full-sample mBART](../data/study/amr-seq2seq-full/seq2seq-results.json)

### System 5 paraphrase comparison

Both models translated the same 20 figurative items in their original and paraphrased forms. Both forms use the same French references. [English paraphrases](../data/shared/amr-sense-test.csv)

| Configuration | Original BLEU | Original chrF | Original token F1 | Paraphrased BLEU | Paraphrased chrF | Paraphrased token F1 | Paraphrased outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AMR | 13.94 | 46.94 | 42.19 | 10.90 | 43.56 | 37.27 | 20/20 |
| Direct mBART-25, 256 pairs | 0.88 | 15.72 | 13.74 | 0.20 | 12.01 | 6.47 | 20/20 |
| Direct mBART-25, 997,125 pairs | 5.92 | 24.74 | 29.96 | 2.96 | 27.70 | 28.83 | 20/20 |

### System 5 AMR parser development loss

Fine-tuning used 48 training and 12 development sentences from separate TIDE idiom types. Epoch 3 had the lowest development graph loss and supplied the checkpoint for all three trained flag configurations. [Training record](../data/study/amr-sense-training/training.json)

| Parser checkpoint | Training graph loss | Development graph loss |
| --- | ---: | ---: |
| Original parser | — | 0.4403 |
| Epoch 1 | 0.4022 | 0.3338 |
| Epoch 2 | 0.3539 | 0.3249 |
| Epoch 3 | 0.3250 | 0.3203 |

## Original TIDE diagnostic

The 40 inputs have no French references. Generation coverage is available for the runs below. [Frozen diagnostic inputs](../data/study/diagnostic.jsonl) · [Reviewer sheet](../data/study/reviewer-1.csv)

| System and configuration | Outputs |
| --- | ---: |
| 3 · BM25, unigrams | 40/40 |
| 3 · BM25, up to 2-grams | 40/40 |
| 3 · BM25, up to 3-grams | 40/40 |
| 3 · BM25, up to 4-grams | 40/40 |
| 3 · BM25, up to 5-grams | 40/40 |
| 3 · BM25, up to 6-grams | 40/40 |
| 4 · GPT-4.1 mini, zero-shot | 40/40 |
| 4 · GPT-4.1 mini, three examples | 40/40 |
| 5 · AMR | 40/40 |
| 5 · Direct mBART-25, 256 pairs | 40/40 |
| 5 · Direct mBART-25, 997,125 pairs | 40/40 |

## Configurations without scored runs

| Configuration | Status |
| --- | --- |
| Direct Marian | Implemented. No scored evaluation run is saved in the workspace. |
| Glossary-guided Marian | Documented experiment. No scored run is saved. |
| Automatic English rewrite followed by Marian or the LLM | Implemented in the combined runner. No scored evaluation run is saved. |
| System 4 and 5 smoke runs | Startup checks on small batches. The full evaluation scores appear above. |

[Direct Marian](direct-marian.md) · [Glossary-guided Marian](glossary-guided.md) · [Combined runner](../usage.md#run-marian-and-the-automatic-rewrite-comparison)
