# Translation results

See the project presentation slides for additional results.

Token F1 (0–100) measures case-sensitive unigram overlap using the SacreBLEU 13a tokenizer. It counts shared tokens within each aligned segment, then pools those counts across the split. Empty translations still count toward the reference token total. A dash marks F1 as unavailable.

## General UN translation

The held-out test contains 200 English–French segments scored against the original UN French references. [UN test set](../data/shared/test-set.csv)

| System | SacreBLEU | chrF | Token F1 | Outputs |
| --- | ---: | ---: | ---: | ---: |
| 3 · Translation memory, unigrams | 8.07 | 27.35 | 24.65 | 199/200 |
| 4 · GPT-4.1 mini, zero-shot | 39.87 | 65.51 | 66.38 | 200/200 |
| 4 · GPT-4.1 mini, three examples | 39.41 | 65.34 | 66.16 | 200/200 |
| 5 · AMR translation | 13.48 | 47.73 | 42.73 | 200/200 |
| 5 · Direct mBART-25, 256 pairs | 0.84 | 11.07 | 6.96 | 197/200 |
| 5 · Direct mBART-25, 997,125 pairs | 12.18 | 34.65 | 35.03 | 200/200 |

[Translation memory](../data/study/memory-only-results.json) · [System 4 comparison](../data/study/llm-few-shot-results.json) · [AMR scores](../data/study/amr-results.json) · [Full-sample mBART scores](../data/study/amr-seq2seq-full/seq2seq-results.json)

### AMR coverage and input truncation

| UN split | SacreBLEU | chrF | Token F1 | Outputs | Inputs truncated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 13.33 | 48.57 | 42.29 | 100/100 | 0 |
| Test | 13.48 | 47.73 | 42.73 | 200/200 | 3 |

### Direct mBART-25 baseline development scores

Both direct mBART-25 runs fine-tuned four decoder attention matrices for one epoch. The pilot used 256 UN pairs, a batch size of 4, and int8 decoding on CPU. The full run used 997,125 UN pairs, a batch size of 32, and bfloat16 decoding on an RTX 5080. Both used the same evaluation inputs. The paper used 640,000 pairs. [Paper, Section 4.3](https://aclanthology.org/2026.slide-1.6.pdf#page=6)

The CPU pilot often copied English or repeated tokens. Three UN test outputs were empty. Output coverage counts every nonempty response.

| Training pairs | SacreBLEU | chrF | Token F1 | Outputs |
| --- | ---: | ---: | ---: | ---: |
| 256 | 1.03 | 10.85 | 6.92 | 100/100 |
| 997,125 | 12.55 | 34.80 | 35.57 | 100/100 |

[Pilot scores](../data/study/amr-seq2seq/seq2seq-results.json) · [Pilot training manifest](../data/study/amr-seq2seq/seq2seq-training.json) · [Full-sample training manifest](../data/study/amr-seq2seq-full/seq2seq-training.json)

## Translation-memory experiments

### Index size on 100 UN development segments

| Indexed pairs | chrF | Token F1 | Outputs | Mean lookup (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 22.96 | 21.56 | 100/100 | 7.7 |
| 500,000 | 25.80 | 24.57 | 100/100 | 46.4 |
| 997,073 | 27.79 | 26.00 | 100/100 | 95.0 |

[Index selection](../data/study/memory-selection.json)

### N-gram length on the UN splits

Each query includes all shorter n-grams. The extension stopped at 6-grams when development chrF first fell relative to the preceding length.

| Maximum n-gram length | Dev BLEU | Dev chrF | Dev token F1 | Dev outputs | Dev lookup (ms) | Test BLEU | Test chrF | Test token F1 | Test outputs | Test lookup (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.26 | 27.79 | 26.00 | 100/100 | 143.5 | 8.07 | 27.35 | 24.65 | 199/200 | 125.8 |
| 2 | 11.19 | 29.04 | 29.40 | 100/100 | 195.5 | 10.75 | 29.97 | 29.06 | 199/200 | 167.9 |
| 3 | 12.34 | 28.96 | 28.88 | 100/100 | 259.7 | 10.59 | 29.31 | 28.29 | 199/200 | 234.0 |
| 4 | 12.58 | 29.60 | 28.29 | 100/100 | 343.2 | 11.09 | 29.75 | 28.60 | 199/200 | 327.1 |
| 5 | 12.80 | 29.95 | 28.64 | 100/100 | 439.5 | 11.28 | 30.44 | 28.62 | 199/200 | 409.6 |
| 6 | 12.83 | 29.88 | 28.73 | 100/100 | 533.4 | 11.67 | 30.89 | 28.79 | 199/200 | 540.3 |

[1–4-gram sweep](../data/study/memory-ngrams-results.json) · [5–6-gram extension](../data/study/memory-ngrams-extension-results.json)

## Original TIDE diagnostic

The diagnostic contains 20 figurative and 20 literal inputs. It has no French references. The saved bilingual review sheets have no completed ratings. [Frozen TIDE inputs](../data/study/diagnostic.jsonl) · [UN candidate audit](../data/study/audit.json)

| System | Configurations | Outputs | Token F1 |
| --- | ---: | ---: | ---: |
| 3 · Translation memory, unigrams | 1 | 40/40 | — |
| 3 · Translation memory, n-gram sweep | 4 | 160/160 | — |
| 3 · Translation memory, n-gram extension | 2 | 80/80 | — |
| 4 · GPT-4.1 mini, zero-shot | 1 | 40/40 | — |
| 4 · GPT-4.1 mini, three examples | 1 | 40/40 | — |
| 5 · AMR translation | 1 | 40/40 | — |
| 5 · Direct mBART-25, 256 pairs | 1 | 40/40 | — |
| 5 · Direct mBART-25, 997,125 pairs | 1 | 40/40 | — |

## Written idiom test

The new test contains 40 written sentences, with 20 figurative and 20 literal uses. All scores below compare against one assistant-drafted French reference per sentence. They measure provisional reference overlap. [New idiom test set](../data/shared/idiom-test-set.csv) · [Draft references](../data/study/idiom-csv-rerun/draft-french-references.csv)

### Translation systems

| System | All BLEU | All chrF | All token F1 | Figurative BLEU | Figurative chrF | Figurative token F1 | Literal BLEU | Literal chrF | Literal token F1 | Outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 · Translation memory, unigrams | 1.65 | 21.73 | 15.68 | 2.78 | 24.46 | 17.28 | 0.60 | 19.25 | 14.29 | 40/40 |
| 3 · Translation memory, up to 2-grams | 1.55 | 22.34 | 16.82 | 2.59 | 24.80 | 18.75 | 0.54 | 20.08 | 15.06 | 40/40 |
| 3 · Translation memory, up to 3-grams | 1.56 | 21.55 | 16.45 | 2.20 | 23.59 | 18.44 | 0.85 | 19.48 | 14.29 | 40/40 |
| 3 · Translation memory, up to 4-grams | 1.73 | 21.36 | 15.11 | 2.43 | 22.83 | 16.35 | 0.82 | 19.87 | 13.75 | 40/40 |
| 3 · Translation memory, up to 5-grams | 2.10 | 21.02 | 15.02 | 3.08 | 22.21 | 16.34 | 0.81 | 19.87 | 13.66 | 40/40 |
| 3 · Translation memory, up to 6-grams | 2.10 | 21.02 | 15.02 | 3.08 | 22.21 | 16.34 | 0.81 | 19.87 | 13.66 | 40/40 |
| 4 · GPT-4.1 mini, zero-shot | 44.38 | 68.47 | 70.72 | 47.47 | 71.98 | 70.71 | 41.72 | 65.29 | 70.74 | 40/40 |
| 4 · GPT-4.1 mini, three examples | 45.33 | 69.23 | 72.29 | 45.36 | 70.91 | 71.10 | 44.79 | 67.71 | 73.31 | 40/40 |
| 5 · AMR translation | 10.66 | 41.18 | 37.71 | 12.84 | 45.76 | 38.99 | 8.85 | 37.08 | 36.66 | 40/40 |
| 5 · Direct mBART-25, 256 pairs | 0.45 | 14.12 | 10.09 | 0.88 | 15.72 | 13.74 | 0.32 | 12.65 | 7.34 | 40/40 |
| 5 · Direct mBART-25, 997,125 pairs | 5.55 | 25.09 | 29.81 | 5.92 | 24.74 | 29.96 | 5.17 | 25.47 | 29.68 | 40/40 |

[Scores by sense](../data/study/idiom-csv-rerun/provisional-reference-scores.json) · [System outputs](../data/study/idiom-csv-rerun/translations.csv) · [Blind review sheet](../data/study/idiom-csv-rerun/review.csv)

### AMR sense flags before fine-tuning

Plain AMR was rerun in this batch. The paraphrase condition uses a supplied contextual rewrite for figurative inputs and the original English for literal inputs.

| System | All BLEU | All chrF | All token F1 | Figurative BLEU | Figurative chrF | Figurative token F1 | Literal BLEU | Literal chrF | Literal token F1 | Outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain AMR | 9.81 | 41.35 | 37.66 | 13.94 | 46.94 | 42.19 | 6.20 | 36.33 | 33.88 | 40/40 |
| Correct sense prefix | 5.81 | 38.10 | 32.68 | 6.49 | 41.31 | 34.36 | 5.19 | 35.18 | 31.22 | 40/40 |
| Correct sense + English paraphrase | 8.31 | 39.76 | 35.40 | 10.90 | 43.56 | 37.27 | 6.20 | 36.33 | 33.88 | 40/40 |

[Sense experiment scores](../data/study/amr-sense/amr-sense-results.json) · [Parser inputs, graphs, and translations](../data/study/amr-sense/amr-sense-predictions.jsonl)

### System 5 paraphrase comparison

Each configuration translated the same 20 figurative sentences and their English paraphrases. The same draft French references were used to score the original and paraphrased inputs.

| System | Original BLEU | Paraphrased BLEU | BLEU change | Original chrF | Paraphrased chrF | Original token F1 | Paraphrased token F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AMR pivot | 13.94 | 10.90 | -3.05 | 46.94 | 43.56 | 42.19 | 37.27 |
| Direct mBART-25, 256 pairs | 0.88 | 0.20 | -0.67 | 15.72 | 12.01 | 13.74 | 6.47 |
| Direct mBART-25, 997,125 pairs | 5.92 | 2.96 | -2.96 | 24.74 | 27.70 | 29.96 | 28.83 |

[Paraphrases](../data/shared/amr-sense-test.csv) · [Pilot outputs](../data/study/amr-seq2seq/seq2seq-predictions.jsonl) · [Full-sample outputs](../data/study/amr-seq2seq-full/seq2seq-predictions.jsonl)

### AMR fine-tuning

The pilot used 48 training sentences and 12 development sentences from separate TIDE idiom types. Epoch 3 had the lowest development graph loss.

| Checkpoint | Training graph loss | Development graph loss |
| --- | ---: | ---: |
| Original parser | — | 0.4403 |
| Epoch 1 | 0.4022 | 0.3338 |
| Epoch 2 | 0.3539 | 0.3249 |
| Epoch 3 | 0.3250 | 0.3203 |

[Training record](../data/study/amr-sense-training/training.json)

### Fine-tuned AMR on the written test

| System | All BLEU | All chrF | All token F1 | Figurative BLEU | Figurative chrF | Figurative token F1 | Literal BLEU | Literal chrF | Literal token F1 | Outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained parser, correct flag | 5.01 | 37.63 | 32.62 | 4.50 | 40.85 | 32.99 | 5.31 | 34.76 | 32.30 | 40/40 |
| Trained parser, no flag | 7.14 | 39.80 | 36.22 | 9.73 | 44.81 | 39.62 | 4.87 | 35.33 | 33.39 | 40/40 |
| Trained parser, swapped flag | 5.56 | 37.34 | 30.76 | 6.93 | 40.61 | 33.04 | 4.36 | 34.37 | 28.82 | 40/40 |

[Held-out scores](../data/study/amr-sense-training/test-results.json) · [Held-out graphs and translations](../data/study/amr-sense-training/test-predictions.jsonl)
