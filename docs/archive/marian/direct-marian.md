# Direct Marian translation

## Goal

Establish how well a pretrained English→French translation model handles idioms when given the original English sentence. Measure whether it preserves the expression’s intended meaning, produces an appropriate French idiom when one fits, and interprets literal uses correctly. This condition provides the baseline for [Glossary-guided Marian](glossary-guided.md).

**Research question.** How often does Marian recover the right meaning and express it naturally in French, and which idioms lead to word-for-word errors?

## Method

Marian is a neural machine translation toolkit. This study uses the English→French Transformer checkpoint `Helsinki-NLP/opus-mt-en-fr`, pinned to revision `dd7f6540a7a48a7f4db59e5c0b9c42c8eea67f18`. It runs on CPU and generates one French translation per input. [Checkpoint documentation](https://huggingface.co/Helsinki-NLP/opus-mt-en-fr)

1. Load the frozen general UN test and the shared idiom diagnostic set. Use each input’s stable ID to join translations, references, and judgments.
2. Pass each original English segment to Marian as-is. Keep the checkpoint, tokenizer, beam size, and output length limit fixed for the comparison.
3. Save the French output or a failure status for every input. Preserve empty outputs and their failure statuses so the report reflects the full evaluation set.

**Illustrative input.** “He stood me up.” A bilingual reviewer could accept *Il m’a posé un lapin* as a natural idiomatic translation. The French sentence illustrates a possible answer. The recorded Marian output comes from the experiment.

The repository contains the CPU Marian translator. See the [shared run instructions](../../../README.md) for the uv environment and corpus preparation. The existing inference command runs multiple conditions, so use the `marian` output for this baseline.

## Evaluation

| Evaluation input | What to measure |
|---|---|
| General UN test | Corpus-level SacreBLEU and chrF against the French references. Record metric signatures and output coverage. |
| Figurative diagnostic | Whether the intended meaning survives, whether the French uses an appropriate idiom, and whether literalization changes the meaning. A plain French rendering can preserve the meaning and still score separately on idiom use. |
| Literal diagnostic | Whether the output preserves the literal sense and avoids inserting an inappropriate French idiom. |

Two English–French reviewers independently judge anonymized diagnostic outputs. They should accept any French idiom that fits the meaning, context, and register. Report the number of evaluated inputs, reviewer agreement, and examples of successful and unsuccessful translations. Report an external diagnostic separately if the shared study uses one.

## Deliverables and completion criteria

- One French output or recorded failure per frozen input ID, tagged `marian`.
- A run manifest with the checkpoint revision, decoding settings, and evaluation set identifiers.
- General UN metric scores and blinded diagnostic judgments on the same inputs used by Glossary-guided Marian. Join the two conditions by input ID for the paired comparison.
