# Glossary-guided Marian translation

## Goal

Test whether supplying a vetted French equivalent helps Marian translate an English idiom into a natural French idiom while preserving the meaning and grammar of the full sentence. Compare against [Direct Marian](direct-marian.md) on the same inputs. Track errors on literal uses because a flagged English expression may carry either sense.

**Research question.** When a suitable French idiom exists, does requiring a glossary form improve idiomatic French output without reducing meaning preservation?

## Inputs and glossary

- **Frozen evaluation inputs.** Use the same English segments, stable IDs, and general UN references as Direct Marian.
- **Idiomatch candidates.** Join the teammate’s UN row IDs to the evaluation inputs. Use the reported expression name or English span to identify a glossary entry. Treat each match as a candidate. Reserve human figurative and literal labels for evaluation.
- **Bilingual glossary.** Start with 10–20 English idiom types. Store each canonical English expression, acceptable French equivalents and inflected forms, and a source or reviewer note. Use development examples and bilingual knowledge to prepare entries. Freeze the glossary before test inference and keep held-out French references out of its construction.

## Method

1. Look up the flagged English expression in the frozen glossary.
2. Give Marian the original English sentence. If a glossary entry applies, use lexically constrained beam search to require one of the vetted French forms in the generated output. Use the same checkpoint, tokenizer, beam size, and output length limit as Direct Marian.
3. Use ordinary Marian decoding when the input has no applicable entry. If constrained decoding fails or the output omits an allowed form, record the failure and fall back to ordinary decoding.
4. Record the French output or failure for every input ID. On attempted constraints, also save the matched English expression, the French forms supplied, whether a form appeared, and whether fallback occurred.

**Illustrative example.** For “He stood me up,” a glossary entry for *stand someone up* can supply *posé un lapin*. A possible output is *Il m’a posé un lapin*. Reviewers still check that the translation preserves who stood whom up and that the expression fits the context.

This method uses Marian on CPU. The repository already has direct Marian inference. Importing Idiomatch candidates and applying glossary constraints are the planned additions for this condition. [Lexically constrained decoding](https://aclanthology.org/P17-1141/)

## Evaluation

Use the same two blinded bilingual reviewers and rubric as Direct Marian. Judge **meaning preservation**, **appropriate French idiom use**, and **literalization errors** independently. A required phrase appearing in the output confirms constraint satisfaction. The reviewers determine whether it fits the sentence.

| Evaluation input | What to report |
|---|---|
| Covered figurative cases with a natural French equivalent | Paired change versus Direct Marian in appropriate French idiom use and meaning preservation. |
| Literal cases | How often the system inserts an inappropriate French idiom, especially for expressions covered by the glossary. |
| Entire diagnostic set | Candidate and glossary coverage, constraint attempts, satisfied constraints, and fallbacks. Report external diagnostic results separately if used. |
| General UN test | Corpus-level SacreBLEU and chrF, metric signatures, and output coverage using the same references as Direct Marian. |

## Deliverables and completion criteria

- The frozen bilingual glossary with provenance and the Idiomatch candidate IDs used for the run.
- One French output or recorded failure per frozen input ID, tagged `glossary_guided_marian`, with constraint and fallback status.
- A paired results table and representative examples showing when a French equivalent helps, when it hurts a literal reading, and how often the glossary applies.
