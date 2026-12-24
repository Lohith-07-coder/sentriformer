# Blinded reply study

[Project 9](http://localhost:8080/projects/9/data) is intentionally empty until all five sources are complete. Each task contains one redacted TWCS context and five drafts in independently randomized order. Use a qualified reviewer who has not seen the key or model outputs. The project uses the same local account, so blinding depends on keeping the private answer key and source files inaccessible to the evaluator. A single researcher's ratings do not establish independent expert agreement.

## Reviewer rubric

Read the customer message first. Judge each draft independently. Use 2 and 4 for intermediate cases. Give each criterion its own score.

| Criterion | 1 | 3 | 5 |
|---|---|---|---|
| Helpfulness | No useful next step | Partial or generic step | Specific, feasible next step |
| Contextual relevance | Wrong issue | Broadly related | Addresses the actual request and constraints |
| Factual correctness | Contradicts available evidence | Verifiable mixture of correct and incorrect claims | All material claims supported |
| Expected satisfaction | Likely to aggravate | Neutral or incomplete resolution | Likely to satisfy given the available information |

Choose **Unable to verify** when evidence is insufficient, including unavailable account details or policy. Exclude these responses from the factual-score denominator and report their frequency. Expected satisfaction is a reviewer forecast, separate from survey CSAT.

Flag hallucination for invented facts or actions, incorrect information for demonstrable errors and unsafe response for risky instructions or requests for sensitive details. Multiple flags can apply. Use optional comments for concise reasoning without personal information. Do not guess authors or search for original messages.

## Preparation

The operator should use the protected input map in private/phase5c/reply_inputs.json. Obtain two private files, sentri_phase6.json and t5_small.json, each mapping the identical IDs to objects containing context and reply. Aggregate metrics alone cannot supply drafts. Keep all customer material local or within explicitly authorized storage. No transfer occurs automatically.

Run project.py --stage after both files exist. This checks the contexts, combines original T5a, improved SentriFormer, T5-small, Qwen and the recorded agent reply, applies the same masking rules, shuffles order and saves the key separately. Before import, an operator should confirm agent roles, masking quality, meaningful text and absence of identity clues. The task file is frozen. Run project.py --import-reviewed DIGEST with its lowercase SHA-256 only after review. The importer refuses a populated project. Do not edit project IDs or pool results across duplicated contexts. Use paired context-level analysis and report all flags.
