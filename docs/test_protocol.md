# Test protocol (week 6): frozen before any test run

Every choice below was fixed on the **validation split** in weeks 2–5. The test split
has not been used for anything. This file and `configs/week6_test.yaml` are committed
before the first test run; the scripts refuse the test split unless both are committed
with no uncommitted edits, and `--allow-test-split` is given.

## 1. System

| Part | Fixed choice | Chosen in |
| --- | --- | --- |
| Retrieval | `all-MiniLM-L6-v2` + FAISS, top 5 passages | week 2 |
| M0 (answer) | `llama3.2:3b`, temperature 0, seed 42, num_ctx 4096, num_predict 64, prompt from `configs/week2_generation_m0.yaml` | week 2 |
| M1 | top-1 retrieval cosine score | week 3 |
| M2 | max NLI entailment over the top 5 (`cross-encoder/nli-deberta-v3-xsmall`, max length 512) | week 3 |
| M3 | LLM self-check, P(Yes) / (P(Yes) + P(No)) from first-token log-probs, prompt including the line "Do not answer the question itself." | week 4 |
| M3 retry rule | if neither Yes nor No is in the top 10 first-token candidates, ask once more with top 20 (same score definition) | week 4 |
| M3 fallback | if still unusable after the retry: score 0.5 (no information either way); the count is reported | week 6 (confirmed by Sakshi before any test run; no case occurred on validation) |
| M4 | logistic regression on [m1_score, m2_logit, m3_logit], standardised, L2 with C = 1.0, seed 42 | week 5 |

M4-full (8 features) was an ablation dropped on validation and is **not** run on test.

## 2. Sample

Seed 42. Article-level 60/20/20 split of the SQuAD 2.0 dev set. 600 test questions,
balanced: 300 answerable and 300 unanswerable (`balanced_sample`).

## 3. Thresholds and training (validation only)

- Over-refusal target: **≤ 10%** on sufficient questions.
- M1, M2, M3: threshold = the highest t with over-refusal ≤ 10% on **all 600 validation questions** (`choose_threshold`).
- M4: trained on all 600 validation questions. Its threshold comes from 5-fold out-of-fold scores on validation (each validation question scored by a model that did not see it).
- Thresholds and M4 weights are written to `results/week6_val_frozen_*.csv` and committed before the test run. They are applied to test **unchanged**.

## 4. Metrics (same as weeks 3–5)

Per system M0–M4 on the 600 test questions:
hallucination rate (insufficient evidence), over-refusal rate (sufficient evidence),
EM and F1 on sufficient questions (abstention = 0), coverage, AUROC of each gate score
(all questions and M0-answered only), and the risk–coverage curve.

Each metric gets a 95% percentile bootstrap CI: 10,000 resamples (AUROC: 2,000),
seed 42, resampling within the sufficient and insufficient groups separately.

## 5. Pre-registered comparisons

Paired bootstrap (the same resampled questions for both systems) of the difference in
hallucination rate and in over-refusal rate for:

- **M4 − M0**
- **M4 − M3**

A difference is called clear only if its 95% CI excludes 0. Test over-refusal is
reported as measured, even if it is above the 10% target.

## 6. Rules

- The final evaluation runs **once**. `evaluate_test.py` refuses to overwrite its outputs.
- If a bug forces a rerun or any change, it is written under "Deviations" below, with the reason, **before** rerunning.
- The CIs cover test-sampling noise only: thresholds and M4 weights are fixed from validation, so their own uncertainty is not included.

## Deviations

None.
