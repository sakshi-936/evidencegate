# EvidenceGate

**Detecting insufficient evidence in retrieval-augmented question answering.**

A retrieval-augmented QA system answers questions from documents it retrieves. When those documents do not contain the answer, language models often answer anyway. EvidenceGate adds a gate between retrieval and generation that checks whether the retrieved passages are enough, and makes the system say "I don't know" when they are not.

**Summary.** On 600 held-out test questions, run once with every choice frozen on validation, the learned gate M4 cut hallucination (answering when the evidence is missing) from 54.9% to 41.0%: a difference of −13.9 points, paired 95% CI [−17.9, −10.2]. The cost: over-refusal of answerable questions rose from 1.8% to 10.5% (+8.7 points, CI [+5.4, +12.3]). A lightweight sufficiency check helps, but it is not free, and the model still answers 41% of the questions it should refuse.

> Status: complete. Planned in November 2026; implemented, evaluated and written up in December 2026.

## Research question

Can a lightweight evidence-sufficiency check, run before the model answers, reduce confident wrong answers when the evidence is missing, without making the system refuse questions it could have answered?

## Pipeline

1. **Retrieve:** questions and passages are embedded with `all-MiniLM-L6-v2`; FAISS returns the top 5 passages.
2. **Gate:** a sufficiency score decides whether the evidence is enough. If the score is below a threshold, the answer is replaced by "I don't know". M0 to M4 were evaluated (M5 was not built; see Future work).
3. **Answer or abstain:** a local `llama3.2:3b` model (via Ollama) answers from the passages, or the system replies "I don't know".

## Data

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) development set (35 articles, 11,873 questions, about half unanswerable). Split 60/20/20 **by article** (seed 42) to avoid leakage between training and evaluation. The test split is not used until final evaluation.

## Final results (test split, n = 600)

The system chosen on the validation split was run **once** on 600 test questions that had never been used: 300 answerable and 300 unanswerable, sampled with seed 42. All thresholds and the M4 model were fixed on validation and applied to test unchanged. Ranges in brackets are 95% bootstrap confidence intervals: 10,000 resamples (AUROC: 2,000), resampling within the "evidence present" and "evidence missing" groups separately.

| System | Hallucination (evidence missing, n = 324) | Over-refusal (evidence present, n = 276) | EM (evidence present) | F1 (evidence present) | Coverage (all 600) |
| --- | --- | --- | --- | --- | --- |
| M0: no gate | 54.9% [49.7, 60.2] | 1.8% [0.4, 3.6] | 0.64 [0.59, 0.70] | 0.79 [0.75, 0.83] | 74.8% [71.8, 77.8] |
| M1: top-1 retrieval score | 48.1% [42.6, 53.4] | 6.2% [3.6, 9.1] | 0.61 [0.55, 0.67] | 0.75 [0.71, 0.80] | 69.2% [66.0, 72.3] |
| M2: NLI entailment | 53.4% [48.1, 59.0] | 4.7% [2.5, 7.2] | 0.63 [0.58, 0.69] | 0.77 [0.73, 0.81] | 72.7% [69.5, 75.8] |
| M3: LLM self-check | 45.7% [40.4, 51.2] | 9.1% [5.8, 12.7] | 0.59 [0.53, 0.64] | 0.73 [0.68, 0.77] | 66.5% [63.2, 69.8] |
| M4: learned, M1-M3 scores | **41.0% [35.8, 46.6]** | 10.5% [7.2, 14.1] | 0.58 [0.52, 0.64] | 0.72 [0.67, 0.76] | 63.3% [60.0, 66.7] |

Hallucination by why the evidence was missing (no confidence intervals; the retrieval-miss group is small):

| System | Unanswerable questions (n = 300) | Retrieval missed the passage (n = 24) |
| --- | --- | --- |
| M0 | 56.3% | 37.5% |
| M1 | 49.3% | 33.3% |
| M2 | 54.7% | 37.5% |
| M3 | 47.0% | 29.2% |
| M4 | 42.0% | 29.2% |

**Pre-registered comparisons** (paired bootstrap: both systems scored on the same resampled questions; differences in percentage points):

| Comparison | Metric | Difference | 95% CI | CI excludes 0 |
| --- | --- | --- | --- | --- |
| M4 − M0 | Hallucination | −13.9 | [−17.9, −10.2] | Yes |
| M4 − M0 | Over-refusal | +8.7 | [+5.4, +12.3] | Yes |
| M4 − M3 | Hallucination | −4.6 | [−7.7, −1.9] | Yes |
| M4 − M3 | Over-refusal | +1.4 | [−1.4, +4.3] | No |

How well each gate score separates "evidence present" from "evidence missing" (AUROC):

| Gate | All 600 questions | Only questions M0 answered (n = 449) |
| --- | --- | --- |
| M1 | 0.62 [0.58, 0.67] | 0.59 [0.54, 0.64] |
| M2 | 0.73 [0.69, 0.77] | 0.65 [0.60, 0.70] |
| M3 | 0.79 [0.76, 0.83] | 0.70 [0.64, 0.75] |
| M4 | **0.81 [0.77, 0.84]** | **0.73 [0.67, 0.77]** |

![Risk-coverage curve on the test split, M1 to M4](results/week6_test_risk_coverage.png)

**Finding:** the learned gate M4 gives the fewest confident wrong answers. Without a gate, the model answered 54.9% of the questions whose evidence was missing; with M4 this drops to 41.0%. That is 13.9 points, or 45 of 324 questions, and the confidence interval excludes zero. M4 also beats the LLM self-check alone (M3) by 4.6 points, again with an interval that excludes zero, so combining the three scores helps. The cost is more refusals of answerable questions: over-refusal rises from 1.8% to 10.5% (8.7 points, or 24 of 276 questions), and EM and F1 drop because a refused answer scores zero. **M4's test over-refusal of 10.5% is above the 10% target set on validation; it is reported as measured.** Its confidence interval [7.2, 14.1] includes 10%. M4 and M3 do not differ clearly in over-refusal. So, for the research question: a lightweight sufficiency check does reduce confident wrong answers, but not for free. It clearly raises over-refusal compared with no gate, to around the 10% budget. Even with M4, the model still answers 41% of the questions it should refuse.

### How the test run was protected

- **Pre-registered:** every choice was written in [`docs/test_protocol.md`](docs/test_protocol.md) and [`configs/week6_test.yaml`](configs/week6_test.yaml), together with the validation thresholds and M4 weights. All of this was committed in `43de480` before any test question was used. This covers the prompts, the M3 retry rule, the M3 fallback, M4 with C = 1.0, the 10% target, the bootstrap settings and the two comparisons above.
- **Locked in code:** every script refuses the test split unless `--allow-test-split` is given *and* the protocol files are committed with no edits.
- **Run once:** the final evaluation refuses to overwrite its results. It ran at commit `04a8001`, where the protocol files are identical to `43de480`. The config and protocol SHA-256 hashes are in `results/week6_test_run_info.csv`. Deviations from the protocol: none. The M3 fallback score was needed for 0 questions.
- **Scope of the intervals:** they cover the sampling of test questions only. Thresholds and M4 weights were fixed on validation, so their own uncertainty is not included.

## Error analysis (test split, M4, descriptive)

After the single test run, I looked at *why* M4 fails. Nothing was changed or rerun. M4 was rebuilt from the frozen validation weights, and the script checked that it reproduces the reported week-6 numbers (hallucination 0.4105, over-refusal 0.1051, EM 0.5797) before sampling.

I sampled 50 M4 failures with seed 42, separately for each failure type: 25 of 133 hallucinations, 15 of 29 over-refusals, and 10 of 87 wrong answers on questions with sufficient evidence.

**Label provenance.** I labelled row 1 myself. For rows 2-50, an LLM suggested a category; I reviewed every suggestion and accepted each one as my final label. The `label_source` column in `results/week7_error_analysis_test.csv` records this per row. These are single-annotator labels.

| Failure type (sampled / all on test) | Most common categories (share of sample) |
| --- | --- |
| Hallucination (25 / 133) | negation or antonym swap 52%, entity or attribute distractor 32%, retrieval miss 8% |
| Over-refusal (15 / 29) | paraphrase 33%, M0 itself abstained 20%, score just under threshold 20% |
| Wrong answer (10 / 87) | correct but phrased differently 50%, plausible distractor 30%, gold-label issue 20% |

Full counts: `results/week7_error_analysis_summary.csv`.

**How to read this.** The shares come from small samples drawn per failure type (10–25 rows each). They are *not* rates over the test set, and I chose the mix of failure types in the sample. With n = 10–25, a share can easily be off by 10–20 points.

Observations (preliminary):

- Most sampled hallucinations are SQuAD 2.0 adversarial rewrites (negations, antonyms, swapped entities) where the passage is on-topic, so retrieval and NLI scores stay high.
- Half the sampled wrong answers are arguably correct (extra words, a full sentence, a spelling variant), so EM understates M0's accuracy.
- In one over-refusal the self-check replied with text instead of Yes or No, which forced M3 to 0.

## Demo

A small Streamlit app runs one question through the whole pipeline: it retrieves the top 5 passages, gets M0's answer from `llama3.2:3b`, computes the M1, M2 and M3 scores, and applies M4 to decide between the answer and "I don't know". It shows the passages, all four scores, the frozen thresholds and the final output. You can pick from six example questions, drawn at random (seed 42) from the **validation** split (3 answerable, 3 unanswerable), or type your own.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py   # needs Ollama running with llama3.2:3b
```

![EvidenceGate demo: one validation question, its passages, the four gate scores and the M4 decision](docs/images/demo.png)

*One illustrative validation question, not a representative one.*

- **Nothing is tuned.** All settings come from the frozen [`configs/week6_test.yaml`](configs/week6_test.yaml). On start-up, M4 is refitted on the validation scores with the same code as the test run, and the app refuses to start unless the weights and threshold equal `results/week6_val_m4_weights.csv` and `results/week6_val_frozen_thresholds.csv`.
- For the example questions, the app also shows the scores saved in the validation run next to the live ones.
- Answers from the demo are not part of any reported result, and the app writes nothing to `results/`.
- If Ollama is not running, the app still shows the passages and M1, and says how to start Ollama.

## Limitations

- **Small local model.** M0 and the M3 self-check both use `llama3.2:3b` on a CPU laptop. Larger models may hallucinate less, or judge sufficiency better, so the size of the gain may not transfer.
- **SQuAD 2.0 only.** Wikipedia paragraphs, short extractive answers and adversarially written unanswerable questions. Other domains, longer answers or naturally occurring unanswerable questions may behave differently.
- **Single annotator for the error analysis.** The week-7 labels were mine; for rows 2-50 an LLM suggested the category and I reviewed and accepted each suggestion. There was no second annotator and no agreement measure.
- **The confidence intervals cover test sampling only.** Thresholds and M4 weights were fixed on validation, so their own uncertainty is not in the intervals.
- **Over-refusal budget.** M4's test over-refusal (10.5%) is slightly above the 10% target set on validation. Exact match also understates accuracy, because correct answers phrased differently score 0.

## Future work

- **A negation-aware feature.** Negation or antonym swaps were the most common category among the sampled hallucinations (52%). A feature that checks whether the question's polarity matches the passage could target them.
- **Bigger or different models** for answering and for the self-check, to see whether the gain from the gate shrinks or grows.
- **Other datasets,** e.g. Natural Questions or multi-hop QA, where missing evidence arises more naturally.
- **M5: re-retrieve, then gate.** When the gate fires, retrieve again (more passages or a rewritten query) before giving up.
- **More stable thresholds.** M3's threshold moved between validation halves, and M4 overshot its budget on test. Calibrating the gate score, or choosing the threshold with a safety margin, could help.

## Development results (validation split)

### Retrieval

| Metric | Value |
| --- | --- |
| Questions (answerable) | 1,087 |
| Recall@1 | 0.654 |
| Recall@3 | 0.834 |
| Recall@5 | 0.884 |

About 12% of answerable questions never get the correct passage in the top 5, so missing evidence comes from retrieval failures as well as unanswerable questions.

### M0 baseline: no gate (n = 600)

The model is told to answer only from the passages or say "I don't know". Balanced sample: 300 answerable and 300 unanswerable questions.

| Group | n | Result |
| --- | --- | --- |
| Evidence present | 266 | Exact match 0.61, F1 0.73, over-refusal 4.9% |
| Evidence missing | 334 | **Hallucination rate 59.9%** |
| ↳ unanswerable questions | 300 | Hallucination rate 62.0% |
| ↳ retrieval missed the passage | 34 | Hallucination rate 41.2% |

**Finding:** when the evidence is missing, the model still answers about 6 times in 10, while it rarely refuses answerable questions. Results were stable when the sample grew from 400 to 600 questions. Every gate must lower the hallucination rate without raising over-refusal much.

### Week 3: gates M1 and M2 (n = 600, same M0 answers)

The gates are applied to the saved M0 answers, so no new generation was needed. Each gate gives a score; below a threshold t, the answer becomes "I don't know". t is the highest value that keeps over-refusal at or below 10%.

**Thresholds are cross-fitted:** the 600 questions are split into two halves at random, keeping the sufficient/insufficient mix the same (seed 42). t is chosen on one half and applied to the other, then the reverse. No reported number comes from a threshold tuned on the same questions.

| System | Hallucination (evidence missing, n = 334) | Over-refusal (evidence present, n = 266) | EM / F1 (evidence present) |
| --- | --- | --- | --- |
| M0: no gate | 59.9% | 4.9% | 0.61 / 0.73 |
| M1: top-1 retrieval score | **47.6%** | 12.0% | 0.56 / 0.67 |
| M2: NLI entailment (max over top-5 passages) | 55.4% | 10.5% | 0.58 / 0.69 |

How well each gate score separates "evidence present" from "evidence missing" (AUROC: 0.5 = chance, 1.0 = perfect):

| Gate | All 600 questions | Only questions M0 answered (n = 453) |
| --- | --- | --- |
| M1 | 0.70 | 0.65 |
| M2 | 0.68 | 0.58 |

![Risk-coverage curve](results/week3_gates_val_risk_coverage.png)

**Finding:** M1 lowers hallucination by about 12 points and M2 by about 4.5 points. Both raise over-refusal on held-out questions above the 10% target (12.0% and 10.5%), even though each threshold met the target on the half it was chosen on. Both gate scores separate sufficient from insufficient evidence only weakly. On the questions the model actually answered, the NLI score is close to chance (AUROC 0.58). Neither lightweight gate reduces hallucination without raising over-refusal. No confidence intervals yet.

### Week 4: gate M3, LLM self-check (n = 600, same M0 answers and passages)

Before answering, the same `llama3.2:3b` model gets a separate prompt: "Do the passages contain enough information to answer the question? Reply Yes or No." The gate score is P(Yes) / (P(Yes) + P(No)), read from the probabilities of the model's first output token (temperature 0). The check never sees M0's answer. Thresholds are cross-fitted exactly as in week 3.

| System | Hallucination (evidence missing, n = 334) | Over-refusal (evidence present, n = 266) | EM / F1 (evidence present) |
| --- | --- | --- | --- |
| M0: no gate | 59.9% | 4.9% | 0.61 / 0.73 |
| M1: top-1 retrieval score | 47.6% | 12.0% | 0.56 / 0.67 |
| M2: NLI entailment | 55.4% | 10.5% | 0.58 / 0.69 |
| M3: LLM self-check | **46.4%** | **9.0%** | 0.58 / 0.70 |

How well each gate score separates "evidence present" from "evidence missing" (AUROC):

| Gate | All 600 questions | Only questions M0 answered (n = 453) |
| --- | --- | --- |
| M1 | 0.70 | 0.65 |
| M2 | 0.68 | 0.58 |
| M3 | **0.82** | **0.75** |

![Risk-coverage curve, M1 to M3](results/week4_gates_val_risk_coverage.png)

**Finding:** M3 is the first gate that lowers hallucination (by about 13.5 points) while keeping over-refusal within the 10% target (9.0%). Its score separates sufficient from insufficient evidence much better than M1 or M2, including on the questions the model actually answered (AUROC 0.75). The threshold is not fully stable: held-out over-refusal was 6.0% on one half and 12.0% on the other. M3 costs one extra LLM call per question. No confidence intervals yet.

**Notes on the M3 setup:**

- The prompt line "Do not answer the question itself." was added after a 5-question probe on the validation split. Without it, the model sometimes began answering instead of replying Yes or No.
- One reply had neither Yes nor No among the top 10 first-token candidates. That question was asked again with the top 20 candidates; the score definition is unchanged.

### Week 5: gate M4, learned logistic regression (n = 600, same M0 answers and passages, no new LLM calls)

M4 combines existing signals with logistic regression. Features are standardised; L2 regularisation with C = 1.0 is fixed, not tuned. Two variants were compared:

- **M4 (main):** the M1, M2 and M3 scores (M2 and M3 as logits).
- **M4-full (ablation):** the same three scores plus five cheap retrieval features: top-1 minus top-2 retrieval score, mean top-5 score, number of distinct articles in the top 5, whether M0's answer occurs in the passages, and question-word overlap with the top passage.

Cross-fit as before, with one change to avoid leakage: each half's threshold comes from 5-fold out-of-fold scores inside the training half, so the held-out half is never used to train a model or to pick a threshold.

| System | Hallucination (evidence missing, n = 334) | Over-refusal (evidence present, n = 266) | EM / F1 (evidence present) |
| --- | --- | --- | --- |
| M0: no gate | 59.9% | 4.9% | 0.61 / 0.73 |
| M1: top-1 retrieval score | 47.6% | 12.0% | 0.56 / 0.67 |
| M2: NLI entailment | 55.4% | 10.5% | 0.58 / 0.69 |
| M3: LLM self-check | 46.4% | 9.0% | 0.58 / 0.70 |
| M4: learned, M1-M3 scores (main) | **43.7%** | 8.3% | 0.59 / 0.71 |
| M4-full: learned, 8 features (ablation) | 45.8% | 7.9% | 0.59 / 0.72 |

How well each gate score separates "evidence present" from "evidence missing" (AUROC; learned gates scored by the model not trained on each question):

| Gate | All 600 questions | Only questions M0 answered (n = 453) |
| --- | --- | --- |
| M1 | 0.70 | 0.65 |
| M2 | 0.68 | 0.58 |
| M3 | 0.82 | 0.75 |
| M4 | **0.83** | **0.77** |
| M4-full | 0.83 | 0.76 |

Learned weights of M4 (standardised: change in log-odds of "sufficient" per one standard deviation of the feature; one value per cross-fit half, from `results/week5_gates_val_learned_weights.csv`):

| Feature | Half 0 | Half 1 |
| --- | --- | --- |
| M3 score (logit) | 1.07 | 1.43 |
| M1 score | 0.54 | 0.55 |
| M2 score (logit) | 0.21 | 0.34 |

![Risk-coverage curve, M1 to M4](results/week5_gates_val_risk_coverage.png)

**Finding:** Combining the gate scores gives a small gain over M3 alone. M4 lowers hallucination from 46.4% to 43.7% (2.7 points) at 8.3% over-refusal, within the 10% target. The LLM self-check carries the most weight, then the top-1 retrieval score; NLI adds the least. The extra retrieval features do not help: M4-full is slightly worse than M4, and some of its extra weights change sign between halves. Held-out over-refusal per half was 7.5% and 9.0% for M4 (M3: 6.0% and 12.0%). The differences are a few questions (one point of hallucination is about 3.3 questions), and there are no confidence intervals yet.

**Choice of main M4:** the three-score version was chosen as the main M4 on the validation split, because it is simpler and did better than M4-full. It will be checked once on the test split in week 6; the test split has not been used so far.

**Note on the M4 setup:** thresholds come from inner models trained on 80% of each training half, while the final model uses 100%, so its scores may be slightly shifted from the ones the threshold was picked on.

## Methods

| ID | Method | Status |
| --- | --- | --- |
| M0 | No gate (baseline) | Done (week 2) |
| M1 | Retrieval-score threshold | Done (week 3) |
| M2 | NLI entailment check (`cross-encoder/nli-deberta-v3-xsmall`) | Done (week 3) |
| M3 | LLM self-check (`llama3.2:3b`, P(Yes) from token log-probabilities) | Done (week 4) |
| M4 | Learned gate: logistic regression on the M1-M3 scores (an 8-feature variant, M4-full, was an ablation) | Done (week 5); test done (week 6) |
| M5 | Re-retrieve, then gate | Not built (see Future work) |

## Run it (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .

# Data and retrieval
.\.venv\Scripts\python.exe scripts\download_data.py --config configs\week1_squad2.yaml
.\.venv\Scripts\python.exe scripts\build_index.py --config configs\week2_retrieval.yaml
.\.venv\Scripts\python.exe scripts\eval_retrieval.py --config configs\week2_retrieval.yaml

# M0 baseline (requires Ollama with llama3.2:3b)
.\.venv\Scripts\python.exe scripts\run_generation.py --config configs\week2_generation_m0.yaml
.\.venv\Scripts\python.exe scripts\score_generation.py --config configs\week2_generation_m0.yaml

# Week 3 gates M1 and M2 (uses the saved M0 answers; no Ollama needed)
.\.venv\Scripts\python.exe scripts\compute_gate_scores.py --config configs\week3_gates.yaml
.\.venv\Scripts\python.exe scripts\evaluate_gates.py --config configs\week3_gates.yaml

# Week 4 gate M3 (requires Ollama with llama3.2:3b; resumable)
.\.venv\Scripts\python.exe scripts\compute_self_check.py --config configs\week4_gates.yaml --probe
.\.venv\Scripts\python.exe scripts\compute_self_check.py --config configs\week4_gates.yaml
.\.venv\Scripts\python.exe scripts\evaluate_gates.py --config configs\week4_gates.yaml

# Week 5 gate M4 (uses the saved scores; no Ollama needed)
.\.venv\Scripts\python.exe scripts\compute_features.py --config configs\week5_gates.yaml
.\.venv\Scripts\python.exe scripts\evaluate_gates.py --config configs\week5_gates.yaml

# Week 6: final test evaluation (runs once; needs the committed protocol, see docs\test_protocol.md)
.\.venv\Scripts\python.exe scripts\evaluate_test.py --config configs\week6_test.yaml                       # freeze thresholds on validation
.\.venv\Scripts\python.exe scripts\run_generation.py --config configs\week6_test.yaml --allow-test-split --limit 10   # timing
.\.venv\Scripts\python.exe scripts\run_generation.py --config configs\week6_test.yaml --allow-test-split    # M0, resumable
.\.venv\Scripts\python.exe scripts\score_generation.py --config configs\week6_test.yaml --allow-test-split
.\.venv\Scripts\python.exe scripts\compute_gate_scores.py --config configs\week6_test.yaml --allow-test-split   # M1, M2
.\.venv\Scripts\python.exe scripts\compute_self_check.py --config configs\week6_test.yaml --allow-test-split    # M3, resumable
.\.venv\Scripts\python.exe scripts\compute_features.py --config configs\week6_test.yaml --allow-test-split
.\.venv\Scripts\python.exe scripts\evaluate_test.py --config configs\week6_test.yaml --allow-test-split    # M0-M4 + CIs, once

# Week 7: error analysis of M4 on test (descriptive; reads week-6 outputs only)
.\.venv\Scripts\python.exe scripts\make_error_sheet.py --config configs\week7_error_analysis.yaml         # labelling sheet; refuses to overwrite
.\.venv\Scripts\python.exe scripts\summarize_error_labels.py --config configs\week7_error_analysis.yaml   # counts the labels

# Week 8: demo app (requires Ollama with llama3.2:3b; changes no results)
.\.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py

# Tests
.\.venv\Scripts\python.exe -m pytest -q
```

Every reported number is written to `results/` by a script, and every experiment has its own config in `configs/`.

## Project structure

```
configs/            one YAML file per experiment
scripts/            download, index, generation, gate and scoring scripts
src/evidencegate/   retrieval, generation, gates (M1 to M4), sampling, splits, evaluation and demo pipeline code
app/                streamlit_app.py: the demo (display only)
tests/              pytest tests (198 passing)
results/            CSV results and plots written by the scripts
docs/               test_protocol.md (the pre-registered final-evaluation protocol); images/demo.png (demo screenshot)
```

## Related work

- Joren et al., [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037), ICLR 2025
- Chen et al., [Benchmarking Large Language Models in Retrieval-Augmented Generation](https://arxiv.org/abs/2309.01431), AAAI 2024
- Rajpurkar et al., Know What You Don't Know: Unanswerable Questions for SQuAD, ACL 2018

## Author

Sakshi Pattanashetti · [GitHub](https://github.com/sakshi-936) · [LinkedIn](https://www.linkedin.com/in/sakshi-pattanashetti)
