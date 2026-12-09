# EvidenceGate

**Detecting insufficient evidence in retrieval-augmented question answering.**

A retrieval-augmented QA system answers questions from documents it retrieves. When those documents do not contain the answer, language models often answer anyway. EvidenceGate adds a gate between retrieval and generation that checks whether the retrieved passages are enough, and makes the system say "I don't know" when they are not.

> Status: in progress. Project planned in November 2026; implementation started and code was first pushed to GitHub in December 2026.
## Research question

Can a lightweight evidence-sufficiency check, run before the model answers, reduce confident wrong answers when the evidence is missing, without making the system refuse questions it could have answered?

## Pipeline

1. **Retrieve:** questions and passages are embedded with `all-MiniLM-L6-v2`; FAISS returns the top 5 passages.
2. **Gate:** a sufficiency score decides whether the evidence is enough. If the score is below a threshold, the answer is replaced by "I don't know". M1 and M2 are evaluated; M3 to M5 are in progress.
3. **Answer or abstain:** a local `llama3.2:3b` model (via Ollama) answers from the passages, or the system replies "I don't know".

## Data

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) development set (35 articles, 11,873 questions, about half unanswerable). Split 60/20/20 **by article** (seed 42) to avoid leakage between training and evaluation. The test split is not used until final evaluation.

## Results so far (validation split)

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

## Methods

| ID | Method | Status |
| --- | --- | --- |
| M0 | No gate (baseline) | Done (week 2) |
| M1 | Retrieval-score threshold | Done (week 3) |
| M2 | NLI entailment check (`cross-encoder/nli-deberta-v3-xsmall`) | Done (week 3) |
| M3 | LLM self-check | Planned |
| M4 | Learned gate (logistic regression on features) | Planned |
| M5 | Re-retrieve, then gate | Planned |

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

# Tests
.\.venv\Scripts\python.exe -m pytest -q
```

Every reported number is written to `results/` by a script, and every experiment has its own config in `configs/`.

## Project structure

```
configs/            one YAML file per experiment
scripts/            download, index, generation, gate and scoring scripts
src/evidencegate/   retrieval, generation, gates (M1, M2), sampling, splits and evaluation code
tests/              pytest tests (95 passing)
results/            CSV results and plots written by the scripts
```

## Related work

- Joren et al., [Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037), ICLR 2025
- Chen et al., [Benchmarking Large Language Models in Retrieval-Augmented Generation](https://arxiv.org/abs/2309.01431), AAAI 2024
- Rajpurkar et al., Know What You Don't Know: Unanswerable Questions forte SQuAD, ACL 2018

## Author

Sakshi Pattanashetti · [GitHub](https://github.com/sakshi-936) · [LinkedIn](https://www.linkedin.com/in/sakshi-pattanashetti)
