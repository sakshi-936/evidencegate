\# EvidenceGate



\*\*Detecting insufficient evidence in retrieval-augmented question answering.\*\*



A retrieval-augmented QA system answers questions from documents it retrieves. When those documents do not contain the answer, language models often answer anyway. EvidenceGate adds a gate between retrieval and generation that checks whether the retrieved passages are enough, and makes the system say "I don't know" when they are not.



> Status: in progress (research project, December 2026 onwards)



\## Research question



Can a lightweight evidence-sufficiency check, run before the model answers, reduce confident wrong answers when the evidence is missing, without making the system refuse questions it could have answered?



\## Pipeline



1\. \*\*Retrieve:\*\* questions and passages are embedded with `all-MiniLM-L6-v2`; FAISS returns the top 5 passages.

2\. \*\*Gate:\*\* a sufficiency score decides whether the evidence is enough (methods M1 to M5, in progress).

3\. \*\*Answer or abstain:\*\* a local `llama3.2:3b` model (via Ollama) answers from the passages, or the system replies "I don't know".



\## Data



\[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) development set (35 articles, 11,873 questions, about half unanswerable). Split 60/20/20 \*\*by article\*\* (seed 42) to avoid leakage between training and evaluation. The test split is not used until final evaluation.



\## Results so far (validation split)



\### Retrieval



| Metric | Value |

| --- | --- |

| Questions (answerable) | 1,087 |

| Recall@1 | 0.654 |

| Recall@3 | 0.834 |

| Recall@5 | 0.884 |



About 12% of answerable questions never get the correct passage in the top 5, so missing evidence comes from retrieval failures as well as unanswerable questions.



\### M0 baseline: no gate (n = 600)



The model is told to answer only from the passages or say "I don't know". Balanced sample: 300 answerable and 300 unanswerable questions.



| Group | n | Result |

| --- | --- | --- |

| Evidence present | 266 | Exact match 0.61, F1 0.73, over-refusal 4.9% |

| Evidence missing | 334 | \*\*Hallucination rate 59.9%\*\* |

| ↳ unanswerable questions | 300 | Hallucination rate 62.0% |

| ↳ retrieval missed the passage | 34 | Hallucination rate 41.2% |



\*\*Finding:\*\* when the evidence is missing, the model still answers about 6 times in 10, while it rarely refuses answerable questions. Results were stable when the sample grew from 400 to 600 questions. Every gate must lower the hallucination rate without raising over-refusal much.



\## Methods (planned)



| ID | Method |

| --- | --- |

| M0 | No gate (baseline) |

| M1 | Retrieval-score threshold |

| M2 | NLI entailment check |

| M3 | LLM self-check |

| M4 | Learned gate (logistic regression on features) |

| M5 | Re-retrieve, then gate |



\## Run it (Windows)



```powershell

py -3.12 -m venv .venv

.\\.venv\\Scripts\\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu

.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt

.\\.venv\\Scripts\\python.exe -m pip install -e .



\# Data and retrieval

.\\.venv\\Scripts\\python.exe scripts\\download\_data.py --config configs\\week1\_squad2.yaml

.\\.venv\\Scripts\\python.exe scripts\\build\_index.py --config configs\\week2\_retrieval.yaml

.\\.venv\\Scripts\\python.exe scripts\\eval\_retrieval.py --config configs\\week2\_retrieval.yaml



\# M0 baseline (requires Ollama with llama3.2:3b)

.\\.venv\\Scripts\\python.exe scripts\\run\_generation.py --config configs\\week2\_generation\_m0.yaml

.\\.venv\\Scripts\\python.exe scripts\\score\_generation.py --config configs\\week2\_generation\_m0.yaml



\# Tests

.\\.venv\\Scripts\\python.exe -m pytest -q

```



Every reported number is written to `results/` by a script, and every experiment has its own config in `configs/`.



\## Project structure



```

configs/            one YAML file per experiment

scripts/            download, index, generation and scoring scripts

src/evidencegate/   retrieval, generation, sampling, splits and evaluation code

tests/              pytest tests (69 passing)

results/            CSV results written by the scripts

```



\## Related work



\- Joren et al., \[Sufficient Context: A New Lens on Retrieval Augmented Generation Systems](https://arxiv.org/abs/2411.06037), ICLR 2025

\- Chen et al., \[Benchmarking Large Language Models in Retrieval-Augmented Generation](https://arxiv.org/abs/2309.01431), AAAI 2024

\- Rajpurkar et al., Know What You Don't Know: Unanswerable Questions for SQuAD, ACL 2018



\## Author



Sakshi Pattanashetti · \[GitHub](https://github.com/sakshi-936) · \[LinkedIn](https://www.linkedin.com/in/sakshi-pattanashetti)

