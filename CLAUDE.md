\# EvidenceGate



Research project by Sakshi Pattanashetti. A retrieval-augmented QA system that

detects when retrieved passages are insufficient to answer a question, and abstains.



\## Research question

Can a lightweight evidence-sufficiency check before generation reduce confident

wrong answers on unanswerable questions, without raising over-refusal on

answerable ones?



\## Stack

Python 3.12, sentence-transformers, FAISS, rank\_bm25, Ollama (local llama3.2:3b),

Hugging Face NLI cross-encoder, scikit-learn, pandas, matplotlib, Streamlit, pytest.

Windows laptop, 8 GB RAM, no GPU: keep memory use low and prefer CPU-friendly models.



\## Layout

src/evidencegate/   ingest.py, retrieve.py, generate.py, gate/, evaluate.py

scripts/            download\_data.py, run\_experiment.py

configs/            one YAML per experiment

results/            CSVs and plots written by scripts only

app/                streamlit\_app.py

tests/              pytest

LEARNING.md         my own notes on what each part does



\## Rules

\- I am learning ML through this project. Explain what you do and why, briefly.

\- Plan before coding; wait for my approval on plans.

\- Small functions with docstrings and type hints. No notebooks for core logic.

\- Fix random seeds. Keep train, validation and test splits separate; never tune on test.

\- Every reported number must come from a script that writes to results/.

\- I write evaluate.py metrics and the logistic-regression gate myself; review them, do not write them.

\- data/ and model files are gitignored.

\- Do not make git commits; I commit myself.

\- After each milestone, propose an update to README.md (results tables, methods status, run commands) using only numbers from results/. I review and commit it myself.

