"""EvidenceGate demo: one question through retrieval, M0, the M1-M3 gate scores and the frozen M4 gate.

Run from the project folder:
    .\\.venv\\Scripts\\python.exe -m streamlit run app\\streamlit_app.py

Display only: the pipeline is in src/evidencegate/demo.py. Nothing is tuned and nothing
is written to results/. M4 and its threshold are the ones frozen on validation in week 6.
Theme: .streamlit/config.toml. Colours are from the validated reference palette; every
colour cue also has an icon or a text label, so nothing relies on colour alone.
"""

import html
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)   # config paths are relative to the project folder

from evidencegate.demo import (DemoPipeline, DemoResult, load_demo_config, load_frozen_m4,  # noqa: E402
                               load_frozen_thresholds, m4_features, ollama_status, pick_examples,
                               retrieve_passages, score_question)
from evidencegate.gate.learned import score_gate  # noqa: E402
from evidencegate.protocol import stage_path  # noqa: E402
from evidencegate.report import load_scores  # noqa: E402

DEMO_CONFIG = "configs/week8_demo.yaml"
GITHUB_URL = "https://github.com/sakshi-936/evidencegate"
OWN_QUESTION = "Type my own question"
FROZEN_NOTE = ("M4 is frozen: its weights and threshold were fixed on the validation split in week 6 "
               "(results/week6_val_*) and are not changed by this app. Answers shown here are not part of "
               "any reported result.")

# Reference palette: text inks, one calm blue for data, reserved status colours (with icon + label).
CSS = """
<style>
.eg-header {display:flex; justify-content:space-between; align-items:flex-end; gap:1rem;
  border-bottom:1px solid #e6e6e6; padding-bottom:0.75rem; margin-bottom:1.25rem;}
.eg-header h1 {font-size:2rem; margin:0; padding:0; color:#191919;}
.eg-header p {margin:0.2rem 0 0 0; color:#666666; font-size:1.02rem;}
.eg-header a {color:#1f63b3; text-decoration:none; font-weight:600; white-space:nowrap;
  border:1px solid #d5dbe3; border-radius:6px; padding:0.35rem 0.7rem;}
.eg-header a:hover {background:#f5f7fa;}
.eg-question {font-size:1.15rem; color:#191919; margin:0.25rem 0 1rem 0;}
.eg-question span {color:#666666; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.05em;
  display:block; margin-bottom:0.15rem;}
.eg-card {border-radius:10px; padding:1.1rem 1.3rem; margin:0 0 1.4rem 0; border-left:8px solid;
  color:#191919;}
.eg-card.ok {background:#ecf8ee; border-color:#0aac23;}
.eg-card.idk {background:#fff7e3; border-color:#fbb315;}
.eg-badge {font-size:0.8rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#191919;}
.eg-output {font-size:1.7rem; font-weight:650; line-height:1.25; margin:0.3rem 0 0.5rem 0;}
.eg-detail {color:#333333; font-size:0.97rem;}
.eg-detail code {background:rgba(255,255,255,0.7); color:#191919; padding:0 0.25rem; border-radius:3px;}
.eg-row {display:grid; grid-template-columns: minmax(12rem, 16rem) 1fr 11rem; gap:0.9rem; align-items:center;
  padding:0.55rem 0.4rem; border-radius:6px;}
.eg-row:hover {background:#f5f7fa;}
.eg-row.decides {background:#f5f7fa; border:1px solid #d5dbe3;}
.eg-row-label {color:#191919; font-size:0.95rem;}
.eg-row-label small {display:block; color:#666666; font-size:0.8rem;}
.eg-track {position:relative; height:12px; background:#efefef; border-radius:4px;}
.eg-fill {position:absolute; left:0; top:0; bottom:0; background:#257de0; border-radius:0 4px 4px 0;}
.eg-tick {position:absolute; top:-6px; bottom:-6px; width:2px; background:#191919; margin-left:-1px;}
.eg-row-value {color:#191919; font-variant-numeric:tabular-nums; font-size:0.95rem;}
.eg-row-value small {display:block; color:#666666; font-size:0.8rem;}
.eg-key {color:#666666; font-size:0.82rem; margin:0.3rem 0 0.2rem 0.4rem;}
.eg-key i {display:inline-block; width:2px; height:12px; background:#191919; vertical-align:middle; margin:0 0.3rem;}
.eg-key b {display:inline-block; width:18px; height:8px; background:#257de0; border-radius:0 3px 3px 0;
  vertical-align:middle; margin:0 0.3rem;}
.eg-passage {border:1px solid #e6e6e6; border-radius:8px; padding:0.8rem 1rem; margin-bottom:0.75rem; background:#ffffff;}
.eg-passage-head {display:flex; gap:0.75rem; align-items:center; margin-bottom:0.45rem; font-size:0.85rem; color:#666666;}
.eg-rank {background:#191919; color:#ffffff; border-radius:4px; padding:0.05rem 0.45rem; font-weight:700;}
.eg-source {color:#191919; font-weight:600;}
.eg-score {margin-left:auto; font-variant-numeric:tabular-nums;}
.eg-passage-text {color:#191919; line-height:1.55; font-size:0.95rem;}
.eg-passage-text mark {background:#fff1c2; color:#191919; padding:0 0.15rem; border-radius:2px;
  border-bottom:2px solid #191919; font-weight:600;}
.eg-footer {color:#666666; font-size:0.82rem; border-top:1px solid #e6e6e6; margin-top:2rem; padding-top:0.75rem;}
</style>
"""


@st.cache_resource(show_spinner="Loading models (first run only, about 20-40 s)...")
def load_pipeline(path: str) -> tuple[DemoPipeline, dict, dict]:
    """Load every model once per app session; returns (pipeline, demo config, frozen base config)."""
    import ollama
    import torch

    from evidencegate.gate.nli import NLIGate, entailment_index, load_nli_model
    from evidencegate.gate.self_check import make_self_check_gate
    from evidencegate.generate import OllamaGenerator
    from evidencegate.retrieve import MiniLMEncoder, load_index

    demo, cfg = load_demo_config(path)
    ret, gen, gate, sc = cfg["retrieval"], cfg["generation"], cfg["gate"], cfg["self_check"]
    torch.set_num_threads(int(gate["torch_threads"]))   # CPU-friendly, as in the experiments
    index, chunks, _ = load_index(ret["index_dir"], ret["embedding_model"])
    nli_model = load_nli_model(gate["nli_model"], gate["nli_max_length"])
    retry_k = sc.get("retry_top_logprobs")
    pipe = DemoPipeline(
        encoder=MiniLMEncoder(ret["embedding_model"], batch_size=ret["batch_size"]),
        index=index, chunks=chunks,
        generator=OllamaGenerator(gen["model"], gen["temperature"], gen["seed"], gen["num_ctx"], gen["num_predict"],
                                  client=ollama),
        nli=NLIGate(nli_model, entailment_index(nli_model.config.id2label)),
        self_check=make_self_check_gate(sc, sc["mode"], client=ollama),
        self_check_retry=(make_self_check_gate(sc, sc["mode"], top_logprobs=int(retry_k), client=ollama)
                          if retry_k and sc["mode"] == "logprob" else None),
        m4=load_frozen_m4(cfg),   # raises if the refit differs from the frozen files
        top_k=int(ret["top_k_passages"]), prompt_template=gen["prompt_template"],
        abstain_text=gen["abstain_text"], m3_fallback=float(sc["unusable_fallback_score"]),
    )
    return pipe, demo, cfg


@st.cache_data
def load_examples(path: str) -> pd.DataFrame:
    """Seeded validation examples with their saved scores (never the test split)."""
    demo, cfg = load_demo_config(path)
    feats = list(cfg["final"]["learned"]["M4"]["features"])
    val = load_scores(cfg["final"]["val_scores_csv"], feats + ["m2_score", "m3_score"])
    ex = demo["examples"]
    return pick_examples(val, int(ex["n_per_group"]), int(ex["seed"]))


# ---- small HTML helpers (all user/model text is escaped) ----

def example_label(row: pd.Series) -> str:
    """Dropdown text for one example."""
    kind = "Unanswerable" if row["is_impossible"] else "Answerable"
    return f"{kind}: {row['question']}"


def highlight(text: str, answer: str | None) -> str:
    """Escape text and wrap every case-insensitive occurrence of the answer in <mark>."""
    needle = (answer or "").strip().rstrip(".,;:!?").strip()
    if len(needle) < 2:
        return html.escape(text)
    out, last = [], 0
    for m in re.finditer(re.escape(needle), text, flags=re.IGNORECASE):
        out += [html.escape(text[last:m.start()]), f"<mark>{html.escape(m.group())}</mark>"]
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def source_name(chunk_id: str) -> str:
    """'Title_With_Underscores#14#0' -> 'Title With Underscores · paragraph 14'."""
    parts = chunk_id.rsplit("#", 2)
    if len(parts) != 3:
        return chunk_id
    return f"{parts[0].replace('_', ' ')} · paragraph {parts[1]}"


def score_row(name: str, desc: str, score: float, threshold: float, decides: bool = False) -> str:
    """One bar on a 0-1 scale with the frozen threshold as a black tick; the text says above/below too."""
    pct = lambda v: f"{100 * min(max(v, 0.0), 1.0):.1f}%"   # noqa: E731
    side = "at or above" if score >= threshold else "below"
    role = "decides the output" if decides else "shown for reference"
    title = f"{name}: {score:.4f}, {side} its frozen threshold {threshold:.4f} ({role})"
    return (f'<div class="eg-row{" decides" if decides else ""}" title="{html.escape(title)}">'
            f'<div class="eg-row-label"><b>{name}</b>{" · decides" if decides else ""}<small>{desc}</small></div>'
            f'<div class="eg-track" role="img" aria-label="{html.escape(title)}">'
            f'<div class="eg-fill" style="width:{pct(score)}"></div>'
            f'<div class="eg-tick" style="left:{pct(threshold)}"></div></div>'
            f'<div class="eg-row-value"><b>{score:.3f}</b><small>{side} t = {threshold:.3f}</small></div></div>')


# ---- page sections ----

def show_header() -> None:
    """Project name, tagline and GitHub link."""
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="eg-header"><div><h1>EvidenceGate</h1>'
                f'<p>Retrieval QA that says "I don\'t know" when the retrieved evidence is not enough.</p></div>'
                f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub ↗</a></div>',
                unsafe_allow_html=True)


def show_sidebar(examples: pd.DataFrame) -> str:
    """How it works, plus the example picker; returns the chosen label."""
    with st.sidebar:
        st.markdown("### How it works")
        st.markdown(
            "1. **Retrieve** the top 5 Wikipedia passages (MiniLM + FAISS).\n"
            "2. **M0** — `llama3.2:3b` answers from those passages.\n"
            "3. **Score the evidence:**\n"
            "   - **M1** top-1 retrieval similarity\n"
            "   - **M2** NLI: do the passages entail the answer?\n"
            "   - **M3** self-check: the LLM's P(Yes) that the passages suffice\n"
            "4. **M4** — a logistic regression on M1–M3, *frozen on validation*. "
            "Below its threshold, the answer becomes \"I don't know\".")
        st.divider()
        st.markdown("### Try an example")
        labels = [example_label(r) for _, r in examples.iterrows()] + [OWN_QUESTION]
        choice = st.radio("Random sample from the validation split (never test)", labels, index=0)
        st.caption("Answerable / unanswerable is the SQuAD 2.0 label, shown so you can judge the output.")
    return choice


def show_result_card(r: DemoResult) -> None:
    """Large result card: icon + label + colour, so the outcome never depends on colour alone."""
    m4_vs_t = f"M4 = <code>{r.m4:.3f}</code> vs threshold <code>{r.threshold:.3f}</code>"
    if r.m0_abstained:
        cls, badge = "idk", "✋ I don't know · M0 abstained"
        detail = f"The model itself said it could not answer, so the gate keeps the abstention ({m4_vs_t})."
    elif r.gate_abstained:
        cls, badge = "idk", "✋ I don't know · withheld by the gate"
        detail = (f"{m4_vs_t}: below the threshold, so the evidence looks insufficient and M0's answer "
                  f"<b>“{html.escape(r.m0_answer)}”</b> is withheld.")
    else:
        cls, badge = "ok", "✓ Answered · evidence looks sufficient"
        detail = f"{m4_vs_t}: at or above the threshold, so M0's answer is kept."
    st.markdown(f'<div class="eg-card {cls}" role="status"><div class="eg-badge">{badge}</div>'
                f'<div class="eg-output">{html.escape(r.final_output)}</div>'
                f'<div class="eg-detail">{detail}</div></div>', unsafe_allow_html=True)


def show_scores(r: DemoResult, thresholds: dict[str, float]) -> None:
    """The four scores as bars with their frozen thresholds; a plain table for exact values."""
    m3_desc = {"top10": "LLM self-check, P(Yes)", "retry": "LLM self-check, P(Yes) · after top-20 retry",
               "fallback": "LLM self-check · no Yes/No reply, fallback 0.5"}[r.m3_how]
    rows = [("M1", "Top-1 retrieval similarity", r.m1, thresholds["M1"], False),
            ("M2", "NLI entailment, best passage", r.m2, thresholds["M2"], False),
            ("M3", m3_desc, r.m3, thresholds["M3"], False),
            ("M4", "Learned gate, P(sufficient)", r.m4, r.threshold, True)]
    st.markdown("#### Evidence scores")
    st.markdown("".join(score_row(*row) for row in rows)
                + '<div class="eg-key">Scale 0–1, higher = evidence looks more sufficient. '
                  '<b></b>score <i></i>frozen validation threshold. Only M4\'s threshold decides the output; '
                  'M1–M3 feed into M4.</div>', unsafe_allow_html=True)
    with st.expander("Scores as a table"):
        table = pd.DataFrame([{"Method": n, "What it measures": d, "Score": round(s, 6),
                               "Frozen threshold": round(t, 6), "Decides output": "yes" if dec else "no"}
                              for n, d, s, t, dec in rows])
        st.dataframe(table, hide_index=True)


def show_passages(passages: list, answer: str | None) -> None:
    """Passage cards with rank, source and score; M0's answer is highlighted where it appears."""
    st.markdown("#### Retrieved passages")
    found = answer is not None and "<mark>" in "".join(highlight(p.text, answer) for p in passages)
    if answer is not None:
        st.caption("Highlighted and underlined: M0's answer where it appears in a passage." if found
                   else "M0's answer does not appear word for word in these passages.")
    cards = []
    for i, p in enumerate(passages, start=1):
        cards.append(f'<div class="eg-passage"><div class="eg-passage-head"><span class="eg-rank">#{i}</span>'
                     f'<span class="eg-source">{html.escape(source_name(p.chunk_id))}</span>'
                     f'<span class="eg-score">cosine {p.score:.3f}</span></div>'
                     f'<div class="eg-passage-text">{highlight(p.text, answer)}</div></div>')
    st.markdown("".join(cards), unsafe_allow_html=True)


def show_saved(row: pd.Series, pipe: DemoPipeline, r: DemoResult | None) -> None:
    """For an example: the scores saved in the validation run next to the live ones."""
    x = np.asarray([m4_features(row["m1_score"], row["m2_score"], row["m3_score"], pipe.m4.features)])
    saved_m4 = float(score_gate(pipe.m4.model, x)[0])
    live = {} if r is None else {"M0 answer": r.m0_answer, "M1": r.m1, "M2": r.m2, "M3": r.m3, "M4": r.m4}
    saved = {"M0 answer": row["answer"], "M1": row["m1_score"], "M2": row["m2_score"], "M3": row["m3_score"],
             "M4": saved_m4}

    def fmt(v: object) -> str:
        """Scores to 6 decimals (as stored in the CSVs); text unchanged."""
        return f"{v:.6f}" if isinstance(v, float) else str(v)

    rows = [{"": k, "Saved (validation run)": fmt(saved[k]), "Live (this run)": fmt(live.get(k, "-"))}
            for k in saved]
    with st.expander("Reproducibility: saved validation scores vs this live run"):
        st.dataframe(pd.DataFrame(rows).astype(str), hide_index=True)
        st.caption("Small differences can come from a different Ollama or library version. "
                   "The saved M4 value is the frozen model applied to the saved scores.")


def main() -> None:
    """Header, sidebar, question box, then result card, scores and passages."""
    st.set_page_config(page_title="EvidenceGate demo", page_icon="🔎", layout="wide")
    show_header()

    pipe, demo, cfg = load_pipeline(DEMO_CONFIG)
    examples = load_examples(DEMO_CONFIG)
    thresholds = load_frozen_thresholds(stage_path(cfg, "frozen_thresholds", None))
    choice = show_sidebar(examples)

    labels = [example_label(r) for _, r in examples.iterrows()]
    example_row = examples.iloc[labels.index(choice)] if choice in labels else None
    default = "" if example_row is None else str(example_row["question"])
    col_q, col_btn = st.columns([6, 1], vertical_alignment="bottom")
    with col_q:   # the key follows the choice, so picking another example refills the box
        question = st.text_input("Question", value=default, key=f"q::{choice}",
                                 placeholder="Ask something about a SQuAD 2.0 Wikipedia article").strip()
    with col_btn:
        run = st.button("Run", type="primary", disabled=not question, width="stretch")
    if example_row is not None and question != default:
        example_row = None   # edited: it is no longer the saved example

    if run:
        st.markdown(f'<div class="eg-question"><span>Question</span>{html.escape(question)}</div>',
                    unsafe_allow_html=True)
        passages = retrieve_passages(question, pipe)
        import ollama

        ok, message = ollama_status(ollama, cfg["generation"]["model"])
        result = None
        if not ok:
            st.error(f"**Can't reach the language model.** {message}  \nRetrieval still works, so the passages "
                     "and M1 are shown below; M0, M2, M3 and M4 need the model.", icon="⚠️")
            st.markdown(score_row("M1", "Top-1 retrieval similarity", passages[0].score, thresholds["M1"]),
                        unsafe_allow_html=True)
        else:
            try:
                with st.spinner("Asking llama3.2:3b for the answer and the self-check (about 10-30 s on CPU)..."):
                    result = score_question(question, passages, pipe)
            except ConnectionError:
                st.error("**Lost the connection to Ollama during the run.** Check that Ollama is still running, "
                         "then press Run again.", icon="⚠️")
        if result is not None:
            show_result_card(result)
            show_scores(result, thresholds)
        if example_row is not None:
            show_saved(example_row, pipe, result)
        show_passages(passages, None if result is None or result.m0_abstained else result.m0_answer)
    else:
        st.info("Pick an example in the sidebar or type a question, then press **Run**.", icon="👈")

    st.markdown(f'<div class="eg-footer">{html.escape(FROZEN_NOTE)}</div>', unsafe_allow_html=True)


main()
