"""EvidenceGate demo: one question through retrieval, M0, the M1-M3 gate scores and the frozen M4 gate.

Run from the project folder:
    .\\.venv\\Scripts\\python.exe -m streamlit run app\\streamlit_app.py

Display only: the pipeline is in src/evidencegate/demo.py. Nothing is tuned and nothing
is written to results/. M4 and its threshold are the ones frozen on validation in week 6.
Theme: .streamlit/config.toml. Colours are from the validated reference palette; every
colour cue also has an icon or a text label, so nothing relies on colour alone.
Layout: light grey page, white cards (st.container(key="card_*") styled via its st-key-* class),
content centred at max 1150 px; result and scores sit side by side on wide screens and stack on narrow ones.
Before a run, a welcome card lists the indexed articles and one-click "Try this" questions.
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
# Test-split headline numbers, copied from README.md and checked against it: summary (line 7), the
# M0 and M4 rows of "Final results (test split, n = 600)", and the paired M4 − M0 differences table
# (−13.9 and +8.7 points). The protocol is pre-registered in docs/test_protocol.md. This app does not
# compute them; they come from results/ via the week 6 script.
# (label, value, arrow, change, plain-language reading)
KPI_TILES = (("Hallucination", "54.9% → 41.0%", "▼", "−13.9 pts", "lower is better"),
             ("Over-refusal", "1.8% → 10.5%", "▲", "+8.7 pts", "the cost"),
             ("Test set", "n = 600", "", "", "pre-registered, run once"))
# "Try this" extras: a validation question where the gate helped (see LEARNING.md, week 8),
# found by its SQuAD id so its saved label and scores come from results/, and one out-of-scope question.
WALTER_CAMP_ID = "5a823e6f31013a001a335330"
OUT_OF_SCOPE_Q = "Who won the 2022 FIFA World Cup?"
# Stepper: (label, what happens there)
STEPS = (("Retrieve", "top-5 passages"), ("Answer", "M0 · llama3.2:3b"), ("Score", "M1 · M2 · M3"),
         ("Gate", "M4 · frozen"), ("Output", "answer or “I don't know”"))
# Step state -> (text under the step, glyph in the circle; None = the step number)
STEP_STATES = {"todo": ("", None), "active": ("running…", None), "done": ("done", "✓"),
               "ok": ("Answered", "✓"), "idk": ("I don't know", "?"), "off": ("not run", "–")}

# Reference palette: text inks, one calm blue for data, reserved status colours (with icon + label).
CSS = """
<style>
/* page frame: small top padding, centred content. The top bar is transparent and lets clicks
   through (except its own buttons), so it never blocks the GitHub link underneath it. */
[data-testid="stMainBlockContainer"], .block-container {max-width:1150px; margin:0 auto;
  padding-top:1rem; padding-bottom:3rem;}
[data-testid="stHeader"] {background:transparent; pointer-events:none;}
[data-testid="stHeader"] button, [data-testid="stHeader"] a {pointer-events:auto;}
/* sidebar: smaller text, less space at the top */
[data-testid="stSidebarHeader"] {padding-top:0.5rem; padding-bottom:0; height:2.5rem;}
[data-testid="stSidebarUserContent"] {padding-top:0;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li {font-size:0.86rem;}
[data-testid="stSidebar"] h3 {font-size:1.02rem; padding:0 0 0.25rem 0;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {font-size:0.78rem;}
/* white cards: any st.container(key="card_...") */
[class*="st-key-card_"] {background:#ffffff; border:1px solid #e3e6ea; border-radius:12px;
  box-shadow:0 1px 3px rgba(16,24,40,0.06); padding:1rem 1.25rem 1.1rem 1.25rem;}
.eg-section {font-size:0.8rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase;
  color:#555555; margin:0 0 0.6rem 0;}
/* header banner */
.eg-banner {background:#eaf2fc; border:1px solid #cfe0f5; border-radius:12px; padding:1rem 1.4rem 1.1rem 1.4rem;}
.eg-banner-top {display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;}
.eg-banner h1 {font-size:1.9rem; margin:0; padding:0; color:#191919;}
.eg-banner p {margin:0.2rem 0 0 0; color:#444444; font-size:1.02rem;}
.eg-banner a {color:#1f63b3; text-decoration:none; font-weight:600; white-space:nowrap; background:#ffffff;
  border:1px solid #cfe0f5; border-radius:6px; padding:0.35rem 0.7rem;}
.eg-banner a:hover {background:#f5f7fa;}
/* KPI tiles: arrow + signed number + words, so direction never depends on colour */
.eg-kpis {display:grid; grid-template-columns:repeat(auto-fit, minmax(13rem, 1fr)); gap:0.6rem; margin-top:0.85rem;}
.eg-kpi {background:#ffffff; border:1px solid #cfe0f5; border-radius:10px; padding:0.5rem 0.8rem;}
.eg-kpi-label {font-size:0.75rem; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:#555555;}
.eg-kpi-value {font-size:1.2rem; font-weight:700; color:#191919; font-variant-numeric:tabular-nums;}
.eg-kpi-delta {font-size:0.84rem; color:#333333; font-variant-numeric:tabular-nums;}
.eg-kpi-delta b {color:#191919;}
.eg-kpis-note {grid-column:1/-1; font-size:0.78rem; color:#555555; margin-top:-0.1rem;}
/* numbered stepper, spread across the full width */
.eg-stepper {display:flex; align-items:flex-start; width:100%; margin:0.9rem 0 0.4rem 0; padding:0; list-style:none;}
.eg-st {flex:1 1 0; display:flex; flex-direction:column; align-items:center; text-align:center; position:relative;
  min-width:0; margin:0 !important; padding:0 !important;}
.eg-st::before {content:""; position:absolute; top:15px; left:-50%; right:50%; height:2px; background:#cfd6df;}
.eg-st:first-child::before {display:none;}
.eg-st.done::before, .eg-st.active::before, .eg-st.ok::before, .eg-st.idk::before {background:#257de0;}
.eg-dot {position:relative; z-index:1; width:32px; height:32px; border-radius:50%; border:2px solid #9aa6b5;
  background:#ffffff; color:#444444; font-weight:700; font-size:0.9rem; display:flex; align-items:center;
  justify-content:center;}
.eg-st.active .eg-dot {border-color:#257de0; color:#1f63b3; box-shadow:0 0 0 4px #d6e6fa;}
.eg-st.done .eg-dot {background:#257de0; border-color:#257de0; color:#ffffff;}
.eg-st.ok .eg-dot {background:#ecf8ee; border:3px solid #0aac23; color:#191919;}
.eg-st.idk .eg-dot {background:#fff7e3; border:3px solid #fbb315; color:#191919;}
.eg-st.off .eg-dot {border-style:dashed; color:#666666;}
.eg-st-label {font-size:0.88rem; font-weight:650; color:#191919; margin-top:0.3rem;}
.eg-st-sub {font-size:0.75rem; color:#666666; padding:0 0.25rem;}
.eg-st-state {font-size:0.78rem; font-weight:700; color:#191919;}
@media (prefers-reduced-motion: no-preference) {
  .eg-st.active .eg-dot {animation:eg-pulse 1.2s ease-in-out infinite;}
  @keyframes eg-pulse {50% {box-shadow:0 0 0 7px #e6effb;}}
}
/* welcome card */
.eg-lead {font-size:1rem; color:#191919; margin:0 0 0.6rem 0;}
.eg-topics {display:flex; flex-wrap:wrap; gap:0.35rem; margin-bottom:0.9rem;}
.eg-topic {background:#f4f6f9; border:1px solid #e3e6ea; border-radius:999px; padding:0.05rem 0.6rem;
  font-size:0.78rem; color:#333333;}
/* result card */
.eg-card {border-radius:10px; padding:0.9rem 1.1rem; border-left:8px solid; color:#191919;}
.eg-card.ok {background:#ecf8ee; border-color:#0aac23;}
.eg-card.idk {background:#fff7e3; border-color:#fbb315;}
.eg-badge {font-size:0.8rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase; color:#191919;}
.eg-compare {display:grid; grid-template-columns:repeat(auto-fit, minmax(10rem, 1fr)); gap:0.75rem;
  margin:0.6rem 0 0.7rem 0;}
.eg-cell {background:rgba(255,255,255,0.75); border:1px solid rgba(0,0,0,0.08); border-radius:8px;
  padding:0.55rem 0.75rem;}
.eg-cell span {display:block; color:#555555; font-size:0.78rem; font-weight:700; letter-spacing:0.05em;
  text-transform:uppercase;}
.eg-cell div {font-size:1.25rem; font-weight:650; line-height:1.3; margin-top:0.15rem; overflow-wrap:anywhere;}
.eg-cell.final {border:2px solid #191919;}
.eg-detail {color:#333333; font-size:0.95rem;}
.eg-detail code {background:rgba(255,255,255,0.7); color:#191919; padding:0 0.25rem; border-radius:3px;}
/* score bars: short track, sized for half the page */
.eg-row {display:grid; grid-template-columns: minmax(6.5rem, 9.5rem) 1fr 7.5rem; gap:0.75rem; align-items:center;
  padding:0.5rem 0.4rem; border-radius:6px;}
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
/* small tables inside expanders: wrap text instead of clipping it */
.eg-table {width:100%; border-collapse:collapse; font-size:0.85rem; color:#191919; table-layout:auto;}
.eg-table th {text-align:left; font-weight:700; color:#444444; border-bottom:2px solid #d5dbe3;
  padding:0.35rem 0.5rem; vertical-align:bottom;}
.eg-table td {border-bottom:1px solid #eceff3; padding:0.35rem 0.5rem; vertical-align:top; overflow-wrap:anywhere;}
.eg-table td.num, .eg-table th.num {text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap;}
.eg-footer {color:#555555; font-size:0.8rem; border-top:1px solid #e6e6e6; margin-top:0.9rem; padding-top:0.6rem;}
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


@st.cache_data
def load_val_row(path: str, question_id: str) -> pd.Series | None:
    """One validation row (question, SQuAD label, saved scores) by its SQuAD id; None if absent."""
    demo, cfg = load_demo_config(path)
    feats = list(cfg["final"]["learned"]["M4"]["features"])
    val = load_scores(cfg["final"]["val_scores_csv"], feats + ["m2_score", "m3_score"])
    hit = val[val["id"] == question_id]
    return None if hit.empty else hit.iloc[0]


def try_questions(examples: pd.DataFrame, extra: pd.Series | None) -> list[tuple[str, str, pd.Series | None]]:
    """(kind, question, saved validation row or None) for the "Try this" buttons.

    Two answerable and two unanswerable from the seeded validation sample, the Walter Camp
    question, then one out-of-scope question. Kinds are the SQuAD 2.0 labels.
    """
    rows = [r for imp in (False, True) for _, r in examples[examples["is_impossible"] == imp].head(2).iterrows()]
    if extra is not None and extra["id"] not in {r["id"] for r in rows}:
        rows.append(extra)
    items = [("Unanswerable" if r["is_impossible"] else "Answerable", str(r["question"]), r) for r in rows]
    return items + [("Out of scope", OUT_OF_SCOPE_Q, None)]


def article_titles(chunks: list) -> list[str]:
    """Sorted, readable article titles of every chunk in the loaded index."""
    return sorted({c.title.replace("_", " ") for c in chunks}, key=str.casefold)


# ---- small HTML helpers (all user/model text is escaped) ----

def example_label(row: pd.Series) -> str:
    """Full, unique text for one example (the radio's value; the sidebar shows short_label)."""
    kind = "Unanswerable" if row["is_impossible"] else "Answerable"
    return f"{kind}: {row['question']}"


def short_label(label: str, limit: int = 45) -> str:
    """Sidebar text: a small Answerable/Unanswerable tag, then the question cut to about `limit` characters.

    The tag carries the word as well as a colour. Markdown characters in the question are escaped.
    """
    kind, sep, question = label.partition(": ")
    if not sep or kind not in ("Answerable", "Unanswerable"):
        return label   # "Type my own question"
    if len(question) > limit:
        question = question[:limit].rstrip(" ,;:") + "…"
    question = re.sub(r"([\\`*_\[\]{}()#+\-.!$~|<>])", r"\\\1", question)
    badge = ":blue-badge[Answerable]" if kind == "Answerable" else ":orange-badge[Unanswerable]"
    return f"{badge} {question}"


def html_table(headers: list[str], rows: list[list[object]], numeric: set[str] = frozenset()) -> str:
    """A plain HTML table (escaped) that wraps long text; columns named in `numeric` are right-aligned."""
    cls = lambda h: ' class="num"' if h in numeric else ""   # noqa: E731
    head = "".join(f"<th{cls(h)}>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td{cls(h)}>{html.escape(str(v))}</td>" for h, v in zip(headers, row))
                   + "</tr>" for row in rows)
    return f'<table class="eg-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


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
    """Tinted banner: project name, tagline, GitHub link and three KPI tiles from the README test results."""
    st.markdown(CSS, unsafe_allow_html=True)
    tiles = "".join(
        f'<div class="eg-kpi"><div class="eg-kpi-label">{label}</div><div class="eg-kpi-value">{value}</div>'
        f'<div class="eg-kpi-delta">{f"<b>{arrow} {change}</b>, " if change else ""}{note}</div></div>'
        for label, value, arrow, change, note in KPI_TILES)
    st.markdown(f'<div class="eg-banner"><div class="eg-banner-top"><div><h1>EvidenceGate</h1>'
                f'<p>Retrieval QA that says "I don\'t know" when the retrieved evidence is not enough.</p></div>'
                f'<a href="{GITHUB_URL}" target="_blank" rel="noopener">GitHub ↗</a></div>'
                f'<div class="eg-kpis">{tiles}<div class="eg-kpis-note">Final test results: no gate (M0) → '
                f'learned gate (M4). ▼ = went down, ▲ = went up.</div></div></div>', unsafe_allow_html=True)


def stepper(states: list[str]) -> str:
    """Five numbered circles across the page; each state shows as a glyph and a word, not colour alone."""
    items = []
    for i, ((label, sub), state) in enumerate(zip(STEPS, states), start=1):
        word, glyph = STEP_STATES[state]
        aria = f"Step {i}, {label}: {word or 'waiting'}"
        items.append(f'<li class="eg-st {state}" aria-label="{html.escape(aria)}">'
                     f'<div class="eg-dot" aria-hidden="true">{glyph or i}</div>'
                     f'<div class="eg-st-label">{label}</div><div class="eg-st-sub">{html.escape(sub)}</div>'
                     f'<div class="eg-st-state">{word}</div></li>')
    return f'<ol class="eg-stepper" aria-label="Pipeline progress">{"".join(items)}</ol>'


def outcome_state(r: DemoResult | None) -> str:
    """Step 5's state: answered, I don't know, or not run (no result)."""
    if r is None:
        return "off"
    return "idk" if r.m0_abstained or r.gate_abstained else "ok"


def show_sidebar(examples: pd.DataFrame) -> str:
    """Example picker first, then a collapsed "How it works"; returns the chosen label.

    Picking an example clears any "Try this" question, so the box follows the sidebar again.
    """
    with st.sidebar:
        st.markdown("### Try an example")
        labels = [example_label(r) for _, r in examples.iterrows()] + [OWN_QUESTION]
        choice = st.radio("Random sample from the validation split (never test)", labels, index=0,
                          format_func=short_label, key="example_choice",
                          on_change=lambda: st.session_state.pop("try_q", None))
        st.caption("Answerable / unanswerable is the SQuAD 2.0 label, shown so you can judge the output.")
        with st.expander("How it works", expanded=False):
            st.markdown(
                "1. **Retrieve** the top 5 Wikipedia passages (MiniLM + FAISS).\n"
                "2. **Answer:** M0 (`llama3.2:3b`) answers from them.\n"
                "3. **Score:** M1 retrieval similarity, M2 NLI entailment, M3 LLM self-check.\n"
                "4. **Gate:** M4, a logistic regression on M1–M3, *frozen on validation*.\n"
                "5. **Output:** below M4's threshold, the answer becomes \"I don't know\".")
    return choice


def try_this(question: str) -> None:
    """Button callback: put the question in the box and run it on this rerun."""
    st.session_state["try_q"] = question
    st.session_state["auto_run"] = True


def show_welcome(titles: list[str], tries: list[tuple[str, str, pd.Series | None]]) -> None:
    """Empty state: what the system knows (titles from the index) and one-click questions."""
    chips = "".join(f'<span class="eg-topic">{html.escape(t)}</span>' for t in titles)
    st.markdown(f'<div class="eg-section">Start here</div>'
                f'<p class="eg-lead">The system only knows {len(titles)} Wikipedia articles from SQuAD 2.0. '
                f'Ask about one of them.</p><div class="eg-topics" aria-label="Articles in the index">{chips}</div>'
                f'<div class="eg-section">Try this</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (kind, question, _) in enumerate(tries):
        with cols[i % 2]:
            st.button(f"▶ **{kind}:** {question}", key=f"try::{i}", on_click=try_this, args=(question,),
                      width="stretch")
    st.caption("Clicking fills the question box and runs it. Answerable / Unanswerable are the SQuAD 2.0 "
               "labels; out of scope means none of the articles covers it.")
    show_footer()


def show_footer() -> None:
    """The frozen-M4 note, placed inside the last card on the page."""
    st.markdown(f'<div class="eg-footer">{html.escape(FROZEN_NOTE)}</div>', unsafe_allow_html=True)


def show_result_card(r: DemoResult) -> None:
    """Result card with M0's answer and the final output side by side; icon + label + colour."""
    m4_vs_t = f"M4 = <code>{r.m4:.3f}</code> vs threshold <code>{r.threshold:.3f}</code>"
    if r.m0_abstained:
        cls, badge = "idk", "? I don't know · M0 abstained"
        detail = f"The model itself said it could not answer, so the gate keeps the abstention ({m4_vs_t})."
    elif r.gate_abstained:
        cls, badge = "idk", "? I don't know · withheld by the gate"
        detail = f"{m4_vs_t}: below the threshold, so the evidence looks insufficient and M0's answer is withheld."
    else:
        cls, badge = "ok", "✓ Answered · evidence looks sufficient"
        detail = f"{m4_vs_t}: at or above the threshold, so M0's answer is kept."
    st.markdown('<div class="eg-section">Result</div>'
                f'<div class="eg-card {cls}" role="status"><div class="eg-badge">{badge}</div>'
                f'<div class="eg-compare">'
                f'<div class="eg-cell"><span>M0 said</span><div>{html.escape(r.m0_answer)}</div></div>'
                f'<div class="eg-cell final"><span>→ Final output</span><div>{html.escape(r.final_output)}</div>'
                f'</div></div><div class="eg-detail">{detail}</div></div>', unsafe_allow_html=True)


def show_scores(r: DemoResult, thresholds: dict[str, float]) -> None:
    """The four scores as bars with their frozen thresholds; a plain table for exact values."""
    m3_desc = {"top10": "LLM self-check, P(Yes)", "retry": "LLM self-check, P(Yes) · after top-20 retry",
               "fallback": "LLM self-check · no Yes/No reply, fallback 0.5"}[r.m3_how]
    rows = [("M1", "Top-1 retrieval similarity", r.m1, thresholds["M1"], False),
            ("M2", "NLI entailment, best passage", r.m2, thresholds["M2"], False),
            ("M3", m3_desc, r.m3, thresholds["M3"], False),
            ("M4", "Learned gate, P(sufficient)", r.m4, r.threshold, True)]
    st.markdown('<div class="eg-section">Evidence scores</div>', unsafe_allow_html=True)
    st.markdown("".join(score_row(*row) for row in rows)
                + '<div class="eg-key">Scale 0–1, higher = evidence looks more sufficient. '
                  '<b></b>score <i></i>frozen validation threshold. Only M4\'s threshold decides the output; '
                  'M1–M3 feed into M4.</div>', unsafe_allow_html=True)
    with st.expander("Scores as a table", expanded=False):
        st.markdown(html_table(["Method", "What it measures", "Score", "Frozen threshold", "Decides"],
                               [[n, d, f"{s:.6f}", f"{t:.6f}", "yes" if dec else "no"] for n, d, s, t, dec in rows],
                               numeric={"Score", "Frozen threshold"}), unsafe_allow_html=True)


def show_passages(passages: list, answer: str | None) -> None:
    """Passage cards with rank, source and score; M0's answer is highlighted where it appears."""
    st.markdown('<div class="eg-section">Retrieved passages</div>', unsafe_allow_html=True)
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
    with st.expander("Reproducibility: saved validation scores vs this live run", expanded=False):
        # not right-aligned: the "M0 answer" row holds text, which must be able to wrap
        st.markdown(html_table(list(rows[0]), [list(r.values()) for r in rows]), unsafe_allow_html=True)
        st.caption("Small differences can come from a different Ollama or library version. "
                   "The saved M4 value is the frozen model applied to the saved scores.")


def main() -> None:
    """Header and stepper, question card, then welcome card or result | scores and passages."""
    st.set_page_config(page_title="EvidenceGate demo", layout="wide",
                       initial_sidebar_state="expanded")
    show_header()
    strip = st.empty()   # the stepper; redrawn as each step finishes
    strip.markdown(stepper(["todo"] * 5), unsafe_allow_html=True)

    pipe, demo, cfg = load_pipeline(DEMO_CONFIG)
    examples = load_examples(DEMO_CONFIG)
    thresholds = load_frozen_thresholds(stage_path(cfg, "frozen_thresholds", None))
    choice = show_sidebar(examples)
    tries = try_questions(examples, load_val_row(DEMO_CONFIG, WALTER_CAMP_ID))

    # The box shows a "Try this" question if one was clicked, otherwise the sidebar choice.
    try_q = st.session_state.get("try_q")
    if try_q is not None:
        example_row = next((row for _, q, row in tries if q == try_q), None)
        default, box_key = try_q, f"q::try::{try_q}"
    else:
        labels = [example_label(r) for _, r in examples.iterrows()]
        example_row = examples.iloc[labels.index(choice)] if choice in labels else None
        default, box_key = ("" if example_row is None else str(example_row["question"])), f"q::{choice}"
    with st.container(key="card_query"):
        col_q, col_btn = st.columns([6, 1], vertical_alignment="bottom")
        with col_q:   # the key follows the source, so a new example or "Try this" refills the box
            question = st.text_input("Question", value=default, key=box_key,
                                     placeholder="Ask something about one of the articles below").strip()
        with col_btn:
            clicked = st.button("Run", type="primary", disabled=not question, width="stretch")
    auto_run = st.session_state.pop("auto_run", False)   # always cleared, so it fires only once
    run = (clicked or auto_run) and bool(question)
    if example_row is not None and question != default:
        example_row = None   # edited: it is no longer the saved example

    if not run:
        with st.container(key="card_welcome"):
            show_welcome(article_titles(pipe.chunks), tries)
        return

    strip.markdown(stepper(["active", "todo", "todo", "todo", "todo"]), unsafe_allow_html=True)
    passages = retrieve_passages(question, pipe)
    strip.markdown(stepper(["done", "todo", "todo", "todo", "todo"]), unsafe_allow_html=True)
    import ollama

    ok, message = ollama_status(ollama, cfg["generation"]["model"])
    result, error = None, None
    if not ok:
        error = (f"**Can't reach the language model.** {message}  \nRetrieval still works, so the passages "
                 "and M1 are shown; M0, M2, M3 and M4 need the model.")
    else:
        # score_question (src/) runs Answer, Score and Gate in one call, so they finish together.
        strip.markdown(stepper(["done", "active", "active", "active", "todo"]), unsafe_allow_html=True)
        try:
            with st.spinner("Asking llama3.2:3b for the answer and the self-check (about 10-30 s on CPU)..."):
                result = score_question(question, passages, pipe)
        except ConnectionError:
            error = ("**Lost the connection to Ollama during the run.** Check that Ollama is still running, "
                     "then press Run again.")
    middle = "done" if result is not None else "off"
    strip.markdown(stepper(["done", middle, middle, middle, outcome_state(result)]), unsafe_allow_html=True)

    col_result, col_scores = st.columns(2, gap="medium")   # stacks automatically on narrow screens
    with col_result, st.container(key="card_result"):
        if result is not None:
            show_result_card(result)
        else:
            st.markdown('<div class="eg-section">Result</div>', unsafe_allow_html=True)
            st.error(error)   # the bold first words say what went wrong; no icon needed
        if example_row is not None:   # left column, under the result, to balance the two columns
            show_saved(example_row, pipe, result)
    with col_scores, st.container(key="card_scores"):
        if result is not None:
            show_scores(result, thresholds)
        else:
            st.markdown('<div class="eg-section">Evidence scores</div>'
                        + score_row("M1", "Top-1 retrieval similarity", passages[0].score, thresholds["M1"]),
                        unsafe_allow_html=True)
    with st.container(key="card_passages"):
        show_passages(passages, None if result is None or result.m0_abstained else result.m0_answer)
        show_footer()


main()
