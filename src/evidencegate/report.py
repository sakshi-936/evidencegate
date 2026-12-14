"""Shared reporting for gate evaluations: load scores, group metrics, risk-coverage plot.

Used by scripts/evaluate_gates.py (validation, cross-fit) and scripts/evaluate_test.py
(final test run), so both report numbers with exactly the same code.
"""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")   # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evidencegate.evaluate import abstention_rate, risk_coverage_curve

LABELS: dict[str, str] = {"M0": "M0: no gate", "M1": "M1: top-1 retrieval score", "M2": "M2: NLI entailment",
                          "M3": "M3: LLM self-check", "M4": "M4: learned (M1-M3 scores)",
                          "M4-full": "M4-full: learned (8 features, ablation)"}
COLORS: dict[str, str] = {"M1": "#257de0", "M2": "#f47230", "M3": "#00b894",   # categorical slots 1-5
                          "M4": "#f2a600", "M4-full": "#ee7fac"}               # (dataviz reference palette)
STYLES: dict[str, str] = {"M1": "-", "M2": "--", "M3": ":", "M4": "-", "M4-full": "-."}   # second cue besides color
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
SPLIT_NAMES: dict[str, str] = {"val": "validation", "test": "test"}


def load_scores(path: str | Path, score_cols: list[str]) -> pd.DataFrame:
    """Read the scores CSV with strict True/False columns and text answers; gate scores must be present."""
    df = pd.read_csv(path, dtype={"answer": str}, keep_default_na=False)
    for col in ("is_impossible", "sufficient", "m0_abstained"):
        df[col] = df[col].astype(str).map({"True": True, "False": False})
        if df[col].isna().any():
            raise ValueError(f"Column {col!r} in {path} has values other than True/False.")
    for col in ("exact_match", "f1", *score_cols):
        df[col] = pd.to_numeric(df[col].replace("", np.nan))
    for col in score_cols:
        if df[col].isna().any():
            raise ValueError(f"Gate score column {col!r} in {path} has missing values.")
    return df


def summarize(df: pd.DataFrame, abstained: list[bool]) -> list[dict[str, Any]]:
    """Group metrics for one system; abstentions score EM = F1 = 0 on sufficient questions."""
    d = df.assign(abstained=abstained)
    d["em_gated"] = np.where(d["abstained"], 0.0, d["exact_match"])
    d["f1_gated"] = np.where(d["abstained"], 0.0, d["f1"])
    groups = {
        "all": d,
        "sufficient": d[d["sufficient"]],
        "insufficient": d[~d["sufficient"]],
        "insufficient_unanswerable": d[~d["sufficient"] & d["is_impossible"]],
        "insufficient_retrieval_miss": d[~d["sufficient"] & ~d["is_impossible"]],
    }
    rows = []
    for name, g in groups.items():
        rate = abstention_rate(g["abstained"].tolist())
        row: dict[str, Any] = {"group": name, "n": len(g), "abstention_rate": round(rate, 4)}
        if name == "all":
            row["coverage"] = round(1.0 - rate, 4)
        if name == "sufficient":
            row["over_refusal_rate"] = round(rate, 4)
            row["exact_match"] = round(float(g["em_gated"].mean()), 4)
            row["f1"] = round(float(g["f1_gated"].mean()), 4)
        if name.startswith("insufficient"):
            row["hallucination_rate"] = round(1.0 - rate, 4)
        rows.append(row)
    return rows


def operating_point(abstained: list[bool], correct: list[bool]) -> tuple[float, float]:
    """(coverage, risk) of one fixed system, via risk_coverage_curve with a single threshold."""
    cov, risk = risk_coverage_curve([1.0] * len(abstained), [not a for a in abstained], correct)
    return cov[0], risk[0]


def plot_risk_coverage(curves: dict[str, tuple[list[float], list[float]]],
                       points: dict[str, tuple[float, float]], target: float, n: int, path: Path,
                       split: str = "val", point_label: str = "cross-fit threshold") -> None:
    """Risk-coverage curves for the gates, M0 as one point, and each gate's operating point."""
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    # Points sit close together, so each gets a short tag; the legend explains what the dots are.
    # Tags sit away from the cluster of dots, each with a thin leader line back to its dot.
    label_offsets = {"M1": (-34, 34), "M2": (6, 40), "M3": (-60, -34), "M4": (-90, -6), "M4-full": (8, -44)}
    for m, (cov, risk) in curves.items():
        ax.plot(cov, risk, STYLES[m], color=COLORS[m], linewidth=2, label=LABELS[m])
        c, r = points[m]
        ax.plot(c, r, "o", markersize=9, color=COLORS[m], markeredgecolor="white", markeredgewidth=2, zorder=4)
        ax.annotate(m, (c, r), xytext=label_offsets[m], textcoords="offset points", color=INK, fontsize=8,
                    ha="center", va="center",
                    arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.6, "shrinkA": 2, "shrinkB": 5})
    c, r = points["M0"]
    ax.plot(c, r, "D", markersize=8, color=INK, markeredgecolor="white", markeredgewidth=2, zorder=5,
            label=LABELS["M0"])
    ax.plot([], [], "o", markersize=8, color=INK_2, markeredgecolor="white", markeredgewidth=2,
            label=f"Dots: gate at its {point_label} (≤{target:.0%} over-refusal target)")
    ax.annotate("M0", (c, r), xytext=(8, -4), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlabel("Coverage (share of all questions answered)", color=INK_2)
    ax.set_ylabel("Risk (share of answers that are wrong)", color=INK_2)
    ax.set_title(f"Risk vs coverage on {SPLIT_NAMES.get(split, split)} (n = {n}): lower is better",
                 color=INK, fontsize=11, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
