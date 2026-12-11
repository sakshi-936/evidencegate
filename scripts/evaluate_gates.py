"""Evaluate M0 (no gate) and the gates listed in the config (M1, M2, M3, M4, ...) with cross-fit thresholds.

Usage:
    python scripts/evaluate_gates.py --config configs/week3_gates.yaml   # M1, M2
    python scripts/evaluate_gates.py --config configs/week4_gates.yaml   # M1, M2, M3
    python scripts/evaluate_gates.py --config configs/week5_gates.yaml   # M1-M3 + learned M4, M4-full

Reads results/<experiment>_<split>_scores.csv (from compute_gate_scores.py or compute_self_check.py).
gate.methods maps gate name -> score column (default M1, M2). If gate.reproduce_summary_csv
is set, gates already in that file must get the same numbers again.
Thresholds: for each fold k, pick the highest t with over-refusal <= target on the
OTHER folds, apply it to fold k, then pool. No reported number comes from a
threshold tuned on the same questions. All metrics come from evaluate.py.

gate.learned lists logistic-regression gates (name -> feature columns). For each fold k
the model is trained on the other folds; its threshold comes from inner out-of-fold
scores within those folds, so fold k is never used to train or to pick the threshold.

Writes:
    results/<experiment>_<split>_summary.csv          M0/M1/M2 x groups: n, hallucination, over-refusal, EM, F1, coverage
    results/<experiment>_<split>_thresholds.csv       per method and fold: threshold, over-refusal on tune and held-out halves
    results/<experiment>_<split>_auroc.csv            AUROC of each gate score (sufficient vs insufficient)
    results/<experiment>_<split>_risk_coverage.csv    curve points per gate, plus operating points
    results/<experiment>_<split>_risk_coverage.png    the plot
    results/<experiment>_<split>_learned_weights.csv  learned gates only: standardized weight per feature and fold
"""

import argparse
import math
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")   # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evidencegate.config import load_config
from evidencegate.evaluate import abstention_rate, auroc, risk_coverage_curve
from evidencegate.gate.learned import fit_gate, gate_weights, score_gate
from evidencegate.gate.threshold import choose_threshold, crossfit_learned, gated_abstentions

DEFAULT_GATES: dict[str, str] = {"M1": "m1_score", "M2": "m2_score"}   # used when the config lists no methods
LABELS: dict[str, str] = {"M0": "M0: no gate", "M1": "M1: top-1 retrieval score", "M2": "M2: NLI entailment",
                          "M3": "M3: LLM self-check", "M4": "M4: learned (M1-M3 scores)",
                          "M4-full": "M4-full: learned (8 features, ablation)"}
COLORS: dict[str, str] = {"M1": "#257de0", "M2": "#f47230", "M3": "#00b894",   # categorical slots 1-5
                          "M4": "#f2a600", "M4-full": "#ee7fac"}               # (dataviz reference palette)
STYLES: dict[str, str] = {"M1": "-", "M2": "--", "M3": ":", "M4": "-", "M4-full": "-."}   # second cue besides color
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    return parser.parse_args()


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


def crossfit_abstentions(df: pd.DataFrame, score_col: str, target: float) -> tuple[list[bool], list[dict[str, Any]]]:
    """Gated abstention flag per question, each from a threshold chosen on the other folds."""
    scores, suff, m0 = df[score_col].tolist(), df["sufficient"].tolist(), df["m0_abstained"].tolist()
    folds = df["fold"].tolist()
    flags: list[bool | None] = [None] * len(df)
    log = []
    for k in sorted(set(folds)):
        tune = [i for i, f in enumerate(folds) if f != k]
        held = [i for i, f in enumerate(folds) if f == k]
        t = choose_threshold([scores[i] for i in tune], [suff[i] for i in tune], [m0[i] for i in tune], target)
        for i, flag in zip(held, gated_abstentions([scores[i] for i in held], [m0[i] for i in held], t)):
            flags[i] = flag

        def over_refusal(idx: list[int]) -> float:
            s = [i for i in idx if suff[i]]
            return abstention_rate(gated_abstentions([scores[i] for i in s], [m0[i] for i in s], t))

        log.append({"held_out_fold": k, "threshold": t, "n_sufficient_tune": sum(suff[i] for i in tune),
                    "over_refusal_tune": round(over_refusal(tune), 4),
                    "n_sufficient_held_out": sum(suff[i] for i in held),
                    "over_refusal_held_out": round(over_refusal(held), 4)})
    return [bool(f) for f in flags], log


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


def check_m0_reproduced(m0_rows: list[dict[str, Any]], week2_summary: Path) -> None:
    """Stop if our M0 numbers differ from the week-2 summary CSV (same answers must give same numbers)."""
    old = pd.read_csv(week2_summary).set_index("group")
    for row in m0_rows:
        for col in ("n", "over_refusal_rate", "hallucination_rate", "exact_match", "f1"):
            if col in row and not math.isclose(row[col], old.loc[row["group"], col], abs_tol=1e-4):
                raise ValueError(f"M0 {row['group']} {col}: {row[col]} here vs {old.loc[row['group'], col]} in week 2.")


def check_gates_reproduced(summary: pd.DataFrame, previous_summary: Path) -> list[str]:
    """Stop if any method also in an earlier summary CSV got different numbers; return the methods checked.

    Same scores, folds and threshold rule must give the same results, so adding a
    new gate cannot have changed the old ones.
    """
    old = pd.read_csv(previous_summary)
    cols = ["n", "abstention_rate", "coverage", "over_refusal_rate", "exact_match", "f1", "hallucination_rate"]
    checked = sorted(set(old["method"]) & set(summary["method"]))
    for m in checked:
        a = summary[summary["method"] == m].set_index("group")[cols]
        b = old[old["method"] == m].set_index("group")[cols]
        if not a.index.equals(b.index) or not np.allclose(a.to_numpy(float), b.to_numpy(float), atol=1e-4,
                                                          equal_nan=True):
            raise ValueError(f"{m} numbers differ from {previous_summary}.")
    return checked


def plot_risk_coverage(curves: dict[str, tuple[list[float], list[float]]],
                       points: dict[str, tuple[float, float]], target: float, n: int, path: Path) -> None:
    """Risk-coverage curves for the gates, M0 as one point, and the cross-fit operating points."""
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
            label=f"Dots: gate at its cross-fit threshold (≤{target:.0%} over-refusal target)")
    ax.annotate("M0", (c, r), xytext=(8, -4), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlabel("Coverage (share of all questions answered)", color=INK_2)
    ax.set_ylabel("Risk (share of answers that are wrong)", color=INK_2)
    ax.set_title(f"Risk vs coverage on validation (n = {n}): lower is better", color=INK, fontsize=11, loc="left")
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


def main() -> None:
    """Scores CSV -> cross-fit gating -> summary, thresholds, AUROC, risk-coverage CSV + plot."""
    args = parse_args()
    config = load_config(args.config)
    m0_cfg, gate_cfg = config["m0"], config["gate"]
    if m0_cfg["split"] == "test":
        raise ValueError("Refusing to run experiments on the test split.")
    results_dir = Path(config["output"]["results_dir"])
    prefix = results_dir / f"{config['experiment_name']}_{m0_cfg['split']}"
    gates: dict[str, str] = dict(gate_cfg.get("methods") or DEFAULT_GATES)
    learned: dict[str, list[str]] = {m: list(spec["features"]) for m, spec in (gate_cfg.get("learned") or {}).items()}
    feature_cols = sorted({f for feats in learned.values() for f in feats} - set(gates.values()))
    df = load_scores(f"{prefix}_scores.csv", list(gates.values()) + feature_cols)
    target = float(gate_cfg["target_max_over_refusal"])
    m0 = df["m0_abstained"].tolist()
    correct = (df["sufficient"] & (df["exact_match"] == 1.0)).tolist()   # any answer to insufficient = wrong

    # M0 and the sanity checks: same numbers as week 2; a gate with t = -inf changes nothing.
    systems: dict[str, list[bool]] = {"M0": m0}
    m0_rows = summarize(df, m0)
    per_q = Path(m0_cfg["per_question_csv"])
    check_m0_reproduced(m0_rows, per_q.with_name(per_q.name.replace("_per_question", "_summary")))
    for col in gates.values():
        assert gated_abstentions(df[col].tolist(), m0, -math.inf) == m0

    threshold_rows, weight_rows = [], []
    gate_scores: dict[str, list[float]] = {m: df[col].tolist() for m, col in gates.items()}
    for m, col in gates.items():
        systems[m], log = crossfit_abstentions(df, col, target)
        threshold_rows += [{"method": m, **row} for row in log]
    for m, feats in learned.items():
        gate_scores[m], systems[m], log, w = crossfit_learned(
            df[feats].to_numpy(float), df["sufficient"].tolist(), m0, df["fold"].tolist(), target,
            inner_folds=int(gate_cfg["learned_inner_folds"]), seed=int(config["seed"]),
            fit=partial(fit_gate, seed=int(config["seed"]), C=float(gate_cfg["learned_C"])),
            score=score_gate, weights=partial(gate_weights, feature_names=feats))
        threshold_rows += [{"method": m, **row} for row in log]
        weight_rows += [{"method": m, **row} for row in w]

    summary = pd.DataFrame([{"method": m, **row} for m, flags in systems.items() for row in summarize(df, flags)])
    reproduced = []
    if gate_cfg.get("reproduce_summary_csv"):
        reproduced = check_gates_reproduced(summary, Path(gate_cfg["reproduce_summary_csv"]))

    answered = [not a for a in m0]
    labels = df["sufficient"].tolist()
    auroc_rows = []
    for m, scores in gate_scores.items():
        sub = [i for i, a in enumerate(answered) if a]
        auroc_rows.append({
            "method": m, "auroc_all": round(auroc(scores, labels), 4),
            "n_sufficient_all": sum(labels), "n_insufficient_all": len(labels) - sum(labels),
            "auroc_m0_answered": round(auroc([scores[i] for i in sub], [labels[i] for i in sub]), 4),
            "n_sufficient_m0_answered": sum(labels[i] for i in sub),
            "n_insufficient_m0_answered": sum(not labels[i] for i in sub),
        })

    curves = {m: risk_coverage_curve(scores, answered, correct) for m, scores in gate_scores.items()}
    points = {m: operating_point(flags, correct) for m, flags in systems.items()}
    curve_rows = [{"method": m, "kind": "curve", "coverage": round(c, 4), "risk": round(r, 4)}
                  for m, (cov, risk) in curves.items() for c, r in zip(cov, risk)]
    curve_rows += [{"method": m, "kind": "operating_point", "coverage": round(c, 4), "risk": round(r, 4)}
                   for m, (c, r) in points.items()]

    thresholds, aurocs, curve_df = pd.DataFrame(threshold_rows), pd.DataFrame(auroc_rows), pd.DataFrame(curve_rows)
    weights_df = pd.DataFrame(weight_rows)
    pd.set_option("display.width", 200)
    print("M0 reproduces the week-2 numbers. Cross-fit target: over-refusal <=", target)
    if reproduced:
        print(f"{', '.join(reproduced)} reproduce {gate_cfg['reproduce_summary_csv']}.")
    for frame in (summary, thresholds, aurocs):
        print(frame.to_string(index=False))
    if learned:
        print(weights_df.pivot_table(index="feature", columns=["method", "held_out_fold"], values="weight",
                                     sort=False).to_string())
    for frame in (summary, thresholds, aurocs, curve_df, *([weights_df] if learned else [])):
        frame.insert(0, "experiment", config["experiment_name"])
        frame.insert(1, "split", m0_cfg["split"])
    summary.to_csv(f"{prefix}_summary.csv", index=False)
    thresholds.to_csv(f"{prefix}_thresholds.csv", index=False)
    aurocs.to_csv(f"{prefix}_auroc.csv", index=False)
    curve_df.to_csv(f"{prefix}_risk_coverage.csv", index=False)
    if learned:
        weights_df.to_csv(f"{prefix}_learned_weights.csv", index=False)
    plot_risk_coverage(curves, points, target, len(df), Path(f"{prefix}_risk_coverage.png"))
    print(f"Wrote {prefix}_{{summary,thresholds,auroc,risk_coverage}}.csv and {prefix}_risk_coverage.png")


if __name__ == "__main__":
    main()
