"""Week 6 final evaluation: fit every threshold (and M4) on validation, apply unchanged to test, once.

Usage:
    python scripts/evaluate_test.py --config configs/week6_test.yaml                     # validation only
    python scripts/evaluate_test.py --config configs/week6_test.yaml --allow-test-split  # the one test run

Validation only (safe, repeatable):
    M1-M3: threshold = highest t with over-refusal <= target on all validation questions.
    M4: logistic regression trained on all validation questions; threshold from
        5-fold out-of-fold validation scores. Writes the frozen thresholds and M4 weights;
        commit them before the test run.

With --allow-test-split (refuses unless the config, protocol and frozen files are committed):
    recomputes the validation step and stops if it differs from the frozen files, applies
    it to the test scores, and writes (outputs.final_prefix + ...):
        _summary.csv        M0-M4 x groups: n, hallucination, over-refusal, EM, F1, coverage
        _ci.csv             95% bootstrap CI per method and metric (your evaluate.bootstrap_ci)
        _paired_diffs.csv   paired bootstrap CIs for the pre-registered differences
        _auroc.csv          AUROC with CIs (all questions; M0-answered only)
        _risk_coverage.csv / .png
        _run_info.csv       git commit, config and protocol hashes, counts
    Refuses to run again once _summary.csv exists (the test split is used once).
"""

import argparse
import math
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from evidencegate.config import load_config
from evidencegate.evaluate import abstention_rate, auroc, risk_coverage_curve
from evidencegate.gate.learned import fit_gate, gate_weights, score_gate
from evidencegate.gate.threshold import choose_threshold, fit_learned_with_threshold, gated_abstentions, over_refusal
from evidencegate.m0 import load_m0
from evidencegate.protocol import check_protocol_committed, file_sha256, require_split_allowed, stage_path
from evidencegate.report import load_scores, operating_point, plot_risk_coverage, summarize

Stat = Any   # Callable[[np.ndarray], float]: metric computed on the rows idx


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to the week-6 YAML config")
    parser.add_argument("--allow-test-split", action="store_true", help="Run the one final test evaluation")
    return parser.parse_args()


def score_columns(final_cfg: dict[str, Any]) -> list[str]:
    """Every column the gates need: single-score columns plus learned-gate features."""
    cols = list(final_cfg["methods"].values())
    for spec in final_cfg["learned"].values():
        cols += [f for f in spec["features"] if f not in cols]
    return cols


def freeze_on_validation(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Choose every threshold and train M4 on validation only.

    Returns (thresholds table, M4 weights table, fitted learned models by name).
    """
    fcfg, target, seed = config["final"], float(config["gate"]["target_max_over_refusal"]), int(config["seed"])
    val = load_scores(fcfg["val_scores_csv"], score_columns(fcfg))
    suff, m0 = val["sufficient"].tolist(), val["m0_abstained"].tolist()
    rows, weight_rows, models = [], [], {}
    for m, col in fcfg["methods"].items():
        scores = val[col].tolist()
        t = choose_threshold(scores, suff, m0, target)
        rows.append({"method": m, "threshold": t, "n_val": len(val),
                     "val_over_refusal": round(over_refusal(scores, suff, m0, t), 4),
                     "threshold_chosen_on": f"{col}, all validation questions"})
    for m, spec in fcfg["learned"].items():
        feats = list(spec["features"])
        model, t, oof = fit_learned_with_threshold(
            val[feats].to_numpy(float), np.asarray(suff), m0, target, int(fcfg["learned_inner_folds"]), seed,
            fit=partial(fit_gate, seed=seed, C=float(fcfg["learned_C"])), score=score_gate)
        models[m] = (model, feats)
        rows.append({"method": m, "threshold": t, "n_val": len(val),
                     "val_over_refusal": round(over_refusal(oof, suff, m0, t), 4),
                     "threshold_chosen_on": f"{fcfg['learned_inner_folds']}-fold out-of-fold validation scores"})
        weight_rows += [{"method": m, "feature": f, "weight": w}
                        for f, w in gate_weights(model, feature_names=feats).items()]
    return pd.DataFrame(rows), pd.DataFrame(weight_rows), models


def same_as_frozen(new: pd.DataFrame, path: Path, value_col: str) -> bool:
    """True if path exists and holds the same rows (values equal up to float rounding)."""
    if not path.exists():
        return False
    old = pd.read_csv(path)
    if len(old) != len(new) or old.iloc[:, 0].tolist() != new.iloc[:, 0].tolist():
        return False
    return bool(np.allclose(old[value_col].to_numpy(float), new[value_col].to_numpy(float),
                            rtol=0, atol=1e-9, equal_nan=True))


def rate_stat(flags: np.ndarray, mask: np.ndarray, complement: bool = False) -> Stat:
    """Statistic(idx): abstention rate (or 1 - rate) among the rows of idx where mask is True."""
    def stat(idx: np.ndarray) -> float:
        rate = abstention_rate(flags[idx][mask[idx]].tolist())
        return 1.0 - rate if complement else rate
    return stat


def mean_stat(values: np.ndarray, mask: np.ndarray) -> Stat:
    """Statistic(idx): mean of values among the rows of idx where mask is True."""
    return lambda idx: float(values[idx][mask[idx]].mean())


def system_stats(df: pd.DataFrame, abstained: list[bool]) -> dict[str, Stat]:
    """The headline metrics of one system as functions of resampled row indices (same rules as summarize)."""
    abst = np.asarray(abstained, dtype=bool)
    suff = df["sufficient"].to_numpy(bool)
    everyone = np.ones(len(df), dtype=bool)
    em = np.where(abst, 0.0, df["exact_match"].to_numpy(float))
    f1 = np.where(abst, 0.0, df["f1"].to_numpy(float))
    return {"hallucination_rate": rate_stat(abst, ~suff, complement=True),
            "over_refusal_rate": rate_stat(abst, suff),
            "exact_match": mean_stat(em, suff),
            "f1": mean_stat(f1, suff),
            "coverage": rate_stat(abst, everyone, complement=True)}


def run_validation_only(config: dict[str, Any]) -> None:
    """Write (or confirm) the frozen thresholds and M4 weights; never touches test."""
    thresholds, weights, _ = freeze_on_validation(config)
    pd.set_option("display.width", 200)
    print(thresholds.to_string(index=False))
    print(weights.to_string(index=False))
    for frame, key, col in ((thresholds, "frozen_thresholds", "threshold"), (weights, "frozen_m4_weights", "weight")):
        path = stage_path(config, key, None)
        if same_as_frozen(frame, path, col):
            print(f"{path} unchanged.")
            continue
        if path.exists():
            raise ValueError(f"{path} exists with different values. Investigate before overwriting.")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        print(f"Wrote {path}")
    print("Commit the frozen files before running with --allow-test-split.")


def run_test(config: dict[str, Any], config_path: str) -> None:
    """The one final evaluation on the test split."""
    fcfg, bcfg = config["final"], config["final"]["bootstrap"]
    prefix = str(stage_path(config, "final_prefix", None))
    summary_path = Path(f"{prefix}_summary.csv")
    if summary_path.exists():
        raise ValueError(f"{summary_path} exists: the test evaluation has already run. "
                         "A rerun must first be logged under Deviations in the protocol.")
    frozen_t, frozen_w = stage_path(config, "frozen_thresholds", None), stage_path(config, "frozen_m4_weights", None)
    commit = check_protocol_committed([config_path, config["protocol_doc"], frozen_t, frozen_w])
    from evidencegate.evaluate import bootstrap_ci, paired_bootstrap_diff   # written by Sakshi

    thresholds, weights, models = freeze_on_validation(config)
    if not (same_as_frozen(thresholds, frozen_t, "threshold") and same_as_frozen(weights, frozen_w, "weight")):
        raise ValueError("Validation thresholds or M4 weights differ from the frozen files. Stop and investigate.")
    t_of = dict(zip(thresholds["method"], thresholds["threshold"]))

    df = load_scores(stage_path(config, "scores", None), score_columns(fcfg))
    m0_ids = load_m0(config["m0"]["per_question_csv"])["id"].tolist()
    if df["id"].tolist() != m0_ids:
        raise ValueError("Test scores CSV and M0 test CSV list different questions or a different order.")
    m0 = df["m0_abstained"].tolist()
    target = float(config["gate"]["target_max_over_refusal"])

    systems: dict[str, list[bool]] = {"M0": m0}
    gate_scores: dict[str, list[float]] = {}
    for m, col in fcfg["methods"].items():
        gate_scores[m] = df[col].tolist()
        assert gated_abstentions(gate_scores[m], m0, -math.inf) == m0   # a gate that never fires = M0
    for m, (model, feats) in models.items():
        gate_scores[m] = [float(s) for s in score_gate(model, df[feats].to_numpy(float))]
    for m in gate_scores:
        systems[m] = gated_abstentions(gate_scores[m], m0, t_of[m])

    summary = pd.DataFrame([{"method": m, **row} for m, flags in systems.items() for row in summarize(df, flags)])

    # Bootstrap: resample questions within the sufficient / insufficient groups (fixed group sizes).
    n = len(df)
    labels = df["sufficient"].tolist()
    kw = {"n_resamples": int(bcfg["n_resamples"]), "confidence": float(bcfg["confidence"]),
          "seed": int(bcfg["seed"]), "strata": df[bcfg["strata"]].tolist()}
    stats = {m: system_stats(df, flags) for m, flags in systems.items()}
    ci_rows = [{"method": m, "metric": metric, **bootstrap_ci(stat, n, **kw)}
               for m, per in stats.items() for metric, stat in per.items()]
    diff_rows = []
    for a, b in fcfg["paired_differences"]:
        for metric in ("hallucination_rate", "over_refusal_rate"):
            r = paired_bootstrap_diff(stats[a][metric], stats[b][metric], n, **kw)
            diff_rows.append({"comparison": f"{a} - {b}", "metric": metric, **r,
                              "ci_excludes_zero": bool(r["low"] > 0 or r["high"] < 0)})

    answered = [not a for a in m0]
    sub = [i for i, a in enumerate(answered) if a]
    auroc_kw = {**kw, "n_resamples": int(bcfg["auroc_n_resamples"])}
    auroc_rows = []
    for m, scores in gate_scores.items():
        s_all, s_sub, l_sub = np.asarray(scores), np.asarray([scores[i] for i in sub]), [labels[i] for i in sub]
        lab = np.asarray(labels)
        ci_all = bootstrap_ci(lambda idx: auroc(s_all[idx].tolist(), lab[idx].tolist()), n, **auroc_kw)
        ci_sub = bootstrap_ci(lambda idx: auroc(s_sub[idx].tolist(), np.asarray(l_sub)[idx].tolist()), len(sub),
                              **{**auroc_kw, "strata": l_sub})
        auroc_rows.append({"method": m, "auroc_all": round(auroc(scores, labels), 4),
                           "auroc_all_low": ci_all["low"], "auroc_all_high": ci_all["high"],
                           "n_sufficient_all": sum(labels), "n_insufficient_all": n - sum(labels),
                           "auroc_m0_answered": round(auroc(s_sub.tolist(), l_sub), 4),
                           "auroc_m0_answered_low": ci_sub["low"], "auroc_m0_answered_high": ci_sub["high"],
                           "n_sufficient_m0_answered": sum(l_sub), "n_insufficient_m0_answered": len(l_sub) - sum(l_sub)})

    correct = (df["sufficient"] & (df["exact_match"] == 1.0)).tolist()   # any answer to insufficient = wrong
    curves = {m: risk_coverage_curve(s, answered, correct) for m, s in gate_scores.items()}
    points = {m: operating_point(flags, correct) for m, flags in systems.items()}
    curve_rows = [{"method": m, "kind": "curve", "coverage": round(c, 4), "risk": round(r, 4)}
                  for m, (cov, risk) in curves.items() for c, r in zip(cov, risk)]
    curve_rows += [{"method": m, "kind": "operating_point", "coverage": round(c, 4), "risk": round(r, 4)}
                   for m, (c, r) in points.items()]

    n_fallback = int((df["m3_fallback"].astype(str) == "True").sum()) if "m3_fallback" in df else 0
    run_info = pd.DataFrame([{"git_commit": commit, "config_sha256": file_sha256(config_path),
                              "protocol_sha256": file_sha256(config["protocol_doc"]),
                              "n_test": n, "n_sufficient": sum(labels), "n_m3_fallback": n_fallback,
                              "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}])

    frames = {"ci": pd.DataFrame(ci_rows), "paired_diffs": pd.DataFrame(diff_rows), "auroc": pd.DataFrame(auroc_rows),
              "risk_coverage": pd.DataFrame(curve_rows), "run_info": run_info}
    for frame in (summary, *frames.values()):
        frame.insert(0, "experiment", config["experiment_name"])
        frame.insert(1, "split", "test")
    pd.set_option("display.width", 200)
    for frame in (summary, frames["ci"], frames["paired_diffs"], frames["auroc"], run_info):
        print(frame.to_string(index=False))
    for name, frame in frames.items():
        frame.to_csv(f"{prefix}_{name}.csv", index=False)
    plot_risk_coverage(curves, points, target, n, Path(f"{prefix}_risk_coverage.png"), split="test",
                       point_label="frozen validation threshold")
    summary.to_csv(summary_path, index=False)   # written last: its existence locks the test run
    print(f"Wrote {prefix}_{{summary,ci,paired_diffs,auroc,risk_coverage,run_info}}.csv and the plot.")


def main() -> None:
    """Validation-only freeze by default; the one test evaluation with --allow-test-split."""
    args = parse_args()
    config = load_config(args.config)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    if not args.allow_test_split:
        run_validation_only(config)
        return
    require_split_allowed("test", args.allow_test_split)
    run_test(config, args.config)


if __name__ == "__main__":
    main()
