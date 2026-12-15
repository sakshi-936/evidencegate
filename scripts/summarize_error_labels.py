"""Week 7: count the hand labels in the error-analysis sheet and write a summary table.

Usage:
    python scripts/summarize_error_labels.py --config configs/week7_error_analysis.yaml

Reads the labelled sheet (save it from Excel as "CSV UTF-8"), stops if any row has an empty
or unknown category, then writes counts per failure type x category to outputs.summary.
Only reads files that already exist; trains and tunes nothing.
"""

import argparse

import pandas as pd

from evidencegate.config import load_config
from evidencegate.error_analysis import count_labels, validate_labels


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to configs/week7_error_analysis.yaml")
    return parser.parse_args()


def main() -> None:
    """Validate the labels, count them and write the summary CSV."""
    cfg = load_config(parse_args().config)
    out = cfg["outputs"]
    # utf-8-sig: reads the file whether or not Excel kept the byte-order mark.
    sheet = pd.read_csv(out["sheet"], dtype=str, keep_default_na=False, encoding="utf-8-sig")
    allowed = {k: list(v) for k, v in cfg["categories"].items()}
    problems = validate_labels(sheet, allowed)
    if problems:
        raise ValueError(f"{len(problems)} row(s) need fixing in {out['sheet']}:\n  " + "\n  ".join(problems))
    summary = count_labels(sheet, allowed, pd.read_csv(out["pools"]))
    summary.insert(0, "experiment", cfg["experiment_name"])
    summary.insert(1, "split", "test")
    summary.to_csv(out["summary"], index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print(f"Wrote {out['summary']}")


if __name__ == "__main__":
    main()
