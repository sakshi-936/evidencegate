"""Download the SQuAD 2.0 dev set, validate it, and write a summary CSV.

Usage:
    python scripts/download_data.py --config configs/week1_squad2.yaml [--force]
"""

import argparse
from pathlib import Path

from evidencegate.config import load_config
from evidencegate.squad import download_file, load_squad, summarize_squad, validate_squad


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to experiment YAML config")
    parser.add_argument("--force", action="store_true", help="Re-download even if the file exists")
    return parser.parse_args()


def main() -> None:
    """Download -> validate -> summarize -> write results/data_summary_<name>.csv."""
    args = parse_args()
    config = load_config(args.config)
    data_cfg = config["data"]

    path = download_file(data_cfg["url"], data_cfg["raw_path"], force=args.force)
    data = load_squad(path)
    validate_squad(data)

    name = data_cfg.get("name", "squad2")
    summary = summarize_squad(data, name=name)
    results_dir = Path(config["output"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"data_summary_{name}.csv"
    summary.to_csv(out_path, index=False)

    print(summary.to_string(index=False))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
