"""Tests for evidencegate.config."""

from pathlib import Path

import pytest

from evidencegate.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_week1_config_loads() -> None:
    """The real Week 1 config loads and has the expected seed."""
    config = load_config(REPO_ROOT / "configs" / "week1_squad2.yaml")
    assert config["seed"] == 42
    assert config["data"]["raw_path"].endswith("dev-v2.0.json")


def test_missing_key_raises(tmp_path: Path) -> None:
    """A config without data.url is rejected with a clear message."""
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\ndata:\n  raw_path: x.json\noutput:\n  results_dir: r\n", encoding="utf-8")
    with pytest.raises(ValueError, match="data.url"):
        load_config(bad)
