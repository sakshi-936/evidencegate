"""Tests for the test-split guards and the frozen week-6 protocol.

The consistency tests prove week6_test.yaml runs exactly the system chosen on
validation: every block must equal the config that produced the validation numbers.
"""

import subprocess
from pathlib import Path

import pytest

from evidencegate.config import load_config
from evidencegate.gate.self_check import apply_fallback, self_check_fingerprint
from evidencegate.generate import run_fingerprint
from evidencegate.protocol import check_protocol_committed, guard_split, require_split_allowed, stage_path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"


# --- Guards ----------------------------------------------------------------------------------------

def test_require_split_allowed_refuses_test_without_flag() -> None:
    with pytest.raises(ValueError, match="test split"):
        require_split_allowed("test", allow_test=False)


def test_require_split_allowed_accepts_val_and_flagged_test() -> None:
    require_split_allowed("val", allow_test=False)
    require_split_allowed("test", allow_test=True)


def test_guard_split_on_val_needs_no_git() -> None:
    assert guard_split({}, "unused.yaml", "val", allow_test=False) is None


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A throwaway git repo with one committed protocol file."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "protocol.md").write_text("frozen\n", encoding="utf-8")
    _git(tmp_path, "add", "protocol.md")
    _git(tmp_path, "commit", "-q", "-m", "protocol")
    return tmp_path


def test_check_protocol_committed_returns_commit_hash(repo: Path) -> None:
    commit = check_protocol_committed(["protocol.md"], repo=repo)
    assert len(commit) == 40


def test_check_protocol_committed_refuses_uncommitted_edit(repo: Path) -> None:
    (repo / "protocol.md").write_text("changed after freezing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Uncommitted"):
        check_protocol_committed(["protocol.md"], repo=repo)


def test_check_protocol_committed_refuses_untracked_file(repo: Path) -> None:
    (repo / "config.yaml").write_text("seed: 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not committed"):
        check_protocol_committed(["protocol.md", "config.yaml"], repo=repo)


def test_stage_path_prefers_outputs_then_default() -> None:
    assert stage_path({"outputs": {"scores": "a.csv"}}, "scores", "b.csv") == Path("a.csv")
    assert stage_path({}, "scores", "b.csv") == Path("b.csv")
    with pytest.raises(ValueError):
        stage_path({}, "scores", None)


# --- M3 fallback (pre-registered: still unusable after the top-20 retry -> 0.5) --------------------

def test_apply_fallback_scores_only_unusable_replies() -> None:
    done = {"a": {"usable": True, "score": 0.9}, "b": {"usable": False, "score": None}}
    out, used = apply_fallback(done, ["a", "b"], 0.5)
    assert used == ["b"]
    assert out["a"] == {"usable": True, "score": 0.9}
    assert out["b"]["score"] == 0.5 and out["b"]["fallback"] is True
    assert done["b"]["score"] is None                       # input left unchanged


# --- Frozen config equals the validation configs ----------------------------------------------------

@pytest.fixture(scope="module")
def week6() -> dict:
    return load_config(CONFIGS / "week6_test.yaml")


def test_week6_basics(week6: dict) -> None:
    assert week6["seed"] == 42
    assert week6["sample"] == {"split": "test", "size": 600}
    assert week6["m0"]["split"] == "test"
    assert week6["gate"]["target_max_over_refusal"] == 0.10
    assert week6["m0"]["per_question_csv"] == week6["outputs"]["m0_per_question"]
    assert (ROOT / week6["protocol_doc"]).exists()


def test_week6_split_and_retrieval_match_week2(week6: dict) -> None:
    week2 = load_config(CONFIGS / "week2_generation_m0.yaml")
    assert week6["data"]["split"] == week2["data"]["split"]
    assert week6["data"]["raw_path"] == week2["data"]["raw_path"]
    for key in ("embedding_model", "batch_size", "index_dir"):
        assert week6["retrieval"][key] == week2["retrieval"][key]
    assert week6["retrieval"]["top_k_passages"] == week2["generation"]["top_k_passages"]


def test_week6_m0_generation_matches_week2(week6: dict) -> None:
    week2 = load_config(CONFIGS / "week2_generation_m0.yaml")
    assert week6["generation"] == week2["generation"]           # prompt, options, abstain text: identical
    emb = week2["retrieval"]["embedding_model"]
    assert run_fingerprint(week6["generation"], emb) == run_fingerprint(week2["generation"], emb)


def test_week6_nli_matches_week3(week6: dict) -> None:
    week3 = load_config(CONFIGS / "week3_gates.yaml")
    for key in ("nli_model", "nli_max_length", "target_max_over_refusal"):
        assert week6["gate"][key] == week3["gate"][key]


def test_week6_self_check_matches_week4(week6: dict) -> None:
    week4 = load_config(CONFIGS / "week4_gates.yaml")
    sc6, sc4 = week6["self_check"], week4["self_check"]
    assert sc6["mode"] == sc4["mode"] == "logprob"
    for key in ("model", "options", "top_logprobs", "retry_top_logprobs"):
        assert sc6[key] == sc4[key]
    assert sc6["modes"]["logprob"] == sc4["modes"]["logprob"]
    assert "Do not answer the question itself." in sc6["modes"]["logprob"]["prompt_template"]
    fp6 = self_check_fingerprint(sc6, "x.csv")
    assert fp6 == self_check_fingerprint(sc4, "x.csv")          # same prompt hash and options
    assert sc6["unusable_fallback_score"] == 0.5
    assert sc6["run_dir"] != sc4["run_dir"]                     # test replies never mix with validation ones


def test_week6_m4_matches_week5(week6: dict) -> None:
    week5 = load_config(CONFIGS / "week5_gates.yaml")
    fin, g5 = week6["final"], week5["gate"]
    assert fin["learned"] == {"M4": g5["learned"]["M4"]}       # M4-full is not run on test
    assert fin["learned"]["M4"]["features"] == ["m1_score", "m2_logit", "m3_logit"]
    assert fin["learned_C"] == g5["learned_C"] == 1.0
    assert fin["learned_inner_folds"] == g5["learned_inner_folds"] == 5
    assert fin["methods"] == g5["methods"]
    assert fin["val_scores_csv"] == "results/week5_gates_val_scores.csv"
    assert (ROOT / fin["val_scores_csv"]).exists()


def test_week6_bootstrap_and_comparisons(week6: dict) -> None:
    b = week6["final"]["bootstrap"]
    assert b == {"n_resamples": 10000, "auroc_n_resamples": 2000, "confidence": 0.95,
                 "strata": "sufficient", "seed": 42}
    assert week6["final"]["paired_differences"] == [["M4", "M0"], ["M4", "M3"]]
