"""Guards for the untouched test split.

The test split is used once, at the end, with choices frozen beforehand. Two locks:
1. the script must be given an explicit flag (--allow-test-split);
2. the config and the written protocol must be committed in git with no edits,
   so what was run is exactly what was frozen.
"""

import hashlib
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def require_split_allowed(split: str, allow_test: bool) -> None:
    """Raise unless the split is not 'test', or the explicit test flag was given."""
    if split == "test" and not allow_test:
        raise ValueError("Refusing the test split. Pass --allow-test-split once the protocol is committed.")


def _git(args: list[str], repo: Path) -> subprocess.CompletedProcess[str]:
    """Run a read-only git command in repo and return the finished process."""
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)


def check_protocol_committed(paths: Sequence[str | Path], repo: str | Path = ".") -> str:
    """Raise unless every path is tracked by git and has no uncommitted changes; return HEAD's hash.

    Only reads git state; never commits anything.
    """
    repo = Path(repo)
    for p in paths:
        if _git(["ls-files", "--error-unmatch", "--", str(p)], repo).returncode != 0:
            raise ValueError(f"{p} is not committed. Commit the protocol before using the test split.")
    status = _git(["status", "--porcelain", "--", *map(str, paths)], repo)
    if status.returncode != 0 or status.stdout.strip():
        raise ValueError(f"Uncommitted changes in the protocol files:\n{status.stdout}Commit them first.")
    head = _git(["rev-parse", "HEAD"], repo)
    if head.returncode != 0:
        raise ValueError("Could not read the current git commit.")
    return head.stdout.strip()


def guard_split(config: dict[str, Any], config_path: str | Path, split: str, allow_test: bool) -> str | None:
    """Apply both locks for a script; returns the commit hash for a test run, else None."""
    require_split_allowed(split, allow_test)
    if split != "test":
        return None
    return check_protocol_committed([config_path, config["protocol_doc"]])


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes, to record exactly which config was run."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stage_path(config: dict[str, Any], key: str, default: str | Path | None) -> Path:
    """Path for one pipeline stage: config['outputs'][key] if set, else the old default name."""
    value = (config.get("outputs") or {}).get(key) or default
    if value is None:
        raise ValueError(f"No path for {key!r}: set outputs.{key} in the config.")
    return Path(value)
