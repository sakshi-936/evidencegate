"""Ask a local LLM to answer from retrieved passages, and store answers so runs can resume.

Answers are kept in a JSONL file (one JSON object per line). Each line is
written and synced to disk right after its question is answered, so an
interruption loses at most the question in progress.
"""

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

FINGERPRINT_FILE = "fingerprint.json"
ANSWERS_FILE = "answers.jsonl"


class Generator(Protocol):
    """Anything that turns a prompt into an answer string.

    The real implementation calls Ollama; tests use a tiny fake.
    """

    def generate(self, prompt: str) -> str: ...


class OllamaGenerator:
    """Calls a model served by the local Ollama server with fixed options."""

    def __init__(self, model: str, temperature: float, seed: int, num_ctx: int, num_predict: int, client: Any = None) -> None:
        """Store model options. `client` is injectable for tests; defaults to the ollama package."""
        if client is None:
            import ollama

            client = ollama
        self.client = client
        self.model = model
        self.options = {"temperature": temperature, "seed": seed, "num_ctx": num_ctx, "num_predict": num_predict}

    def generate(self, prompt: str) -> str:
        """Return the model's answer with surrounding whitespace stripped."""
        response = self.client.generate(model=self.model, prompt=prompt, options=self.options)
        return str(response["response"]).strip()


def format_prompt(question: str, passages: Sequence[str], template: str) -> str:
    """Fill the template with the question and passages numbered [1], [2], ... in rank order."""
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, start=1))
    return template.format(passages=numbered, question=question)


def run_fingerprint(gen_cfg: dict[str, Any], embedding_model: str) -> dict[str, Any]:
    """Everything that changes the answers. A resumed run must match it exactly."""
    return {
        "model": gen_cfg["model"],
        "temperature": gen_cfg["temperature"],
        "seed": gen_cfg["seed"],
        "num_ctx": gen_cfg["num_ctx"],
        "num_predict": gen_cfg["num_predict"],
        "top_k_passages": gen_cfg["top_k_passages"],
        "prompt_sha256": hashlib.sha256(gen_cfg["prompt_template"].encode("utf-8")).hexdigest(),
        "embedding_model": embedding_model,
    }


def check_or_write_fingerprint(run_dir: str | Path, fingerprint: dict[str, Any]) -> None:
    """Save the fingerprint on the first run; on later runs refuse to continue if it differs."""
    path = Path(run_dir) / FINGERPRINT_FILE
    if path.exists():
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved != fingerprint:
            diff = sorted(k for k in set(saved) | set(fingerprint) if saved.get(k) != fingerprint.get(k))
            raise ValueError(
                f"Settings changed since this run started ({', '.join(diff)}). "
                f"Use a new run_dir or delete {path.parent} to start over."
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fingerprint, f, indent=2)


def load_done(path: str | Path) -> dict[str, dict[str, Any]]:
    """Read finished records keyed by question id. A broken line (from a crash) is skipped."""
    path = Path(path)
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[record["id"]] = record
    return done


def append_record(path: str | Path, record: dict[str, Any]) -> None:
    """Append one record as a JSON line and force it onto disk immediately."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"   # a crash left a half-written line
    with open(path, "a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
