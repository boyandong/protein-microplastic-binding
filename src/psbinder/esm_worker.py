"""Run the pretrained protein encoder in an isolated interpreter.

Why a subprocess: the repository's interpreter has no PyTorch, and installing a
deep-learning stack into it would be both invasive and fragile. The encoder
therefore lives in a separate, disposable virtual environment and this module
bridges to it, exchanging sequences and embedding vectors as JSON.

Nothing here fabricates an embedding. If the isolated environment, the model, or
the download is unavailable, the caller receives an explicit failure and the
learned branch reports that it did not run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VENV_PYTHON = Path("D:/moringa-venv/Scripts/python.exe")

#: Repository root, derived from this file rather than the working directory.
#: The HuggingFace cache must not depend on where a tool was invoked from: run
#: from a subdirectory, "cache/huggingface" resolves to a different, empty store,
#: the model is reported as absent, and the encoder silently re-downloads a second
#: copy of the checkpoint. That makes "the same input produces the same embedding"
#: depend on the caller's cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_HF_HOME = REPO_ROOT / "cache" / "huggingface"
BACKEND_MODELS = {
    "esm": "facebook/esm2_t12_35M_UR50D",
    "esm650m": "facebook/esm2_t33_650M_UR50D",
    "prott5": "Rostlab/prot_t5_xl_uniref50",
}

# The worker script is written next to the cache so it can be inspected and
# re-run by hand when a failure needs diagnosing.
WORKER_SOURCE = '''\
"""Embedding worker. Runs in the isolated environment, not in the main one."""
import json
import os
import sys


def main() -> int:
    request = json.loads(sys.stdin.read())
    backend = request["backend"]
    sequences = request["sequences"]
    model_name = request["model_name"]
    pooling = request.get("pooling", "mean")
    layer = request.get("layer", -1)

    os.environ.setdefault("HF_HOME", request["hf_home"])
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except Exception as exc:
        json.dump({"ok": False, "error": f"import failed: {type(exc).__name__}: {exc}"}, sys.stdout)
        return 0

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()
    except Exception as exc:
        json.dump({"ok": False, "error": f"model load failed: {type(exc).__name__}: {exc}"}, sys.stdout)
        return 0

    results = []
    with torch.no_grad():
        for sequence in sequences:
            try:
                tokens = tokenizer(sequence, return_tensors="pt")
                output = model(**tokens)
                hidden = output.last_hidden_state[0]
                # Drop the special tokens before pooling.
                if hidden.shape[0] > 2:
                    hidden = hidden[1:-1]
                if layer not in (-1, None):
                    hidden = hidden[: max(1, int(layer))]
                if pooling == "mean":
                    vector = hidden.mean(dim=0)
                else:
                    vector = hidden.max(dim=0).values
                results.append({"ok": True, "embedding": vector.tolist(),
                                "n_residues": int(hidden.shape[0]),
                                "dim": int(vector.shape[0])})
            except Exception as exc:
                results.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    json.dump({"ok": True, "model_name": model_name, "backend": backend, "results": results}, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


@dataclass
class WorkerConfig:
    python: Path = DEFAULT_VENV_PYTHON
    hf_home: Path = DEFAULT_HF_HOME
    worker_path: Path = REPO_ROOT / "cache" / "embedding_worker.py"
    timeout_s: float = 1800.0
    pooling: str = "mean"
    layer: int = -1

    def ensure_worker(self) -> Path:
        self.worker_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.worker_path.is_file() or self.worker_path.read_text(encoding="utf-8") != WORKER_SOURCE:
            self.worker_path.write_text(WORKER_SOURCE, encoding="utf-8")
        return self.worker_path

    def available(self) -> tuple[bool, str]:
        if not Path(self.python).is_file():
            return False, f"isolated interpreter not found at {self.python}"
        return True, ""


@dataclass
class WorkerResult:
    ok: bool
    error: str = ""
    model_name: str = ""
    embeddings: list[dict] = field(default_factory=list)
    stderr: str = ""

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "error": self.error,
            "model_name": self.model_name,
            "n_embeddings": len(self.embeddings),
            "stderr_tail": self.stderr[-400:] if self.stderr else "",
        }


def run_worker(
    sequences: list[str],
    backend: str,
    config: WorkerConfig | None = None,
) -> WorkerResult:
    """Compute embeddings in the isolated environment."""
    config = config or WorkerConfig()
    model_name = BACKEND_MODELS.get(backend)
    if model_name is None:
        return WorkerResult(ok=False, error=f"unknown backend '{backend}'")
    ok, reason = config.available()
    if not ok:
        return WorkerResult(ok=False, error=reason)
    if not sequences:
        return WorkerResult(ok=True, model_name=model_name, embeddings=[])

    worker = config.ensure_worker()
    request = json.dumps({
        "backend": backend,
        "model_name": model_name,
        "sequences": sequences,
        "hf_home": str(config.hf_home.resolve()),
        "pooling": config.pooling,
        "layer": config.layer,
    })
    env = dict(os.environ)
    env["HF_HOME"] = str(config.hf_home.resolve())
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    env.setdefault("TRANSFORMERS_VERBOSITY", "error")
    try:
        completed = subprocess.run(  # noqa: S603 - fixed interpreter and script
            [str(config.python), str(worker)],
            input=request,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=config.timeout_s,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return WorkerResult(ok=False, error=f"embedding worker timed out after {config.timeout_s:.0f} s")
    except OSError as exc:
        return WorkerResult(ok=False, error=f"could not start the embedding worker: {exc}")

    stdout = (completed.stdout or "").strip()
    if not stdout:
        return WorkerResult(
            ok=False,
            error=f"embedding worker produced no output (exit {completed.returncode})",
            stderr=completed.stderr or "",
        )
    try:
        payload = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        return WorkerResult(
            ok=False,
            error=f"embedding worker output was not JSON: {exc}",
            stderr=completed.stderr or "",
        )
    if not payload.get("ok"):
        return WorkerResult(ok=False, error=payload.get("error", "unknown worker error"),
                            stderr=completed.stderr or "")
    return WorkerResult(
        ok=True,
        model_name=payload.get("model_name", model_name),
        embeddings=list(payload.get("results", [])),
        stderr=completed.stderr or "",
    )


def embed_sequences(
    sequences: list[str],
    backend: str = "esm",
    config: WorkerConfig | None = None,
    cache: "EmbeddingCacheLike | None" = None,
) -> dict:
    """Embed many sequences in one worker invocation.

    A single call keeps the model loaded once, which matters: loading ESM-2 takes
    most of a minute, so one process per sequence would dominate the runtime.
    Cached vectors are reused and only the misses are sent to the worker.
    """
    config = config or WorkerConfig()
    pending: list[str] = []
    resolved: dict[str, list[float]] = {}
    if cache is not None:
        for sequence in sequences:
            cached = cache.get_sequence(sequence, backend)
            if cached is not None:
                resolved[sequence] = list(cached)
            else:
                pending.append(sequence)
    else:
        pending = list(sequences)

    if pending:
        result = run_worker(pending, backend, config)
        if not result.ok:
            return {
                "ok": False,
                "error": result.error,
                "embeddings": resolved,
                "n_from_cache": len(resolved),
                "n_computed": 0,
                "stderr_tail": result.stderr[-400:] if result.stderr else "",
            }
        computed = 0
        for sequence, item in zip(pending, result.embeddings, strict=False):
            if not item.get("ok"):
                continue
            vector = [float(value) for value in item["embedding"]]
            resolved[sequence] = vector
            computed += 1
            if cache is not None:
                cache.put_sequence(sequence, backend, vector)
        return {
            "ok": True,
            "error": "",
            "embeddings": resolved,
            "n_from_cache": len(resolved) - computed,
            "n_computed": computed,
            "model_name": result.model_name,
        }
    return {
        "ok": True, "error": "", "embeddings": resolved,
        "n_from_cache": len(resolved), "n_computed": 0,
    }


class EmbeddingCacheLike:
    """Protocol note: any object with get_sequence/put_sequence works here."""

    def get_sequence(self, sequence: str, backend: str) -> list[float] | None:  # pragma: no cover
        raise NotImplementedError

    def put_sequence(self, sequence: str, backend: str, vector: list[float]) -> None:  # pragma: no cover
        raise NotImplementedError


def model_is_cached(model_name: str, config: WorkerConfig | None = None) -> bool:
    """True when the HuggingFace cache already holds this checkpoint.

    Used so that a backend is only reported as available once it has actually been
    downloaded. Having torch installed is not evidence that a given model works.
    """
    config = config or WorkerConfig()
    root = Path(config.hf_home)
    if not root.is_dir():
        return False
    slug = "models--" + model_name.replace("/", "--")
    model_dir = root / "hub" / slug
    if not model_dir.is_dir():
        # A few transformers versions nest under a different cache layout.
        model_dir = root / slug
        if not model_dir.is_dir():
            return False
    for pattern in ("*.safetensors", "*.bin", "*.h5", "*.msgpack"):
        if any(model_dir.rglob(pattern)):
            return True
    return False


def environment_report(config: WorkerConfig | None = None) -> dict:
    """Diagnose the isolated environment without changing anything."""
    config = config or WorkerConfig()
    report: dict = {
        "isolated_python": str(config.python),
        "isolated_python_exists": Path(config.python).is_file(),
        "hf_home": str(config.hf_home),
        "hf_home_exists": Path(config.hf_home).is_dir(),
        "backends": BACKEND_MODELS,
        "main_python": sys.executable,
    }
    if not Path(config.python).is_file():
        report["error"] = (
            "isolated environment not present; create one and install torch + transformers, or run without "
            "the deep branch"
        )
        return report
    probe = (
        "import json,sys;"
        "info={};"
        "\ntry:\n"
        "    import torch; info['torch']=torch.__version__; info['cuda']=torch.cuda.is_available()\n"
        "except Exception as e: info['torch']=f'missing: {e}'\n"
        "try:\n"
        "    import transformers; info['transformers']=transformers.__version__\n"
        "except Exception as e: info['transformers']=f'missing: {e}'\n"
        "print(json.dumps(info))\n"
    )
    worker = Path(tempfile.gettempdir()) / "moringa_env_probe.py"
    worker.write_text(probe, encoding="utf-8")
    try:
        completed = subprocess.run(  # noqa: S603
            [str(config.python), str(worker)], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=180, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["error"] = f"probe failed: {exc}"
        return report
    try:
        report.update(json.loads((completed.stdout or "{}").strip().splitlines()[-1]))
    except (json.JSONDecodeError, IndexError):
        report["error"] = f"probe output unreadable: {(completed.stderr or '')[-200:]}"
    return report
