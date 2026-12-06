"""Run provenance: seeding, determinism, environment/git capture, and run records.

Every training or evaluation run writes ``record.json`` in its run directory with:
resolved config and seed; git commit, dirty flag, and diff (``diff.patch``) plus
copies of untracked files (``untracked/``); Python/PyTorch/CUDA/GPU versions and the lock-file hash;
data checksums, split borders, and normalization statistics (from the bundle);
per-epoch logs; the best checkpoint's metadata; and evaluation metrics. Predictions
(``.npz``) and the checkpoint (``checkpoint.pt``) sit next to it.

Call ``configure_determinism()`` at process start, before any CUDA work.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from weight_agnostic.paths import LOCK_FILE, REPO_ROOT

SCHEMA_VERSION = 1
CUBLAS_WORKSPACE = ":4096:8"
UNTRACKED_DIR = "untracked"  # copies of untracked files, inside the run directory
UNTRACKED_MAX_BYTES = 1 << 20
CHECKPOINT_FILE = "checkpoint.pt"  # best checkpoint of a training run (git-ignored)
# Generated outputs: excluded from the dirty check, so a sweep writing records does not
# make its own later runs look dirty.
OUTPUT_DIRS = ("runs", "results")


class DirtyTreeError(RuntimeError):
    pass


class RunExistsError(RuntimeError):
    pass


# ---------------------------------------------------------------- determinism


def configure_determinism() -> None:
    """Deterministic kernels everywhere (raise on any op lacking one)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Dedicated RNG for batch order, independent of model-init draws."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


# ---------------------------------------------------------------- environment


def _git_bytes(*args: str, repo: Path = REPO_ROOT) -> bytes:
    # Bytes, not text: text mode would translate line endings and corrupt diffs on Windows.
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, check=True).stdout


def _git(*args: str, repo: Path = REPO_ROOT) -> str:
    return _git_bytes(*args, repo=repo).decode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_info(repo: Path = REPO_ROOT) -> dict:
    """Commit, dirty flag, tracked diff vs HEAD (raw bytes), and untracked files.

    ``diff`` is the exact output of ``git diff HEAD --binary``; ``untracked`` maps each
    untracked, non-ignored path to its SHA-256 (None if unreadable). Generated output
    directories (OUTPUT_DIRS) are excluded from both.
    """
    scope = ["--", ".", *(f":(exclude){d}" for d in OUTPUT_DIRS)]
    try:
        commit = _git("rev-parse", "HEAD", repo=repo).strip()
    except (OSError, subprocess.CalledProcessError) as e:
        return {"available": False, "error": str(e)}
    diff = _git_bytes("diff", "HEAD", "--binary", *scope, repo=repo)
    untracked = [p for p in _git("ls-files", "--others", "--exclude-standard", "-z", *scope, repo=repo)
                 .split("\0") if p]  # fmt: skip
    untracked_hashes = {}
    for p in sorted(untracked):
        try:
            untracked_hashes[p] = sha256_bytes((repo / p).read_bytes())
        except OSError:
            untracked_hashes[p] = None
    return {
        "available": True,
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", repo=repo).strip(),
        "dirty": bool(diff) or bool(untracked),
        "diff": diff,
        "diff_sha256": sha256_bytes(diff) if diff else None,
        "untracked": untracked_hashes,
    }


def require_clean_tree(allow_dirty: bool = False, repo: Path = REPO_ROOT) -> dict:
    """For official sweeps: refuse to start on a dirty tree unless explicitly overridden."""
    info = git_info(repo)
    if not info.get("available"):
        raise DirtyTreeError(f"git unavailable: {info.get('error')}")
    if info["dirty"] and not allow_dirty:
        raise DirtyTreeError(
            "working tree is dirty; commit first or pass allow_dirty=True (the diff is saved)"
        )
    return info


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _nvidia_driver() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        )  # fmt: skip
        return out.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def environment_info(lock_file: Path = LOCK_FILE) -> dict:
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {p: _version(p) for p in ("torch", "numpy", "pandas", "matplotlib")},
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_capability": list(torch.cuda.get_device_capability(0)) if cuda else None,
        "nvidia_driver": _nvidia_driver() if cuda else None,
        "lock_file_sha256": sha256_bytes(lock_file.read_bytes()) if lock_file.exists() else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


# ---------------------------------------------------------------- run records


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None if math.isnan(obj) else str(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


REPLACE_ATTEMPTS = 20


def atomic_replace(tmp: Path, path: Path) -> None:
    """os.replace, retried briefly: on Windows it fails with PermissionError while another
    process (indexer, antivirus, editor file watcher) holds the target open."""
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def write_json(path: Path, obj: Any) -> None:
    """Atomic write, so an interrupted run never leaves a half-written record."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(to_jsonable(obj), indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp.write_bytes(text.encode("utf-8"))  # bytes: LF on every platform
    atomic_replace(tmp, path)


def load_record(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "record.json").read_text(encoding="utf-8"))


def is_complete(run_dir: Path) -> bool:
    try:
        return load_record(run_dir).get("status") == "completed"
    except (OSError, json.JSONDecodeError):
        return False


def should_skip(run_dir: Path, config: dict) -> bool:
    """Resume logic for sweeps: True if ``run_dir`` holds a completed run of ``config``.

    A completed run with a *different* config is an error, not a skip: silently
    keeping it would report results for a configuration that was never asked for.
    """
    if not is_complete(run_dir):
        return False
    stored = load_record(run_dir)["config"]
    if stored != to_jsonable(config):
        raise RunExistsError(
            f"{run_dir} holds a completed run with a different config; use overwrite/--force.\n"
            f"  stored:    {stored}\n  requested: {to_jsonable(config)}"
        )
    return True


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class RunRecorder:
    """Writes and incrementally updates one run's record.

    Use as a context manager: an exception marks the run ``failed``; normal exit
    marks it ``completed``. A completed run directory is never overwritten unless
    ``overwrite=True``, so resumable sweeps can skip finished runs.
    """

    def __init__(
        self,
        run_dir: Path,
        config: dict,
        data_provenance: dict,
        seed: int | None = None,
        overwrite: bool = False,
    ):
        self.run_dir = Path(run_dir)
        if is_complete(self.run_dir) and not overwrite:
            raise RunExistsError(f"{self.run_dir} already holds a completed run")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Retire the old record first: if anything below fails, the directory must not
        # still claim a completed run whose artifacts are gone.
        (self.run_dir / "record.json").unlink(missing_ok=True)
        # Clear artifacts of a previous attempt so nothing stale survives an overwrite.
        for stale in [*self.run_dir.glob("predictions_*.npz"), self.run_dir / "diff.patch",
                      self.run_dir / CHECKPOINT_FILE]:
            stale.unlink(missing_ok=True)
        shutil.rmtree(self.run_dir / UNTRACKED_DIR, ignore_errors=True)
        git = git_info()
        diff = git.pop("diff", b"")
        if diff:
            (self.run_dir / "diff.patch").write_bytes(diff)  # exact bytes; applies on any OS
            git["diff_file"] = "diff.patch"
        if git.get("untracked"):
            git["untracked"] = self._save_untracked(git["untracked"])
        self.record: dict = {
            "schema_version": SCHEMA_VERSION,
            "status": "running",
            "started_at": _now(),
            "finished_at": None,
            "config": config,
            "seed": seed,
            "git": git,
            "environment": environment_info(),
            "data": data_provenance,
            "model": None,
            "epochs": [],
            "checkpoint": None,
            "evaluations": {},
        }
        self._write()

    def _save_untracked(self, hashes: dict[str, str | None]) -> dict:
        """Copy untracked files (up to UNTRACKED_MAX_BYTES each) into the run directory,
        so code that only existed in the working tree can be recovered."""
        out = {}
        for rel, sha in hashes.items():
            src = REPO_ROOT / rel
            saved = False
            try:
                if sha is not None and src.stat().st_size <= UNTRACKED_MAX_BYTES:
                    dst = self.run_dir / UNTRACKED_DIR / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    saved = True
            except OSError:
                pass
            out[rel] = {"sha256": sha, "saved": saved}
        return out

    def _write(self) -> None:
        write_json(self.run_dir / "record.json", self.record)

    def set_model(self, description: dict) -> None:
        self.record["model"] = description
        self._write()

    def log_epoch(self, **values: Any) -> None:
        self.record["epochs"].append(values)
        self._write()

    def save_checkpoint(self, model: torch.nn.Module, **meta: Any) -> None:
        """Atomically replace the run's checkpoint with ``model``'s current weights.

        ``meta`` (e.g. epoch, val_mse) is stored in the file and in the record, together
        with the file's SHA-256, so the record identifies exactly which weights it scored.
        """
        path = self.run_dir / CHECKPOINT_FILE
        tmp = path.with_suffix(".pt.tmp")
        state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save({"state_dict": state, "meta": to_jsonable(meta)}, tmp)
        atomic_replace(tmp, path)
        self.record["checkpoint"] = {"file": CHECKPOINT_FILE, "sha256": sha256_bytes(path.read_bytes()),
                                     **meta}  # fmt: skip
        self._write()

    def set_summary(self, key: str, value: Any) -> None:
        """A top-level record entry for run-level results (e.g. the training summary)."""
        reserved = {"config", "seed", "git", "environment", "data", "model", "epochs", "checkpoint",
                    "evaluations", "status", "started_at", "finished_at", "schema_version", "error"}
        if key in reserved:
            raise ValueError(f"{key!r} is a reserved record field")
        self.record[key] = value
        self._write()

    def add_evaluation(self, result, save_predictions: bool = True, key: str | None = None,
                       extra: dict | None = None) -> None:  # fmt: skip
        """Store an ``EvalResult``'s metrics and (by default) its predictions.

        ``key`` overrides ``result.key`` (derived runs record several evaluations of one
        split and alpha, e.g. weight perturbations); ``extra`` adds fields to the entry.
        """
        key = result.key if key is None else key
        if key in self.record["evaluations"]:
            raise ValueError(f"evaluation {key!r} already recorded in {self.run_dir}")
        summary = result.summary()
        if clash := set(extra or {}) & (set(summary) | {"predictions_file"}):
            raise ValueError(f"extra fields {sorted(clash)} would overwrite the evaluation's own fields")
        summary.update(extra or {})
        if save_predictions:
            fname = f"predictions_{key}.npz"
            result.save_predictions(self.run_dir / fname)
            summary["predictions_file"] = fname
        self.record["evaluations"][key] = summary
        self._write()

    def finish(self, status: str = "completed", error: str | None = None) -> None:
        self.record["status"] = status
        self.record["finished_at"] = _now()
        if error:
            self.record["error"] = error
        self._write()

    def __enter__(self) -> RunRecorder:
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.finish("completed")
        else:
            self.finish("failed", error=f"{exc_type.__name__}: {exc}")
        return False


def load_checkpoint(path: Path, model: torch.nn.Module) -> dict:
    """Load weights saved by ``RunRecorder.save_checkpoint`` into ``model``; return the metadata."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    return ckpt["meta"]
