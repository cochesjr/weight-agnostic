"""Repository-relative locations used across the project."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "ETDataset" / "ETT-small"
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"
LOCK_FILE = REPO_ROOT / "uv.lock"

# PLAN D14: the TCN family (dense, capacity-matched, masked) trains for at most 100 epochs. DLinear and the GRU
# stay at 50.
TCN_CAP = 100
TCN_CAPS = (TCN_CAP,)


def cap_root(base: Path, cap: int = TCN_CAP) -> Path:
    """Where the TCN family's runs (``base`` = RUNS_DIR) or tables (RESULTS_DIR) at epoch cap ``cap`` live:
    ``base/cap<cap>/`` (``runs/cap100/phase4/``, ``runs/cap100/phase5/``, ...)."""
    if cap not in TCN_CAPS:
        raise ValueError(f"TCN epoch cap {cap} is not one of {TCN_CAPS}")
    return Path(base) / f"cap{cap}"
