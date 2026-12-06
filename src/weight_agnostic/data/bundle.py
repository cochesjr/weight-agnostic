"""One-stop loading: validated datasets, their train-split normalizers, and provenance.

``load_bundle`` gives the ETT datasets by default, or the Mackey-Glass regimes (PLAN D28, D29) when
asked for their names (``mackey_glass.DATASETS``); one bundle holds one family, never both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from weight_agnostic.data import mackey_glass
from weight_agnostic.data.datasets import is_mackey_glass
from weight_agnostic.data.ett import DATASETS, ETTSeries, check_aligned, load_ett
from weight_agnostic.data.normalize import Normalizer
from weight_agnostic.data.splits import SPLITS
from weight_agnostic.paths import DATA_DIR, REPO_ROOT


@dataclass(frozen=True, eq=False)
class ETTBundle:
    series: dict[str, ETTSeries]
    norms: dict[str, Normalizer]

    def __getitem__(self, name: str) -> ETTSeries:
        return self.series[name]

    def provenance(self) -> dict:
        """Data facts that go into every run record."""
        def rel(p: Path) -> str:
            try:
                return p.resolve().relative_to(REPO_ROOT).as_posix()
            except ValueError:
                return str(p)

        return {
            "files": {n: {"path": rel(s.path), "sha256": s.sha256, "n_rows": s.n_rows}
                      for n, s in self.series.items()},
            "splits": {
                name: {
                    "rows": [sp.start, sp.end],
                    "first": str(next(iter(self.series.values())).timestamps[sp.start]),
                    "last": str(next(iter(self.series.values())).timestamps[sp.end - 1]),
                }
                for name, sp in SPLITS.items()
            },
            "normalization": {n: norm.to_dict() for n, norm in self.norms.items()},
        }


@dataclass(frozen=True, eq=False)
class MGBundle(ETTBundle):
    """The Mackey-Glass regimes in the ETT bundle interface. Each regime is z-scored with its own
    train statistics (D3), so the tau = 17 source model's inputs use tau = 17 train statistics, and
    metrics are in each evaluated regime's own train z-units (D4)."""

    def provenance(self) -> dict:
        return {
            "files": {n: {"generator": "weight_agnostic.data.mackey_glass", "tau": s.tau, "sha256": s.sha256,
                          "n_rows": s.n_rows} for n, s in self.series.items()},  # fmt: skip
            "generator": mackey_glass.generator_provenance(),
            "splits": {name: {"rows": [sp.start, sp.end]} for name, sp in mackey_glass.SPLITS.items()},
            "normalization": {n: norm.to_dict() for n, norm in self.norms.items()},
        }


def load_mg_bundle(names: tuple[str, ...] = mackey_glass.DATASETS) -> MGBundle:
    series = {n: mackey_glass.load_mg(n) for n in names}
    return MGBundle(series=series, norms={n: Normalizer.fit(s) for n, s in series.items()})


def load_bundle(names: tuple[str, ...] = DATASETS, data_dir: Path = DATA_DIR) -> ETTBundle:
    if any(is_mackey_glass(n) for n in names):
        if not all(is_mackey_glass(n) for n in names):
            raise ValueError(f"a bundle holds ETT or Mackey-Glass datasets, not both: {names}")
        return load_mg_bundle(tuple(names))
    series = {n: load_ett(n, data_dir) for n in names}
    check_aligned(list(series.values()))
    norms = {n: Normalizer.fit(s) for n, s in series.items()}
    return ETTBundle(series=series, norms=norms)
