"""Mackey-Glass regimes, generated in-house (PLAN D28) and split chronologically 60/20/20 (D29).

    dx/dt = beta * x(t - tau) / (1 + x(t - tau)**n) - gamma * x(t),   beta = 0.2, gamma = 0.1, n = 10,

with constant history x = 1.2 on [-tau, 0]. Integration is classical RK4 at step h = 0.1 in
float64. The delayed value at a half step, x(t + h/2 - tau), is the linear interpolation of the
stored trajectory: the mean of its two neighbouring grid values (tau / h is an integer). The
trajectory is sampled every 1 time unit, and the first 1,000 time units are discarded, leaving
the 50,000 samples at t = 1000, 1001, ..., 50999 for each tau in {17, 20, 26, 30}.

**Exact, vectorized formulation.** The right-hand side is g(x(t - tau)) - gamma * x(t): linear in
the current state. One RK4 step is therefore affine in x_n,

    x_{n+1} = c * x_n + b_n,   c = R(-gamma h) = 1 - q + q^2/2 - q^3/6 + q^4/24,   q = gamma h,
    b_n = h/6 * [(1 - q + q^2/2 - q^3/4) g(x_{n-m}) + (4 - 2q + q^2/2) g(x_{n-m+1/2}) + g(x_{n-m+1})],

with m = tau / h, which is the textbook stage sequence k1..k4 multiplied out (algebraically
identical; it differs from the stage-by-stage evaluation only by float64 rounding, below 1e-12
over the first 300 time units, checked in tests/test_mackey_glass.py). The delayed values of the
next m steps are already known, so the forcing b_n is computed for m steps at once with numpy,
and only the scalar recurrence x_{n+1} = c * x_n + b_n runs as a Python loop
(``itertools.accumulate``). The coefficients are exact rationals rounded once to float64.

**Portability.** Only IEEE-754 +, -, *, / are used (x**10 is computed as x^8 * x^2 by
multiplication; no pow, exp, or fused multiply-add), each correctly rounded, so the output is
expected to be bit-for-bit the same on every conforming platform (checked on one machine so far).
The arrays are generated on load (about 0.1 s per regime) and checked against pinned SHA-256 checksums of their little-endian float64
bytes, as the ETT CSVs are; a mismatch raises ``DataValidationError``. Mackey-Glass at tau >= 17
is chaotic, so any different arithmetic (another RK4 code, a different operation order) gives a
trajectory that departs from this one after a few thousand time units while keeping its
statistics; the checksum pins this implementation's exact output.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate

import numpy as np

from weight_agnostic.data.ett import DataValidationError
from weight_agnostic.data.splits import Split

BETA, GAMMA, EXPONENT = 0.2, 0.1, 10  # Mackey & Glass (1977); the reservoirpy benchmark constants
HISTORY = 1.2  # x(t) on [-tau, 0]
STEPS_PER_UNIT = 10  # h = 1 / 10
BURN_IN = 1_000  # time units discarded
N_POINTS = 50_000  # samples kept, one per time unit
TAUS: tuple[int, ...] = (17, 20, 26, 30)
SOURCE_TAU = 17  # D29: the source regime; the others are the targets tau'

DATASETS: tuple[str, ...] = tuple(f"MG{t}" for t in TAUS)  # "MG17", "MG20", "MG26", "MG30"
SOURCE = f"MG{SOURCE_TAU}"
TARGETS: tuple[str, ...] = tuple(d for d in DATASETS if d != SOURCE)
VARIABLES: tuple[str, ...] = ("x",)  # one univariate series per regime

# D29: chronological 60/20/20. As with ETT (D1), a split's rows are where its targets live; val and
# test inputs may look back L rows into the previous split. No row is unused.
TRAIN_END, VAL_END, TEST_END = 30_000, 40_000, 50_000
SPLITS: dict[str, Split] = {
    "train": Split("train", 0, TRAIN_END),
    "val": Split("val", TRAIN_END, VAL_END),
    "test": Split("test", VAL_END, TEST_END),
}

# SHA-256 of each regime's 50,000 samples as little-endian float64 bytes (``array_sha256``).
EXPECTED_SHA256: dict[str, str] = {
    "MG17": "b9ab23ecc77a73d4d720176c24c9906c7cdc9cf4a9d5dfadfb8e6d8d10f7d12a",
    "MG20": "57938936dbe688bc134aef1e40ec0a18ef052f62689e80d5f11524d30c88ee68",
    "MG26": "719f0d8dc40e79fb5b391b5a0d003ba07d94676e364c21860b60841d53a4657a",
    "MG30": "8c18d2d4994a96dfb79e18ada5917e1484d2fc41187e0ab30561009bd3123e17",
}


def tau_of(name: str) -> int:
    if name not in DATASETS:
        raise ValueError(f"unknown Mackey-Glass dataset {name!r}; expected one of {DATASETS}")
    return int(name[2:])


def _g(d: np.ndarray) -> np.ndarray:
    """beta * d / (1 + d^10), with d^10 = d^8 * d^2 by repeated multiplication (no pow)."""
    d2 = d * d
    d4 = d2 * d2
    d8 = d4 * d4
    return BETA * d / (1.0 + d8 * d2)


def rk4_coefficients(steps_per_unit: int = STEPS_PER_UNIT) -> tuple[float, float, float, float]:
    """(c, w0, wh, w1) of the affine RK4 step, from exact rationals rounded once to float64."""
    h = Fraction(1, steps_per_unit)
    q = Fraction(str(GAMMA)) * h  # gamma = 1/10 exactly
    c = 1 - q + q**2 / 2 - q**3 / 6 + q**4 / 24
    w0 = h / 6 * (1 - q + q**2 / 2 - q**3 / 4)
    wh = h / 6 * (4 - 2 * q + q**2 / 2)
    w1 = h / 6
    return float(c), float(w0), float(wh), float(w1)


def integrate(tau: int, t_end: int, steps_per_unit: int = STEPS_PER_UNIT) -> np.ndarray:
    """The RK4 trajectory on the grid t = 0, h, ..., t_end (float64, length t_end / h + 1)."""
    if not (isinstance(tau, int) and tau > 0 and isinstance(t_end, int) and t_end >= 0):
        raise ValueError("tau and t_end must be non-negative integers (tau > 0)")
    m = tau * steps_per_unit  # delay in steps
    n_steps = t_end * steps_per_unit
    c, w0, wh, w1 = rk4_coefficients(steps_per_unit)
    # x[j] is the state at time (j - m) h: x[0..m] is the history on [-tau, 0].
    x = np.empty(m + 1 + n_steps, dtype=np.float64)
    x[: m + 1] = HISTORY
    n = 0
    while n < n_steps:
        k = min(m, n_steps - n)  # the next k steps only need delayed values that already exist
        d0 = x[n : n + k]  # x(t_n - tau) for steps n .. n + k - 1
        d1 = x[n + 1 : n + 1 + k]  # x(t_n + h - tau)
        dh = 0.5 * (d0 + d1)  # x(t_n + h/2 - tau), linear interpolation
        b = (w0 * _g(d0) + wh * _g(dh)) + w1 * _g(d1)
        step = list(accumulate(b.tolist(), lambda xv, bv: c * xv + bv, initial=float(x[n + m])))
        x[n + m + 1 : n + m + 1 + k] = step[1:]
        n += k
    return x[m:]


def sample(trajectory: np.ndarray, steps_per_unit: int = STEPS_PER_UNIT) -> np.ndarray:
    """The trajectory at integer times t = 0, 1, 2, ..."""
    return trajectory[::steps_per_unit]


def array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


@lru_cache(maxsize=None)
def generate(tau: int, steps_per_unit: int = STEPS_PER_UNIT, burn_in: int = BURN_IN,
             n_points: int = N_POINTS) -> np.ndarray:  # fmt: skip
    """The D28 series for ``tau``: samples at t = burn_in, ..., burn_in + n_points - 1 (read-only)."""
    traj = integrate(tau, burn_in + n_points - 1, steps_per_unit)
    out = np.ascontiguousarray(sample(traj, steps_per_unit)[burn_in:])
    assert out.shape == (n_points,)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class MGSeries:
    """One regime, in the shape of ``ETTSeries``: values (rows x 1 variable), float64, read-only."""

    name: str
    tau: int
    values: np.ndarray  # (N_POINTS, 1)
    sha256: str

    @property
    def variables(self) -> tuple[str, ...]:
        return VARIABLES

    @property
    def n_rows(self) -> int:
        return self.values.shape[0]

    def column(self, variable: str) -> np.ndarray:
        return self.values[:, VARIABLES.index(variable)]


def load_mg(name: str, verify_checksum: bool = True) -> MGSeries:
    """Generate one regime and check it against its pinned checksum."""
    tau = tau_of(name)
    series = generate(tau)
    sha = array_sha256(series)
    if verify_checksum and sha != EXPECTED_SHA256[name]:
        raise DataValidationError(f"{name}: SHA-256 {sha} != pinned {EXPECTED_SHA256[name]}; the generator's "
                                  f"output changed")  # fmt: skip
    values = series.reshape(-1, 1)  # a read-only view
    if not np.isfinite(values).all() or not ((values > 0) & (values < 1.5)).all():
        raise DataValidationError(f"{name}: values outside (0, 1.5)")
    return MGSeries(name=name, tau=tau, values=values, sha256=sha)


def generator_provenance() -> dict:
    """The D28 settings, recorded with every run's data provenance."""
    return {"equation": "dx/dt = beta x(t-tau) / (1 + x(t-tau)^n) - gamma x(t)", "beta": BETA, "gamma": GAMMA,
            "n": EXPONENT, "history": HISTORY, "method": "RK4, linear interpolation at half steps, float64",
            "h": 1 / STEPS_PER_UNIT, "sampling": 1, "burn_in": BURN_IN, "n_points": N_POINTS}  # fmt: skip
