"""Build any forecaster from a run config's model name and arguments."""

from __future__ import annotations

from weight_agnostic.models.base import Forecaster
from weight_agnostic.models.dlinear import DLinear
from weight_agnostic.models.esn import ESN
from weight_agnostic.models.gru import GRUForecaster
from weight_agnostic.models.linear import LinearForecaster
from weight_agnostic.models.masked_tcn import MaskedTCN
from weight_agnostic.models.naive import Persistence, SeasonalNaive
from weight_agnostic.models.revin import RevIN
from weight_agnostic.models.tcn import TCN

MODELS: dict[str, type[Forecaster]] = {
    "persistence": Persistence,
    "seasonal_naive": SeasonalNaive,
    "linear": LinearForecaster,
    "dlinear": DLinear,
    "tcn": TCN,
    "masked_tcn": MaskedTCN,
    "gru": GRUForecaster,
    "esn": ESN,
}

# Models with a shared-weight scale alpha (D11); every other model rejects alpha != 1.
TCN_FAMILY = ("tcn", "masked_tcn")

REVIN_EPS = 1e-5  # PLAN D6


def build_model(name: str, L: int, H: int, revin: bool, model_kwargs: dict | None = None) -> Forecaster:
    """The model named ``name``, wrapped in non-affine RevIN when ``revin`` (PLAN D6)."""
    try:
        cls = MODELS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; expected one of {tuple(MODELS)}") from None
    model = cls(L, H, **(model_kwargs or {}))
    return RevIN(model, eps=REVIN_EPS) if revin else model
