import csv

import numpy as np
import pytest

from weight_agnostic.data.bundle import load_bundle
from weight_agnostic.data.ett import DATASETS, dataset_path


@pytest.fixture(scope="session")
def bundle():
    return load_bundle()


@pytest.fixture(scope="session")
def raw_csv():
    """Independent reference: each CSV parsed with the csv module and float(), no pandas."""
    out = {}
    for name in DATASETS:
        with open(dataset_path(name), newline="") as f:
            rows = list(csv.reader(f))
        out[name] = {
            "header": rows[0],
            "dates": [r[0] for r in rows[1:]],
            "values": np.array([[float(v) for v in r[1:]] for r in rows[1:]]),
        }
    return out
