"""Shared fixtures. Run from the project root:   python -m pytest tests -q"""
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.preprocessing import flights as F, trains as T  # noqa: E402
from src.utils import paths as P  # noqa: E402
from src.utils.inference import load_bundle  # noqa: E402


@pytest.fixture(scope="session")
def flight_splits():
    return {s: pd.read_parquet(P.PROCESSED / f"flights_{s}.parquet") for s in ("train", "val", "test")}


@pytest.fixture(scope="session")
def train_splits():
    return {s: pd.read_parquet(P.PROCESSED / f"trains_{s}.parquet") for s in ("train", "val", "test")}


@pytest.fixture(scope="session")
def flight_bundle():
    return load_bundle("flight")


@pytest.fixture(scope="session")
def train_bundle():
    return load_bundle("train")


@pytest.fixture(scope="session")
def flight_test_X(flight_splits):
    te = flight_splits["test"]
    return F.engineer(te), te["class"]


@pytest.fixture(scope="session")
def train_test_X(train_splits):
    te = train_splits["test"]
    return T.engineer(te), te["class"]
