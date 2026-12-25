"""Reproducibility: re-running the data preparation from the raw files reproduces the processed tables exactly.
These tests read multi-GB raw files (30-60 s) and are skipped when the raw files are not present."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import flights as F, trains as T
from src.utils import paths as P


@pytest.mark.slow
def test_flight_validation_sample_is_reproducible(flight_splits):
    raw = P.RAW_FLIGHTS / "flight_with_weather_2023.csv"
    if not raw.exists():
        pytest.skip("raw flight file absent")
    df = F.sample_raw_year(raw, 0.03)
    clean, _ = F.clean_flights(df)
    clean = F.add_target(clean).sort_values(["FL_DATE", "CRS_DEP_TIME"], kind="stable").reset_index(drop=True)
    ref = flight_splits["val"]
    assert len(clean) == len(ref)
    assert np.array_equal(clean["ARR_DELAY"].to_numpy(), ref["ARR_DELAY"].to_numpy())
    assert (clean["class"].to_numpy() == ref["class"].to_numpy()).all()


@pytest.mark.slow
def test_train_test_month_is_reproducible(train_splits):
    raw = P.RAW_TRAINS / "services-2025-01.csv"
    if not raw.exists():
        pytest.skip("raw train file absent")
    clean, _ = T.clean_trains(T.sample_services(raw))
    ref = train_splits["test"]
    ref = ref[(ref["date"] >= "2025-01-01") & (ref["date"] < "2025-02-01")]
    assert len(clean) == len(ref)
    assert set(clean["stop_id"]) == set(ref["stop_id"])


def test_preprocessing_is_deterministic(flight_splits):
    X = F.engineer(flight_splits["val"].head(3000))
    y = flight_splits["val"]["class"].head(3000)
    a = F.make_preprocessor().fit_transform(X, y)
    b = F.make_preprocessor().fit_transform(X, y)
    assert np.allclose(a, b)                      # fixed random_state in the cross-fitted target encoder


def test_final_model_refit_is_reproducible(flight_splits, flight_bundle):
    from sklearn.base import clone
    tr = flight_splits["train"].iloc[::25]
    X, y = F.engineer(tr), tr["class"]
    base = flight_bundle.get("raw_pipeline", flight_bundle["pipeline"])      # pipeline avant recalibrage éventuel
    m1 = clone(base).fit(X, y)
    m2 = clone(base).fit(X, y)
    xs = F.engineer(flight_splits["val"].head(2000))
    assert np.allclose(m1.predict_proba(xs)[:, 1], m2.predict_proba(xs)[:, 1])
