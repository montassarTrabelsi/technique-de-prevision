"""Dataset availability, schema, target consistency, leakage and chronological-split checks."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import flights as F, trains as T
from src.utils import paths as P

RAW_FLIGHTS = [f"flight_with_weather_{y}.csv" for y in (2022, 2023, 2024)]
RAW_TRAINS = ["services-2023.csv", "services-2024.csv"] + [f"services-2025-{m:02d}.csv" for m in range(1, 9)]


@pytest.mark.parametrize("name", RAW_FLIGHTS)
def test_raw_flight_files_available(name):
    p = P.RAW_FLIGHTS / name
    if not p.exists():
        pytest.skip(f"raw file absent ({name}): not shipped in the Blackboard archive, see data/raw/README.md")
    assert p.stat().st_size > 1_000_000_000


@pytest.mark.parametrize("name", RAW_TRAINS)
def test_raw_train_files_available(name):
    p = P.RAW_TRAINS / name
    if not p.exists():
        pytest.skip(f"raw file absent ({name}): not shipped in the Blackboard archive, see data/raw/README.md")
    assert p.stat().st_size > 100_000_000


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_processed_files_exist(split):
    assert (P.PROCESSED / f"flights_{split}.parquet").exists()
    assert (P.PROCESSED / f"trains_{split}.parquet").exists()


def test_flight_expected_columns_and_types(flight_splits):
    df = flight_splits["train"]
    for c in F.RAW_COLUMNS + ["class"]:
        assert c in df.columns, c
    assert np.issubdtype(df["FL_DATE"].dtype, np.datetime64)
    assert np.issubdtype(df["CRS_DEP_TIME"].dtype, np.datetime64)
    assert df["class"].isin([0, 1]).all()
    for c in ("ARR_DELAY", "CRS_ELAPSED_TIME", "O_TEMP"):
        assert pd.api.types.is_float_dtype(df[c])


def test_train_expected_columns_and_types(train_splits):
    df = train_splits["train"]
    for c in ["service_id", "date", "service_type", "company", "station_code", "arrival_time", "arrival_delay", "stop_index", "n_stops", "class"]:
        assert c in df.columns, c
    assert np.issubdtype(df["date"].dtype, np.datetime64)
    assert df["class"].isin([0, 1]).all()


def test_flight_target_consistency(flight_splits):
    for s, df in flight_splits.items():
        assert ((df["ARR_DELAY"] >= F.DELAY_THRESHOLD_MIN).astype(int) == df["class"]).all(), s


def test_train_target_consistency(train_splits):
    for s, df in train_splits.items():
        assert ((df["arrival_delay"] >= T.DELAY_THRESHOLD_MIN).astype(int) == df["class"]).all(), s


def test_no_leaky_feature_columns():
    assert not set(F.LEAKY_COLUMNS) & set(F.FEATURES)
    assert not set(T.LEAKY_COLUMNS) & set(T.FEATURES)
    assert not {"class", "ARR_DELAY"} & set(F.FEATURES)
    assert not {"class", "arrival_delay"} & set(T.FEATURES)


def test_engineered_frames_have_exact_feature_columns(flight_splits, train_splits):
    assert list(F.engineer(flight_splits["val"].head(500)).columns) == F.FEATURES
    assert list(T.engineer(train_splits["val"].head(500)).columns) == T.FEATURES


def test_chronological_split_flights(flight_splits):
    d = {s: (df["FL_DATE"].min(), df["FL_DATE"].max()) for s, df in flight_splits.items()}
    assert d["train"][1] < d["val"][0] and d["val"][1] < d["test"][0]


def test_chronological_split_trains(train_splits):
    d = {s: (df["date"].min(), df["date"].max()) for s, df in train_splits.items()}
    assert d["train"][1] < d["val"][0] and d["val"][1] < d["test"][0]
    ids = {s: set(df["service_id"]) for s, df in train_splits.items()}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])


def test_no_duplicate_flights_within_and_across_splits(flight_splits):
    key = ["FL_DATE", "OP_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST"]
    tr = set(map(tuple, flight_splits["train"][key].astype(str).values))
    for s in ("val", "test"):
        assert not any(tuple(k) in tr for k in flight_splits[s][key].astype(str).values[:20000])
    assert not flight_splits["train"].duplicated().any()


def test_no_duplicate_train_stops(train_splits):
    for df in train_splits.values():
        assert not df["stop_id"].duplicated().any()


def test_missing_values_handling_flights(flight_splits):
    """Feature table has (almost) no NaN; the fitted preprocessing imputes the rest."""
    X = F.engineer(flight_splits["val"])
    assert X.isna().mean().max() < 0.001
    pre = F.make_preprocessor().fit(F.engineer(flight_splits["train"].iloc[:50000]), flight_splits["train"]["class"].iloc[:50000])
    Xn = X.head(1000).copy()
    Xn.loc[Xn.index[:50], ["o_temp", "d_wspd"]] = np.nan                   # simulate missing weather
    assert np.isfinite(pre.transform(Xn)).all()


def test_missing_values_handling_trains(train_splits):
    X = T.engineer(train_splits["val"])
    assert X.isna().sum().sum() == 0
    pre = T.make_preprocessor().fit(T.engineer(train_splits["train"].iloc[:50000]), train_splits["train"]["class"].iloc[:50000])
    Xn = X.head(1000).copy()
    Xn.loc[Xn.index[:50], ["stop_frac"]] = np.nan
    assert np.isfinite(pre.transform(Xn)).all()


def test_class_balance_is_reported_and_sane(flight_splits, train_splits):
    assert 0.1 < flight_splits["train"]["class"].mean() < 0.4
    assert 0.01 < train_splits["train"]["class"].mean() < 0.2


def test_dataset_selection_documented():
    sel = pd.read_csv(P.METADATA / "dataset_selection.csv", encoding="utf-8-sig")
    assert len(sel) == 35 and sel["décision"].notna().all() and sel["justification"].str.len().min() > 20
