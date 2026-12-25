"""Application logic: real predictions, input validation, missing model handling, threshold-driven messages."""
import copy
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import flights as F, trains as T
from src.utils.inference import InputError, ModelFileError, load_bundle, predict_flight, predict_train

W = dict(o_temp=10.0, o_prcp=0.0, o_wspd=10.0, d_temp=15.0, d_prcp=0.0, d_wspd=10.0)


def flight_args(b, **over):
    a = dict(carrier=b["carriers"][0], origin="JFK", dest="LAX", date=date(2024, 6, 14), dep_hour=18, dep_minute=30, sched_elapsed_min=360, weather=dict(W))
    a.update(over)
    return a


def train_args(b, **over):
    st = b["stations"]["station_code"].iloc[0]
    a = dict(service_type=b["service_types"][0], company=b["companies"][0], station_code=st, train_number=1410, date=date(2025, 3, 12), hour=17, minute=45, stop_index=5, n_stops=15)
    a.update(over)
    return a


def test_flight_prediction_matches_direct_pipeline_call(flight_bundle, flight_splits):
    r = flight_splits["test"].iloc[100]
    d = pd.Timestamp(r["CRS_DEP_TIME"])
    wx = {k: (0.0 if pd.isna(r[c]) else r[c]) for k, c in zip(W, ("O_TEMP", "O_PRCP", "O_WSPD", "D_TEMP", "D_PRCP", "D_WSPD"))}
    res = predict_flight(flight_bundle, r["OP_CARRIER"], r["ORIGIN"], r["DEST"], d.date(), d.hour, d.minute, r["CRS_ELAPSED_TIME"], wx)
    direct = flight_bundle["pipeline"].predict_proba(F.engineer(flight_splits["test"].iloc[[100]]))[0, 1]
    assert abs(res["probability"] - direct) < 1e-9
    assert set(res) >= {"category", "predicted_class", "label", "probability", "threshold", "explanation"}
    assert res["category"] == "Vol" and 0 <= res["probability"] <= 1
    assert res["label"] in ("Risque ÉLEVÉ de retard", "Risque FAIBLE de retard")


def test_train_prediction_matches_direct_pipeline_call(train_bundle, train_splits):
    te = train_splits["test"]; te = te[te["stop_index"] >= 1].reset_index(drop=True)
    r = te.iloc[200]; t = str(r["arrival_time"])
    res = predict_train(train_bundle, r["service_type"], r["company"], r["station_code"], int(r["train_number"]), pd.Timestamp(r["date"]).date(),
                        int(t[11:13]), int(t[14:16]), int(r["stop_index"]), int(r["n_stops"]))
    direct = train_bundle["pipeline"].predict_proba(T.engineer(te.iloc[[200]]))[0, 1]
    assert abs(res["probability"] - direct) < 1e-9
    assert res["category"] == "Train"


def test_message_comes_from_model_threshold_not_hardcoded(flight_bundle, train_bundle):
    for bundle, fn, args in ((flight_bundle, predict_flight, flight_args(flight_bundle)), (train_bundle, predict_train, train_args(train_bundle))):
        lo, hi = copy.copy(bundle), copy.copy(bundle)
        lo["threshold"], hi["threshold"] = 1e-9, 1 - 1e-9
        assert fn(lo, **args)["predicted_class"] == 1
        assert fn(hi, **args)["predicted_class"] == 0


@pytest.mark.parametrize("over", [
    dict(dest="JFK"),                       # same airports
    dict(carrier="ZZ"),                     # unknown carrier
    dict(origin="NOPE"),                    # unknown airport
    dict(dep_hour=25), dict(dep_hour=-1), dict(dep_minute=60),
    dict(sched_elapsed_min=5), dict(sched_elapsed_min="abc"), dict(sched_elapsed_min=float("nan")),
    dict(date=None), dict(date="not a date"), dict(date=date(1900, 1, 1)),
    dict(weather=dict(W, o_temp=150)), dict(weather=dict(W, o_prcp=-1)), dict(weather=dict(W, d_wspd=900)),
])
def test_invalid_flight_inputs_raise_readable_errors(flight_bundle, over):
    with pytest.raises(InputError) as e:
        predict_flight(flight_bundle, **flight_args(flight_bundle, **over))
    assert len(str(e.value)) > 10


@pytest.mark.parametrize("over", [
    dict(service_type="Fusée"), dict(company="Inconnue"), dict(station_code="NOPE"), dict(train_number=0), dict(train_number="x"),
    dict(hour=24), dict(minute=-5), dict(n_stops=1), dict(stop_index=0), dict(stop_index=15, n_stops=15), dict(stop_index=20, n_stops=10), dict(date=None),
])
def test_invalid_train_inputs_raise_readable_errors(train_bundle, over):
    with pytest.raises(InputError):
        predict_train(train_bundle, **train_args(train_bundle, **over))


def test_repeated_predictions_are_stable(flight_bundle, train_bundle):
    a = [predict_flight(flight_bundle, **flight_args(flight_bundle))["probability"] for _ in range(3)]
    assert max(a) - min(a) < 1e-12
    b = [predict_train(train_bundle, **train_args(train_bundle))["probability"] for _ in range(3)]
    assert max(b) - min(b) < 1e-12


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(ModelFileError) as e:
        load_bundle("flight", models_dir=tmp_path)
    assert "09_Final_Model_Selection" in str(e.value)


def test_corrupted_model_file_gives_clear_error(tmp_path):
    (tmp_path / "train_model.joblib").write_bytes(b"not a joblib file")
    with pytest.raises(ModelFileError):
        load_bundle("train", models_dir=tmp_path)


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        load_bundle("bus")
