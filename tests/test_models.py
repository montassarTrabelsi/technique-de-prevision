"""Saved models: loading, input compatibility, determinism and consistency with the reported metrics."""
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.validation import check_is_fitted

from src.preprocessing import flights as F, trains as T


@pytest.mark.parametrize("fixture", ["flight_bundle", "train_bundle"])
def test_bundle_content(fixture, request):
    b = request.getfixturevalue(fixture)
    for k in ("pipeline", "threshold", "features", "metrics", "model_name", "sklearn_version", "delay_threshold_min"):
        assert k in b
    assert 0 < b["threshold"] < 1
    check_is_fitted(b["pipeline"])
    assert b["sklearn_version"] == sklearn.__version__, "models were saved with a different scikit-learn version"


def test_flight_predictions_valid_and_deterministic(flight_bundle, flight_test_X):
    X, y = flight_test_X
    xs = X.iloc[:1500]
    p1 = flight_bundle["pipeline"].predict_proba(xs[flight_bundle["features"]])[:, 1]
    p2 = flight_bundle["pipeline"].predict_proba(xs[flight_bundle["features"]])[:, 1]
    assert np.isfinite(p1).all() and (p1 >= 0).all() and (p1 <= 1).all()
    assert np.array_equal(p1, p2)
    assert len(np.unique(p1.round(4))) > 50                     # not a constant predictor


def test_train_predictions_valid_and_deterministic(train_bundle, train_test_X):
    X, y = train_test_X
    xs = X.iloc[:1500]
    p1 = train_bundle["pipeline"].predict_proba(xs[train_bundle["features"]])[:, 1]
    p2 = train_bundle["pipeline"].predict_proba(xs[train_bundle["features"]])[:, 1]
    assert np.isfinite(p1).all() and (p1 >= 0).all() and (p1 <= 1).all()
    # multi-threaded forest prediction sums trees in a non-fixed order: identical up to floating-point rounding (~1e-16)
    assert np.allclose(p1, p2, rtol=0, atol=1e-12)
    assert len(np.unique(p1.round(4))) > 50


def test_flight_reported_metrics_match_recomputation(flight_bundle, flight_test_X):
    """Consistency between reported results, saved model and application: recompute test PR-AUC / ROC-AUC."""
    X, y = flight_test_X
    p = flight_bundle["pipeline"].predict_proba(X[flight_bundle["features"]])[:, 1]
    rep = flight_bundle["metrics"]["test"]
    assert abs(average_precision_score(y, p) - rep["pr_auc"]) < 1e-6
    assert abs(roc_auc_score(y, p) - rep["roc_auc"]) < 1e-6
    assert roc_auc_score(y, p) > 0.6 and average_precision_score(y, p) > y.mean() * 1.3      # clearly better than chance


def test_train_reported_metrics_match_recomputation(train_bundle, train_test_X):
    X, y = train_test_X
    p = train_bundle["pipeline"].predict_proba(X[train_bundle["features"]])[:, 1]
    rep = train_bundle["metrics"]["test"]
    assert abs(average_precision_score(y, p) - rep["pr_auc"]) < 1e-6
    assert abs(roc_auc_score(y, p) - rep["roc_auc"]) < 1e-6
    assert roc_auc_score(y, p) > 0.6 and average_precision_score(y, p) > y.mean() * 1.3


def test_pipeline_rejects_missing_input_column(flight_bundle, flight_test_X):
    X, _ = flight_test_X
    with pytest.raises(Exception):
        flight_bundle["pipeline"].predict_proba(X.drop(columns=["dep_hour"]).iloc[:5])


def test_unseen_categories_do_not_crash(flight_bundle, train_bundle, flight_test_X, train_test_X):
    Xf = flight_test_X[0].iloc[:5].copy(); Xf["origin"], Xf["route"], Xf["carrier"] = "ZZZ", "ZZZ-YYY", "XX"
    assert np.isfinite(flight_bundle["pipeline"].predict_proba(Xf)[:, 1]).all()
    Xt = train_test_X[0].iloc[:5].copy(); Xt["station_code"], Xt["train_number"], Xt["company"] = "NOPE", "999999", "Nouveau"
    assert np.isfinite(train_bundle["pipeline"].predict_proba(Xt)[:, 1]).all()


def test_predictions_vary_with_inputs(flight_bundle, flight_test_X):
    """Sanity: predictions are not hard-coded; evening flight in bad weather is riskier than early-morning, calm weather."""
    X, _ = flight_test_X
    base = X.iloc[[0]].copy()
    a, b = base.copy(), base.copy()
    a["dep_hour"], a["dep_time_h"], a["dep_period"], a["o_prcp"], a["o_wspd"] = 6, 6.0, "morning", 0.0, 3.0
    b["dep_hour"], b["dep_time_h"], b["dep_period"], b["o_prcp"], b["o_wspd"] = 20, 20.0, "evening", 12.0, 35.0
    pa = flight_bundle["pipeline"].predict_proba(a)[0, 1]; pb = flight_bundle["pipeline"].predict_proba(b)[0, 1]
    assert pb > pa
