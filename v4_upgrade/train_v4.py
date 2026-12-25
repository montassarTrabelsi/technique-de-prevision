"""One-command v4 training & evaluation pipeline for DSPrevison (Flights & Trains).

Run locally on Windows with your Anaconda Python (scikit-learn 1.7.2):
    C:\\Users\\momor\\anaconda3\\python.exe v4_upgrade\\train_v4.py --mode both

Modes:
  - benchmark : Strict chronological split (Flights: 2022+H1 2023 -> val H2 2023 -> test 2024;
                Trains: 2023+H1 2024 -> val H2 2024 -> test 2025) to compare directly vs v3.
  - live      : Recency-updated models for Saturday's live demo (Flights: 2023+H1 2024 -> val H2 2024;
                Trains: 2024+Q1-Q2 2025 -> val Jul-Aug 2025) saved to Transport_Delay_Live/models/v4/.
  - both      : Runs benchmark first, then builds live v4 models (recommended).

Rules respected (AGENTS.md):
  - Read-only on Transport_Delay_Datasets/ and Transport_Delay_Prediction/ (never modified).
  - Never overwrites models/v3/; writes new bundles to Transport_Delay_Live/models/v4/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

ROOT = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT / "Transport_Delay_Live"
L3_DIR = ROOT / "Transport_Delay_Livrable_3"
DATASETS_DIR = ROOT / "Transport_Delay_Datasets"

# Ensure `src.preprocessing.v4_features` resolves identically at training & Live inference time
sys.path.insert(0, str(LIVE_DIR))

from src.preprocessing import flights as F  # noqa: E402
from src.preprocessing import trains as T  # noqa: E402
from src.preprocessing.v4_features import (  # noqa: E402
    FlightV4Features,
    SeasonalPriorCalibrator,
    TrainV4Features,
)
from src.utils.metrics import best_f1_threshold, evaluate  # noqa: E402

RANDOM_STATE = 42


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            total += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(total)


def full_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    res = evaluate(y, p, threshold)
    out = {k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else int(v)) for k, v in res.items()}
    out["brier"] = round(float(brier_score_loss(y, p)), 6)
    out["ece"] = round(expected_calibration_error(y, p), 6)
    return out


# ----------------------------------------------------------------------------- Data loading (chunked, read-only)
def load_flight_years(years: list[int], frac: float, seed: int = RANDOM_STATE) -> pd.DataFrame:
    base = DATASETS_DIR / "Flight_Delays" / "Kaggle" / "flnny123__mfdd-multi-modal-flight-delay-dataset" / "extracted" / "Aeolus" / "Flight_Tab"
    parts = []
    for y in years:
        path = base / f"flight_with_weather_{y}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing raw flight file: {path}")
        print(f"  [Flights] Sampling {path.name} (frac={frac:.2f})...", flush=True)
        raw = F.sample_raw_year(path, frac=frac, seed=seed + y)
        clean, log = F.clean_flights(raw)
        clean = F.add_target(clean)
        clean["year"] = y
        parts.append(clean)
        print(f"    -> {len(clean):,} clean rows (delay rate {clean[F.TARGET].mean():.3f})", flush=True)
    return pd.concat(parts, ignore_index=True)


def load_train_files(patterns: list[str], modulo: int) -> pd.DataFrame:
    base = DATASETS_DIR / "Train_Delays" / "Official_Open_Data" / "DuckDB_Dutch_Railway" / "extracted" / "services"
    if not base.exists():
        base = DATASETS_DIR / "Train_Delays" / "Other_Sources" / "DuckDB_Dutch_Railway" / "extracted" / "services"
    parts = []
    for pat in patterns:
        files = sorted(base.glob(pat))
        if not files:
            raise FileNotFoundError(f"No train files matching {pat} in {base}")
        for path in files:
            print(f"  [Trains] Sampling {path.name} (1/{modulo} services)...", flush=True)
            raw = T.sample_services(path, modulo=modulo)
            clean, _ = T.clean_trains(raw)
            clean = T.add_target(clean)
            parts.append(clean)
            print(f"    -> {len(clean):,} clean stops (delay rate {clean[T.TARGET].mean():.3f})", flush=True)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- Model builders
def make_flight_v4_pipeline() -> Pipeline:
    num_cols = list(F.NUM) + list(FlightV4Features.EXTRA_NUM)
    prep = ColumnTransformer(
        [
            ("cat_low", OneHotEncoder(handle_unknown="ignore", min_frequency=0.002, sparse_output=False), FlightV4Features.CAT_LOW),
            ("cat_high", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=RANDOM_STATE), FlightV4Features.CAT_HIGH),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ],
        verbose_feature_names_out=False,
    )
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=350,
        max_leaf_nodes=63,
        min_samples_leaf=150,
        l2_regularization=5.0,
        early_stopping=True,
        validation_fraction=0.05,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("v4", FlightV4Features()), ("prep", prep), ("clf", clf)])


def make_train_v4_pipeline() -> Pipeline:
    num_cols = list(T.NUM) + list(TrainV4Features.EXTRA_NUM)
    prep = ColumnTransformer(
        [
            ("cat_low", OneHotEncoder(handle_unknown="ignore", min_frequency=0.002, sparse_output=False), TrainV4Features.CAT_LOW),
            ("cat_high", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=RANDOM_STATE), TrainV4Features.CAT_HIGH),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ],
        verbose_feature_names_out=False,
    )
    # Regularized HGB replaces class-weighted RF (avoids RF's 0.36 raw ECE & scales faster on millions of rows)
    clf = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=350,
        max_leaf_nodes=63,
        min_samples_leaf=250,
        l2_regularization=20.0,
        early_stopping=True,
        validation_fraction=0.05,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("v4", TrainV4Features()), ("prep", prep), ("clf", clf)])


# ----------------------------------------------------------------------------- Training & evaluation
def run_flights(mode: str, frac: float, out_dir: Path) -> dict:
    t0 = time.time()
    print(f"\n=== FLIGHTS v4 ({mode}) ===", flush=True)
    if mode == "benchmark":
        df = load_flight_years([2022, 2023, 2024], frac=frac)
        X_all = F.engineer(df)
        y_all = df[F.TARGET].to_numpy()
        dates = pd.to_datetime(df["FL_DATE"])

        m_tr = (dates.dt.year == 2022) | ((dates.dt.year == 2023) & (dates.dt.month <= 6))
        m_val = (dates.dt.year == 2023) & (dates.dt.month >= 7)
        m_te = dates.dt.year == 2024
        period_label = "2022 + H1 2023 (weighted x2 for 2023)"
        weights = np.where(dates[m_tr].dt.year == 2023, 2.0, 1.0)
    else:
        df = load_flight_years([2023, 2024], frac=frac)
        X_all = F.engineer(df)
        y_all = df[F.TARGET].to_numpy()
        dates = pd.to_datetime(df["FL_DATE"])

        m_tr = (dates.dt.year == 2023) | ((dates.dt.year == 2024) & (dates.dt.month <= 6))
        m_val = (dates.dt.year == 2024) & (dates.dt.month >= 7)
        m_te = np.zeros(len(df), dtype=bool)
        period_label = "2023 + H1 2024 (recency-weighted x2 for 2024)"
        weights = np.where(dates[m_tr].dt.year == 2024, 2.0, 1.0)

    X_tr, y_tr = X_all[m_tr].reset_index(drop=True), y_all[m_tr]
    X_val, y_val = X_all[m_val].reset_index(drop=True), y_all[m_val]
    print(f"  Fitting Flight v4 HGB on {len(X_tr):,} rows...", flush=True)
    raw_pipe = make_flight_v4_pipeline()
    raw_pipe.fit(X_tr, y_tr, clf__sample_weight=weights)

    # Fit seasonal prior calibrator on first half of validation (Jul-Sep), select threshold on full val
    val_months = X_val["month"].to_numpy()
    cal_mask = val_months <= 10
    cal_pipe = SeasonalPriorCalibrator(raw_pipe, month_col="month", prior_strength=5000.0)
    cal_pipe.fit(X_val[cal_mask], y_val[cal_mask])

    p_val_raw = raw_pipe.predict_proba(X_val)[:, 1]
    p_val_cal = cal_pipe.predict_proba(X_val)[:, 1]
    thr_cal, _ = best_f1_threshold(y_val, p_val_cal)
    val_metrics_raw = full_metrics(y_val, p_val_raw, best_f1_threshold(y_val, p_val_raw)[0])
    val_metrics_cal = full_metrics(y_val, p_val_cal, thr_cal)
    print(f"  Val PR-AUC: {val_metrics_cal['pr_auc']:.4f} | ROC-AUC: {val_metrics_cal['roc_auc']:.4f} | ECE: {val_metrics_raw['ece']:.4f} -> {val_metrics_cal['ece']:.4f}", flush=True)

    test_metrics = None
    if m_te.any():
        X_te, y_te = X_all[m_te].reset_index(drop=True), y_all[m_te]
        p_te = cal_pipe.predict_proba(X_te)[:, 1]
        test_metrics = full_metrics(y_te, p_te, thr_cal)
        print(f"  Test 2024 PR-AUC: {test_metrics['pr_auc']:.4f} | ROC-AUC: {test_metrics['roc_auc']:.4f} | F1: {test_metrics['f1']:.4f} | ECE: {test_metrics['ece']:.4f}", flush=True)

    # Build reference stats for fast explainability in Streamlit
    num_medians = {c: float(X_tr[c].median()) for c in F.NUM}
    cat_modes = {c: str(X_tr[c].mode().iloc[0]) for c in F.CAT_LOW + F.CAT_HIGH}

    bundle = {
        "pipeline": cal_pipe,
        "raw_pipeline": raw_pipe,
        "threshold": float(thr_cal),
        "model_name": f"Flights v4 ({mode}, HGB + seasonal calibration)",
        "features": list(F.FEATURES),
        "delay_threshold_min": F.DELAY_THRESHOLD_MIN,
        "carriers": sorted(df["OP_CARRIER"].astype(str).unique().tolist()),
        "airports": F.airport_lookup(df),
        "train_rows": int(len(X_tr)),
        "training_period": period_label,
        "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "calibration": {
            "applied": True,
            "method": "seasonal_prior_shift",
            "ece_val_raw": val_metrics_raw["ece"],
            "ece_val_cal": val_metrics_cal["ece"],
        },
        "allow_missing_weather": True,
        "explain_baseline": {"num_medians": num_medians, "cat_modes": cat_modes},
        "metrics": {"validation": val_metrics_cal, "test": test_metrics or val_metrics_cal},
    }

    target_dir = out_dir if mode == "live" else (L3_DIR / "models" / "v4")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "flight_model.joblib"
    joblib.dump(bundle, out_path, compress=3)
    print(f"  Saved {mode} v4 flight model -> {out_path} ({time.time() - t0:.1f}s)", flush=True)

    return {"mode": mode, "train_rows": int(len(X_tr)), "val_raw": val_metrics_raw, "val_cal": val_metrics_cal, "test": test_metrics, "seconds": round(time.time() - t0, 1)}


def run_trains(mode: str, modulo: int, out_dir: Path) -> dict:
    t0 = time.time()
    print(f"\n=== TRAINS v4 ({mode}) ===", flush=True)
    if mode == "benchmark":
        df = load_train_files(["services-2023.csv", "services-2024.csv", "services-2025-*.csv"], modulo=modulo)
        X_all = T.engineer(df)
        y_all = df[T.TARGET].to_numpy()
        dates = pd.to_datetime(df["date"])

        m_tr = (dates.dt.year == 2023) | ((dates.dt.year == 2024) & (dates.dt.month <= 6))
        m_val = (dates.dt.year == 2024) & (dates.dt.month >= 7)
        m_te = dates.dt.year == 2025
        period_label = "2023 + H1 2024 (1/modulo services)"
        weights = np.where(dates[m_tr].dt.year == 2024, 2.0, 1.0)
    else:
        df = load_train_files(["services-2024.csv", "services-2025-*.csv"], modulo=modulo)
        X_all = T.engineer(df)
        y_all = df[T.TARGET].to_numpy()
        dates = pd.to_datetime(df["date"])

        m_tr = (dates.dt.year == 2024) | ((dates.dt.year == 2025) & (dates.dt.month <= 6))
        m_val = (dates.dt.year == 2025) & (dates.dt.month >= 7)
        m_te = np.zeros(len(df), dtype=bool)
        period_label = "2024 + H1 2025 (recency-weighted x2 for 2025)"
        weights = np.where(dates[m_tr].dt.year == 2025, 2.0, 1.0)

    X_tr, y_tr = X_all[m_tr].reset_index(drop=True), y_all[m_tr]
    X_val, y_val = X_all[m_val].reset_index(drop=True), y_all[m_val]
    print(f"  Fitting Train v4 Regularized HGB on {len(X_tr):,} stops...", flush=True)
    raw_pipe = make_train_v4_pipeline()
    raw_pipe.fit(X_tr, y_tr, clf__sample_weight=weights)

    cal_pipe = SeasonalPriorCalibrator(raw_pipe, month_col="month", prior_strength=5000.0)
    cal_pipe.fit(X_val, y_val)

    p_val_raw = raw_pipe.predict_proba(X_val)[:, 1]
    p_val_cal = cal_pipe.predict_proba(X_val)[:, 1]
    thr_cal, _ = best_f1_threshold(y_val, p_val_cal)
    val_metrics_raw = full_metrics(y_val, p_val_raw, best_f1_threshold(y_val, p_val_raw)[0])
    val_metrics_cal = full_metrics(y_val, p_val_cal, thr_cal)
    print(f"  Val PR-AUC: {val_metrics_cal['pr_auc']:.4f} | ROC-AUC: {val_metrics_cal['roc_auc']:.4f} | ECE: {val_metrics_raw['ece']:.4f} -> {val_metrics_cal['ece']:.4f}", flush=True)

    test_metrics = None
    if m_te.any():
        X_te, y_te = X_all[m_te].reset_index(drop=True), y_all[m_te]
        p_te = cal_pipe.predict_proba(X_te)[:, 1]
        test_metrics = full_metrics(y_te, p_te, thr_cal)
        print(f"  Test 2025 PR-AUC: {test_metrics['pr_auc']:.4f} | ROC-AUC: {test_metrics['roc_auc']:.4f} | F1: {test_metrics['f1']:.4f} | ECE: {test_metrics['ece']:.4f}", flush=True)

    num_medians = {c: float(X_tr[c].median()) for c in T.NUM}
    cat_modes = {c: str(X_tr[c].mode().iloc[0]) for c in T.CAT_LOW + T.CAT_HIGH}

    bundle = {
        "pipeline": cal_pipe,
        "raw_pipeline": raw_pipe,
        "threshold": float(thr_cal),
        "model_name": f"Trains v4 ({mode}, Regularized HGB + seasonal calibration)",
        "features": list(T.FEATURES),
        "delay_threshold_min": T.DELAY_THRESHOLD_MIN,
        "service_types": sorted(df["service_type"].astype(str).unique().tolist()),
        "companies": sorted(df["company"].astype(str).unique().tolist()),
        "stations": T.station_lookup(df),
        "train_rows": int(len(X_tr)),
        "training_period": period_label,
        "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "calibration": {
            "applied": True,
            "method": "seasonal_prior_shift",
            "ece_val_raw": val_metrics_raw["ece"],
            "ece_val_cal": val_metrics_cal["ece"],
        },
        "explain_baseline": {"num_medians": num_medians, "cat_modes": cat_modes},
        "metrics": {"validation": val_metrics_cal, "test": test_metrics or val_metrics_cal},
    }

    target_dir = out_dir if mode == "live" else (L3_DIR / "models" / "v4")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "train_model.joblib"
    joblib.dump(bundle, out_path, compress=3)
    print(f"  Saved {mode} v4 train model -> {out_path} ({time.time() - t0:.1f}s)", flush=True)

    return {"mode": mode, "train_rows": int(len(X_tr)), "val_raw": val_metrics_raw, "val_cal": val_metrics_cal, "test": test_metrics, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description="Train and benchmark Transport Delay v4 models.")
    ap.add_argument("--mode", choices=["benchmark", "live", "both"], default="both")
    ap.add_argument("--flight-frac", type=float, default=0.35, help="Sampling fraction per flight year (default 0.35)")
    ap.add_argument("--train-modulo", type=int, default=5, help="Keep 1/modulo rail services (default 5 = 20%%)")
    ap.add_argument("--only", choices=["flights", "trains", "all"], default="all")
    args = ap.parse_args()

    out_dir = LIVE_DIR / "models" / "v4"
    report = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "args": vars(args), "results": {}}
    modes = ["benchmark", "live"] if args.mode == "both" else [args.mode]

    for m in modes:
        if args.only in ("all", "flights"):
            report["results"][f"flights_{m}"] = run_flights(m, args.flight_frac, out_dir)
        if args.only in ("all", "trains"):
            report["results"][f"trains_{m}"] = run_trains(m, args.train_modulo, out_dir)

    report_path = ROOT / "v4_upgrade" / "v4_comparison_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDone! Full report saved to {report_path}")


if __name__ == "__main__":
    main()
