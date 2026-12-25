"""Zero-leakage v4 feature engineering and seasonal calibration for flights and trains.

Designed to live in `src/preprocessing/v4_features.py` inside `Transport_Delay_Live`
(and `Transport_Delay_Livrable_3` if desired) so saved `.joblib` pipelines reload cleanly
with scikit-learn 1.7.2 without custom path hacks.

Key improvements over v3:
1. Fixes the `dest_arr_hour_share` bug (uses true scheduled arrival hour instead of dep_hour).
2. Adds cyclical time encodings (sin/cos) for hour, day of week, and month.
3. Adds flight schedule-padding features (actual scheduled duration vs. route median) and
   severe-weather flags (freezing, precipitation, high wind).
4. Adds interaction categoricals validated in v3.1 (`carrier|dep_hour`, `route|carrier`, etc.).
5. Adds `SeasonalPriorCalibrator`: empirical-Bayes monthly prior shift in log-odds space
   to eliminate winter over-prediction / false-alarm spikes (e.g., Nov-Dec ECE drift).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


FLIGHT_STATIC_SPECS = [
    ("orig_share", ["origin"]),
    ("dest_share", ["dest"]),
    ("route_share", ["route"]),
    ("carrier_share", ["carrier"]),
    ("carrier_at_origin_share", ["carrier", "origin"]),
    ("orig_hour_share", ["origin", "dep_hour"]),
    ("dest_arr_hour_share", ["dest", "arr_hour"]),  # Fixed: true arrival hour, not dep_hour
]

TRAIN_STATIC_SPECS = [
    ("station_share", ["station_code"]),
    ("station_hour_share", ["station_code", "sched_hour", "is_weekend"]),
    ("train_share", ["train_number"]),
    ("type_hour_share", ["service_type", "sched_hour"]),
    ("station_type_share", ["station_code", "service_type"]),
]


def _cyc(values: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angles = 2.0 * np.pi * (values.astype(float) / period)
    return np.sin(angles), np.cos(angles)


class FlightV4Features(BaseEstimator, TransformerMixin):
    """Leakage-safe pre-departure feature transformer for US flights."""

    CAT_LOW = ["carrier", "dep_period", "arr_period"]
    CAT_HIGH = [
        "origin", "dest", "route",
        "carrier_hour", "origin_period", "dest_period", "route_carrier",
    ]
    EXTRA_NUM = [
        "arr_hour", "arr_time_h",
        "dep_hour_sin", "dep_hour_cos",
        "arr_hour_sin", "arr_hour_cos",
        "dow_sin", "dow_cos",
        "month_sin", "month_cos",
        "sched_speed_kmh", "sched_padding_min",
        "o_freezing", "d_freezing", "o_has_prcp", "d_has_prcp",
        "o_high_wind", "d_high_wind", "weather_severity",
        "orig_share", "dest_share", "route_share", "carrier_share",
        "carrier_at_origin_share", "orig_hour_share", "dest_arr_hour_share",
    ]

    def _derive_base(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        dep_h = pd.to_numeric(out["dep_time_h"], errors="coerce").fillna(12.0)
        elapsed = pd.to_numeric(out["sched_elapsed_min"], errors="coerce").fillna(120.0)
        arr_time_h = (dep_h + elapsed / 60.0) % 24.0
        arr_hour = np.floor(arr_time_h).astype(int) % 24

        out["arr_time_h"] = arr_time_h
        out["arr_hour"] = arr_hour
        out["arr_period"] = pd.cut(
            arr_hour, [-1, 5, 11, 17, 24],
            labels=["night", "morning", "afternoon", "evening"],
        ).astype(str)

        out["dep_hour_sin"], out["dep_hour_cos"] = _cyc(dep_h.to_numpy(), 24.0)
        out["arr_hour_sin"], out["arr_hour_cos"] = _cyc(arr_time_h.to_numpy(), 24.0)
        out["dow_sin"], out["dow_cos"] = _cyc(pd.to_numeric(out["day_of_week"], errors="coerce").fillna(0).to_numpy(), 7.0)
        out["month_sin"], out["month_cos"] = _cyc(pd.to_numeric(out["month"], errors="coerce").fillna(1).to_numpy() - 1.0, 12.0)

        dist = pd.to_numeric(out["distance_km"], errors="coerce").fillna(0.0)
        out["sched_speed_kmh"] = dist / (elapsed.clip(lower=15.0) / 60.0)

        # Severe weather flags (NaN-safe: unknown weather yields 0 flag, raw NaNs still imputed by pipeline)
        o_t = pd.to_numeric(out.get("o_temp", np.nan), errors="coerce")
        d_t = pd.to_numeric(out.get("d_temp", np.nan), errors="coerce")
        o_p = pd.to_numeric(out.get("o_prcp", np.nan), errors="coerce")
        d_p = pd.to_numeric(out.get("d_prcp", np.nan), errors="coerce")
        o_w = pd.to_numeric(out.get("o_wspd", np.nan), errors="coerce")
        d_w = pd.to_numeric(out.get("d_wspd", np.nan), errors="coerce")

        out["o_freezing"] = (o_t <= 0.0).fillna(False).astype(float)
        out["d_freezing"] = (d_t <= 0.0).fillna(False).astype(float)
        out["o_has_prcp"] = (o_p > 0.5).fillna(False).astype(float)
        out["d_has_prcp"] = (d_p > 0.5).fillna(False).astype(float)
        out["o_high_wind"] = (o_w >= 30.0).fillna(False).astype(float)
        out["d_high_wind"] = (d_w >= 30.0).fillna(False).astype(float)
        out["weather_severity"] = (
            out["o_freezing"] + out["d_freezing"]
            + out["o_has_prcp"] + out["d_has_prcp"]
            + out["o_high_wind"] + out["d_high_wind"]
        )

        # Validated interaction categoricals (v3.1)
        out["carrier_hour"] = out["carrier"].astype(str) + "|" + out["dep_hour"].astype(int).astype(str)
        out["origin_period"] = out["origin"].astype(str) + "|" + out["dep_period"].astype(str)
        out["dest_period"] = out["dest"].astype(str) + "|" + out["arr_period"].astype(str)
        out["route_carrier"] = out["route"].astype(str) + "|" + out["carrier"].astype(str)
        return out

    def fit(self, X: pd.DataFrame, y=None):
        base = self._derive_base(X)
        n = float(len(base))
        self.default_share_ = float(np.log(0.5 / max(n, 1.0)))
        self.tables_ = []
        for name, cols in FLIGHT_STATIC_SPECS:
            t = base.groupby(cols, observed=True).size().rename(name).reset_index()
            t[name] = np.log(t[name] / max(n, 1.0))
            self.tables_.append((cols, t))
        # Route median scheduled duration for schedule-padding residual
        self.route_median_elapsed_ = (
            base.groupby("route", observed=True)["sched_elapsed_min"].median().to_dict()
        )
        self.global_median_elapsed_ = float(base["sched_elapsed_min"].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._derive_base(X)
        med = out["route"].map(self.route_median_elapsed_).fillna(self.global_median_elapsed_)
        out["sched_padding_min"] = out["sched_elapsed_min"].astype(float) - med.astype(float)
        for cols, t in self.tables_:
            col_name = t.columns[-1]
            merged = out[cols].merge(t, on=cols, how="left")[col_name].fillna(self.default_share_)
            out[col_name] = merged.to_numpy()
        return out


class TrainV4Features(BaseEstimator, TransformerMixin):
    """Leakage-safe pre-journey feature transformer for Dutch trains."""

    CAT_LOW = ["service_type", "company"]
    CAT_HIGH = [
        "station_code", "train_number",
        "train_station", "train_weekend", "station_hour", "station_service",
    ]
    EXTRA_NUM = [
        "sched_hour_sin", "sched_hour_cos",
        "dow_sin", "dow_cos",
        "month_sin", "month_cos",
        "stops_remaining", "is_terminus", "is_long_run",
        "station_share", "station_hour_share", "train_share",
        "type_hour_share", "station_type_share",
    ]

    def _derive_base(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        t_h = pd.to_numeric(out["sched_time_h"], errors="coerce").fillna(12.0)
        dow = pd.to_numeric(out["weekday"], errors="coerce").fillna(0)
        mon = pd.to_numeric(out["month"], errors="coerce").fillna(1)

        out["sched_hour_sin"], out["sched_hour_cos"] = _cyc(t_h.to_numpy(), 24.0)
        out["dow_sin"], out["dow_cos"] = _cyc(dow.to_numpy(), 7.0)
        out["month_sin"], out["month_cos"] = _cyc(mon.to_numpy() - 1.0, 12.0)

        si = pd.to_numeric(out["stop_index"], errors="coerce").fillna(1.0)
        ns = pd.to_numeric(out["n_stops"], errors="coerce").fillna(2.0)
        out["stops_remaining"] = (ns - 1.0 - si).clip(lower=0.0)
        out["is_terminus"] = (si >= ns - 1.0).astype(float)
        out["is_long_run"] = (ns >= 15.0).astype(float)

        out["train_station"] = out["train_number"].astype(str) + "|" + out["station_code"].astype(str)
        out["train_weekend"] = out["train_number"].astype(str) + "|" + out["is_weekend"].astype(int).astype(str)
        out["station_hour"] = out["station_code"].astype(str) + "|" + pd.to_numeric(out["sched_hour"], errors="coerce").fillna(0).astype(int).astype(str)
        out["station_service"] = out["station_code"].astype(str) + "|" + out["service_type"].astype(str)
        return out

    def fit(self, X: pd.DataFrame, y=None):
        base = self._derive_base(X)
        n = float(len(base))
        self.default_share_ = float(np.log(0.5 / max(n, 1.0)))
        self.tables_ = []
        for name, cols in TRAIN_STATIC_SPECS:
            t = base.groupby(cols, observed=True).size().rename(name).reset_index()
            t[name] = np.log(t[name] / max(n, 1.0))
            self.tables_.append((cols, t))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = self._derive_base(X)
        for cols, t in self.tables_:
            col_name = t.columns[-1]
            merged = out[cols].merge(t, on=cols, how="left")[col_name].fillna(self.default_share_)
            out[col_name] = merged.to_numpy()
        return out


class SeasonalPriorCalibrator(BaseEstimator, ClassifierMixin):
    """Wraps a fitted classifier with empirical-Bayes monthly prior-shift calibration.

    Fixes seasonal probability drift (e.g., models trained/thresholded on summer peaks
    over-predicting in November/December). Adjusts log-odds using smoothed monthly
    base rates observed on a held-out chronological calibration set.
    """

    def __init__(self, base_estimator, month_col: str = "month", prior_strength: float = 5000.0):
        self.base_estimator = base_estimator
        self.month_col = month_col
        self.prior_strength = prior_strength

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y, dtype=float)
        self.classes_ = np.array([0, 1])
        p_raw = np.clip(self.base_estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        self.global_obs_rate_ = float(np.clip(y_arr.mean(), 1e-5, 1.0 - 1e-5))
        self.global_pred_rate_ = float(np.clip(p_raw.mean(), 1e-5, 1.0 - 1e-5))
        # Global intercept correction in log-odds space
        self.global_shift_ = float(logit(self.global_obs_rate_) - logit(self.global_pred_rate_))

        months = pd.to_numeric(X[self.month_col], errors="coerce").fillna(-1).astype(int).to_numpy()
        self.month_shifts_ = {}
        for m in range(1, 13):
            mask = months == m
            n_m = int(mask.sum())
            if n_m == 0:
                self.month_shifts_[m] = self.global_shift_
                continue
            obs_m = (y_arr[mask].sum() + self.prior_strength * self.global_obs_rate_) / (n_m + self.prior_strength)
            pred_m = (p_raw[mask].sum() + self.prior_strength * self.global_pred_rate_) / (n_m + self.prior_strength)
            self.month_shifts_[m] = float(
                logit(np.clip(obs_m, 1e-5, 1.0 - 1e-5)) - logit(np.clip(pred_m, 1e-5, 1.0 - 1e-5))
            )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p_raw = np.clip(self.base_estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        months = pd.to_numeric(X[self.month_col], errors="coerce").fillna(-1).astype(int).to_numpy()
        shifts = np.array([self.month_shifts_.get(int(m), self.global_shift_) for m in months], dtype=float)
        p_adj = expit(logit(p_raw) + shifts)
        return np.column_stack([1.0 - p_adj, p_adj])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
