"""
Train data: sampling, cleaning, target construction and feature engineering.

Source: "Dutch railway datasets" = open data of Rijden de Treinen (mirrored by DuckDB). One row = one stop of one service
(train run) on the Dutch network, with scheduled times, delays in minutes and cancellation flags.

Prediction moment: BEFORE the journey. Predictors are limited to the timetable (service type, operator, station,
scheduled time, position of the stop in the run) and calendar information. `service_max_delay`, the actual delays of
earlier stops and cancellation flags are only known during/after the run and are never used as predictors.
"""
import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.utils.paths import RANDOM_STATE

DELAY_THRESHOLD_MIN = 5           # significant arrival delay at a stop (sensitivity at 3 / 15 min in notebook 05)
TARGET = "class"
SERVICE_SAMPLING_MODULO = 50      # keep services whose RDT-ID % 50 == 0  (2 % of the runs, ALL their stops)
UNRELIABLE_DELAY_COMPANIES = ("DB",)   # delays always recorded as 0 -> measurement artefact (notebook 03, section 3)

RAW_RENAME = {
    "Service:RDT-ID": "service_id", "Service:Date": "date", "Service:Type": "service_type", "Service:Company": "company",
    "Service:Train number": "train_number", "Service:Completely cancelled": "service_cancelled",
    "Service:Partly cancelled": "service_partly_cancelled", "Service:Maximum delay": "service_max_delay",
    "Stop:RDT-ID": "stop_id", "Stop:Station code": "station_code", "Stop:Station name": "station_name",
    "Stop:Arrival time": "arrival_time", "Stop:Arrival delay": "arrival_delay", "Stop:Arrival cancelled": "arrival_cancelled",
    "Stop:Departure time": "departure_time", "Stop:Departure delay": "departure_delay",
    "Stop:Departure cancelled": "departure_cancelled"}

LEAKY_COLUMNS = ["service_cancelled", "service_partly_cancelled", "service_max_delay", "arrival_delay", "arrival_cancelled",
                 "departure_delay", "departure_cancelled"]

CAT_LOW = ["service_type", "company"]
CAT_HIGH = ["station_code", "train_number"]
NUM = ["month", "weekday", "is_weekend", "sched_hour", "sched_time_h", "rush_hour", "stop_index", "n_stops", "stop_frac",
       "holiday_dist_days"]
FEATURES = CAT_LOW + CAT_HIGH + NUM


def sample_services(path, modulo=SERVICE_SAMPLING_MODULO, chunksize=1_000_000):
    """Deterministic sample of whole services (all stops of a run stay together)."""
    parts = []
    for ch in pd.read_csv(path, chunksize=chunksize):
        ch = ch.rename(columns=RAW_RENAME)
        parts.append(ch[ch["service_id"] % modulo == 0])
    return pd.concat(parts, ignore_index=True)


def clean_trains(df):
    """Returns (clean_df, log). Keeps stops that have a realised scheduled arrival and a measured delay."""
    log = {"rows_in": len(df)}
    df = df.copy()
    n = len(df)
    df = df.drop_duplicates(subset=["stop_id"])
    log["duplicate_stops_removed"] = n - len(df)
    # position of the stop in the run (timetable information, known in advance) - before filtering rows
    df = df.sort_values(["service_id", "stop_id"], kind="stable")
    g = df.groupby("service_id")
    df["stop_index"] = g.cumcount()
    df["n_stops"] = g["stop_id"].transform("size")
    df["stop_frac"] = df["stop_index"] / (df["n_stops"] - 1).clip(lower=1)
    n = len(df)
    df = df[~df["service_cancelled"].astype(str).str.lower().isin(["true", "1"])]
    log["rows_of_cancelled_services_removed"] = n - len(df)
    n = len(df)
    df = df[~df["arrival_cancelled"].astype(str).str.lower().isin(["true", "1"])]
    log["cancelled_arrivals_removed"] = n - len(df)
    n = len(df)
    df = df.dropna(subset=["arrival_time", "arrival_delay", "station_code"])
    log["rows_without_arrival_info_removed (first stops, missing)"] = n - len(df)
    n = len(df)
    bad = (df["arrival_delay"] < -30) | (df["arrival_delay"] > 600)
    log["extreme_arrival_delays_removed (<-30 or >600 min)"] = int(bad.sum())
    df = df[~bad]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    # inconsistent spellings of the same service type ('Stoptrein'/'stoptrein', 'ipv'/'i.p.v.') are harmonised
    log["service_type_labels_before"] = int(df["service_type"].nunique())
    st = (df["service_type"].astype(str).str.lower().str.replace(".", "", regex=False)
          .str.replace(r"\s+", " ", regex=True).str.strip().str.capitalize())
    df["service_type"] = st
    log["service_type_labels_after"] = int(df["service_type"].nunique())
    # replacement buses / trams / metros ('... ipv trein') are not rail services: out of scope for a *train* delay model
    n = len(df)
    df = df[~df["service_type"].str.contains("bus|ipv", regex=True)]
    log["non_rail_replacement_services_removed (bus / tram / metro ipv trein)"] = n - len(df)
    # operators whose delays are not measured (always exactly 0 in the 2023 training data, see notebook 03)
    n = len(df)
    df = df[~df["company"].isin(UNRELIABLE_DELAY_COMPANIES)]
    log["rows_of_operators_without_measured_delays_removed (DB)"] = n - len(df)
    log["rows_out"] = len(df)
    return df.reset_index(drop=True), log


def add_target(df, threshold=DELAY_THRESHOLD_MIN):
    df = df.copy()
    df[TARGET] = (df["arrival_delay"] >= threshold).astype("int8")
    return df


def _nl_holidays(year):
    e = pd.Timestamp(easter(year))
    kings = pd.Timestamp(year, 4, 27)
    if kings.dayofweek == 6:
        kings = pd.Timestamp(year, 4, 26)
    return [pd.Timestamp(year, 1, 1), e - pd.Timedelta(days=2), e, e + pd.Timedelta(days=1), kings,
            pd.Timestamp(year, 5, 5), e + pd.Timedelta(days=39), e + pd.Timedelta(days=49), e + pd.Timedelta(days=50),
            pd.Timestamp(year, 12, 25), pd.Timestamp(year, 12, 26)]


def holiday_distance(dates, cap=7):
    """Days to the nearest Dutch public holiday (calendar arithmetic only), capped."""
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    years = sorted(set(d.dt.year.astype(int)))
    hol = pd.DatetimeIndex(sorted({h for y in range(min(years) - 1, max(years) + 2) for h in _nl_holidays(y)})).values.astype("datetime64[D]")
    dv = d.values.astype("datetime64[D]")
    idx = np.searchsorted(hol, dv)
    left = np.abs((dv - hol[np.clip(idx - 1, 0, len(hol) - 1)]).astype(int))
    right = np.abs((hol[np.clip(idx, 0, len(hol) - 1)] - dv).astype(int))
    return np.minimum(np.minimum(left, right), cap).astype("int16")


def engineer(df):
    """Model features from cleaned columns (also used at inference time). `arrival_time` holds the scheduled local
    time as 'YYYY-MM-DDTHH:MM:SS+01:00' - the local clock hour is read directly from the string."""
    out = pd.DataFrame(index=df.index)
    t = df["arrival_time"].astype(str)
    hour = pd.to_numeric(t.str.slice(11, 13), errors="coerce")
    minute = pd.to_numeric(t.str.slice(14, 16), errors="coerce")
    date = pd.to_datetime(df["date"])
    out["service_type"] = df["service_type"].astype(str)
    out["company"] = df["company"].astype(str)
    out["station_code"] = df["station_code"].astype(str)
    out["train_number"] = df["train_number"].astype(str)
    out["month"] = date.dt.month
    out["weekday"] = date.dt.dayofweek
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)
    out["sched_hour"] = hour
    out["sched_time_h"] = hour + minute / 60.0
    out["rush_hour"] = ((out["weekday"] < 5) & (hour.between(7, 9) | hour.between(16, 18))).astype(int)
    out["stop_index"] = df["stop_index"].astype(float)
    out["n_stops"] = df["n_stops"].astype(float)
    out["stop_frac"] = df["stop_frac"].astype(float)
    out["holiday_dist_days"] = holiday_distance(date)
    return out[FEATURES]


def make_preprocessor():
    return ColumnTransformer([
        ("cat_low", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005, sparse_output=False), CAT_LOW),
        ("cat_high", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=RANDOM_STATE), CAT_HIGH),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
    ], verbose_feature_names_out=False)


def station_lookup(df):
    return df[["station_code", "station_name"]].dropna().drop_duplicates("station_code").sort_values("station_name")


def raw_row_from_user(service_type, company, station_code, train_number, date, hour, minute, stop_index, n_stops):
    date = pd.Timestamp(date)
    t = f"{date:%Y-%m-%d}T{int(hour):02d}:{int(minute):02d}:00+01:00"
    return pd.DataFrame([{"service_type": service_type, "company": company, "station_code": station_code,
                          "train_number": str(train_number), "date": date, "arrival_time": t,
                          "stop_index": float(stop_index), "n_stops": float(n_stops),
                          "stop_frac": float(stop_index) / max(float(n_stops) - 1.0, 1.0)}])
