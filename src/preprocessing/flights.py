"""
Flight data: sampling, cleaning, target construction and feature engineering.

Source: MFDD / "Aeolus" multi-modal flight delay dataset (Kaggle flnny123), yearly files
`flight_with_weather_<year>.csv` = US BTS on-time performance + daily weather at origin / destination.

Prediction moment: BEFORE departure. Only information known at that moment may be a predictor.
The recorded outcome columns (DEP_TIME, DEP_DELAY, TAXI_OUT, ARR_TIME, ARR_DELAY, ACTUAL_ELAPSED_TIME, AIR_TIME ...)
are kept in the cleaned table for analysis but are listed in `LEAKY_COLUMNS` and never given to the models.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from src.utils.paths import RANDOM_STATE

DELAY_THRESHOLD_MIN = 15          # BTS / FAA convention: an arrival is "delayed" when ARR_DELAY >= 15 min
TARGET = "class"

RAW_COLUMNS = ["FL_DATE", "OP_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST", "CRS_DEP_TIME", "DEP_TIME", "DEP_DELAY",
               "TAXI_OUT", "CRS_ARR_TIME", "ARR_TIME", "ARR_DELAY", "CRS_ELAPSED_TIME", "ACTUAL_ELAPSED_TIME", "AIR_TIME",
               "DAY_OF_WEEK", "O_TEMP", "O_PRCP", "O_WSPD", "D_TEMP", "D_PRCP", "D_WSPD",
               "O_LATITUDE", "O_LONGITUDE", "D_LATITUDE", "D_LONGITUDE"]

# information only known after the flight left / landed -> forbidden as predictors
LEAKY_COLUMNS = ["DEP_TIME", "DEP_DELAY", "TAXI_OUT", "ARR_TIME", "ARR_DELAY", "ACTUAL_ELAPSED_TIME", "AIR_TIME"]

CAT_LOW = ["carrier", "dep_period"]
CAT_HIGH = ["origin", "dest", "route"]
NUM = ["month", "day_of_week", "day_of_month", "is_weekend", "dep_hour", "dep_time_h", "sched_elapsed_min", "distance_km",
       "holiday_dist_days", "o_temp", "o_prcp", "o_wspd", "d_temp", "d_prcp", "d_wspd"]
FEATURES = CAT_LOW + CAT_HIGH + NUM


def sample_raw_year(path, frac, seed=RANDOM_STATE, chunksize=500_000):
    """Uniform random sample of a yearly CSV, read chunk by chunk (the files are 1.2-2 GB)."""
    parts = []
    for i, ch in enumerate(pd.read_csv(path, usecols=RAW_COLUMNS, chunksize=chunksize)):
        parts.append(ch.sample(frac=frac, random_state=seed + i))
    return pd.concat(parts, ignore_index=True)


def clean_flights(df):
    """Type conversion, duplicate removal and anomaly handling. Returns (clean_df, log dict)."""
    log = {"rows_in": len(df)}
    df = df.copy()
    for c in ["FL_DATE", "CRS_DEP_TIME", "CRS_ARR_TIME", "DEP_TIME", "ARR_TIME"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    n = len(df)
    df = df.drop_duplicates()
    log["duplicates_removed"] = n - len(df)
    n = len(df)
    df = df.dropna(subset=["FL_DATE", "OP_CARRIER", "ORIGIN", "DEST", "CRS_DEP_TIME", "ARR_DELAY", "CRS_ELAPSED_TIME"])
    log["dropped_missing_core_fields (cancelled/diverted or unparsable)"] = n - len(df)
    n = len(df)
    bad = (df["CRS_ELAPSED_TIME"] <= 0) | (df["CRS_ELAPSED_TIME"] > 1500)
    df = df[~bad]
    log["dropped_invalid_scheduled_duration"] = int(bad.sum())
    # physically impossible weather values -> NaN (kept row, imputed later with train statistics)
    rules = {"O_TEMP": (-60, 60), "D_TEMP": (-60, 60), "O_PRCP": (0, 500), "D_PRCP": (0, 500), "O_WSPD": (0, 200), "D_WSPD": (0, 200)}
    n_fix = 0
    for c, (lo, hi) in rules.items():
        m = (df[c] < lo) | (df[c] > hi)
        n_fix += int(m.sum())
        df.loc[m, c] = np.nan
    log["weather_values_set_to_NaN"] = n_fix
    log["rows_out"] = len(df)
    return df.reset_index(drop=True), log


def add_target(df, threshold=DELAY_THRESHOLD_MIN):
    df = df.copy()
    df[TARGET] = (df["ARR_DELAY"] >= threshold).astype("int8")
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


_CAL = USFederalHolidayCalendar()
_HOL_CACHE = {}


def holiday_distance(dates, cap=7):
    """Number of days to the nearest US federal holiday (0 = holiday), capped. Pure calendar arithmetic."""
    d = pd.to_datetime(pd.Series(dates)).dt.normalize()
    out = np.full(len(d), cap, dtype="int16")
    years = sorted(set(d.dt.year.dropna().astype(int)))
    key = (min(years) - 1, max(years) + 1)
    if key not in _HOL_CACHE:
        _HOL_CACHE[key] = _CAL.holidays(start=f"{key[0]}-01-01", end=f"{key[1]}-12-31").values.astype("datetime64[D]")
    hol = _HOL_CACHE[key]
    dv = d.values.astype("datetime64[D]")
    idx = np.searchsorted(hol, dv)
    left = np.abs((dv - hol[np.clip(idx - 1, 0, len(hol) - 1)]).astype(int))
    right = np.abs((hol[np.clip(idx, 0, len(hol) - 1)] - dv).astype(int))
    out = np.minimum(np.minimum(left, right), cap)
    return out.astype("int16")


def engineer(df):
    """Build the model features from (cleaned) raw columns. Same function is used at inference time."""
    out = pd.DataFrame(index=df.index)
    dep = pd.to_datetime(df["CRS_DEP_TIME"])
    out["carrier"] = df["OP_CARRIER"].astype(str)
    out["origin"] = df["ORIGIN"].astype(str)
    out["dest"] = df["DEST"].astype(str)
    out["route"] = out["origin"] + "-" + out["dest"]
    out["month"] = dep.dt.month
    out["day_of_week"] = dep.dt.dayofweek
    out["day_of_month"] = dep.dt.day
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["dep_hour"] = dep.dt.hour
    out["dep_time_h"] = dep.dt.hour + dep.dt.minute / 60.0
    out["dep_period"] = pd.cut(out["dep_hour"], [-1, 5, 11, 17, 24], labels=["night", "morning", "afternoon", "evening"]).astype(str)
    out["sched_elapsed_min"] = df["CRS_ELAPSED_TIME"].astype(float)
    out["distance_km"] = haversine_km(df["O_LATITUDE"], df["O_LONGITUDE"], df["D_LATITUDE"], df["D_LONGITUDE"])
    out["holiday_dist_days"] = holiday_distance(dep)
    for src, dst in [("O_TEMP", "o_temp"), ("O_PRCP", "o_prcp"), ("O_WSPD", "o_wspd"),
                     ("D_TEMP", "d_temp"), ("D_PRCP", "d_prcp"), ("D_WSPD", "d_wspd")]:
        out[dst] = df[src].astype(float)
    return out[FEATURES]


def make_preprocessor():
    """Fitted on the training set only (inside a Pipeline): one-hot (low cardinality), target encoding with
    internal cross-fitting (high cardinality), median imputation + standardisation (numeric)."""
    return ColumnTransformer([
        ("cat_low", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005, sparse_output=False), CAT_LOW),
        ("cat_high", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=RANDOM_STATE), CAT_HIGH),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
    ], verbose_feature_names_out=False)


def airport_lookup(df):
    """IATA code -> (latitude, longitude) learned from the data (used by the notebook application)."""
    o = df[["ORIGIN", "O_LATITUDE", "O_LONGITUDE"]].set_axis(["airport", "lat", "lon"], axis=1)
    d = df[["DEST", "D_LATITUDE", "D_LONGITUDE"]].set_axis(["airport", "lat", "lon"], axis=1)
    return pd.concat([o, d]).dropna().groupby("airport", as_index=False).median()


def raw_row_from_user(carrier, origin, dest, date, dep_hour, dep_minute, sched_elapsed_min, weather, airports):
    """Create the raw-like one-row frame consumed by engineer() from application inputs."""
    a = airports.set_index("airport")
    dep = pd.Timestamp(year=date.year, month=date.month, day=date.day, hour=int(dep_hour), minute=int(dep_minute))
    return pd.DataFrame([{
        "OP_CARRIER": carrier, "ORIGIN": origin, "DEST": dest, "CRS_DEP_TIME": dep, "CRS_ELAPSED_TIME": float(sched_elapsed_min),
        "O_LATITUDE": a.loc[origin, "lat"], "O_LONGITUDE": a.loc[origin, "lon"],
        "D_LATITUDE": a.loc[dest, "lat"], "D_LONGITUDE": a.loc[dest, "lon"],
        "O_TEMP": weather["o_temp"], "O_PRCP": weather["o_prcp"], "O_WSPD": weather["o_wspd"],
        "D_TEMP": weather["d_temp"], "D_PRCP": weather["d_prcp"], "D_WSPD": weather["d_wspd"]}])
