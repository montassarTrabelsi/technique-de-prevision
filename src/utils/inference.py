"""Inference & explainability layer for Transport_Delay_Live (compatible with v3 and v4 bundles).

* loads saved v3 or v4 bundles: complete pipeline (preprocessing + model) + decision threshold;
* validates user inputs and raises `InputError` with a readable message;
* provides fast model-agnostic per-prediction feature contribution explanations (`explain_prediction`).
"""
from datetime import date as _date, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import flights as F, trains as T
from src.utils.paths import MODELS_DIR, PROJECT_ROOT


class InputError(ValueError):
    """Raised when the user input is invalid (message is meant to be shown to the user)."""


class ModelFileError(FileNotFoundError):
    """Raised when a saved model file is missing or unreadable."""


_BUNDLE_FILES = {"flight": "flight_model.joblib", "train": "train_model.joblib"}

_FEATURE_LABELS = {
    "carrier": "Compagnie",
    "origin": "Aéroport de départ",
    "dest": "Aéroport d'arrivée",
    "route": "Liaison (route)",
    "dep_period": "Créneau horaire",
    "dep_hour": "Heure de départ",
    "dep_time_h": "Heure précise",
    "month": "Mois (saisonnalité)",
    "day_of_week": "Jour de la semaine",
    "day_of_month": "Jour du mois",
    "is_weekend": "Week-end",
    "sched_elapsed_min": "Durée programmée",
    "distance_km": "Distance (km)",
    "holiday_dist_days": "Proximité jour férié",
    "o_temp": "Température départ (°C)",
    "o_prcp": "Précipitations départ (mm)",
    "o_wspd": "Vent départ (km/h)",
    "d_temp": "Température arrivée (°C)",
    "d_prcp": "Précipitations arrivée (mm)",
    "d_wspd": "Vent arrivée (km/h)",
    "service_type": "Type de train",
    "company": "Opérateur ferroviaire",
    "station_code": "Gare",
    "train_number": "Numéro de train",
    "weekday": "Jour de la semaine",
    "sched_hour": "Heure programmée",
    "sched_time_h": "Heure précise",
    "rush_hour": "Heure de pointe",
    "stop_index": "Rang de l'arrêt",
    "n_stops": "Nombre total d'arrêts",
    "stop_frac": "Avancement dans le trajet",
}

_FALLBACK_BASELINES = {
    "flight": {
        "num_medians": {
            "month": 6.0, "day_of_week": 2.0, "day_of_month": 15.0, "is_weekend": 0.0,
            "dep_hour": 12.0, "dep_time_h": 12.5, "sched_elapsed_min": 135.0, "distance_km": 1000.0,
            "holiday_dist_days": 7.0, "o_temp": 18.0, "o_prcp": 0.0, "o_wspd": 12.0,
            "d_temp": 18.0, "d_prcp": 0.0, "d_wspd": 12.0,
        },
        "cat_modes": {"carrier": "DL", "dep_period": "morning", "origin": "ATL", "dest": "ATL", "route": "ATL-MCO"},
    },
    "train": {
        "num_medians": {
            "month": 6.0, "weekday": 2.0, "is_weekend": 0.0, "sched_hour": 12.0,
            "sched_time_h": 12.5, "rush_hour": 0.0, "stop_index": 3.0, "n_stops": 10.0,
            "stop_frac": 0.35, "holiday_dist_days": 7.0,
        },
        "cat_modes": {"service_type": "Intercity", "company": "NS", "station_code": "UT", "train_number": "1410"},
    },
}


def available_model_dirs(project_root: Path = PROJECT_ROOT) -> dict[str, Path]:
    """Return available model versions (e.g. {'v4': ..., 'v3': ...}) that have both bundles."""
    out = {}
    for label in ("v4", "v3"):
        d = project_root / "models" / label
        if (d / "flight_model.joblib").exists() and (d / "train_model.joblib").exists():
            out[label] = d
    if not out:
        out["v3"] = MODELS_DIR
    return out


def load_bundle(kind, models_dir=MODELS_DIR):
    if kind not in _BUNDLE_FILES:
        raise ValueError(f"kind must be one of {list(_BUNDLE_FILES)}")
    path = Path(models_dir) / _BUNDLE_FILES[kind]
    if not path.exists():
        raise ModelFileError(f"Modèle introuvable : {path.name}. Rétablissez les fichiers du dossier {path.parent.name}.")
    try:
        bundle = joblib.load(path)
    except Exception as e:
        raise ModelFileError(f"Impossible de lire {path.name} ({type(e).__name__}). Vérifiez le fichier et scikit-learn 1.7.2.") from e
    for k in ("pipeline", "threshold", "features"):
        if k not in bundle:
            raise ModelFileError(f"{path.name} est incomplet (clé « {k} » absente).")
    return bundle


def _num(name, value, lo, hi, integer=False):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise InputError(f"« {name} » doit être un nombre.")
    if not np.isfinite(v):
        raise InputError(f"« {name} » doit être un nombre fini.")
    if not lo <= v <= hi:
        raise InputError(f"« {name} » doit être compris entre {lo} et {hi} (valeur saisie : {v:g}).")
    if integer and abs(v - round(v)) > 1e-9:
        raise InputError(f"« {name} » doit être un entier.")
    return int(round(v)) if integer else v


def _to_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, _date):
        return value
    if value is None or value == "":
        raise InputError("Veuillez choisir une date.")
    try:
        return pd.Timestamp(value).date()
    except Exception:
        raise InputError("La date saisie est invalide.")


def _result(kind, bundle, proba, extra):
    thr = float(bundle["threshold"])
    base = float(bundle["metrics"]["validation"]["positive_rate"]) if "metrics" in bundle else float("nan")
    cls = int(proba >= thr)
    ratio = proba / base if base and base > 0 else float("nan")
    this, plural = ("ce vol", "vols") if kind == "flight" else ("cet arrêt de train", "arrêts de train")
    delay = bundle.get("delay_threshold_min")
    label = "Risque ÉLEVÉ de retard" if cls else "Risque FAIBLE de retard"
    pc = lambda x: f"{x:.1%}".replace(".", ",").replace("%", " %")
    if np.isfinite(ratio):
        explanation = (
            f"Le modèle ({bundle['model_name']}) estime à {pc(proba)} la probabilité que {this} arrive avec au moins {delay} minutes de retard. "
            f"Le seuil de décision est {pc(thr)} : au-dessus, le modèle déclare « risque élevé ». "
            f"Pour référence, {pc(base)} des {plural} de la période de validation étaient dans ce cas : "
            f"le risque estimé ici vaut {ratio:.1f} fois la moyenne ({'au-dessus' if ratio >= 1 else 'en dessous'} de la moyenne)."
        )
        explanation = explanation.replace(f"vaut {ratio:.1f} fois", f"vaut {ratio:.1f} fois".replace(".", ","))
    else:
        explanation = f"Probabilité estimée : {pc(proba)}."
    return {
        "category": "Vol" if kind == "flight" else "Train",
        "predicted_class": cls,
        "label": label,
        "probability": float(proba),
        "threshold": thr,
        "baseline_rate": base,
        "risk_ratio": float(ratio),
        "explanation": explanation,
        "model": bundle["model_name"],
        **extra,
    }


def explain_prediction(kind: str, bundle: dict, feature_dict: dict, top_k: int = 6) -> pd.DataFrame:
    """Fast occlusion-based feature attribution (delta probability in percentage points).

    Perturbs each feature (or logical group) back to its training median/mode and measures
    `p(original) - p(perturbed)` in a single batched `predict_proba` call (< 20 ms).
    """
    features = list(bundle["features"])
    base_row = {k: feature_dict[k] for k in features}
    ref = bundle.get("explain_baseline") or _FALLBACK_BASELINES[kind]
    num_med = ref.get("num_medians", {})
    cat_mod = ref.get("cat_modes", {})

    rows = [base_row]
    tested_cols = []
    for col in features:
        val = base_row[col]
        rep = num_med.get(col, cat_mod.get(col))
        if rep is None or str(val) == str(rep):
            continue
        perturbed = dict(base_row)
        perturbed[col] = rep
        rows.append(perturbed)
        tested_cols.append(col)

    if len(rows) == 1:
        return pd.DataFrame(columns=["Facteur", "Valeur", "Impact (pts %)"])

    X_batch = pd.DataFrame(rows)[features]
    probs = bundle["pipeline"].predict_proba(X_batch)[:, 1]
    p0 = float(probs[0])
    deltas = (p0 - probs[1:]) * 100.0

    records = []
    for col, delta in zip(tested_cols, deltas):
        val = base_row[col]
        val_str = f"{val:.1f}" if isinstance(val, (float, np.floating)) else str(val)
        records.append({
            "Facteur": _FEATURE_LABELS.get(col, col),
            "Valeur": val_str,
            "Impact (pts %)": round(float(delta), 2),
        })
    df = pd.DataFrame(records)
    df["abs_impact"] = df["Impact (pts %)"].abs()
    return df.sort_values("abs_impact", ascending=False).head(top_k).drop(columns="abs_impact").reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------- flights
def validate_flight_input(bundle, carrier, origin, dest, date, dep_hour, dep_minute, sched_elapsed_min, weather):
    airports = set(bundle["airports"]["airport"])
    if carrier not in bundle["carriers"]:
        raise InputError(f"Compagnie inconnue : « {carrier} ». Choisissez parmi la liste proposée.")
    for nm, v in (("Aéroport de départ", origin), ("Aéroport d'arrivée", dest)):
        if v not in airports:
            raise InputError(f"{nm} inconnu : « {v} ». Choisissez un code dans la liste.")
    if origin == dest:
        raise InputError("Les aéroports de départ et d'arrivée doivent être différents.")
    d = _to_date(date)
    if not _date(2000, 1, 1) <= d <= _date(2100, 12, 31):
        raise InputError("La date doit être comprise entre 2000 et 2100.")
    h = _num("Heure de départ", dep_hour, 0, 23, True)
    m = _num("Minute de départ", dep_minute, 0, 59, True)
    el = _num("Durée programmée (min)", sched_elapsed_min, 20, 1500)
    w = {
        "o_temp": _num("Température au départ (°C)", weather["o_temp"], -60, 60),
        "o_prcp": _num("Précipitations au départ (mm)", weather["o_prcp"], 0, 500),
        "o_wspd": _num("Vent au départ (km/h)", weather["o_wspd"], 0, 200),
        "d_temp": _num("Température à l'arrivée (°C)", weather["d_temp"], -60, 60),
        "d_prcp": _num("Précipitations à l'arrivée (mm)", weather["d_prcp"], 0, 500),
        "d_wspd": _num("Vent à l'arrivée (km/h)", weather["d_wspd"], 0, 200),
    }
    return d, h, m, el, w


def predict_flight(bundle, carrier, origin, dest, date, dep_hour, dep_minute, sched_elapsed_min, weather):
    d, h, m, el, w = validate_flight_input(bundle, carrier, origin, dest, date, dep_hour, dep_minute, sched_elapsed_min, weather)
    raw = F.raw_row_from_user(carrier, origin, dest, d, h, m, el, w, bundle["airports"])
    raw["OP_CARRIER"] = carrier
    X = F.engineer(raw)[bundle["features"]]
    proba = float(bundle["pipeline"].predict_proba(X)[0, 1])
    return _result("flight", bundle, proba, {"features": X.iloc[0].to_dict(), "distance_km": float(X["distance_km"].iloc[0])})


# ----------------------------------------------------------------------------------------------------- trains
def validate_train_input(bundle, service_type, company, station_code, train_number, date, hour, minute, stop_index, n_stops):
    if service_type not in bundle["service_types"]:
        raise InputError(f"Type de service inconnu : « {service_type} ».")
    if company not in bundle["companies"]:
        raise InputError(f"Opérateur inconnu : « {company} ».")
    if station_code not in set(bundle["stations"]["station_code"]):
        raise InputError("Gare inconnue : choisissez une gare de la liste.")
    tn = _num("Numéro de train", train_number, 1, 99999, True)
    d = _to_date(date)
    if not _date(2000, 1, 1) <= d <= _date(2100, 12, 31):
        raise InputError("La date doit être comprise entre 2000 et 2100.")
    h = _num("Heure prévue d'arrivée", hour, 0, 23, True)
    mi = _num("Minute prévue d'arrivée", minute, 0, 59, True)
    ns = _num("Nombre d'arrêts de la course", n_stops, 2, 120, True)
    si = _num("Rang de l'arrêt dans la course", stop_index, 1, ns - 1, True) if ns >= 2 else None
    return d, tn, h, mi, si, ns


def predict_train(bundle, service_type, company, station_code, train_number, date, hour, minute, stop_index, n_stops):
    d, tn, h, mi, si, ns = validate_train_input(bundle, service_type, company, station_code, train_number, date, hour, minute, stop_index, n_stops)
    raw = T.raw_row_from_user(service_type, company, station_code, tn, d, h, mi, si, ns)
    X = T.engineer(raw)[bundle["features"]]
    proba = float(bundle["pipeline"].predict_proba(X)[0, 1])
    return _result("train", bundle, proba, {"features": X.iloc[0].to_dict()})
