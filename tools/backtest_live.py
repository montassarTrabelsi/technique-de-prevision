"""Backtest en direct (lecture seule) : compare les risques prédits aux retards réellement observés aujourd'hui."""
import sys, os, json
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
root = sys.argv[1]; sys.path.insert(0, root); os.chdir(root)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from src.utils.inference import load_bundle, predict_train
import live_data as L

fb, tb = load_bundle("flight"), load_bundle("train")


def metrics(name, y, p, thr, base_test):
    y, p = np.asarray(y), np.asarray(p)
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    out = {"n": len(y), "retards_reels": int(y.sum()), "taux_reel": round(float(y.mean()), 3)}
    if 0 < y.sum() < len(y):
        out["ROC-AUC"] = round(float(roc_auc_score(y, p)), 3)
        out["PR-AUC"] = round(float(average_precision_score(y, p)), 3)
    out["alertes"] = int(pred.sum())
    out["precision"] = round(tp / pred.sum(), 3) if pred.sum() else None
    out["rappel"] = round(tp / y.sum(), 3) if y.sum() else None
    if y.sum() and pred.sum():
        out["lift_precision/taux"] = round((tp / pred.sum()) / y.mean(), 2)
    # top 20 % des plus risqués : quelle part de vrais retards ?
    k = max(1, int(round(0.2 * len(y)))); top = np.argsort(-p)[:k]
    out["taux_reel_dans_top20%"] = round(float(y[top].mean()), 3)
    out["taux_reel_dans_le_reste"] = round(float(np.delete(y, top).mean()), 3) if len(y) > k else None
    print(f"\n=== {name} ===")
    for k_, v in out.items():
        print(f"  {k_}: {v}")
    print("  (test d'entraînement :", base_test, ")")


# ------------------------------------------------------------------ TRAINS : arrêts déjà passés des trains en circulation
now = datetime.now(timezone.utc)
stations = ["ASD", "UT", "RTD", "GVC", "EHV", "ZL", "HT", "AH", "LEDN", "BD"]
known = set(tb["stations"]["station_code"])
uic_to_code, _ = L.ns_stations()
seen, jobs = set(), []
for st in stations:
    if st not in known:
        continue
    try:
        for d in L.ns_departures(st, 0, 25):
            key = (d["product"]["number"], d["plannedDateTime"][:10])
            if key not in seen:
                seen.add(key); jobs.append(d)
    except Exception as e:
        print("board", st, "erreur", e)
print("trains distincts:", len(jobs), "| appels NS:", L.API_CALLS["NS"])


def fetch(d):
    try:
        return L.ns_journey(d["product"]["number"], d["plannedDateTime"])
    except Exception:
        return None


with ThreadPoolExecutor(max_workers=6) as pool:
    journeys = list(pool.map(fetch, jobs))
rows, dedup = [], set()
for stops in journeys:
    if not stops:
        continue
    o = L._ordered_stops(stops); n = len(o)
    stype, comp, num = L._train_meta(tb, o)
    if None in (stype, comp, num) or not 2 <= n <= 120:
        continue
    for idx, s in enumerate(o):
        arr = (s.get("arrivals") or [None])[0]
        code = uic_to_code.get(str((s.get("stop") or {}).get("uicCode")))
        if idx == 0 or not arr or not arr.get("plannedTime") or not arr.get("actualTime") or code not in known:
            continue
        t = L._dt(arr["plannedTime"])
        if t > now or arr.get("delayInSeconds") is None:
            continue
        k = (num, t.isoformat(), code)
        if k in dedup:
            continue
        dedup.add(k)
        res = predict_train(tb, stype, comp, code, num, t.date(), t.hour, t.minute, idx, n)
        rows.append((res["probability"], int(arr["delayInSeconds"] >= tb["delay_threshold_min"] * 60), t.hour))
df = pd.DataFrame(rows, columns=["p", "y", "hour"])
print("arrêts passés évalués:", len(df), "| heures locales couvertes:", sorted(df["hour"].unique().tolist()))
tm = {k: round(v, 3) if isinstance(v, float) else v for k, v in tb["metrics"]["test"].items() if isinstance(v, (int, float))}
metrics("TRAINS (arrêts déjà passés aujourd'hui)", df["y"], df["p"], tb["threshold"], tm)

# ------------------------------------------------------------------ VOLS : vols déjà atterris
queries = [("JFK", "DL"), ("JFK", "B6"), ("ATL", "DL"), ("ORD", "UA"), ("ORD", "AA"), ("DFW", "AA"),
           ("LAX", "UA"), ("DEN", "UA"), ("DEN", "WN"), ("SEA", "AS"), ("MIA", "AA"), ("BOS", "B6")]
frows = []
for o, c in queries:
    try:
        raw = L.airlabs_departures(o, c, "")
    except Exception as e:
        print("AirLabs", o, c, "erreur", e); continue
    landed = [f for f in raw if f.get("status") == "landed" and f.get("arr_actual_utc") and f.get("arr_time_utc")]
    actual = {}
    for f in landed:
        a = L._parse_utc(f["arr_actual_utc"]); s = L._parse_utc(f["arr_time_utc"])
        actual[(f.get("flight_iata"), f["dep_time"][5:16])] = (a - s).total_seconds() / 60
    sc, sk = L.score_flights(fb, landed, include_past=True)
    for _, r in sc.iterrows():
        k = (r["Vol"], r["Départ (heure locale)"])
        if k in actual:
            frows.append((r["Probabilité de retard"], int(actual[k] >= fb["delay_threshold_min"]), r["De"], r["Vol"]))
fd = pd.DataFrame(frows, columns=["p", "y", "origin", "vol"]).drop_duplicates(subset=["vol", "origin"])
print("\nvols atterris évalués:", len(fd), "| origines:", fd["origin"].value_counts().to_dict(), "| appels AirLabs:", L.API_CALLS["AirLabs"])
fm = {k: round(v, 3) if isinstance(v, float) else v for k, v in fb["metrics"]["test"].items() if isinstance(v, (int, float))}
metrics("VOLS (vols déjà atterris aujourd'hui)", fd["y"], fd["p"], fb["threshold"], fm)
print("\nappels réseau:", dict(L.API_CALLS))
