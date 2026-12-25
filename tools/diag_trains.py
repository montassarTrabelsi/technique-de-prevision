"""Diagnostic des trains : les retards observés sont-ils concentrés (une perturbation) ? l'AUC < 0.5 est-elle du bruit ?"""
import sys, os
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
sys.dont_write_bytecode = True
root = sys.argv[1]; sys.path.insert(0, root); os.chdir(root)
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src.utils.inference import load_bundle, predict_train
import live_data as L

tb = load_bundle("train")
now = datetime.now(timezone.utc)
known = set(tb["stations"]["station_code"]); uic_to_code, _ = L.ns_stations()
seen, jobs = set(), []
for st in ["ASD", "UT", "RTD", "GVC", "EHV", "ZL", "HT", "AH"]:
    for d in L.ns_departures(st, 0, 20):
        k = (d["product"]["number"], d["plannedDateTime"][:10])
        if k not in seen:
            seen.add(k); jobs.append(d)
print("trains distincts:", len(jobs))


def fetch(d):
    try:
        return L.ns_journey(d["product"]["number"], d["plannedDateTime"])
    except Exception:
        return None


with ThreadPoolExecutor(max_workers=4) as pool:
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
        if (num, t.isoformat(), code) in dedup:
            continue
        dedup.add((num, t.isoformat(), code))
        res = predict_train(tb, stype, comp, code, num, t.date(), t.hour, t.minute, idx, n)
        rows.append(dict(p=res["probability"], delay_min=arr["delayInSeconds"] / 60, y=int(arr["delayInSeconds"] >= 300), train=num, stype=stype,
                         station=code, hour=t.hour, idx=idx, n=n, frac=idx / max(n - 1, 1)))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(os.path.dirname(sys.argv[0]), "train_backtest.csv"), index=False)
print("arrêts:", len(df), "| retards >=5 min:", int(df.y.sum()), f"({df.y.mean():.1%})", "| proba moyenne prédite:", round(df.p.mean(), 3))
print("\n-- où sont les retards ? --")
pos = df[df.y == 1]
print("trains distincts parmi les retards:", pos.train.nunique(), "sur", int(df.y.sum()), "retards ;", "types:", pos.stype.value_counts().to_dict())
print("par train (top):", pos.train.value_counts().head(5).to_dict())
print("retard moyen des positifs (min):", round(pos.delay_min.mean(), 1), "| max:", round(pos.delay_min.max(), 1))
print("\n-- AUC par type de train --")
for t_, g in df.groupby("stype"):
    if g.y.sum() >= 3 and g.y.sum() < len(g):
        print(f"  {t_}: n={len(g)} retards={int(g.y.sum())} AUC={roc_auc_score(g.y, g.p):.2f}")
print("\n-- AUC par rang d'arrêt (début/milieu/fin de course) --")
df["pos"] = pd.cut(df.frac, [-0.01, 0.34, 0.67, 1.01], labels=["début", "milieu", "fin"])
for k_, g in df.groupby("pos", observed=True):
    if g.y.sum() >= 3:
        print(f"  {k_}: n={len(g)} retards={int(g.y.sum())} taux={g.y.mean():.1%} proba moy={g.p.mean():.3f} AUC={roc_auc_score(g.y, g.p):.2f}")
print("\n-- AUC global avec IC bootstrap (rééchantillonnage par TRAIN pour tenir compte de la corrélation) --")
rng = np.random.default_rng(0); trains = df.train.unique(); aucs = []
groups = {t_: g for t_, g in df.groupby("train")}
for _ in range(1000):
    s = pd.concat([groups[t_] for t_ in rng.choice(trains, len(trains))])
    if 0 < s.y.sum() < len(s):
        aucs.append(roc_auc_score(s.y, s.p))
print(f"  AUC = {roc_auc_score(df.y, df.p):.3f} | IC 95 % bootstrap par train = [{np.percentile(aucs, 2.5):.3f} ; {np.percentile(aucs, 97.5):.3f}] (AUC du test d'entraînement : 0.655)")
print("\n-- corrélation proba / caractéristiques --")
print(df[["p", "frac", "idx", "n", "hour"]].corr()["p"].round(2).to_dict())
print("calibration par tranche de proba:")
df["bin"] = pd.qcut(df.p, 4, duplicates="drop")
print(df.groupby("bin", observed=True).agg(n=("y", "size"), proba_moy=("p", "mean"), taux_reel=("y", "mean")).round(3).to_string())
