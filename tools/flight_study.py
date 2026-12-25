"""Freeze Live forecasts before departure and reconcile them after arrival."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import live_data as live
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from src.utils.inference import load_bundle
from src.utils.paths import MODELS_DIR

LOGS = ROOT / "logs" / "etude_vols"
QUERIES = (
    ("JFK", "DL", ""), ("JFK", "B6", ""),
    ("ATL", "DL", "LGA"), ("ATL", "DL", "BOS"),
    ("ORD", "UA", "DEN"), ("DFW", "AA", "LAX"),
    ("DEN", "UA", "SFO"), ("LAX", "UA", ""), ("SEA", "AS", ""),
)
GRACE = timedelta(minutes=75)
FLIGHT_CODE = re.compile(r"[A-Z0-9]{2}[0-9]{1,4}[A-Z]?")


def utc_now():
    return datetime.now(timezone.utc)


def open_study():
    LOGS.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(LOGS / "suivi.sqlite3", timeout=30)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS prediction (
            flight_key TEXT PRIMARY KEY,
            snapshot TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS outcome (
            flight_key TEXT PRIMARY KEY,
            arrival TEXT NOT NULL
        );
        """
    )
    return db


def utc_time(s):
    return datetime.fromisoformat(s)


def local_time(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M")


def is_upcoming(f, origin, carrier, start):
    if not isinstance(f.get("flight_iata"), str) or not FLIGHT_CODE.fullmatch(f["flight_iata"]):
        return False
    if (f.get("status") != "scheduled" or f.get("dep_actual_utc") or f.get("dep_actual")
            or f.get("arr_actual_utc") or f.get("arr_actual")):
        return False
    if (f.get("dep_iata"), f.get("airline_iata")) != (origin, carrier):
        return False
    try:
        dep = live._parse_utc(f["dep_time_utc"])
        arr = live._parse_utc(f["arr_time_utc"])
    except (KeyError, TypeError, ValueError):
        return False
    return start + timedelta(minutes=15) <= dep <= start + timedelta(hours=4) and dep < arr <= start + timedelta(hours=8)


def identity(flight):
    return json.dumps([flight[x] for x in ("flight_iata", "origin", "destination", "departure_utc")])


def physical_key(flight):
    # Airline aliases can occur in the same provider response.
    codes = {flight["flight_iata"]}
    alias = flight["codeshare"]
    if isinstance(alias, str) and FLIGHT_CODE.fullmatch(alias):
        codes.add(alias)
    return flight["origin"], flight["destination"], flight["departure_utc"], tuple(sorted(codes))


def capture(db):
    bundle = load_bundle("flight")
    with (MODELS_DIR / "flight_model.joblib").open("rb") as model_file:
        digest = hashlib.file_digest(model_file, "sha256").hexdigest()
    known = {physical_key(p) for _, p, _ in records(db)}
    batch = utc_now().isoformat()
    added = 0
    skipped = Counter()
    for origin, carrier, destination in QUERIES:
        try:
            raw = live.airlabs_departures(origin, carrier, destination)
            start = utc_now()
            selected = [f for f in raw if is_upcoming(f, origin, carrier, start)
                        and (not destination or f.get("arr_iata") == destination)]
            selected.sort(key=lambda f: f["dep_time_utc"])
            scored, excluded = live.score_flights(bundle, selected, now_utc=start, retain_inputs=True)
        except live.ApiError as error:
            print(f"{origin}/{carrier}/{destination or '*'} : {error}", flush=True)
            if "429" in str(error):
                break
            continue
        skipped.update(excluded)
        count = 0
        with db:
            for _, row in scored.iterrows():
                f = row["_snapshot"]
                now = utc_now()
                if utc_time(f["departure_utc"]) < now + timedelta(minutes=15):
                    continue
                p = float(row["Probabilité de retard"])
                f.update(
                    origin=row["De"], destination=row["Vers"], carrier=row["Compagnie"],
                    probability=p, threshold=float(bundle["threshold"]),
                    delay_minutes_threshold=int(bundle["delay_threshold_min"]),
                    model=bundle["model_name"], model_sha256=digest, captured_utc=now.isoformat(), batch=batch,
                )
                tag = physical_key(f)
                if tag in known:
                    continue
                inserted = db.execute(
                    "INSERT OR IGNORE INTO prediction VALUES (?, ?)", (identity(f), json.dumps(f))
                ).rowcount
                known.add(tag)
                count += inserted
                if count == 8:
                    break
        added += count
        print(f"{origin}/{carrier}/{destination or '*'} : {count} nouvelles prédictions figées", flush=True)
    print(f"Total ajouté : {added} | exclusions : {dict(skipped)} | appels : {dict(live.API_CALLS)}", flush=True)


def records(db):
    rows = db.execute(
        "SELECT flight_key, snapshot, arrival FROM prediction LEFT JOIN outcome USING (flight_key) ORDER BY flight_key"
    )
    return [(key, json.loads(p), json.loads(a) if a else None) for key, p, a in rows]


def match_outcome(flight, history, now):
    """Match the exact departure occurrence and calculate delay vs the frozen schedule."""
    matches = {
        (r.get("status"), r.get("arr_actual"), r.get("dep_actual"))
        for r in history if isinstance(r, dict)
        and (r.get("dep_iata"), r.get("arr_iata"), r.get("dep_time"))
        == (flight["origin"], flight["destination"], flight["departure_local"])
        and r.get("status") in {"landed", "cancelled", "diverted"}
    }
    if len(matches) != 1:
        return None
    status, actual, actual_dep = matches.pop()
    result = {"status": status, "actual_local": None, "departure_actual_local": actual_dep,
              "delay_minutes": None, "observed_utc": now.isoformat()}
    if status == "landed":
        try:
            delay = (local_time(actual) - local_time(flight["arrival_local"])).total_seconds() / 60
        except (TypeError, ValueError):
            return None
        actual_utc = utc_time(flight["arrival_utc"]) + timedelta(minutes=delay)
        if not (-120 <= delay <= 1440 and utc_time(flight["departure_utc"]) < actual_utc <= now):
            return None
        if actual_dep:
            try:
                dep_offset = local_time(actual_dep) - local_time(flight["departure_local"])
            except (TypeError, ValueError):
                return None
            if utc_time(flight["departure_utc"]) + dep_offset <= utc_time(flight["captured_utc"]):
                return {**result, "status": "parti avant la capture"}
        result.update(actual_local=actual, delay_minutes=delay)
    return result


def collect(db, budget, source="flight"):
    endpoint = {
        "flight": "https://airlabs.co/api/v9/flight",
        "flight-codeshare": "https://airlabs.co/api/v9/flight",
        "historical": "https://airlabs.co/api/v10/historical",
    }[source]
    due = defaultdict(list)
    now = utc_now()
    for key, p, outcome in records(db):
        if outcome is not None or utc_time(p["arrival_utc"]) + GRACE > now:
            continue
        code = p["flight_iata"]
        if source == "flight-codeshare":
            alias = p.get("codeshare")
            if not isinstance(alias, str) or not FLIGHT_CODE.fullmatch(alias) or alias == code:
                continue
            code = alias
        due[code].append((key, p))
    if not due:
        print("Aucun vol en attente dont l’arrivée prévue remonte à 75 minutes.", flush=True)
        return
    api_key = live._require_key("AIRLABS_API_KEY", "AirLabs")
    found = 0
    for code, flights in list(due.items())[:budget]:
        try:
            payload = live._get(
                "AirLabs", endpoint,
                params={"api_key": api_key, "flight_iata": code}, retries=0,
            )
        except live.ApiError as error:
            print(str(error), flush=True)
            if any(s in str(error) for s in ("429", "401", "403")):
                break
            continue
        if not isinstance(payload, dict) or payload.get("error"):
            print(f"AirLabs a refusé la consultation de la source {source}.", flush=True)
            break
        history = payload.get("response")
        if source.startswith("flight") and isinstance(history, dict):
            history = [history]
        if not isinstance(history, list):
            continue
        with db:
            for key, p in flights:
                outcome = match_outcome(p, history, utc_now())
                if outcome:
                    outcome["source"] = f"AirLabs/{source}"
                    found += db.execute(
                        "INSERT OR IGNORE INTO outcome VALUES (?, ?)", (key, json.dumps(outcome))
                    ).rowcount
    print(f"{found} nouveaux résultats confirmés | appels : {dict(live.API_CALLS)}", flush=True)


def arrival_offset_minutes(p):
    scheduled_utc = utc_time(p["arrival_utc"]).replace(tzinfo=None)
    return int((local_time(p["arrival_local"]) - scheduled_utc).total_seconds() / 60)


def report(db):
    flights = records(db)
    metrics_by_model = defaultdict(list)
    label_counts = Counter()
    path = LOGS / "vols.csv"
    fields = (
        "flight_iata", "origin", "destination", "carrier", "captured_utc", "departure_utc", "arrival_utc",
        "probability", "threshold", "model", "model_sha256", "alert", "status", "departure_actual_local", "actual_local",
        "delay_minutes", "delay_minutes_threshold", "observed_utc", "late", "source",
        "arrival_local", "arrival_offset_minutes", "duration", "weather_origin", "weather_destination",
    )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        for _, p, a in flights:
            a = a or {"status": "en attente"}
            late = int(a["delay_minutes"] >= p["delay_minutes_threshold"]) if a["status"] == "landed" else None
            alert = int(p["probability"] >= p["threshold"])
            label_counts[a["status"]] += 1
            writer.writerow({
                **p, **a, "alert": alert, "late": late,
                "arrival_offset_minutes": arrival_offset_minutes(p),
            })
            if late is not None:
                metrics_by_model[p["model_sha256"]].append((late, alert, p["probability"]))
    status = " · ".join(f"{name} : {n}" for name, n in sorted(label_counts.items())) or "Aucun vol."
    lines = [
        "# Test prospectif du prototype vols", "",
        f"Mise à jour UTC : {utc_now():%Y-%m-%d %H:%M}", "",
        f"Vols enregistrés : **{len(flights)}**. {status}", "",
        "Le retard est calculé à partir des heures locales prévues et réelles au même aéroport d’arrivée.",
        "Les résultats manquants, annulations et déroutements sont comptés à part.",
        "L’échantillon porte sur les départs suivis par l’étude. Les conclusions restent exploratoires.",
    ]
    # The tracked destinations are in the US. Flag unexpected local/UTC differences
    # in this field for inspection without altering the original snapshot.
    fractional = sum(arrival_offset_minutes(p) % 60 != 0 for _, p, _ in flights)
    if fractional:
        lines += [
            "",
            f"Contrôle des horaires : {fractional}/{len(flights)} arrivées prévues ont un écart UTC/local non entier en heures.",
            "Cette anomalie du flux doit être vérifiée. Le calcul du retard utilise les heures locales conservées.",
        ]
    sources = Counter(a.get("source", "AirLabs") for _, _, a in flights if a)
    if sources:
        lines += ["", "Sources des résultats : " + ", ".join(f"{name} ({n})" for name, n in sorted(sources.items())) + "."]
    for sha, xs in metrics_by_model.items():
        y, alerts, scores = map(list, zip(*xs))
        tp = sum(a * b for a, b in zip(y, alerts))
        tn = sum(not (a or b) for a, b in zip(y, alerts))
        f = lambda n, d: f"{n / d:.1%}" if d else "non calculable"
        lines += [
            "", f"## Modèle {sha[:12]}", "",
            f"- {len(y)} arrivées mesurées, {sum(y)} retards et {sum(alerts)} alertes.",
            f"- Vrais positifs {tp}, fausses alertes {sum(alerts) - tp}, retards manqués {sum(y) - tp}, vrais négatifs {tn}.",
            f"- Précision {f(tp, sum(alerts))}. Rappel {f(tp, sum(y))}.",
            f"- Taux observé de retard {f(sum(y), len(y))}. Probabilité moyenne prédite {f(sum(scores), len(scores))}.",
            f"- Score de Brier {brier_score_loss(y, scores):.4f}.",
        ]
        if 0 < sum(y) < len(y):
            lines += [f"- PR-AUC {average_precision_score(y, scores):.3f}. ROC-AUC {roc_auc_score(y, scores):.3f}."]
        else:
            lines += ["- PR-AUC et ROC-AUC non présentées en l’absence de l’une des deux classes."]
    (LOGS / "bilan.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Vols : {len(flights)} | {dict(label_counts)}", flush=True)


def follow(db, budget, source="flight"):
    pending = [utc_time(p["arrival_utc"]) for _, p, outcome in records(db) if outcome is None]
    if pending:
        until = max(pending) + GRACE
        print(f"Relevé à partir du {until:%Y-%m-%d %H:%M} UTC, maximum {budget} appels.", flush=True)
        time.sleep(max(0, (until - utc_now()).total_seconds()))
        collect(db, budget, source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("capture", "collect", "report", "follow"))
    parser.add_argument("--budget", type=int, default=64, choices=range(1, 201), metavar="1..200")
    parser.add_argument("--source", choices=("flight", "flight-codeshare", "historical"), default="flight")
    args = parser.parse_args()
    with open_study() as db:
        if args.command == "capture":
            capture(db)
        elif args.command == "collect":
            collect(db, args.budget, args.source)
        elif args.command == "follow":
            follow(db, args.budget, args.source)
        report(db)


if __name__ == "__main__":
    main()
