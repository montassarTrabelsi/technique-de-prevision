"""Données en direct (AirLabs, NS, Open-Meteo) et notation par les modèles enregistrés.

Améliorations v4 :
1. Météo horaire Open-Meteo à l'heure exacte de départ (origine) et d'arrivée (destination),
   avec repli automatique sur la moyenne journalière si l'heure manque.
2. Correction du bug de date de service après minuit pour les trains (utilise la date du
   premier départ de la course au lieu de la date d'arrivée de l'arrêt).
3. Instantané de secours hors-ligne (`logs/demo_snapshot.json`, sans aucune clé API) pour
   sécuriser la démonstration du samedi 5 décembre 2026.
"""
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.utils.inference import InputError, predict_flight, predict_train

NS_BASE = "https://gateway.apiportal.ns.nl/reisinformatie-api/api/v2"
AIRLABS_BASE = "https://airlabs.co/api/v9"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"

SNAPSHOT_PATH = Path(__file__).resolve().parent / "logs" / "demo_snapshot.json"
API_CALLS = Counter()


class ApiError(RuntimeError):
    """Erreur d'API avec un message lisible (ne contient jamais de clé)."""


# ------------------------------------------------------------------------------------------------ outils
def get_key(name):
    """Clé d'API : variable d'environnement du processus, sinon variable utilisateur Windows (registre)."""
    value = os.environ.get(name)
    if value and value.strip():
        return value.strip()
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                value = winreg.QueryValueEx(k, name)[0]
            return value.strip() or None
        except OSError:
            return None
    return None


def ttl_cache(seconds):
    """Cache mémoire très simple (arguments hashables) pour économiser les quotas d'API."""
    def deco(fn):
        store, lock = {}, threading.Lock()

        def wrapper(*args):
            now = time.time()
            with lock:
                hit = store.get(args)
                if hit and now - hit[0] < seconds:
                    return hit[1]
            value = fn(*args)
            with lock:
                store[args] = (now, value)
            return value

        wrapper.clear = store.clear
        return wrapper
    return deco


def clear_caches():
    for fn in (airlabs_departures, weather_forecast, ns_stations, ns_departures, ns_journey):
        fn.clear()


def _get(service, url, params=None, headers=None, retries=2):
    for attempt in range(retries + 1):
        API_CALLS[service] += 1
        try:
            r = requests.get(url, params=params, headers=headers, timeout=30)
        except requests.RequestException as e:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise ApiError(f"{service} : connexion impossible après {retries + 1} essais ({type(e).__name__}).") from None
        if r.status_code in (502, 503, 504) and attempt < retries:
            time.sleep(1.5 * (attempt + 1))
            continue
        break
    if r.status_code in (401, 403):
        raise ApiError(f"{service} : clé refusée (HTTP {r.status_code}). Vérifiez la variable d'environnement.")
    if r.status_code == 429:
        raise ApiError(f"{service} : trop de requêtes (HTTP 429). Réessayez dans quelques minutes.")
    if r.status_code >= 400:
        raise ApiError(f"{service} : erreur HTTP {r.status_code}.")
    try:
        return r.json()
    except ValueError:
        raise ApiError(f"{service} : réponse illisible.") from None


def _require_key(name, service):
    key = get_key(name)
    if not key:
        raise ApiError(f"{service} : variable d'environnement {name} introuvable. Ouvrez un NOUVEAU terminal après l'avoir créée.")
    return key


# ------------------------------------------------------------------------------------------------ instantané démo
def save_demo_snapshot(section: str, payload: dict):
    """Enregistre un instantané local (sans clé API) pour secours hors-ligne en soutenance."""
    try:
        SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        current = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8")) if SNAPSHOT_PATH.exists() else {}
        current[section] = {"saved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), **payload}
        SNAPSHOT_PATH.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def load_demo_snapshot(section: str):
    if not SNAPSHOT_PATH.exists():
        return None
    try:
        data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        return data.get(section)
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------------------------------------ météo (Open-Meteo, horaire + repli journalier)
@ttl_cache(1800)
def weather_forecast(points):
    """points : tuple de (code, lat, lon).
    Retourne {code: {'hourly': {'AAAA-MM-JJTHH': (temp, prcp, wind)}, 'daily': {'AAAA-MM-JJ': (temp_moy, prcp_sum, wind_moy)}}}.
    """
    out = {}
    for i in range(0, len(points), 50):
        chunk = points[i:i + 50]
        data = _get("Open-Meteo", OPEN_METEO, params={
            "latitude": ",".join(f"{p[1]:.4f}" for p in chunk),
            "longitude": ",".join(f"{p[2]:.4f}" for p in chunk),
            "hourly": "temperature_2m,precipitation,wind_speed_10m",
            "timezone": "auto",
            "forecast_days": 3,
            "wind_speed_unit": "kmh",
        })
        if isinstance(data, dict):
            data = [data]
        for p, d in zip(chunk, data):
            h = d.get("hourly") or {}
            hourly_map, days = {}, {}
            for t, te, pr, wi in zip(
                h.get("time", []), h.get("temperature_2m", []),
                h.get("precipitation", []), h.get("wind_speed_10m", []),
            ):
                if te is None:
                    continue
                pr_v, wi_v = float(pr or 0.0), float(wi or 0.0)
                hourly_map[t[:13]] = (float(te), pr_v, wi_v)
                days.setdefault(t[:10], []).append((float(te), pr_v, wi_v))
            daily_map = {
                day: (sum(x[0] for x in v) / len(v), sum(x[1] for x in v), sum(x[2] for x in v) / len(v))
                for day, v in days.items()
            }
            out[p[0]] = {"hourly": hourly_map, "daily": daily_map}
    return out


def _lookup_weather(wx_airport: dict, local_dt_str: str):
    """Cherche la météo horaire exacte ('YYYY-MM-DD HH:MM' -> 'YYYY-MM-DDTHH'), sinon moyenne du jour."""
    if not wx_airport:
        return None
    hour_key = local_dt_str[:10] + "T" + local_dt_str[11:13]
    val = wx_airport.get("hourly", {}).get(hour_key)
    if val is not None:
        return val
    return wx_airport.get("daily", {}).get(local_dt_str[:10])


# ------------------------------------------------------------------------------------------------ vols (AirLabs)
@ttl_cache(600)
def airlabs_departures(dep_iata, airline_iata="", arr_iata=""):
    key = _require_key("AIRLABS_API_KEY", "AirLabs")
    params = {"dep_iata": dep_iata, "limit": 50, "api_key": key}
    if airline_iata:
        params["airline_iata"] = airline_iata
    if arr_iata:
        params["arr_iata"] = arr_iata
    data = _get("AirLabs", f"{AIRLABS_BASE}/schedules", params=params)
    if isinstance(data, dict) and data.get("error"):
        raise ApiError("AirLabs a refusé la requête. Vérifiez l’accès et le quota.")
    return data.get("response", []) if isinstance(data, dict) else []


def _parse_utc(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)


def score_flights(bundle, flights, now_utc=None, include_past=False, retain_inputs=False, wx_override=None):
    """Notation des vols à venir avec météo horaire exacte au départ et à l'arrivée."""
    now_utc = now_utc or datetime.now(timezone.utc)
    carriers = set(bundle["carriers"])
    ap = bundle["airports"].set_index("airport")
    skipped, cand = Counter(), []
    for f in flights:
        try:
            dep_utc = _parse_utc(f["dep_time_utc"])
            datetime.strptime(f["dep_time"], "%Y-%m-%d %H:%M")
            datetime.strptime(f["arr_time"], "%Y-%m-%d %H:%M")
            arr_utc = _parse_utc(f["arr_time_utc"]) if retain_inputs else None
        except (KeyError, TypeError, ValueError):
            skipped["horaire illisible"] += 1
            continue
        if f.get("status") == "cancelled":
            skipped["vol annulé"] += 1
        elif dep_utc <= now_utc and not include_past:
            skipped["déjà parti"] += 1
        elif f.get("airline_iata") not in carriers:
            skipped["compagnie absente du modèle"] += 1
        elif f.get("dep_iata") not in ap.index or f.get("arr_iata") not in ap.index:
            skipped["aéroport absent du modèle (hors États-Unis)"] += 1
        elif not isinstance(f.get("duration"), (int, float)) or not 20 <= f["duration"] <= 1500:
            skipped["durée programmée absente ou invalide"] += 1
        else:
            cand.append((f, dep_utc))
    if not cand:
        return pd.DataFrame(), skipped
    codes = sorted({f["dep_iata"] for f, _ in cand} | {f["arr_iata"] for f, _ in cand})
    wx = wx_override if wx_override is not None else weather_forecast(
        tuple((c, float(ap.loc[c, "lat"]), float(ap.loc[c, "lon"])) for c in codes)
    )
    rows = []
    for f, dep_utc in cand:
        o = _lookup_weather(wx.get(f["dep_iata"]), f["dep_time"])
        d = _lookup_weather(wx.get(f["arr_iata"]), f["arr_time"])
        if o is None or d is None:
            skipped["météo indisponible"] += 1
            continue
        dep = datetime.strptime(f["dep_time"], "%Y-%m-%d %H:%M")
        try:
            res = predict_flight(
                bundle, f["airline_iata"], f["dep_iata"], f["arr_iata"],
                dep.date(), dep.hour, dep.minute, f["duration"],
                {"o_temp": o[0], "o_prcp": o[1], "o_wspd": o[2], "d_temp": d[0], "d_prcp": d[1], "d_wspd": d[2]},
            )
        except InputError:
            skipped["saisie refusée par le modèle"] += 1
            continue
        announced = None
        if f.get("dep_estimated_utc"):
            try:
                announced = round((_parse_utc(f["dep_estimated_utc"]) - dep_utc).total_seconds() / 60)
            except ValueError:
                pass
        row = {
            "Vol": f.get("flight_iata") or f"{f['airline_iata']}{f.get('flight_number', '')}",
            "Compagnie": f["airline_iata"],
            "Départ (heure locale)": f["dep_time"][5:16],
            "De": f["dep_iata"],
            "Vers": f["arr_iata"],
            "Durée prévue (min)": int(f["duration"]),
            "Météo dép.": f"{o[0]:.0f}°C / {o[1]:.1f}mm / {o[2]:.0f}km/h",
            "Retard annoncé (min)": announced,
            "Probabilité de retard": res["probability"],
            "Risque relatif": round(res["risk_ratio"], 2),
            "Risque": "ÉLEVÉ" if res["predicted_class"] else "faible",
            "_dep_utc": dep_utc,
            "_features": res["features"],
        }
        if retain_inputs:
            row["_snapshot"] = {
                "flight_iata": f.get("flight_iata"), "codeshare": f.get("cs_flight_iata"),
                "departure_utc": dep_utc.isoformat(), "arrival_utc": arr_utc.isoformat(),
                "departure_local": f["dep_time"], "arrival_local": f["arr_time"],
                "duration": f["duration"], "weather_origin": o, "weather_destination": d,
            }
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("_dep_utc").drop(columns="_dep_utc").reset_index(drop=True)
    return df, skipped


# ------------------------------------------------------------------------------------------------ trains (NS)
def _ns_headers():
    return {"Ocp-Apim-Subscription-Key": _require_key("NS_API_KEY", "NS")}


@ttl_cache(86400)
def ns_stations():
    payload = _get("NS", f"{NS_BASE}/stations", headers=_ns_headers()).get("payload", [])
    uic_to_code = {str(s["UICCode"]): s["code"] for s in payload if s.get("UICCode") and s.get("code")}
    return uic_to_code, {c: u for u, c in uic_to_code.items()}


@ttl_cache(60)
def ns_departures(station_code, offset_hours, max_journeys):
    params = {"station": station_code, "maxJourneys": max_journeys, "lang": "nl"}
    if offset_hours:
        start = datetime.now().astimezone() + pd.Timedelta(hours=offset_hours)
        params["dateTime"] = start.strftime("%Y-%m-%dT%H:%M:%S%z")
    return _get("NS", f"{NS_BASE}/departures", params=params, headers=_ns_headers()).get("payload", {}).get("departures", [])


@ttl_cache(120)
def ns_journey(train_number, date_time):
    params = {"train": train_number, "dateTime": date_time, "omitCrowdForecast": "true"}
    return _get("NS", f"{NS_BASE}/journey", params=params, headers=_ns_headers()).get("payload", {}).get("stops", [])


def _dt(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z")


def _ordered_stops(stops):
    keep = [s for s in stops if s.get("status") in ("ORIGIN", "STOP", "DESTINATION")]

    def key(s):
        ev = (s.get("arrivals") or s.get("departures") or [{}])[0]
        return _dt(ev["plannedTime"]) if ev.get("plannedTime") else datetime.max.replace(tzinfo=timezone.utc)
    return sorted(keep, key=key)


def _service_date(ordered_stops, fallback_dt):
    """Date du SERVICE (départ de l'origine), corrigeant le bug après minuit (00h–03h)."""
    if ordered_stops:
        first_ev = (ordered_stops[0].get("departures") or ordered_stops[0].get("arrivals") or [{}])[0]
        if first_ev.get("plannedTime"):
            return _dt(first_ev["plannedTime"]).date()
    return fallback_dt.date()


_COMPANY_ALIASES = {"ns international": "NS Int"}


def _train_meta(bundle, stops):
    ev = (stops[0].get("departures") or [{}])[0] if stops else {}
    prod = ev.get("product") or {}
    types = {x.casefold(): x for x in bundle["service_types"]}
    comps = {x.casefold(): x for x in bundle["companies"]}
    stype = types.get(str(prod.get("longCategoryName", "")).casefold())
    op = str(prod.get("operatorName", "")).casefold()
    company = comps.get(op) or comps.get(_COMPANY_ALIASES.get(op, "").casefold())
    try:
        number = int(prod.get("number"))
    except (TypeError, ValueError):
        number = None
    if number is not None and not 1 <= number <= 99999:
        number = None
    return stype, company, number


def score_journey(bundle, stops, only_future=True):
    uic_to_code, _ = ns_stations()
    now = datetime.now(timezone.utc)
    stops = _ordered_stops(stops)
    stype, company, number = _train_meta(bundle, stops)
    if None in (stype, company, number):
        return pd.DataFrame(), "Ce train n'est pas couvert par le modèle (type de service, opérateur ou numéro de train hors de la plage connue)."
    known, n, rows = set(bundle["stations"]["station_code"]), len(stops), []
    names = dict(zip(bundle["stations"]["station_code"], bundle["stations"]["station_name"]))
    for idx, s in enumerate(stops):
        arr = (s.get("arrivals") or [None])[0]
        code = uic_to_code.get(str((s.get("stop") or {}).get("uicCode")))
        if idx == 0 or not arr or not arr.get("plannedTime") or code not in known or not 2 <= n <= 120:
            continue
        t = _dt(arr["plannedTime"])
        if only_future and t <= now:
            continue
        s_date = _service_date(stops, t)
        res = predict_train(bundle, stype, company, code, number, s_date, t.hour, t.minute, idx, n)
        delay = arr.get("delayInSeconds")
        rows.append({
            "Arrêt": names.get(code, s["stop"].get("name")),
            "Rang": idx,
            "Arrivée prévue": t.strftime("%H:%M"),
            "Retard actuel (min)": None if delay is None else round(delay / 60),
            "Probabilité de retard": res["probability"],
            "Risque relatif": round(res["risk_ratio"], 2),
            "Risque": "ÉLEVÉ" if res["predicted_class"] else "faible",
            "_features": res["features"],
        })
    return pd.DataFrame(rows), None


def score_station_board(bundle, station_code, departures, journeys_override=None):
    uic_to_code, code_to_uic = ns_stations()
    my_uic = code_to_uic.get(station_code)
    known = set(bundle["stations"]["station_code"])
    names = dict(zip(bundle["stations"]["station_code"], bundle["stations"]["station_name"]))

    if journeys_override is not None:
        fetched = [(dep, journeys_override.get(str(dep.get("product", {}).get("number")))) for dep in departures]
    else:
        def fetch(dep):
            try:
                return dep, ns_journey(dep["product"]["number"], dep["plannedDateTime"])
            except (ApiError, KeyError):
                return dep, None

        with ThreadPoolExecutor(max_workers=6) as pool:
            fetched = list(pool.map(fetch, departures))

    rows, not_scored = [], 0
    for dep, stops in fetched:
        prod = dep.get("product") or {}
        base = {
            "Heure prévue": dep["plannedDateTime"][11:16],
            "Train": prod.get("number"),
            "Type": prod.get("longCategoryName"),
            "Direction": dep.get("direction"),
            "Voie": dep.get("actualTrack") or dep.get("plannedTrack"),
        }
        ordered = _ordered_stops(stops) if stops else []
        stype, company, number = _train_meta(bundle, ordered)
        idx = next((i for i, s in enumerate(ordered) if str((s.get("stop") or {}).get("uicCode")) == my_uic), None)
        n = len(ordered)
        target = (n - 1 if idx == 0 else idx) if idx is not None else None
        tstop = ordered[target] if target is not None else None
        tcode = uic_to_code.get(str(((tstop or {}).get("stop") or {}).get("uicCode")))
        arr = ((tstop or {}).get("arrivals") or [None])[0] if tstop else None
        reason = None
        if not ordered:
            reason = "parcours indisponible"
        elif None in (stype, company, number):
            reason = "type, opérateur ou numéro hors modèle"
        elif idx is None:
            reason = "gare absente du parcours"
        elif not target or not arr or not arr.get("plannedTime") or tcode not in known or not 2 <= n <= 120:
            reason = "arrêt non évaluable"
        if reason:
            not_scored += 1
            rows.append({
                **base, "Évalué à": None, "Retard actuel (min)": None,
                "Probabilité de retard": None, "Risque": "non évalué", "Remarque": reason, "_features": None,
            })
            continue
        t = _dt(arr["plannedTime"])
        s_date = _service_date(ordered, t)
        res = predict_train(bundle, stype, company, tcode, number, s_date, t.hour, t.minute, target, n)
        delay = dep.get("actualDateTime") and round((_dt(dep["actualDateTime"]) - _dt(dep["plannedDateTime"])).total_seconds() / 60)
        where = names.get(tcode, tcode)
        rows.append({
            **base,
            "Évalué à": f"{where} ({t.strftime('%H:%M')})",
            "Retard actuel (min)": delay,
            "Probabilité de retard": res["probability"],
            "Risque": "ÉLEVÉ" if res["predicted_class"] else "faible",
            "Remarque": "le train commence ici : évalué à son terminus" if idx == 0 else "",
            "_features": res["features"],
        })
    return pd.DataFrame(rows), not_scored
