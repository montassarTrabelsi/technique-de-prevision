"""
Application Streamlit « Prochains départs » — risque de retard des vols et trains à venir, en direct.

Améliorations v4 :
- Sélecteur de version de modèle (v4 si entraîné, sinon v3) sans jamais écraser v3.
- Météo horaire exacte (Open-Meteo) et date de service corrigée après minuit (trains).
- Panneau explicatif « Pourquoi ce risque ? » (facteurs contributifs par vol ou train).
- Mode démo hors-ligne (dernier instantané sauvegardé) pour sécuriser la soutenance.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import live_data as L  # noqa: E402
from src.utils.inference import (  # noqa: E402
    ModelFileError,
    available_model_dirs,
    explain_prediction,
    load_bundle,
)

st.set_page_config(page_title="Prochains départs — risque de retard", page_icon="🛫", layout="wide")


@st.cache_resource(show_spinner="Chargement des modèles…")
def get_bundle(kind, models_dir_str):
    return load_bundle(kind, models_dir=Path(models_dir_str))


def try_bundle(kind, models_dir):
    try:
        return get_bundle(kind, str(models_dir)), None
    except ModelFileError as e:
        return None, str(e)


def style_risk(df):
    cols = [c for c in ("Risque",) if c in df.columns]
    return df.style.map(
        lambda v: "color:#b3261e;font-weight:600" if v == "ÉLEVÉ" else ("color:#6b6b6b" if v == "non évalué" else "color:#1b7f3b"),
        subset=cols,
    )


def show_table(df, hide=("_features", "_snapshot")):
    d = df.drop(columns=[c for c in hide if c in df.columns]).copy()
    cfg = {}
    if "Probabilité de retard" in d.columns:
        d["Probabilité de retard"] = d["Probabilité de retard"] * 100
        cfg["Probabilité de retard"] = st.column_config.ProgressColumn("Probabilité de retard", min_value=0, max_value=100, format="%.0f %%")
    for col in ("Retard annoncé (min)", "Retard actuel (min)", "Durée prévue (min)", "Rang"):
        if col in d.columns:
            cfg[col] = st.column_config.NumberColumn(col, format="%d")
    if "Risque relatif" in d.columns:
        cfg["Risque relatif"] = st.column_config.NumberColumn("Risque relatif", format="%.2f")
    st.dataframe(style_risk(d), column_config=cfg, hide_index=True, width="stretch")


def show_explanation_panel(kind: str, bundle: dict, df: pd.DataFrame, label_fn, key_prefix: str):
    valid_idx = [i for i, r in df.iterrows() if isinstance(r.get("_features"), dict)]
    if not valid_idx:
        return
    with st.expander("🔍 Pourquoi ce risque ? (Facteurs explicatifs)", expanded=False):
        sel = st.selectbox("Choisir un trajet à expliquer", valid_idx, format_func=label_fn, key=f"{key_prefix}_exp_sel")
        feat = df.loc[sel, "_features"]
        exp_df = explain_prediction(kind, bundle, feat, top_k=6)
        if exp_df.empty:
            st.info("Toutes les variables sont proches de la référence moyenne.")
        else:
            c_left, c_right = st.columns([1.2, 1.0])
            with c_left:
                st.bar_chart(exp_df.set_index("Facteur")["Impact (pts %)"], horizontal=True)
            with c_right:
                st.dataframe(exp_df, hide_index=True, width="stretch")
            st.caption("Impact estimé en points de probabilité par rapport à un trajet de référence moyen (positif = augmente le risque, négatif = réduit le risque).")


# ----------------------------------------------------------------------------------------------- barre latérale
MODEL_DIRS = available_model_dirs(ROOT)
with st.sidebar:
    st.header("Configuration")
    selected_ver = st.selectbox("Version des modèles", list(MODEL_DIRS.keys()), index=0)
    demo_mode = st.toggle(
        "Mode démo hors-ligne (instantané sauvegardé)",
        value=False,
        help="Recharge le dernier appel API réussi (logs/demo_snapshot.json) sans consommer de quota ni dépendre du Wi-Fi.",
    )
    st.divider()
    st.header("Sources de données")
    for label, var in (("AirLabs (vols)", "AIRLABS_API_KEY"), ("NS (trains)", "NS_API_KEY")):
        st.write(("✅ " if L.get_key(var) else "❌ ") + label + ("" if L.get_key(var) else f" — variable {var} absente"))
    st.write("✅ Open-Meteo (météo horaire, sans clé)")
    calls_box = st.empty()
    if st.button("Vider la mémoire des résultats"):
        L.clear_caches()
        for k in ("flights", "board", "journey"):
            st.session_state.pop(k, None)
        st.rerun()

ACTIVE_DIR = MODEL_DIRS[selected_ver]
FLIGHT, FLIGHT_ERR = try_bundle("flight", ACTIVE_DIR)
TRAIN, TRAIN_ERR = try_bundle("train", ACTIVE_DIR)

with st.sidebar:
    st.divider()
    st.subheader(f"Modèles actifs ({selected_ver})")
    for title, b, err in (("✈️ Vols", FLIGHT, FLIGHT_ERR), ("🚆 Trains", TRAIN, TRAIN_ERR)):
        if b is None:
            st.error(err)
        else:
            m = b["metrics"]["test"]
            st.write(f"{title} : **{b['model_name']}**, retard ≥ {b['delay_threshold_min']} min, PR-AUC {m['pr_auc']:.3f} (prévalence {m['positive_rate']:.3f})".replace(".", ","))

st.title("🛫🚆 Prochains départs : risque de retard")
st.caption("Horaires réels à venir (vols : États-Unis ; trains : Pays-Bas), météo horaire prévue, estimation du risque et facteurs explicatifs.")

tab_f, tab_t, tab_a = st.tabs(["✈️ Vols à venir", "🚆 Trains à venir", "ℹ️ À propos"])

# ----------------------------------------------------------------------------------------------- vols
with tab_f:
    if FLIGHT is None:
        st.error(FLIGHT_ERR)
    else:
        airports = sorted(FLIGHT["airports"]["airport"])
        c1, c2, c3 = st.columns(3)
        origin = c1.selectbox("Aéroport de départ", airports, index=airports.index("JFK") if "JFK" in airports else 0)
        carrier = c2.selectbox("Compagnie", ["Toutes"] + list(FLIGHT["carriers"]), index=list(["Toutes"] + list(FLIGHT["carriers"])).index("DL") if "DL" in FLIGHT["carriers"] else 0)
        dest = c3.selectbox("Destination", ["Toutes"] + [a for a in airports if a != origin])
        if st.button("Charger les vols à venir", type="primary", key="go_flights"):
            try:
                if demo_mode:
                    snap = L.load_demo_snapshot("flights")
                    if not snap:
                        raise L.ApiError("Aucun instantané vols sauvegardé. Lancez d'abord une recherche en ligne une fois.")
                    raw = snap["raw"]
                    df, skipped = L.score_flights(FLIGHT, raw, include_past=True)
                    st.info(f"Instantané démo chargé (enregistré le {snap['saved_utc']}).")
                else:
                    with st.spinner("Horaires AirLabs + météo horaire Open-Meteo + modèle…"):
                        raw = L.airlabs_departures(origin, "" if carrier == "Toutes" else carrier, "" if dest == "Toutes" else dest)
                        df, skipped = L.score_flights(FLIGHT, raw)
                        if raw:
                            L.save_demo_snapshot("flights", {"origin": origin, "carrier": carrier, "dest": dest, "raw": raw})
                st.session_state.flights = (origin, carrier, dest, len(raw), df, dict(skipped), None)
            except L.ApiError as e:
                st.session_state.flights = (origin, carrier, dest, 0, pd.DataFrame(), {}, str(e))
        res = st.session_state.get("flights")
        if res:
            o, ca, de, n_raw, df, skipped, err = res
            if err:
                st.error(err)
            elif df.empty:
                st.warning(f"Aucun vol à venir exploitable parmi les {n_raw} vols reçus. " + ("Raisons : " + ", ".join(f"{k} ({v})" for k, v in skipped.items()) if skipped else ""))
            else:
                high = int((df["Risque"] == "ÉLEVÉ").sum())
                m1, m2, m3 = st.columns(3)
                m1.metric("Vols à venir analysés", len(df))
                m2.metric("À risque élevé", high)
                m3.metric("Probabilité moyenne", f"{df['Probabilité de retard'].mean() * 100:.1f} %".replace(".", ","))
                only_high = st.checkbox("Afficher seulement les vols à risque élevé", key="only_high_f")
                view_df = df[df["Risque"] == "ÉLEVÉ"].reset_index(drop=True) if only_high else df
                show_table(view_df)
                show_explanation_panel(
                    "flight", FLIGHT, view_df,
                    lambda i: f"{view_df.loc[i, 'Vol']} ({view_df.loc[i, 'De']}→{view_df.loc[i, 'Vers']} à {view_df.loc[i, 'Départ (heure locale)']}) — {view_df.loc[i, 'Probabilité de retard']*100:.0f}%",
                    "flight",
                )
                st.caption("Météo : prévisions horaires Open-Meteo à l'heure programmée aux deux aéroports. « Retard annoncé » jamais donné au modèle.")
                if skipped:
                    with st.expander(f"Vols écartés ({sum(skipped.values())} sur {n_raw})"):
                        st.write(pd.DataFrame({"Raison": list(skipped), "Nombre": list(skipped.values())}))

# ----------------------------------------------------------------------------------------------- trains
with tab_t:
    if TRAIN is None:
        st.error(TRAIN_ERR)
    else:
        stations = TRAIN["stations"].sort_values("station_name")
        names = dict(zip(stations["station_code"], stations["station_name"]))
        codes = list(names)
        c1, c2, c3 = st.columns(3)
        station = c1.selectbox("Gare", codes, index=codes.index("ASD") if "ASD" in codes else 0, format_func=lambda c: f"{names[c]} ({c})")
        offset = c2.slider("À partir de (heures dans le futur)", 0, 12, 0)
        n_dep = c3.slider("Nombre de départs", 5, 30, 15)
        if st.button("Charger les prochains passages", type="primary", key="go_trains"):
            try:
                if demo_mode:
                    snap = L.load_demo_snapshot("trains")
                    if not snap:
                        raise L.ApiError("Aucun instantané trains sauvegardé. Lancez d'abord une recherche en ligne une fois.")
                    deps = snap["deps"]
                    board, not_scored = L.score_station_board(TRAIN, snap["station"], deps)
                    st.info(f"Instantané démo chargé (gare {snap['station']}, enregistré le {snap['saved_utc']}).")
                else:
                    with st.spinner("Horaires NS + parcours + modèle…"):
                        deps = L.ns_departures(station, offset, n_dep)
                        board, not_scored = L.score_station_board(TRAIN, station, deps)
                        if deps:
                            L.save_demo_snapshot("trains", {"station": station, "deps": deps})
                st.session_state.board = (station, deps, board, not_scored, None)
                st.session_state.pop("journey", None)
            except L.ApiError as e:
                st.session_state.board = (station, [], pd.DataFrame(), 0, str(e))
        res = st.session_state.get("board")
        if res:
            st_code, deps, board, not_scored, err = res
            if err:
                st.error(err)
            elif board.empty:
                st.warning("Aucun départ trouvé pour cette gare à cette heure.")
            else:
                scored = board[board["Risque"] != "non évalué"]
                m1, m2, m3 = st.columns(3)
                m1.metric("Trains analysés", len(scored))
                m2.metric("À risque élevé", int((scored["Risque"] == "ÉLEVÉ").sum()))
                m3.metric("Non évalués", not_scored)
                show_table(board)
                show_explanation_panel(
                    "train", TRAIN, board,
                    lambda i: f"Train {board.loc[i, 'Train']} ({board.loc[i, 'Type']}) vers {board.loc[i, 'Direction']} — {board.loc[i, 'Évalué à']}",
                    "train",
                )
                options = [i for i, r in board.iterrows() if r["Risque"] != "non évalué"] or list(board.index)
                pick = st.selectbox(
                    "Voir le risque sur le reste du parcours d'un train", options,
                    format_func=lambda i: f"{board.loc[i, 'Heure prévue']} — train {board.loc[i, 'Train']} ({board.loc[i, 'Type']}) vers {board.loc[i, 'Direction']}",
                )
                if st.button("Analyser le parcours", key="go_journey"):
                    dep = deps[pick]
                    try:
                        stops = L.ns_journey(dep["product"]["number"], dep["plannedDateTime"])
                        jdf, warn = L.score_journey(TRAIN, stops)
                        st.session_state.journey = (pick, jdf, warn, None)
                    except L.ApiError as e:
                        st.session_state.journey = (pick, pd.DataFrame(), None, str(e))
                jr = st.session_state.get("journey")
                if jr and jr[0] == pick:
                    _, jdf, warn, jerr = jr
                    if jerr:
                        st.error(jerr)
                    elif warn:
                        st.warning(warn)
                    elif jdf.empty:
                        st.info("Plus aucun arrêt à venir évaluable sur ce parcours.")
                    else:
                        show_table(jdf)

calls_box.caption(
    "Appels réseau depuis le démarrage : " + ", ".join(f"{k} {v}" for k, v in sorted(L.API_CALLS.items()))
    if L.API_CALLS else "Aucun appel réseau pour l'instant."
)

# ----------------------------------------------------------------------------------------------- à propos
with tab_a:
    st.markdown("""
### Nouveautés v4
* **Corrections clés** : heure d'arrivée réelle pour la congestion à destination (`dest_arr_hour_share`), météo **horaire** Open-Meteo au lieu de moyennes journalières, et **date de service** corrigée pour les trains après minuit.
* **Calibration saisonnière** : ajustement bayésien mensuel (`SeasonalPriorCalibrator`) pour supprimer la sur-prédiction hivernale (novembre–décembre).
* **Explicabilité en direct** : panneau « Pourquoi ce risque ? » affichant les principaux facteurs contributifs pour chaque vol ou train.
* **Sécurité soutenance** : mode démo hors-ligne basé sur le dernier instantané sauvegardé (`logs/demo_snapshot.json`, sans aucune clé API).
""")
