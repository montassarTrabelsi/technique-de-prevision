"""Streamlit application: headless execution with streamlit.testing (real script, real models, real button callbacks)."""
from datetime import date, time
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture()
def app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_app_starts_without_exception_and_shows_tabs(app):
    assert [t.label for t in app.tabs][:3] == ["✈️ Vol", "🚆 Train", "ℹ️ À propos"]
    assert app.title[0].value.endswith("Prévision du risque de retard")


def test_flight_example_then_prediction_gives_real_model_output(app):
    app.button(key="f_example").click().run()
    assert not app.exception
    app.button(key="f_predict").click().run()
    assert not app.exception, [e.value for e in app.exception]
    p = app.session_state["f_result"]
    assert p is not None and 0 <= p["probability"] <= 1 and p["category"] == "Vol"
    assert any("Probabilité de retard" == m.label for m in app.metric)
    shown = [m.value for m in app.metric if m.label == "Probabilité de retard"][0]
    assert shown.endswith("%")


def test_flight_weather_is_optional_and_temperature_only(app):
    assert app.number_input(key="f_o_temp").value is None
    assert not {field.key for field in app.number_input} & {"f_o_prcp", "f_d_prcp", "f_o_wspd", "f_d_wspd"}
    app.button(key="f_predict").click().run()
    first = app.session_state["f_result"]
    assert not app.exception
    assert 0 <= first["probability"] <= 1
    app.number_input(key="f_o_temp").set_value(15.0)
    app.button(key="f_predict").click().run()
    assert not app.exception
    assert app.session_state["f_result"]["features"]["o_temp"] == 15.0


def test_train_example_then_prediction(app):
    app.button(key="t_example").click().run()
    app.button(key="t_predict").click().run()
    assert not app.exception, [e.value for e in app.exception]
    r = app.session_state["t_result"]
    assert r is not None and r["category"] == "Train" and r["label"] in ("Risque ÉLEVÉ de retard", "Risque FAIBLE de retard")


def test_invalid_flight_input_shows_error_and_app_stays_usable(app):
    app.session_state["f_dest"] = app.session_state["f_origin"]
    app.button(key="f_predict").click().run()
    assert not app.exception
    assert any("Saisie invalide" in e.value for e in app.error)
    app.session_state["f_dest"] = [a for a in ("LAX", "ORD", "ATL") if a != app.session_state["f_origin"]][0]
    app.button(key="f_predict").click().run()
    assert app.session_state["f_result"] is not None and not app.session_state["f_error"]


def test_invalid_train_input_shows_error(app):
    app.session_state["t_nstops"] = 10
    app.session_state["t_stop"] = 20
    app.button(key="t_predict").click().run()
    assert not app.exception
    assert any("Saisie invalide" in e.value for e in app.error)


def test_train_after_midnight_uses_service_date(app):
    app.date_input(key="t_date").set_value(date(2024, 3, 31))
    app.time_input(key="t_time").set_value(time(0, 15))
    app.button(key="t_predict").click().run()
    assert not app.exception
    assert app.date_input(key="t_date").label == "Date du service"
    features = app.session_state["t_result"]["features"]
    assert features["month"] == 3
    assert features["weekday"] == 6
    assert features["sched_time_h"] == 0.25


def test_repeated_predictions_without_restart(app):
    probs = []
    for _ in range(3):
        app.button(key="f_predict").click().run()
        probs.append(app.session_state["f_result"]["probability"])
    assert max(probs) - min(probs) < 1e-12
