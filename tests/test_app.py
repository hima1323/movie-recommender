"""Smoke test for the Streamlit app on the synthetic catalogue (no network)."""

import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("MOVIEREC_APP_DATASET", "synthetic")
    monkeypatch.setenv("MOVIEREC_APP_MIN_RATINGS", "1")
    path = os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py")
    return AppTest.from_file(path, default_timeout=180).run()


def _cards(at):
    return sum(m.value.count('class="mq-card"') for m in at.markdown)


def test_app_starts_with_empty_state(app):
    assert not app.exception
    assert any("mq-empty" in m.value for m in app.markdown)


def test_recommendations_for_every_model(app):
    ms = app.multiselect[0]
    for opt in ms.options[:3]:
        ms = ms.select(opt)
    app = ms.run()
    assert not app.exception
    for name in app.selectbox[0].options:
        app = app.selectbox[0].select(name).run()
        assert not app.exception, name
        assert _cards(app) >= 6, name
