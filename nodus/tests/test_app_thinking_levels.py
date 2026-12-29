from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from nodus.app import THINKING_LEVEL_LABELS, thinking_level_options
from nodus.settings import AVAILABLE_MODELS

APP = Path(__file__).parent.parent / "src/nodus/main.py"

THINKING_LABEL = "Thinking level"
MODEL_LABEL = "Model"


def sidebar_widget(widgets, label):
    return next(w for w in widgets if w.label == label)


@pytest.fixture
def at(monkeypatch):
    # Pinned through the environment so a developer's .env cannot change the starting point.
    monkeypatch.setenv("GEMINI_MODEL", "gemini-helium")
    monkeypatch.setenv("THINKING_LEVEL", "default")
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    assert not app.exception
    return app


def test_every_level_has_a_label():
    assert list(THINKING_LEVEL_LABELS) == [
        "default", "minimal", "low", "medium", "high", "xhigh",
    ]


@pytest.mark.parametrize(
    ("model", "has_minimal", "has_xhigh"),
    [
        ("gemini-3.5-flash-lite", True, False),
        ("gemini-helium", True, True),
        ("gemini-4-neon", False, True),
        ("gemini-4-carbon", False, False),
    ],
)
def test_options_follow_model_capabilities(model, has_minimal, has_xhigh):
    assert model in AVAILABLE_MODELS
    levels = list(thinking_level_options(model).values())
    assert levels[0] == "default"
    assert ("minimal" in levels) is has_minimal
    assert ("xhigh" in levels) is has_xhigh


def test_helium_offers_every_level(at):
    thinking = sidebar_widget(at.sidebar.selectbox, THINKING_LABEL)
    assert thinking.options == [
        "Model default", "Minimal", "Low", "Medium", "High", "Extra high",
    ]


def test_carbon_hides_minimal_and_xhigh(at):
    sidebar_widget(at.sidebar.selectbox, MODEL_LABEL).set_value("gemini-4-carbon").run()
    thinking = sidebar_widget(at.sidebar.selectbox, THINKING_LABEL)
    assert thinking.options == ["Model default", "Low", "Medium", "High"]
    assert not at.exception


def test_neon_offers_xhigh_but_not_minimal(at):
    sidebar_widget(at.sidebar.selectbox, MODEL_LABEL).set_value("gemini-4-neon").run()
    thinking = sidebar_widget(at.sidebar.selectbox, THINKING_LABEL)
    assert thinking.options == ["Model default", "Low", "Medium", "High", "Extra high"]


def test_choosing_xhigh_updates_settings(at):
    sidebar_widget(at.sidebar.selectbox, THINKING_LABEL).set_value("Extra high").run()
    assert at.session_state["settings"].thinking_level == "xhigh"


def test_unsupported_level_resets_to_default_when_model_changes(at):
    sidebar_widget(at.sidebar.selectbox, THINKING_LABEL).set_value("Extra high").run()
    sidebar_widget(at.sidebar.selectbox, MODEL_LABEL).set_value("gemini-4-carbon").run()

    assert at.session_state["settings"].thinking_level == "default"
    assert sidebar_widget(at.sidebar.selectbox, THINKING_LABEL).value == "Model default"
    captions = [c.value for c in at.sidebar.caption]
    assert any("Extra high" in c and "gemini-4-carbon" in c for c in captions)


def test_supported_level_is_kept_when_model_changes(at):
    sidebar_widget(at.sidebar.selectbox, THINKING_LABEL).set_value("Low").run()
    sidebar_widget(at.sidebar.selectbox, MODEL_LABEL).set_value("gemini-4-carbon").run()
    assert at.session_state["settings"].thinking_level == "low"
    assert sidebar_widget(at.sidebar.selectbox, THINKING_LABEL).value == "Low"
