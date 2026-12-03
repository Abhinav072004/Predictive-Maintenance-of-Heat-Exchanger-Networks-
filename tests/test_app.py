"""Headless smoke test of the Streamlit dashboard (runs the real app script)."""
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import config  # noqa: E402
from src.data_collection import generate_dataset  # noqa: E402
from src.ml_engine import save_model, train_models  # noqa: E402

APP = str(config.ROOT_DIR / "app.py")


@pytest.fixture(scope="module", autouse=True)
def trained_model():
    """Make sure a model exists so the app does not run the full first-launch training."""
    if not config.MODEL_PATH.exists():
        save_model(train_models(generate_dataset(n_samples=800), cv_folds=2))


def banner(at: AppTest) -> str:
    texts = [b.value for b in list(at.success) + list(at.warning) + list(at.error)]
    return texts[0] if texts else ""


def test_app_renders_all_tabs_without_exceptions():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 4
    assert "NORMAL" in banner(at)


@pytest.mark.parametrize(
    "ci,rf,expected",
    [(300.0, 0.0, "LOW CALCIFICATION"), (300.0, 5.0, "HIGH CALCIFICATION"), (500.0, 0.0, "CRITICAL")],
)
def test_sidebar_drives_algorithm_1(ci, rf, expected):
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.sidebar.slider[3].set_value(ci)
    at.sidebar.slider[4].set_value(rf)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert expected in banner(at)


def test_manual_override_mode():
    at = AppTest.from_file(APP, default_timeout=300).run()
    at.sidebar.radio[0].set_value("Manual sensor override").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Outlet pressure" in s.label for s in at.sidebar.slider)
