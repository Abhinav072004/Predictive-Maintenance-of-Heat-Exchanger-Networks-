import numpy as np
import pytest

from src.data_collection import generate_dataset
from src.decision_engine import Status
from src.feedback import FeedbackLogger
from src.fouling import FoulingScenario, simulate_fouling_run
from src.ml_engine import CaCO3Predictor, train_models
from src.pipeline import MonitoringPipeline
from src.simulator import OperatingPoint


@pytest.fixture(scope="module")
def predictor():
    res = train_models(generate_dataset(n_samples=500, seed=5), model_names=("pls",), cv_folds=2)
    return CaCO3Predictor(res.pipeline, "pls")


@pytest.mark.parametrize(
    "ci,rf,expected",
    [
        (120, 0.0, Status.NORMAL),
        (300, 0.0, Status.LOW),
        (300, 5e-4, Status.HIGH),
        (480, 0.0, Status.CRITICAL),
    ],
)
def test_end_to_end_states(predictor, ci, rf, expected):
    pipe = MonitoringPipeline(predictor)
    res = pipe.run_from_operating_point(ci, OperatingPoint(fouling_resistance=rf),
                                        np.random.default_rng(0), log=False)
    assert res.decision.status is expected


def test_cycle_is_logged(tmp_path, predictor):
    logger = FeedbackLogger(tmp_path / "log.csv")
    pipe = MonitoringPipeline(predictor, logger)
    for _ in range(3):
        pipe.run_from_operating_point(150, OperatingPoint(), np.random.default_rng(1))
    log = logger.read()
    assert len(log) == 3
    assert set(log.status) == {"NORMAL"}
    assert logger.prediction_error_summary()["n"] == 3
    logger.clear()
    assert logger.read().empty


def test_history_replay_escalates(predictor):
    hist = simulate_fouling_run(FoulingScenario(hours=480, ci_noise_mg_l=0.0))
    out = MonitoringPipeline(predictor).run_history(hist)
    assert out.status.iloc[0] in {Status.NORMAL.value, Status.LOW.value}
    assert out.status.iloc[-1] == Status.HIGH.value
