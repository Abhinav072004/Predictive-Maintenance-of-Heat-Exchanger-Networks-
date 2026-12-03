import numpy as np
import pytest

from src.data_collection import generate_dataset, generate_spectrum
from src.ml_engine import CaCO3Predictor, build_pipeline, regression_metrics, save_model, train_models
from src.preprocessing import SNV, SavitzkyGolay


@pytest.fixture(scope="module")
def small_result():
    return train_models(generate_dataset(n_samples=300, seed=3), model_names=("pls", "random_forest"),
                        cv_folds=2)


def test_snv_rows_have_zero_mean_unit_std():
    X = np.random.default_rng(0).normal(5, 2, size=(4, 50))
    Z = SNV().transform(X)
    np.testing.assert_allclose(Z.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=1), 1, atol=1e-12)


def test_first_derivative_removes_constant_offset():
    X = np.ones((2, 40)) * 3.0
    np.testing.assert_allclose(SavitzkyGolay(deriv=1).transform(X), 0, atol=1e-12)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_pipeline("svm")


def test_metrics_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0])
    m = regression_metrics(y, y)
    assert m["r2"] == 1.0 and m["rmse"] == 0.0


def test_pls_learns_concentration(small_result):
    board = small_result.leaderboard()
    pls = board[board.name == "pls"].iloc[0]
    assert pls.r2 > 0.98
    assert pls.rmse < 30


def test_predictor_roundtrip(tmp_path, small_result):
    model_path = tmp_path / "m.pkl"
    save_model(small_result, model_path, tmp_path / "metrics.json")
    pred = CaCO3Predictor.load(model_path)
    rng = np.random.default_rng(11)
    low = pred.predict(generate_spectrum(100, 30, rng), 30)
    high = pred.predict(generate_spectrum(600, 30, rng), 30)
    assert low < high
    assert abs(high - 600) < 60
