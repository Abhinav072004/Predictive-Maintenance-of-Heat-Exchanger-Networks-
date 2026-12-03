"""Data Analysis module (ML engine).

Trains regressors that map an NIR spectrum (+ probe temperature) to the
particulate CaCO3 concentration in mg/L, compares them, and persists the best
one as a single scikit-learn ``Pipeline`` (preprocessing + model).

Candidate models
----------------
* ``pls``            - Partial Least Squares, the classical chemometrics baseline
* ``random_forest``  - bagged decision trees on PCA scores
* ``xgboost``        - gradient-boosted trees on PCA scores (falls back to
                       scikit-learn's HistGradientBoosting if xgboost is absent)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.preprocessing import SpectralPreprocessor

try:  # optional dependency
    from xgboost import XGBRegressor

    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - depends on environment
    HAS_XGBOOST = False

TARGET = "caco3_mg_l"
AUX_FEATURES = ["temp_c"]


# --------------------------------------------------------------------------- #
# Model factory
# --------------------------------------------------------------------------- #

def _boosted_regressor(seed: int):
    if HAS_XGBOOST:
        return XGBRegressor(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, random_state=seed, n_jobs=-1,
        )
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=seed)


def build_pipeline(name: str, seed: int = config.RANDOM_SEED) -> Pipeline:
    """Return an unfitted preprocessing + regression pipeline."""
    # SNV is deliberately off: it divides each spectrum by its own std, which is
    # dominated by the temperature-dependent water bands. That couples probe
    # temperature into the carbonate signal and caused a +/-10 mg/L bias between
    # the cold inlet and the hot outlet probe. SG derivative alone is unbiased.
    prep = ("prep", SpectralPreprocessor(n_aux=len(AUX_FEATURES), use_snv=False))
    if name == "pls":
        return Pipeline([prep, ("scale", StandardScaler()), ("model", PLSRegression(n_components=12))])
    if name == "random_forest":
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    elif name == "xgboost":
        model = _boosted_regressor(seed)
    else:
        raise ValueError(f"Unknown model '{name}'")
    # Trees struggle with 400+ collinear wavelengths -> compress with PCA first.
    return Pipeline([prep, ("scale", StandardScaler()), ("pca", PCA(n_components=20, random_state=seed)),
                     ("model", model)])


def split_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    spectral = [c for c in df.columns if c.startswith("nm_")]
    X = df[AUX_FEATURES + spectral].to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    return X, y


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

@dataclass
class ModelReport:
    name: str
    r2: float
    rmse: float
    mae: float
    rpd: float          # ratio of performance to deviation (chemometrics)
    cv_rmse_mean: float
    cv_rmse_std: float
    fit_seconds: float

    def as_row(self) -> dict:
        return asdict(self)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.ravel(y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rpd": float(np.std(y_true) / rmse) if rmse > 0 else float("inf"),
    }


def evaluate_model(name: str, X_train, y_train, X_test, y_test,
                   cv_folds: int = config.TRAINING.cv_folds) -> tuple[Pipeline, ModelReport]:
    pipe = build_pipeline(name)
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_SEED)
    cv_scores = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")

    start = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - start

    m = regression_metrics(y_test, pipe.predict(X_test))
    report = ModelReport(name, m["r2"], m["rmse"], m["mae"], m["rpd"],
                         float(cv_scores.mean()), float(cv_scores.std()), fit_s)
    return pipe, report


# --------------------------------------------------------------------------- #
# Training entry point
# --------------------------------------------------------------------------- #

@dataclass
class TrainingResult:
    best_name: str
    reports: list[ModelReport]
    pipeline: Pipeline
    y_test: np.ndarray
    y_pred: np.ndarray

    def leaderboard(self) -> pd.DataFrame:
        return pd.DataFrame([r.as_row() for r in self.reports]).sort_values("rmse").reset_index(drop=True)


def train_models(df: pd.DataFrame, model_names=config.TRAINING.models,
                 test_size: float = config.TRAINING.test_size,
                 cv_folds: int = config.TRAINING.cv_folds) -> TrainingResult:
    """Train every candidate, pick the lowest test RMSE."""
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=config.RANDOM_SEED)

    fitted, reports = {}, []
    for name in model_names:
        pipe, rep = evaluate_model(name, X_tr, y_tr, X_te, y_te, cv_folds)
        fitted[name] = pipe
        reports.append(rep)

    best = min(reports, key=lambda r: r.rmse)
    best_pipe = fitted[best.name]
    return TrainingResult(best.name, reports, best_pipe, y_te, np.ravel(best_pipe.predict(X_te)))


def save_model(result: TrainingResult, model_path: Path = config.MODEL_PATH,
               metrics_path: Path = config.METRICS_PATH) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": result.pipeline, "name": result.best_name,
                 "wavelengths": config.WAVELENGTHS}, model_path)
    metrics_path.write_text(json.dumps({
        "best_model": result.best_name,
        "xgboost_available": HAS_XGBOOST,
        "leaderboard": result.leaderboard().to_dict(orient="records"),
    }, indent=2))


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #

class CaCO3Predictor:
    """Thin inference wrapper around the persisted pipeline."""

    def __init__(self, pipeline: Pipeline, name: str = "model"):
        self.pipeline = pipeline
        self.name = name

    @classmethod
    def load(cls, path: Path = config.MODEL_PATH) -> "CaCO3Predictor":
        bundle = joblib.load(path)
        return cls(bundle["pipeline"], bundle.get("name", "model"))

    def predict(self, spectrum: np.ndarray, temp_c: float) -> float:
        x = np.concatenate([[temp_c], np.asarray(spectrum, dtype=float)])[None, :]
        return float(max(np.ravel(self.pipeline.predict(x))[0], 0.0))

    def predict_batch(self, spectra: np.ndarray, temps: np.ndarray) -> np.ndarray:
        X = np.hstack([np.asarray(temps, dtype=float)[:, None], np.asarray(spectra, dtype=float)])
        return np.clip(np.ravel(self.pipeline.predict(X)), 0.0, None)


def load_or_train(path: Path = config.MODEL_PATH, n_samples: int = config.TRAINING.n_samples) -> CaCO3Predictor:
    """Load a saved model, or generate data and train one on first launch.

    A pickle produced by a different scikit-learn version may fail to load;
    in that case the model is simply retrained.
    """
    if path.exists():
        try:
            return CaCO3Predictor.load(path)
        except Exception as exc:  # noqa: BLE001 - any unpickling problem -> retrain
            print(f"Could not load {path} ({exc!r}); retraining.")
    from src.data_collection import generate_dataset

    result = train_models(generate_dataset(n_samples))
    save_model(result, path, path.parent / config.METRICS_PATH.name)
    return CaCO3Predictor(result.pipeline, result.best_name)
