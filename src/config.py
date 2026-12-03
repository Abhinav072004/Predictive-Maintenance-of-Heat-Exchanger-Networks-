"""Central configuration for the heat-exchanger digital twin.

All physical constants, spectral settings and decision thresholds live here so
that the data generator, the ML engine, the decision engine and the dashboard
always agree on the same numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "caco3_model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATASET_PATH = DATA_DIR / "synthetic_nir_dataset.csv"
FEEDBACK_LOG_PATH = DATA_DIR / "feedback_log.csv"

RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# NIR spectrometer
# --------------------------------------------------------------------------- #
WL_MIN_NM = 780
WL_MAX_NM = 2500
WL_STEP_NM = 4
WAVELENGTHS = np.arange(WL_MIN_NM, WL_MAX_NM + 1, WL_STEP_NM, dtype=float)


@dataclass(frozen=True)
class SpectralBand:
    """A Gaussian absorption band: centre (nm), width (nm) and strength."""

    center: float
    width: float
    strength: float


# Water O-H overtone / combination bands (dominant NIR signal of cooling water).
WATER_BANDS: tuple[SpectralBand, ...] = (
    SpectralBand(970, 35, 0.05),
    SpectralBand(1190, 45, 0.08),
    SpectralBand(1450, 60, 0.45),
    SpectralBand(1940, 70, 0.80),
)

# Carbonate (CO3^2-) combination / overtone bands of calcite.
# Strength is absorbance per 1000 mg/L of particulate CaCO3.
CARBONATE_BANDS: tuple[SpectralBand, ...] = (
    SpectralBand(1875, 25, 0.030),
    SpectralBand(1995, 25, 0.040),
    SpectralBand(2155, 30, 0.060),
    SpectralBand(2335, 35, 0.180),
    SpectralBand(2490, 30, 0.120),
)

# Water bands shift to shorter wavelengths when temperature rises (nm / degC).
WATER_BAND_TEMP_SHIFT = -0.3
REFERENCE_TEMP_C = 25.0
SPECTRAL_NOISE_STD = 0.002

# --------------------------------------------------------------------------- #
# Heat exchanger (shell-and-tube, cooling water on the tube side)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ExchangerDesign:
    area_m2: float = 25.0                 # heat-transfer area
    u_clean_w_m2k: float = 850.0          # clean overall heat-transfer coefficient
    tube_inner_diameter_m: float = 0.019  # clean tube ID
    tube_length_m: float = 4.0
    n_tubes: int = 80
    n_passes: int = 4
    hot_flow_kg_s: float = 4.0            # process fluid (shell side)
    hot_cp_j_kgk: float = 2500.0
    hot_inlet_temp_c: float = 90.0
    cold_cp_j_kgk: float = 4180.0         # cooling water
    water_density_kg_m3: float = 995.0
    water_viscosity_pa_s: float = 0.0008
    deposit_conductivity_w_mk: float = 2.2  # calcite scale thermal conductivity


DESIGN = ExchangerDesign()

# --------------------------------------------------------------------------- #
# Algorithm 1 decision thresholds
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DecisionThresholds:
    th_c_mg_l: float = 400.0          # critical inlet CaCO3 concentration (Th_c)
    conc_equal_tol_mg_l: float = 20.0  # |Co - Ci| below this counts as "Co = Ci" (~2.7 sigma of model noise)
    conc_high_delta_mg_l: float = 60.0  # Co - Ci above this counts as "Co >> Ci"
    dp_zero_tol_bar: float = 0.05      # excess pressure drop treated as "0"
    dt_equal_tol_c: float = 0.5        # |dT - Ex_r| below this counts as "dT = Ex_r"


THRESHOLDS = DecisionThresholds()


@dataclass
class TrainingConfig:
    n_samples: int = 3000
    test_size: float = 0.2
    cv_folds: int = 5
    conc_range_mg_l: tuple[float, float] = (0.0, 800.0)
    temp_range_c: tuple[float, float] = (15.0, 60.0)
    models: tuple[str, ...] = field(default=("pls", "random_forest", "xgboost"))


TRAINING = TrainingConfig()
