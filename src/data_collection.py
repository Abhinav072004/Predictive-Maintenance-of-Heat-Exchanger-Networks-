"""Data Collection module.

Generates physically-motivated synthetic NIR absorbance spectra (780-2500 nm)
of cooling water carrying particulate calcium carbonate, together with the
temperature / pressure readings of the inlet and outlet sensors.

The spectrum model is a simplified Beer-Lambert mixture:

    A(lambda) = water(lambda, T) + c * carbonate(lambda) + scattering(lambda, c)
                + baseline drift + noise

* Water O-H bands dominate and shift slightly with temperature, which acts as
  a realistic confounder the ML model has to learn to ignore.
* Calcite (CO3^2-) bands scale linearly with concentration.
* Suspended particles add a wavelength-dependent scattering baseline.

When real sensors are available, replace :func:`generate_spectrum` with the
instrument read-out while keeping the same wavelength grid.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.config import SpectralBand


def _gaussian(wl: np.ndarray, center: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((wl - center) / width) ** 2)


def water_spectrum(temp_c: float, wl: np.ndarray = config.WAVELENGTHS) -> np.ndarray:
    """Absorbance of pure water at a given temperature."""
    shift = config.WATER_BAND_TEMP_SHIFT * (temp_c - config.REFERENCE_TEMP_C)
    # Hydrogen bonding weakens with temperature -> bands sharpen slightly.
    intensity = 1.0 - 0.002 * (temp_c - config.REFERENCE_TEMP_C)
    spec = np.zeros_like(wl)
    for band in config.WATER_BANDS:
        spec += band.strength * intensity * _gaussian(wl, band.center + shift, band.width)
    return spec


def carbonate_spectrum(conc_mg_l: float, wl: np.ndarray = config.WAVELENGTHS) -> np.ndarray:
    """Absorbance contribution of particulate CaCO3 at ``conc_mg_l``."""
    spec = np.zeros_like(wl)
    for band in config.CARBONATE_BANDS:
        spec += band.strength * _gaussian(wl, band.center, band.width)
    return spec * conc_mg_l / 1000.0


def scattering_baseline(conc_mg_l: float, wl: np.ndarray = config.WAVELENGTHS) -> np.ndarray:
    """Mie-like scattering from suspended particles (stronger at short wavelengths)."""
    return 0.02 * (conc_mg_l / 1000.0) * (1000.0 / wl) ** 1.5


def generate_spectrum(
    conc_mg_l: float,
    temp_c: float,
    rng: np.random.Generator | None = None,
    noise_std: float = config.SPECTRAL_NOISE_STD,
    wl: np.ndarray = config.WAVELENGTHS,
) -> np.ndarray:
    """Simulate one NIR absorbance spectrum measured by an in-line probe."""
    rng = rng if rng is not None else np.random.default_rng()
    spec = water_spectrum(temp_c, wl) + carbonate_spectrum(conc_mg_l, wl)
    spec += scattering_baseline(conc_mg_l, wl)

    # Instrument effects: additive offset, linear baseline drift and gain change.
    offset = rng.normal(0.0, 0.01)
    slope = rng.normal(0.0, 0.005) * (wl - wl.mean()) / (wl.max() - wl.min())
    gain = rng.normal(1.0, 0.01)
    spec = gain * spec + offset + slope
    return spec + rng.normal(0.0, noise_std, size=wl.shape)


def spectral_band_info() -> dict[str, tuple[SpectralBand, ...]]:
    """Return the band definitions (handy for plotting annotations)."""
    return {"water": config.WATER_BANDS, "carbonate": config.CARBONATE_BANDS}


def spectral_column_names(wl: np.ndarray = config.WAVELENGTHS) -> list[str]:
    return [f"nm_{int(w)}" for w in wl]


def generate_dataset(
    n_samples: int = config.TRAINING.n_samples,
    conc_range: tuple[float, float] = config.TRAINING.conc_range_mg_l,
    temp_range: tuple[float, float] = config.TRAINING.temp_range_c,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Build a labelled calibration set: spectrum + temperature -> CaCO3 (mg/L).

    Columns: ``caco3_mg_l`` (target), ``temp_c`` and one column per wavelength.
    """
    rng = np.random.default_rng(seed)
    conc = rng.uniform(*conc_range, size=n_samples)
    temps = rng.uniform(*temp_range, size=n_samples)
    spectra = np.vstack([generate_spectrum(c, t, rng) for c, t in zip(conc, temps)])

    df = pd.DataFrame(spectra, columns=spectral_column_names())
    df.insert(0, "temp_c", temps)
    df.insert(0, "caco3_mg_l", conc)
    return df


@dataclass
class SensorReading:
    """One synchronized snapshot from the inlet and outlet probes."""

    t_in_c: float
    t_out_c: float
    p_in_bar: float
    p_out_bar: float
    spectrum_in: np.ndarray
    spectrum_out: np.ndarray
    true_ci_mg_l: float | None = None  # known only in simulation
    true_co_mg_l: float | None = None


def collect_reading(
    ci_mg_l: float,
    co_mg_l: float,
    t_in_c: float,
    t_out_c: float,
    p_in_bar: float,
    p_out_bar: float,
    rng: np.random.Generator | None = None,
) -> SensorReading:
    """Simulate a synchronized read-out of all inlet/outlet sensors."""
    rng = rng if rng is not None else np.random.default_rng()
    return SensorReading(
        t_in_c=t_in_c,
        t_out_c=t_out_c,
        p_in_bar=p_in_bar,
        p_out_bar=p_out_bar,
        spectrum_in=generate_spectrum(ci_mg_l, t_in_c, rng),
        spectrum_out=generate_spectrum(co_mg_l, t_out_c, rng),
        true_ci_mg_l=ci_mg_l,
        true_co_mg_l=co_mg_l,
    )
