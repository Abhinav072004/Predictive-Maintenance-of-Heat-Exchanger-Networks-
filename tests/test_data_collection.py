import numpy as np
import pytest

from src import config
from src.data_collection import (
    carbonate_spectrum,
    collect_reading,
    generate_dataset,
    generate_spectrum,
    water_spectrum,
)


def test_spectrum_matches_wavelength_grid():
    spec = generate_spectrum(200, 30, np.random.default_rng(0))
    assert spec.shape == config.WAVELENGTHS.shape
    assert np.all(np.isfinite(spec))


def test_carbonate_signal_is_linear_in_concentration():
    a = carbonate_spectrum(100)
    b = carbonate_spectrum(300)
    np.testing.assert_allclose(b, 3 * a)


def test_carbonate_peak_near_2335_nm():
    spec = carbonate_spectrum(500)
    assert abs(config.WAVELENGTHS[np.argmax(spec)] - 2335) <= config.WL_STEP_NM


def test_water_band_shifts_to_shorter_wavelength_when_hot():
    wl = config.WAVELENGTHS
    mask = (wl > 1800) & (wl < 2100)
    cold_peak = wl[mask][np.argmax(water_spectrum(15)[mask])]
    hot_peak = wl[mask][np.argmax(water_spectrum(60)[mask])]
    assert hot_peak < cold_peak


def test_dataset_shape_and_ranges():
    df = generate_dataset(n_samples=40, seed=1)
    assert len(df) == 40
    assert df.shape[1] == 2 + len(config.WAVELENGTHS)
    lo, hi = config.TRAINING.conc_range_mg_l
    assert df.caco3_mg_l.between(lo, hi).all()


def test_dataset_is_reproducible():
    a = generate_dataset(n_samples=10, seed=7)
    b = generate_dataset(n_samples=10, seed=7)
    assert a.equals(b)


@pytest.mark.parametrize("ci,co", [(100, 100), (250, 320)])
def test_collect_reading_keeps_ground_truth(ci, co):
    r = collect_reading(ci, co, 25, 45, 3.0, 2.7, np.random.default_rng(0))
    assert r.true_ci_mg_l == ci and r.true_co_mg_l == co
    assert r.spectrum_in.shape == r.spectrum_out.shape
