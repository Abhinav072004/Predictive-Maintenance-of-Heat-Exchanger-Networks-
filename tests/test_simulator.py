import numpy as np
import pytest

from src.fouling import (
    FoulingScenario,
    kern_seaton,
    outlet_concentration,
    saturation_concentration,
    simulate_fouling_run,
)
from src.simulator import OperatingPoint, counterflow_effectiveness, simulate_state


def test_clean_exchanger_has_no_excess_dp_and_matches_expected_dt():
    s = simulate_state(OperatingPoint(fouling_resistance=0.0))
    assert s.excess_delta_p_bar == pytest.approx(0.0)
    assert s.delta_t_c == pytest.approx(s.expected_delta_t_c)
    assert s.t_out_c > s.t_in_c and s.p_out_bar < s.p_in_bar


def test_fouling_reduces_dt_and_increases_dp():
    clean = simulate_state(OperatingPoint(fouling_resistance=0.0))
    fouled = simulate_state(OperatingPoint(fouling_resistance=5e-4))
    assert fouled.delta_t_c < clean.delta_t_c
    assert fouled.delta_p_bar > clean.delta_p_bar
    assert fouled.u_w_m2k < clean.u_w_m2k


def test_energy_balance_closes():
    op = OperatingPoint(cold_flow_kg_s=6.0)
    s = simulate_state(op)
    assert s.duty_kw * 1e3 == pytest.approx(op.cold_flow_kg_s * 4180.0 * s.delta_t_c)


@pytest.mark.parametrize("cr", [0.0, 0.5, 1.0])
def test_effectiveness_bounded(cr):
    for ntu in [0.1, 1.0, 5.0]:
        assert 0.0 < counterflow_effectiveness(ntu, cr) < 1.0


def test_inverse_solubility():
    assert saturation_concentration(60) < saturation_concentration(25)


def test_no_precipitation_when_undersaturated():
    assert outlet_concentration(100, 40) == pytest.approx(100)


def test_precipitation_when_supersaturated():
    assert outlet_concentration(350, 45) > 350


def test_kern_seaton_asymptote():
    assert kern_seaton(0, 1e-3) == 0
    assert kern_seaton(1e6, 1e-3) == pytest.approx(1e-3)


def test_fouling_run_is_monotonic_for_supersaturated_water():
    df = simulate_fouling_run(FoulingScenario(hours=240, ci_noise_mg_l=0.0))
    assert np.all(np.diff(df.rf) >= 0)
    assert df.excess_delta_p_bar.iloc[-1] > 0
