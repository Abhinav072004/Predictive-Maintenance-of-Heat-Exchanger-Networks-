import pytest

from src.config import THRESHOLDS
from src.control import COMMANDS, command_for, scale_chemical_dose
from src.decision_engine import DecisionInput, Status, decide


def make(ci=150.0, co=150.0, dp=0.0, dt=20.0, exr=20.0):
    return DecisionInput(ci, co, dp, dt, exr)


def test_normal_operation():
    assert decide(make()).status is Status.NORMAL


def test_small_noise_still_normal():
    d = decide(make(co=150 + THRESHOLDS.conc_equal_tol_mg_l * 0.5, dp=0.01, dt=19.8))
    assert d.status is Status.NORMAL


def test_low_calcification_when_only_concentration_rises():
    assert decide(make(co=200)).status is Status.LOW


def test_high_calcification_on_pressure_and_thermal_degradation():
    d = decide(make(co=260, dp=0.2, dt=18.0))
    assert d.status is Status.HIGH
    assert d.flags["co_much_gt_ci"] and d.flags["dp_positive"] and d.flags["dt_below_exr"]


@pytest.mark.parametrize("kwargs", [{"dp": 0.2}, {"dt": 18.0}])
def test_hydraulic_or_thermal_alone_escalates_to_high(kwargs):
    assert decide(make(**kwargs)).status is Status.HIGH


def test_critical_overrides_everything():
    d = decide(make(ci=THRESHOLDS.th_c_mg_l + 1, co=THRESHOLDS.th_c_mg_l + 1))
    assert d.status is Status.CRITICAL
    assert command_for(d).switch_water_source


def test_co_below_ci_is_treated_conservatively():
    assert decide(make(co=100)).status is Status.HIGH


def test_every_status_has_a_command():
    assert set(COMMANDS) == set(Status)


def test_severity_ordering():
    order = [Status.NORMAL, Status.LOW, Status.HIGH, Status.CRITICAL]
    assert [s.severity for s in order] == sorted(s.severity for s in order)


def test_chemical_dose_scales_and_is_capped():
    base = COMMANDS[Status.HIGH]
    assert scale_chemical_dose(base, 30).chemical_dose_mg_l == base.chemical_dose_mg_l
    assert scale_chemical_dose(base, 120).chemical_dose_mg_l == pytest.approx(10.0)
    assert scale_chemical_dose(base, 10_000).chemical_dose_mg_l == 15.0
    assert scale_chemical_dose(COMMANDS[Status.LOW], 500).chemical_dose_mg_l == 0.0
