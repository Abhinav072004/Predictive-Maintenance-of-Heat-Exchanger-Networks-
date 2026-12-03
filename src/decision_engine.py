"""Decision-Making module - Algorithm 1 of the FFHMT 2025 paper.

Inputs (per reading)
    Ci   predicted inlet CaCO3 concentration        [mg/L]
    Co   predicted outlet CaCO3 concentration       [mg/L]
    dP   excess pressure drop vs. clean exchanger   [bar]   ("= 0" when clean)
    dT   measured cooling-water temperature rise    [degC]
    Exr  expected temperature rise of a clean unit  [degC]
    Thc  critical inlet concentration threshold     [mg/L]

Rules (evaluated in order)
    1. Ci > Thc                                   -> CRITICAL  (change cooling water)
    2. Co = Ci  and dP = 0 and dT = Exr           -> NORMAL    (no action)
    3. Co > Ci  and dP = 0 and dT = Exr           -> LOW       (pulsed / high-pressure water)
    4. otherwise (Co >> Ci, dP > 0, dT < Exr)     -> HIGH      (chemical additive + pulse)

Real sensors are never *exactly* equal, so every "=" is evaluated with a
tolerance from :class:`src.config.DecisionThresholds`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from src import config
from src.config import DecisionThresholds


class Status(str, Enum):
    NORMAL = "NORMAL"
    LOW = "LOW_CALCIFICATION"
    HIGH = "HIGH_CALCIFICATION"
    CRITICAL = "CRITICAL_ALARM"

    @property
    def severity(self) -> int:
        return {Status.NORMAL: 0, Status.LOW: 1, Status.HIGH: 2, Status.CRITICAL: 3}[self]

    @property
    def label(self) -> str:
        return {
            Status.NORMAL: "Normal operation",
            Status.LOW: "Low calcification",
            Status.HIGH: "High calcification",
            Status.CRITICAL: "Critical inlet concentration",
        }[self]


@dataclass(frozen=True)
class DecisionInput:
    ci_mg_l: float
    co_mg_l: float
    excess_dp_bar: float
    delta_t_c: float
    expected_delta_t_c: float


@dataclass
class Decision:
    status: Status
    reasons: list[str] = field(default_factory=list)
    flags: dict[str, bool] = field(default_factory=dict)

    @property
    def requires_action(self) -> bool:
        return self.status is not Status.NORMAL


def evaluate_conditions(x: DecisionInput, th: DecisionThresholds = config.THRESHOLDS) -> dict[str, bool]:
    """Turn raw readings into the boolean predicates used by Algorithm 1."""
    dc = x.co_mg_l - x.ci_mg_l
    return {
        "ci_critical": x.ci_mg_l > th.th_c_mg_l,
        "co_equals_ci": abs(dc) <= th.conc_equal_tol_mg_l,
        "co_gt_ci": dc > th.conc_equal_tol_mg_l,
        "co_much_gt_ci": dc > th.conc_high_delta_mg_l,
        "dp_zero": x.excess_dp_bar <= th.dp_zero_tol_bar,
        "dp_positive": x.excess_dp_bar > th.dp_zero_tol_bar,
        "dt_equals_exr": abs(x.delta_t_c - x.expected_delta_t_c) <= th.dt_equal_tol_c,
        "dt_below_exr": x.delta_t_c < x.expected_delta_t_c - th.dt_equal_tol_c,
    }


def decide(x: DecisionInput, th: DecisionThresholds = config.THRESHOLDS) -> Decision:
    """Apply Algorithm 1 and explain which predicates fired."""
    f = evaluate_conditions(x, th)
    thermal_hydraulic_ok = f["dp_zero"] and f["dt_equals_exr"]

    if f["ci_critical"]:
        return Decision(Status.CRITICAL, [f"Ci = {x.ci_mg_l:.0f} mg/L exceeds Th_c = {th.th_c_mg_l:.0f} mg/L"], f)

    if f["co_equals_ci"] and thermal_hydraulic_ok:
        return Decision(Status.NORMAL, ["Co ~ Ci, no excess pressure drop, dT at expected value"], f)

    if f["co_gt_ci"] and thermal_hydraulic_ok:
        return Decision(Status.LOW, [f"Co exceeds Ci by {x.co_mg_l - x.ci_mg_l:.0f} mg/L "
                                     "while dP and dT are still nominal -> early precipitation"], f)

    reasons = []
    if f["co_much_gt_ci"]:
        reasons.append(f"Co >> Ci (+{x.co_mg_l - x.ci_mg_l:.0f} mg/L)")
    if f["dp_positive"]:
        reasons.append(f"excess pressure drop {x.excess_dp_bar:.3f} bar")
    if f["dt_below_exr"]:
        reasons.append(f"dT {x.delta_t_c:.2f} degC below Ex_r {x.expected_delta_t_c:.2f} degC")
    if not reasons:
        reasons.append("readings inconsistent with clean operation (e.g. Co < Ci) - treated conservatively")
    return Decision(Status.HIGH, reasons, f)
