"""CaCO3 fouling dynamics.

Calcium carbonate has *inverse* solubility: it becomes less soluble as water
heats up. Inside the exchanger the water warms from Ti to To, so if the inlet
water is supersaturated, CaCO3 precipitates as fine particles (raising the
particulate concentration seen by the outlet NIR probe, Co > Ci) and slowly
deposits on the tube wall (fouling resistance Rf grows).

Fouling growth follows the asymptotic Kern-Seaton model

    Rf(t) = Rf_inf * (1 - exp(-t / tau))

with an asymptote proportional to the supersaturation of the water.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.simulator import OperatingPoint, simulate_state

# Saturation (particulate-free) CaCO3 level, mg/L, at 25 degC and its slope.
SAT_AT_25C_MG_L = 250.0
SAT_SLOPE_MG_L_PER_C = -3.0
PRECIPITATION_FRACTION = 0.6       # share of the supersaturation that precipitates
SPALLING_MG_L_PER_RF = 1.5e5       # flakes released per unit Rf (mg/L per m2K/W)
RF_INF_PER_MG_L = 4.0e-6           # asymptotic Rf per mg/L of supersaturation
TAU_HOURS = 240.0                  # Kern-Seaton time constant


def saturation_concentration(temp_c: float) -> float:
    """Particulate-free CaCO3 level that water can hold at ``temp_c``."""
    return max(SAT_AT_25C_MG_L + SAT_SLOPE_MG_L_PER_C * (temp_c - 25.0), 20.0)


def outlet_concentration(ci_mg_l: float, t_out_c: float, rf: float = 0.0) -> float:
    """Particulate CaCO3 at the outlet: inlet + precipitation + scale spalling."""
    supersat = max(ci_mg_l - saturation_concentration(t_out_c), 0.0)
    return ci_mg_l + PRECIPITATION_FRACTION * supersat + SPALLING_MG_L_PER_RF * max(rf, 0.0)


def asymptotic_fouling_resistance(ci_mg_l: float, t_out_c: float) -> float:
    supersat = max(ci_mg_l - saturation_concentration(t_out_c), 0.0)
    return RF_INF_PER_MG_L * supersat


def kern_seaton(t_hours: np.ndarray | float, rf_inf: float, tau: float = TAU_HOURS):
    return rf_inf * (1.0 - np.exp(-np.asarray(t_hours) / tau))


@dataclass
class FoulingScenario:
    hours: int = 720
    step_hours: int = 6
    ci_mg_l: float = 320.0
    cold_inlet_temp_c: float = 25.0
    cold_flow_kg_s: float = 6.0
    inlet_pressure_bar: float = 3.0
    ci_noise_mg_l: float = 8.0
    seed: int = config.RANDOM_SEED


def simulate_fouling_run(sc: FoulingScenario) -> pd.DataFrame:
    """Integrate fouling over time and return the plant's sensor history.

    Rf is integrated incrementally (dRf/dt = (Rf_inf - Rf) / tau) so that the
    inlet concentration can fluctuate between steps.
    """
    rng = np.random.default_rng(sc.seed)
    rf = 0.0
    rows = []
    for t in range(0, sc.hours + 1, sc.step_hours):
        ci = max(sc.ci_mg_l + rng.normal(0.0, sc.ci_noise_mg_l), 0.0)
        op = OperatingPoint(sc.cold_inlet_temp_c, sc.cold_flow_kg_s, sc.inlet_pressure_bar, rf)
        state = simulate_state(op)
        co = outlet_concentration(ci, state.t_out_c, rf)
        rows.append({"hour": t, "ci_mg_l": ci, "co_mg_l": co, "rf": rf, **state.to_dict()})

        rf_inf = asymptotic_fouling_resistance(ci, state.t_out_c)
        rf += (rf_inf - rf) * (1.0 - np.exp(-sc.step_hours / TAU_HOURS))
        rf = max(rf, 0.0)
    return pd.DataFrame(rows)
