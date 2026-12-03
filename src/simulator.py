"""Thermal-hydraulic digital twin of a shell-and-tube heat exchanger.

Cooling water flows through the tubes and removes heat from a hot process
fluid on the shell side. CaCO3 scale on the tube wall adds a fouling
resistance ``Rf`` which

* lowers the overall heat-transfer coefficient ``U`` -> smaller water dT,
* narrows the tube bore -> larger tube-side pressure drop.

The model uses the effectiveness-NTU method (counter-flow) for heat transfer
and Darcy-Weisbach with the Blasius friction factor for pressure drop.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src import config
from src.config import ExchangerDesign


@dataclass
class OperatingPoint:
    cold_inlet_temp_c: float = 25.0
    cold_flow_kg_s: float = 6.0
    inlet_pressure_bar: float = 3.0
    fouling_resistance: float = 0.0  # m^2.K/W


@dataclass
class ExchangerState:
    """Sensor-level view of the exchanger (what the plant instruments see)."""

    t_in_c: float
    t_out_c: float
    p_in_bar: float
    p_out_bar: float
    delta_t_c: float          # measured water temperature rise (To - Ti)
    expected_delta_t_c: float  # Ex_r: rise a clean exchanger would give
    delta_p_bar: float        # measured pressure drop (Pi - Po)
    clean_delta_p_bar: float  # pressure drop of a clean exchanger
    excess_delta_p_bar: float  # dP used by Algorithm 1 (0 when clean)
    u_w_m2k: float
    duty_kw: float
    deposit_thickness_mm: float

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Heat transfer
# --------------------------------------------------------------------------- #

def overall_u(rf: float, design: ExchangerDesign = config.DESIGN) -> float:
    """Overall U with a fouling resistance added in series."""
    return 1.0 / (1.0 / design.u_clean_w_m2k + max(rf, 0.0))


def counterflow_effectiveness(ntu: float, cr: float) -> float:
    if abs(1.0 - cr) < 1e-9:
        return ntu / (1.0 + ntu)
    e = np.exp(-ntu * (1.0 - cr))
    return float((1.0 - e) / (1.0 - cr * e))


def heat_duty_w(
    u: float,
    cold_inlet_temp_c: float,
    cold_flow_kg_s: float,
    design: ExchangerDesign = config.DESIGN,
) -> float:
    c_hot = design.hot_flow_kg_s * design.hot_cp_j_kgk
    c_cold = cold_flow_kg_s * design.cold_cp_j_kgk
    c_min, c_max = min(c_hot, c_cold), max(c_hot, c_cold)
    ntu = u * design.area_m2 / c_min
    eff = counterflow_effectiveness(ntu, c_min / c_max)
    return eff * c_min * (design.hot_inlet_temp_c - cold_inlet_temp_c)


# --------------------------------------------------------------------------- #
# Hydraulics
# --------------------------------------------------------------------------- #

def deposit_thickness_m(rf: float, design: ExchangerDesign = config.DESIGN) -> float:
    """Scale thickness from fouling resistance: Rf = delta / k_deposit."""
    return max(rf, 0.0) * design.deposit_conductivity_w_mk


def tube_pressure_drop_bar(
    cold_flow_kg_s: float,
    rf: float = 0.0,
    design: ExchangerDesign = config.DESIGN,
) -> float:
    """Tube-side pressure drop (friction + per-pass return losses)."""
    d = design.tube_inner_diameter_m - 2.0 * deposit_thickness_m(rf, design)
    d = max(d, 0.3 * design.tube_inner_diameter_m)  # never fully blocked
    tubes_per_pass = design.n_tubes / design.n_passes
    flow_area = tubes_per_pass * np.pi * d**2 / 4.0
    velocity = cold_flow_kg_s / (design.water_density_kg_m3 * flow_area)
    reynolds = design.water_density_kg_m3 * velocity * d / design.water_viscosity_pa_s
    friction = 0.316 * reynolds**-0.25 if reynolds > 2300 else 64.0 / max(reynolds, 1.0)
    # Rough scale surfaces raise friction beyond the smooth-tube value.
    roughness_factor = 1.0 + 8.0 * deposit_thickness_m(rf, design) / design.tube_inner_diameter_m
    dyn = 0.5 * design.water_density_kg_m3 * velocity**2
    length = design.tube_length_m * design.n_passes
    dp_pa = friction * roughness_factor * (length / d) * dyn + 4.0 * design.n_passes * dyn
    return dp_pa / 1e5


# --------------------------------------------------------------------------- #
# Full sensor-level simulation
# --------------------------------------------------------------------------- #

def simulate_state(op: OperatingPoint, design: ExchangerDesign = config.DESIGN) -> ExchangerState:
    """Compute inlet/outlet temperatures and pressures for an operating point."""
    c_cold = op.cold_flow_kg_s * design.cold_cp_j_kgk
    u_fouled = overall_u(op.fouling_resistance, design)
    q = heat_duty_w(u_fouled, op.cold_inlet_temp_c, op.cold_flow_kg_s, design)
    q_clean = heat_duty_w(design.u_clean_w_m2k, op.cold_inlet_temp_c, op.cold_flow_kg_s, design)

    dp = tube_pressure_drop_bar(op.cold_flow_kg_s, op.fouling_resistance, design)
    dp_clean = tube_pressure_drop_bar(op.cold_flow_kg_s, 0.0, design)

    return ExchangerState(
        t_in_c=op.cold_inlet_temp_c,
        t_out_c=op.cold_inlet_temp_c + q / c_cold,
        p_in_bar=op.inlet_pressure_bar,
        p_out_bar=op.inlet_pressure_bar - dp,
        delta_t_c=q / c_cold,
        expected_delta_t_c=q_clean / c_cold,
        delta_p_bar=dp,
        clean_delta_p_bar=dp_clean,
        excess_delta_p_bar=dp - dp_clean,
        u_w_m2k=u_fouled,
        duty_kw=q / 1e3,
        deposit_thickness_mm=deposit_thickness_m(op.fouling_resistance, design) * 1e3,
    )
