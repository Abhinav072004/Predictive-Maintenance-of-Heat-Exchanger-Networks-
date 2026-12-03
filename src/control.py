"""System Optimization module - turns a decision into dynamic control orders.

In the plant these commands would be written to a PLC / DCS (e.g. over
OPC-UA or Modbus). Here they are returned as plain data so the dashboard and
the feedback logger can display and store them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from src.decision_engine import Decision, Status


@dataclass(frozen=True)
class ControlCommand:
    action: str
    description: str
    flow_multiplier: float        # cooling-water flow setpoint relative to nominal
    pulse_mode: bool              # pulsed / high-pressure water injection
    chemical_dose_mg_l: float     # antiscalant / acid additive dose
    alarm: bool
    switch_water_source: bool

    def to_dict(self) -> dict:
        return asdict(self)


COMMANDS: dict[Status, ControlCommand] = {
    Status.NORMAL: ControlCommand(
        action="NO_ACTION",
        description="Normal operation - keep current setpoints.",
        flow_multiplier=1.0, pulse_mode=False, chemical_dose_mg_l=0.0,
        alarm=False, switch_water_source=False,
    ),
    Status.LOW: ControlCommand(
        action="PULSED_FLOW",
        description="Inject high-pressure / pulsed cooling water to dislodge fresh precipitate.",
        flow_multiplier=1.3, pulse_mode=True, chemical_dose_mg_l=0.0,
        alarm=False, switch_water_source=False,
    ),
    Status.HIGH: ControlCommand(
        action="CHEMICAL_FLUSH",
        description="Dose and mix antiscalant additive, then apply high-pressure pulsed injection.",
        flow_multiplier=1.5, pulse_mode=True, chemical_dose_mg_l=5.0,
        alarm=False, switch_water_source=False,
    ),
    Status.CRITICAL: ControlCommand(
        action="CHANGE_COOLING_WATER",
        description="ALARM - inlet CaCO3 above critical threshold; switch to alternate cooling water.",
        flow_multiplier=1.0, pulse_mode=False, chemical_dose_mg_l=0.0,
        alarm=True, switch_water_source=True,
    ),
}


def command_for(decision: Decision) -> ControlCommand:
    return COMMANDS[decision.status]


def scale_chemical_dose(command: ControlCommand, co_minus_ci_mg_l: float) -> ControlCommand:
    """Scale antiscalant dose with the severity of precipitation (capped at 15 mg/L)."""
    if command.chemical_dose_mg_l == 0.0:
        return command
    dose = min(command.chemical_dose_mg_l * max(co_minus_ci_mg_l, 0.0) / 60.0, 15.0)
    dose = max(dose, command.chemical_dose_mg_l)
    return ControlCommand(**{**command.to_dict(), "chemical_dose_mg_l": round(dose, 2)})
