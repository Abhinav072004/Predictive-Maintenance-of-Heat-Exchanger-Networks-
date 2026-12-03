"""Closed-loop monitoring pipeline: sense -> predict -> decide -> act -> validate."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.control import ControlCommand, command_for, scale_chemical_dose
from src.data_collection import SensorReading, collect_reading, generate_spectrum
from src.decision_engine import Decision, DecisionInput, decide
from src.feedback import FeedbackLogger
from src.fouling import outlet_concentration
from src.ml_engine import CaCO3Predictor
from src.simulator import OperatingPoint, simulate_state


@dataclass
class CycleResult:
    reading: SensorReading
    ci_pred_mg_l: float
    co_pred_mg_l: float
    excess_dp_bar: float
    expected_delta_t_c: float
    decision: Decision
    command: ControlCommand

    @property
    def delta_t_c(self) -> float:
        return self.reading.t_out_c - self.reading.t_in_c

    def to_record(self) -> dict:
        r = self.reading
        return {
            "t_in_c": r.t_in_c, "t_out_c": r.t_out_c, "p_in_bar": r.p_in_bar, "p_out_bar": r.p_out_bar,
            "ci_pred_mg_l": self.ci_pred_mg_l, "co_pred_mg_l": self.co_pred_mg_l,
            "ci_true_mg_l": r.true_ci_mg_l, "co_true_mg_l": r.true_co_mg_l,
            "excess_dp_bar": self.excess_dp_bar, "delta_t_c": self.delta_t_c,
            "expected_delta_t_c": self.expected_delta_t_c,
            "status": self.decision.status.value, "action": self.command.action,
        }


class MonitoringPipeline:
    def __init__(self, predictor: CaCO3Predictor, logger: FeedbackLogger | None = None):
        self.predictor = predictor
        self.logger = logger

    def run_cycle(self, reading: SensorReading, clean_dp_bar: float,
                  expected_delta_t_c: float, log: bool = True) -> CycleResult:
        ci = self.predictor.predict(reading.spectrum_in, reading.t_in_c)
        co = self.predictor.predict(reading.spectrum_out, reading.t_out_c)
        excess_dp = (reading.p_in_bar - reading.p_out_bar) - clean_dp_bar

        decision = decide(DecisionInput(ci, co, excess_dp, reading.t_out_c - reading.t_in_c,
                                        expected_delta_t_c))
        command = scale_chemical_dose(command_for(decision), co - ci)
        result = CycleResult(reading, ci, co, excess_dp, expected_delta_t_c, decision, command)
        if log and self.logger is not None:
            self.logger.log(result.to_record())
        return result

    def run_from_operating_point(self, ci_mg_l: float, op: OperatingPoint,
                                 rng: np.random.Generator | None = None, log: bool = True) -> CycleResult:
        """Simulate the plant at ``op`` and run one monitoring cycle on it."""
        state = simulate_state(op)
        co = outlet_concentration(ci_mg_l, state.t_out_c, op.fouling_resistance)
        reading = collect_reading(ci_mg_l, co, state.t_in_c, state.t_out_c,
                                  state.p_in_bar, state.p_out_bar, rng)
        return self.run_cycle(reading, state.clean_delta_p_bar, state.expected_delta_t_c, log)

    def run_history(self, history: pd.DataFrame, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
        """Replay a simulated sensor history (see ``fouling.simulate_fouling_run``)."""
        rng = np.random.default_rng(seed)
        spectra_in, spectra_out = [], []
        for row in history.itertuples():
            spectra_in.append(generate_spectrum(row.ci_mg_l, row.t_in_c, rng))
            spectra_out.append(generate_spectrum(row.co_mg_l, row.t_out_c, rng))
        ci_pred = self.predictor.predict_batch(np.vstack(spectra_in), history.t_in_c.to_numpy())
        co_pred = self.predictor.predict_batch(np.vstack(spectra_out), history.t_out_c.to_numpy())

        out = history.copy()
        out["ci_pred_mg_l"], out["co_pred_mg_l"] = ci_pred, co_pred
        statuses, actions = [], []
        for row, ci, co in zip(history.itertuples(), ci_pred, co_pred):
            d = decide(DecisionInput(ci, co, row.excess_delta_p_bar, row.delta_t_c, row.expected_delta_t_c))
            statuses.append(d.status.value)
            actions.append(command_for(d).action)
        out["status"], out["action"] = statuses, actions
        return out
