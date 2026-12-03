"""Validation & Feedback module.

Appends every monitoring cycle (readings, predictions, decision, command) to
a CSV log. The log serves as the plant history shown in the dashboard and as
the data source for future re-training once lab-validated labels exist.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config

LOG_COLUMNS = [
    "timestamp", "t_in_c", "t_out_c", "p_in_bar", "p_out_bar",
    "ci_pred_mg_l", "co_pred_mg_l", "ci_true_mg_l", "co_true_mg_l",
    "excess_dp_bar", "delta_t_c", "expected_delta_t_c",
    "status", "action",
]


class FeedbackLogger:
    def __init__(self, path: Path = config.FEEDBACK_LOG_PATH):
        self.path = Path(path)

    def log(self, record: dict) -> dict:
        row = {c: record.get(c) for c in LOG_COLUMNS}
        row["timestamp"] = row["timestamp"] or datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(
            self.path, mode="a", header=not self.path.exists(), index=False
        )
        return row

    def read(self, last_n: int | None = None) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=LOG_COLUMNS)
        df = pd.read_csv(self.path)
        return df.tail(last_n) if last_n else df

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()

    def prediction_error_summary(self) -> dict[str, float]:
        """Online validation: how far predictions drift from ground truth (sim only)."""
        df = self.read().dropna(subset=["ci_true_mg_l", "co_true_mg_l"])
        if df.empty:
            return {}
        err = pd.concat([df.ci_pred_mg_l - df.ci_true_mg_l, df.co_pred_mg_l - df.co_true_mg_l])
        return {"n": int(len(df)), "mae_mg_l": float(err.abs().mean()), "bias_mg_l": float(err.mean())}
