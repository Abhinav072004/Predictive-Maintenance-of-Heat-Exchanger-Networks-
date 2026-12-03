"""Heat Exchanger Digital Twin - Streamlit dashboard.

    streamlit run app.py

On first launch the app generates a synthetic NIR calibration set, trains the
CaCO3 models and caches the best one in ``models/``.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.dashboard import plots
from src.data_collection import collect_reading, generate_dataset
from src.decision_engine import Status
from src.feedback import FeedbackLogger
from src.fouling import FoulingScenario, outlet_concentration, simulate_fouling_run
from src.ml_engine import load_or_train, regression_metrics, split_xy
from src.pipeline import MonitoringPipeline
from src.simulator import OperatingPoint, simulate_state

st.set_page_config(page_title="Heat Exchanger Digital Twin", page_icon="🌊", layout="wide")

# Streamlit >= 1.50 replaced `use_container_width=True` with `width="stretch"`.
_ST_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _ST_VERSION >= (1, 50) else {"use_container_width": True}

BANNER = {
    Status.NORMAL: ("✅", "success"),
    Status.LOW: ("⚡", "warning"),
    Status.HIGH: ("🛑", "error"),
    Status.CRITICAL: ("🚨", "error"),
}


@st.cache_resource(show_spinner="Training CaCO3 model on synthetic NIR data (first launch only)...")
def get_pipeline() -> MonitoringPipeline:
    return MonitoringPipeline(load_or_train(), FeedbackLogger())


# --------------------------------------------------------------------------- #
# Sidebar: sensor inputs
# --------------------------------------------------------------------------- #

def sidebar_inputs() -> dict:
    sb = st.sidebar
    sb.header("🎚️ Plant inputs")
    mode = sb.radio("Input mode", ["Physics simulation", "Manual sensor override"],
                    help="Physics mode derives To/Po from the fouling level; manual mode lets you "
                         "set every sensor directly to stress-test Algorithm 1.")
    ti = sb.slider("Inlet water temperature Ti (°C)", 10.0, 40.0, 25.0, 0.5)
    flow = sb.slider("Cooling water flow (kg/s)", 3.0, 10.0, 6.0, 0.1)
    pi = sb.slider("Inlet pressure Pi (bar)", 1.5, 6.0, 3.0, 0.1)
    ci = sb.slider("True inlet CaCO3 Ci (mg/L)", 0.0, 600.0, 150.0, 5.0)

    clean = simulate_state(OperatingPoint(ti, flow, pi, 0.0))
    inputs = {"mode": mode, "ti": ti, "flow": flow, "pi": pi, "ci": ci,
              "clean_dp": clean.clean_delta_p_bar, "exr": clean.expected_delta_t_c}

    if mode == "Physics simulation":
        rf_e4 = sb.slider("Fouling resistance Rf (×10⁻⁴ m²K/W)", 0.0, 10.0, 0.0, 0.1)
        state = simulate_state(OperatingPoint(ti, flow, pi, rf_e4 * 1e-4))
        inputs.update(to=state.t_out_c, po=state.p_out_bar,
                      co=outlet_concentration(ci, state.t_out_c, rf_e4 * 1e-4),
                      deposit_mm=state.deposit_thickness_mm)
    else:
        inputs["to"] = sb.slider("Outlet water temperature To (°C)", ti, ti + 40.0,
                                 float(round(clean.t_out_c, 1)), 0.1)
        inputs["po"] = sb.slider("Outlet pressure Po (bar)", 0.0, pi,
                                 float(round(pi - clean.clean_delta_p_bar, 2)), 0.01)
        inputs["co"] = sb.slider("True outlet CaCO3 Co (mg/L)", 0.0, 800.0, ci, 5.0)
        inputs["deposit_mm"] = None

    sb.divider()
    inputs["seed"] = sb.number_input("Sensor noise seed", 0, 10_000, 0)
    return inputs


# --------------------------------------------------------------------------- #
# Tab: live monitor
# --------------------------------------------------------------------------- #

def live_monitor_tab(pipe: MonitoringPipeline, x: dict) -> None:
    rng = np.random.default_rng(int(x["seed"]))
    reading = collect_reading(x["ci"], x["co"], x["ti"], x["to"], x["pi"], x["po"], rng)
    res = pipe.run_cycle(reading, x["clean_dp"], x["exr"], log=False)
    status, cmd = res.decision.status, res.command

    icon, kind = BANNER[status]
    getattr(st, kind)(f"### {icon} {status.label.upper()}  —  {cmd.action.replace('_', ' ')}\n{cmd.description}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted Ci", f"{res.ci_pred_mg_l:.0f} mg/L", f"{res.ci_pred_mg_l - x['ci']:+.0f} vs true",
              delta_color="off")
    c2.metric("Predicted Co", f"{res.co_pred_mg_l:.0f} mg/L", f"{res.co_pred_mg_l - x['co']:+.0f} vs true",
              delta_color="off")
    c3.metric("ΔT / Exᵣ", f"{res.delta_t_c:.2f} °C", f"{res.delta_t_c - x['exr']:+.2f} vs Exᵣ")
    c4.metric("Excess ΔP", f"{res.excess_dp_bar:.3f} bar", delta_color="off",
              delta=f"{(x['pi'] - x['po']):.3f} bar total")

    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(plots.spectrum_figure(reading.spectrum_in, reading.spectrum_out),
                        **STRETCH)
        st.plotly_chart(plots.carbonate_zoom_figure(reading.spectrum_in, reading.spectrum_out),
                        **STRETCH)
    with right:
        th = config.THRESHOLDS.th_c_mg_l
        st.plotly_chart(plots.gauge_figure(res.ci_pred_mg_l, "Inlet CaCO3", th, 800), **STRETCH)
        st.plotly_chart(plots.gauge_figure(res.co_pred_mg_l, "Outlet CaCO3", th, 800), **STRETCH)
        st.markdown("**🧾 Control command**")
        st.json(cmd.to_dict())

    with st.expander("🧠 Why this decision? (Algorithm 1 predicates)"):
        for r in res.decision.reasons:
            st.write("•", r)
        st.table({k: ["✔" if v else "✖"] for k, v in res.decision.flags.items()})
        if x.get("deposit_mm") is not None:
            st.caption(f"Simulated scale thickness: {x['deposit_mm']:.2f} mm")

    if st.button("💾 Log this reading to the feedback store"):
        pipe.logger.log(res.to_record())
        st.toast("Reading logged")


# --------------------------------------------------------------------------- #
# Tab: fouling time-series simulation
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner="Simulating fouling run...")
def run_scenario(hours: int, ci: float, ti: float, flow: float, noise: float, seed: int):
    sc = FoulingScenario(hours=hours, step_hours=6, ci_mg_l=ci, cold_inlet_temp_c=ti,
                         cold_flow_kg_s=flow, ci_noise_mg_l=noise, seed=seed)
    return get_pipeline().run_history(simulate_fouling_run(sc), seed=seed)


def fouling_tab() -> None:
    st.subheader("📈 Fouling progression over time")
    st.write("Integrates Kern–Seaton fouling growth for supersaturated cooling water and replays "
             "every step through the full NIR → ML → Algorithm 1 pipeline.")
    c1, c2, c3, c4, c5 = st.columns(5)
    hours = c1.slider("Duration (h)", 48, 2000, 720, 24)
    ci = c2.slider("Mean inlet CaCO3 (mg/L)", 50.0, 450.0, 300.0, 5.0)
    ti = c3.slider("Ti (°C)", 10.0, 40.0, 25.0, 0.5, key="fouling_ti")
    flow = c4.slider("Flow (kg/s)", 3.0, 10.0, 6.0, 0.1, key="fouling_flow")
    noise = c5.slider("Ci fluctuation σ (mg/L)", 0.0, 40.0, 8.0, 1.0)

    df = run_scenario(hours, ci, ti, flow, noise, config.RANDOM_SEED)
    st.plotly_chart(plots.fouling_history_figure(df), **STRETCH)

    counts = df.status.value_counts()
    cols = st.columns(len(Status))
    for col, s in zip(cols, Status):
        col.metric(s.label, f"{counts.get(s.value, 0) * 6} h")

    first_high = df.loc[df.status == Status.HIGH.value, "hour"]
    if not first_high.empty:
        st.info(f"First HIGH-calcification alert after **{int(first_high.iloc[0])} h** "
                f"(Rf = {df.loc[first_high.index[0], 'rf'] * 1e4:.2f}×10⁻⁴ m²K/W, "
                f"scale ≈ {df.loc[first_high.index[0], 'deposit_thickness_mm']:.2f} mm).")
    st.download_button("⬇️ Download run as CSV", df.to_csv(index=False), "fouling_run.csv", "text/csv")


# --------------------------------------------------------------------------- #
# Tab: model performance
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner="Scoring model on fresh validation spectra...")
def validation_set(n: int = 400):
    df = generate_dataset(n_samples=n, seed=config.RANDOM_SEED + 1)
    X, y = split_xy(df)
    return y, np.ravel(get_pipeline().predictor.pipeline.predict(X))


def model_tab() -> None:
    st.subheader("🤖 CaCO3 regression models")
    if config.METRICS_PATH.exists():
        metrics = json.loads(config.METRICS_PATH.read_text())
        st.write(f"Deployed model: **{metrics['best_model']}**")
        st.dataframe(pd.DataFrame(metrics["leaderboard"]).round(3), **STRETCH, hide_index=True)
        if not metrics.get("xgboost_available", True):
            st.caption("xgboost not installed — the 'xgboost' row used sklearn HistGradientBoosting.")
    y, y_hat = validation_set()
    m = regression_metrics(y, y_hat)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²", f"{m['r2']:.4f}")
    c2.metric("RMSE", f"{m['rmse']:.1f} mg/L")
    c3.metric("MAE", f"{m['mae']:.1f} mg/L")
    c4.metric("RPD", f"{m['rpd']:.1f}", help="Ratio of performance to deviation; > 3 is good for NIR")
    st.plotly_chart(plots.parity_figure(y, y_hat), **STRETCH)


# --------------------------------------------------------------------------- #
# Tab: feedback log
# --------------------------------------------------------------------------- #

def feedback_tab(pipe: MonitoringPipeline) -> None:
    st.subheader("🗂️ Validation & feedback log")
    log = pipe.logger.read()
    if log.empty:
        st.info("No readings logged yet — use **Log this reading** on the Live Monitor tab.")
        return
    summary = pipe.logger.prediction_error_summary()
    if summary:
        c1, c2, c3 = st.columns(3)
        c1.metric("Logged readings", summary["n"])
        c2.metric("Online MAE", f"{summary['mae_mg_l']:.1f} mg/L")
        c3.metric("Bias", f"{summary['bias_mg_l']:+.1f} mg/L")
    st.dataframe(log.iloc[::-1], **STRETCH, hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download log", log.to_csv(index=False), "feedback_log.csv", "text/csv")
    if c2.button("🗑️ Clear log"):
        pipe.logger.clear()
        st.rerun()


def main() -> None:
    st.title("🌊 Heat Exchanger Digital Twin")
    st.caption("NIR spectroscopy + ML for CaCO3 fouling detection and automated mitigation "
               "(Algorithm 1, FFHMT 2025 paper No. 173)")
    pipe = get_pipeline()
    x = sidebar_inputs()
    live, fouling, model, feedback = st.tabs(["🛰️ Live Monitor", "📈 Fouling Simulation",
                                              "🤖 Model Performance", "🗂️ Feedback Log"])
    with live:
        live_monitor_tab(pipe, x)
    with fouling:
        fouling_tab()
    with model:
        model_tab()
    with feedback:
        feedback_tab(pipe)


if __name__ == "__main__":
    main()
