"""Plotly figures used by the Streamlit dashboard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src import config
from src.decision_engine import Status

INLET_COLOR = "#1a73e8"
OUTLET_COLOR = "#d93025"
STATUS_COLORS = {
    Status.NORMAL.value: "#34a853",
    Status.LOW.value: "#f9ab00",
    Status.HIGH.value: "#ea4335",
    Status.CRITICAL.value: "#a50e0e",
}


def spectrum_figure(spec_in: np.ndarray, spec_out: np.ndarray,
                    wl: np.ndarray = config.WAVELENGTHS) -> go.Figure:
    """Inlet vs outlet absorbance with carbonate bands highlighted."""
    fig = go.Figure()
    for band in config.CARBONATE_BANDS:
        fig.add_vrect(x0=band.center - band.width, x1=band.center + band.width,
                      fillcolor="#fbbc05", opacity=0.12, line_width=0)
    fig.add_trace(go.Scatter(x=wl, y=spec_in, name="Inlet", line=dict(color=INLET_COLOR, width=2)))
    fig.add_trace(go.Scatter(x=wl, y=spec_out, name="Outlet", line=dict(color=OUTLET_COLOR, width=2)))
    fig.update_layout(
        title="NIR absorbance spectra (shaded = CaCO3 bands)",
        xaxis_title="Wavelength (nm)", yaxis_title="Absorbance (a.u.)",
        height=380, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
    )
    return fig


def carbonate_zoom_figure(spec_in: np.ndarray, spec_out: np.ndarray,
                          wl: np.ndarray = config.WAVELENGTHS) -> go.Figure:
    """Outlet - inlet difference spectrum in the 2100-2500 nm carbonate region."""
    mask = wl >= 2100
    fig = go.Figure(go.Scatter(x=wl[mask], y=(spec_out - spec_in)[mask], fill="tozeroy",
                               line=dict(color="#9334e6"), name="Outlet - Inlet"))
    fig.update_layout(title="Difference spectrum, carbonate region", xaxis_title="Wavelength (nm)",
                      yaxis_title="Delta absorbance", height=300, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def gauge_figure(value: float, title: str, threshold: float, max_value: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": " mg/L", "valueformat": ".0f"},
        title={"text": title},
        gauge={
            "axis": {"range": [0, max_value]},
            "bar": {"color": "#202124"},
            "steps": [{"range": [0, threshold * 0.6], "color": "#ceead6"},
                      {"range": [threshold * 0.6, threshold], "color": "#fef7e0"},
                      {"range": [threshold, max_value], "color": "#fce8e6"}],
            "threshold": {"line": {"color": "#a50e0e", "width": 3}, "value": threshold},
        },
    ))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def fouling_history_figure(df: pd.DataFrame) -> go.Figure:
    """Four stacked panels: concentrations, dT vs Ex_r, excess dP, decided status."""
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        subplot_titles=("Predicted CaCO3 (mg/L)", "Water temperature rise vs Ex_r (degC)",
                                        "Excess pressure drop (bar)", "Algorithm 1 status"))
    h = df["hour"]
    fig.add_trace(go.Scatter(x=h, y=df.ci_pred_mg_l, name="Ci (pred)", line=dict(color=INLET_COLOR)), 1, 1)
    fig.add_trace(go.Scatter(x=h, y=df.co_pred_mg_l, name="Co (pred)", line=dict(color=OUTLET_COLOR)), 1, 1)
    fig.add_hline(y=config.THRESHOLDS.th_c_mg_l, line_dash="dash", line_color="#a50e0e", row=1, col=1)

    fig.add_trace(go.Scatter(x=h, y=df.delta_t_c, name="dT", line=dict(color="#188038")), 2, 1)
    fig.add_trace(go.Scatter(x=h, y=df.expected_delta_t_c, name="Ex_r",
                             line=dict(color="#5f6368", dash="dot")), 2, 1)

    fig.add_trace(go.Scatter(x=h, y=df.excess_delta_p_bar, name="Excess dP",
                             line=dict(color="#e37400")), 3, 1)
    fig.add_hline(y=config.THRESHOLDS.dp_zero_tol_bar, line_dash="dash", line_color="#5f6368", row=3, col=1)

    severity = df.status.map({s.value: s.severity for s in Status})
    fig.add_trace(go.Scatter(x=h, y=severity, mode="markers", name="Status",
                             marker=dict(color=df.status.map(STATUS_COLORS), size=7),
                             text=df.status, hovertemplate="%{text}<extra></extra>"), 4, 1)
    fig.update_yaxes(tickvals=[0, 1, 2, 3], ticktext=["Normal", "Low", "High", "Critical"], row=4, col=1)
    fig.update_xaxes(title_text="Operating time (h)", row=4, col=1)
    fig.update_layout(height=900, showlegend=True, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def parity_figure(y_true: np.ndarray, y_pred: np.ndarray) -> go.Figure:
    lim = [0, float(max(np.max(y_true), np.max(y_pred))) * 1.05]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", marker=dict(size=5, opacity=0.6),
                             name="Samples"))
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", line=dict(dash="dash", color="#5f6368"),
                             name="Ideal"))
    fig.update_layout(title="Predicted vs reference CaCO3", xaxis_title="Reference (mg/L)",
                      yaxis_title="Predicted (mg/L)", height=380, margin=dict(l=10, r=10, t=50, b=10))
    return fig
