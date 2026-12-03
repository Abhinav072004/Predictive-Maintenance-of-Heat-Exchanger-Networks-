# Architecture & Modelling Notes

This document explains *how* each module works and *why* the modelling
choices were made.

## 1. Data flow

```
 ┌──────────────┐   spectra_in/out, Ti, To, Pi, Po   ┌────────────┐  Ci, Co   ┌─────────────────┐
 │ simulator.py │ ─────────────────────────────────▶ │ ml_engine  │ ────────▶ │ decision_engine │
 │ fouling.py   │  (data_collection.collect_reading) │ (PLS / RF /│           │  (Algorithm 1)  │
 └──────────────┘                                    │  XGBoost)  │           └────────┬────────┘
        ▲                                            └────────────┘                    │ Status
        │                                                                              ▼
        │                       ┌──────────────┐   record   ┌──────────────┐   ┌──────────────┐
        └────── what-if ─────── │  app.py      │ ◀───────── │ feedback.py  │ ◀─│ control.py   │
                                └──────────────┘            └──────────────┘   └──────────────┘
```

`src/pipeline.py` (`MonitoringPipeline`) owns one cycle:
**sense → predict → decide → act → log**.

## 2. Synthetic NIR spectra (`data_collection.py`)

A Beer–Lambert mixture on a 780–2500 nm grid (4 nm step, 431 points):

| Term | Model | Why it matters |
|---|---|---|
| Water | Gaussian O–H bands at 970, 1190, 1450, 1940 nm; centre shifts −0.3 nm/°C, intensity −0.2 %/°C | Dominant signal; temperature makes it a realistic interferent |
| Calcite | CO₃²⁻ bands at 1875, 1995, 2155, **2335**, 2490 nm, linear in concentration | The analyte signal |
| Scattering | ∝ c·λ^−1.5 | Suspended particles raise the baseline at short wavelengths |
| Instrument | random offset, linear drift, ±1 % gain, white noise σ = 0.002 AU | Forces the model to rely on band shape, not absolute level |

## 3. Chemometrics & ML (`preprocessing.py`, `ml_engine.py`)

* **Savitzky–Golay 1st derivative** (window 11, poly 2) removes offset and
  linear drift.
* **SNV is implemented but disabled** in the deployed pipeline. SNV divides
  each spectrum by its own standard deviation, which here is dominated by the
  temperature-dependent water bands. That turned probe temperature into a
  multiplicative error on the carbonate signal: about +10 mg/L at the cold
  inlet and −7 mg/L at the hot outlet, which is enough to fake a "Co ≠ Ci"
  signal. Removing SNV brought the bias to below 1 mg/L and cut test RMSE
  from about 8.6 to 5.6 mg/L.
* **Models compared:** PLS (12 latent variables), Random Forest and XGBoost
  (both on 20 PCA scores, because trees split poorly on 430 collinear
  wavelengths). Selection uses held-out RMSE, and 5-fold CV is reported too.
* **Result:** PLS wins (R² ≈ 0.999, RMSE ≈ 5.6 mg/L, RPD ≈ 41). This is
  expected: the signal is linear in concentration (Beer–Lambert), which is
  exactly PLS's assumption. Tree ensembles give piecewise-constant predictions
  and lose resolution after PCA compression. They become relevant with real
  data that contains non-linear effects (detector saturation, temperature ×
  concentration interactions).

## 4. Thermal-hydraulic digital twin (`simulator.py`)

* **Heat transfer:** counter-flow ε-NTU,
  `U = 1 / (1/U_clean + Rf)`, `Q = ε·C_min·(T_hot,in − T_cold,in)`.
* **Ex_r** (expected ΔT) is the same calculation with `Rf = 0` at the current
  inlet temperature and flow. Because it is a model-based reference, a change in
  flow or Ti does not raise a false alarm.
* **Pressure drop:** Darcy–Weisbach with the Blasius friction factor, plus a
  4-velocity-head return loss per pass. Scale thickness `δ = Rf · k_scale`
  (k = 2.2 W/m·K for calcite) narrows the bore and adds roughness, so ΔP grows
  roughly as `d^−4.75`.
* **Excess ΔP** = measured ΔP − clean ΔP at the same flow. This is the "ΔP"
  of Algorithm 1: it is 0 for a clean exchanger.

## 5. Fouling chemistry (`fouling.py`)

* CaCO₃ has **inverse solubility**. The saturation level falls by 3 mg/L per °C
  in this model, so water that is stable at the inlet can become supersaturated
  as it heats up inside the exchanger.
* Supersaturation partly precipitates as particles, which raises the outlet NIR
  reading (**Co > Ci**). This is the *early* (LOW) signature, visible before
  any thermal or hydraulic penalty.
* Fouling resistance follows **Kern–Seaton** `Rf(t) = Rf∞(1 − e^(−t/τ))`, with
  Rf∞ ∝ supersaturation and τ = 240 h. It is integrated step by step so that
  the inlet concentration can fluctuate.
* Scale spalling adds particles in proportion to Rf, so Co ≫ Ci at later
  stages.

## 6. Algorithm 1 (`decision_engine.py`)

Rules are evaluated in priority order. Each "=" uses a tolerance, because real
signals are never exactly equal:

| Predicate | Tolerance | Rationale |
|---|---|---|
| Co = Ci | \|Co − Ci\| ≤ 20 mg/L | σ(Co − Ci) ≈ 7 mg/L from model noise → ~2.8σ |
| Co ≫ Ci | Co − Ci > 60 mg/L | Clearly beyond noise |
| ΔP = 0 | excess ΔP ≤ 0.05 bar | Reached at Rf ≈ 1.3×10⁻⁴ m²K/W |
| ΔT = Exᵣ | \|ΔT − Exᵣ\| ≤ 0.5 °C | Reached at Rf ≈ 1×10⁻⁴ m²K/W |

Any state that is neither NORMAL nor LOW (including physically odd cases such
as Co < Ci) falls through to HIGH. This is a conservative, fail-safe choice
that matches the paper's flowchart.

## 7. Known limitations

* All data is synthetic. Band positions come from the calcite literature, but
  the amplitudes are illustrative.
* NIR measures *particulate* CaCO₃. Dissolved hardness (Ca²⁺/HCO₃⁻) is not
  directly NIR-active and would need a conductivity or ion-selective sensor.
* The thresholds are static. With real plant data they should be tuned from
  ROC analysis against inspection or cleaning records.
