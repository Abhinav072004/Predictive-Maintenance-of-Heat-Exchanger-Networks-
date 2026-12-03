"""Chemometric preprocessing for NIR spectra.

Standard NIR pipeline:

1. **Savitzky-Golay derivative** - removes additive offsets / linear drift and
   sharpens overlapping bands.
2. **Standard Normal Variate (SNV)** - removes multiplicative scatter and gain
   effects by centring and scaling every spectrum individually.
3. **Spectral region selection** (optional) - keep the informative carbonate
   region and drop noisy edges.

All steps are scikit-learn transformers so they can be chained in a
``Pipeline`` together with the regressor and persisted as one object.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin


class SavitzkyGolay(BaseEstimator, TransformerMixin):
    """Savitzky-Golay smoothing / derivative applied along the wavelength axis."""

    def __init__(self, window_length: int = 11, polyorder: int = 2, deriv: int = 1):
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return savgol_filter(X, self.window_length, self.polyorder, deriv=self.deriv, axis=1)


class SNV(BaseEstimator, TransformerMixin):
    """Standard Normal Variate: per-spectrum mean-centring and unit scaling."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True)
        return (X - mean) / np.where(std == 0, 1.0, std)


class SpectralPreprocessor(BaseEstimator, TransformerMixin):
    """Preprocess the spectral block and pass auxiliary columns through.

    Expects input whose first ``n_aux`` columns are auxiliary sensor values
    (e.g. temperature) followed by the absorbance spectrum.
    """

    def __init__(self, n_aux: int = 1, window_length: int = 11, polyorder: int = 2,
                 deriv: int = 1, use_snv: bool = True):
        self.n_aux = n_aux
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv
        self.use_snv = use_snv

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        aux, spectra = X[:, : self.n_aux], X[:, self.n_aux:]
        spectra = SavitzkyGolay(self.window_length, self.polyorder, self.deriv).transform(spectra)
        if self.use_snv:
            spectra = SNV().transform(spectra)
        return np.hstack([aux, spectra])
