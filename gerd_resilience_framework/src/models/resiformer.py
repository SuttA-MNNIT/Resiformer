import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from src.models.base_model import BaseModel, register_model
import sys
from pathlib import Path

# Reuse canonical branch-free ResiFormer implementation
_RESI_DIR = str(Path(__file__).resolve().parents[3] / "ResiFormer")
if _RESI_DIR not in sys.path:
    sys.path.insert(0, _RESI_DIR)
from models import ResiFormer as _ResiFormerModule, fit_model, score as _score_fn


class ResiFormerDetector:
    """Scikit-learn-compatible wrapper exposing fit/score/predict around unified ResiFormer."""
    def __init__(self, window=16, epochs=20, batch_size=128, quantile=0.99, seed=42, device="cpu"):
        self.window = window
        self.epochs = epochs
        self.batch_size = batch_size
        self.quantile = quantile
        self.seed = seed
        self.device = device
        self.scaler = StandardScaler()
        self.model = None
        self.threshold = None

    def _windowize(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 3:
            return X
        if len(X) < self.window:
            pad = np.repeat(X[:1], self.window - len(X), axis=0)
            X = np.concatenate([pad, X], axis=0)
        return np.lib.stride_tricks.sliding_window_view(X, self.window, axis=0).transpose(0, 2, 1)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X_scaled = self.scaler.fit_transform(X).astype(np.float32)
            Xw = self._windowize(X_scaled)
        else:
            Xw = X
        cut = max(1, int(0.8 * len(Xw)))
        fit_x, cal_x = Xw[:cut], Xw[cut:] if cut < len(Xw) else Xw
        self.model = fit_model("resi", fit_x, self.epochs, self.batch_size, self.seed, self.device)
        cal_s = _score_fn(self.model, cal_x, "weighted", self.batch_size, self.device)
        self.threshold = float(np.quantile(cal_s, self.quantile))
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = self.scaler.transform(X).astype(np.float32)
            Xw = self._windowize(X)
        else:
            Xw = X
        return _score_fn(self.model, Xw, "weighted", self.batch_size, self.device)

    def predict(self, X):
        s = self.decision_function(X)
        return np.where(s > self.threshold, -1, 1)


@register_model("ResiFormer")
class ResiFormerModel(BaseModel):
    def get_model(self):
        return ResiFormerDetector()
