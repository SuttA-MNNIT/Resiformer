import numpy as np
import torch
from torch import nn
from .base_model import BaseModel
from . import register_model
from src.logger import logging


class _ResiFormerNet(nn.Module):
    def __init__(self, channels: int, width: int = 16, heads: int = 2):
        super().__init__()
        self.embed = nn.Linear(channels, width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        self.norm2 = nn.LayerNorm(width)
        self.out = nn.Linear(width, channels)

    def forward(self, x):
        h = self.embed(x)
        z, weights = self.attn(h, h, h, need_weights=True)
        h = self.norm1(h + z)
        return self.out(self.norm2(h + self.ff(h))), weights


@register_model("ResiFormer")
class ResiFormerModel(BaseModel):
    """Plug-and-play ResiFormer plugin for the modular GERD resilience registry."""

    def __init__(self, quantile: float = 0.98, epochs: int = 25, batch_size: int = 32, seed: int = 42):
        self.quantile = quantile
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.net = None
        self.w_sp = None
        self.scale = None
        self.threshold = 0.0

    def get_model(self):
        return self

    def train(self, X_train, y_train=None):
        torch.manual_seed(self.seed)
        x = np.asarray(X_train, dtype=np.float32)
        n, c = x.shape
        cov = (x.T @ x) / max(1, n) + 0.25 * np.eye(c, dtype=np.float32)
        inv_cov = np.linalg.inv(cov)
        w_sp = -inv_cov / np.diag(inv_cov)[:, None]
        np.fill_diagonal(w_sp, 0.0)
        self.w_sp = w_sp.T.astype(np.float32)

        self.net = _ResiFormerNet(c)
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.net.train()
        t_x = torch.from_numpy(x[:, None, :])
        for _ in range(self.epochs):
            for i in range(0, n, self.batch_size):
                batch = t_x[i : i + self.batch_size]
                opt.zero_grad()
                recon, _ = self.net(batch)
                loss = (recon - batch).square().mean()
                loss.backward()
                opt.step()
        self.net.eval()

        scores = self._anomaly_scores(x, calibrate=True)
        self.threshold = float(np.quantile(scores, self.quantile))
        logging.info(f"ResiFormer training complete. Threshold set to: {self.threshold:.4f}")
        return self

    def _anomaly_scores(self, X, calibrate: bool = False):
        x = np.asarray(X, dtype=np.float32)
        with torch.no_grad():
            recon, _ = self.net(torch.from_numpy(x[:, None, :]))
            n_res = (recon.squeeze(1).numpy() - x) ** 2
        c_res = (x - 0.35 * (x @ self.w_sp)) ** 2
        raw = 0.5 * n_res + 0.5 * c_res
        if calibrate or self.scale is None:
            self.scale = 1.0 + np.quantile(raw, 0.98, axis=0)
        e = raw / self.scale
        logits = np.clip(0.5 * e, 0.0, 10.0)
        w = np.exp(logits - logits.max(axis=-1, keepdims=True))
        w /= w.sum(axis=-1, keepdims=True)
        return 0.5 * e.mean(axis=-1) + 0.5 * (e * w).sum(axis=-1)

    def predict(self, model_instance, X_test):
        scores = model_instance._anomaly_scores(X_test, calibrate=False)
        return np.where(scores > model_instance.threshold, -1, 1)
