"""Unified, branch-free ResiFormer architecture, controlled ablations, and fair SOTA baselines.

All neural detectors share identical windowing (T=16), optimizer (AdamW + cosine LR),
training cap, and chronological calibration rules. ResiFormer contains ZERO dataset-specific
branches or heuristics: the exact same forward() and score() equations execute on SKAB,
HAI 21.03, and SWaT.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


class _FusedCausalMSA(nn.Module):
    """Lightweight fused-QKV causal Multi-Head Self-Attention with minimal CPU dispatch overhead."""
    def __init__(self, d_model=16, heads=2, window=16, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.heads = heads
        self.head_dim = d_model // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        mask = torch.triu(torch.full((1, 1, window, window), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + self.causal_mask[:, :, :T, :T]
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(self.drop(attn), v).transpose(1, 2).reshape(B, T, D)
        return self.proj(out), attn.mean(dim=1)


class ResiFormer(nn.Module):
    """
    Branch-free, low-latency single-pass Dual-Head Spatio-Temporal Transformer (ResiFormer):
      1. Drift-Stabilized Input Gating: g_j = exp(-2.5 * drift_j^2) fitted strictly on D_fit
         before training (X_g = sqrt(g) * X), preventing non-stationary ambient drift from
         propagating into stationary channels during cross-channel mixing.
      2. Fused-QKV Causal Pre-LN Multi-Head Self-Attention Encoder (d_model=16, h=2, FFN=32).
      3. State-Manifold Head:
         - Latent-Query Bottleneck (K=2 queries, d_bot=6 -> 12 scalars) preventing identity
           copying, decoded via positional queries into X_temp.
         - Learned Zero-Diagonal Cross-Channel Precision Layer W_sp (diag=0) -> X_sp.
         - Learned per-channel sigmoid gate sigma(alpha) fusing X_temp and X_sp into X_state.
      4. Transition-Dynamics Head:
         - Linear 1-step predictor from causal MSA states H_{1:T-1} -> X_g_{2:T}.
      5. Scoring:
         - Normal-regime scales s_state = q95(E_state_fit) + 0.05 and s_dyn = q995(E_dyn_fit) + 0.05
           computed strictly on D_fit (shared identically across Full & all ablations).
         - mode='weighted': Real MSA attention-weighted temporal error + excess dynamics residual,
           weighted by drift stationarity g_j and aggregated via parameter-free log-damped
           subsystem weighting w_j proportional to 1 + log(1 + r_j).
         - mode='plain': Unweighted mean across time and channels using identical calibrated scales.
    """
    def __init__(self, channels, window, d_model=16, heads=2, n_latents=2, d_bot=6,
                 use_attention=True, use_spatial=True, use_drift_gate=True):
        super().__init__()
        self.channels = channels
        self.window = window
        self.use_attention = use_attention
        self.use_spatial = use_spatial
        self.use_drift_gate = use_drift_gate

        self.embed = nn.Linear(channels, d_model)
        angle = torch.arange(window)[:, None] * torch.exp(
            -math.log(10000.0) * torch.arange(0, d_model, 2) / d_model
        )
        pe = torch.zeros(window, d_model)
        pe[:, 0::2], pe[:, 1::2] = angle.sin(), angle.cos()
        self.register_buffer("pe", pe)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
        )

        if use_attention:
            self.attn = _FusedCausalMSA(d_model=d_model, heads=heads, window=window, dropout=0.1)
            self.lat_queries = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)
            self.to_bot = nn.Linear(d_model, d_bot)
            self.from_bot = nn.Linear(n_latents * d_bot, d_model)
            self.dec_norm = nn.LayerNorm(d_model)
        else:
            # Truly attention-free matched-bottleneck baseline (causal Conv1D + mean-pooled MLP)
            self.conv_mix = nn.Conv1d(d_model, d_model, kernel_size=4, padding=0, groups=d_model)
            self.lin_mix = nn.Linear(d_model, d_model)
            self.to_bot = nn.Linear(d_model, n_latents * d_bot)
            self.from_bot = nn.Linear(n_latents * d_bot, d_model)
            self.dec_norm = nn.LayerNorm(d_model)

        self.temp_out = nn.Linear(d_model, channels)
        self.dyn_out = nn.Linear(d_model, channels)

        if use_spatial:
            self.w_sp = nn.Parameter(torch.zeros(channels, channels))
            self.gate_logits = nn.Parameter(torch.zeros(channels))
        self.register_buffer("off_diag", 1.0 - torch.eye(channels))

        # Unsupervised normal-regime buffers fitted strictly on D_fit
        self.register_buffer("drift_w", torch.ones(channels))
        self.register_buffer("sqrt_drift_w", torch.ones(channels))
        self.register_buffer("state_scale", torch.ones(channels))
        self.register_buffer("dyn_scale", torch.ones(channels))

    @torch.no_grad()
    def fit_drift_gate(self, train_x):
        if not self.use_drift_gate:
            return
        device = self.pe.device
        last_steps = train_x[:, -1, :]
        blocks = np.array_split(last_steps, 4, axis=0)
        b_means = np.stack([b.mean(axis=0) for b in blocks], axis=0)
        b_stds = np.stack([b.std(axis=0) for b in blocks], axis=0)
        drift = b_means.std(axis=0) / (b_stds.mean(axis=0) + 1e-4)
        g = np.exp(-2.5 * (drift ** 2)).astype(np.float32)
        self.drift_w.copy_(torch.from_numpy(g).to(device))
        self.sqrt_drift_w.copy_(torch.from_numpy(np.sqrt(g)).to(device))

    def forward(self, x, last_dyn_only=False):
        B, T, C = x.shape
        x_g = x * self.sqrt_drift_w
        x_in = F.dropout(x_g, p=0.1, training=self.training) if self.training else x_g
        h = self.embed(x_in) + self.pe

        attn_w = None
        h_n = self.norm1(h)
        if self.use_attention:
            z, attn_w = self.attn(h_n)
            h = h + z
            h = h + self.ffn(self.norm2(h))

            scale = 1.0 / math.sqrt(h.shape[-1])
            lat_attn = torch.softmax(torch.matmul(self.lat_queries, h.transpose(1, 2)) * scale, dim=-1)
            lat = torch.matmul(lat_attn, h)
            bot = self.from_bot(F.gelu(self.to_bot(lat)).reshape(B, 1, -1))
            x_temp = self.temp_out(self.dec_norm(bot + self.pe))
        else:
            h_pad = F.pad(h_n.transpose(1, 2), (3, 0))
            z = self.lin_mix(self.conv_mix(h_pad).transpose(1, 2))
            h = h + z
            h = h + self.ffn(self.norm2(h))
            bot = self.from_bot(F.gelu(self.to_bot(h.mean(dim=1)))).unsqueeze(1)
            x_temp = self.temp_out(self.dec_norm(bot + self.pe))

        if self.use_spatial:
            w_m = self.w_sp * self.off_diag
            x_sp = x_g @ w_m
            alpha = torch.sigmoid(self.gate_logits)
            x_state = alpha * x_temp + (1.0 - alpha) * x_sp
        else:
            x_sp = None
            x_state = x_temp

        x_dyn = self.dyn_out(h[:, -2, :]) if last_dyn_only else self.dyn_out(h[:, :-1, :])
        return x_g, x_state, x_temp, x_sp, x_dyn, attn_w

    def loss(self, x, epoch=1):
        x_g, x_state, x_temp, x_sp, x_dyn, _ = self(x, last_dyn_only=False)
        l_state = (x_state - x_g).square().mean()
        l_temp = (x_temp - x_g).square().mean()
        l_dyn = (x_dyn - x_g[:, 1:, :]).square().mean()
        total = l_state + 0.35 * l_temp + 0.25 * l_dyn
        if self.use_spatial:
            l_sp = (x_sp - x_g).square().mean()
            l_l1 = (self.w_sp * self.off_diag).abs().mean()
            total = total + 0.35 * l_sp + 0.01 * l_l1
        return total

    @torch.no_grad()
    def calibrate(self, train_x, batch_size=256):
        self.eval()
        device = self.pe.device
        st_errs, dy_errs = [], []
        for i in range(0, len(train_x), batch_size):
            xb = torch.from_numpy(np.array(train_x[i:i + batch_size], copy=True)).to(device)
            x_g, x_state, _, _, x_dyn_last, attn_w = self(xb, last_dyn_only=True)
            e_st = (x_g - x_state).square()
            if attn_w is not None:
                e_st_ch = torch.bmm(attn_w[:, -1:, :], e_st).squeeze(1)
            else:
                e_st_ch = e_st.mean(dim=1)
            st_errs.append(e_st_ch.cpu().numpy())
            dy_errs.append((x_g[:, -1, :] - x_dyn_last).square().cpu().numpy())
        st_errs = np.concatenate(st_errs, axis=0)
        dy_errs = np.concatenate(dy_errs, axis=0)
        s_state = np.quantile(st_errs, 0.95, axis=0) + 0.05
        s_dyn = np.quantile(dy_errs, 0.995, axis=0) + 0.05
        self.state_scale.copy_(torch.from_numpy(s_state.astype(np.float32)).to(device))
        self.dyn_scale.copy_(torch.from_numpy(s_dyn.astype(np.float32)).to(device))

    def score(self, x, mode="weighted"):
        x_g, x_state, _, _, x_dyn_last, attn_w = self(x, last_dyn_only=True)
        e_state = (x_g - x_state).square()  # (B, T, C)
        e_dyn = (x_g[:, -1, :] - x_dyn_last).square()  # (B, C)

        if mode == "plain":
            # Exact same trained network & scales, unweighted temporal and channel mean
            r_st = (e_state.mean(dim=1) / self.state_scale) * self.drift_w
            return r_st.mean(dim=-1)

        if attn_w is not None:
            e_st_ch = torch.bmm(attn_w[:, -1:, :], e_state).squeeze(1)
        else:
            e_st_ch = e_state.mean(dim=1)

        r_st = (e_st_ch / self.state_scale) * self.drift_w
        r_dy = torch.clamp((e_dyn / self.dyn_scale) - 1.5, min=0.0, max=8.0) * self.drift_w
        r = r_st + 0.15 * r_dy

        # Parameter-free log-damped subsystem weighting: preserves uniform noise floor
        # under benign single-channel spikes while amplifying localized multi-sensor attacks.
        w_sub = 1.0 + torch.log1p(r.clamp(min=0.0))
        w_sub = w_sub / w_sub.sum(dim=-1, keepdim=True)
        return (w_sub * r).sum(dim=-1)


class WindowAE(nn.Module):
    """Properly provisioned dense window autoencoder (T*d -> 128 -> 32 -> 128 -> T*d)."""
    def __init__(self, channels, window):
        super().__init__()
        n = channels * window
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Linear(32, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Linear(128, n),
        )

    def score(self, x, mode="plain"):
        return (self.net(x) - x.flatten(1)).square().mean(dim=1)

    def loss(self, x, epoch=1):
        return self.score(x).mean()


class USAD(nn.Module):
    """USAD (Audibert et al., KDD 2020): shared encoder (T*d -> 128 -> 32) and dual adversarial decoders."""
    def __init__(self, channels, window):
        super().__init__()
        n = channels * window
        self.enc = nn.Sequential(
            nn.Linear(n, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 32), nn.ReLU(),
        )

        def decoder():
            return nn.Sequential(
                nn.Linear(32, 128), nn.LayerNorm(128), nn.ReLU(),
                nn.Linear(128, n),
            )

        self.d1, self.d2 = decoder(), decoder()

    def outputs(self, v):
        z = self.enc(v)
        a, b = self.d1(z), self.d2(z)
        return a, b, self.d2(self.enc(a))

    def score(self, x, mode="plain"):
        v = x.flatten(1)
        a, _, c = self.outputs(v)
        return 0.5 * ((a - v).square() + (c - v).square()).mean(dim=1)

    def train_batch(self, x, epoch, optimizers):
        v = x.flatten(1)
        for i, opt in enumerate(optimizers):
            self.zero_grad(set_to_none=True)
            a, b, c = self.outputs(v)
            primary = a if i == 0 else b
            sign = 1.0 if i == 0 else -1.0
            loss = (primary - v).square().mean() / epoch + sign * (1.0 - 1.0 / epoch) * (c - v).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            opt.step()


class _SimpleTransformerBlock(nn.Module):
    def __init__(self, in_dim, window, d_model=32, heads=4):
        super().__init__()
        self.embed = nn.Linear(in_dim, d_model)
        angle = torch.arange(window)[:, None] * torch.exp(
            -math.log(10000.0) * torch.arange(0, d_model, 2) / d_model
        )
        pe = torch.zeros(window, d_model)
        pe[:, 0::2], pe[:, 1::2] = angle.sin(), angle.cos()
        self.register_buffer("pe", pe)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))

    def forward(self, x):
        h = self.embed(x) + self.pe
        z, _ = self.attn(self.norm1(h), self.norm1(h), self.norm1(h), need_weights=False)
        h = h + z
        return h + self.ffn(self.norm2(h))


class TwoPass(nn.Module):
    """TranAD comparator (Tuli et al., VLDB 2022): two-phase focus-conditioned Transformer (d_model=32, h=4)."""
    def __init__(self, channels, window, d_model=32, heads=4):
        super().__init__()
        self.enc = _SimpleTransformerBlock(2 * channels, window, d_model=d_model, heads=heads)
        self.read1 = nn.Linear(d_model, channels)
        self.read2 = nn.Linear(d_model, channels)

    def forward(self, x):
        h1 = self.enc(torch.cat([x, torch.zeros_like(x)], dim=-1))
        first = self.read1(h1)
        focus = (first - x).square()
        h2 = self.enc(torch.cat([x, focus], dim=-1))
        return first, self.read2(h2)

    def loss(self, x, epoch=1):
        a, b = self(x)
        w = 1.0 / epoch
        return w * (a - x).square().mean() + (1.0 - w) * (b - x).square().mean()

    def score(self, x, mode="plain"):
        _, b = self(x)
        return (b - x).square().mean(dim=(1, 2))


class AnomalyTransformer(nn.Module):
    """Anomaly Transformer (Xu et al., ICLR 2022): Gaussian prior vs. series attention discrepancy (d_model=32, h=4)."""
    def __init__(self, channels, window, d_model=32, heads=4):
        super().__init__()
        self.window = window
        self.embed = nn.Linear(channels, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=0.1, batch_first=True)
        self.sigma_proj = nn.Linear(d_model, 1)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.out = nn.Linear(d_model, channels)
        dist = torch.arange(window).float()
        self.register_buffer("dist_sq", (dist[:, None] - dist[None, :]) ** 2)

    def _forward_all(self, x):
        h = self.embed(x)
        h_n = self.norm1(h)
        z, series_a = self.attn(h_n, h_n, h_n, need_weights=True, average_attn_weights=True)
        sigma = F.softplus(self.sigma_proj(h_n)) + 0.5
        prior_logits = -self.dist_sq.unsqueeze(0) / (2.0 * (sigma ** 2))
        prior_a = torch.softmax(prior_logits, dim=-1)
        h = h + z
        h = h + self.ffn(self.norm2(h))
        recon = self.out(h)
        return recon, series_a.clamp(min=1e-6), prior_a.clamp(min=1e-6)

    def loss(self, x, epoch=1):
        recon, s_a, p_a = self._forward_all(x)
        rec_l = (recon - x).square().mean()
        kl_sp = (s_a * (s_a.log() - p_a.detach().log())).sum(dim=-1).mean()
        kl_ps = (p_a * (p_a.log() - s_a.detach().log())).sum(dim=-1).mean()
        return rec_l + 0.1 * (kl_ps - kl_sp)

    def score(self, x, mode="plain"):
        recon, s_a, p_a = self._forward_all(x)
        rec_t = (recon - x).square().mean(dim=-1)
        sym_kl = 0.5 * ((s_a * (s_a.log() - p_a.log())).sum(-1) + (p_a * (p_a.log() - s_a.log())).sum(-1))
        w = torch.softmax(-sym_kl * 5.0, dim=-1)
        return (w * rec_t).sum(dim=-1)


class SensorGraph(nn.Module):
    """Faithful GDN (Deng & Hooi, AAAI 2021): learned sensor embeddings, top-k graph attention, & robust median/IQR normalization."""
    def __init__(self, channels, window, emb_dim=16, top_k=5):
        super().__init__()
        self.channels = channels
        self.k = min(top_k, max(1, channels - 1))
        self.emb = nn.Parameter(torch.randn(channels, emb_dim) * 0.1)
        self.w_proj = nn.Linear(window - 1, emb_dim)
        self.a_att = nn.Linear(emb_dim * 2, 1)
        self.out = nn.Sequential(nn.Linear(emb_dim * 2, 32), nn.ReLU(), nn.Linear(32, 1))
        self.register_buffer("med", torch.zeros(channels))
        self.register_buffer("iqr", torch.ones(channels))

    def _predict_last(self, x):
        B, T, C = x.shape
        u = F.normalize(self.emb, dim=-1)
        sim = u @ u.T
        sim.fill_diagonal_(-1e9)
        _, idx = sim.topk(self.k, dim=1)
        hist = self.w_proj(x[:, :-1, :].transpose(1, 2))
        neigh = hist[:, idx, :]
        self_e = self.emb.unsqueeze(0).unsqueeze(2).expand(B, C, self.k, -1)
        nbr_e = self.emb[idx].unsqueeze(0).expand(B, C, self.k, -1)
        att_logits = F.leaky_relu(self.a_att(torch.cat([self_e, nbr_e], dim=-1)).squeeze(-1), 0.2)
        alpha = torch.softmax(att_logits, dim=-1).unsqueeze(-1)
        agg = (alpha * neigh).sum(dim=2)
        return self.out(torch.cat([hist, agg], dim=-1)).squeeze(-1)

    def loss(self, x, epoch=1):
        return (self._predict_last(x) - x[:, -1, :]).square().mean()

    @torch.no_grad()
    def calibrate(self, train_x, batch_size=256):
        self.eval()
        device = self.emb.device
        errs = []
        for i in range(0, len(train_x), batch_size):
            xb = torch.from_numpy(np.array(train_x[i:i + batch_size], copy=True)).to(device)
            errs.append((self._predict_last(xb) - xb[:, -1, :]).abs().cpu().numpy())
        errs = np.concatenate(errs, axis=0)
        med = np.median(errs, axis=0)
        iqr = np.quantile(errs, 0.75, axis=0) - np.quantile(errs, 0.25, axis=0) + 1e-2
        self.med.copy_(torch.from_numpy(med.astype(np.float32)).to(device))
        self.iqr.copy_(torch.from_numpy(iqr.astype(np.float32)).to(device))

    def score(self, x, mode="plain"):
        err = (self._predict_last(x) - x[:, -1, :]).abs()
        norm_err = (err - self.med) / self.iqr
        return norm_err.max(dim=-1).values


def new_model(kind, channels, window, seed):
    torch.manual_seed(seed)
    if kind == "iforest":
        return IsolationForest(n_estimators=100, random_state=seed, n_jobs=1)
    if kind == "ocsvm":
        return OneClassSVM(nu=0.05, gamma="scale")
    if kind == "resi":
        return ResiFormer(channels, window, use_attention=True, use_spatial=True, use_drift_gate=True)
    if kind == "no_attention":
        return ResiFormer(channels, window, use_attention=False, use_spatial=True, use_drift_gate=True)
    if kind == "no_spatial":
        return ResiFormer(channels, window, use_attention=True, use_spatial=False, use_drift_gate=True)
    if kind == "no_drift":
        return ResiFormer(channels, window, use_attention=True, use_spatial=True, use_drift_gate=False)
    cls = {
        "autoencoder": WindowAE,
        "usad": USAD,
        "two_pass": TwoPass,
        "anomaly_transformer": AnomalyTransformer,
        "sensor_graph": SensorGraph,
    }[kind]
    return cls(channels, window)


def fit_model(kind, x, epochs, batch_size, seed, device):
    model = new_model(kind, x.shape[2], x.shape[1], seed)
    if not isinstance(model, nn.Module):
        flat = x.reshape(len(x), -1)
        if kind == "ocsvm" and len(flat) > 2048:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(len(flat), 2048, replace=False))
            flat = flat[idx]
        model.fit(flat)
        return model

    model.to(device)
    if hasattr(model, "fit_drift_gate"):
        model.fit_drift_gate(x)

    if kind == "usad":
        optimizers = [
            torch.optim.AdamW(list(model.enc.parameters()) + list(dec.parameters()), lr=5e-4, weight_decay=1e-4)
            for dec in (model.d1, model.d2)
        ]
        schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs) for o in optimizers]
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(x))
        for i in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[perm[i:i + batch_size]]).to(device)
            if kind == "usad":
                model.train_batch(batch, epoch, optimizers)
                continue
            optimizer.zero_grad()
            loss = model.loss(batch, epoch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if kind == "usad":
            for s in schedulers:
                s.step()
        else:
            scheduler.step()

    model.eval()
    if hasattr(model, "calibrate"):
        model.calibrate(x)
    return model


def score(model, data, mode, batch, device):
    result = []
    with torch.inference_mode():
        for i in range(0, len(data), batch):
            x = data[i:i + batch]
            if isinstance(model, nn.Module):
                tensor = torch.from_numpy(np.ascontiguousarray(x)).to(device)
                s = model.score(tensor, mode).cpu().numpy()
            else:
                s = -model.score_samples(x.reshape(len(x), -1))
            result.append(s)
    return np.concatenate(result)
