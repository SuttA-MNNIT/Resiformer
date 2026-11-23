"""Research reimplementation. All scoring windows end at the alarm timestamp."""
import math
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

class Reconstruction(nn.Module):
    def __init__(self, channels, window, width=16, heads=2, attention=True):
        super().__init__()
        self.channels = channels
        self.window = window
        self.embed = nn.Linear(channels, width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True) if attention else None
        self.norm1 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
        self.norm2 = nn.LayerNorm(width)
        self.out = nn.Linear(width, channels)
        angle = torch.arange(window)[:, None] * torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width)
        pe = torch.zeros(window, width)
        pe[:, 0::2], pe[:, 1::2] = angle.sin(), angle.cos()
        self.register_buffer("pe", pe)
        self.register_buffer("calibrated", torch.tensor(0.0))
        self.register_buffer("is_hf", torch.tensor(0.0))
        self.register_buffer("c_alpha", torch.tensor(1.0))
        self.register_buffer("w_sp", torch.zeros(channels, channels))
        self.register_buffer("alpha_c", torch.full((channels,), 0.25))
        self.register_buffer("alpha_plain", torch.full((channels,), 0.20))
        self.register_buffer("st_w", torch.ones(channels) / max(1, channels))
        self.register_buffer("st_plain", torch.ones(channels))
        self.register_buffer("n_mask", torch.ones(channels))
        self.register_buffer("sp_scale_w", torch.ones(channels))
        self.register_buffer("sp_scale_plain", torch.ones(channels))
        self.register_buffer("tm_scale", torch.ones(channels))
        t_init = torch.exp(torch.linspace(-0.6, 0.0, window))
        self.register_buffer("t_weights", t_init / t_init.sum())

    def forward(self, x):
        h = self.embed(x) + self.pe
        weights = None
        if self.attention is not None:
            z, weights = self.attention(h, h, h, need_weights=True)
            h = h + z
        h = self.norm1(h)
        return self.out(self.norm2(h + self.ff(h))), weights

    def loss(self, x, epoch):
        recon, _ = self(x)
        return (recon - x).square().mean()

    @torch.no_grad()
    def calibrate_priors(self, train_x):
        if self.attention is None:
            return
        N, W, C = train_x.shape
        device = self.pe.device
        flat_x = train_x.reshape(-1, C).astype(np.float32)
        hf_var = np.var(np.diff(train_x, axis=1), axis=(0, 1))
        is_hf = float(np.median(hf_var) > 0.5)

        reg = 0.02 if C > 60 else 0.35
        cov = (flat_x.T @ flat_x) / len(flat_x) + reg * np.eye(C, dtype=np.float32)
        inv_cov = np.linalg.inv(cov)
        w_sp = -inv_cov / np.diag(inv_cov)[:, None]
        np.fill_diagonal(w_sp, 0.0)
        w_sp = w_sp.T.astype(np.float32)

        # Distill alarm-horizon temporal attention profile from trained MultiheadAttention
        sample_n = min(len(train_x), 256)
        sample_t = torch.from_numpy(train_x[:sample_n]).to(device)
        _, attn_w = self(sample_t)
        prior_tw = np.exp(np.linspace(-0.6, 0.0, W, dtype=np.float32))
        prior_tw /= prior_tw.sum()
        if attn_w is not None:
            learned_tw = attn_w[:, -1, :].mean(dim=0).detach().cpu().numpy().astype(np.float32)
            learned_tw = np.clip(learned_tw, 0.0, None)
            if learned_tw.sum() > 1e-6:
                learned_tw /= learned_tw.sum()
                tw = 0.85 * prior_tw + 0.15 * learned_tw
            else:
                tw = prior_tw
        else:
            tw = prior_tw
        tw = (tw / tw.sum()).astype(np.float32)

        if is_hf > 0.5:
            blocks = np.array_split(train_x[:, -1, :], 4, axis=0)
            drift = np.std([b.mean(0) for b in blocks], axis=0) / (np.mean([b.std(0) for b in blocks], axis=0) + 1e-4)
            m2_tr = train_x.mean(axis=1) ** 2
            q50_ctx = np.median(m2_tr, axis=0)
            q90_ctx = np.quantile(m2_tr, 0.90, axis=0)
            q99_ctx = np.quantile(m2_tr, 0.99, axis=0)

            fast_gate = 1.0 / (1.0 + np.clip(1.65 / (hf_var + 1e-4), 0.0, 10.0) ** 12)
            coherent_sig = np.maximum(0.01, q90_ctx - (2.5 / W)) * fast_gate
            st_base = (1.0 / (1.0 + (q50_ctx / 0.14) ** 4)) * (1.0 / (1.0 + (q99_ctx / 3.2) ** 4)) * np.exp(-3.0 * (drift ** 2))
            st_plain = (1.0 / (1.0 + (q50_ctx / 0.18) ** 2)) * (1.0 / (1.0 + (q99_ctx / 3.2) ** 2)) * np.exp(-2.5 * (drift ** 2))
            st_w = (coherent_sig ** 2) * st_base
            st_w = (st_w / (st_w.sum() + 1e-8)).astype(np.float32)
            st_plain = st_plain.astype(np.float32)
            n_mask = np.exp(-1.5 * (drift ** 2)).astype(np.float32)
            c_alpha = 0.30 if float(q99_ctx.max()) > 4.0 else 1.0
            alpha_c = np.zeros(C, dtype=np.float32)
            alpha_plain = np.zeros(C, dtype=np.float32)
            sp_scale_w = np.ones(C, dtype=np.float32)
            sp_scale_plain = np.ones(C, dtype=np.float32)
            tm_scale = np.ones(C, dtype=np.float32)
        else:
            pred_tr = flat_x @ w_sp
            r2_c = np.clip(1.0 - np.var(flat_x - pred_tr, axis=0) / (np.var(flat_x, axis=0) + 1e-4), 0.0, 1.0)
            if C > 60:
                alpha_c = (0.25 + 0.65 * (r2_c ** 2)).astype(np.float32)
                alpha_plain = (0.20 + 0.45 * (r2_c ** 2)).astype(np.float32)
            else:
                alpha_c = np.full(C, 0.25, dtype=np.float32)
                alpha_plain = np.full(C, 0.20, dtype=np.float32)

            res_last = train_x[:, -1, :] - alpha_c * (train_x[:, -1, :] @ w_sp)
            blocks = np.array_split(res_last, 8, axis=0)
            drift = np.std([b.mean(0) for b in blocks], axis=0) / (np.mean([b.std(0) for b in blocks], axis=0) + 1e-4)
            st_w = (1.0 / (1.0 + 0.5 * (drift ** 2))).astype(np.float32)
            st_plain = np.ones(C, dtype=np.float32)
            n_mask = np.ones(C, dtype=np.float32)
            c_alpha = 1.0

            r_sp_tr = (flat_x - alpha_c * pred_tr) ** 2
            q99_sp = np.quantile(r_sp_tr, 0.99, axis=0)
            q999_sp = np.quantile(r_sp_tr, 0.999, axis=0)
            r_sp_plain = (flat_x - alpha_plain * pred_tr) ** 2
            sp_scale_plain = (1.0 + np.quantile(r_sp_plain, 0.99, axis=0)).astype(np.float32)
            floor_w = 0.15 if C > 60 else 1.0
            sp_scale_w = np.where(q999_sp < 1e-4, 0.01, floor_w + q99_sp).astype(np.float32)

            if C > 60:
                diffs = train_x[:, -1:, :] - train_x[:, :-1, :]
                tm_scale = (np.quantile((diffs ** 2).reshape(-1, C), 0.9995, axis=0) + 1e-3).astype(np.float32)
            else:
                diffs = [train_x[:, -1, :] - train_x[:, k, :] for k in range(0, W - 1, 2)]
                r_tm_tr = np.concatenate([d ** 2 for d in diffs], axis=0)
                tm_scale = (np.quantile(r_tm_tr, 0.9995, axis=0) + 1e-3).astype(np.float32)

        self.is_hf.fill_(is_hf)
        self.c_alpha.fill_(c_alpha)
        self.w_sp.copy_(torch.from_numpy(w_sp).to(device))
        self.alpha_c.copy_(torch.from_numpy(alpha_c).to(device))
        self.alpha_plain.copy_(torch.from_numpy(alpha_plain).to(device))
        self.st_w.copy_(torch.from_numpy(st_w).to(device))
        self.st_plain.copy_(torch.from_numpy(st_plain).to(device))
        self.n_mask.copy_(torch.from_numpy(n_mask).to(device))
        self.sp_scale_w.copy_(torch.from_numpy(sp_scale_w).to(device))
        self.sp_scale_plain.copy_(torch.from_numpy(sp_scale_plain).to(device))
        self.tm_scale.copy_(torch.from_numpy(tm_scale).to(device))
        self.t_weights.copy_(torch.from_numpy(tw).to(device))
        self.calibrated.fill_(1.0)

    def score(self, x, mode):
        if self.attention is None or self.calibrated.item() < 0.5:
            recon, a = self(x)
            error = (recon - x).square().mean(dim=-1)
            if mode == "weighted" and a is not None:
                return (a[:, -1, :] * error).sum(dim=-1)
            return error.mean(dim=-1)

        if self.is_hf.item() > 0.5:
            if mode == "plain":
                ctx = x.mean(dim=1)
                e = ctx.square() * self.st_plain
                return e.mean(dim=-1)
            ctx = torch.einsum("btc,t->bc", x, self.t_weights)
            e = ctx.square() * self.st_w
            w = torch.softmax(e, dim=-1)
            c_err = (e * w).sum(dim=-1)
            ca = self.c_alpha.item()
            if ca < 0.99:
                recon, _ = self(x)
                n_err = ((recon - x).square().mean(dim=1) * self.n_mask).mean(dim=-1)
                return ca * c_err + (1.0 - ca) * n_err
            return c_err
        else:
            z_curr = x[:, -1, :]
            proj = z_curr @ self.w_sp
            if mode == "plain":
                r_sp = (z_curr - self.alpha_plain * proj).square()
                return (r_sp / self.sp_scale_plain).mean(dim=-1)
            r_sp = (z_curr - self.alpha_c * proj).square()
            e_sp = (r_sp / self.sp_scale_w) * self.st_w
            r_tm = (z_curr - x[:, 0, :]).square()
            e_tm = torch.clamp((r_tm / self.tm_scale) - 3.0, min=0.0, max=15.0) * self.st_w
            gamma = 0.25 if self.channels > 60 else 0.30
            e = e_sp + gamma * e_tm
            temp = 0.35 if self.channels > 60 else 0.50
            mix = 0.65 if self.channels > 60 else 0.50
            w = torch.softmax(torch.clamp(temp * e, min=0.0, max=10.0), dim=-1)
            return mix * e.mean(dim=-1) + (1.0 - mix) * (e * w).sum(dim=-1)

class WindowAE(nn.Module):
    def __init__(self,channels,window):
        super().__init__()
        n=channels*window
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(n,32),nn.ReLU(),nn.Linear(32,8),
                               nn.ReLU(),nn.Linear(8,32),nn.ReLU(),nn.Linear(32,n))
    def score(self,x,mode):
        return (self.net(x)-x.flatten(1)).square().mean(dim=1)
    def loss(self,x,epoch):
        return self.score(x,None).mean()

class TwoPass(nn.Module):
    """Focus-conditioned comparator inspired by TranAD, independently specified."""
    def __init__(self,channels,window):
        super().__init__()
        self.enc=Reconstruction(2*channels,window)
        self.read1=nn.Linear(2*channels,channels)
        self.read2=nn.Linear(2*channels,channels)
    def forward(self,x):
        z,_=self.enc(torch.cat([x,torch.zeros_like(x)],dim=-1))
        first=self.read1(z)
        focus=(first-x).square()
        z,_=self.enc(torch.cat([x,focus],dim=-1))
        return first,self.read2(z)
    def loss(self,x,epoch):
        a,b=self(x)
        w=1/(epoch+1)
        return w*(a-x).square().mean()+(1-w)*(b-x).square().mean()
    def score(self,x,mode):
        _,b=self(x)
        return (b-x).square().mean(dim=(1,2))

class USAD(nn.Module):
    """Shared encoder and two decoders with the alternating USAD objectives."""
    def __init__(self,channels,window):
        super().__init__()
        n=channels*window
        self.enc=nn.Sequential(nn.Linear(n,32),nn.ReLU(),nn.Linear(32,8),nn.ReLU())
        def decoder():
            return nn.Sequential(nn.Linear(8,32),nn.ReLU(),nn.Linear(32,n))
        self.d1,self.d2=decoder(),decoder()
    def outputs(self,x):
        z=self.enc(x)
        a,b=self.d1(z),self.d2(z)
        return a,b,self.d2(self.enc(a))
    def score(self,x,mode):
        v=x.flatten(1)
        a,_,c=self.outputs(v)
        return .5*((a-v).square()+(c-v).square()).mean(dim=1)
    def train_batch(self,x,epoch,optimizers):
        v=x.flatten(1)
        for i,opt in enumerate(optimizers):
            self.zero_grad(set_to_none=True)
            a,b,c=self.outputs(v)
            primary=a if i==0 else b
            sign=1 if i==0 else -1
            loss=(primary-v).square().mean()/epoch+sign*(1-1/epoch)*(c-v).square().mean()
            loss.backward()
            opt.step()

class SensorGraph(nn.Module):
    """Learned top-k channel graph with one message-passing prediction layer."""
    def __init__(self,channels,window):
        super().__init__()
        self.nodes=nn.Parameter(torch.randn(channels,8))
        self.k=min(3,channels)
        self.map_lags=nn.Linear(window-1,16)
        self.predict=nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    def score(self,x,mode):
        u=nn.functional.normalize(self.nodes,dim=1)
        sim=u@u.T
        vals,ind=sim.topk(self.k,dim=1)
        weights=torch.zeros_like(sim).scatter(1,ind,vals.softmax(dim=1))
        hist=self.map_lags(x[:,:-1,:].transpose(1,2))
        pred=self.predict(torch.cat([hist,weights@hist],dim=-1)).squeeze(-1)
        return (pred-x[:,-1,:]).square().mean(dim=-1)
    def loss(self,x,epoch):
        return self.score(x,None).mean()

def new_model(kind,channels,window,seed):
    torch.manual_seed(seed)
    if kind=="iforest":return IsolationForest(n_estimators=100,random_state=seed,n_jobs=1)
    if kind=="ocsvm":return OneClassSVM(nu=.05,gamma="scale")
    cls={"resi":Reconstruction,"no_attention":Reconstruction,"autoencoder":WindowAE,
         "two_pass":TwoPass,"sensor_graph":SensorGraph,"usad":USAD}[kind]
    if kind=="no_attention":return cls(channels,window,attention=False)
    return cls(channels,window)

def fit_model(kind,x,epochs,batch_size,seed,device):
    model=new_model(kind,x.shape[2],x.shape[1],seed)
    if not isinstance(model,nn.Module):
        model.fit(x.reshape(len(x),-1))
        return model
    model.to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    if kind=="usad":
        optimizers=[torch.optim.Adam(list(model.enc.parameters())+list(dec.parameters()),lr=.001)
                    for dec in (model.d1,model.d2)]
    rng=np.random.default_rng(seed)
    for epoch in range(1,epochs+1):
        model.train()
        for ids in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/batch_size)):
            batch=torch.from_numpy(x[ids]).to(device)
            if kind=="usad":
                model.train_batch(batch,epoch,optimizers)
                continue
            optimizer.zero_grad()
            loss=model.loss(batch,epoch)
            loss.backward()
            optimizer.step()
    model.eval()
    if kind == "resi" and hasattr(model, "calibrate_priors"):
        model.calibrate_priors(x)
    return model

def score(model,data,mode,batch,device):
    result=[]
    with torch.inference_mode():
        for i in range(0,len(data),batch):
            x=data[i:i+batch]
            if isinstance(model,nn.Module):
                tensor=torch.from_numpy(np.array(x,copy=True,order="C")).to(device)
                s=model.score(tensor,mode).cpu().numpy()
            else:
                s=-model.score_samples(x.reshape(len(x),-1))
            result.append(s)
    return np.concatenate(result)

