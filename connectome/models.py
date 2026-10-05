"""Sequence models. Each takes raw (B, T, 112) features and an optional carried state."""
import numpy as np
import torch
from scipy.signal import lfilter
from torch import nn

from connectome.baseline_torch import BaselineGRU

N_RAW = 112


class EMAFeatures:
    """Exponential moving averages of the raw features at several half-lives.

    Emits [x, (ema_h - x - mu) / sd for each h]. The raw block is left
    untouched so baseline weights still apply to it. The recursion is
    e_t = a*e_{t-1} + (1-a)*x_t with e_0 = x_0, which the numpy solution
    reproduces one row at a time.
    """

    def __init__(self, halflives, mu=None, sd=None):
        self.halflives = list(halflives)
        self.decay = [0.5 ** (1.0 / h) for h in self.halflives]
        k = len(self.halflives) * N_RAW
        self.mu = np.zeros(k, np.float32) if mu is None else np.asarray(mu, np.float32)
        self.sd = np.ones(k, np.float32) if sd is None else np.asarray(sd, np.float32)

    @property
    def dim(self):
        return N_RAW * (1 + len(self.halflives))

    def __call__(self, x, state=None):
        """x: (B, T, 112) float32 numpy. state: (H, B, 112) previous EMAs or None."""
        if not self.halflives:
            return x, None
        if state is None:
            state = np.repeat(x[None, :, 0], len(self.halflives), axis=0)
        blocks, new_state = [x], []
        for i, a in enumerate(self.decay):
            zi = (a * state[i])[:, None, :]  # lfilter state for y[0] = (1-a)x0 + a*e_prev
            e, _ = lfilter([1 - a], [1, -a], x, axis=1, zi=zi)
            e = e.astype(np.float32)
            blocks.append(e - x)
            new_state.append(e[:, -1])
        f = np.concatenate(blocks, axis=-1)
        f[..., N_RAW:] = np.clip((f[..., N_RAW:] - self.mu) / self.sd, -5.0, 5.0)
        return f, np.stack(new_state)

    def fit_stats(self, X, n_seqs=16, seed=0):
        idx = np.sort(np.random.default_rng(seed).choice(len(X), n_seqs, replace=False))
        f, _ = EMAFeatures(self.halflives)(np.asarray(X[idx], dtype=np.float32))
        extra = f[:, 99:, N_RAW:].reshape(-1, f.shape[-1] - N_RAW)
        self.mu, self.sd = extra.mean(0).astype(np.float32), (extra.std(0) + 1e-4).astype(np.float32)


class LadderFeatures:
    """Structure-derived streaming features (see research/feature_probe2.py).

    Per row: cumulative and EMA-smoothed price-ladder factors (PCA of i0 price
    changes), price-change activity EMAs, rows since the last ladder change, the
    fraction of i0 ladder columns equal to i1's (raw and EMAs), and sentinel
    flags/EMA for a5..a7. All are causal and carry O(1) state across chunks.
    """
    NPC = 3
    FLOW_H = (25.0, 400.0)
    ACT_H = (5.0, 25.0, 100.0, 400.0)
    SAME_H = (25.0, 400.0)
    SENT_H = 100.0

    def __init__(self, W=None, mu=None, sd=None):
        self.W = np.zeros((22, self.NPC), np.float32) if W is None else np.asarray(W, np.float32)
        k = self.dim
        self.mu = np.zeros(k, np.float32) if mu is None else np.asarray(mu, np.float32)
        self.sd = np.ones(k, np.float32) if sd is None else np.asarray(sd, np.float32)

    @property
    def dim(self):
        return self.NPC * (1 + len(self.FLOW_H)) + len(self.ACT_H) + 1 + 1 + len(self.SAME_H) + 3 + 3

    @staticmethod
    def _ema(z, h, e_prev):
        """EMA over axis 1 of (B, T, k), e_0 = z_0 on the first chunk. Returns (ema, last)."""
        a = 0.5 ** (1.0 / h)
        if e_prev is None:
            e_prev = z[:, 0]
        e, _ = lfilter([1 - a], [1, -a], z, axis=1, zi=(a * e_prev)[:, None, :])
        e = e.astype(np.float32)
        return e, e[:, -1]

    def raw(self, x, state=None):
        B, T, _ = x.shape
        st = state or {}
        prev = st.get("prev", x[:, 0, :22])
        ladder = x[:, :, :22]
        dp = np.diff(ladder, axis=1, prepend=prev[:, None, :])
        f = dp @ self.W
        cum = np.cumsum(f, axis=1) + st.get("cum", np.zeros((B, self.NPC), np.float32))[:, None, :]
        out = [cum]
        new = {"prev": ladder[:, -1], "cum": cum[:, -1]}
        for h in self.FLOW_H:
            e, new[f"flow{h}"] = self._ema(f, h, st.get(f"flow{h}"))
            out.append(e * h)
        chg = (dp != 0).any(2).astype(np.float32)
        for h in self.ACT_H:
            e, new[f"act{h}"] = self._ema(chg[..., None], h, st.get(f"act{h}"))
            out.append(e)
        idx = np.arange(T)[None, :]
        last = np.maximum.accumulate(np.where(chg > 0, idx, -1), axis=1)
        since_prev = st.get("since", np.full((B,), -1.0, np.float32))[:, None]
        since = np.where(last >= 0, idx - last, since_prev + idx + 1)
        new["since"] = since[:, -1].astype(np.float32)
        out.append(np.log1p(since)[..., None].astype(np.float32))
        same = (ladder == x[:, :, 52:74]).mean(2).astype(np.float32)[..., None]
        out.append(same)
        for h in self.SAME_H:
            e, new[f"same{h}"] = self._ema(same, h, st.get(f"same{h}"))
            out.append(e)
        sent = (x[:, :, 109:112] < -5.19).astype(np.float32)
        out.append(sent)
        e, new["sent"] = self._ema(sent, self.SENT_H, st.get("sent"))
        out.append(e)
        return np.concatenate(out, axis=-1).astype(np.float32), new

    def __call__(self, x, state=None):
        f, new = self.raw(x, state)
        return np.clip((f - self.mu) / self.sd, -5.0, 5.0), new

    def fit(self, X, n_pca=100, n_stats=16, seed=0):
        rng = np.random.default_rng(seed)
        d = np.concatenate([np.diff(np.asarray(X[i][:, :22], np.float32), axis=0)
                            for i in np.sort(rng.choice(len(X), n_pca, replace=False))])
        d = d[(d != 0).any(1)]
        s = d.std(0) + 1e-6
        _, _, vt = np.linalg.svd((d - d.mean(0)) / s, full_matrices=False)
        self.W = (vt[:self.NPC] / s).T.astype(np.float32)
        idx = np.sort(rng.choice(len(X), n_stats, replace=False))
        f, _ = self.raw(np.asarray(X[idx], dtype=np.float32))
        f = f[:, 99:].reshape(-1, self.dim)
        self.mu, self.sd = f.mean(0).astype(np.float32), (f.std(0) + 1e-4).astype(np.float32)


class GRUModel(nn.Module):
    def __init__(self, hidden=128, layers=2, halflives=(), ladder=False, aux_dim=0, slow_k=0, slow_hidden=32, aux_multi=0):
        super().__init__()
        self.features = EMAFeatures(halflives)
        self.ladder = LadderFeatures() if ladder else None
        dim = self.features.dim + (self.ladder.dim if ladder else 0)
        self.gru = nn.GRU(dim, hidden, num_layers=layers, batch_first=True)
        # Optional slow branch: a small GRU over block means of the raw rows, updated every
        # `slow_k` rows. Its latest completed block output is held constant for the next block.
        self.slow_k, self.slow_hidden = slow_k, (slow_hidden if slow_k else 0)
        if slow_k:
            self.slow = nn.GRU(N_RAW, slow_hidden, batch_first=True)
        self.head = nn.Linear(hidden + self.slow_hidden, 2)
        # Training-only auxiliary head: predicts standardized future feature changes.
        self.aux_head = nn.Linear(hidden, aux_dim) if aux_dim else None
        if aux_dim:
            self.register_buffer("aux_sd", torch.ones(aux_dim))
        # Training-only multi-horizon head: standardized future i0 price-ladder changes, one block per horizon.
        self.aux_multi_head = nn.Linear(hidden, aux_multi) if aux_multi else None
        if aux_multi:
            self.register_buffer("aux_multi_sd", torch.ones(aux_multi))

    def fit_aux_multi_sd(self, X, horizons, n_seqs=16, seed=0):
        idx = np.sort(np.random.default_rng(seed).choice(len(X), n_seqs, replace=False))
        x = np.asarray(X[idx][:, :, :22], dtype=np.float32)
        sd = [(x[:, h:] - x[:, :-h]).reshape(-1, 22).std(0) + 1e-3 for h in horizons]
        self.aux_multi_sd.copy_(torch.from_numpy(np.concatenate(sd)))

    def fit_aux_sd(self, X, h, n_seqs=16, seed=0):
        idx = np.sort(np.random.default_rng(seed).choice(len(X), n_seqs, replace=False))
        x = np.asarray(X[idx], dtype=np.float32)
        d = (x[:, h:] - x[:, :-h]).reshape(-1, x.shape[-1])
        self.aux_sd.copy_(torch.from_numpy(d.std(0) + 1e-3))

    def forward(self, x, state=None, aux=False):
        h, ema, lad, slow = state if state is not None else (None, None, None, None)
        xn = x.numpy()
        f, ema = self.features(xn, ema)
        if self.ladder is not None:
            g, lad = self.ladder(xn, lad)
            f = np.concatenate([f, g], axis=-1)
        out, h = self.gru(torch.from_numpy(f), h)
        head_in = out
        if self.slow_k:
            k = self.slow_k
            B, T, _ = x.shape
            if T % k:
                raise ValueError(f"sequence chunk length {T} must be a multiple of slow_k={k}")
            hs, last = slow if slow is not None else (None, x.new_zeros(B, 1, self.slow_hidden))
            so, hs = self.slow(x.reshape(B, T // k, k, N_RAW).mean(2), hs)
            held = torch.cat([last, so[:, :-1]], 1).repeat_interleave(k, dim=1)
            head_in = torch.cat([out, held], -1)
            slow = (hs, so[:, -1:])
        if aux:
            outs = (self.head(head_in), self.aux_head(out) if self.aux_head is not None else None)
            if self.aux_multi_head is not None:
                outs += (self.aux_multi_head(out),)
            return outs, (h, ema, lad, slow)
        return self.head(head_in), (h, ema, lad, slow)

    @staticmethod
    def detach_state(state):
        h, ema, lad, slow = state
        if slow is not None:
            slow = (slow[0].detach(), slow[1].detach())
        return h.detach(), ema, lad, slow

    def extra_state(self):
        return {"halflives": self.features.halflives, "mu": self.features.mu, "sd": self.features.sd}


def load_compatible(model, sd):
    """Load `sd`, allowing only the training-only aux_* and optional slow.* parameters to be absent.

    A wider head (slow-branch inputs) is filled from a narrower one with zero columns,
    so the model starts out computing exactly what the checkpoint did.
    """
    hw = sd.get("head.weight")
    if hw is not None and hw.shape[1] < model.head.in_features:
        sd = dict(sd)
        sd["head.weight"] = torch.cat([hw, hw.new_zeros(hw.shape[0], model.head.in_features - hw.shape[1])], 1)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = ([k for k in missing if not k.startswith(("aux_", "slow."))]
           + [k for k in unexpected if not k.startswith("aux_")])
    if bad:
        raise RuntimeError(f"incompatible state dict: {bad}")


class MaskNet(nn.Module):
    """Causal GRU predicting the (valid-only) is_scored flag from the feature history (research/mask_gru.py)."""

    def __init__(self, hidden=64):
        super().__init__()
        self.gru = nn.GRU(N_RAW, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x, h=None):
        o, h = self.gru(x, h)
        return self.out(o).squeeze(-1), h


def widen_state_dict(sd, h_old, h_new, layers, std=0.02, seed=0):
    """Function-preserving widening of a stacked GRU + linear head from `h_old` to `h_new` hidden units.

    Old units keep their weights and ignore the new units (zero old<-new weights), so the widened
    network computes exactly what the original did. New units get small random incoming weights so
    they can start to learn; their outgoing weights start at zero and grow through gradients.
    """
    g = torch.Generator().manual_seed(seed)
    out = dict(sd)

    def gates(w_old, cols_old, cols_new, new_in_std=True):
        # w_old: (3*h_old, cols_old) -> (3*h_new, cols_new); old<-old copied, old<-new zero, new rows random
        w = torch.randn(3 * h_new, cols_new, generator=g) * std
        for k in range(3):
            w[k * h_new:k * h_new + h_old] = 0
            w[k * h_new:k * h_new + h_old, :cols_old] = w_old[k * h_old:(k + 1) * h_old]
        return w

    def bias(b_old):
        b = torch.zeros(3 * h_new)
        for k in range(3):
            b[k * h_new:k * h_new + h_old] = b_old[k * h_old:(k + 1) * h_old]
        return b

    for l in range(layers):
        w_ih = sd[f"gru.weight_ih_l{l}"]
        n_in = w_ih.shape[1]
        cols_new = n_in if l == 0 else h_new
        out[f"gru.weight_ih_l{l}"] = gates(w_ih, n_in, cols_new)
        out[f"gru.weight_hh_l{l}"] = gates(sd[f"gru.weight_hh_l{l}"], h_old, h_new)
        out[f"gru.bias_ih_l{l}"] = bias(sd[f"gru.bias_ih_l{l}"])
        out[f"gru.bias_hh_l{l}"] = bias(sd[f"gru.bias_hh_l{l}"])
    hw = sd["head.weight"]
    out["head.weight"] = torch.cat([hw[:, :h_old], hw.new_zeros(hw.shape[0], h_new - h_old)], 1)
    return out


def build_model(arch, hidden, layers, init=None, halflives=(), X_stats=None, ladder=False, aux_dim=0,
                slow_k=0, slow_hidden=32, aux_multi=0):
    if arch != "gru":
        raise ValueError(f"unknown arch {arch}")
    model = GRUModel(hidden, layers, halflives, ladder, aux_dim, slow_k, slow_hidden, aux_multi)
    if halflives and X_stats is not None:
        model.features.fit_stats(X_stats)
    if ladder and X_stats is not None:
        model.ladder.fit(X_stats)
    if init == "baseline":
        sd = BaselineGRU.from_onnx().state_dict()
        w = sd["gru.weight_ih_l0"]
        dim = model.gru.weight_ih_l0.shape[1]
        if w.shape[1] != dim:
            # New input columns start at zero: the model begins as the baseline.
            pad = torch.zeros(w.shape[0], dim - w.shape[1])
            sd["gru.weight_ih_l0"] = torch.cat([w, pad], 1)
        load_compatible(model, sd)
    elif init:
        ckpt = torch.load(init, weights_only=False)
        sd = ckpt["state_dict"]
        if ckpt["args"]["hidden"] < hidden:
            sd = widen_state_dict(sd, ckpt["args"]["hidden"], hidden, layers)
        load_compatible(model, sd)
        if "features" in ckpt:
            model.features = EMAFeatures(**ckpt["features"])
        if ckpt.get("ladder") and model.ladder is not None:
            model.ladder = LadderFeatures(**ckpt["ladder"])
    return model
