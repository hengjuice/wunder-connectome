"""Does rescaling predictions by a local volatility/activity proxy raise WP?

Predictions from one checkpoint on a validation subset; p' = p * (s_t / mean s)^gamma, with s_t a causal
EMA of either |p| or the mean |row-to-row price-ladder change| of i0. gamma is fit on one half
and scored on the other.

    uv run python research/vol_probe.py runs/pearson_ft/best.pt
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
torch.set_num_threads(2)
from connectome.data import load, mask_for
from connectome.models import build_model
from utils import weighted_pearson

ck = sys.argv[1]
a = torch.load(ck, weights_only=False)["args"]
model = build_model("gru", 128, 2, init=ck, aux_dim=112 if a.get("aux_weight", 0) > 0 else 0).eval()
X, Y, M = load("valid")
idx = np.sort(np.random.default_rng(3).choice(len(X), 384, replace=False))
P, ACT, Yy, Mm = [], [], [], []
with torch.no_grad():
    for b in range(0, len(idx), 16):
        ii = idx[b:b + 16]
        x = np.asarray(X[ii], dtype=np.float32)
        p = model(torch.from_numpy(x))[0].numpy()
        for j, i in enumerate(ii):
            d = np.abs(np.diff(x[j][:, :22], axis=0, prepend=x[j][:1, :22])).mean(1)
            ACT.append(d); P.append(p[j]); Yy.append(np.asarray(Y[i])); Mm.append(mask_for(M, [i])[0])
        print(b + len(ii), flush=True)
P, ACT, Yy, Mm = map(np.stack, (P, ACT, Yy, Mm))


def ema(v, h):  # causal EMA along axis 1
    return pd.DataFrame(v.T).ewm(halflife=h).mean().to_numpy().T


def score(Pp, sl):
    return np.mean([weighted_pearson(Yy[sl][..., k][Mm[sl]], Pp[sl][..., k][Mm[sl]]) for k in range(2)])


n = len(idx); A_, B_ = slice(0, n // 2), slice(n // 2, n)
print(f"baseline  A {score(P, A_):.4f}  B {score(P, B_):.4f}  full {score(P, slice(0, n)):.4f}")
proxies = {"ema|p| h=200": np.stack([ema(np.abs(P[..., k]), 200) for k in range(2)], -1),
           "act h=50": np.repeat(ema(ACT, 50)[..., None], 2, -1),
           "act h=400": np.repeat(ema(ACT, 400)[..., None], 2, -1)}
for name, s in proxies.items():
    s = s / s[Mm].mean(0)
    for g in [-0.5, -0.25, 0.25, 0.5, 1.0]:
        Pp = P * np.clip(s, 1e-3, None) ** g
        print(f"{name:14s} gamma {g:+.2f}  A {score(Pp, A_):.4f}  B {score(Pp, B_):.4f}  full {score(Pp, slice(0, n)):.4f}", flush=True)
