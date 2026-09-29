"""Do long-memory aggregates (EMAs of levels and of 1-step changes) add linear signal?

Ridge regression on a train subset, global WP on a valid subset. A crude probe:
if EMAs help a linear model a lot, they are worth feeding the GRU explicitly.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from connectome.data import load
from utils import GlobalAccumulator, weighted_pearson

HALFLIVES = [5, 25, 100, 400, 1600]


def feats(x, kind):
    """x: (20000, 112) float32 for one sequence -> feature matrix."""
    df = pd.DataFrame(x)
    out = [x]
    if kind in ("ema", "ema+flow", "ema+flow+x"):
        for h in HALFLIVES:
            out.append(df.ewm(halflife=h, adjust=True).mean().to_numpy(np.float32) - x)
    if kind in ("ema+flow", "ema+flow+x"):
        d = df.diff().fillna(0)
        for h in HALFLIVES:
            out.append(d.ewm(halflife=h, adjust=True).mean().to_numpy(np.float32) * h)
    if kind == "ema+flow+x":
        # cross-instrument: i0 minus i1 for the matched book/trade columns
        spread = x[:, :52] - x[:, 52:104]
        out.append(spread)
        out.append(pd.DataFrame(spread).ewm(halflife=100).mean().to_numpy(np.float32) - spread)
    return np.concatenate(out, 1)


def collect(split, idx, kind, stride):
    X, Y, M = load(split)
    fs, ys, ms = [], [], []
    for i in idx:
        f = feats(np.asarray(X[i], dtype=np.float32), kind)
        m = np.asarray(M[i]) if M is not None else np.arange(20000) >= 99
        sel = np.arange(99, 20000, stride) if M is None else np.arange(20000)
        fs.append(f[sel]); ys.append(np.asarray(Y[i])[sel]); ms.append(m[sel])
    return np.concatenate(fs), np.concatenate(ys), np.concatenate(ms)


rng = np.random.default_rng(0)
tr = rng.choice(10607, 150, replace=False)
va = rng.choice(1873, 80, replace=False)
for kind in ["raw", "ema", "ema+flow", "ema+flow+x"]:
    F, Yt, _ = collect("train", tr, kind, stride=5)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = (F - mu) / sd
    yc = np.clip(Yt, -2, 2); w = np.abs(yc)
    scores = []
    Fv, Yv, Mv = collect("valid", va, kind, stride=1)
    Av = (Fv[Mv] - mu) / sd
    for k in range(2):
        # Weighted ridge, weights |y| to match the metric.
        Aw = A * np.sqrt(w[:, k:k + 1])
        G = Aw.T @ Aw + 10.0 * len(A) / 1000 * np.eye(A.shape[1])
        beta = np.linalg.solve(G, Aw.T @ (np.sqrt(w[:, k]) * yc[:, k]))
        scores.append(weighted_pearson(Yv[Mv][:, k], Av @ beta))
    print(f"{kind:12s} dims {A.shape[1]:5d}  WP t0 {scores[0]:.4f} t1 {scores[1]:.4f} mean {np.mean(scores):.4f}", flush=True)
