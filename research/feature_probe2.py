"""Do structure-derived features (price-ladder factor, change flags, i1==i0 regime,
sentinel flags) add linear signal beyond raw + EMA/flow features?

Same ridge probe as feature_probe.py. Also checks PCA of i0 price-ladder changes is
stable across disjoint train subsets.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from connectome.data import load
from utils import weighted_pearson

HALFLIVES = [5, 25, 100, 400, 1600]
NPC = 3
Xtr, Ytr, _ = load("train")
rng = np.random.default_rng(0)


def price_diffs(idx):
    return np.concatenate([np.diff(np.asarray(Xtr[i][:, :22], np.float32), axis=0) for i in idx])


# --- PCA of ladder changes, stability check on two disjoint subsets ---
perm = rng.permutation(10607)
sets = [perm[:100], perm[100:200]]
comps = []
for s in sets:
    d = price_diffs(s)
    d = d[(d != 0).any(1)]
    sd = d.std(0)
    u, sv, vt = np.linalg.svd((d - d.mean(0)) / sd, full_matrices=False)
    ev = sv ** 2 / (sv ** 2).sum()
    print("explained var first 5 PCs:", ev[:5].round(3))
    comps.append((vt[:NPC] / sd, d.mean(0)))   # loadings on raw diffs
for k in range(NPC):
    a, b = comps[0][0][k], comps[1][0][k]
    print(f"PC{k+1} cosine between subsets: {abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b):.3f}")
W = comps[0][0].T.astype(np.float32)   # (22, NPC)


def ewm(a, h):
    return pd.DataFrame(a).ewm(halflife=h, adjust=True).mean().to_numpy(np.float32)


def old_feats(x):
    df = pd.DataFrame(x); d = df.diff().fillna(0)
    out = [x]
    for h in HALFLIVES:
        out.append(df.ewm(halflife=h, adjust=True).mean().to_numpy(np.float32) - x)
    for h in HALFLIVES:
        out.append(d.ewm(halflife=h, adjust=True).mean().to_numpy(np.float32) * h)
    return np.concatenate(out, 1)


def new_feats(x):
    T = len(x)
    dp = np.diff(x[:, :22], axis=0, prepend=x[:1, :22])
    f = dp @ W                                        # ladder-shift factors (T, NPC)
    out = [np.cumsum(f, 0)]                           # factor "level"
    for h in HALFLIVES:
        out.append(ewm(f, h) * h)                     # factor flow
    chg = (dp != 0).any(1).astype(np.float32)[:, None]
    for h in HALFLIVES[:4]:
        out.append(ewm(chg, h))                       # activity
    last = np.maximum.accumulate(np.where(chg[:, 0] > 0, np.arange(T), 0))
    out.append(np.log1p(np.arange(T) - last).astype(np.float32)[:, None])   # rows since change
    same = (x[:, :22] == x[:, 52:74]).mean(1).astype(np.float32)[:, None]   # i1==i0 regime
    out += [same, ewm(same, 25), ewm(same, 400)]
    sent = (x[:, 109:112] < -5.19).astype(np.float32)
    out += [sent, ewm(sent, 100)]
    return np.concatenate(out, 1)


def collect(split, idx, kind, stride):
    X, Y, M = load(split)
    fs, ys, ms = [], [], []
    for i in idx:
        x = np.asarray(X[i], dtype=np.float32)
        parts = []
        if kind in ("raw", "raw+new"): parts.append(x)
        if kind in ("old", "old+new"): parts.append(old_feats(x))
        if kind.endswith("+new"): parts.append(new_feats(x))
        f = np.concatenate(parts, 1)
        m = np.asarray(M[i]) if M is not None else np.arange(20000) >= 99
        sel = np.arange(99, 20000, stride) if M is None else np.arange(20000)
        fs.append(f[sel]); ys.append(np.asarray(Y[i])[sel]); ms.append(m[sel])
    return np.concatenate(fs), np.concatenate(ys), np.concatenate(ms)


tr = rng.choice(10607, 150, replace=False)
va = rng.choice(1873, 80, replace=False)
for kind in ["raw", "raw+new", "old", "old+new"]:
    F, Yt, _ = collect("train", tr, kind, stride=5)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = (F - mu) / sd
    yc = np.clip(Yt, -2, 2); w = np.abs(yc)
    Fv, Yv, Mv = collect("valid", va, kind, stride=1)
    Av = (Fv[Mv] - mu) / sd
    scores = []
    for k in range(2):
        Aw = A * np.sqrt(w[:, k:k + 1])
        G = Aw.T @ Aw + 10.0 * len(A) / 1000 * np.eye(A.shape[1])
        beta = np.linalg.solve(G, Aw.T @ (np.sqrt(w[:, k]) * yc[:, k]))
        scores.append(weighted_pearson(Yv[Mv][:, k], Av @ beta))
    print(f"{kind:8s} dims {A.shape[1]:5d}  WP t0 {scores[0]:.4f} t1 {scores[1]:.4f} mean {np.mean(scores):.4f}", flush=True)
