"""Does blending the fine-tuned GRU with a linear EMA model beat the GRU alone?

Offline probe: GRU predictions come from a checkpoint, the linear model is a
|y|-weighted ridge on [x, EMA_h(x) - x] (the feature_probe 'ema' set). Blend
weights are fit on one half of the validation subset and scored on the other.

    uv run python research/blend_probe.py --ckpt runs/ft_baseline/best.pt
"""
import argparse, os, sys, time
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, ".")
import numpy as np, pandas as pd, torch
from connectome.data import load, mask_for
from connectome.models import build_model
from utils import weighted_pearson

HALFLIVES = [5, 25, 100, 400, 1600]


def feats(x):
    df = pd.DataFrame(x)
    return np.concatenate([x] + [df.ewm(halflife=h, adjust=True).mean().to_numpy(np.float32) - x
                                 for h in HALFLIVES], 1)


def wls(A, y, w, lam):
    Aw = A * np.sqrt(w)[:, None]
    G = Aw.T @ Aw + lam * np.eye(A.shape[1])
    return np.linalg.solve(G, Aw.T @ (np.sqrt(w) * y))


def wp(y, p, m):
    return weighted_pearson(y[m], p[m])


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/ft_baseline/best.pt")
ap.add_argument("--train-seqs", type=int, default=200)
ap.add_argument("--val-seqs", type=int, default=256)
args = ap.parse_args()
torch.set_num_threads(2)
t0 = time.time()

# --- linear model on EMA features
Xt, Yt, _ = load("train")
tr = np.sort(np.random.default_rng(1).choice(len(Xt), args.train_seqs, replace=False))
F, Y = [], []
for i in tr:
    f = feats(np.asarray(Xt[i], dtype=np.float32))[99::8]
    F.append(f); Y.append(np.clip(np.asarray(Yt[i])[99::8], -2, 2))
F, Y = np.concatenate(F), np.concatenate(Y)
mu, sd = F.mean(0), F.std(0) + 1e-6
A = (F - mu) / sd
beta = np.stack([wls(A, Y[:, k], np.abs(Y[:, k]), 10.0 * len(A) / 1000) for k in range(2)], 1)
del F, A
print(f"linear fit done {time.time() - t0:.0f}s", flush=True)

# --- predictions on the validation subset (same subset as evaluate(seed=0))
Xv, Yv, Mv = load("valid")
idx = np.sort(np.random.default_rng(0).choice(len(Xv), args.val_seqs, replace=False))
model = build_model("gru", 128, 2, init=args.ckpt)
model.eval()
G, L, Yy, Mm = [], [], [], []
with torch.no_grad():
    for b in range(0, len(idx), 16):
        ii = idx[b:b + 16]
        x = np.asarray(Xv[ii], dtype=np.float32)
        p = model(torch.from_numpy(x))[0].numpy()
        for j, i in enumerate(ii):
            G.append(p[j]); Yy.append(np.asarray(Yv[i])); Mm.append(np.asarray(mask_for(Mv, [i])[0]))
            L.append(((feats(x[j]) - mu) / sd) @ beta)
        print(f"val {b + len(ii)}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
G, L, Yy, Mm = map(np.stack, (G, L, Yy, Mm))


def score(P, sl):
    return np.mean([wp(Yy[sl][..., k], P[sl][..., k], Mm[sl]) for k in range(2)])


n = len(idx)
A_, B_ = slice(0, n // 2), slice(n // 2, n)
print("corr(gru, lin) on scored rows:",
      [round(float(np.corrcoef(G[Mm][:, k], L[Mm][:, k])[0, 1]), 3) for k in range(2)])
for name, P in [("gru", G), ("linear", L)]:
    print(f"{name:8s} full {score(P, slice(0, n)):.4f}  halfA {score(P, A_):.4f}  halfB {score(P, B_):.4f}")

# Blend P = a*G + (1-a)*L*s, with s matching the GRU's scale; fit on one half, score on the other.
for a in [0.5, 0.6, 0.7, 0.8, 0.9]:
    sc = []
    for k in range(2):
        s = G[Mm][:, k].std() / L[Mm][:, k].std()
        sc.append(s)
    P = np.stack([a * G[..., k] + (1 - a) * L[..., k] * sc[k] for k in range(2)], -1)
    print(f"blend a={a:.1f} (scale-matched)  full {score(P, slice(0, n)):.4f}  A {score(P, A_):.4f}  B {score(P, B_):.4f}")

# Stacked weights fit on one half, applied to the other.
for fit, ev, nm in [(A_, B_, "A->B"), (B_, A_, "B->A")]:
    P = np.zeros_like(G)
    for k in range(2):
        m = Mm[fit]
        Z = np.stack([G[fit][..., k][m], L[fit][..., k][m]], 1)
        y = np.clip(Yy[fit][..., k][m], -2, 2)
        c = wls(Z, y, np.abs(y), 1e-6)
        P[..., k] = c[0] * G[..., k] + c[1] * L[..., k]
        print(f"  {nm} t{k} coef gru {c[0]:.3f} lin {c[1]:.3f}")
    print(f"stack {nm}: gru alone {score(G, ev):.4f} -> stacked {score(P, ev):.4f}", flush=True)
