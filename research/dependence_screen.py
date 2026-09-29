"""Nonlinear dependence screen: which features relate to t0/t1 beyond Pearson?

For each feature view (level, 20-step change) and target, on a train subset:
  WP     weighted Pearson (the metric's own notion, weights |clipped target|)
  rho    Spearman rank correlation
  MI     mutual information (bits) from a 16x16 grid on rank-transformed data
  lamUU / lamLL / lamUL  empirical copula tail dependence at q=0.95:
         P(feature in top/bottom 5% AND target in top/bottom 5%) / 0.05
         (independence gives 1.0 x 0.05/0.05 ... i.e. value 0.05*... see below)
Ties (e.g. mostly-constant columns) make ranks coarse; those columns are flagged.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from connectome.data import load
from utils import FEATURE_COLUMNS as C, weighted_pearson

LAG, Q, BINS = 20, 0.95, 16
rng = np.random.default_rng(0)
X, Y, _ = load("train")
idx = np.sort(rng.choice(len(X), 120, replace=False))
F, T = [], []
for i in idx:
    x = np.asarray(X[i], np.float32)
    sel = np.arange(99 + LAG, 20000, 10)
    F.append(np.concatenate([x[sel], x[sel] - x[sel - LAG]], 1)); T.append(np.asarray(Y[i])[sel])
F, T = np.concatenate(F), np.concatenate(T)
names = [f"{c}" for c in C] + [f"d{LAG}_{c}" for c in C]
print("rows", len(F))


def rank01(a):
    return (pd.Series(a).rank(method="average").to_numpy() - 0.5) / len(a)


R_T = [rank01(T[:, k]) for k in range(2)]
tie = np.array([pd.Series(F[:, j]).nunique() / len(F) for j in range(F.shape[1])])
rows = []
for j, n in enumerate(names):
    u = rank01(F[:, j])
    rec = {"feat": n, "uniq": tie[j]}
    for k in range(2):
        v = R_T[k]
        rec[f"WP{k}"] = weighted_pearson(T[:, k], F[:, j])
        rec[f"rho{k}"] = np.corrcoef(u, v)[0, 1]
        h, _, _ = np.histogram2d(u, v, bins=BINS, range=[[0, 1], [0, 1]])
        p = h / h.sum(); px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
        nz = p > 0
        rec[f"MI{k}"] = float((p[nz] * np.log2(p[nz] / (px @ py)[nz])).sum())
        up, lo = u > Q, u < 1 - Q
        vu, vl = v > Q, v < 1 - Q
        # lam = P(A and B) / (1-Q); independence -> (1-Q) = 0.05
        rec[f"UU{k}"] = (up & vu).mean() / (1 - Q)
        rec[f"LL{k}"] = (lo & vl).mean() / (1 - Q)
        rec[f"UL{k}"] = (up & vl).mean() / (1 - Q)
    rows.append(rec)
df = pd.DataFrame(rows)
df["MI"] = df[["MI0", "MI1"]].mean(1)
df["absWP"] = df[["WP0", "WP1"]].abs().mean(1)
df["absrho"] = df[["rho0", "rho1"]].abs().mean(1)
df["tail"] = df[[f"{a}{k}" for a in ("UU", "LL", "UL") for k in range(2)]].max(1)
df.to_csv("research/dependence_screen.csv", index=False)
pd.set_option("display.width", 220, "display.max_rows", 100)
print("\nindependence baseline: tail value 0.05; MI noise floor ~ %.4f bits" % ((BINS - 1) ** 2 / (2 * len(F) * np.log(2))))
print("\n== top 20 by MI"); print(df.sort_values("MI", ascending=False).head(20)[["feat", "uniq", "MI", "absrho", "absWP", "tail"]].round(4).to_string(index=False))
df["gap"] = df["MI"].rank(ascending=False) - df["absWP"].rank(ascending=False)
print("\n== ranked much higher by MI than by |WP| (nonlinear candidates), uniq>0.01")
print(df[df.uniq > 0.01].sort_values("gap").head(15)[["feat", "MI", "absrho", "absWP", "tail", "gap"]].round(4).to_string(index=False))
print("\n== strongest tail dependence (>=0.05 means independence; higher = joint extremes)")
print(df[df.uniq > 0.01].sort_values("tail", ascending=False).head(15)[["feat", "UU0", "LL0", "UL0", "UU1", "LL1", "UL1", "absWP"]].round(3).to_string(index=False))
