"""Are the screen's MI hits within-sequence signal, between-sequence heterogeneity, or volatility scaling?"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from connectome.data import load
from utils import FEATURE_COLUMNS as C
LAG = 20
X, Y, _ = load("train")
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(X), 120, replace=False))
cols = ["i0_p1", "i0_p11", "i0_dp3", "i0_v17", "i0_v0", "i0_v9", "i1_v12", "i1_v8", "i1_v19"]
ci = [C.index(c) for c in cols]
recs = {k: [] for k in ("lvl", "d20", "t", "seq")}
for n, i in enumerate(idx):
    x = np.asarray(X[i], np.float32)[:, ci]; sel = np.arange(99 + LAG, 20000, 10)
    recs["lvl"].append(x[sel]); recs["d20"].append(x[sel] - x[sel - LAG])
    recs["t"].append(np.asarray(Y[i])[sel]); recs["seq"].append(np.full(len(sel), n))
L, D, T, S = (np.concatenate(recs[k]) for k in ("lvl", "d20", "t", "seq"))
df = pd.DataFrame(L, columns=cols); dd = pd.DataFrame(D, columns=cols)
def rho(a, b): return pd.Series(a).corr(pd.Series(b), method="spearman")
def within(a): return a - pd.Series(a).groupby(S).transform("mean").to_numpy()
print("sequence-level: corr(seq mean of feature level, seq mean of t0)  [between-seq]")
for c in cols:
    m = pd.DataFrame({"f": df[c], "t": T[:, 0], "s": S}).groupby("s").mean()
    print(f"  {c:7s} between-seq rho {rho(m.f, m.t):+.3f}   within-seq rho(level,t0) {rho(within(df[c].values), within(T[:, 0])):+.3f}  within-seq rho(d20,t0) {rho(within(dd[c].values), within(T[:, 0])):+.3f}")
print("\nvolatility scaling: Spearman(|d20 feature|, |t0|) and Spearman(|level dev from seq mean|, |t0|)")
for c in cols:
    print(f"  {c:7s} {rho(np.abs(dd[c].values), np.abs(T[:, 0])):+.3f}   {rho(np.abs(within(df[c].values)), np.abs(T[:, 0])):+.3f}")
