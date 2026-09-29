"""Do pairwise volume combinations (a_i - a_j, a_i + a_j) predict t0/t1 better than single columns?

Uses the metric's own weighted Pearson (weights |clipped t|). For a linear combo the
weighted correlation follows from the weighted covariance matrix, so all pairs are scored
at once. Views: 'pooled' (as scored) and 'within' (per-sequence weighted-demeaned, i.e. no
credit for between-sequence level differences). Features are EMA(h=25)-smoothed volumes.
Select on set A, confirm on disjoint set B.
"""
import os, sys
os.environ["OMP_NUM_THREADS"] = "2"
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from connectome.data import load
from utils import FEATURE_COLUMNS as C

H, STRIDE = 25.0, 10
COLS = list(range(22, 44)) + list(range(74, 96))      # i0 and i1 volumes
NAMES = [C[c] for c in COLS]
X, Y, _ = load("train")
rng = np.random.default_rng(0)
perm = rng.permutation(len(X))
sets = {"A": np.sort(perm[:120]), "B": np.sort(perm[120:240])}


def ema(x, h):
    a = 0.5 ** (1 / h)
    out = np.empty_like(x); e = x[0].copy()
    for t in range(len(x)):
        e = a * e + (1 - a) * x[t]; out[t] = e
    return out


def gather(idx):
    F, T, S = [], [], []
    for n, i in enumerate(idx):
        x = np.asarray(X[i][:, COLS], np.float32)
        f = ema(x, H)[99::STRIDE]
        F.append(f); T.append(np.clip(np.asarray(Y[i])[99::STRIDE], -2, 2)); S.append(np.full(len(f), n))
    return np.concatenate(F), np.concatenate(T), np.concatenate(S)


def moments(F, T, S, within, k):
    y, w = T[:, k], np.abs(T[:, k])
    if within:                                   # weighted demean per sequence
        F = F.copy(); y = y.copy()
        for s in np.unique(S):
            m = S == s
            ws = w[m].sum()
            if ws > 0:
                F[m] -= (w[m, None] * F[m]).sum(0) / ws
                y[m] -= (w[m] * y[m]).sum() / ws
    else:
        ws = w.sum(); F = F - (w[:, None] * F).sum(0) / ws; y = y - (w * y).sum() / ws
    cov = (F * w[:, None]).T @ F / w.sum()
    cy = (F * (w * y)[:, None]).sum(0) / w.sum()
    vy = (w * y * y).sum() / w.sum()
    return cov, cy, vy


def pair_scores(F, T, S, within):
    """Return dict kind -> (n,n) matrix of mean-over-targets weighted correlation."""
    n = F.shape[1]; res = {"diff": 0, "sum": 0, "single": 0}
    for k in range(2):
        cov, cy, vy = moments(F, T, S, within, k)
        v = np.diag(cov)
        res["single"] = res["single"] + cy / np.sqrt(v * vy) / 2
        for kind, s in (("diff", -1), ("sum", 1)):
            num = cy[:, None] + s * cy[None, :]
            var = v[:, None] + v[None, :] + 2 * s * cov
            res[kind] = res[kind] + num / np.sqrt(np.maximum(var, 1e-12) * vy) / 2
    return res


data = {k: gather(v) for k, v in sets.items()}
pd.set_option("display.width", 200)
for within in (False, True):
    label = "within-sequence" if within else "pooled (as scored)"
    A = pair_scores(*data["A"], within); B = pair_scores(*data["B"], within)
    bestA = np.argmax(np.abs(A["single"])); 
    print(f"\n=== {label} ===")
    print(f"best single column on A: {NAMES[bestA]} r_A={A['single'][bestA]:+.3f}  confirmed on B: {B['single'][bestA]:+.3f};"
          f"  best |single| on B alone: {np.abs(B['single']).max():.3f}")
    rows = []
    n = len(COLS)
    for kind in ("diff", "sum"):
        M = A[kind]
        iu = np.triu_indices(n, 1)
        for p in np.argsort(-np.abs(M[iu]))[:8]:
            i, j = iu[0][p], iu[1][p]
            rows.append((kind, NAMES[i], NAMES[j], M[i, j], B[kind][i, j]))
    df = pd.DataFrame(rows, columns=["kind", "col_i", "col_j", "r_select(A)", "r_confirm(B)"])
    print(df.sort_values("r_select(A)", key=np.abs, ascending=False).head(12).round(3).to_string(index=False))
    for kind in ("diff", "sum"):
        iu = np.triu_indices(n, 1)
        sel = np.abs(A[kind][iu]) > np.quantile(np.abs(A[kind][iu]), 0.99)
        print(f"{kind}: top-1% pairs on A, mean |r| A={np.abs(A[kind][iu][sel]).mean():.3f}, on B(same pairs, signed by A)="
              f"{(np.sign(A[kind][iu][sel]) * B[kind][iu][sel]).mean():+.3f}")
