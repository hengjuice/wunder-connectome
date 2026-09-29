import sys
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, ".")
from utils import FEATURE_COLUMNS, weighted_pearson

pf = pq.ParquetFile("datasets/train.parquet")
rng = np.random.default_rng(0)
groups = rng.choice(pf.num_row_groups, 20, replace=False)
X, Y = [], []
for g in groups:
    t = pf.read_row_group(int(g), use_threads=False)
    X.append(np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32))
    Y.append(np.column_stack([t["t0"].to_numpy(), t["t1"].to_numpy()]).astype(np.float32))
X, Y = np.stack(X), np.stack(Y)
np.set_printoptions(precision=3, suppress=True, linewidth=160)

for k in range(2):
    v, c = np.unique(Y[..., k], return_counts=True)
    top = np.argsort(-c)[:12]
    print(f"t{k}: {len(v)} unique; top values", list(zip(v[top].round(4), (c[top] / c.sum()).round(3))))

# Sentinel -5.1993 frequency by feature
S = np.isclose(X, -5.1993, atol=1e-3).mean((0, 1))
print("\nsentinel frac >1%:", {FEATURE_COLUMNS[i]: round(float(S[i]), 3) for i in np.where(S > 0.01)[0]})

# Same-row weighted pearson of each feature (and its 1-step diff) against targets
F = X[:, 99:].reshape(-1, X.shape[-1]); T = Y[:, 99:].reshape(-1, 2)
D = np.diff(X, axis=1)[:, 98:].reshape(-1, X.shape[-1])
rows = []
for i, c in enumerate(FEATURE_COLUMNS):
    rows.append((c, weighted_pearson(T[:, 0], F[:, i]), weighted_pearson(T[:, 1], F[:, i]),
                 weighted_pearson(T[:, 0], D[:, i]), weighted_pearson(T[:, 1], D[:, i])))
rows.sort(key=lambda r: -max(abs(r[1]), abs(r[2])))
print("\ntop features by |WP| (level t0, level t1, diff t0, diff t1):")
for r in rows[:25]:
    print(f"  {r[0]:8s} {r[1]:+.3f} {r[2]:+.3f} {r[3]:+.3f} {r[4]:+.3f}")

# Does target look like future change of some feature? corr(t[t], x[t+h]-x[t])
print("\nWP(t0, x[t+h]-x[t]) for strongest feature per h:")
for h in [1, 5, 20, 50, 100, 200, 500]:
    best = []
    for i in range(X.shape[-1]):
        fut = (X[:, 99 + h:, i] - X[:, 99:-h, i]).ravel()
        tt = Y[:, 99:-h, 0].ravel()
        best.append((abs(np.corrcoef(tt, fut)[0, 1]), FEATURE_COLUMNS[i]))
    best.sort(reverse=True)
    print(f"  h={h:4d}", [(n, round(v, 3)) for v, n in best[:4]])
