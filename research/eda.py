"""Quick look at features and targets on a sample of training sequences."""
import sys
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, ".")
from utils import FEATURE_COLUMNS

pf = pq.ParquetFile("datasets/train.parquet")
print("row groups:", pf.num_row_groups)
rng = np.random.default_rng(0)
groups = rng.choice(pf.num_row_groups, 20, replace=False)
X, Y = [], []
for g in groups:
    t = pf.read_row_group(int(g), use_threads=False)
    X.append(np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32))
    Y.append(np.column_stack([t["t0"].to_numpy(), t["t1"].to_numpy()]).astype(np.float32))
X, Y = np.stack(X), np.stack(Y)  # (S, 20000, F)
np.set_printoptions(precision=3, suppress=True, linewidth=160)

print("\n== targets ==")
for k in range(2):
    y = Y[..., k].ravel()
    q = np.quantile(y, [0, .01, .25, .5, .75, .99, 1])
    print(f"t{k}: mean {y.mean():.4f} std {y.std():.4f} zero-frac {(y==0).mean():.3f} q {q}")
    print(f"    frac |y|>2: {(np.abs(y)>2).mean():.4f}")
print("corr(t0,t1):", np.corrcoef(Y[..., 0].ravel(), Y[..., 1].ravel())[0, 1])
for lag in [1, 2, 5, 10, 50, 200]:
    ac = [np.corrcoef(Y[s, :-lag, k], Y[s, lag:, k])[0, 1] for k in range(2) for s in range(len(Y))]
    print(f"target autocorr lag {lag}: t0 {np.nanmean(ac[:len(Y)]):.3f} t1 {np.nanmean(ac[len(Y):]):.3f}")
print("per-seq target std t0:", Y[..., 0].std(1)[:10])

print("\n== features (pooled) ==")
F = X.reshape(-1, X.shape[-1])
for i, c in enumerate(FEATURE_COLUMNS):
    f = F[:, i]
    d = np.diff(X[:, :, i], axis=1)
    print(f"{i:3d} {c:8s} mean {f.mean():10.4f} std {f.std():9.4f} min {f.min():10.4f} max {f.max():10.4f} "
          f"zero {np.mean(f==0):.2f} nuniq~{len(np.unique(f[:20000])):6d} chg {np.mean(d!=0):.2f} "
          f"seq-mean-std {X[:, :, i].mean(1).std():.3f}")
