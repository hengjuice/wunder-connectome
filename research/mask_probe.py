"""What selects the is_scored rows, and does the model do better or worse on them?"""
import sys
sys.path.insert(0, ".")
import numpy as np
from connectome.data import load
np.set_printoptions(precision=3, suppress=True, linewidth=160)
X, Y, M = load("valid")
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(X), 300, replace=False))
m = np.asarray(M[idx]); y = np.asarray(Y[idx]); x = np.asarray(X[idx], dtype=np.float32)
print("scored fraction overall", m.mean(), "| of required rows", m[:, 99:].mean(), "| in warmup", m[:, :99].mean())
print("per-sequence scored frac: min/median/max", m.mean(1).min(), np.median(m.mean(1)), m.mean(1).max())
# position structure
pos = m.mean(0)
print("scored frac by step bucket (2000-row buckets):", [round(float(pos[i:i + 2000].mean()), 3) for i in range(0, 20000, 2000)])
# run lengths of scored stretches
runs = []
for r in m:
    d = np.diff(np.r_[0, r.astype(int), 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    runs += list(e - s)
runs = np.array(runs); print("scored runs: n", len(runs), "len pct 10/50/90/max", np.percentile(runs, [10, 50, 90]), runs.max())
# relation to targets
for k in range(2):
    ya = np.abs(np.clip(y[..., k], -2, 2))
    print(f"t{k}: mean |t| scored {ya[m].mean():.3f} vs required-unscored {ya[~m][99 * 0:].mean():.3f}; std scored {y[..., k][m].std():.3f} unscored {y[..., k][~m].std():.3f}")
# relation to features: standardised mean difference scored vs unscored (required rows only)
req = np.zeros_like(m); req[:, 99:] = True
a, b = (m & req), (~m & req)
fa, fb = x[a], x[b]
d = (fa.mean(0) - fb.mean(0)) / (x[req].std(0) + 1e-6)
from utils import FEATURE_COLUMNS
top = np.argsort(-np.abs(d))[:12]
print("features most different (std units):", [(FEATURE_COLUMNS[i], round(float(d[i]), 3)) for i in top])
# row-to-row change indicators
chg = np.abs(np.diff(x, axis=1, prepend=x[:, :1])) > 0
rate = chg[a].mean(0) - chg[b].mean(0)
top = np.argsort(-np.abs(rate))[:12]
print("change-rate difference scored-unscored:", [(FEATURE_COLUMNS[i], round(float(rate[i]), 3)) for i in top])
# autocorrelation of mask
print("P(scored[t+1] | scored[t]) =", (m[:, 1:] & m[:, :-1]).sum() / m[:, :-1].sum(), " base", m.mean())
