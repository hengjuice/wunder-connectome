"""How well can is_scored be predicted from observable features, and how sharp are the relationships?"""
import sys
sys.path.insert(0, ".")
import numpy as np
from scipy.stats import rankdata
from connectome.data import load
from utils import FEATURE_COLUMNS
np.set_printoptions(precision=3, suppress=True, linewidth=170)
X, Y, M = load("valid")
idx = np.sort(np.random.default_rng(1).choice(len(X), 300, replace=False))
m = np.asarray(M[idx])[:, 99:].ravel(); x = np.asarray(X[idx], dtype=np.float32)
y = np.asarray(Y[idx])[:, 99:].reshape(-1, 2)
F = x[:, 99:].reshape(-1, 112)
d = np.diff(x, axis=1, prepend=x[:, :1])[:, 99:].reshape(-1, 112)


def auc(score, lab):
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


names = FEATURE_COLUMNS
res = [(names[i], auc(F[:, i], m)) for i in range(112)]
res += [(names[i] + "_diff", auc(np.abs(d[:, i]), m)) for i in range(112)]
res.sort(key=lambda t: -abs(t[1] - 0.5))
print("top single-feature AUCs for is_scored:", [(n, round(a, 3)) for n, a in res[:14]])
for k in range(2):
    print(f"AUC(|t{k}|) =", round(auc(np.abs(y[:, k]), m), 3), " AUC(t%d) =" % k, round(auc(y[:, k], m), 3))
for c in ["a2", "a3", "a4"]:
    i = names.index(c)
    qs = np.quantile(F[:, i], np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(qs, F[:, i], side="right") - 1, 0, 9)
    print(c, "scored rate by decile:", [round(float(m[b == j].mean()), 3) for j in range(10)], "| distinct values", len(np.unique(F[:, i])))
# per-sequence: mean a3 vs scored fraction
x_a3 = x[:, 99:, names.index("a3")].mean(1); sf = np.asarray(M[idx])[:, 99:].mean(1)
print("corr(seq mean a3, seq scored frac) =", np.corrcoef(x_a3, sf)[0, 1])
