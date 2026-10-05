"""Can a causal GRU predict is_scored from the observed feature history? (train on 1500 valid seqs, test on the rest)"""
import os, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from torch import nn
from scipy.stats import rankdata
torch.set_num_threads(8); torch.manual_seed(0)
from connectome.data import load
X, Y, M = load("valid")
rng = np.random.default_rng(0)
perm = rng.permutation(len(X)); tr, te = np.sort(perm[:1500]), np.sort(perm[1500:])


class Net(nn.Module):
    def __init__(s, h=64):
        super().__init__(); s.gru = nn.GRU(112, h, batch_first=True); s.out = nn.Linear(h, 1)
    def forward(s, x, h=None):
        o, h = s.gru(x, h); return s.out(o).squeeze(-1), h


def auc(score, lab):
    r = rankdata(score); n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def evaluate(net):
    net.eval(); S, L = [], []
    with torch.no_grad():
        for i in range(0, len(te), 32):
            b = te[i:i + 32]
            lo, _ = net(torch.from_numpy(np.asarray(X[b], dtype=np.float32)))
            S.append(lo[:, 99::4].numpy().ravel()); L.append(np.asarray(M[b])[:, 99::4].ravel())
    S, L = np.concatenate(S), np.concatenate(L)
    return auc(S, L)


net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3); lossf = nn.BCEWithLogitsLoss()
t0 = time.time()
for ep in range(3):
    order = rng.permutation(tr)
    for i in range(0, len(order), 32):
        b = np.sort(order[i:i + 32]); h = None; net.train()
        for s in range(0, 20000, 1000):
            x = torch.from_numpy(np.asarray(X[b, s:s + 1000], dtype=np.float32))
            y = torch.from_numpy(np.asarray(M[b, s:s + 1000]).astype(np.float32))
            lo, h = net(x, h); h = h.detach()
            keep = torch.arange(s, s + 1000) >= 99
            loss = lossf(lo[:, keep], y[:, keep]); opt.zero_grad(); loss.backward(); opt.step()
    print(f"epoch {ep + 1} held-out AUC {evaluate(net):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    torch.save(net.state_dict(), "runs/mask_gru.pt")
