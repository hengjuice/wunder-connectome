"""Fast batched evaluation: run a torch sequence model over whole sequences."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import GlobalAccumulator
from connectome.data import load, mask_for


@torch.no_grad()
def evaluate(model, split="valid", n_seqs=None, batch=64, seed=0):
    """Global WP of `model` on `n_seqs` sequences (all if None).

    `model(x)` takes (B, T, 112) float32 and returns (B, T, 2) predictions,
    starting from a zero state at step 0 exactly as at inference.
    """
    X, Y, M = load(split)
    idx = np.arange(len(X))
    if n_seqs is not None and n_seqs < len(X):
        idx = np.sort(np.random.default_rng(seed).choice(len(X), n_seqs, replace=False))
    model.eval()
    acc = GlobalAccumulator()
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        x = torch.from_numpy(np.asarray(X[b], dtype=np.float32))
        p = model(x)
        if isinstance(p, tuple):  # stateful models also return their state
            p = p[0]
        p = p.numpy()
        y = np.asarray(Y[b])
        m = mask_for(M, b)
        for j in range(len(b)):
            acc.add(y[j], p[j], m[j])
    return acc.result()
