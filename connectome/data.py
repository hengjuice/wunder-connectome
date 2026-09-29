"""Access to the converted .npy arrays (see research/convert.py)."""
import numpy as np

WARMUP = 99


def load(split):
    X = np.load(f"data/{split}_X.npy", mmap_mode="r")
    Y = np.load(f"data/{split}_Y.npy", mmap_mode="r")
    if split == "valid":
        M = np.load("data/valid_M.npy", mmap_mode="r")
    else:
        # Train has no is_scored column; treat every required row as scored.
        M = None
    return X, Y, M


def mask_for(M, idx, length=20_000):
    if M is not None:
        return np.asarray(M[idx])
    m = np.zeros((len(idx), length), dtype=bool)
    m[:, WARMUP:] = True
    return m
