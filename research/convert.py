"""Convert parquet sequences to memory-mapped .npy arrays for fast training.

Outputs in data/:
  {split}_X.npy  (N, 20000, 112) float16 features
  {split}_Y.npy  (N, 20000, 2)   float32 targets
  valid_M.npy    (N, 20000)      bool is_scored mask (valid only)
"""
import sys
import time
from multiprocessing import Pool
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, ".")
from utils import FEATURE_COLUMNS, SEQUENCE_LENGTH

SPLITS = {"valid": "datasets/valid.parquet", "train": "datasets/train.parquet"}


def work(args):
    split, groups = args
    pf = pq.ParquetFile(SPLITS[split])
    X = np.load(f"data/{split}_X.npy", mmap_mode="r+")
    Y = np.load(f"data/{split}_Y.npy", mmap_mode="r+")
    M = np.load("data/valid_M.npy", mmap_mode="r+") if split == "valid" else None
    for g in groups:
        t = pf.read_row_group(g)
        assert t.num_rows == SEQUENCE_LENGTH
        X[g] = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float16)
        Y[g] = np.column_stack([t["t0"].to_numpy(), t["t1"].to_numpy()]).astype(np.float32)
        if M is not None:
            M[g] = t["is_scored"].to_numpy().astype(bool)
    X.flush(); Y.flush()
    if M is not None:
        M.flush()
    return len(groups)


if __name__ == "__main__":
    workers = 6
    for split, path in SPLITS.items():
        n = pq.ParquetFile(path).num_row_groups
        start = time.time()
        np.lib.format.open_memmap(f"data/{split}_X.npy", "w+", np.float16, (n, SEQUENCE_LENGTH, len(FEATURE_COLUMNS)))
        np.lib.format.open_memmap(f"data/{split}_Y.npy", "w+", np.float32, (n, SEQUENCE_LENGTH, 2))
        if split == "valid":
            np.lib.format.open_memmap("data/valid_M.npy", "w+", bool, (n, SEQUENCE_LENGTH))
        chunks = [(split, list(range(i, min(i + 50, n)))) for i in range(0, n, 50)]
        done = 0
        with Pool(workers) as pool:
            for k in pool.imap_unordered(work, chunks):
                done += k
                print(f"{split}: {done}/{n} sequences, {time.time() - start:.0f}s", flush=True)
