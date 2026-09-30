"""Stateful ensemble of K stacked GRUs (same shape) in plain numpy, one row per call.

The K models are evaluated with batched matmuls so per-row cost grows much
slower than K. Prediction = mean over models of each head output.
"""
from pathlib import Path
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np


class PredictionModel:
    def __init__(self):
        w = np.load(Path(__file__).resolve().parent / "weights_ens.npz")
        n = int(w["num_layers"])
        self.layers = []
        for layer in range(n):
            self.layers.append((
                np.ascontiguousarray(w[f"weight_ih_l{layer}"], dtype=np.float32),      # (K, 3H, in)
                np.ascontiguousarray(w[f"weight_hh_l{layer}"], dtype=np.float32),      # (K, 3H, H)
                w[f"bias_ih_l{layer}"].astype(np.float32),                             # (K, 3H)
                w[f"bias_hh_l{layer}"].astype(np.float32),
            ))
        self.K, _, self.H = self.layers[0][1].shape
        self.head_w = np.ascontiguousarray(w["head_weight"], dtype=np.float32)          # (K, 2, H)
        self.head_b = w["head_bias"].astype(np.float32)                                 # (K, 2)
        self.scale = w["scale"].astype(np.float32) if "scale" in w else np.full(self.K, 1.0 / self.K, np.float32)
        self.current_seq_ix = None
        self.previous_step = None
        self.h = [np.zeros((self.K, self.H, 1), dtype=np.float32) for _ in self.layers]

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if self.current_seq_ix != seq_ix:
            self.current_seq_ix = seq_ix
            self.previous_step = None
            for h in self.h:
                h.fill(0.0)
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        K, H = self.K, self.H
        v = np.broadcast_to(np.asarray(data_point.state, dtype=np.float32)[None, :, None], (K, 112, 1))
        for i, (w_ih, w_hh, b_ih, b_hh) in enumerate(self.layers):
            h = self.h[i]
            gi = np.matmul(w_ih, v)[..., 0] + b_ih
            gh = np.matmul(w_hh, h)[..., 0] + b_hh
            rz = gi[:, :2 * H] + gh[:, :2 * H]
            rz = 1.0 / (1.0 + np.exp(-rz))
            n = np.tanh(gi[:, 2 * H:] + rz[:, :H] * gh[:, 2 * H:])
            z = rz[:, H:]
            hn = n + z * (h[..., 0] - n)
            self.h[i] = hn[..., None]
            v = self.h[i]

        if not data_point.need_prediction:
            return None
        out = np.matmul(self.head_w, v)[..., 0] + self.head_b        # (K, 2)
        out = (out * self.scale[:, None]).sum(0)
        return np.nan_to_num(out, nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float32)
