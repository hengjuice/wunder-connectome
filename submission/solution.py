"""Stateful stacked-GRU inference in plain numpy (one row per call)."""
from pathlib import Path
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np


class PredictionModel:
    def __init__(self):
        w = np.load(Path(__file__).resolve().parent / "weights.npz")
        self.layers = []
        n = int(w["num_layers"])
        for layer in range(n):
            self.layers.append((
                np.ascontiguousarray(w[f"weight_ih_l{layer}"], dtype=np.float32),
                np.ascontiguousarray(w[f"weight_hh_l{layer}"], dtype=np.float32),
                w[f"bias_ih_l{layer}"].astype(np.float32),
                w[f"bias_hh_l{layer}"].astype(np.float32),
            ))
        self.hidden = self.layers[0][1].shape[1]
        self.head_w = np.ascontiguousarray(w["head_weight"], dtype=np.float32)
        self.head_b = w["head_bias"].astype(np.float32)
        self.current_seq_ix = None
        self.previous_step = None
        self.h = [np.zeros(self.hidden, dtype=np.float32) for _ in self.layers]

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

        v = np.asarray(data_point.state, dtype=np.float32)
        H = self.hidden
        for i, (w_ih, w_hh, b_ih, b_hh) in enumerate(self.layers):
            h = self.h[i]
            gi = w_ih @ v + b_ih
            gh = w_hh @ h + b_hh
            rz = gi[:2 * H] + gh[:2 * H]
            rz = 1.0 / (1.0 + np.exp(-rz))
            n = np.tanh(gi[2 * H:] + rz[:H] * gh[2 * H:])
            z = rz[H:]
            v = n + z * (h - n)
            self.h[i] = v

        if not data_point.need_prediction:
            return None
        out = self.head_w @ v + self.head_b
        # Guard against any nonfinite value, which would fail the submission.
        return np.nan_to_num(out, nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float32)


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()
    print(ScorerStepByStep(args.validation).score(PredictionModel()))
