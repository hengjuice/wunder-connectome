"""Per-row latency: ONNX Runtime baseline vs a hand-written numpy GRU step."""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, "."); sys.path.insert(0, "baseline")
import numpy as np
from solution import PredictionModel
from connectome.baseline_torch import BaselineGRU

x = np.random.randn(5000, 112).astype(np.float32)
ref = PredictionModel()
h0 = np.zeros((1, 1, 128), np.float32); h1 = h0.copy()
t = time.perf_counter()
for s in range(5000):
    p, h0, h1 = ref.session.run(None, {"features": x[s].reshape(1, 1, 112), "hidden_0": h0, "hidden_1": h1})
print(f"onnx session.run: {(time.perf_counter()-t)/5000*1e6:.1f} us/row")

sd = {k: v.numpy() for k, v in BaselineGRU.from_onnx().state_dict().items()}
layers = []
for l in range(2):
    layers.append((np.ascontiguousarray(sd[f"gru.weight_ih_l{l}"]), np.ascontiguousarray(sd[f"gru.weight_hh_l{l}"]),
                   sd[f"gru.bias_ih_l{l}"], sd[f"gru.bias_hh_l{l}"]))
Wh, bh = sd["head.weight"], sd["head.bias"]
hs = [np.zeros(128, np.float32) for _ in range(2)]
def step(v):
    for l, (Wi, Wr, bi, br) in enumerate(layers):
        h = hs[l]
        gi = Wi @ v + bi; gh = Wr @ h + br
        r = 1 / (1 + np.exp(-(gi[:128] + gh[:128])))
        z = 1 / (1 + np.exp(-(gi[128:256] + gh[128:256])))
        n = np.tanh(gi[256:] + r * gh[256:])
        hs[l] = v = (1 - z) * n + z * h
    return Wh @ v + bh
t = time.perf_counter()
out = [step(x[s]) for s in range(5000)]
print(f"numpy step:       {(time.perf_counter()-t)/5000*1e6:.1f} us/row")
# agreement
h0 = np.zeros((1, 1, 128), np.float32); h1 = h0.copy(); hs = [np.zeros(128, np.float32) for _ in range(2)]
d = 0
for s in range(300):
    p, h0, h1 = ref.session.run(None, {"features": x[s].reshape(1, 1, 112), "hidden_0": h0, "hidden_1": h1})
    d = max(d, np.abs(p[0, 0] - step(x[s])).max())
print("max diff:", d)
