import sys, time
sys.path.insert(0, "."); sys.path.insert(0, "baseline")
import numpy as np, torch
from connectome.baseline_torch import BaselineGRU
from connectome.evaluate import evaluate
from connectome.data import load
from solution import PredictionModel
from utils import DataPoint

model = BaselineGRU.from_onnx()
X, Y, M = load("valid")
x = np.asarray(X[0, :500], dtype=np.float32)
ref = PredictionModel()
onnx_p = np.array([ref.session.run(None, {"features": x[s].reshape(1, 1, 112), "hidden_0": ref.hidden_0, "hidden_1": ref.hidden_1})[0][0, 0]
                   if False else None for s in range(0)])
# Step the ONNX model manually through 500 rows.
h0 = np.zeros((1, 1, 128), np.float32); h1 = h0.copy(); outs = []
for s in range(500):
    p, h0, h1 = ref.session.run(None, {"features": x[s].reshape(1, 1, 112), "hidden_0": h0, "hidden_1": h1})
    outs.append(p[0, 0])
with torch.no_grad():
    tp = model(torch.from_numpy(x[None]))[0].numpy()
print("max |torch - onnx| over 500 steps:", np.abs(tp - np.array(outs)).max())
t = time.time()
print(evaluate(model, "valid"))
print(f"full valid in {time.time() - t:.0f}s")
