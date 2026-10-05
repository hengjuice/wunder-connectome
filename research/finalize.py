"""Full-validation score, packaging and per-row timing for one checkpoint."""
import sys, time, subprocess
sys.path.insert(0, ".")
import numpy as np, torch
torch.set_num_threads(4)
from connectome.models import build_model
from connectome.evaluate import evaluate
from connectome.data import load
from utils import DataPoint

name = sys.argv[1]
ckpt = f"runs/{name}/best.pt"
subprocess.run([sys.executable, "-m", "connectome.package", ckpt, "--out", f"submissions/{name}.zip"], check=True)
sys.path.insert(0, "submission")
from solution import PredictionModel
X, _, _ = load("valid")
x = np.asarray(X[5], dtype=np.float32)
pm = PredictionModel()
t = time.perf_counter()
out = [pm.predict(DataPoint(5, s, s >= 99, x[s])) for s in range(20000)]
us = (time.perf_counter() - t) / 20000 * 1e6
aux = 112 if torch.load(ckpt, weights_only=False)["args"].get("aux_weight", 0) > 0 else 0
model = build_model("gru", 128, 2, init=ckpt, aux_dim=aux)
with torch.no_grad():
    tp = model(torch.from_numpy(x[None]))[0][0].numpy()
print(f"numpy solution vs torch max diff: {np.abs(np.stack(out[99:]) - tp[99:]).max():.2e}")
print(f"per-row latency (machine busy with training): {us:.1f} us -> validation-sized set {us * 37.46e6 / 1e6 / 60:.0f} min")
t = time.time()
r = evaluate(model, "valid")
print(f"FULL validation: WP {r['weighted_pearson']:.6f} t0 {r['t0']:.6f} t1 {r['t1']:.6f} ({(time.time() - t) / 60:.0f} min)")
