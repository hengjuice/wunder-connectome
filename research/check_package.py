import sys, subprocess, zipfile
sys.path.insert(0, ".")
import numpy as np, torch
from pathlib import Path
from connectome.baseline_torch import BaselineGRU
from connectome.data import load
from utils import DataPoint

Path("runs/baseline_ref").mkdir(parents=True, exist_ok=True)
m = BaselineGRU.from_onnx()
torch.save({"args": {"layers": 2}, "state_dict": m.state_dict()}, "runs/baseline_ref/best.pt")
subprocess.run([sys.executable, "-m", "connectome.package", "runs/baseline_ref/best.pt", "--out", "submissions/baseline_ref.zip"], check=True)
print(zipfile.ZipFile("submissions/baseline_ref.zip").namelist())
sys.path.insert(0, "submission")
from solution import PredictionModel
X, Y, M = load("valid")
x = np.asarray(X[3, :2000], dtype=np.float32)
pm = PredictionModel()
outs = [pm.predict(DataPoint(7, s, s >= 99, x[s])) for s in range(2000)]
with torch.no_grad():
    tp = m(torch.from_numpy(x[None]))[0].numpy()
print("warm-up returns None:", all(o is None for o in outs[:99]))
print("max diff vs torch:", np.abs(np.stack(outs[99:]) - tp[99:]).max())
