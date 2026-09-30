import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
sys.path.insert(0, root)
import importlib.util, tempfile, shutil
import numpy as np
from utils import DataPoint

X = np.load(os.path.join(root, "data/valid_X.npy"), mmap_mode="r")
for K in (1, 2, 4, 6):
    d = tempfile.mkdtemp(); shutil.copy(os.path.join(root, "submission/solution_ens.py"), d)
    rng = np.random.default_rng(0); a = {"num_layers": np.array(2)}
    for l, inn in enumerate((112, 128)):
        a[f"weight_ih_l{l}"] = rng.normal(0, .1, (K, 384, inn)).astype(np.float32)
        a[f"weight_hh_l{l}"] = rng.normal(0, .1, (K, 384, 128)).astype(np.float32)
        a[f"bias_ih_l{l}"] = np.zeros((K, 384), np.float32); a[f"bias_hh_l{l}"] = np.zeros((K, 384), np.float32)
    a["head_weight"] = rng.normal(0, .1, (K, 2, 128)).astype(np.float32); a["head_bias"] = np.zeros((K, 2), np.float32)
    np.savez(os.path.join(d, "weights_ens.npz"), **a)
    spec = importlib.util.spec_from_file_location("sol", os.path.join(d, "solution_ens.py")); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    m = mod.PredictionModel(); x = np.asarray(X[0], dtype=np.float32); n = 6000
    t = time.perf_counter()
    for i in range(n): m.predict(DataPoint(0, i, i >= 99, x[i]))
    print(K, f"{(time.perf_counter() - t) / n * 1e6:.1f} us/row")
