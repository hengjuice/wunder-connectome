"""Score checkpoints and their prediction averages on the full validation set.

    uv run python research/ensemble_eval.py runs/ft_baseline/best.pt runs/aux_ft/best.pt ...
Prints per-model WP and WP of the mean prediction for the full set and a few subsets.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import GlobalAccumulator
from connectome.data import load, mask_for
from connectome.models import EMAFeatures, LadderFeatures, build_model

torch.set_num_threads(int(__import__("os").environ.get("THREADS", 8)))


def load_model(path):
    ck = torch.load(path, weights_only=False)
    a = ck["args"]
    m = build_model("gru", a["hidden"], a["layers"], init=None,
                    halflives=[float(h) for h in a.get("halflives", "").split(",") if h], ladder=a.get("ladder", False))
    m.load_state_dict({k: v for k, v in ck["state_dict"].items() if not k.startswith("aux_")})
    if ck.get("features", {}).get("halflives"):
        m.features = EMAFeatures(**ck["features"])
    if ck.get("ladder") and m.ladder is not None:
        m.ladder = LadderFeatures(**ck["ladder"])
    m.eval()
    return m


def main():
    paths = sys.argv[1:]
    models = [load_model(p) for p in paths]
    X, Y, M = load("valid")
    n = int(__import__("os").environ.get("NSEQ", len(X)))
    idx = np.arange(len(X))[:n]
    k = len(models)
    combos = [c for r in range(1, k + 1) for c in itertools.combinations(range(k), r)]
    accs = {c: GlobalAccumulator() for c in combos}
    with torch.no_grad():
        for i in range(0, len(idx), 32):
            b = idx[i:i + 32]
            x = torch.from_numpy(np.asarray(X[b], dtype=np.float32))
            preds = [m(x)[0].numpy() for m in models]
            y, msk = np.asarray(Y[b]), mask_for(M, b)
            for c in combos:
                p = np.mean([preds[j] for j in c], axis=0)
                for j in range(len(b)):
                    accs[c].add(y[j], p[j], msk[j])
            print(f"{i + len(b)}/{len(idx)}", flush=True)
    for c in combos:
        r = accs[c].result()
        print(" + ".join(Path(paths[j]).parent.name for j in c), f"WP {r['weighted_pearson']:.4f} t0 {r['t0']:.4f} t1 {r['t1']:.4f}")


if __name__ == "__main__":
    main()
