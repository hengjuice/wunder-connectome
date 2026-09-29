"""Build an upload-ready ZIP from a training checkpoint.

    uv run python -m connectome.package runs/<name>/best.pt --out submissions/<name>.zip
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def export_weights(checkpoint, path):
    ckpt = torch.load(checkpoint)
    sd = {k: v.numpy() for k, v in ckpt["state_dict"].items()}
    layers = ckpt["args"]["layers"]
    arrays = {"num_layers": np.array(layers)}
    for layer in range(layers):
        for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            arrays[f"{name}_l{layer}"] = sd[f"gru.{name}_l{layer}"].astype(np.float32)
    arrays["head_weight"] = sd["head.weight"].astype(np.float32)
    arrays["head_bias"] = sd["head.bias"].astype(np.float32)
    np.savez(path, **arrays)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    weights = ROOT / "submission" / "weights.npz"
    export_weights(args.checkpoint, weights)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ROOT / "submission" / "solution.py", "solution.py")
        z.write(weights, "weights.npz")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
