"""Average the weights of raw-input GRU checkpoints and score the result.

    uv run python research/soup.py [--n 256] [--out runs/soup/best.pt] ckpt1 ckpt2 ...
"""
import argparse, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from connectome.evaluate import evaluate
from connectome.models import build_model

ap = argparse.ArgumentParser()
ap.add_argument("ckpts", nargs="+")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--out", default=None)
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
torch.set_num_threads(a.threads)
cks = [torch.load(p, weights_only=False) for p in a.ckpts]
keys = [k for k in cks[0]["state_dict"] if not k.startswith("aux_")]
avg = {k: sum(c["state_dict"][k] for c in cks) / len(cks) for k in keys}
m = build_model("gru", cks[0]["args"]["hidden"], cks[0]["args"]["layers"])
m.load_state_dict(avg)
r = evaluate(m, "valid", n_seqs=a.n)
print(len(cks), "ckpts", [Path(p).parent.name + "/" + Path(p).name for p in a.ckpts], f"WP {r['weighted_pearson']:.4f} t0 {r['t0']:.4f} t1 {r['t1']:.4f}")
if a.out:
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    ck = dict(cks[0]); ck["state_dict"] = m.state_dict()
    torch.save(ck, a.out)
