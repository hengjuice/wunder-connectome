"""Gather one training run into solutions/<name>/ (copy, never move).

    uv run python research/collect.py ft_baseline --note "Submitted; public LB 0.6469"
Copies args.json, log.jsonl, best.pt, the packaged zip if submissions/<name>.zip exists,
and writes a README.md with settings and the best/last validation scores.
"""
import argparse, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--note", default="")
ap.add_argument("--label", default=None, help="folder name under solutions/, e.g. 06_finetune-pearson-loss")
a = ap.parse_args()
run, out = ROOT / "runs" / a.name, ROOT / "solutions" / (a.label or a.name)
out.mkdir(parents=True, exist_ok=True)
lines = ["# " + (a.label or a.name), ""]
if a.note:
    lines += [a.note, ""]
args = {}
if (run / "args.json").exists():
    args = json.loads((run / "args.json").read_text())
    shutil.copy(run / "args.json", out / "args.json")
    lines += ["## Settings", ""] + [f"- `{k}`: {v}" for k, v in args.items()] + [""]
if (run / "log.jsonl").exists():
    shutil.copy(run / "log.jsonl", out / "log.jsonl")
    recs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines() if l.strip()]
    if recs:
        b = max(recs, key=lambda r: r["wp"])
        lines += ["## Validation (256-sequence subset, same for all runs)", "",
                  f"- best WP {b['wp']:.4f} (t0 {b['t0']:.4f}, t1 {b['t1']:.4f}) at {b['minutes']:.0f} min",
                  f"- last WP {recs[-1]['wp']:.4f}, {len(recs)} evals", ""]
for f in ("best.pt", "last.pt"):
    if (run / f).exists():
        shutil.copy(run / f, out / f)
z = ROOT / "submissions" / f"{a.name}.zip"
if z.exists():
    shutil.copy(z, out / ((a.label or a.name) + ".zip"))
    lines += [f"Upload file: `{(a.label or a.name)}.zip`", ""]
(out / "README.md").write_text("\n".join(lines))
print("wrote", out)
