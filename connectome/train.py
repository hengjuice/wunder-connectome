"""Stateful truncated-BPTT training of recurrent models on full sequences.

Each batch is B complete sequences processed from step 0 in chunks of
`--chunk` rows, carrying the (detached) hidden state across chunks, so the
model sees exactly the zero-state start it gets at inference.

    uv run python -m connectome.train --name gru128 --hours 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from connectome.data import WARMUP, load
from connectome.evaluate import evaluate
from connectome.models import MaskNet, build_model

CLIP = 2.0


def weighted_loss(pred, y, valid):
    """MSE on clipped targets, weighted by |clipped target| like the metric."""
    y = y.clamp(-CLIP, CLIP)
    w = y.abs() * valid.unsqueeze(-1)
    return (w * (pred - y) ** 2).sum() / w.sum().clamp_min(1e-8)


def pearson_loss(pred, y, valid):
    """1 - weighted Pearson (the competition metric) per target on this chunk, averaged over targets."""
    y = y.clamp(-CLIP, CLIP)
    pred = pred.clamp(-CLIP, CLIP)
    w = y.abs() * valid.unsqueeze(-1)
    W = w.sum((0, 1), keepdim=True).clamp_min(1e-8)
    ym = (w * y).sum((0, 1), keepdim=True) / W
    pm = (w * pred).sum((0, 1), keepdim=True) / W
    yc, pc = y - ym, pred - pm
    cov = (w * yc * pc).sum((0, 1)) / W.squeeze()
    var = ((w * yc ** 2).sum((0, 1)) * (w * pc ** 2).sum((0, 1))).sqrt() / W.squeeze()
    return (1 - cov / var.clamp_min(1e-8)).mean()


def checkpoint(model, args):
    f = model.features
    ck = {"args": vars(args), "state_dict": model.state_dict(),
          "features": {"halflives": f.halflives, "mu": f.mu.tolist(), "sd": f.sd.tolist()}}
    if model.ladder is not None:
        L = model.ladder
        ck["ladder"] = {"W": L.W.tolist(), "mu": L.mu.tolist(), "sd": L.sd.tolist()}
    return ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--arch", default="gru")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--halflives", default="", help="comma-separated EMA half-lives, e.g. 5,25,100,400,1600")
    ap.add_argument("--ladder", action="store_true", help="append LadderFeatures (price-ladder factors, flags, i1 regime)")
    ap.add_argument("--aux-weight", type=float, default=0.0,
                    help="weight of the auxiliary loss predicting standardized future feature changes (0 = off)")
    ap.add_argument("--aux-h", type=int, default=10, help="auxiliary prediction horizon in rows")
    ap.add_argument("--aux-multi-weight", type=float, default=0.0,
                    help="weight of an auxiliary loss on future i0 price-ladder changes at several horizons (0 = off)")
    ap.add_argument("--aux-multi-h", default="10,50,200", help="comma-separated horizons (rows) for --aux-multi-weight")
    ap.add_argument("--mask-net", default=None,
                    help="path to a MaskNet state dict; weights each row's loss by P(scored)**--mask-gamma")
    ap.add_argument("--mask-gamma", type=float, default=1.0)
    ap.add_argument("--batches", type=int, default=0,
                    help="if set, train exactly this many batches with the cosine LR over batches instead of wall-clock time")
    ap.add_argument("--pearson-weight", type=float, default=0.0,
                    help="weight of (1 - weighted Pearson) added to the weighted MSE (0 = MSE only)")
    ap.add_argument("--mse-weight", type=float, default=1.0)
    ap.add_argument("--slow-k", type=int, default=0,
                    help="add a slow GRU branch updated every K rows on block means (0 = off; K must divide --chunk)")
    ap.add_argument("--slow-hidden", type=int, default=32)
    ap.add_argument("--init", default=None, help="'baseline' or path to a checkpoint")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=10, help="batches of full sequences")
    ap.add_argument("--val-seqs", type=int, default=128)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    run = Path("runs") / args.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))

    X, Y, _ = load("train")
    halflives = [float(h) for h in args.halflives.split(",") if h]
    multi_h = [int(h) for h in args.aux_multi_h.split(",") if h]
    model = build_model(args.arch, args.hidden, args.layers, init=args.init, halflives=halflives, X_stats=X, ladder=args.ladder,
                        slow_k=args.slow_k, slow_hidden=args.slow_hidden, aux_dim=112 if args.aux_weight > 0 else 0,
                        aux_multi=22 * len(multi_h) if args.aux_multi_weight > 0 else 0)
    if args.aux_weight > 0:
        model.fit_aux_sd(X, args.aux_h)
    if args.aux_multi_weight > 0:
        model.fit_aux_multi_sd(X, multi_h)
    masknet = None
    if args.mask_net:
        masknet = MaskNet()
        masknet.load_state_dict(torch.load(args.mask_net))
        masknet.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_s = args.hours * 3600
    n_train, length = X.shape[0], X.shape[1]
    order = rng.permutation(n_train)

    best, batch_ix, start = -1.0, 0, time.time()
    log = open(run / "log.jsonl", "a")
    while (batch_ix < args.batches) if args.batches else (time.time() - start < total_s):
        pos = (batch_ix * args.batch) % n_train
        b = np.sort(order[pos:pos + args.batch])
        model.train()
        state, mh = None, None
        losses, aux_losses, multi_losses = [], [], []
        for s in range(0, length, args.chunk):
            # LR follows a cosine over the wall-clock budget.
            frac = (batch_ix + s / length) / args.batches if args.batches else min(1.0, (time.time() - start) / total_s)
            for g in opt.param_groups:
                g["lr"] = args.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac)))
            ext = max([args.aux_h] * (args.aux_weight > 0) + multi_h * (args.aux_multi_weight > 0) + [0])
            xe = np.asarray(X[b, s:s + args.chunk + ext], dtype=np.float32)
            x = torch.from_numpy(xe[:, :args.chunk])
            y = torch.from_numpy(np.asarray(Y[b, s:s + args.chunk]))
            valid = (torch.arange(s, s + x.shape[1]) >= WARMUP).float().expand(len(b), -1)
            if masknet is not None:
                with torch.no_grad():
                    lo, mh = masknet(x, mh)
                valid = valid * torch.sigmoid(lo) ** args.mask_gamma
            if args.aux_weight > 0 or args.aux_multi_weight > 0:
                outs, state = model(x, state, aux=True)
                pred, T = outs[0], x.shape[1]
                main = weighted_loss(pred, y, valid)
                loss = args.mse_weight * main
                aux_loss = pred.sum() * 0
                if args.aux_weight > 0:
                    h = args.aux_h
                    n = min(T, xe.shape[1] - h)          # rows whose future is inside the sequence
                    fut = torch.from_numpy(xe[:, h:h + n] - xe[:, :n])
                    tgt = (fut / model.aux_sd).clamp(-5, 5)
                    aux_loss = ((outs[1][:, :n] - tgt) ** 2).mean() if n > 0 else aux_loss
                    loss = loss + args.aux_weight * aux_loss
                if args.aux_multi_weight > 0:
                    parts = []
                    for k, h in enumerate(multi_h):
                        n = min(T, xe.shape[1] - h)
                        if n <= 0:
                            continue
                        sl = slice(22 * k, 22 * (k + 1))
                        fut = torch.from_numpy(xe[:, h:h + n, :22] - xe[:, :n, :22])
                        tgt = (fut / model.aux_multi_sd[sl]).clamp(-5, 5)
                        parts.append(((outs[-1][:, :n, sl] - tgt) ** 2).mean())
                    if parts:
                        multi_loss = torch.stack(parts).mean()
                        loss = loss + args.aux_multi_weight * multi_loss
                        multi_losses.append(multi_loss.item())
                aux_losses.append(aux_loss.item())
            else:
                pred, state = model(x, state)
                main = weighted_loss(pred, y, valid)
                loss = args.mse_weight * main
            if args.pearson_weight > 0:
                loss = loss + args.pearson_weight * pearson_loss(pred, y, valid)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            state = model.detach_state(state)
            losses.append(main.item())  # main-task loss only, comparable across runs
        batch_ix += 1
        elapsed = time.time() - start
        print(f"batch {batch_ix} loss {np.mean(losses):.4f} lr {opt.param_groups[0]['lr']:.2e} {elapsed / 60:.1f}min"
              + (f" aux {np.mean(aux_losses):.3f}" if aux_losses else "")
              + (f" multi {np.mean(multi_losses):.3f}" if multi_losses else ""), flush=True)
        if batch_ix % args.eval_every == 0 or elapsed >= total_s or batch_ix == args.batches:
            res = evaluate(model, "valid", n_seqs=args.val_seqs)
            rec = {"batch": batch_ix, "minutes": elapsed / 60, "loss": float(np.mean(losses)),
                   "wp": res["weighted_pearson"], "t0": res["t0"], "t1": res["t1"]}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print("  eval", rec, flush=True)
            if res["weighted_pearson"] > best:
                best = res["weighted_pearson"]
                torch.save(checkpoint(model, args), run / "best.pt")
    torch.save(checkpoint(model, args), run / "last.pt")
    print("best val WP", best)


if __name__ == "__main__":
    main()
