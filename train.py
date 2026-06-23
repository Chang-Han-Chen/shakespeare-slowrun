"""Train one model. Linear warmup -> constant or cosine-to-0. Logs val curve.

Example:
  python train.py --n_layer 4 --d_model 256 --n_head 4 --wd 0.8 \
      --epochs 16 --schedule constant --out runs/s1_wd0.8
"""
import argparse
import csv
import dataclasses
import json
import math
import os
import time

import torch

from common import DataLoader, LN2, evaluate, get_device, load_meta
from model import ModelConfig, Transformer


def lr_at(step, args):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    if args.schedule == "constant":
        return args.lr
    prog = min(1.0, (step - args.warmup) / max(1, args.total_steps - args.warmup))
    return 0.5 * args.lr * (1.0 + math.cos(math.pi * prog))


def configure_optimizer(model, lr, wd, betas):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": wd},
              {"params": nodecay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--epochs", type=float, default=8.0)
    ap.add_argument("--steps_per_epoch", type=int, default=122)
    ap.add_argument("--total_steps", type=int, default=0, help=">0 overrides epochs")
    ap.add_argument("--eval_interval", type=int, default=0, help="0 -> once per epoch")
    ap.add_argument("--eval_batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/run")
    ap.add_argument("--save_ckpt", type=int, default=1)
    args = ap.parse_args()

    if args.total_steps <= 0:
        args.total_steps = max(1, int(round(args.epochs * args.steps_per_epoch)))
    if args.eval_interval <= 0:
        args.eval_interval = args.steps_per_epoch

    torch.manual_seed(args.seed)
    device = get_device(args.device)
    meta = load_meta()
    cfg = ModelConfig(vocab_size=meta["vocab_size"], n_layer=args.n_layer,
                      n_head=args.n_head, d_model=args.d_model, block_size=args.block_size)
    model = Transformer(cfg).to(device)
    loader = DataLoader(args.block_size, args.batch_size, device)
    opt = configure_optimizer(model, args.lr, args.wd, (0.9, 0.95))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    nparams = model.num_params()
    print(f"device={device} params={nparams:,} total_steps={args.total_steps} "
          f"lr={args.lr} wd={args.wd} sched={args.schedule} seed={args.seed}", flush=True)

    rows, best_val, step_times, t0 = [], float("inf"), [], time.time()
    for step in range(args.total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        ts = time.time()
        x, y = loader.get_batch("train")
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        step_times.append(time.time() - ts)

        if (step + 1) % args.eval_interval == 0 or step == args.total_steps - 1:
            vloss, vbpc = evaluate(model, loader, "val", args.eval_batches)
            tloss, tbpc = evaluate(model, loader, "train", args.eval_batches)
            best_val = min(best_val, vloss)
            epoch = (step + 1) / args.steps_per_epoch
            sps = len(step_times) / sum(step_times)
            print(f"step {step+1}/{args.total_steps} ep {epoch:.1f} "
                  f"train {tloss:.4f}/{tbpc:.3f}bpc val {vloss:.4f}/{vbpc:.3f}bpc "
                  f"lr {opt.param_groups[0]['lr']:.2e} {sps:.1f} it/s", flush=True)
            rows.append(dict(step=step + 1, epoch=round(epoch, 3),
                             train_loss=tloss, val_loss=vloss,
                             train_bpc=tbpc, val_bpc=vbpc))

    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = dict(args=vars(args), params=nparams, best_val=best_val,
                   best_val_bpc=best_val / LN2, final_val=rows[-1]["val_loss"],
                   final_val_bpc=rows[-1]["val_bpc"],
                   steps_per_sec=len(step_times) / sum(step_times),
                   wall_sec=time.time() - t0)
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    if args.save_ckpt:
        torch.save({"model": model.state_dict(), "cfg": dataclasses.asdict(cfg)},
                   args.out + ".pt")
    print(f"DONE best_val={best_val:.4f} ({best_val/LN2:.3f} bpc) "
          f"final_val={rows[-1]['val_loss']:.4f} wall={summary['wall_sec']:.0f}s "
          f"it/s={summary['steps_per_sec']:.1f}", flush=True)


if __name__ == "__main__":
    main()
