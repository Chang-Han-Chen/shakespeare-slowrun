"""Orchestrate the weight-decay x epoch sweep across GPUs, with skip-on-overfit.

For each weight-decay value, climb the epoch ladder; stop adding higher epoch
counts once the final val loss increases (clear overfitting). Weight-decay values
are spread round-robin across GPUs (one ladder per worker thread -> one GPU).

Examples
--------
  python run_sweep.py --gpus 4 --schedule constant --lr 1e-3
  python run_sweep.py --gpus 4 --schedule cosine   --lr 1e-3   # for the constant-vs-cosine check
"""
import argparse
import json
import os
import subprocess
import threading


def run_one(gpu, wd, E, sched, lr, outdir):
    out = f"{outdir}/sweep_{sched}_wd{wd}_ep{E}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = ["python", "train.py", "--n_layer", "4", "--d_model", "256", "--n_head", "4",
           "--schedule", sched, "--lr", str(lr), "--wd", str(wd), "--epochs", str(E),
           "--out", out, "--save_ckpt", "0"]
    subprocess.run(cmd, env=env, check=True)
    return json.load(open(out + ".json"))["final_val"]


def worker(gpu, wds, ladder, sched, lr, outdir):
    for wd in wds:
        best = float("inf")
        for E in ladder:
            cur = run_one(gpu, wd, E, sched, lr, outdir)
            print(f"[gpu{gpu}] wd={wd} E={E} final_val={cur:.4f}", flush=True)
            if cur > best + 1e-4:          # got worse than the best seen -> overfit
                print(f"[gpu{gpu}] wd={wd}: overfit at E={E}; skipping higher epoch counts", flush=True)
                break
            best = min(best, cur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--schedule", default="constant", choices=["constant", "cosine"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wds", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.8, 1.6, 3.2])
    ap.add_argument("--ladder", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--outdir", default="runs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    buckets = [[] for _ in range(args.gpus)]
    for i, wd in enumerate(args.wds):
        buckets[i % args.gpus].append(wd)

    threads = []
    for g in range(args.gpus):
        if not buckets[g]:
            continue
        t = threading.Thread(target=worker,
                             args=(g, buckets[g], args.ladder, args.schedule, args.lr, args.outdir))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    print("sweep complete ->", args.outdir)


if __name__ == "__main__":
    main()
