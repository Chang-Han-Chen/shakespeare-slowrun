"""Orchestrate distillation WD x epoch sweeps across GPUs.

Each weight-decay value is climbed as a sequential epoch ladder with
skip-on-overfit, matching run_sweep.py's semantics. Rungs from different WDs are
interleaved across a GPU pool.

Examples
--------
  python run_distill_sweep.py --teachers "runs/ens_lowwd_ep8_m*.pt" \
      --mode off_policy --prefix lowwd_ep8_off --gpus 4
  python run_distill_sweep.py --teachers "runs/ens_m*.pt" \
      --mode on_policy --prefix onpol --gpu_ids 0 2 3
"""
import argparse
import json
import os
import queue
import subprocess
import threading

from common import LN2


def run_one(gpu, wd, E, args):
    out = f"{args.outdir}/{args.prefix}_{args.mode}_wd{wd}_ep{E}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [
        "python", "distill.py",
        "--teachers", args.teachers,
        "--mode", args.mode,
        "--objective", args.objective,
        "--schedule", args.schedule,
        "--lr", str(args.lr),
        "--wd", str(wd),
        "--epochs", str(E),
        "--real_frac", str(args.real_frac),
        "--syn_tokens", str(args.syn_tokens),
        "--rollout_refresh", str(args.rollout_refresh),
        "--gen_temp", str(args.gen_temp),
        "--eval_batches", str(args.eval_batches),
        "--out", out,
    ]
    if args.init_from:
        cmd.extend(["--init_from", args.init_from])
    if args.syn_cache:
        cmd.extend(["--syn_cache", args.syn_cache])
    subprocess.run(cmd, env=env, check=True)
    with open(out + ".json") as f:
        j = json.load(f)
    return j.get("student_final", j["student_best"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", required=True, help="teacher checkpoint glob")
    ap.add_argument("--mode", choices=["off_policy", "on_policy"], default="off_policy")
    ap.add_argument("--objective", choices=["forward_kl", "backward_kl"], default="forward_kl")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--gpu_ids", type=int, nargs="+", default=None,
                    help="explicit physical GPU IDs to use; overrides --gpus")
    ap.add_argument("--schedule", default="cosine", choices=["constant", "cosine"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wds", type=float, nargs="+",
                    default=[0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6])
    ap.add_argument("--ladder", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--real_frac", type=float, default=0.5)
    ap.add_argument("--syn_tokens", type=int, default=200000)
    ap.add_argument("--syn_cache", default="",
                    help="optional off_policy token-buffer cache path, shared across sweep jobs")
    ap.add_argument("--rollout_refresh", type=int, default=1)
    ap.add_argument("--gen_temp", type=float, default=1.0)
    ap.add_argument("--eval_batches", type=int, default=50)
    ap.add_argument("--init_from", default="")
    ap.add_argument("--outdir", default="runs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    pos = {wd: 0 for wd in args.wds}
    best = {wd: float("inf") for wd in args.wds}
    active = set(args.wds)
    in_flight = set()

    free_gpus = list(args.gpu_ids if args.gpu_ids is not None else range(args.gpus))
    done = queue.Queue()
    running = 0

    def launch(gpu, wd, E, idx):
        def task():
            try:
                val = run_one(gpu, wd, E, args)
                done.put((gpu, wd, E, idx, val, None))
            except Exception as e:
                done.put((gpu, wd, E, idx, None, e))
        threading.Thread(target=task, daemon=True).start()

    error = None
    while True:
        progress = True
        while progress and free_gpus:
            progress = False
            for wd in args.wds:
                if wd in active and wd not in in_flight and pos[wd] < len(args.ladder):
                    gpu = free_gpus.pop()
                    idx, E = pos[wd], args.ladder[pos[wd]]
                    pos[wd] += 1
                    in_flight.add(wd)
                    running += 1
                    launch(gpu, wd, E, idx)
                    progress = True
                    if not free_gpus:
                        break

        if running == 0:
            break

        gpu, wd, E, idx, val, err = done.get()
        running -= 1
        in_flight.discard(wd)
        free_gpus.append(gpu)

        if err is not None:
            error = err
            active.clear()
            if running == 0:
                break
            continue

        print(f"[gpu{gpu}] wd={wd} E={E} final={val:.4f} ({val / LN2:.3f} bpc)", flush=True)
        if val > best[wd] + 1e-4:
            print(f"[gpu{gpu}] wd={wd}: overfit at E={E}; skipping higher epoch counts", flush=True)
            active.discard(wd)
        else:
            best[wd] = min(best[wd], val)
            if pos[wd] >= len(args.ladder):
                active.discard(wd)

    if error is not None:
        raise error
    print("distill sweep complete ->", args.outdir)


if __name__ == "__main__":
    main()
