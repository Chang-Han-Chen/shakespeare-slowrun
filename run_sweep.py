"""Orchestrate the weight-decay x epoch sweep across GPUs, with skip-on-overfit.

Scheduling: a pool of `--gpus` GPU slots is fed by a global job queue. Each
weight-decay value is its own *ladder* climbed sequentially up the epoch counts,
stopping once the final val loss rises (skip-on-overfit) -- so within one WD the
rungs are dependent and cannot overlap. But rungs from *different* WDs are
independent, so the scheduler interleaves them: whenever a GPU frees up it pulls
the next ready rung of any still-climbing WD. This keeps all GPUs busy as long as
at least that many WD ladders are still live (only the tail, when fewer than
`--gpus` ladders remain, leaves a GPU idle -- unavoidable given the dependency).

This replaces the old static "one WD ladder per GPU" assignment, which left GPUs
idle whenever the WD values did not divide evenly or ladders finished early.
Results are identical -- only the GPU packing / wall-clock changes.

Examples
--------
  python run_sweep.py --gpus 4 --schedule constant --lr 1e-3
  python run_sweep.py --gpus 4 --schedule cosine   --lr 1e-3   # for the constant-vs-cosine check
  python run_sweep.py --prefix w128_sweep --d_model 128 --schedule cosine --lr 1e-3
  python run_sweep.py --gpu_ids 0 2 3 --schedule cosine --lr 1e-3
"""
import argparse
import json
import os
import queue
import subprocess
import threading


def run_one(gpu, wd, E, sched, lr, outdir, args):
    out = f"{outdir}/{args.prefix}_{sched}_wd{wd}_ep{E}"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = ["python", "train.py",
           "--n_layer", str(args.n_layer),
           "--d_model", str(args.d_model),
           "--n_head", str(args.n_head),
           "--schedule", sched, "--lr", str(lr), "--wd", str(wd), "--epochs", str(E),
           "--eval_batches", str(args.eval_batches),
           "--out", out, "--save_ckpt", "0"]
    subprocess.run(cmd, env=env, check=True)
    return json.load(open(out + ".json"))["final_val"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--gpu_ids", type=int, nargs="+", default=None,
                    help="explicit physical GPU IDs to use; overrides --gpus")
    ap.add_argument("--schedule", default="constant", choices=["constant", "cosine"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--wds", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.8, 1.6, 3.2])
    ap.add_argument("--ladder", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--eval_batches", type=int, default=50)
    ap.add_argument("--prefix", default="sweep")
    ap.add_argument("--outdir", default="runs")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # Per-WD ladder state. `pos` is the next rung index to submit; `best` is the
    # lowest final_val seen so far on that ladder; a WD leaves `active` once it
    # overfits or exhausts the ladder.
    pos = {wd: 0 for wd in args.wds}
    best = {wd: float("inf") for wd in args.wds}
    active = set(args.wds)
    in_flight = set()              # WDs with a rung currently running (max one each)

    free_gpus = list(args.gpu_ids if args.gpu_ids is not None else range(args.gpus))
    done = queue.Queue()           # finished jobs -> (gpu, wd, E, idx, val, err)
    running = 0

    def launch(gpu, wd, E, idx):
        def task():
            try:
                val = run_one(gpu, wd, E, args.schedule, args.lr, args.outdir, args)
                done.put((gpu, wd, E, idx, val, None))
            except Exception as e:                       # surface, don't swallow
                done.put((gpu, wd, E, idx, None, e))
        threading.Thread(target=task, daemon=True).start()

    error = None
    while True:
        # Greedily fill every free GPU with the next ready rung of any live WD.
        progress = True
        while progress and free_gpus:
            progress = False
            for wd in args.wds:                          # stable order for readability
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
            break                                        # nothing live and nothing ready

        gpu, wd, E, idx, val, err = done.get()           # wait for one rung to finish
        running -= 1
        in_flight.discard(wd)
        free_gpus.append(gpu)

        if err is not None:
            error = err
            active.clear()                               # stop launching new work
            if running == 0:
                break
            continue

        print(f"[gpu{gpu}] wd={wd} E={E} final_val={val:.4f}", flush=True)
        if val > best[wd] + 1e-4:                        # worse than best -> overfit
            print(f"[gpu{gpu}] wd={wd}: overfit at E={E}; skipping higher epoch counts", flush=True)
            active.discard(wd)
        else:
            best[wd] = min(best[wd], val)
            if pos[wd] >= len(args.ladder):              # exhausted ladder w/o overfit
                active.discard(wd)

    if error is not None:
        raise error
    print("sweep complete ->", args.outdir)


if __name__ == "__main__":
    main()
