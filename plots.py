"""Make figures from runs/. Requires matplotlib.

  overfit.png   : final val_bpc vs epochs, one line per (schedule, WD)
  wd_ucurve.png : best val_bpc vs WD (per schedule)
  distill.png   : bpc bars for mean_member / ensemble / off-policy / on-policy
"""
import glob
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
FIGS = os.path.join(RUNS, "figs")
LN2 = math.log(2.0)
os.makedirs(FIGS, exist_ok=True)
_PAT = re.compile(r"sweep_(\w+)_wd([0-9.]+)_ep(\d+)\.json$")


def load_sweep():
    data = {}
    for f in glob.glob(os.path.join(RUNS, "sweep_*_wd*_ep*.json")):
        m = _PAT.search(os.path.basename(f))
        if not m:
            continue
        key = (m.group(1), float(m.group(2)))
        data.setdefault(key, []).append((int(m.group(3)), json.load(open(f))["final_val_bpc"]))
    for k in data:
        data[k].sort()
    return data


def fig_overfit(data):
    plt.figure(figsize=(6, 4))
    for (sched, wd), pts in sorted(data.items()):
        plt.plot([e for e, _ in pts], [v for _, v in pts], marker="o", label=f"{sched} wd={wd}")
    plt.xscale("log", base=2)
    plt.xlabel("epochs")
    plt.ylabel("final val (bits/char)")
    plt.title("Epoch sweep (overfitting)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "overfit.png"), dpi=130)
    plt.close()


def fig_ucurve(data):
    best = {}
    for (sched, wd), pts in data.items():
        best.setdefault(sched, []).append((wd, min(v for _, v in pts)))
    plt.figure(figsize=(6, 4))
    for sched, pts in best.items():
        pts.sort()
        plt.plot([w for w, _ in pts], [v for _, v in pts], marker="o", label=sched)
    plt.xscale("log", base=2)
    plt.xlabel("weight decay")
    plt.ylabel("best val (bits/char)")
    plt.title("Weight-decay U-curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "wd_ucurve.png"), dpi=130)
    plt.close()


def fig_distill():
    off = os.path.join(RUNS, "distill_off.json")
    on = os.path.join(RUNS, "distill_on.json")
    src = off if os.path.exists(off) else (on if os.path.exists(on) else None)
    if src is None:
        return
    j = json.load(open(src))
    bars = {"mean_member": j["mean_member"] / LN2, "ensemble": j["ensemble"] / LN2}
    if os.path.exists(off):
        bars["distill_off"] = json.load(open(off))["student_best_bpc"]
    if os.path.exists(on):
        bars["distill_on"] = json.load(open(on))["student_best_bpc"]
    plt.figure(figsize=(6, 4))
    plt.bar(list(bars), list(bars.values()))
    plt.ylabel("val (bits/char)")
    plt.title("Ensemble distillation")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "distill.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    d = load_sweep()
    if d:
        fig_overfit(d)
        fig_ucurve(d)
    fig_distill()
    print("wrote figures to", FIGS)
