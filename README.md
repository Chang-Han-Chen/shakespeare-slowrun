# TinyShakespeare: regularization, ensembling & distillation (data-limited LM)

A minimal, char-level reproduction of the core findings of **"Pre-training under
infinite compute"** (arXiv:2509.14786) on Karpathy's TinyShakespeare, plus an
extra research probe on **ensemble distillation**. The code is deliberately small
(standard Llama2-style transformer, no nanoGPT tricks) for fast iteration and few
bugs.

## Why / research context

Data is fixed and tiny (~1M characters), compute is "free". Questions:

1. **Regularization beats overfitting.** With the standard recipe (low weight
   decay) more epochs overfit; with heavily-tuned weight decay the val loss
   improves monotonically to a better asymptote. (Paper findings 1–2.)
2. **Ensembling + distillation.** A K-model ensemble beats any single member;
   distilling it into one model retains most of that gain. (Paper finding 3.)
3. **The probe (our "alpha").** Is an **on-policy, mode-covering (forward-KL)**
   distillation — student generates the rollouts, the teacher ensemble labels the
   student-visited states — better than the classic **off-policy GKD** (teacher
   generates the rollouts) at equal compute? Motivation: an ensemble of diverse
   members is a cheap proxy for a *robust value function with multiple
   perspectives*; on-policy training fixes train/inference mismatch, which is
   where generalization should come from.

## Status

**Done & validated** (on a CPU box; see *Validation* below): `prepare.py`,
`model.py`, `common.py`, `train.py`, `distill.py`, `run_sweep.py`, `plots.py`,
scripts. Data pipeline, training loop, eval, checkpointing, and **both
distillation modes** run end-to-end; param counts and loss curves look right.

**To do (this VM, 4 GPUs):** run Phases 1, 2, 4, 5, 6 below. Nothing is
checkpoint/resume-bound here — the only reason the experiments were not run
already is that the authoring sandbox was CPU-only and capped shell calls at 45s.
A normal GPU VM has neither limit.

## Quickstart

```bash
cd tinyshakespeare_distill
# 1) install a CUDA torch build (see requirements.txt), numpy, matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy matplotlib
# 2) data (regenerated locally; data/ is gitignored)
python prepare.py
# 3) smoke check the wiring on one GPU
python train.py --n_layer 2 --d_model 128 --n_head 2 --total_steps 50 --out runs/smoke --save_ckpt 0
```

`common.get_device()` auto-selects CUDA → MPS → CPU, so every command below picks
up the GPU automatically. Pin specific GPUs with `CUDA_VISIBLE_DEVICES`.

## Repository layout

| file | purpose |
|------|---------|
| `prepare.py` | download TinyShakespeare, char-tokenize, 90/10 split → `data/{train,val}.bin`, `meta.pkl` |
| `model.py` | Llama2-style transformer: RMSNorm, RoPE, SwiGLU, causal SDPA, no biases, untied head |
| `common.py` | device select, memmap `DataLoader`, `evaluate()` (returns nats **and** bits/char) |
| `train.py` | train one model; warmup→constant/cosine LR; AdamW; decoupled WD on 2D params; CSV+JSON+`.pt` |
| `distill.py` | ensemble teacher + student; `off_policy` GKD and `on_policy` forward-KL; reports retention |
| `run_sweep.py` | WD×epoch grid across GPUs with **skip-on-overfit** |
| `plots.py` | figures from `runs/` (overfit curves, WD U-curve, distillation bars) |
| `scripts/` | `prepare.sh`, `lr_sweep.sh`, `ensemble_distill.sh` |

## Model size ladder

Aspect ratio fixed at **d_model = 64 × n_layer** (so it is never skewed),
`n_head = n_layer`, `head_dim = 64`, SwiGLU hidden ≈ `round_up(8/3·d, 32)`.

| tag | n_layer | d_model | n_head | params | role |
|-----|---------|---------|--------|--------|------|
| S0 | 2 | 128 | 2 | **0.42M** (measured) | smoke test |
| **S1** | **4** | **256** | **4** | **3.25M** (measured) | **headline model** |
| S2 | 6 | 384 | 6 | ~10.7M | scaling (deferred) |
| S3 | 8 | 512 | 8 | ~25M | scaling (deferred) |

## Conventions & locked decisions

- **Tokens:** vocab = **65** chars. Train = 1,003,854 tok, val = 111,540 tok.
- **Batch/context:** `block_size=128`, `batch_size=64` → **8,192 tok/step**,
  **≈122 steps / effective epoch**.
- **LR schedule:** **100-step linear warmup, then CONSTANT** (chosen for speed).
  `train.py --schedule cosine` decays to 0 over the run's horizon.
  ⚠️ **Open question to settle first (Phase 2):** does constant LR show
  overfitting as clearly as cosine? Run the WD sweep with **both** schedules and
  compare; if constant hides the overfit U-turn, switch the headline to cosine.
- **Weight-decay grid:** `{0.1, 0.2, 0.4, 0.8, 1.6, 3.2}` (×2). `0.1` is the
  standard-recipe baseline that should overfit. If the optimum lands on `3.2`,
  extend to `6.4`.
- **Epoch ladder:** `{1, 2, 4, 8, 16, 32, 64}` with **skip-on-overfit** per
  (model, WD) cell — stop climbing once final val loss rises. `run_sweep.py` does
  this automatically.
- **Ensemble:** **K=4** (different seeds). **Student = same size** as a member.
  Param-scaling (S2/S3) is **deferred**.
- **Optimizer:** AdamW β=(0.9, 0.95), grad-clip 1.0, decoupled WD applied to 2D
  params only (norms/embeddings... embeddings are 2D so they *are* decayed, like
  nanoGPT), **dropout = 0** (weight decay is the only regularizer under study).
- **Distillation loss:** **forward KL( teacher ‖ student )** = mode-covering
  soft-label CE.

## Experiment plan & exact commands

### Phase 1 — pick the learning rate (S1)
```bash
bash scripts/lr_sweep.sh            # {3e-4,1e-3,3e-3}, 400 steps, wd=0.1
```
Pick the LR with lowest val in `runs/lr_*.json`; use it everywhere below (call it `$LR`).

### Phase 2 — headline WD × epoch sweep (overfit + U-curve), and constant-vs-cosine
```bash
python run_sweep.py --gpus 4 --schedule constant --lr $LR     # the chosen recipe
python run_sweep.py --gpus 4 --schedule cosine   --lr $LR     # comparison
python plots.py
```
Outputs `runs/sweep_<sched>_wd<wd>_ep<E>.{csv,json}`.
**Expect:** with `wd=0.1`, val U-turns up as epochs grow (overfit); higher WD
flattens it and reaches a lower best val → a U-shaped *best-val-vs-WD* curve with
its minimum well above 0.1. Read off the **best (WD, epoch)** → `$BESTWD`, `$BESTEP`.

### Phase 3 — parameter scaling — **DEFERRED** (do after 2/4/5 look good)
Re-run Phase 2 for S2/S3 at their best WD to show "regularize, then scale".

### Phases 4 & 5 — ensemble (K=4) + distillation
```bash
bash scripts/ensemble_distill.sh $BESTWD $LR $BESTEP
python plots.py
```
Trains 4 members (one per GPU), then distills into a same-size student with
**off-policy GKD** (`runs/distill_off.*`) and **on-policy forward-KL**
(`runs/distill_on.*`).
**Expect:** ensemble val < best member; both distilled students beat a
from-scratch member; compare `retention` and val(bpc) of off vs on policy.

### Phase 6 — figures
```bash
python plots.py     # -> runs/figs/{overfit,wd_ucurve,distill}.png
```

## Metrics & what success looks like

- Primary metric: **validation bits/char** (`val_loss / ln 2`).
- `distill.py` prints per-teacher val, **mean_member**, **ensemble**, student best,
  and **retention = (mean_member − student) / (mean_member − ensemble)** (1.0 =
  student fully matches the ensemble; the paper saw ~0.83 retaining the gain).
- Reproduction is **qualitative** (toy scale) — look for the *shapes*: overfit
  U-turn, WD U-curve, ensemble < member, distillation recovering most of the gap.

## The research question (the probe)

At equal compute, does **on-policy forward-KL** distillation give a lower-val /
higher-retention student than **off-policy GKD**? If yes, that's early evidence
that letting the student visit its own states while a diverse teacher-ensemble
supplies a dense, mode-covering signal is the more data-efficient route — the
"ensemble-as-robust-value-function" intuition. Knobs that matter: `--real_frac`
(off-policy real/synthetic mix), `--rollout_refresh` (on-policy staleness),
`--gen_temp`, and K.

## Validation already done

Authoring box was **CPU-only, 4 cores** (no GPU). All correctness checks passed:

- `prepare.py`: 1,115,394 chars, vocab 65, splits as above.
- Param counts: **S0 = 418,688**, **S1 = 3,246,848** (match the ladder).
- Training: loss decreases; CSV/JSON/`.pt` written; constant & cosine schedules work.
- `distill.py`: loads K teachers, computes ensemble (already saw ensemble <
  mean_member), runs **both** modes incl. synthetic-buffer build and on-policy
  rollouts.
- **Speed (CPU, for reference only):** S0 ≈ 9.6 it/s, **S1 ≈ 1.4 it/s**. On GPU
  this should be ~1–2 orders faster; the full plan is minutes-to-an-hour on 4 GPUs.

`runs/smoke_*` are leftover smoke artifacts (gitignored) — safe to delete.

## Implementation notes / gotchas

- **Multi-GPU:** models are tiny — **no DDP**. Parallelize by running independent
  jobs pinned with `CUDA_VISIBLE_DEVICES` (already done in `run_sweep.py` and
  `ensemble_distill.sh`). 4 GPUs comfortably hold one S1 each.
- **`torch.load(..., weights_only=False)`** is used to restore the config dict;
  fine since we wrote the checkpoints ourselves.
- **RoPE** needs even `head_dim` (it's 64 throughout). `evaluate()` samples random
  val batches (estimate); bump `--eval_batches` for tighter final numbers.
- **On-policy cost:** generation is autoregressive (the slow part). `--rollout_refresh N`
  reuses rollouts for N steps to amortize; `N=1` is purest on-policy.
- **Run naming feeds `plots.py`:** keep `sweep_<sched>_wd<wd>_ep<E>`, `lr_<lr>`,
  `ens_m<seed>`, `distill_off`, `distill_on`.
- **Git lock files:** the initial commit was made on a macOS-mounted FS that would
  not let git delete its temp `.git/*.lock` files. The commit is valid (`git log`
  works). On the VM's native disk these are removable — if git ever reports a lock,
  run `rm -f .git/index.lock .git/HEAD.lock`, or just copy the working tree.

## Possible extensions

K>4; smaller distilled student (compression, like the paper's 8×); reverse-KL vs
forward-KL on-policy; ensemble-disagreement as an explicit value/uncertainty
signal; mixing hard-label CE into the distillation objective.
