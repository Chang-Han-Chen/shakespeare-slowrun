# Results — TinyShakespeare regularization / ensemble-distillation

Run on a 4× RTX 4090 VM. Model = **S1** (4 layer, d_model 256, 4 head, 3,246,848
params). Data: TinyShakespeare char-level, 1,003,854 train / 111,540 val tokens,
vocab 65. Batch 64 × block 128 = 8,192 tok/step, ≈122 steps/effective epoch.

Primary metric: **validation bits/char** (`val_loss / ln 2`). Eval samples 50
random val batches → roughly **±0.01 bpc** of noise; differences below that are
not meaningful.

> Status: Phases 1–6 complete for the S1 headline run. Additional K=8 ensemble
> and model-scaling probes complete through S3; see §9-§13.
> Locked teacher recipe: cosine, LR=1e-3, WD=12.8, 64 epochs.

---

## 1. Phase 1 — learning rate (S1, constant LR, wd=0.1, 400 steps)

| LR | best val (bpc) |
|------|------|
| **1e-3** | **2.348** ✅ |
| 3e-3 | 2.390 |
| 3e-4 | 2.422 |

**→ `$LR = 1e-3`** (used everywhere below).

---

## 2. Phase 2 — weight-decay × epoch sweep, constant vs cosine

Each cell is `final_val` in **bits/char**; ladders climb epochs with
skip-on-overfit (stop once final val rises). `$LR = 1e-3` throughout.

### 2.1 Constant schedule (warmup → constant LR)

| wd \ ep | 1 | 2 | 4 | 8 | 16 | 32 | 64 | best |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 2.840 | 2.454 | 2.298 | **2.192** | 2.302 | | | E8 |
| 0.2 | 2.844 | 2.455 | 2.303 | **2.197** | 2.292 | | | E8 |
| 0.4 | 2.827 | 2.467 | 2.289 | **2.184** | 2.259 | | | E8 |
| 0.8 | 2.828 | 2.464 | 2.305 | **2.192** | 2.201 | | | E8 |
| 1.6 | 2.836 | 2.473 | 2.307 | 2.206 | **2.190** | 2.218 | | E16 |
| 3.2 | 2.852 | 2.500 | 2.378 | 2.245 | 2.218 | 2.195 | **2.194** | E64 |

- **Overfit U-turn: present.** Low WD bottoms at E8 and rises ~0.1 bpc by E16.
- **Higher WD delays overfitting** (optimum epoch moves 8 → 16 → 64).
- **WD U-curve: FLAT.** Best-per-WD spans only 2.184–2.197 bpc — entirely within
  the ±0.01 eval-noise floor. Constant LR's persistent gradient noise acts as an
  implicit regularizer and **masks** the weight-decay effect.

### 2.2 Cosine schedule (warmup → cosine decay to 0)

| wd \ ep | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | best |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 2.836 | 2.458 | 2.251 | **2.152** | 2.292 | | | | | E8 |
| 0.2 | 2.834 | 2.454 | 2.249 | **2.151** | 2.278 | | | | | E8 |
| 0.4 | 2.831 | 2.452 | 2.248 | **2.143** | 2.248 | | | | | E8 |
| 0.8 | 2.829 | 2.449 | 2.251 | **2.146** | 2.227 | | | | | E8 |
| 1.6 | 2.835 | 2.453 | 2.239 | **2.128** | 2.183 | | | | | E8 |
| 3.2 | 2.849 | 2.467 | 2.247 | 2.117 | **2.116** | 2.262 | | | | E16 |
| 6.4 | 2.875 | 2.493 | 2.274 | 2.137 | 2.092 | **2.083** | 2.203 | | | E32 |
| 12.8 | 2.962 | 2.584 | 2.367 | 2.212 | 2.133 | 2.084 | **2.060** | 2.126 | | E64 |
| 25.6 | 3.185 | 2.862 | 2.656 | 2.471 | 2.342 | 2.210 | 2.131 | **2.086** | 2.094 | E128 |

- **Lower floor than constant** (best 2.083 vs 2.184 bpc): annealing settles into
  the minimum instead of bouncing around it.
- **Overfit U-turn: present and clean** at every WD.
- **WD U-curve: RESOLVED and bracketed.** It improves through wd=12.8, then
  worsens at wd=25.6.

### 2.3 The headline finding (constant-vs-cosine question settled → cosine)

Best val per WD (best over the epoch ladder), cosine:

| wd | 0.1 | 0.2 | 0.4 | 0.8 | 1.6 | 3.2 | 6.4 | 12.8 | 25.6 |
|----|-----|-----|-----|-----|-----|-----|-----|------|------|
| best bpc | 2.152 | 2.151 | 2.143 | 2.146 | 2.128 | 2.116 | 2.083 | **2.060** | 2.086 |
| optimum epoch | 8 | 8 | 8 | 8 | 8 | 16 | 32 | 64 | 128 |

Two distinct, separable effects (cosine):

1. **WD helps at *fixed* compute.** At E=8: 2.152 → 2.117 as wd 0.1 → 3.2. So
   weight decay lowers val directly as a regularizer, not only by unlocking epochs.
2. **WD makes *more compute useful*.** The optimal epoch marches right (8 → 16 →
   32 → 64 → 128) as WD grows: low WD overfits if you keep training; the right WD flips the
   sign of "more compute" from *harmful* to *helpful* and reaches a lower floor.

This is the paper's findings 1–2 reproduced: **regularize, then spend compute.**

**Locked headline recipe:** `$BESTWD = 12.8`, `$BESTEP = 64`, `$LR = 1e-3`,
`schedule = cosine`. The turn is bracketed by wd=25.6, whose best rung is worse
than wd=12.8 by ~0.026 bpc.

---

## 3. Phases 4 & 5 — ensemble + distillation

Four S1 teachers were trained at the locked recipe, one per GPU.

| member | seed | best bpc | final bpc |
|---|---:|---:|---:|
| ens_m0 | 0 | 2.062 | 2.068 |
| ens_m1 | 1 | 2.067 | 2.067 |
| ens_m2 | 2 | 2.044 | 2.045 |
| ens_m3 | 3 | 2.066 | 2.066 |

`distill.py`'s shared evaluation sample reported:

| metric | bpc |
|---|---:|
| mean member | 2.059 |
| ensemble | **1.975** |

The ensemble beats the average member by ~0.084 bpc, so there is a real ensemble
gap to distill.

| student | mode | best bpc | retention | wall time |
|---|---|---:|---:|---:|
| distill_off | off-policy GKD, 50% real / 50% teacher synthetic | **1.989** | **84.0%** | 236s |
| distill_on | pure on-policy forward-KL, rollout_refresh=1 | 2.059 | 0.4% | 2624s |

**Initial probe result:** at this exact equal-step budget, the from-scratch
pure-rollout on-policy variant did **not** beat off-policy. Off-policy recovered
most of the ensemble gain and was ~11× faster wall-clock. Pure on-policy matched
roughly the mean teacher/member level but retained essentially none of the
ensemble advantage.

Interpretation at this stage: the "student visits its own states" idea needs a
warm start and a real-data anchor; see §8 for the mixed warm-start on-policy
result that supersedes this first pure-rollout attempt.

---

## 4. Method / infrastructure notes

- **GPU scheduler improved.** `run_sweep.py` was rewritten from "one WD-ladder per
  GPU" (which left GPUs idle on uneven WD counts / early-finishing ladders) to a
  **4-GPU pool fed by a global job queue**: rungs from different WD ladders
  interleave across whichever GPU is free, so all 4 stay busy while ≥4 ladders are
  live. Skip-on-overfit semantics and results are unchanged — only wall-clock /
  packing. (A single-WD ladder is inherently sequential, so it uses one GPU.)
- **No DDP / no grad accumulation** — deliberately. Models are tiny (~1.4 GB of
  24 GB, GPU ~0–26% utilized, CPU-bound batch assembly). The workload is many
  independent runs, so task-level parallelism (one model per GPU) dominates; DDP
  would add all-reduce overhead for no compute gain, and grad accumulation would
  change the locked 8,192-tok/step recipe.

---

## 5. Locked recipe

| knob | value |
|------|-------|
| model | S1 (4×256, 4 head, 3.25M params) |
| schedule | **cosine** (decay to 0) — beats constant on both floor and WD-signal clarity |
| LR | **1e-3** |
| best WD | **12.8** |
| best epoch | **64** |
| ensemble | K=4, same-size members |
| best K=4 distilled student | **mixed on-policy forward KL**, 1.975 bpc |
| best K=8 distilled student | **mixed on-policy forward KL**, 1.971 bpc on 500-batch re-eval |
| width-128 K=8 distilled student | **mixed on-policy forward KL**, 1.988 bpc on 500-batch re-eval |
| width-384 K=8 distilled student | **mixed on-policy forward KL**, 1.966 bpc on 500-batch re-eval |

## 6. Figures

Generated by `python plots.py`:

- `runs/figs/overfit.png`
- `runs/figs/wd_ucurve.png`
- `runs/figs/distill.png`

## 7. Low-WD teacher ensemble probe

Hypothesis: individual members may be allowed to overfit because the ensemble
itself supplies regularization / multiple views for distillation.

Two `wd=0.1` teacher ensembles were trained and evaluated with 200 validation
batches:

| teacher recipe | mean member bpc | ensemble bpc | readout |
|---|---:|---:|---|
| wd=0.1, E8 | 2.150 | **2.040** | weak members, strong ensemble gain |
| wd=0.1, E16 | 2.283 | 2.046 | members overfit hard; ensemble still recovers much of it |

This supports the ensemble-as-regularizer intuition: even very overfit E16
members produce an ensemble far better than their mean member. But the low-WD
ensembles still do **not** beat the locked high-WD ensemble (`1.975 bpc`).

Off-policy student grid on the better low-WD teacher set (`wd=0.1, E8`) used
the same 50/50 real/synthetic GKD recipe and swept student WD/epoch. Best
completed final values:

| student wd | best epoch | final bpc | best-in-run bpc |
|---:|---:|---:|---:|
| 0.8 | 64 | 2.016 | 2.013 |
| **1.6** | **64** | **2.014** | **2.012** |
| 3.2 | 64 | 2.015 | 2.015 |
| 6.4 | 64 | 2.023 | 2.023 |

Interpretation: the low-WD teacher ensemble distills well and the student can
slightly beat the measured teacher ensemble, but it remains clearly worse than
the original high-WD off-policy student (`1.989 bpc`). The best current story is
not "let each member overfit completely"; it is closer to "regularize members
well, then ensemble and distill."

## 8. Warm-start on-policy KL probe

The first on-policy run trained the student from scratch with the locked
from-scratch recipe (`lr=1e-3`, `wd=12.8`, E64) and failed: best `2.059 bpc`,
essentially no ensemble-gain retention. A direct warm-start attempt with that
same aggressive optimizer also damaged the initialized member immediately, so it
was stopped.

The useful warm-start probes initialized the student from the best high-WD
member (`runs/ens_m2.pt`, about `2.04 bpc`) and fine-tuned with a gentler
optimizer: `lr=1e-4`, `wd=0`, `rollout_refresh=1`.

| data mix | objective | epochs | best bpc | final bpc | retention | readout |
|---|---|---:|---:|---:|---:|---|
| 100% student rollout | forward KL | 16 | 2.001 | 2.011 | 69.5% | stable improvement over member |
| 100% student rollout | backward KL | 16 | 2.002 | 2.012 | 67.6% | essentially tied |
| 100% student rollout | forward KL | 32 | 1.992 | 2.014 | 79.7% | close to off-policy, but drifts |
| 100% student rollout | backward KL | 32 | 1.993 | 2.014 | 78.7% | tied within eval noise |
| 50% real / 50% rollout | **forward KL** | 32 | **1.975** | **1.979** | **100.6%** | best result; matches/slightly beats ensemble sample |
| 50% real / 50% rollout | backward KL | 32 | 1.980 | 1.983 | 95.1% | strong, but behind forward KL |

The pure-rollout variant was missing the real-data anchor. With `50%` real data
included, warm-started on-policy becomes the best result so far: forward KL
reaches `1.975 bpc`, matching/slightly beating the measured ensemble sample and
clearly beating the off-policy student (`1.989 bpc`) on the same noisy evaluation
scale. Backward KL also improves strongly, but forward KL is better by ~0.005
bpc in this run.

`distill.py` now saves both final and best checkpoints. The best mixed forward
checkpoint is `runs/onpol_mixed50_warm_forward_lr1e-4_wd0_ep32.best.pt`.

## 9. K=8 ensemble and distillation probe

Question: do the main claims survive when the teacher ensemble grows from K=4
to K=8? We trained four additional locked-recipe members (`runs/ens_m4.pt` ...
`runs/ens_m7.pt`) and used all eight checkpoints as teachers.

### 9.1 Ensemble scaling

The ensemble comparison below uses the same 500 random validation batches for
each row (`runs/k8_reval_500.json`).

| system | bpc |
|---|---:|
| K=4 mean member | 2.066 |
| K=4 ensemble | 1.979 |
| K=8 mean member | 2.062 |
| K=8 ensemble | **1.960** |
| best K=8 member (`ens_m7`) | 2.045 |

The ensemble result clearly holds. K=8 improves the ensemble estimate by about
`0.020 bpc` over K=4 on the same 500-batch eval, while the average member quality
barely changes. The K=8 ensemble gap is large: mean member `2.062` -> ensemble
`1.960`.

### 9.2 K=8 distillation

Initial training-time evals used 50 batches, so the final comparison below uses
the same 500-batch re-eval for every best checkpoint.

| student | init | data / objective | best-run bpc | 500-batch bpc | retention vs K=8 |
|---|---|---|---:|---:|---:|
| original off-policy | scratch | 50% real / 50% teacher rollout, forward KL | 1.991 | 1.996 | 64.8% |
| matched off-policy | `ens_m7` | 50% real / 50% teacher rollout, forward KL | 1.969 | 1.977 | 83.1% |
| mixed on-policy | `ens_m7` | 50% real / 50% student rollout, forward KL | **1.965** | **1.971** | **88.7%** |
| mixed on-policy | `ens_m7` | 50% real / 50% student rollout, backward KL | 1.967 | 1.974 | 85.8% |
| off-policy then on-policy | off-policy best | 50% real / 50% student rollout, forward KL | 1.959 | 1.973 | 87.2% |

Readout:

- **Ensemble works more strongly at K=8.** K=8 ensemble is `1.960 bpc`, versus
  K=8 mean member `2.062 bpc`.
- **Off-policy still works, but the fair baseline is warm-started.** The original
  from-scratch off-policy recipe reaches only `1.996 bpc` on the 500-batch eval.
  Warm-starting the off-policy student from the best member improves to
  `1.977 bpc`.
- **On-policy still beats off-policy, but modestly.** Mixed on-policy forward KL
  from the same member reaches `1.971 bpc`, about `0.006 bpc` better than matched
  warm-start off-policy on the common 500-batch eval. This is a real directionally
  consistent result, but it is not a huge gap.
- **Forward KL remains better than backward KL.** Backward KL is close but behind
  forward KL by about `0.003 bpc` on the 500-batch eval.
- **The off-policy-best -> on-policy follow-up is not the winner after re-eval.**
  Its 50-batch best looked excellent (`1.959 bpc`), but the 500-batch score is
  `1.973 bpc`, slightly behind member-warm-start on-policy forward KL.

Conclusion: the K=8 probe supports the main story with a stronger ensemble and a
small on-policy-over-off-policy advantage. The critical correction is that the
comparison should be against **matched warm-start off-policy**, not only the old
from-scratch off-policy baseline.

## 10. Width-128 model-size probe

Question: what happens if we reduce model width while keeping depth fixed? This
probe uses `n_layer=4`, `d_model=128`, `n_head=4`, same data/batch/context.

### 10.1 LR and WD/epoch sweep

Short LR sweep at `wd=0.1`, 400 steps:

| LR | best val bpc |
|---|---:|
| 3e-4 | 2.650 |
| 1e-3 | 2.422 |
| **3e-3** | **2.412** |
| 6e-3 | 2.443 |
| 1e-2 | 2.466 |

Cosine WD/epoch sweep with `lr=3e-3`:

| wd | best epoch | best bpc |
|---:|---:|---:|
| 0.1 | 16 | 2.163 |
| 0.2 | 16 | 2.145 |
| 0.4 | 16 | 2.134 |
| 0.8 | 16 | 2.119 |
| 1.6 | 16/32 | 2.113 |
| 3.2 | 32 | 2.090 |
| **6.4** | **64** | **2.075** |
| 12.8 | 128 | 2.087 |
| 25.6 | 64 | 2.288 |

Locked width-128 teacher recipe: `lr=3e-3`, `wd=6.4`, `E64`, cosine. The
regularization story still holds, but the optimum shifts downward from the S1
recipe (`wd=12.8`) to `wd=6.4`.

### 10.2 K=8 ensemble and distillation

Eight width-128 members were trained with the locked recipe and evaluated on 500
shared validation batches (`runs/w128_ens_k8_eval_500.json`,
`runs/w128_k8_reval_500.json`).

| system | 500-batch bpc |
|---|---:|
| mean member | 2.064 |
| best member (`w128_ens_m3`) | 2.057 |
| K=8 ensemble | **1.960** |

Despite smaller width, the K=8 ensemble is essentially tied with the S1 K=8
ensemble (`1.960 bpc`). The ensemble gap remains large: mean member `2.064` ->
ensemble `1.960`.

Distillation, same K=8 comparison shape as §9:

| student | init | data / objective | best-run bpc | 500-batch bpc | retention vs K=8 |
|---|---|---|---:|---:|---:|
| original off-policy | scratch | 50% real / 50% teacher rollout, forward KL | 2.027 | 2.030 | 32.3% |
| matched off-policy | `w128_ens_m3` | 50% real / 50% teacher rollout, forward KL | 1.985 | 1.992 | 68.9% |
| mixed on-policy | `w128_ens_m3` | 50% real / 50% student rollout, forward KL | **1.981** | **1.988** | **73.5%** |
| mixed on-policy | `w128_ens_m3` | 50% real / 50% student rollout, backward KL | 1.984 | 1.991 | 70.3% |
| mixed on-policy | `w128_ens_m3` | forward KL, `lr=3e-4`, E16 | 1.982 | 1.990 | 71.1% |

Readout:

- **Ensemble still works extremely well.** Width-128 K=8 ensemble matches the
  S1 K=8 ensemble within eval noise.
- **Distillation is worse at smaller width.** Best width-128 student is
  `1.988 bpc`, far behind its `1.960 bpc` teacher ensemble and behind the S1 K=8
  best student (`1.971 bpc`).
- **On-policy still beats matched off-policy, but modestly.** Forward on-policy
  improves over matched off-policy by about `0.005 bpc` on the 500-batch eval.
- **Forward KL remains the better objective.** Backward KL is close but behind.

Interpretation: reducing width does not hurt the ensemble much, but it does hurt
the student's ability to absorb the ensemble. Capacity seems more important for
distillation than for teacher ensembling at this scale.

## 11. Width-384 fixed-depth model-size probe

Question: what happens if we widen the S1 architecture while keeping depth fixed?
This probe uses `n_layer=4`, `d_model=384`, `n_head=4`. This was already running
before we switched future scaling to the README ladder; §12 starts the depth+width
S2 run.

### 11.1 LR and WD/epoch sweep

Short LR sweep at `wd=0.1`, 400 steps:

| LR | best val bpc |
|---|---:|
| 3e-4 | 2.325 |
| **1e-3** | **2.282** |
| 3e-3 | 2.398 |

Cosine WD/epoch sweep with `lr=1e-3`:

| wd | best epoch | best bpc |
|---:|---:|---:|
| 0.1 | 8 | 2.134 |
| 0.2 | 8 | 2.133 |
| 0.4 | 8 | 2.144 |
| 0.8 | 8 | 2.123 |
| 1.6 | 8 | 2.112 |
| 3.2 | 8 | 2.106 |
| 6.4 | 16 | 2.066 |
| **12.8** | **32** | **2.049** |
| 25.6 | 64 | 2.068 |

Locked width-384 teacher recipe: `lr=1e-3`, `wd=12.8`, `E32`, cosine. Widening
shifts the best epoch left relative to S1 (`E64`) while keeping the best WD at
`12.8`.

### 11.2 K=8 ensemble and distillation

Eight width-384 members were trained with the locked recipe and evaluated on 500
shared validation batches (`runs/w384_ens_k8_eval_500.json`,
`runs/w384_k8_reval_500.json`).

| system | 500-batch bpc |
|---|---:|
| mean member | 2.055 |
| best member (`w384_ens_m7`) | 2.044 |
| K=8 ensemble | **1.961** |

The width-384 ensemble is essentially tied with S1 K=8 and width-128 K=8
(`~1.960-1.961 bpc`). Again, ensemble quality is much less sensitive to member
capacity than student distillation quality.

Distillation LR sweep after freezing the ensemble, E16, warm-started from
`w384_ens_m7`, `wd=0`:

| mode | LR | best-run bpc | retention |
|---|---:|---:|---:|
| on-policy forward | 3e-5 | 1.982 | 88.3% |
| on-policy forward | 1e-4 | 1.975 | 96.5% |
| on-policy forward | 3e-4 | 1.972 | 100.1% |
| on-policy forward | **1e-3** | **1.971** | **101.5%** |
| off-policy forward | 3e-5 | 1.989 | 79.7% |
| off-policy forward | 1e-4 | 1.982 | 88.6% |
| off-policy forward | 3e-4 | 1.976 | 95.8% |
| off-policy forward | **1e-3** | **1.974** | **97.7%** |

Final E32 comparison on the corrected common 500-batch eval:

| student | init | data / objective | best-run bpc | 500-batch bpc | retention vs K=8 |
|---|---|---|---:|---:|---:|
| original off-policy | scratch | 50% real / 50% teacher rollout, forward KL | 1.998 | 2.001 | 57.7% |
| matched off-policy | `w384_ens_m7` | 50% real / 50% teacher rollout, forward KL | 1.960 | 1.969 | 92.0% |
| mixed on-policy | `w384_ens_m7` | 50% real / 50% student rollout, forward KL, `lr=1e-3` | **1.953** | **1.966** | **94.7%** |
| mixed on-policy | `w384_ens_m7` | 50% real / 50% student rollout, backward KL, `lr=1e-3` | 1.956 | 1.969 | 91.5% |
| mixed on-policy | `w384_ens_m7` | forward KL, `lr=3e-4` | 1.957 | 1.970 | 90.4% |

Readout:

- **Ensemble still works, but does not improve with this width-only scale-up.**
  Mean member improves slightly, but the K=8 ensemble is still `1.961 bpc`.
- **Distillation does improve with capacity.** Best width-384 student is
  `1.966 bpc`, better than S1 K=8 (`1.971`) and width-128 (`1.988`).
- **Distillation LR matters.** The older `lr=1e-4` choice is too conservative at
  this size; `1e-3` wins for both off-policy and on-policy E16 probes.
- **On-policy forward remains best, but the margin is small.** It beats matched
  off-policy by about `0.0025 bpc` on the common 500-batch eval. Backward KL is
  close but not the winner after re-eval.

## 12. S2 depth+width scaling run

Future model-size changes now follow the README ladder and get fresh sweeps of
all key hyperparameters. The next run is S2: `n_layer=6`, `d_model=384`,
`n_head=6` (~10.7M params).

Short LR sweep at `wd=0.1`, 400 steps:

| LR | best val bpc |
|---|---:|
| 3e-4 | 2.291 |
| **1e-3** | **2.276** |
| 3e-3 | 2.409 |

Selected S2 LR: `1e-3`.

Cosine WD/epoch sweep with `lr=1e-3`:

| wd | best epoch | best final bpc |
|---:|---:|---:|
| 0.1 | 8 | 2.162 |
| 0.2 | 8 | 2.160 |
| 0.4 | 8 | 2.160 |
| 0.8 | 8 | 2.132 |
| 1.6 | 8 | 2.130 |
| 3.2 | 8 | 2.109 |
| 6.4 | 16 | 2.083 |
| **12.8** | **32** | **2.041** |
| 25.6 | 64 | 2.041 |
| 51.2 | 128 | 2.134 |

Exact tie-break: `wd=12.8,E32` is slightly better than `wd=25.6,E64`
(`2.04096` vs `2.04150` bpc), and it costs half the member-training compute.
`wd=25.6,E128` overfits to `2.061 bpc`.

Locked S2 teacher recipe: `lr=1e-3`, `wd=12.8`, `E32`, cosine.

Completed sweep command:

```bash
python run_sweep.py --gpus 4 --schedule cosine --lr 1e-3 \
  --n_layer 6 --d_model 384 --n_head 6 --prefix s2_sweep \
  --wds 0.1 0.2 0.4 0.8 1.6 3.2 6.4 12.8 25.6 51.2 \
  --ladder 1 2 4 8 16 32 64 128 --eval_batches 50
```

Eight S2 members were trained with the locked recipe and evaluated on 500 shared
validation batches (`runs/s2_ens_k8_eval_500.json`).

| system | 500-batch bpc |
|---|---:|
| mean member | 2.042 |
| best member (`s2_ens_m5`) | 2.037 |
| K=8 ensemble | **1.933** |

This is the first clear ensemble scaling gain beyond the S1/width-only plateau:
S2 K=8 improves the ensemble from about `1.960-1.961 bpc` to `1.933 bpc`, while
single members improve only modestly.

### 12.1 S2 distillation

Distillation uses the frozen S2 K=8 ensemble, warm-starting from the best member
(`s2_ens_m5`) unless marked scratch. All on-policy runs use 50% real data and
50% student rollout. All off-policy runs use 50% real data and 50% teacher
rollout.

E16 LR probes on the short 50-batch validation:

| objective / data | LR | best bpc |
|---|---:|---:|
| on-policy forward KL | 1e-4 | 1.943 |
| on-policy forward KL | 3e-4 | 1.941 |
| on-policy forward KL | **1e-3** | **1.938** |
| on-policy forward KL | 3e-3 | 1.944 |
| off-policy forward KL | 1e-4 | 1.941 |
| off-policy forward KL | 3e-4 | 1.936 |
| off-policy forward KL | 1e-3 | 1.935 |
| off-policy forward KL | **3e-3** | **1.933** |
| off-policy forward KL | 6e-3 | 1.983 |
| off-policy forward KL | 1e-2 | 2.105 |
| on-policy backward KL | 1e-4 | 1.949 |
| on-policy backward KL | **3e-4** | **1.948** |
| on-policy backward KL | 1e-3 | 1.949 |
| on-policy backward KL | 3e-3 | 1.979 |

The E16 common 500-batch re-eval showed forward on-policy and forward
off-policy were already a near tie:

| student | 500-batch bpc | retention |
|---|---:|---:|
| off-policy forward, `lr=3e-3,E16` | 1.94022 | 93.4% |
| on-policy forward, `lr=1e-3,E16` | **1.94020** | **93.5%** |
| on-policy backward, `lr=3e-4,E16` | 1.95027 | 84.3% |

Because E16 still looked epoch-limited, I ran E32 probes at the competitive
LRs. Common 500-batch re-eval:

| student | short best bpc | 500-batch bpc | retention |
|---|---:|---:|---:|
| scratch off-policy, `lr=1e-3,wd=12.8,E32` | 1.963 | 1.96925 | 66.9% |
| off-policy forward, `lr=3e-4,E32` | 1.931 | 1.93918 | 94.4% |
| off-policy forward, `lr=1e-3,E32` | 1.927 | 1.93593 | 97.4% |
| off-policy forward, `lr=3e-3,E32` | **1.926** | 1.93410 | 99.0% |
| on-policy forward, `lr=1e-4,E32` | 1.932 | 1.93675 | 96.6% |
| on-policy forward, `lr=3e-4,E32` | 1.930 | 1.93585 | 97.4% |
| on-policy forward, `lr=1e-3,E32` | 1.928 | **1.93409** | **99.0%** |

Readout:

- **E32 matters for distillation at S2.** The best E16 students were about
  `1.940 bpc`; the best E32 students improve to `1.934 bpc`.
- **Forward on-policy and forward off-policy are effectively tied after tuning.**
  On the fixed 500-batch eval, on-policy `1e-3,E32` is `1.934087 bpc` and
  off-policy `3e-3,E32` is `1.934105 bpc`. That difference is not meaningful.
- **Backward KL is worse here.** Its best E16 run is `1.950 bpc` on the common
  re-eval, well behind forward KL.
- **The student nearly recovers the ensemble gap but does not clearly beat the
  ensemble.** S2 K=8 is `1.933041 bpc`; the best students are about `0.001 bpc`
  worse on the same fixed eval.
- **Warm-starting is important.** The tuned scratch off-policy baseline reaches
  `1.969 bpc`, much worse than warm-started distillation.

Implementation note: `distill.py` now supports `--syn_cache` so off-policy
teacher rollouts can be reused across LR/epoch sweeps. The first process builds
and saves the buffer, and concurrent jobs load it under a file lock.

## 13. S3 depth+width scaling run

S3 follows the same fresh-sweep rule as S2: every model-size change gets a new
LR sweep, teacher WD/epoch sweep, frozen-ensemble distillation LR/epoch sweep,
and targeted WD checks. Model: `n_layer=8`, `d_model=512`, `n_head=8`
(~25.4M params).

Short LR sweep at `wd=0.1`, 400 steps:

| LR | best val bpc |
|---|---:|
| 1e-4 | 2.514 |
| 3e-4 | 2.222 |
| **1e-3** | **2.160** |
| 3e-3 | 2.284 |

Selected S3 LR: `1e-3`.

Cosine WD/epoch sweep and refinements with `lr=1e-3`:

| wd | best epoch | best final bpc | note |
|---:|---:|---:|---|
| 0.1 | 4 | 2.146 | overfits by E8 |
| 0.2 | 4 | 2.149 | overfits by E8 |
| 0.4 | 4 | 2.146 | overfits by E8 |
| 0.8 | 4 | 2.156 | overfits by E8 |
| 1.6 | 4 | 2.148 | overfits by E8 |
| 3.2 | 8 | 2.116 | overfits by E16 |
| 6.4 | 8 | 2.100 | overfits by E16 |
| 12.8 | 25 | 2.033 | refined from the E16/E32 bracket |
| **25.6** | **64** | **2.026** | selected teacher recipe |
| 51.2 | 192 | 2.035 | extended guardrail; still worse |
| 102.4 | 128 | 2.227 | too much WD |

Locked S3 teacher recipe: `lr=1e-3`, `wd=25.6`, `E64`, cosine. The extra
guardrail matters: `wd=51.2` was still improving at E128, so I extended it to
E192 before locking the recipe; it still did not catch `wd=25.6,E64`.

Eight S3 members were trained with the locked recipe and evaluated on 500 shared
validation batches (`runs/s3_ens_k8_eval_500.json`).

| system | 500-batch bpc |
|---|---:|
| mean member | 2.035 |
| best member (`s3_ens_m6`) | 2.028 |
| K=8 ensemble | **1.923** |

S3 is the strongest teacher ensemble so far: it improves S2 K=8 from `1.933`
to `1.923 bpc`. The ensemble gap is also large: mean member `2.035` -> ensemble
`1.923`.

### 13.1 S3 distillation

Distillation uses the frozen S3 K=8 ensemble and warm-starts from the best
member (`s3_ens_m6`). All on-policy runs use 50% real data and 50% student
rollout. All off-policy runs use 50% real data and 50% teacher rollout from the
cached buffer `runs/s3_k8_syn200k_temp1.pt`.

E16 LR/objective probes on the short 50-batch validation:

| objective / data | LR | best bpc |
|---|---:|---:|
| off-policy forward KL | 3e-4 | 1.935 |
| off-policy forward KL | **1e-3** | **1.934** |
| off-policy forward KL | 3e-3 | 1.968 |
| on-policy forward KL | 3e-4 | 1.933 |
| on-policy forward KL | **1e-3** | **1.930** |
| on-policy forward KL | 3e-3 | 1.975 |
| on-policy backward KL | 3e-4 | 1.939 |

E32/E64 and WD probes, common 500-batch re-eval:

| student | short best bpc | 500-batch bpc | retention |
|---|---:|---:|---:|
| off-policy forward, `lr=1e-3,wd=0,E32` | 1.923 | 1.92916 | 94.6% |
| off-policy forward, `lr=1e-3,wd=0.1,E32` | 1.923 | 1.92853 | 95.2% |
| off-policy forward, `lr=1e-3,wd=0.3,E32` | 1.923 | 1.92867 | 95.0% |
| off-policy forward, `lr=1e-3,wd=1.0,E32` | 1.921 | 1.92642 | 97.0% |
| off-policy forward, `lr=1e-3,wd=1.0,E64` | **1.914** | 1.92694 | 96.6% |
| on-policy forward, `lr=1e-3,wd=0,E32` | 1.919 | **1.92181** | **101.1%** |
| on-policy backward, `lr=3e-4,wd=0,E16` | 1.939 | 1.93881 | 86.0% |

Readout:

- **S3 is the first setting where the best student slightly beats the measured
  ensemble on the 500-batch eval.** On-policy forward E32 scores `1.92181 bpc`
  versus the ensemble's `1.92309 bpc`. The margin is small (~0.0013 bpc), but it
  survives the fixed 500-batch comparison.
- **On-policy forward clearly beats tuned off-policy at S3.** Best off-policy
  after LR/WD/epoch tuning is `1.92642 bpc` (`wd=1.0,E32`); E64 looked excellent
  on the short eval but re-evaluated slightly worse at `1.92694`.
- **Distillation WD matters at this scale.** Warm-started off-policy improves
  from `1.92916` at `wd=0` to `1.92642` at `wd=1.0`; `wd=3.2` was worse on the
  short sweep, so the useful region is bracketed.
- **Backward KL remains worse.** The best backward-KL probe is `1.93881 bpc` on
  the 500-batch eval, far behind forward KL.
- **Epoch count matters, but short evals can mislead.** Off-policy E64 reached
  `1.914 bpc` on the 50-batch eval, but its 500-batch score was worse than E32.

## 14. S4 wider+deeper scaling run

S4 continues the fresh-sweep rule for every model-size change. Model:
`n_layer=10`, `d_model=640`, `n_head=10` (~49.7M params).

Short LR sweep at `wd=0.1`, 400 steps:

| LR | best val bpc |
|---|---:|
| 1e-4 | 2.406 |
| 3e-4 | 2.164 |
| **1e-3** | **2.151** |
| 3e-3 | 2.353 |

Selected S4 LR: `1e-3`.

Coarse cosine WD/epoch sweep with `lr=1e-3`:

| wd | best epoch | best final bpc | note |
|---:|---:|---:|---|
| 0.1 | 4 | 2.124 | overfits by E8 |
| 0.2 | 4 | 2.129 | overfits by E8 |
| 0.4 | 4 | 2.123 | overfits by E8 |
| 0.8 | 4 | 2.120 | overfits by E8 |
| 1.6 | 4 | 2.122 | overfits by E8 |
| 3.2 | 4 | 2.115 | overfits by E8 |
| 6.4 | 8 | 2.084 | overfits by E16 |
| 12.8 | 16 | 2.063 | overfits by E32 |
| 25.6 | 32 | 2.032 | overfits by E64 |
| 51.2 | 128 | 2.048 | long-run guardrail; still worse |
| 102.4 | 64 | 2.295 | pruned after far behind |
| 204.8 | 32 | 3.286 | pruned after far behind |

Local refinements around the coarse optimum:

| wd | epoch | final bpc |
|---:|---:|---:|
| 19.2 | 32 | 2.03893 |
| 22.4 | 32 | 2.03566 |
| 24.0 | 32 | 2.03512 |
| 25.6 | 32 | 2.03211 |
| 25.6 | 48 | 2.03867 |
| **26.4** | **32** | **2.03151** |
| 28.8 | 32 | 2.03487 |
| 32.0 | 32 | 2.05469 |
| 32.0 | 64 | 2.03301 |
| 38.4 | 64 | 2.04076 |

Locked S4 teacher recipe: `lr=1e-3`, `wd=26.4`, `E32`, cosine.

Readout:

- The optimum moved slightly upward in WD relative to S3, but not to longer
  training. `wd=26.4,E32` is the best final-checkpoint selector result.
- The margin over the coarse `wd=25.6,E32` point is tiny (`0.00060 bpc` on the
  50-batch selector), so this should be treated as a local tie-break rather
  than a large effect.
- Longer runs did not help at this size: `25.6,E48`, `25.6,E64`, `32,E64`,
  `38.4,E64`, and `51.2,E128` all landed above the best E32 recipe.

Eight S4 members were trained with the locked recipe and evaluated on 500 shared
validation batches (`runs/s4_ens_k8_eval_500.json`).

| system | 500-batch bpc |
|---|---:|
| mean member | 2.045 |
| best member (`s4_ens_m4`) | 2.034 |
| K=8 ensemble | **1.949** |

This is a negative scaling result under the current training recipe. S4 has
about 2x S3's parameters, but its K=8 ensemble is worse than S3 K=8 (`1.949`
vs `1.923 bpc`), and the mean member is also worse (`2.045` vs `2.035 bpc`).
The short 50-batch selector was optimistic/noisy at this size; the S4 recipe
should not be treated as a scaling win unless a stronger robust recipe is found.

### 14.1 S4 distillation

Distillation used the frozen S4 K=8 ensemble, warm-starting from the best member
(`s4_ens_m4`). All on-policy runs used 50% real data and 50% student rollout.
All off-policy runs used 50% real data and 50% teacher rollout from
`runs/s4_k8_syn200k_temp1.pt`.

E16 LR/objective probes on the short 50-batch validation:

| objective / data | LR | best bpc |
|---|---:|---:|
| off-policy forward KL | 3e-4 | 1.955 |
| off-policy forward KL | **1e-3** | **1.953** |
| off-policy forward KL | 3e-3 | 2.008 |
| on-policy forward KL | 3e-4 | 1.953 |
| on-policy forward KL | **1e-3** | **1.948** |
| on-policy forward KL | 3e-3 | 2.018 |
| on-policy backward KL | 3e-4 | 1.957 |
| on-policy backward KL | 1e-3 | 1.958 |

Common 500-batch re-eval of the E16 shortlist:

| student | short best bpc | 500-batch bpc | retention |
|---|---:|---:|---:|
| off-policy forward, `lr=1e-3,E16` | 1.953 | **1.95564** | **93.4%** |
| on-policy forward, `lr=1e-3,E16` | **1.948** | 1.95649 | 92.5% |
| off-policy forward, `lr=3e-4,E16` | 1.955 | 1.95739 | 91.6% |
| on-policy forward, `lr=3e-4,E16` | 1.953 | 1.96182 | 87.0% |
| on-policy backward, `lr=3e-4,E16` | 1.957 | 1.96601 | 82.6% |
| on-policy backward, `lr=1e-3,E16` | 1.958 | 1.96713 | 81.4% |

E32 off-policy follow-ups completed before terminating S4:

| student | short best bpc | short final bpc |
|---|---:|---:|
| off-policy forward, `lr=1e-3,wd=0,E32` | 1.94220 | 1.94648 |
| off-policy forward, `lr=3e-4,wd=0,E32` | 1.94441 | 1.94784 |
| off-policy forward, `lr=1e-3,wd=0.1,E32` | **1.94046** | **1.94452** |
| off-policy forward, `lr=1e-3,wd=1.0,E32` | 1.94479 | 1.94682 |

Readout:

- S4 distillation also does not rescue the S4 scaling result. The robust E16
  students remain worse than the S4 ensemble (`1.94937 bpc`).
- The E32 off-policy runs looked better on the short eval, with the best short
  result at `1.94046 bpc` for `lr=1e-3,wd=0.1,E32`, but these were not run
  through 500-batch re-eval because we decided to stop pursuing S4.
- Forward KL remains better than backward KL in the completed S4 probes. The
  backward-KL implementations are full-vocab KL sums, not sampled-token losses.
- The remaining S4 on-policy E32 jobs were terminated intentionally after the
  negative S4 ensemble result and the user's decision that S4 is no longer
  needed.
