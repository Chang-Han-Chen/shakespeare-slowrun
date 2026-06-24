# TinyShakespeare Validation-Loss Search

Goal: get the best validation loss we can on TinyShakespeare. The setting is
tiny data and effectively abundant compute, so we are exploring regularization,
ensembles, distillation, model size, and training length rather than committing
to one fixed recipe.

Full experimental tables and notes are in `result.md`.

## Method

For each model size, we treat hyperparameters as non-transferable and sweep them
again.

1. Sweep base learning rate.
2. Sweep weight decay and epoch count with cosine decay, stopping a WD ladder
   once final validation loss gets worse.
3. Train a K=8 ensemble at the best teacher recipe.
4. Evaluate mean member, best member, and ensemble on the same 500 validation
   batches.
5. Distill the frozen ensemble into one warm-started member.
6. Sweep distillation LR, epoch count, WD where useful, and objective:
   forward KL vs backward KL.

On-policy distillation uses 50% real data and 50% student rollouts. Off-policy
distillation uses 50% real data and 50% teacher rollouts. Both KL objectives are
computed as full-vocab sums; the Monte Carlo part is over contexts, not over the
next-token label.

Primary metric: validation bits per character.

## Current Best

Best robust result so far:

```text
S3 on-policy forward-KL distillation, warm-started from best K=8 member:
1.92181 bpc on the fixed 500-batch eval
```

This slightly beats the S3 K=8 ensemble itself:

```text
S3 K=8 ensemble: 1.92309 bpc
```

## Main Findings So Far

- Heavy weight decay and epoch count must be swept together. The optimum moves
  as model size changes.
- K=8 ensembles are strong through S3.
- Warm-started distillation is much better than scratch distillation.
- Forward KL has consistently beaten backward KL in the completed sweeps.
- On-policy forward KL with 50% real data was best at S3.
- S4 was a negative scaling result under the current recipe: the S4 K=8 ensemble
  was `1.94937` bpc, worse than S3 despite being larger.

Because S4 regressed, we stopped pursuing S4 follow-ups and should treat the
next work as a search for a better scaling recipe, not as automatic size
scaling.

## Code

- `train.py`: train one model and write CSV/JSON/checkpoint.
- `run_sweep.py`: parallel WD/epoch sweep with skip-on-overfit.
- `distill.py`: ensemble distillation, on-policy/off-policy, forward/backward KL.
- `run_distill_sweep.py`: parallel distillation WD/epoch sweeps.
- `eval_distill.py`: fixed-seed 500-batch ensemble/student evaluation.
- `result.md`: complete experiment log.

## Reproduce Pattern

Prepare data:

```bash
python prepare.py
```

Run a base sweep for a size:

```bash
python run_sweep.py --gpus 4 --schedule cosine --lr 1e-3 \
  --n_layer 8 --d_model 512 --n_head 8 --prefix s3_sweep \
  --wds 0.1 0.2 0.4 0.8 1.6 3.2 6.4 12.8 25.6 51.2 102.4 \
  --ladder 1 2 4 8 16 32 64 128 --eval_batches 50
```

Evaluate a K=8 ensemble:

```bash
python eval_distill.py --teachers 'runs/s3_ens_m*.pt' \
  --eval_batches 500 --out runs/s3_ens_k8_eval_500.json
```

Run distillation from the best member:

```bash
python distill.py --teachers 'runs/s3_ens_m*.pt' \
  --mode on_policy --objective forward_kl \
  --lr 1e-3 --wd 0 --epochs 32 --real_frac 0.5 \
  --init_from runs/s3_ens_m6.pt --out runs/s3_on_fwd_e32
```
