"""Ensemble distillation on TinyShakespeare (char-level).

Teacher  = mean-probability ensemble of K checkpoints.
Student  = a fresh model (same size as a member by default).
Objective= forward KL( p_teacher || p_student )  -> mode-covering, == soft-label CE.

Modes
-----
off_policy : sequences come from the TEACHER (a pre-generated synthetic buffer),
             optionally mixed with REAL training data (--real_frac). Classic
             sequence-level GKD ("teacher generates the rollouts").
on_policy  : sequences come from the STUDENT's own rollouts, regenerated every
             --rollout_refresh steps; the teacher labels the student-visited states.
             Same forward-KL (mode-covering) loss -- the modern variant we want to test.

Reports per-teacher val loss, ensemble val loss, student val loss, and
   retention = (mean_member - student) / (mean_member - ensemble).
"""
import argparse
import csv
import dataclasses
import glob
import json
import os
import time

import torch
import torch.nn.functional as F

from common import DataLoader, LN2, evaluate, get_device, load_meta
from model import ModelConfig, Transformer
from train import configure_optimizer, lr_at


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["cfg"])
    m = Transformer(cfg).to(device)
    m.load_state_dict(ckpt["model"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, cfg


def load_student(path, cfg, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    init_cfg = ModelConfig(**ckpt["cfg"])
    if dataclasses.asdict(init_cfg) != dataclasses.asdict(cfg):
        raise ValueError(f"init checkpoint config does not match teachers: {path}")
    m = Transformer(cfg).to(device)
    m.load_state_dict(ckpt["model"])
    return m


@torch.no_grad()
def ensemble_probs(teachers, idx):
    """Mean of per-teacher softmax probabilities. Returns (B, T, V)."""
    p = None
    for t in teachers:
        pk = F.softmax(t(idx)[0], dim=-1)
        p = pk if p is None else p + pk
    return p / len(teachers)


@torch.no_grad()
def ensemble_val_loss(teachers, loader, n_batches):
    """Real-data cross-entropy (nats) of the mean-prob ensemble."""
    tot = 0.0
    for _ in range(n_batches):
        x, y = loader.get_batch("val")
        logp = torch.log(ensemble_probs(teachers, x).clamp_min(1e-12))
        tot += F.nll_loss(logp.view(-1, logp.size(-1)), y.view(-1)).item()
    return tot / n_batches


@torch.no_grad()
def ensemble_generate(teachers, idx, n_new, block_size, temperature):
    for _ in range(n_new):
        p = ensemble_probs(teachers, idx[:, -block_size:])[:, -1, :]
        if temperature != 1.0:
            p = p.clamp_min(1e-12) ** (1.0 / temperature)
            p = p / p.sum(-1, keepdim=True)
        idx = torch.cat([idx, torch.multinomial(p, 1)], dim=1)
    return idx


@torch.no_grad()
def build_synthetic_buffer(teachers, n_tokens, block_size, batch, device, seed_tok, temp):
    chunks, got = [], 0
    while got < n_tokens:
        seed = torch.full((batch, 1), seed_tok, dtype=torch.long, device=device)
        gen = ensemble_generate(teachers, seed, block_size, block_size, temp)
        chunks.append(gen.reshape(-1).to("cpu"))
        got += gen.numel()
    return torch.cat(chunks)[:n_tokens]


def sample_blocks(buf, block_size, batch):
    ix = torch.randint(len(buf) - block_size - 1, (batch,))
    return torch.stack([buf[i:i + block_size] for i in ix])


def load_synthetic_buffer(path, n_tokens):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    buf = obj["tokens"] if isinstance(obj, dict) and "tokens" in obj else obj
    if len(buf) < n_tokens:
        raise ValueError(f"synthetic buffer {path} has {len(buf)} tokens; need {n_tokens}")
    return buf[:n_tokens].long().contiguous()


def get_synthetic_buffer(args, teachers, block_size, batch_size, device, seed_tok, teacher_paths):
    if not args.syn_cache:
        print(f"building synthetic buffer ({args.syn_tokens} tokens) ...", flush=True)
        return build_synthetic_buffer(teachers, args.syn_tokens, block_size,
                                      batch_size, device, seed_tok, args.gen_temp)

    import fcntl

    os.makedirs(os.path.dirname(args.syn_cache) or ".", exist_ok=True)
    lock_path = args.syn_cache + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(args.syn_cache):
            print(f"loading synthetic buffer from {args.syn_cache}", flush=True)
            return load_synthetic_buffer(args.syn_cache, args.syn_tokens)

        print(f"building synthetic buffer ({args.syn_tokens} tokens) ...", flush=True)
        buf = build_synthetic_buffer(teachers, args.syn_tokens, block_size,
                                     batch_size, device, seed_tok, args.gen_temp)
        tmp = f"{args.syn_cache}.tmp.{os.getpid()}"
        torch.save({
            "tokens": buf,
            "meta": {
                "teacher_paths": teacher_paths,
                "syn_tokens": args.syn_tokens,
                "block_size": block_size,
                "batch_size": batch_size,
                "seed_tok": seed_tok,
                "gen_temp": args.gen_temp,
            },
        }, tmp)
        os.replace(tmp, args.syn_cache)
        print(f"saved synthetic buffer to {args.syn_cache}", flush=True)
        return buf


def forward_kl(student_logits, teacher_p):
    # grad term of KL(teacher || student): -sum teacher_p * log_softmax(student)
    return -(teacher_p * F.log_softmax(student_logits, dim=-1)).sum(-1).mean()


def backward_kl(student_logits, teacher_p):
    # KL(student || teacher): sum student_p * (log student_p - log teacher_p)
    student_logp = F.log_softmax(student_logits, dim=-1)
    student_p = student_logp.exp()
    teacher_logp = torch.log(teacher_p.clamp_min(1e-12))
    return (student_p * (student_logp - teacher_logp)).sum(-1).mean()


def distill_loss(student_logits, teacher_p, objective):
    if objective == "forward_kl":
        return forward_kl(student_logits, teacher_p)
    if objective == "backward_kl":
        return backward_kl(student_logits, teacher_p)
    raise ValueError(f"unknown objective: {objective}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", required=True, help="checkpoint paths or globs")
    ap.add_argument("--mode", choices=["off_policy", "on_policy"], required=True)
    ap.add_argument("--objective", choices=["forward_kl", "backward_kl"], default="forward_kl")
    ap.add_argument("--block_size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.8)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--epochs", type=float, default=16.0)
    ap.add_argument("--steps_per_epoch", type=int, default=122)
    ap.add_argument("--total_steps", type=int, default=0)
    ap.add_argument("--real_frac", type=float, default=0.5,
                    help="fraction of batches from REAL data; rest synthetic/off-policy or rollout/on-policy")
    ap.add_argument("--syn_tokens", type=int, default=200000,
                    help="off_policy: size of pre-generated teacher synthetic buffer")
    ap.add_argument("--syn_cache", default="",
                    help="optional off_policy token-buffer cache path, shared across sweeps")
    ap.add_argument("--rollout_refresh", type=int, default=1,
                    help="on_policy: regenerate student rollouts every N steps")
    ap.add_argument("--gen_temp", type=float, default=1.0)
    ap.add_argument("--eval_interval", type=int, default=0)
    ap.add_argument("--eval_batches", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init_from", default="",
                    help="optional student checkpoint to continue from")
    ap.add_argument("--out", default="runs/distill")
    args = ap.parse_args()
    if args.total_steps <= 0:
        args.total_steps = max(1, int(round(args.epochs * args.steps_per_epoch)))
    if args.eval_interval <= 0:
        args.eval_interval = args.steps_per_epoch

    device = get_device(args.device)
    torch.manual_seed(args.seed)

    paths = []
    for p in args.teachers:
        paths.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    assert paths, "no teacher checkpoints found"
    teachers, tcfg = [], None
    for p in paths:
        m, tcfg = load_model(p, device)
        teachers.append(m)
    loader = DataLoader(args.block_size, args.batch_size, device)
    seed_tok = load_meta()["stoi"].get("\n", 0)
    print(f"device={device} teachers={len(teachers)} mode={args.mode} objective={args.objective} "
          f"student={tcfg.n_layer}L/{tcfg.d_model}d steps={args.total_steps}", flush=True)

    member = [evaluate(t, loader, "val", args.eval_batches)[0] for t in teachers]
    mean_member = sum(member) / len(member)
    ens = ensemble_val_loss(teachers, loader, args.eval_batches)
    for i, mm in enumerate(member):
        print(f"  teacher[{i}] val {mm:.4f} ({mm / LN2:.3f} bpc)")
    print(f"mean_member {mean_member:.4f} ({mean_member / LN2:.3f} bpc) | "
          f"ENSEMBLE {ens:.4f} ({ens / LN2:.3f} bpc)", flush=True)

    syn = None
    if args.mode == "off_policy" and args.real_frac < 1.0:
        syn = get_synthetic_buffer(args, teachers, args.block_size, args.batch_size,
                                   device, seed_tok, paths)

    if args.init_from:
        print(f"initializing student from {args.init_from}", flush=True)
        student = load_student(args.init_from, tcfg, device)
    else:
        student = Transformer(tcfg).to(device)
    student.train()
    opt = configure_optimizer(student, args.lr, args.wd, (0.9, 0.95))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows, best, best_state, rollout, t0 = [], float("inf"), None, None, time.time()
    for step in range(args.total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)

        if args.mode == "off_policy":
            if syn is None or torch.rand(1).item() < args.real_frac:
                x, _ = loader.get_batch("train")
            else:
                x = sample_blocks(syn, args.block_size, args.batch_size).to(device)
        else:  # on_policy
            if torch.rand(1).item() < args.real_frac:
                x, _ = loader.get_batch("train")
            else:
                if rollout is None or step % args.rollout_refresh == 0:
                    seed = torch.full((args.batch_size, 1), seed_tok, dtype=torch.long, device=device)
                    student.eval()
                    with torch.no_grad():
                        rollout = student.generate(seed, args.block_size,
                                                   temperature=args.gen_temp)[:, :args.block_size].detach()
                    student.train()
                x = rollout

        with torch.no_grad():
            tp = ensemble_probs(teachers, x)
        loss = distill_loss(student(x)[0], tp, args.objective)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        if (step + 1) % args.eval_interval == 0 or step == args.total_steps - 1:
            vloss, vbpc = evaluate(student, loader, "val", args.eval_batches)
            if vloss < best:
                best = vloss
                best_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
            ep = (step + 1) / args.steps_per_epoch
            print(f"step {step+1}/{args.total_steps} ep {ep:.1f} "
                  f"student val {vloss:.4f}/{vbpc:.3f}bpc kl {loss.item():.4f}", flush=True)
            rows.append(dict(step=step + 1, epoch=round(ep, 3),
                             val_loss=vloss, val_bpc=vbpc, kl=loss.item()))

    final = rows[-1]["val_loss"]
    denom = (mean_member - ens)
    retention = (mean_member - best) / denom if denom != 0 else float("nan")
    final_retention = (mean_member - final) / denom if denom != 0 else float("nan")
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    best_ckpt = args.out + ".best.pt" if best_state is not None else ""
    summary = dict(mode=args.mode, args=vars(args), n_teachers=len(teachers),
                   mean_member=mean_member, ensemble=ens, student_best=best,
                   student_best_bpc=best / LN2, student_final=final,
                   student_final_bpc=final / LN2, retention=retention,
                   final_retention=final_retention, best_ckpt=best_ckpt,
                   wall_sec=time.time() - t0)
    with open(args.out + ".json", "w") as f:
        json.dump(summary, f, indent=2)
    torch.save({"model": student.state_dict(), "cfg": dataclasses.asdict(tcfg)}, args.out + ".pt")
    if best_state is not None:
        torch.save({"model": best_state, "cfg": dataclasses.asdict(tcfg)}, best_ckpt)
    print(f"DONE student_best {best:.4f} ({best / LN2:.3f} bpc) | ensemble {ens:.4f} | "
          f"mean_member {mean_member:.4f} | retention {retention:.2%}", flush=True)


if __name__ == "__main__":
    main()
