"""Common-batch evaluation for teacher ensembles and distilled checkpoints."""
import argparse
import dataclasses
import glob
import json
import os

import torch

from common import DataLoader, LN2, evaluate, get_device
from distill import ensemble_val_loss
from model import ModelConfig, Transformer


def expand(paths):
    out = []
    for p in paths:
        out.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    return out


def load_model(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["cfg"])
    model = Transformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    return model, cfg


def parse_student(spec):
    if "=" not in spec:
        raise ValueError(f"student spec must be label=path: {spec}")
    label, path = spec.split("=", 1)
    if not label or not path:
        raise ValueError(f"student spec must be label=path: {spec}")
    return label, path


def evaluate_with_seed(model, loader, n_batches, seed):
    torch.manual_seed(seed)
    return evaluate(model, loader, "val", n_batches)


def ensemble_with_seed(teachers, loader, n_batches, seed):
    torch.manual_seed(seed)
    return ensemble_val_loss(teachers, loader, n_batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teachers", nargs="+", required=True)
    ap.add_argument("--student", action="append", default=[],
                    help="label=checkpoint path; may be repeated")
    ap.add_argument("--eval_batches", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20260624)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = get_device(args.device)
    torch.manual_seed(args.seed)

    teacher_paths = expand(args.teachers)
    if not teacher_paths:
        raise ValueError("no teacher checkpoints found")

    teachers, teacher_cfg = [], None
    for path in teacher_paths:
        model, cfg = load_model(path, device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        teachers.append(model)
        teacher_cfg = cfg

    loader = DataLoader(teacher_cfg.block_size, args.batch_size, device)
    members = []
    for path, model in zip(teacher_paths, teachers):
        loss, bpc = evaluate_with_seed(model, loader, args.eval_batches, args.seed)
        members.append({"path": path, "val_loss": loss, "val_bpc": bpc})

    mean_member = sum(m["val_loss"] for m in members) / len(members)
    ensemble = ensemble_with_seed(teachers, loader, args.eval_batches, args.seed)
    denom = mean_member - ensemble

    students = []
    for spec in args.student:
        label, path = parse_student(spec)
        model, cfg = load_model(path, device)
        if dataclasses.asdict(cfg) != dataclasses.asdict(teacher_cfg):
            raise ValueError(f"student config differs from teachers: {path}")
        loss, bpc = evaluate_with_seed(model, loader, args.eval_batches, args.seed)
        retention = (mean_member - loss) / denom if denom != 0 else float("nan")
        students.append({
            "label": label,
            "path": path,
            "val_loss": loss,
            "val_bpc": bpc,
            "retention": retention,
        })

    result = {
        "eval_batches": args.eval_batches,
        "seed": args.seed,
        "teachers": teacher_paths,
        "members": members,
        "mean_member": mean_member,
        "mean_member_bpc": mean_member / LN2,
        "ensemble": ensemble,
        "ensemble_bpc": ensemble / LN2,
        "students": students,
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
