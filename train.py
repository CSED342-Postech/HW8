# PROVIDED / DO NOT MODIFY: train.py
"""Train an HW8 model and select its best checkpoint using validation NLL."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import torch

from data import (
    choose_device, environment_info, evaluate_language_model, import_model_module,
    load_manifest, load_split, require_official_manifest, seed_everything,
    synchronize, write_json,
)
from model_config import GPTConfig, check_model_rules
from model import get_batch as official_get_batch


def step_learning_rate(step: int, settings: dict) -> float:
    """Linear warmup followed by cosine decay."""
    peak = settings["learning_rate"]
    warmup = min(settings.get("warmup_steps", 0), settings["max_steps"])
    if warmup and step <= warmup:
        return peak * step / warmup
    remaining = max(1, settings["max_steps"] - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / remaining))
    minimum = peak * settings.get("min_lr_ratio", 0.1)
    return minimum + 0.5 * (peak - minimum) * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tinystories"))
    parser.add_argument("--config", type=Path, help="Optional training-only JSON settings (default: configs/small.json).")
    parser.add_argument("--out", type=Path, default=Path("runs/required"))
    parser.add_argument("--module", default="model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, help="Override max_steps")
    parser.add_argument("--seed", type=int, help="Override seed")
    parser.add_argument("--lr", type=float, help="Override learning_rate")
    parser.add_argument("--batch-size", type=int, help="Override batch_size")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if any((args.out / name).exists() for name in ("best.pt", "last.pt")):
        parser.error(f"{args.out} already contains checkpoints; choose another --out.")
    run_training(args, parser)


def run_training(args, parser):
    settings = json.loads((args.config or Path("configs/small.json")).read_text(encoding="utf-8"))
    train_settings = dict(settings["train"])
    overrides = {
        "max_steps": args.steps, "seed": args.seed,
        "learning_rate": args.lr, "batch_size": args.batch_size,
    }
    train_settings.update({key: value for key, value in overrides.items() if value is not None})
    for name in ("batch_size", "max_steps", "eval_interval", "eval_batch_size"):
        if not isinstance(train_settings[name], int) or train_settings[name] < 1:
            parser.error(f"{name} must be a positive integer.")
    if not math.isfinite(train_settings["learning_rate"]) or train_settings["learning_rate"] <= 0:
        parser.error("learning_rate must be positive and finite.")
    if not math.isfinite(train_settings["weight_decay"]) or train_settings["weight_decay"] < 0:
        parser.error("weight_decay must be nonnegative and finite.")
    if train_settings["grad_clip"] is not None and (
        not math.isfinite(train_settings["grad_clip"]) or train_settings["grad_clip"] <= 0
    ):
        parser.error("grad_clip must be positive or null.")
    if not 0 <= train_settings.get("min_lr_ratio", 0.1) <= 1:
        parser.error("min_lr_ratio must be between zero and one.")

    device = choose_device(args.device)
    seed_everything(train_settings["seed"], args.threads)
    manifest = load_manifest(args.data)
    require_official_manifest(manifest)
    train_tokens = load_split(args.data, "train", manifest)
    val_tokens = load_split(args.data, "val", manifest)
    module = import_model_module(args.module)
    # Model settings come from Python, never from the training JSON.
    config_type = GPTConfig if args.module == "model" else getattr(module, "GPTConfig", GPTConfig)
    config = config_type()
    model = module.GPT(config)
    _, parameter_count = check_model_rules(model, config, args.module)
    model.to(device)

    parameters = list(model.parameters())
    optimizer_hook = getattr(module, "configure_optimizer", None) if args.module != "model" else None
    schedule_hook = getattr(module, "learning_rate", None) if args.module != "model" else None
    if optimizer_hook:
        optimizer = optimizer_hook(model, dict(train_settings))
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in parameters if p.ndim >= 2], "weight_decay": train_settings["weight_decay"]},
                {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0},
            ],
            lr=train_settings["learning_rate"], betas=(0.9, 0.95),
        )
    # Preserve each optimizer group's initial LR relative to the scheduler base LR.
    base_lr = train_settings["learning_rate"]
    group_lr_scales = [group["lr"] / base_lr for group in optimizer.param_groups]
    batch_generator = torch.Generator(device="cpu").manual_seed(train_settings["seed"] + 1)
    args.out.mkdir(parents=True, exist_ok=True)
    environment = environment_info(device)
    tokens_per_step = train_settings["batch_size"] * config.block_size
    best_val_nll, best_step = math.inf, 0
    synchronize(device)
    started = time.perf_counter()

    def save_checkpoint(filename: str, step: int, val_metrics: dict) -> None:
        checkpoint = {
            "schema_version": 1,
            "model_state": {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()},
            "model_config": asdict(config), "train_config": train_settings,
            "module": args.module, "tokenizer": manifest["tokenizer"],
            "dataset_fingerprint": manifest["dataset_fingerprint"],
            "source_sha256": manifest["source_sha256"], "step": step,
            "val_metrics": val_metrics, "best_val_nll": best_val_nll,
            "environment": environment,
        }
        torch.save(checkpoint, args.out / filename)

    def evaluate_at(step: int) -> dict:
        nonlocal best_val_nll, best_step
        metrics = evaluate_language_model(
            model, val_tokens, config.block_size, train_settings["eval_batch_size"], device,
        )
        if metrics["nll"] < best_val_nll:
            best_val_nll, best_step = metrics["nll"], step
            save_checkpoint("best.pt", step, metrics)
        return metrics

    last_val_metrics = evaluate_at(0)
    for step in range(1, train_settings["max_steps"] + 1):
        lr = float(schedule_hook(step, dict(train_settings)) if schedule_hook else step_learning_rate(step, train_settings))
        if not math.isfinite(lr) or lr < 0:
            raise ValueError("Learning rate must be finite and nonnegative.")
        for group, scale in zip(optimizer.param_groups, group_lr_scales):
            group["lr"] = lr * scale
        x, y = official_get_batch(
            train_tokens, train_settings["batch_size"], config.block_size,
            device=device, generator=batch_generator,
        )
        loss = float(module.train_step(model, optimizer, x, y, grad_clip=train_settings["grad_clip"]))
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}.")
        if step % train_settings["eval_interval"] == 0 or step == train_settings["max_steps"]:
            last_val_metrics = evaluate_at(step)
    save_checkpoint("last.pt", train_settings["max_steps"], last_val_metrics)
    synchronize(device)
    summary = {
        "best_step": best_step, "best_val_nll": best_val_nll,
        "best_val_perplexity": math.exp(best_val_nll),
        "last_step": train_settings["max_steps"], "parameter_count": parameter_count,
        "training_tokens_seen": tokens_per_step * train_settings["max_steps"],
        "wall_time_seconds": time.perf_counter() - started,
        "peak_cuda_memory_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
        "dataset_fingerprint": manifest["dataset_fingerprint"],
    }
    write_json(args.out / "summary.json", summary)
    print(f"Best validation NLL: {best_val_nll:.4f}; PPL: {summary['best_val_perplexity']:.3f}; parameters: {parameter_count:,}.")
    print(f"Saved best.pt, last.pt and summary.json in {args.out}.")


if __name__ == "__main__":
    main()
