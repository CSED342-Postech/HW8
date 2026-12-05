# PROVIDED / DO NOT MODIFY: evaluate.py
"""Evaluate a fixed checkpoint on a complete validation or test split."""
from __future__ import annotations

import argparse
from pathlib import Path
from model_config import check_model_rules

from data import (
    require_official_manifest,
    baseline_metrics, choose_device, environment_info, evaluate_language_model,
    load_checkpoint, load_manifest, load_split, restore_model, seed_everything, write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/tinystories"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--out", type=Path, help="Default: <checkpoint directory>/<split>_metrics.json")
    parser.add_argument("--module", default="model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    device = choose_device(args.device)
    seed_everything(2026, args.threads)
    manifest = load_manifest(args.data)
    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint["dataset_fingerprint"] != manifest["dataset_fingerprint"]:
        parser.error("Checkpoint and data fingerprints differ; use the original prepared dataset.")
    if checkpoint["tokenizer"]["name"] != manifest["tokenizer"]["name"]:
        parser.error("Checkpoint tokenizer and evaluation tokenizer differ.")
    train_tokens = load_split(args.data, "train", manifest)
    eval_tokens = load_split(args.data, args.split, manifest)
    _, model = restore_model(checkpoint, args.module, device)
    run_mode, parameter_count = check_model_rules(model, model.config, args.module)
    require_official_manifest(manifest)
    if manifest["tokenizer"]["name"] != "byte":
        parser.error("HW8 evaluation requires byte tokenization.")
    # DO_NOT_MODIFY: full fixed-split evaluation, independent of the training loss.
    metrics = evaluate_language_model(model, eval_tokens, model.config.block_size, args.batch_size, device)
    result = {
        "schema_version": 1, "split": args.split, "checkpoint": args.checkpoint.name,
        "checkpoint_step": checkpoint["step"], "model": metrics,
        "parameter_count": parameter_count, "run_mode": run_mode,
        "baselines": baseline_metrics(train_tokens, eval_tokens, model.config.vocab_size),
        "tokenizer": manifest["tokenizer"], "dataset_fingerprint": manifest["dataset_fingerprint"],
        "source_sha256": manifest["source_sha256"], "environment": environment_info(device),
        "note": "PPL values are comparable only with the same tokenizer, data split, and evaluation protocol.",
    }
    out = args.out or args.checkpoint.parent / f"{args.split}_metrics.json"
    write_json(out, result)
    print(f"{args.split}: NLL {metrics['nll']:.4f}; PPL {metrics['perplexity']:.3f}; parameters {parameter_count:,}.")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
