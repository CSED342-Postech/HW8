# PROVIDED / DO NOT MODIFY: data.py
"""Provided data, checkpoint, and evaluation utilities for HW8.

Evaluation predicts each next token exactly once
using disjoint prediction blocks; context resets at the beginning of each block.
"""
from __future__ import annotations

import array
import hashlib
import importlib
import json
import math
import platform
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


DATA_SCHEMA_VERSION = 1
EVALUATION_SCHEME = "disjoint_predictions_block_reset_v1"
OFFICIAL_FINGERPRINT = '9a9a85a4f75bfa47c70447c3ef8e38b04969d4414482e7ec7fa6d2802f04622c'
OFFICIAL_SOURCE_SHA256 = 'aff8c174c2ac60812c95bcc313cec0997e31f1107022782b9e0d0327eeeb0b51'
OFFICIAL_TOKENS = {'train': 8054011, 'val': 262104, 'test': 262016}


def require_official_manifest(manifest):
    if manifest.get('dataset_fingerprint') != OFFICIAL_FINGERPRINT:
        raise ValueError('Not the official HW8 dataset. Restore data/tinystories from the supplied student release; do not regenerate the data.')
    if manifest.get('source_sha256') != OFFICIAL_SOURCE_SHA256:
        raise ValueError('Official source SHA256 mismatch.')
    if manifest.get('tokenizer', {}).get('name') != 'byte' or manifest['tokenizer']['vocab_size'] != 256:
        raise ValueError('Official tokenizer mismatch.')
    if {s: manifest['splits'][s]['n_tokens'] for s in OFFICIAL_TOKENS} != OFFICIAL_TOKENS:
        raise ValueError('Official split sizes mismatch.')


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def token_digest(token_ids: list[int]) -> str:
    """Hash token IDs in a portable, explicitly little-endian uint32 format."""
    packed = array.array("I", token_ids)
    if packed.itemsize != 4:
        raise RuntimeError("This platform does not provide a 32-bit unsigned int.")
    if sys.byteorder != "little":
        packed.byteswap()
    return sha256_bytes(packed.tobytes())


def encode_text(text: str, tokenizer: dict[str, Any]) -> list[int]:
    if tokenizer["name"] != "byte":
        raise ValueError("HW8 uses UTF-8 byte tokenization only.")
    return list(text.encode("utf-8"))


def decode_tokens(token_ids: list[int], tokenizer: dict[str, Any]) -> str:
    if tokenizer["name"] != "byte":
        raise ValueError("HW8 uses UTF-8 byte tokenization only.")
    # Untrained byte models can produce invalid UTF-8 sequences.
    return bytes(token_ids).decode("utf-8", errors="replace")


def dataset_fingerprint(manifest: dict[str, Any]) -> str:
    """Identity depends on actual tokens, not machine paths or .pt encoding."""
    tokenizer = manifest["tokenizer"]
    identity = {
        "schema_version": manifest["schema_version"],
        "source_sha256": manifest["source_sha256"],
        "split_policy": manifest["split_policy"],
        "tokenizer": {k: tokenizer[k] for k in ("name", "encoding", "vocab_size")},
        "splits": {
            split: {
                key: info[key]
                for key in ("raw_sha256", "n_bytes", "n_tokens", "token_sha256")
            }
            for split, info in manifest["splits"].items()
        },
    }
    return sha256_bytes(json.dumps(identity, sort_keys=True).encode("utf-8"))


def load_manifest(directory: str | Path) -> dict[str, Any]:
    path = Path(directory) / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Copy the bundled data/tinystories directory from the student release.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != DATA_SCHEMA_VERSION:
        raise ValueError("Unsupported prepared-data schema version.")
    if set(manifest["splits"]) != {"train", "val", "test"}:
        raise ValueError("Dataset must contain train, val, and test splits.")
    if dataset_fingerprint(manifest) != manifest.get("dataset_fingerprint"):
        raise ValueError("Dataset metadata fingerprint does not match its contents.")
    return manifest


# DO_NOT_MODIFY: preserve split identity and token content checks.
def load_split(directory: str | Path, split: str,
               manifest: dict[str, Any] | None = None) -> torch.Tensor:
    manifest = manifest if manifest is not None else load_manifest(directory)
    info = manifest["splits"][split]
    # Paths are fixed rather than taken from an arbitrary checkpoint or manifest.
    path = Path(directory) / f"{split}.pt"
    if sha256_bytes(path.read_bytes()) != info["file_sha256"]:
        raise ValueError(f"{split}.pt was modified. Restore the original supplied split.")
    tokens = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 1 or tokens.dtype != torch.long:
        raise ValueError(f"{split}.pt must contain a 1-D torch.long tensor.")
    if tokens.numel() != info["n_tokens"] or tokens.numel() < 2:
        raise ValueError(f"Invalid token count for the {split} split.")
    if tokens.min().item() < 0 or tokens.max().item() >= manifest["tokenizer"]["vocab_size"]:
        raise ValueError(f"Out-of-vocabulary token in {split}.")
    if token_digest(tokens.tolist()) != info["token_sha256"]:
        raise ValueError(f"The token content hash is incorrect for {split}.")
    return tokens


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError("Use auto, cpu, cuda, cuda:N, or mps as the device.")
    return device


def seed_everything(seed: int, threads: int = 2) -> None:
    if threads < 1:
        raise ValueError("--threads must be at least one.")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def environment_info(device: torch.device) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "num_threads": torch.get_num_threads(),
        "cuda_version": torch.version.cuda,
    }


def import_model_module(module_name: str):
    module = importlib.import_module(module_name)
    required = ("GPT", "get_batch", "causal_lm_loss", "train_step", "generate")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise ValueError(f"{module_name} is missing {', '.join(missing)}")
    return module


def safe_perplexity(nll: float) -> float:
    if not math.isfinite(nll):
        raise ValueError("Non-finite negative log-likelihood.")
    # Return infinity for mathematically huge values; write_json rejects them so
    # a broken run cannot silently create invalid JSON metrics.
    return math.exp(nll) if nll < 709 else float("inf")


# DO_NOT_MODIFY: canonical token-weighted next-token NLL and PPL.
def evaluate_language_model(model: torch.nn.Module, tokens: torch.Tensor,
                            block_size: int, batch_size: int,
                            device: torch.device) -> dict[str, Any]:
    """Full deterministic token-weighted NLL, including the final short block.

    For a length-N split, targets 1 through N-1 are scored exactly once. Each
    full block predicts block_size targets; adjacent raw blocks overlap by their
    boundary token. The first target of each block has one token of context.
    This is a specified finite-context evaluation, not sliding-window PPL.
    """
    if tokens.ndim != 1 or tokens.numel() < 2:
        raise ValueError("Evaluation requires at least two 1-D token IDs.")
    if block_size < 1 or batch_size < 1:
        raise ValueError("block_size and batch_size must be positive.")
    if block_size > model.config.block_size:
        raise ValueError("Evaluation block exceeds the model context length.")
    was_training = model.training
    n_targets = tokens.numel() - 1
    n_full, remainder = divmod(n_targets, block_size)
    total_nll = 0.0
    total_count = 0
    model.eval()
    try:
        with torch.inference_mode():
            for first_block in range(0, n_full, batch_size):
                starts = [i * block_size for i in range(first_block, min(n_full, first_block + batch_size))]
                x = torch.stack([tokens[s:s + block_size] for s in starts]).to(device)
                y = torch.stack([tokens[s + 1:s + block_size + 1] for s in starts]).to(device)
                logits = model(x)
                loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
                total_nll += float(loss_sum.item())
                total_count += y.numel()
            if remainder:
                start = n_full * block_size
                x = tokens[start:-1].unsqueeze(0).to(device)
                y = tokens[start + 1:].unsqueeze(0).to(device)
                logits = model(x)
                loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
                total_nll += float(loss_sum.item())
                total_count += y.numel()
    finally:
        model.train(was_training)
    if total_count != n_targets:
        raise AssertionError("Evaluation did not score every target exactly once.")
    nll = total_nll / total_count
    return {
        "nll": nll, "perplexity": safe_perplexity(nll), "nll_sum": total_nll,
        "n_tokens": total_count, "block_size": block_size,
        "evaluation_scheme": EVALUATION_SCHEME,
    }


def baseline_metrics(train_tokens: torch.Tensor, eval_tokens: torch.Tensor,
                     vocab_size: int, smoothing: float = 1.0) -> dict[str, Any]:
    if smoothing <= 0 or eval_tokens.numel() < 2:
        raise ValueError("Use positive smoothing and at least two evaluation tokens.")
    counts = torch.bincount(train_tokens, minlength=vocab_size).double()
    probabilities = (counts + smoothing) / (counts.sum() + smoothing * vocab_size)
    nll = float((-probabilities.log()[eval_tokens[1:]]).mean().item())
    return {
        "uniform": {"nll": math.log(vocab_size), "perplexity": float(vocab_size)},
        "train_unigram": {"nll": nll, "perplexity": safe_perplexity(nll), "additive_smoothing": smoothing},
        "n_tokens": eval_tokens.numel() - 1,
    }


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"schema_version", "model_state", "model_config", "tokenizer", "dataset_fingerprint", "step"}
    if not isinstance(checkpoint, dict) or not expected.issubset(checkpoint):
        raise ValueError("This file is not an HW8 checkpoint.")
    if checkpoint["schema_version"] != 1:
        raise ValueError("Unsupported checkpoint schema.")
    return checkpoint


def restore_model(checkpoint: dict[str, Any], module_name: str, device: torch.device):
    from model_config import GPTConfig
    module = import_model_module(module_name)
    config_type = getattr(module, "GPTConfig", GPTConfig)
    model = module.GPT(config_type(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device)
    return module, model


def write_json(path: str | Path, content: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
