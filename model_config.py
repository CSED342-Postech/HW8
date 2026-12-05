# PROVIDED / DO NOT MODIFY: model_config.py
# Use model_refined_config.py for optional Problem 3 model settings.
"""Basic model settings and the assignment's size limits."""
from dataclasses import dataclass


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1

    def __post_init__(self):
        if self.n_head < 1 or self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by a positive n_head.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")


MAX_PARAMETERS = 5_000_000
BASELINE_SMALL_PARAMETERS = 4_836_864
SMALL = (6, 256, 8, 128, 256)
FIELDS = ("n_layer", "n_embd", "n_head", "block_size", "vocab_size")


def check_model_rules(model, config, module_name):
    if module_name == "model":
        if config != GPTConfig() or model.config != config:
            raise ValueError("Baseline must use the original Small model configuration.")
    elif any((cfg.block_size, cfg.vocab_size) != (128, 256)
             for cfg in (config, model.config)):
        raise ValueError("Refinements must keep context 128 and vocabulary 256.")

    count = sum(parameter.numel() for parameter in model.parameters())
    if count > MAX_PARAMETERS:
        raise ValueError(f"Model has {count:,} parameters; maximum is {MAX_PARAMETERS:,}.")
    if module_name == "model" and count != BASELINE_SMALL_PARAMETERS:
        raise ValueError(f"Baseline must have {BASELINE_SMALL_PARAMETERS:,} parameters; found {count:,}.")
    return ("small" if module_name == "model" else "refined"), count
