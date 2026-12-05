# Problem 3 (OPTIONAL): You may freely edit or extend this configuration.
# Keep block_size=128, vocab_size=256, and at most 5M model parameters.
from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_embd: int = 256
    dropout: float = 0.1
