# Problem 2: EDIT ONLY the five BEGIN_YOUR_CODE / END_YOUR_CODE regions.
# DO NOT MODIFY the provided code outside these regions.
"""Small GPT-style decoder-only Transformer used in the assignment."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model_config import GPTConfig


def get_batch(data, batch_size, block_size, device="cpu", generator=None):
    """Prepare a batch of input tokens and the correct next tokens.

    Example: input = [c, a, t], target = [a, t, .].
    The targets are prepared here; students do not need to move them.
    """
    if data.numel() <= block_size:
        raise ValueError("A split needs at least block_size + 1 tokens.")
    starts = torch.randint(0, data.numel() - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size).unsqueeze(0)
    positions = starts[:, None] + offsets
    x = data[positions].to(device)
    y = data[positions + 1].to(device)
    return x, y


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
            .view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(self, x):
        """2a: Masked multi-head attention.

        Compute scaled dot-product attention for each head. Future tokens
        must have zero attention weight. Return a context-aware embedding
        for each token. The code below prepares Q, K, V and joins the heads.
        """
        batch_size, length, embedding_size = x.shape
        # One linear layer computes Query, Key and Value together.
        q, k, v = self.c_attn(x).chunk(3, dim=-1)
        # Split the embeddings into attention heads. Each of q, k, v now has
        # shape (batch size, number of heads, sequence length, head size).
        q, k, v = [a.reshape(batch_size, length, self.n_head, self.head_dim)
                   .transpose(1, 2) for a in (q, k, v)]
        # The last two mask dimensions are query and key positions.
        # True means query position i can attend to key position j (j <= i).
        mask = self.causal_mask[:, :, :length, :length]

        # BEGIN_YOUR_CODE: 2a
        # Inputs (already prepared):
        # - q, k, v: Query, Key and Value vectors for each attention head.
        #   Shape: (batch size, number of heads, sequence length, head size).
        # - mask: True for allowed positions, False for future positions.
        # - self.head_dim: dimension of one head (d_k in scaled attention).
        # - self.attn_dropout: dropout layer for attention weights.
        #
        # Task:
        # - Compute scaled dot-product attention scores using Q and K.
        # - Mask future positions before applying softmax over key positions.
        # - Apply attention dropout, then compute the weighted sum of V.
        #
        # Output: store the result in out (same shape as v).
        # The code below combines the heads and returns the final embedding.
        # Do not use prebuilt attention functions or Transformer modules.
        raise NotImplementedError("TODO 2a: masked multi-head attention")
        # END_YOUR_CODE: 2a

        # Concatenate the attention heads and apply the output linear layer.
        out = out.transpose(1, 2).reshape(batch_size, length, embedding_size)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.mlp = MLP(config)

    def forward(self, x):
        """2b: Transformer block with Add & Norm (lecture slides 18-19).

        The block first uses masked multi-head attention, then FeedForward
        (the provided two-layer MLP). Each is followed by a skip connection
        and Layer Normalization, in the same order as the lecture diagram.
        """
        # BEGIN_YOUR_CODE: 2b
        # Inputs:
        # - x: input embeddings for the Transformer block.
        # - self.attn: masked multi-head attention.
        # - self.mlp: FeedForward (two-layer MLP).
        # - self.ln_1, self.ln_2: Layer Normalization layers.
        #
        # Task: perform Add & Norm after attention, then after FeedForward.
        # Each skip connection adds the input of that sublayer to its output.
        # Apply Layer Normalization after each addition, as in the lecture.
        #
        # Output: return the updated embeddings (same shape as x).
        raise NotImplementedError("TODO 2b: Transformer block")
        # END_YOUR_CODE: 2b


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        # Unembedding: map each embedding to scores for the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        self.lm_head.weight = self.wte.weight
        for name, parameter in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(parameter, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx):
        """2c: Predict the next token at each input position.

        idx is a batch of token IDs. For example, 2 sequences with 4 tokens
        each have shape (2, 4). Return a score for every vocabulary entry at
        every position: (2, 4, 256) in this example. These scores are called
        logits; do not apply softmax here (the loss handles it).
        """
        positions = torch.arange(idx.shape[1], device=idx.device)
        token_embeddings = self.wte(idx)
        position_embeddings = self.wpe(positions)
        # BEGIN_YOUR_CODE: 2c
        # Inputs (already prepared):
        # - token_embeddings: embeddings of the input tokens.
        # - position_embeddings: embeddings of their positions.
        # - self.drop: dropout layer.
        # - self.blocks: list of Transformer blocks.
        # - self.lm_head: final linear layer (unembedding).
        #
        # Task: combine the token and position embeddings, apply dropout,
        # pass the result through the Transformer blocks in order, and
        # use the final linear layer (unembedding) to obtain next-token scores.
        #
        # Output: return raw vocabulary scores (logits) for every position.
        # For example, 2 sequences of 4 tokens give scores of shape (2, 4, 256).
        # Do not apply softmax here; the loss function handles it.
        raise NotImplementedError("TODO 2c: GPT forward")
        # END_YOUR_CODE: 2c

    def num_parameters(self):
        return sum(parameter.numel() for parameter in self.parameters())

    def generate(self, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
        return generate(self, idx, max_new_tokens, temperature, top_k, generator)


def causal_lm_loss(logits, targets):
    """2d: Cross-entropy loss for predicting the next token.

    Example: input [c, a, t] is paired with targets [a, t, .] by get_batch.
    Compare the prediction at each input position with its given target.
    """
    # Prepare one row of vocabulary scores and one correct token ID for
    # every input position. For 2 sequences of length 4, there are 8 rows.
    scores = logits.reshape(-1, logits.shape[-1])
    correct_tokens = targets.reshape(-1)
    # BEGIN_YOUR_CODE: 2d
    # Inputs (already prepared):
    # - scores: predicted vocabulary scores, one row per input token.
    # - correct_tokens: the correct next-token ID for each row.
    #   Example: input [c, a, t] has targets [a, t, .].
    #
    # Task: compare the scores with the given correct tokens using
    # cross-entropy. You may use F.cross_entropy.
    # The input and target shapes are already prepared above.
    #
    # Output: return the mean cross-entropy loss as a single value (tensor).
    raise NotImplementedError("TODO 2d: next-token loss")
    # END_YOUR_CODE: 2d


def train_step(model, optimizer, x, y, grad_clip=1.0):
    """Perform one optimizer update and return the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = causal_lm_loss(logits, y)
    loss.backward()
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return float(loss.detach().item())


def select_next_token(scores, temperature=0.0, top_k=None, generator=None):
    """Provided helper: choose the most likely token, or sample if requested."""
    if temperature == 0:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if top_k is not None:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]), dim=-1)
        scores = torch.full_like(scores, float("-inf")).scatter(-1, indices, values)
    return torch.multinomial(F.softmax(scores, dim=-1), 1, generator=generator)


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, generator=None):
    """2e: Generate one token at a time, starting from the given prompt.

    Example: [c, a] -> [c, a, t] -> [c, a, t, .].
    Return the original prompt followed by max_new_tokens new tokens.
    Choosing the next token and limiting input length are provided below.
    """
    if max_new_tokens < 0 or temperature < 0 or (top_k is not None and top_k < 1):
        raise ValueError("Use nonnegative length/temperature and positive top_k.")
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            # The model can process at most block_size tokens at once.
            context = idx[:, -model.config.block_size:]
            # BEGIN_YOUR_CODE: 2e
            # Inputs:
            # - model: the GPT model, which predicts vocabulary scores.
            # - idx: the prompt and all tokens generated so far.
            # - context: the part of idx that fits within the model's input limit.
            # - select_next_token: provided helper for choosing a token.
            # - temperature, top_k, generator: settings for that helper.
            #
            # Task: use the model's prediction at the last position of context
            # to choose the next token with the provided helper. Append the
            # selected token to idx, not just to the shortened context.
            #
            # Output: update idx by adding one token per sequence.
            # The surrounding loop repeats this task and returns the full sequence.
            raise NotImplementedError("TODO 2e: text generation")
            # END_YOUR_CODE: 2e
        return idx
    finally:
        model.train(was_training)
