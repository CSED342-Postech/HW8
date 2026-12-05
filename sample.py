# PROVIDED / DO NOT MODIFY: sample.py
"""Generate a continuation with a trained HW8 checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data import (
    choose_device, decode_tokens, encode_text, load_checkpoint,
    restore_model, seed_everything,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--stop-after-periods", "--stop_after_periods", type=int, default=2,
                        help="Stop after this many newly generated periods (0 disables stopping).")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 chooses the most likely token")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, help="Save the generated text")
    parser.add_argument("--module", default="model")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.prompt:
        parser.error("A nonempty prompt is required.")
    if args.max_new_tokens < 0 or args.temperature < 0 or args.top_k < 1:
        parser.error("Use nonnegative max-new-tokens and temperature, and positive top-k.")
    if args.stop_after_periods < 0:
        parser.error("Use a nonnegative stop-after-periods value.")
    device = choose_device(args.device)
    seed_everything(args.seed, args.threads)
    checkpoint = load_checkpoint(args.checkpoint)
    module, model = restore_model(checkpoint, args.module, device)
    # Reset after model construction so sampling RNG does not depend on how many
    # random numbers initialization consumed before checkpoint restoration.
    seed_everything(args.seed, args.threads)
    prompt_ids = encode_text(args.prompt, checkpoint["tokenizer"])
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    model.eval()
    if args.stop_after_periods == 0:
        generated = module.generate(model, idx, args.max_new_tokens,
                                    temperature=args.temperature, top_k=args.top_k)
    else:
        generated = idx
        period_id = encode_text(".", checkpoint["tokenizer"])[0]
        periods = 0
        for _ in range(args.max_new_tokens):
            generated = module.generate(model, generated, 1,
                                        temperature=args.temperature, top_k=args.top_k)
            if generated[0, -1].item() == period_id:
                periods += 1
                if periods >= args.stop_after_periods:
                    break
    text = decode_tokens(generated[0].tolist(), checkpoint["tokenizer"])
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
