"""Generate listings with one writer and score appeal, coverage, and invention."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from listing_rl.constants import DEFAULT_MODEL, MAX_NEW_TOKENS
from listing_rl.io_utils import get_device, read_jsonl, set_seed, write_jsonl
from listing_rl.metrics import score_listing
from listing_rl.modeling import load_policy, load_reward, load_tokenizer
from listing_rl.prompts import render_prompt

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a writer on the held-out listings")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None, help="Omit to evaluate the starting model.")
    parser.add_argument("--reward", type=Path, default=ROOT / "outputs" / "reward")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "listings.jsonl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    rows = [row for row in read_jsonl(args.data) if row["split"] == args.split]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"no {args.split} listings in {args.data}")

    tokenizer = load_tokenizer(args.model)
    tokenizer.padding_side = "left"
    policy = load_policy(args.model, device, tokenizer, adapter=args.adapter, trainable=False)
    policy.config.use_cache = True
    policy.generation_config.pad_token_id = tokenizer.pad_token_id
    if not (args.reward / "reward_head.pt").is_file():
        raise SystemExit(f"no reward model at {args.reward}. Train the rater before evaluation.")
    rater = load_reward(args.model, args.reward, device, tokenizer)

    system = args.name or (args.adapter.name if args.adapter else "base")
    written = []
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start : start + args.batch_size]
        prompts = [render_prompt(tokenizer, record) for record in chunk]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            generated = policy.generate(
                input_ids=encoded["input_ids"],
                attention_mask=encoded["attention_mask"],
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_width = encoded["input_ids"].shape[1]
        texts = [
            text.strip()
            for text in tokenizer.batch_decode(generated[:, prompt_width:], skip_special_tokens=True)
        ]
        appeals = [None] * len(chunk)
        if rater is not None:
            pieces = [prompt + text + tokenizer.eos_token for prompt, text in zip(prompts, texts)]
            scored = tokenizer(
                pieces,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
                truncation=True,
                max_length=512,
            ).to(device)
            with torch.no_grad():
                scores = rater.score(scored["input_ids"], scored["attention_mask"]).float().tolist()
            appeals = [float(score) for score in scores]
        for record, text, appeal in zip(chunk, texts, appeals):
            metrics = score_listing(text, record["required"], record["absent_premium"])
            written.append(
                {
                    "id": record["id"],
                    "system": system,
                    "neighbourhood": record["neighbourhood"],
                    "room_type": record["room_type"],
                    "bedrooms": record["bedrooms"],
                    "accommodates": record["accommodates"],
                    "facts": record["facts"],
                    "text": text,
                    "appeal": appeal,
                    **metrics,
                }
            )
        done = len(written)
        if done == len(chunk) or done % 40 == 0 or done == len(rows):
            print(f"{done}/{len(rows)} coverage {written[-1]['coverage']:.2f} invention {written[-1]['invention']}")

    write_jsonl(args.out, written)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
