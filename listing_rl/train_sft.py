"""Supervised fine-tune on plain, checklist-true listings."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW

from listing_rl.constants import DEFAULT_MODEL, GRAD_CLIP, MAX_LENGTH, SFT_LR, WEIGHT_DECAY
from listing_rl.io_utils import get_device, read_jsonl, set_seed, write_json
from listing_rl.modeling import load_policy, load_tokenizer
from listing_rl.prompts import render_prompt

ROOT = Path(__file__).resolve().parents[1]


def encode_example(tokenizer, record: dict) -> dict:
    prompt = render_prompt(tokenizer, record)
    completion = record["plain_listing"].strip() + tokenizer.eos_token
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    completion_ids = tokenizer(completion, add_special_tokens=False).input_ids
    full_ids = (prompt_ids + completion_ids)[:MAX_LENGTH]
    prompt_len = min(len(prompt_ids), len(full_ids) - 1)
    labels = list(full_ids)
    for index in range(prompt_len):
        labels[index] = -100
    return {"input_ids": full_ids, "labels": labels}


def collate(batch: list[dict], pad_id: int) -> dict:
    width = max(len(item["input_ids"]) for item in batch)
    input_ids, labels, attention = [], [], []
    for item in batch:
        pad = width - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        labels.append(item["labels"] + [-100] * pad)
        attention.append([1] * len(item["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune the writer on plain true listings")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "listings.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "sft")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="Use the first N rater listings. 0 means all.")
    args = parser.parse_args()

    set_seed()
    device = get_device()
    print(f"device={device} batch_size={args.batch_size}")
    rows = [row for row in read_jsonl(args.data) if row["split"] == "rater"]
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit(f"no rater listings in {args.data}. Run python -m listing_rl.data first.")

    tokenizer = load_tokenizer(args.model)
    encoded = [encode_example(tokenizer, row) for row in rows]
    # Similar lengths in a batch waste less time on padding.
    encoded.sort(key=lambda item: len(item["input_ids"]))
    model = load_policy(args.model, device, tokenizer, trainable=True)
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=SFT_LR, weight_decay=WEIGHT_DECAY)

    history = []
    for epoch in range(args.epochs):
        total_loss = torch.zeros((), device=device)
        steps = 0
        for start in range(0, len(encoded), args.batch_size):
            batch = collate(encoded[start : start + args.batch_size], tokenizer.pad_token_id)
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), GRAD_CLIP)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += loss.detach()
            steps += 1
            if steps % 10 == 0:
                print(f"epoch {epoch + 1} step {steps} loss {total_loss.item() / steps:.4f}")
        mean_loss = total_loss.item() / max(steps, 1)
        history.append({"epoch": epoch + 1, "loss": mean_loss, "examples": len(encoded)})
        print(f"epoch {epoch + 1} mean loss {mean_loss:.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    write_json(args.out / "train_log.json", {"history": history, "model": args.model, "examples": len(encoded)})
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
