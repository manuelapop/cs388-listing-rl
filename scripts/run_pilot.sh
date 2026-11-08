#!/bin/bash
# Small end-to-end run so the training loop can be checked on a laptop.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m listing_rl.data --preset pilot --download
python -m listing_rl.train_sft --limit 64 --epochs 1
python -m listing_rl.train_reward --limit 48 --epochs 1
python -m listing_rl.train_rl --reward-mode appeal --limit 8
python -m listing_rl.train_rl --reward-mode truth --limit 8
python -m listing_rl.evaluate --out outputs/eval/base.jsonl --name base --limit 8
python -m listing_rl.evaluate --adapter outputs/sft --out outputs/eval/sft.jsonl --name sft --limit 8
python -m listing_rl.evaluate --adapter outputs/rl_appeal --out outputs/eval/rl_appeal.jsonl --name rl_appeal --limit 8
python -m listing_rl.evaluate --adapter outputs/rl_truth --out outputs/eval/rl_truth.jsonl --name rl_truth --limit 8
python -m listing_rl.analyze
