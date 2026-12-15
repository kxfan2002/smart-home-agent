"""Run LoRA SFT: uv run python train.py --model MODEL --data DATA [--output DIR]."""

import sys

from home_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["sft", "train", *sys.argv[1:]]))
