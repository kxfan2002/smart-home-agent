"""Run inference: uv run python inference.py --model MODEL --data INPUT [--adapter DIR]."""

import sys

from home_agent.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["infer", *sys.argv[1:]]))
