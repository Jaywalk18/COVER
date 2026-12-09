"""Train one dynamics head on encoded Action-ForkBalls latents.

Example:
    python scripts/train.py --head cover --data data/forkballs --out runs/cover/seed0 --seed 0
"""
import argparse
import json
import os

from cover.heads import HEADS
from cover.training import train

CONFIGS = os.path.join(os.path.dirname(__file__), "..", "configs", "forkballs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--head", required=True, choices=HEADS)
    ap.add_argument("--data", required=True, help="directory with train.pt and val.pt")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", help="JSON config (default: configs/forkballs/<head>.json)")
    ap.add_argument("--epochs", type=int, help="override the configured number of epochs")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    with open(args.config or os.path.join(CONFIGS, f"{args.head}.json")) as f:
        cfg = json.load(f)
    cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    train(args.head, args.data, args.out, cfg, device=args.device)


if __name__ == "__main__":
    main()
