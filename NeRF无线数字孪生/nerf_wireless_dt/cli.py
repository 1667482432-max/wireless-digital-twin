from __future__ import annotations

import argparse

from .config import load_config
from .training import predict, train


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="NeRF Physical AI wireless channel field")
    commands = root.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train and report C1/C2/C3/score")
    train_parser.add_argument("--config", default="configs/nerf_rank128.json")
    train_parser.add_argument("--device", default="auto")
    train_parser.add_argument("--epochs", type=int, default=None)
    train_parser.add_argument("--neighbors", type=int, default=8)
    predict_parser = commands.add_parser("predict", help="Generate Round1_Test_Channel.npy")
    predict_parser.add_argument("--config", default="configs/nerf_rank128.json")
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--output", default="Round1_Test_Channel.npy")
    predict_parser.add_argument("--device", default="auto")
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "train":
        checkpoint = train(config, args.device, args.epochs, args.neighbors)
        print(f"best checkpoint: {checkpoint}")
    else:
        output = predict(config, args.checkpoint, args.output, args.device)
        print(f"submission written: {output}")


if __name__ == "__main__":
    main()
