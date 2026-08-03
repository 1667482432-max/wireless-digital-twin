from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import load_config, resolve_path
from .baselines import evaluate_knn
from .data import RoundDimensions
from .evaluation import evaluate_npy_files
from .inference import predict_test_channels
from .pipeline import prepare_project
from .training import train_project
from .pca_training import train_pca_baseline
from .anchor_training import predict_anchor_model, train_anchor_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Round 1 Physical AI wireless digital twin")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Build BEV map features, split indices, and scene plot")
    prepare.add_argument("--config", default="configs/quick_500.json")
    prepare.add_argument("--force", action="store_true")

    train = subparsers.add_parser("train", help="Train the map-conditioned channel field")
    train.add_argument("--config", default="configs/quick_500.json")
    train.add_argument("--device", default="auto")
    train.add_argument("--epochs", type=int, default=None)
    train.add_argument("--resume", default=None)

    predict = subparsers.add_parser("predict", help="Generate official Round1_Test_Channel.npy")
    predict.add_argument("--config", default="configs/quick_500.json")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--output", default="Round1_Test_Channel.npy")
    predict.add_argument("--device", default="auto")

    knn = subparsers.add_parser("knn", help="Evaluate the reproducible 1-nearest-neighbor baseline")
    knn.add_argument("--config", default="configs/baseline_pca.json")

    pca_train = subparsers.add_parser("train-pca", help="Train the normalized PCA coordinate MLP baseline")
    pca_train.add_argument("--config", default="configs/baseline_pca.json")
    pca_train.add_argument("--device", default="auto")
    pca_train.add_argument("--epochs", type=int, default=None)

    anchor_train = subparsers.add_parser("train-anchor", help="Train the map-conditioned PCA anchor neural field")
    anchor_train.add_argument("--config", default="configs/baseline_pca.json")
    anchor_train.add_argument("--device", default="auto")
    anchor_train.add_argument("--epochs", type=int, default=50)
    anchor_train.add_argument("--neighbors", type=int, default=8)

    anchor_predict = subparsers.add_parser("predict-anchor", help="Generate test channels with the anchor field")
    anchor_predict.add_argument("--config", default="configs/baseline_pca.json")
    anchor_predict.add_argument("--checkpoint", required=True)
    anchor_predict.add_argument("--output", default="Round1_Test_Channel.npy")
    anchor_predict.add_argument("--device", default="auto")

    evaluate = subparsers.add_parser("evaluate", help="Evaluate prediction/target NPY files")
    evaluate.add_argument("--config", default="configs/quick_500.json")
    evaluate.add_argument("--prediction", required=True)
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument("--device", default="auto")
    evaluate.add_argument("--batch-size", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "prepare":
        prepare_project(config, force=args.force)
    elif args.command == "train":
        bev = resolve_path(config, config.data.bev_path)
        split = resolve_path(config, config.data.split_path)
        if not bev.exists() or not split.exists():
            prepare_project(config)
        checkpoint = train_project(config, args.device, args.epochs, args.resume)
        print(f"best checkpoint: {checkpoint}")
    elif args.command == "predict":
        output = predict_test_channels(config, args.checkpoint, args.output, args.device)
        print(f"submission written: {output}")
    elif args.command == "knn":
        positions = np.load(resolve_path(config, config.data.train_pos_path), mmap_mode="r")
        channels = np.load(resolve_path(config, config.data.train_channel_path), mmap_mode="r")
        metrics = evaluate_knn(
            positions,
            channels,
            resolve_path(config, config.data.split_path),
            resolve_path(config, config.data.setup_path),
        )
        for key, value in metrics.items():
            print(f"{key}={value:.8g}")
    elif args.command == "train-pca":
        checkpoint = train_pca_baseline(config, args.device, args.epochs)
        print(f"best PCA checkpoint: {checkpoint}")
    elif args.command == "train-anchor":
        checkpoint = train_anchor_model(config, args.device, args.epochs, args.neighbors)
        print(f"best anchor checkpoint: {checkpoint}")
    elif args.command == "predict-anchor":
        output = predict_anchor_model(config, args.checkpoint, args.output, args.device)
        print(f"submission written: {output}")
    elif args.command == "evaluate":
        dims = RoundDimensions.from_json(resolve_path(config, config.data.setup_path))
        metrics = evaluate_npy_files(args.prediction, args.target, dims, args.device, args.batch_size)
        for key, value in metrics.items():
            print(f"{key}={value:.8g}")


if __name__ == "__main__":
    main()
