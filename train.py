"""Generate the synthetic calibration set, train all models and save the best.

Usage:
    python train.py                       # default 3000 samples, all models
    python train.py --samples 5000 --models pls xgboost
"""
from __future__ import annotations

import argparse

from src import config
from src.data_collection import generate_dataset
from src.ml_engine import HAS_XGBOOST, save_model, train_models


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=int, default=config.TRAINING.n_samples)
    p.add_argument("--models", nargs="+", default=list(config.TRAINING.models),
                   choices=["pls", "random_forest", "xgboost"])
    p.add_argument("--cv-folds", type=int, default=config.TRAINING.cv_folds)
    p.add_argument("--save-dataset", action="store_true", help="also write the dataset to data/")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Generating {args.samples} synthetic NIR spectra ({len(config.WAVELENGTHS)} wavelengths)...")
    df = generate_dataset(args.samples)
    if args.save_dataset:
        config.DATA_DIR.mkdir(exist_ok=True)
        df.to_csv(config.DATASET_PATH, index=False)
        print(f"Dataset saved to {config.DATASET_PATH}")

    if not HAS_XGBOOST and "xgboost" in args.models:
        print("xgboost not installed -> using sklearn HistGradientBoosting for the 'xgboost' slot")

    result = train_models(df, args.models, cv_folds=args.cv_folds)
    print("\nModel leaderboard (held-out test set):")
    print(result.leaderboard().round(3).to_string(index=False))

    save_model(result)
    print(f"\nBest model: {result.best_name} -> {config.MODEL_PATH}")
    print(f"Metrics   : {config.METRICS_PATH}")


if __name__ == "__main__":
    main()
