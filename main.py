import argparse
import logging
from pathlib import Path
from typing import List

from config import DEFAULT_MODEL_ALIASES, DEFAULT_SEEDS, DEFAULT_WINDOWS
from data_load import load_oulad_data
from train_eval import run_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OULAD early prediction benchmark")
    parser.add_argument("--data_dir", type=Path, required=True, help="Directory containing OULAD CSV files")
    parser.add_argument("--out_dir", type=Path, required=True, help="Directory to save outputs")
    parser.add_argument("--windows", type=int, nargs="+", default=DEFAULT_WINDOWS, help="Early windows in days")
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=DEFAULT_MODEL_ALIASES,
        choices=[
            "lr",
            "rf",
            "extratrees",
            "svm_linear",
            "svm_rbf",
            "knn",
            "nb",
            "adaboost",
            "gbdt",
            "mlp",
        ],
    )
    return parser.parse_args()


def _setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _normalize_models(models: List[str]) -> List[str]:
    ordered = [
        "lr",
        "rf",
        "extratrees",
        "svm_linear",
        "svm_rbf",
        "knn",
        "nb",
        "adaboost",
        "gbdt",
        "mlp",
    ]
    return [m for m in ordered if m in set(models)]


def main() -> None:
    _setup_logging()
    args = parse_args()
    models = _normalize_models(args.models)
    if not models:
        raise ValueError("No valid models selected. Choose from: lr rf extratrees svm_linear svm_rbf knn nb adaboost gbdt mlp")

    data = load_oulad_data(args.data_dir)
    run_benchmark(
        data=data,
        out_dir=args.out_dir,
        windows=args.windows,
        model_aliases=models,
        seeds=DEFAULT_SEEDS,
    )


if __name__ == "__main__":
    main()
