import argparse
import logging
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd

from data_load import load_oulad_data
from train_eval import run_benchmark
from config import display_model_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage ablation: strict vs intentionally leaky protocols.")
    parser.add_argument("--data_dir", type=Path, required=True, help="Directory containing OULAD CSV files.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Base output directory.")
    parser.add_argument("--windows", type=int, nargs="+", required=True, help="Cutoff windows in days.")
    parser.add_argument("--models", type=str, nargs="+", required=True, help="Model aliases to evaluate.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Random seeds.")
    parser.add_argument(
        "--protocols",
        type=str,
        nargs="+",
        default=["strict", "leaky_all"],
        choices=["strict", "leaky_assessment", "leaky_vle", "leaky_all"],
        help="Protocols to compare.",
    )
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _load_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"t_days", "model"}.issubset(df.columns):
        raise ValueError(f"Unexpected summary schema in {path}")
    return df


def _save_roc_auc_plot(combined: pd.DataFrame, out_path: Path) -> None:
    models = sorted(combined["model"].unique())
    protocols = sorted(combined["protocol"].unique())
    n_models = len(models)
    ncols = 2
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, max(4, 3.2 * nrows)), squeeze=False)

    protocol_display = {
        "strict": "Strict (LEAP)",
        "leaky_vle": "Leaky-VLE",
        "leaky_assessment": "Leaky-Assess",
        "leaky_all": "Leaky-All",
    }

    legend_handles = None
    legend_labels = None

    for idx, model in enumerate(models):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r][c]
        chunk_m = combined[combined["model"] == model].sort_values("t_days")
        for protocol in protocols:
            s = chunk_m[chunk_m["protocol"] == protocol].sort_values("t_days")
            if s.empty:
                continue
            ax.errorbar(
                s["t_days"],
                s["roc_auc_mean"],
                yerr=s["roc_auc_std"],
                marker="o",
                capsize=3,
                label=protocol_display.get(protocol, protocol),
            )
        ax.set_title(display_model_name(model))
        ax.set_xlabel("t_days")
        ax.set_ylabel("roc_auc")
        ax.grid(True, alpha=0.3)

        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    for idx in range(n_models, nrows * ncols):
        r = idx // ncols
        c = idx % ncols
        axes[r][c].axis("off")

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            frameon=True,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", out_path)


def main() -> None:
    setup_logging()
    args = parse_args()

    ablation_dir = args.out_dir / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)

    data = load_oulad_data(args.data_dir)

    summaries: List[pd.DataFrame] = []
    for protocol in args.protocols:
        proto_dir = ablation_dir / protocol
        proto_dir.mkdir(parents=True, exist_ok=True)
        run_benchmark(
            data=data,
            out_dir=proto_dir,
            windows=args.windows,
            model_aliases=args.models,
            seeds=args.seeds,
            protocol=protocol,
        )
        summary = _load_summary(proto_dir / "results_metrics_summary.csv").copy()
        summary["protocol"] = protocol
        summaries.append(summary)

    combined = pd.concat(summaries, ignore_index=True)
    combined.to_csv(ablation_dir / "leakage_ablation_summary.csv", index=False)
    logging.info("Saved %s", ablation_dir / "leakage_ablation_summary.csv")

    _save_roc_auc_plot(combined, ablation_dir / "leakage_ablation_roc_auc.png")


if __name__ == "__main__":
    main()
