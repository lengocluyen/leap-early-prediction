import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import display_model_name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-generate leakage ablation ROC-AUC plot from leakage_ablation_summary.csv.")
    p.add_argument(
        "--ablation_dir",
        type=Path,
        required=True,
        help="Directory containing leakage_ablation_summary.csv (typically: outputs/ablation).",
    )
    return p.parse_args()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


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

    summary_path = args.ablation_dir / "leakage_ablation_summary.csv"
    _require_file(summary_path)

    combined = pd.read_csv(summary_path)
    required = {"t_days", "model", "protocol", "roc_auc_mean", "roc_auc_std"}
    if not required.issubset(set(combined.columns)):
        raise ValueError(f"Unexpected schema in {summary_path}. Expected at least: {sorted(required)}")

    _save_roc_auc_plot(combined, args.ablation_dir / "leakage_ablation_roc_auc.png")


if __name__ == "__main__":
    main()

