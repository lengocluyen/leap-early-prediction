import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import display_model_name

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-generate main curve plots from results_metrics_summary.csv.")
    p.add_argument("--out_dir", type=Path, required=True, help="Output directory containing results_metrics_summary.csv.")
    return p.parse_args()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def _save_metric_curve(summary: pd.DataFrame, metric: str, out_path: Path, title: str) -> None:
    # Legend outside avoids occluding lines when many models are plotted.
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for model in sorted(summary["model"].unique()):
        m = summary[summary["model"] == model].sort_values("t_days")
        ax.errorbar(
            m["t_days"],
            m[f"{metric}_mean"],
            yerr=m.get(f"{metric}_std", None),
            marker="o",
            capsize=3,
            label=display_model_name(model),
        )
    ax.set_xlabel("t_days")
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logging.info("Saved %s", out_path)


def main() -> None:
    setup_logging()
    args = parse_args()

    summary_path = args.out_dir / "results_metrics_summary.csv"
    _require_file(summary_path)

    summary = pd.read_csv(summary_path)
    if not {"t_days", "model"}.issubset(summary.columns):
        raise ValueError(f"Unexpected schema in {summary_path}")

    _save_metric_curve(summary, "roc_auc", args.out_dir / "roc_auc_vs_t_days.png", "ROC-AUC vs t_days")
    _save_metric_curve(summary, "pr_auc", args.out_dir / "pr_auc_vs_t_days.png", "PR-AUC vs t_days")


if __name__ == "__main__":
    main()
