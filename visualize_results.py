import argparse
import logging
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import display_model_name


def generate_visualizations(out_dir: Path, top_n: int = 8) -> None:
    metrics_raw, metrics_summary, feature_imp = _load_results(out_dir)
    viz_dir = out_dir / "extra_viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    plot_auc_curves(metrics_summary, viz_dir)
    plot_seed_variability(metrics_raw, viz_dir)
    plot_boxplots(metrics_raw, viz_dir)
    plot_risk_capture(metrics_summary, viz_dir)
    _metric_heatmap(metrics_summary, "roc_auc", viz_dir)
    _metric_heatmap(metrics_summary, "pr_auc", viz_dir)
    _metric_heatmap(metrics_summary, "f1", viz_dir)
    _metric_heatmap(metrics_summary, "brier", viz_dir)

    if feature_imp is not None and not feature_imp.empty:
        plot_feature_heatmaps(feature_imp, viz_dir)
        plot_top_features(feature_imp, viz_dir, top_n)
        plot_feature_trends(feature_imp, viz_dir, top_n)
    else:
        logging.warning("No feature importance file found; skipping feature-importance visualizations.")

    logging.info("Additional visualizations generated in %s", viz_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate additional visualizations from OULAD benchmark outputs.")
    parser.add_argument("--out_dir", type=Path, required=True, help="Directory containing benchmark CSV outputs.")
    parser.add_argument("--top_n", type=int, default=8, help="Top N features for focused plots.")
    return parser.parse_args()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def _load_results(out_dir: Path):
    metrics_raw_path = out_dir / "results_metrics_per_window.csv"
    metrics_summary_path = out_dir / "results_metrics_summary.csv"
    feature_path = out_dir / "feature_importance_per_window.csv"

    _require_file(metrics_raw_path)
    _require_file(metrics_summary_path)

    metrics_raw = pd.read_csv(metrics_raw_path)
    metrics_summary = pd.read_csv(metrics_summary_path)
    if feature_path.exists():
        feature_imp = pd.read_csv(feature_path)
    else:
        feature_imp = None
    return metrics_raw, metrics_summary, feature_imp


def _save(fig: plt.Figure, out_path: Path) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    logging.info("Saved %s", out_path)


def plot_auc_curves(metrics_summary: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    specs = [("roc_auc", "ROC-AUC vs t_days"), ("pr_auc", "PR-AUC vs t_days")]
    for ax, (metric, title) in zip(axes, specs):
        for model in sorted(metrics_summary["model"].unique()):
            chunk = metrics_summary[metrics_summary["model"] == model].sort_values("t_days")
            ax.errorbar(
                chunk["t_days"],
                chunk[f"{metric}_mean"],
                yerr=chunk[f"{metric}_std"],
                marker="o",
                capsize=3,
                label=display_model_name(model),
            )
        ax.set_title(title)
        ax.set_xlabel("t_days")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend()
    _save(fig, out_dir / "auc_curves_side_by_side.png")


def plot_seed_variability(metrics_raw: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    specs = [("roc_auc", "Seed variability: ROC-AUC"), ("pr_auc", "Seed variability: PR-AUC")]
    for ax, (metric, title) in zip(axes, specs):
        for model in sorted(metrics_raw["model"].unique()):
            chunk = metrics_raw[metrics_raw["model"] == model].sort_values(["seed", "t_days"])
            for seed in sorted(chunk["seed"].unique()):
                s = chunk[chunk["seed"] == seed]
                ax.plot(s["t_days"], s[metric], alpha=0.35, linewidth=1)
            mean_series = chunk.groupby("t_days")[metric].mean().reset_index()
            ax.plot(
                mean_series["t_days"],
                mean_series[metric],
                linewidth=2.5,
                label=f"{display_model_name(model)} mean",
            )
        ax.set_title(title)
        ax.set_xlabel("t_days")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend()
    _save(fig, out_dir / "seed_variability_curves.png")


def plot_boxplots(metrics_raw: pd.DataFrame, out_dir: Path) -> None:
    metrics = ["roc_auc", "pr_auc", "f1", "brier"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric in zip(axes.flatten(), metrics):
        data = []
        labels = []
        for model in sorted(metrics_raw["model"].unique()):
            values = metrics_raw[metrics_raw["model"] == model][metric].dropna().values
            if len(values) > 0:
                data.append(values)
                labels.append(display_model_name(model))
        ax.boxplot(data, labels=labels, patch_artist=True)
        ax.set_title(f"{metric} distribution over seeds/windows")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25, axis="y")
    _save(fig, out_dir / "metrics_boxplots.png")


def plot_risk_capture(metrics_summary: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    specs = [
        ("precision_at_10", "Precision@10 vs t_days"),
        ("recall_at_10", "Recall@10 vs t_days"),
    ]
    for ax, (metric, title) in zip(axes, specs):
        for model in sorted(metrics_summary["model"].unique()):
            chunk = metrics_summary[metrics_summary["model"] == model].sort_values("t_days")
            ax.errorbar(
                chunk["t_days"],
                chunk[f"{metric}_mean"],
                yerr=chunk[f"{metric}_std"],
                marker="o",
                capsize=3,
                label=display_model_name(model),
            )
        ax.set_title(title)
        ax.set_xlabel("t_days")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend()
    _save(fig, out_dir / "risk_capture_curves.png")


def _metric_heatmap(metrics_summary: pd.DataFrame, metric: str, out_dir: Path) -> None:
    pivot = metrics_summary.pivot(index="model", columns="t_days", values=f"{metric}_mean")
    pivot = pivot.sort_index()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="viridis")
    ax.set_title(f"Heatmap of {metric} mean")
    ax.set_xlabel("t_days")
    ax.set_ylabel("model")
    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels([display_model_name(m) for m in list(pivot.index)])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
    _save(fig, out_dir / f"heatmap_{metric}.png")


def plot_feature_heatmaps(feature_imp: pd.DataFrame, out_dir: Path) -> None:
    agg = (
        feature_imp.groupby(["model", "metric_type", "feature", "t_days"], as_index=False)["value"]
        .mean()
        .sort_values("t_days")
    )
    for model in sorted(agg["model"].unique()):
        chunk_model = agg[agg["model"] == model]
        if chunk_model.empty:
            continue
        metric_type = chunk_model["metric_type"].iloc[0]
        table = chunk_model.pivot(index="feature", columns="t_days", values="value")
        if metric_type == "coefficient":
            vmax = np.nanmax(np.abs(table.values)) if np.isfinite(table.values).any() else 1.0
            vmin = -vmax
            cmap = "coolwarm"
        else:
            vmin = np.nanmin(table.values) if np.isfinite(table.values).any() else 0.0
            vmax = np.nanmax(table.values) if np.isfinite(table.values).any() else 1.0
            cmap = "magma"

        fig, ax = plt.subplots(figsize=(9, max(4.5, 0.35 * len(table.index))))
        im = ax.imshow(table.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(f"{display_model_name(model)} {metric_type} heatmap across windows")
        ax.set_xlabel("t_days")
        ax.set_ylabel("feature")
        ax.set_xticks(np.arange(table.shape[1]))
        ax.set_xticklabels([str(c) for c in table.columns])
        ax.set_yticks(np.arange(table.shape[0]))
        ax.set_yticklabels(list(table.index))
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
        _save(fig, out_dir / f"{model}_{metric_type}_heatmap.png")


def plot_top_features(feature_imp: pd.DataFrame, out_dir: Path, top_n: int) -> None:
    agg = feature_imp.groupby(["t_days", "model", "feature", "metric_type"], as_index=False)["value"].mean()
    latest_t = int(agg["t_days"].max())
    latest = agg[agg["t_days"] == latest_t].copy()

    for model in sorted(latest["model"].unique()):
        chunk = latest[latest["model"] == model].copy()
        if chunk.empty:
            continue
        metric_type = chunk["metric_type"].iloc[0]
        if metric_type == "coefficient":
            chunk["abs_value"] = chunk["value"].abs()
            plot_df = chunk.nlargest(top_n, "abs_value").sort_values("value")
            colors = ["#1f77b4" if v >= 0 else "#d62728" for v in plot_df["value"]]
        else:
            plot_df = chunk.nlargest(top_n, "value").sort_values("value")
            colors = ["#ff7f0e"] * len(plot_df)

        fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(plot_df))))
        ax.barh(plot_df["feature"], plot_df["value"], color=colors)
        ax.set_title(f"Top {top_n} {display_model_name(model)} features at t={latest_t}")
        ax.set_xlabel("coefficient" if metric_type == "coefficient" else "importance")
        ax.set_ylabel("feature")
        ax.grid(True, axis="x", alpha=0.3)
        _save(fig, out_dir / f"top_{top_n}_{model}_features_t{latest_t}.png")


def plot_feature_trends(feature_imp: pd.DataFrame, out_dir: Path, top_n: int) -> None:
    agg = feature_imp.groupby(["model", "feature", "t_days"], as_index=False)["value"].mean()
    for model in sorted(agg["model"].unique()):
        chunk = agg[agg["model"] == model].copy()
        if chunk.empty:
            continue
        rank = chunk.groupby("feature")["value"].apply(lambda s: s.abs().mean()).sort_values(ascending=False)
        top_features: List[str] = rank.head(top_n).index.tolist()
        fig, ax = plt.subplots(figsize=(9, 5))
        for feat in top_features:
            s = chunk[chunk["feature"] == feat].sort_values("t_days")
            ax.plot(s["t_days"], s["value"], marker="o", label=feat)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        ax.set_title(f"{display_model_name(model)} feature-value trends across t_days")
        ax.set_xlabel("t_days")
        ax.set_ylabel("value")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        _save(fig, out_dir / f"{model}_feature_trends_top{top_n}.png")


def main() -> None:
    setup_logging()
    args = parse_args()
    generate_visualizations(args.out_dir, top_n=args.top_n)


if __name__ == "__main__":
    main()
