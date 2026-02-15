import logging
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import DEFAULT_RANDOM_STATE, DEFAULT_TEST_SIZE, KEY_COLS, display_model_name, ensure_dir
from features import build_features, create_labels
from metrics import compute_metrics


def _is_imbalanced(y: pd.Series, threshold: float = 0.40) -> bool:
    p = y.mean()
    return min(p, 1.0 - p) < threshold


def _build_models(model_aliases: List[str], y_train: pd.Series) -> Dict[str, object]:
    use_balanced = _is_imbalanced(y_train)
    class_weight = "balanced" if use_balanced else None

    models: Dict[str, object] = {}
    if "lr" in model_aliases:
        models["lr"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        solver="liblinear",
                        max_iter=1000,
                        class_weight=class_weight,
                        random_state=DEFAULT_RANDOM_STATE,
                    ),
                ),
            ]
        )
    if "rf" in model_aliases:
        models["rf"] = RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            random_state=DEFAULT_RANDOM_STATE,
            n_jobs=-1,
        )
    if "extratrees" in model_aliases:
        models["extratrees"] = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=2,
            random_state=DEFAULT_RANDOM_STATE,
            n_jobs=-1,
        )
    if "svm_linear" in model_aliases:
        models["svm_linear"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="linear",
                        probability=True,
                        class_weight=class_weight,
                        random_state=DEFAULT_RANDOM_STATE,
                    ),
                ),
            ]
        )
    if "svm_rbf" in model_aliases:
        models["svm_rbf"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight=class_weight,
                        random_state=DEFAULT_RANDOM_STATE,
                    ),
                ),
            ]
        )
    if "knn" in model_aliases:
        models["knn"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=15)),
            ]
        )
    if "nb" in model_aliases:
        models["nb"] = GaussianNB()
    if "adaboost" in model_aliases:
        models["adaboost"] = AdaBoostClassifier(
            n_estimators=200,
            learning_rate=0.5,
            random_state=DEFAULT_RANDOM_STATE,
        )
    if "gbdt" in model_aliases:
        models["gbdt"] = GradientBoostingClassifier(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=3,
            random_state=DEFAULT_RANDOM_STATE,
        )
    if "mlp" in model_aliases:
        models["mlp"] = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        activation="relu",
                        alpha=1e-4,
                        learning_rate_init=1e-3,
                        max_iter=300,
                        random_state=DEFAULT_RANDOM_STATE,
                    ),
                ),
            ]
        )
    return models


def _extract_importance(model_name: str, fitted_model, feature_names: List[str], t_days: int, seed: int) -> pd.DataFrame:
    if hasattr(fitted_model, "named_steps"):
        estimator = fitted_model.named_steps["model"]
    else:
        estimator = fitted_model

    if hasattr(estimator, "coef_"):
        coef = estimator.coef_
        values = coef[0] if len(getattr(coef, "shape", [])) > 1 else coef
        metric_type = "coefficient"
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        metric_type = "importance"
    else:
        return pd.DataFrame(columns=["t_days", "seed", "model", "feature", "metric_type", "value"])

    return pd.DataFrame(
        {
            "t_days": t_days,
            "seed": seed,
            "model": model_name,
            "feature": feature_names,
            "metric_type": metric_type,
            "value": values,
        }
    )


def _save_plot(summary_df: pd.DataFrame, out_dir: Path, y_col: str, filename: str, title: str) -> None:
    # Place legend outside to avoid covering curves when many model lines are present.
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for model in sorted(summary_df["model"].unique()):
        m = summary_df[summary_df["model"] == model].sort_values("t_days")
        ax.errorbar(
            m["t_days"],
            m[f"{y_col}_mean"],
            yerr=m[f"{y_col}_std"],
            marker="o",
            capsize=3,
            label=display_model_name(model),
        )
    ax.set_xlabel("t_days")
    ax.set_ylabel(y_col)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_precision_recall_at10_plot(summary_df: pd.DataFrame, out_dir: Path) -> None:
    # Split into two subplots to keep legends readable (otherwise 2 lines/model can occlude the plot).
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for model in sorted(summary_df["model"].unique()):
        m = summary_df[summary_df["model"] == model].sort_values("t_days")
        axes[0].plot(m["t_days"], m["precision_at_10_mean"], marker="o", label=display_model_name(model))
        axes[1].plot(m["t_days"], m["recall_at_10_mean"], marker="o", label=display_model_name(model))

    axes[0].set_title("Precision@10 vs t_days")
    axes[0].set_xlabel("t_days")
    axes[0].set_ylabel("precision_at_10")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Recall@10 vs t_days")
    axes[1].set_xlabel("t_days")
    axes[1].set_ylabel("recall_at_10")
    axes[1].grid(True, alpha=0.3)

    # Shared legend outside.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "precision_recall_at10_vs_t_days.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _summarize_metrics(raw_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "roc_auc",
        "f1",
        "pr_auc",
        "brier",
        "precision_at_10",
        "recall_at_10",
        "precision_at_20",
        "recall_at_20",
    ]
    grp = raw_df.groupby(["t_days", "model"], as_index=False)
    mean_df = grp[metric_cols].mean()
    std_df = grp[metric_cols].std().fillna(0.0)

    summary = mean_df[["t_days", "model"]].copy()
    for c in metric_cols:
        summary[f"{c}_mean"] = mean_df[c]
        summary[f"{c}_std"] = std_df[c]
    return summary


def run_benchmark(
    data: Dict[str, pd.DataFrame],
    out_dir: Path,
    windows: List[int],
    model_aliases: List[str],
    seeds: List[int],
    test_size: float = DEFAULT_TEST_SIZE,
    protocol: str = "strict",
) -> None:
    out_dir = ensure_dir(out_dir)
    labels = create_labels(data["student_info"])
    if labels.empty:
        raise ValueError("No valid labels after filtering final_result.")

    raw_rows = []
    importance_rows = []

    leaky_cached_X = None
    leaky_cached_y = None
    if protocol == "leaky_all":
        logging.warning("Running leaky ablation protocol=%s (intentional leakage).", protocol)
        X_all = build_features(data, labels, t_days=max(windows), protocol=protocol)
        y_all = labels.set_index(KEY_COLS).loc[X_all.index, "y"]
        leaky_cached_X = X_all
        leaky_cached_y = y_all

    for t_days in sorted(windows):
        logging.info("Building features at t_days=%d", t_days)
        if leaky_cached_X is not None:
            X_df = leaky_cached_X
            y = leaky_cached_y
        else:
            X_df = build_features(data, labels, t_days, protocol=protocol)
            y = labels.set_index(KEY_COLS).loc[X_df.index, "y"]
        if y.nunique() < 2:
            logging.warning("Skipping t_days=%d because only one class is present.", t_days)
            continue

        for seed in seeds:
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X_df,
                    y,
                    test_size=test_size,
                    random_state=seed,
                    stratify=y,
                )
            except ValueError as exc:
                logging.warning("Skipping split for t_days=%d seed=%d: %s", t_days, seed, exc)
                continue

            models = _build_models(model_aliases, y_train)
            for model_name, model in models.items():
                try:
                    model.fit(X_train, y_train)
                    y_proba = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)
                    metric = compute_metrics(y_test.reset_index(drop=True), y_proba.reset_index(drop=True))
                    row = {"t_days": t_days, "seed": seed, "model": model_name}
                    row.update(metric)
                    raw_rows.append(row)

                    imp = _extract_importance(
                        model_name=model_name,
                        fitted_model=model,
                        feature_names=list(X_df.columns),
                        t_days=t_days,
                        seed=seed,
                    )
                    if not imp.empty:
                        importance_rows.append(imp)
                except Exception as exc:
                    logging.warning("Skipping model=%s at t_days=%d seed=%d due to error: %s", model_name, t_days, seed, exc)

    if not raw_rows:
        raise ValueError("No evaluation results produced. Check filters and class balance.")

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out_dir / "results_metrics_per_window.csv", index=False)
    logging.info("Saved %s", out_dir / "results_metrics_per_window.csv")

    summary_df = _summarize_metrics(raw_df)
    summary_df.to_csv(out_dir / "results_metrics_summary.csv", index=False)
    logging.info("Saved %s", out_dir / "results_metrics_summary.csv")

    if importance_rows:
        importance_df = pd.concat(importance_rows, ignore_index=True)
        importance_df.to_csv(out_dir / "feature_importance_per_window.csv", index=False)
        logging.info("Saved %s", out_dir / "feature_importance_per_window.csv")

        for t_days in sorted(importance_df["t_days"].unique()):
            chunk = importance_df[importance_df["t_days"] == t_days].copy()
            chunk.to_csv(out_dir / f"feature_importance_t{t_days}.csv", index=False)
    else:
        logging.warning("No feature importance/coefficient outputs produced for selected models.")

    _save_plot(summary_df, out_dir, "roc_auc", "roc_auc_vs_t_days.png", "ROC-AUC vs t_days")
    _save_plot(summary_df, out_dir, "pr_auc", "pr_auc_vs_t_days.png", "PR-AUC vs t_days")
    _save_precision_recall_at10_plot(summary_df, out_dir)
    logging.info("Saved plot PNG files in %s", out_dir)
