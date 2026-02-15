import logging
import math
from typing import Dict, Tuple

import pandas as pd

from config import KEY_COLS, SUCCESS_LABELS, UNSUCCESS_LABELS
from data_load import attach_activity_type

PROTOCOLS = {"strict", "leaky_assessment", "leaky_vle", "leaky_all"}

FEATURE_DOCS = {
    "total_clicks_t": "Sum of clicks up to t_days.",
    "active_days_t": "Number of distinct active days up to t_days.",
    "unique_resources_t": "Number of unique VLE resources visited up to t_days.",
    "unique_activity_types_t": "Number of unique activity types up to t_days.",
    "entropy_activity_types_t": "Shannon entropy over click volume per activity type up to t_days.",
    "mean_daily_clicks_t": "Mean daily clicks up to t_days.",
    "std_daily_clicks_t": "Std. dev. of daily clicks up to t_days.",
    "cv_daily_clicks_t": "Coefficient of variation (std/mean) of daily clicks up to t_days.",
    "num_submissions_t": "Count of assessment submissions up to t_days.",
    "avg_score_t": "Mean assessment score up to t_days.",
    "submission_delay_avg_t": "Mean of (date_submitted - date_due) up to t_days when due date exists.",
}


def create_labels(student_info: pd.DataFrame) -> pd.DataFrame:
    df = student_info.copy()
    valid = SUCCESS_LABELS | UNSUCCESS_LABELS
    df = df[df["final_result"].isin(valid)].copy()
    df["y"] = df["final_result"].isin(SUCCESS_LABELS).astype(int)
    labels = df[KEY_COLS + ["final_result", "y"]].drop_duplicates()

    logging.info("Label distribution overall: %s", labels["y"].value_counts(dropna=False).to_dict())
    by_group = (
        labels.groupby(["code_module", "code_presentation"])["y"]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"count": "n_students", "mean": "success_rate"})
    )
    logging.info("Label distribution per (module,presentation):\n%s", by_group.to_string(index=False))
    return labels


def filter_early(student_vle: pd.DataFrame, student_assessment: pd.DataFrame, t_days: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    vle_t = student_vle[student_vle["date"] <= t_days].copy()

    if "date_submitted" in student_assessment.columns:
        assess_t = student_assessment[student_assessment["date_submitted"] <= t_days].copy()
    else:
        logging.warning("date_submitted not found in studentAssessment; early assessment filter skipped.")
        assess_t = student_assessment.copy()

    check_leakage(vle_t, assess_t, t_days)
    return vle_t, assess_t


def check_leakage(vle_t: pd.DataFrame, assessment_t: pd.DataFrame, t_days: int) -> None:
    if not vle_t.empty and vle_t["date"].max() > t_days:
        raise ValueError(f"Temporal leakage in VLE features: max(date)={vle_t['date'].max()} > {t_days}")
    if "date_submitted" in assessment_t.columns and not assessment_t.empty and assessment_t["date_submitted"].max() > t_days:
        raise ValueError(
            f"Temporal leakage in assessment features: max(date_submitted)={assessment_t['date_submitted'].max()} > {t_days}"
        )


def _entropy_from_counts(counts: pd.Series) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts / total
    return float(-(probs[probs > 0] * probs[probs > 0].apply(math.log2)).sum())


def build_features(data: Dict[str, pd.DataFrame], labels: pd.DataFrame, t_days: int, protocol: str = "strict") -> pd.DataFrame:
    if protocol not in PROTOCOLS:
        raise ValueError(f"Unknown protocol={protocol}. Expected one of: {sorted(PROTOCOLS)}")

    student_vle = data["student_vle"]
    student_assessment = data["student_assessment"]
    assessments = data["assessments"]
    vle = data["vle"]

    cohort = labels[KEY_COLS].drop_duplicates()
    vle_raw = student_vle.merge(cohort, on=KEY_COLS, how="inner")
    assess_raw = (
        student_assessment.merge(assessments, on="id_assessment", how="left")
        .merge(cohort, on=KEY_COLS, how="inner")
    )

    if protocol == "strict":
        vle_t, assess_t = filter_early(vle_raw, assess_raw, t_days)
    else:
        # NOTE: These variants are intentionally leaky and are only meant for ablation studies.
        if protocol in {"leaky_assessment", "strict"}:
            vle_t = vle_raw[vle_raw["date"] <= t_days].copy()
        else:
            vle_t = vle_raw.copy()

        if protocol in {"leaky_vle", "strict"}:
            if "date_submitted" in assess_raw.columns:
                assess_t = assess_raw[assess_raw["date_submitted"] <= t_days].copy()
            else:
                logging.warning("date_submitted not found in studentAssessment; assessment filter skipped.")
                assess_t = assess_raw.copy()
        else:
            assess_t = assess_raw.copy()

        if not vle_t.empty:
            logging.warning("Protocol=%s: VLE max(date)=%s at cutoff t=%d", protocol, vle_t["date"].max(), t_days)
        if "date_submitted" in assess_t.columns and not assess_t.empty:
            logging.warning(
                "Protocol=%s: assessment max(date_submitted)=%s at cutoff t=%d",
                protocol,
                assess_t["date_submitted"].max(),
                t_days,
            )

    vle_t = attach_activity_type(vle_t, vle)

    volume = _build_vle_volume(vle_t)
    stability = _build_vle_stability(vle_t)
    diversity = _build_vle_diversity(vle_t)
    assessment = _build_assessment_features(assess_t)

    feat = cohort.merge(volume, on=KEY_COLS, how="left")
    feat = feat.merge(diversity, on=KEY_COLS, how="left")
    feat = feat.merge(stability, on=KEY_COLS, how="left")
    feat = feat.merge(assessment, on=KEY_COLS, how="left")
    feat = feat.fillna(0.0)
    feat = feat.set_index(KEY_COLS).sort_index()
    return feat


def _build_vle_volume(vle_t: pd.DataFrame) -> pd.DataFrame:
    if vle_t.empty:
        return pd.DataFrame(columns=KEY_COLS + ["total_clicks_t", "active_days_t", "unique_resources_t"])
    return (
        vle_t.groupby(KEY_COLS, as_index=False)
        .agg(
            total_clicks_t=("sum_click", "sum"),
            active_days_t=("date", "nunique"),
            unique_resources_t=("id_site", "nunique"),
        )
    )


def _build_vle_diversity(vle_t: pd.DataFrame) -> pd.DataFrame:
    if vle_t.empty:
        return pd.DataFrame(columns=KEY_COLS + ["unique_activity_types_t", "entropy_activity_types_t"])

    unique_types = (
        vle_t.groupby(KEY_COLS, as_index=False)
        .agg(unique_activity_types_t=("activity_type", "nunique"))
    )

    counts = (
        vle_t.groupby(KEY_COLS + ["activity_type"], as_index=False)
        .agg(type_clicks=("sum_click", "sum"))
    )
    entropy = (
        counts.groupby(KEY_COLS)
        .apply(lambda g: _entropy_from_counts(g["type_clicks"]))
        .reset_index(name="entropy_activity_types_t")
    )
    return unique_types.merge(entropy, on=KEY_COLS, how="left")


def _build_vle_stability(vle_t: pd.DataFrame) -> pd.DataFrame:
    if vle_t.empty:
        return pd.DataFrame(columns=KEY_COLS + ["mean_daily_clicks_t", "std_daily_clicks_t", "cv_daily_clicks_t"])

    daily = vle_t.groupby(KEY_COLS + ["date"], as_index=False).agg(daily_clicks=("sum_click", "sum"))
    out = (
        daily.groupby(KEY_COLS, as_index=False)
        .agg(
            mean_daily_clicks_t=("daily_clicks", "mean"),
            std_daily_clicks_t=("daily_clicks", lambda x: x.std(ddof=0)),
        )
    )
    out["std_daily_clicks_t"] = out["std_daily_clicks_t"].fillna(0.0)
    out["cv_daily_clicks_t"] = 0.0
    mask = out["mean_daily_clicks_t"] > 0
    out.loc[mask, "cv_daily_clicks_t"] = out.loc[mask, "std_daily_clicks_t"] / out.loc[mask, "mean_daily_clicks_t"]
    return out


def _build_assessment_features(assess_t: pd.DataFrame) -> pd.DataFrame:
    if assess_t.empty:
        return pd.DataFrame(columns=KEY_COLS + ["num_submissions_t", "avg_score_t", "submission_delay_avg_t"])

    assess_t = assess_t.copy()
    if "date_submitted" in assess_t.columns and "date" in assess_t.columns:
        assess_t["submission_delay"] = assess_t["date_submitted"] - assess_t["date"]
    else:
        assess_t["submission_delay"] = 0.0

    return (
        assess_t.groupby(KEY_COLS, as_index=False)
        .agg(
            num_submissions_t=("id_assessment", "count"),
            avg_score_t=("score", "mean"),
            submission_delay_avg_t=("submission_delay", "mean"),
        )
    )
