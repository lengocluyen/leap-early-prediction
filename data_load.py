import logging
from pathlib import Path
from typing import Dict

import pandas as pd

from config import KEY_COLS, REQUIRED_FILES


def _require_columns(df: pd.DataFrame, name: str, columns) -> None:
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def _coerce_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(dtype="float64")
    df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[col]


def load_oulad_data(data_dir: Path) -> Dict[str, pd.DataFrame]:
    data: Dict[str, pd.DataFrame] = {}
    for key, filename in REQUIRED_FILES.items():
        path = data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing required OULAD file: {path}")
        data[key] = pd.read_csv(path)

    _validate_schema(data)
    _log_dataset_stats(data)
    return data


def _validate_schema(data: Dict[str, pd.DataFrame]) -> None:
    _require_columns(data["student_info"], "studentInfo.csv", KEY_COLS + ["final_result"])
    _require_columns(data["student_vle"], "studentVle.csv", KEY_COLS + ["id_site", "date", "sum_click"])
    _require_columns(data["vle"], "vle.csv", ["id_site", "activity_type"])
    _require_columns(data["assessments"], "assessments.csv", ["id_assessment", "code_module", "code_presentation"])
    _require_columns(data["student_assessment"], "studentAssessment.csv", ["id_assessment", "id_student", "score"])

    _coerce_numeric(data["student_vle"], "date")
    _coerce_numeric(data["student_vle"], "sum_click")
    _coerce_numeric(data["student_assessment"], "score")
    if "date_submitted" in data["student_assessment"].columns:
        _coerce_numeric(data["student_assessment"], "date_submitted")
    if "date" in data["assessments"].columns:
        _coerce_numeric(data["assessments"], "date")

    for key_col in KEY_COLS:
        if key_col in data["student_info"].columns:
            data["student_info"][key_col] = data["student_info"][key_col].astype(str)
        if key_col in data["student_vle"].columns:
            data["student_vle"][key_col] = data["student_vle"][key_col].astype(str)
        if key_col in data["assessments"].columns:
            data["assessments"][key_col] = data["assessments"][key_col].astype(str)

    if "id_student" in data["student_assessment"].columns:
        data["student_assessment"]["id_student"] = data["student_assessment"]["id_student"].astype(str)

    logging.info("Join keys used across student-level tables: %s", KEY_COLS)
    logging.info("studentVle -> vle mapping key: id_site (with module/presentation when available)")


def attach_activity_type(student_vle: pd.DataFrame, vle: pd.DataFrame) -> pd.DataFrame:
    join_cols = [c for c in ["code_module", "code_presentation", "id_site"] if c in student_vle.columns and c in vle.columns]
    if not join_cols:
        join_cols = ["id_site"]
    mapped = student_vle.merge(vle[join_cols + ["activity_type"]], on=join_cols, how="left")
    mapped["activity_type"] = mapped["activity_type"].fillna("unknown")
    return mapped


def _log_dataset_stats(data: Dict[str, pd.DataFrame]) -> None:
    logging.info("Loaded OULAD files from disk.")
    for key, df in data.items():
        logging.info("%s rows=%d cols=%d", key, len(df), len(df.columns))
    logging.info(
        "Dtypes snapshot: studentVle(date=%s,sum_click=%s), studentAssessment(score=%s,date_submitted=%s)",
        data["student_vle"]["date"].dtype if "date" in data["student_vle"].columns else "NA",
        data["student_vle"]["sum_click"].dtype if "sum_click" in data["student_vle"].columns else "NA",
        data["student_assessment"]["score"].dtype if "score" in data["student_assessment"].columns else "NA",
        data["student_assessment"]["date_submitted"].dtype
        if "date_submitted" in data["student_assessment"].columns
        else "NA",
    )

    s_info = data["student_info"]
    n_triplets = s_info[KEY_COLS].drop_duplicates().shape[0]
    logging.info("studentInfo unique (module,presentation,student)=%d", n_triplets)

    s_vle = data["student_vle"]
    logging.info(
        "studentVle date range: min=%s max=%s",
        s_vle["date"].min() if "date" in s_vle.columns else "NA",
        s_vle["date"].max() if "date" in s_vle.columns else "NA",
    )

    s_assess = data["student_assessment"]
    if "date_submitted" in s_assess.columns:
        logging.info(
            "studentAssessment date_submitted range: min=%s max=%s",
            s_assess["date_submitted"].min(),
            s_assess["date_submitted"].max(),
        )
    else:
        logging.warning("studentAssessment.csv does not contain date_submitted.")
