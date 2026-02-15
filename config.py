from pathlib import Path


KEY_COLS = ["code_module", "code_presentation", "id_student"]
SUCCESS_LABELS = {"Pass", "Distinction"}
UNSUCCESS_LABELS = {"Fail", "Withdrawn"}

DEFAULT_WINDOWS = [7, 14, 21]
DEFAULT_SEEDS = [0, 1, 2, 3, 4]
DEFAULT_TEST_SIZE = 0.2
DEFAULT_MODEL_ALIASES = [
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
DEFAULT_RANDOM_STATE = 42

# Consistent method naming across figures, tables, and text.
# Keys are model aliases used by the CLI/config; values are paper-friendly display names.
MODEL_DISPLAY_NAMES = {
    "lr": "LR",
    "rf": "RF",
    "extratrees": "ExtraTrees",
    "gbdt": "GBDT",
    "adaboost": "AdaBoost",
    "svm_linear": "SVM-Lin",
    "svm_rbf": "SVM-RBF",
    "knn": "kNN",
    "nb": "NB",
    "mlp": "MLP",
    # Advanced-track aliases (if used in figures).
    "lstm": "LSTM",
    "gru": "GRU",
    "tenc": "TEnc",
    "mlp_seq": "MLP-Seq",
}

REQUIRED_FILES = {
    "student_info": "studentInfo.csv",
    "student_vle": "studentVle.csv",
    "vle": "vle.csv",
    "assessments": "assessments.csv",
    "student_assessment": "studentAssessment.csv",
}


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def display_model_name(alias: str) -> str:
    return MODEL_DISPLAY_NAMES.get(alias, alias)
