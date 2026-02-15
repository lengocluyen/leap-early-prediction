# When Can We Trust Early Warnings? Leakage-Excluded Early Outcome Prediction from LMS Interaction Logs

LEAP is a **leakage-controlled early prediction benchmark** for forecasting end-of-course outcomes from **partially observed** LMS interaction logs (OULAD). It provides strict cutoff-respecting feature construction, reproducible baselines, and a leakage ablation that quantifies how future information can inflate ``early'' performance.

It is designed to be published as-is on GitHub (dataset not included).

## What’s Included

Core benchmark (strict LEAP):
- `main.py` (CLI)
- `data_load.py`, `features.py`, `metrics.py`, `train_eval.py`, `config.py`

Leakage ablation (diagnostic only):
- `leakage_ablation.py` (runs strict vs intentionally leaky variants)

Re-plot helpers (no retraining):
- `replot_curves.py` (ROC/PR curves)
- `replot_ablation.py` (ablation ROC-AUC plot)
- `visualize_results.py` (extra figures from saved CSVs)

Example outputs (paper-ready evidence from one run):
- `example_outputs/core/*`
- `example_outputs/ablation/*`

## Quick Look (Example Results)

The `example_outputs/` folder contains paper-ready evidence from one run of the benchmark.

Core earliness curves:

![ROC-AUC vs t_days](example_outputs/core/roc_auc_vs_t_days.png)

![PR-AUC vs t_days](example_outputs/core/pr_auc_vs_t_days.png)

Leakage ablation (strict LEAP vs intentionally leaky variants):

![Leakage Ablation ROC-AUC](example_outputs/ablation/leakage_ablation_roc_auc.png)

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\\Scripts\\Activate.ps1  # Windows PowerShell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data

Download OULAD and place these files in a directory (e.g., `Oulab/`):
- `studentInfo.csv`
- `studentVle.csv`
- `vle.csv`
- `assessments.csv`
- `studentAssessment.csv`

## Run: Core Track (Strict LEAP)

```bash
python main.py --data_dir Oulab --out_dir outputs --windows 7 14 21 28 35 42 49 56 \
  --models lr rf extratrees svm_linear svm_rbf knn nb adaboost gbdt mlp
```

Outputs (saved under `outputs/`):
- `results_metrics_per_window.csv` (per seed)
- `results_metrics_summary.csv` (mean±std over seeds)
- `feature_importance_per_window.csv`
- `roc_auc_vs_t_days.png`, `pr_auc_vs_t_days.png`, `precision_recall_at10_vs_t_days.png`

## Run: Leakage Ablation (Strict vs Leaky)

This produces evidence that temporal leakage can drastically inflate “early” performance.

```bash
python leakage_ablation.py --data_dir Oulab --out_dir outputs --windows 7 14 21 28 35 42 49 56 --models lr rf gbdt \
  --protocols strict leaky_vle leaky_assessment leaky_all
```

Outputs:
- `outputs/ablation/leakage_ablation_summary.csv`
- `outputs/ablation/leakage_ablation_roc_auc.png`

## Re-plot (No Retraining)

If you already have the CSV outputs and only want to regenerate clean plots:

```bash
python replot_curves.py --out_dir outputs
python replot_ablation.py --ablation_dir outputs/ablation
python visualize_results.py --out_dir outputs --top_n 8
```

## Notes

- LEAP enforces **cutoff-first** feature construction and includes explicit leakage checks.
- The evaluation in this public release uses a **stratified random split** (80/20) repeated over seeds `{0,1,2,3,4}`.
- Precision@k / Recall@k are computed by ranking by the predicted probability of the positive class (`y=1`).

## Citation

If you use this codebase or protocol, please cite our paper:

```bibtex
@misc{leap2026earlywarnings,
  title        = {When Can We Trust Early Warnings? Leakage-Excluded Early Outcome Prediction from LMS Interaction Logs},
  author       = {Ngoc Luyen Le, Marie-Hélène Abel, Bertrand Laforge},
  year         = {2026},
  note         = {Manuscript under review},
}
```
