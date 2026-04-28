## NASA POWER Compound Dry-Heat Persistence Risk (Next 1–2 Months)

Portfolio-ready, Kaggle-style prediction task built from **NASA POWER** monthly meteorology.

### What you’re predicting
- **Task**: binary classification
- **Predict**: `pred_compound_dryheat_persist_next`
- **Target**: `target_compound_dryheat_persist_next` — compound dry-heat conditions persist in the next **1 or 2 months**
- **Panelization**: rows are expanded across `segment_id` (different physical indices) and `horizon_m ∈ {1,2}`

### Data & evaluation highlights
- **Rows**: train **105,768**, test **60,510**
- **Positive rate (train)**: ~**0.110**
- **Split**: time-based regime shift (details in `dataset_card.md`)
- **Metric**: composite scorer (LogLoss overall + slice LogLoss + (1 − AUPRC)); see `instruction.md`
- **Slice**: `slice_arid_windy` focuses on arid/windy regimes where dry-heat persistence is most impactful

### Repository contents
- `train.csv`, `test.csv`, `solution.csv`
- `sample_submission.csv`, `perfect_submission.csv`
- `build_dataset.py`, `build_meta.json`
- `score_submission.py`
- `instruction.md`, `golden_workflow.md`, `dataset_card.md`

### Quickstart

```bash
python build_dataset.py
python score_submission.py --submission-path sample_submission.csv --solution-path solution.csv
```

Baseline tips:
- Treat `site_id`, `segment_id`, and `horizon_m` as categorical
- Calibrate probabilities (LogLoss-heavy metric)

### Why this is interesting (and non-trivial)
- **Compound hazard**: dry-heat is not just “hot”—it’s heat + low moisture + (optionally) wind; the dataset includes multiple physical indices via `segment_id`.
- **Seasonality traps**: the biggest “gotcha” is learning the calendar instead of the regime transition; time splits pressure this.
- **Slice pressure**: `slice_arid_windy` focuses on the regimes that are most operationally meaningful (and hardest to calibrate).

### Target intuition
The label answers:
> “Once conditions become dry-and-hot, will they *stay* dry-and-hot into the next 1–2 months?”

### Source
NASA POWER:
- `https://power.larc.nasa.gov/`

