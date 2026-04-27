## NASA POWER Compound Dry-Heat Persistence Risk (Next 1–2 Months)

Kaggle-style competition package built from **NASA POWER** monthly meteorology.

- **Task**: binary classification — predict `pred_compound_dryheat_persist_next`
- **Target**: whether compound dry-heat conditions persist over the next 1–2 months (panelized by horizon/segment)
- **Split**: time-based regime shift (see `dataset_card.md`)
- **Metric**: composite LogLoss + slice LogLoss + (1 - AUPRC) (see `instruction.md`)

### Quickstart

```bash
python build_dataset.py
python score_submission.py --submission-path sample_submission.csv --solution-path solution.csv
```

