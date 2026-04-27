## What this dataset is (and isn’t)

- **NASA POWER is gridded monthly data**
  - Each `site_id` is a fixed grid-point location (anonymized) with monthly aggregates.
  - Because it’s monthly and gridded, it will not capture local microclimates the way in‑situ stations do.
- **This is a persistence forecast**
  - The label is based on the **future mean** over 1–2 months, not a one-day spike.
  - High autocorrelation is expected; the hard part is *calibrated* tail probability under regime shift.

## NASA POWER caveats you should model around (not ignore)

- **Monthly aggregation smooths extremes**
  - A truly extreme multi-day heat/dry episode can be diluted in monthly means/totals.
  - This makes the problem more about *regime persistence* than “single-event detection”.
- **Gridded products have systematic biases**
  - Coastal cells, complex terrain, and convective precipitation regions can have larger errors.
  - This is why `spatial_bin` and the slice matter: the same bins can mean different physical regimes in different regions.
- **Precipitation is especially noisy**
  - `PRECTOTCORR` is a modeled/merged precipitation estimate; dry/wet classification can be uncertain near 0.
  - The `dry_k = -log1p(precip)` transform intentionally compresses the wet tail and emphasizes the dry tail, but also makes “near‑zero precip” months sensitive to small absolute errors.

## Data checks (domain-specific)

- **Interpretation sanity: what each segment means physically**
  - `segment_id=0` (`vpd_kpa`): vapor pressure deficit proxy (kPa). High when **hot + dry air** increases evaporative demand.
  - `segment_id=1` (`dry_k`): dryness proxy \(-\log(1+\text{precip})\). Larger = drier; extremely wet months compress toward 0.
  - `segment_id=2` (`wdh`): windy dry-heat proxy (`vpd_kpa * WS2M`). High when **dry air + wind** amplifies desiccation risk.
- **Units / sign conventions**
  - `vpd_kpa` is non-negative; if you see negatives, you have a bug.
  - `dry_k` increases as precipitation decreases; if you treat it as “precip”, you’ll invert the problem.
- **Base rates you should always inspect**
  - By `segment_id` and `horizon_m`: different tails; do not expect identical base rates.
  - By `event_era`: confirms intended regime drift (warming / shifting precip regimes).
  - By `spatial_bin`: global heterogeneity is large; some bins are data‑sparse.
  - By `slice_arid_windy`: this slice is **upweighted**; ensure it is non-degenerate and meaningfully harder.
- **Binning + missingness**
  - All `*_bin` columns are **train-fitted quantile bins**.
  - `-1` means missing / insufficient history (lags/rolling windows) and must be treated as its own category.
  - Track `missing_count`: it is often a proxy for “early in history window”, which correlates with era.

## Why these indices (vpd_kpa, dry_k, wdh) are a good “unique” formulation

- **They isolate different failure modes**
  - `vpd_kpa`: heat + humidity coupling (evaporative demand).
  - `dry_k`: precipitation scarcity / drought-like persistence.
  - `wdh`: adds wind as an amplifier; windy regimes can produce high stress even when VPD alone is moderate.
- **They are not redundant with the raw variables**
  - `vpd_kpa` is a nonlinear function of `T2M` and `RH2M` and changes the geometry of the feature space.
  - `dry_k` changes the distribution to focus modeling power on the dry tail (where risk and label mass live).
- **They create real modeling tradeoffs**
  - More complex models can fit segment-specific interactions better, but are prone to overconfidence under drift (LogLoss penalty).
  - Simpler models calibrate better but can miss cross-feature couplings without explicit interactions.

## Validation strategy (avoid leakage)

Random CV will overestimate performance because climatology is persistent and the split is time-based.

Recommended:

- **Blocked time validation using `event_era`**
  - Train on earlier eras; validate on the newest era present in training.
  - Inspect calibration drift across eras (LogLoss-heavy metric).
- **Group sanity by `site_id`**
  - The label is site-relative; models can look strong by learning site-specific base rates.
  - Evaluate per-site LogLoss for a sample of sites (especially those with low missingness).
- **Slice-aware reporting**
  - Always report metrics for:
    - all rows
    - `slice_arid_windy == 1`
    - each `segment_id` and `horizon_m`

## A reproducible baseline pipeline (explicit recipe)

- **Feature encoding**
  - Treat every `*_bin` column as categorical (including `-1`).
  - Keep `missing_count` numeric.
  - Always include `segment_id`, `horizon_m`, `event_era`, `season_bin`, `spatial_bin` as categorical keys (they define the “regime context”).
- **Validation recipe**
  - Fold A: train on `event_era` ∈ {0,1}, validate on `event_era` = 2 (newest in train).
  - Fold B (stress): train on `event_era` ∈ {0,1,2}, validate on the bridge-era subset (if you create one).
  - Report overall + slice metrics for each fold.

## A concrete baseline you can reproduce (with hyperparameters)

If you want a strong “first serious run”, use a binned-feature GBDT + calibration:

- **Model**: LightGBM-style GBDT (or equivalent)
  - objective: binary
  - learning_rate: 0.05
  - num_leaves: 64
  - min_data_in_leaf: 200
  - feature_fraction: 0.8
  - bagging_fraction: 0.8
  - bagging_freq: 1
  - lambda_l2: 2.0
  - max_depth: -1 (or cap at 10 if you see overconfidence)
  - seed: 1337
- **Categoricals**
  - treat `site_id`, `spatial_bin`, `segment_id`, `horizon_m`, `event_era`, `season_bin` as categorical
  - treat all `*_bin` columns as categorical (including `-1`)
- **Calibration**
  - fit on Fold A validation predictions:
    - temperature scaling (single scalar) as a first pass
    - if slice calibration is poor, fit a second temperature for `slice_arid_windy==1` and blend by slice membership

## Modeling baselines (and why they fit)

- **Regularized logistic regression**
  - One-hot encode binned features (include `-1` as its own category).
  - Often provides strong calibration (important for LogLoss-heavy metrics).
  - Recommended hyperparameters to start:
    - `C` in {0.1, 0.3, 1.0}
    - `class_weight='balanced'` only if your validation slice is extremely imbalanced
- **GBDT**
  - Captures non-linear interactions like `segment_id × (vpd bins) × season_bin × event_era`.
  - Useful when the same raw bins imply different risk depending on season/era.
  - Recommended starting point:
    - shallow trees + strong regularization (to avoid overconfidence under drift)
    - early stopping on era-heldout validation

High-signal interaction families:

- `segment_id × horizon_m × event_era`
- `season_bin × (T2M_mean6_bin, RH2M_mean6_bin) × spatial_bin`
- `dry_k_mean6_bin × WS2M_mean6_bin` (arid-windy regimes)

## Non-obvious failure modes

- **Site memorization vs. true generalization**
  - Because thresholds are site-relative, a model can learn site-specific base rates.
  - This can fail under era drift; blocked validation and regularization are essential.
- **Seasonality aliasing**
  - If you do not condition on `season_bin`, the model will confuse “normal dry season” with “tail dry-heat persistence”.
  - This matters more for `dry_k` and `wdh`.
- **Coupled missingness**
  - Missingness patterns can shift across time and regions; if you treat missing as “low”, you will silently mispredict.
- **Segment mixing**
  - The optimal mapping differs by segment; always condition on `segment_id`.

## Calibration plan

- Plot reliability by `event_era`, and separately on the slice.
- Consider post-hoc calibration on the newest training-era block.
- If the slice is systematically miscalibrated, consider a slice-conditional calibrator or a conservative probability cap.

## Benchmark sanity checks (so you know you’re not broken)

- **Constant prediction baseline**
  - If you score `sample_submission.csv` with the provided `solution.csv`, you should see a score around **0.72** (order-of-magnitude sanity check).
  - If your trained model is worse than this, you likely have leakage in validation, wrong encoding of `-1`, or a calibration issue.
- **Perfect submission**
  - `perfect_submission.csv` should score near 0 (tiny positive due to log-loss clipping), which confirms your scorer wiring.

## “Unique insight” checks that often move the needle

- **VPD vs RH/T nonlinearity**
  - `vpd_kpa` is a nonlinear function of T and RH; models that treat `T2M_bin` and `RH2M_bin` independently can miss this.
  - Interactions like `T2M_mean6_bin × RH2M_mean6_bin × season_bin` often matter.
- **Dryness compression**
  - `dry_k = -log1p(precip)` makes very wet months look similar (near 0). The task becomes about distinguishing the *dry tail*.
  - Emphasize the low-precip regime by interactions with `spatial_bin` (arid regions behave differently).
- **Wind amplification**
  - `wdh` can spike in mid-latitude windy regimes even when VPD alone is moderate; interactions with `WS2M_mean6_bin` help.

## Submission checklist

- `submission.csv` has exactly `row_id` and `pred_compound_dryheat_persist_next`
- ids match `test.csv`
- predictions are finite and in [0,1]
- run:

`python score_submission.py --submission-path submission.csv --solution-path solution.csv`

