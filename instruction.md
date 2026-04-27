## Objective

Predict whether an anonymized NASA POWER grid location will experience **persistent compound dry-heat stress** over the next \(H\) months, where each row is a **site-month × segment × horizon** example.

Segments (`segment_id`) select which “dry-heat persistence” metric is being evaluated:

- `0`: `vpd_kpa` spike (vapor pressure deficit proxy)
- `1`: `dry_k` spike (dryness proxy: \(-\log(1+\text{precip})\))
- `2`: `wdh` spike (windy dry-heat proxy: `vpd_kpa * WS2M`)

Horizons (`horizon_m`) are in **{1, 2}** months.

For each row at month \(t\), define the future mean:

\[
m_{s,H}(t) = \text{mean}\left(x_s(t+1), \dots, x_s(t+H)\right)
\]

The label is a site-relative tail event:

\[
\texttt{target\_compound\_dryheat\_persist\_next}=\mathbb{1}\left[m_{s,H}(t)\ge \tau(\text{site},s,H)\right]
\]

Where \(\tau(\text{site},s,H)\) is the **site-specific 90th percentile** of \(m_{s,H}(t)\) computed on **training rows only** (with a global fallback for sites with limited training history).

## Files

- `train.csv`: features + `target_compound_dryheat_persist_next`
- `test.csv`: features only (no target)
- `solution.csv`: ground-truth for scoring (not for training)
- `sample_submission.csv`, `perfect_submission.csv`: format references

## Submission format

Create `submission.csv` with exactly:

- `row_id`
- `pred_compound_dryheat_persist_next` (probability in **[0, 1]**)

## Metric (lower is better)

\[
\text{Score} = 0.55\cdot \text{LogLoss}_{all}
             + 0.30\cdot \text{LogLoss}_{slice}
             + 0.15\cdot (1 - \text{AUPRC}_{all})
\]

Slice membership is provided as `slice_arid_windy` in both `train.csv` and `test.csv`.

Deterministic scoring command:

`python score_submission.py --submission-path submission.csv --solution-path solution.csv`

## Regime shift & leakage notes

- Split is **time-based** under the hood (newer years emphasized in test), but exact dates are not exposed.
- Continuous values are released as **bins learned from training rows only**; missing is encoded as `-1` and summarized by `missing_count`.
- For honest offline evaluation, avoid random CV. Prefer:
  - era holdouts using `event_era`, and
  - group-aware checks by `site_id`.

