## Overview

This competition is built from **NASA POWER** monthly meteorological data (global grid points). The task is to forecast **persistent compound dry-heat stress** over the next 1–2 months, panelized across multiple hazard proxies (`segment_id`).

## Source

NASA POWER API (monthly point data): `https://power.larc.nasa.gov/`

This competition reads cached NASA POWER JSON responses already present in this workspace.

## License

Public-Domain-US-Gov

NASA is a U.S. government agency; these data are generally publicly available.

## Features

All numeric signals are released as **train-fitted quantile bins**; `-1` means missing.

- **Panel identifiers**: `row_id`, `site_id`, `segment_id`, `horizon_m`
- **Coarsened time & space**:
  - categorical: `event_era`, `season_bin`, `spatial_bin`
  - binned spatial indices: `lat_bin_10_bin`, `lon_bin_20_bin`
- **Slice**: `slice_arid_windy`
- **Binned meteorology**:
  - raw monthly variables appear as bins: `T2M_bin`, `RH2M_bin`, `WS2M_bin`, `PRECTOTCORR_bin`
  - derived hazard proxies appear as bins: `vpd_kpa_bin`, `dry_k_bin`, `wdh_bin`
  - for each raw/derived variable above, past-only history features are also binned:
    - `*_lag1_bin`, `*_lag3_bin`, `*_mean6_bin`, `*_std12_bin`
- **Missingness**: `missing_count`

## Splitting & Leakage

- **Split policy (deterministic, time-based)**:
  - Train: years \(\le 2015\)
  - Bridge: 2016–2018 (deterministic hashed assignment to test)
  - Test: years \(\ge 2019\)
- **Leakage mitigations**:
  - exact dates and coordinates are excluded (only hashed ids and coarse bins)
  - bin edges are learned from training rows only
  - the label depends on future months not available to features

