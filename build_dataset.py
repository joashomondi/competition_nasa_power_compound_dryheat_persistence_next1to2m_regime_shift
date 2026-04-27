from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


COMP_DIR = Path(__file__).resolve().parent
ROOT = COMP_DIR.parent

UPSTREAM_CACHE_DIR = ROOT / "competition_nasa_power_heatstress_extreme_nextmonth_regime_shift" / "_cache"

ID_COLUMN = "row_id"
SITE_COLUMN = "site_id"
SEGMENT_COLUMN = "segment_id"
HORIZON_COLUMN = "horizon_m"
ERA_COLUMN = "event_era"
TARGET_COLUMN = "target_compound_dryheat_persist_next"
PRED_COLUMN = "pred_compound_dryheat_persist_next"
SLICE_COLUMN = "slice_arid_windy"
MISSING_COLUMN = "missing_count"

N_BINS = 16
MIN_TRAIN_ROWS = 12_000


@dataclass(frozen=True)
class Config:
    # Temporal span inside cached files.
    start_year: int = 2001
    end_year: int = 2024

    # Split (regime shift).
    train_max_year: int = 2015
    bridge_years: Tuple[int, ...] = (2016, 2017, 2018)
    test_min_year: int = 2019
    bridge_test_rate: int = 55

    # Panelization.
    horizons_m: Tuple[int, ...] = (1, 2)
    # Segment mapping (all are positive-tail tasks by construction):
    # 0: VPD spike (kPa)
    # 1: Dryness spike (-log1p(PRECTOTCORR))
    # 2: Windy-dry-heat spike (VPD * WS2M)
    segments: Tuple[Tuple[int, str], ...] = ((0, "vpd_kpa"), (1, "dry_k"), (2, "wdh"))

    # Tail threshold per site, segment, horizon (train only).
    tail_quantile: float = 0.90
    min_train_months_per_site: int = 120

    # Deterministic sampling to keep files smaller.
    keep_percent_train: int = 70
    keep_percent_test: int = 85


def _md5_u64(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:15], 16)


def _hash_percent(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) % 100


def _event_era(year: int) -> int:
    if year <= 2007:
        return 0
    if year <= 2013:
        return 1
    if year <= 2018:
        return 2
    return 3


def _row_id(site_id: int, seg: int, horizon: int, year: int, month: int) -> int:
    s = f"nasa_dryheat::{site_id}::{seg}::{horizon}::{year:04d}{month:02d}"
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:15], 16)


def _nanquantile_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    x = x.astype(float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.array([-1.0, 1.0], dtype=float)
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.nanquantile(x, qs)
    edges = np.unique(edges.astype(float))
    if edges.size < 2:
        v = float(edges[0]) if edges.size else 0.0
        return np.array([v - 1.0, v + 1.0], dtype=float)
    return edges


def _bin_with_edges(series: pd.Series, edges: np.ndarray) -> pd.Series:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(arr.shape[0], -1, dtype=np.int16)
    mask = np.isfinite(arr)
    if mask.any():
        idx = np.digitize(arr[mask], edges, right=False) - 1
        idx = np.clip(idx, 0, max(0, edges.size - 2))
        out[mask] = idx.astype(np.int16)
    return pd.Series(out, index=series.index, dtype="Int16")


def _es_kpa(t_c: np.ndarray) -> np.ndarray:
    # Tetens formula, kPa
    return 0.6108 * np.exp((17.27 * t_c) / (t_c + 237.3))


def _vpd_kpa(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    rh = np.clip(rh, 0.0, 100.0)
    es = _es_kpa(t_c)
    ea = es * (rh / 100.0)
    return np.maximum(es - ea, 0.0)


def _read_power_cache_json(path: Path) -> pd.DataFrame:
    obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(obj, dict):
        return pd.DataFrame()
    props = obj.get("properties") or {}
    geom = obj.get("geometry") or {}
    param = props.get("parameter") if isinstance(props, dict) else None
    if not isinstance(param, dict) or not param:
        return pd.DataFrame()

    coords = geom.get("coordinates") if isinstance(geom, dict) else None
    if not isinstance(coords, list) or len(coords) < 2:
        lon = np.nan
        lat = np.nan
    else:
        lon = float(coords[0])
        lat = float(coords[1])

    # Keys like "YYYYMM"
    any_series = next(iter(param.values()))
    if not isinstance(any_series, dict) or not any_series:
        return pd.DataFrame()

    months = sorted(any_series.keys())
    out = pd.DataFrame({"yyyymm": months})
    for k, mapping in param.items():
        if not isinstance(mapping, dict):
            continue
        s = pd.Series(mapping)
        out[k] = pd.to_numeric(out["yyyymm"].map(s), errors="coerce")

    out["year"] = out["yyyymm"].str.slice(0, 4).astype(int)
    out["month"] = out["yyyymm"].str.slice(4, 6).astype(int)

    out["lat"] = lat
    out["lon"] = lon
    out[SITE_COLUMN] = out.apply(lambda r: _md5_u64(f"site:{r['lat']:.4f},{r['lon']:.4f}"), axis=1).astype("int64")
    return out


def main() -> None:
    cfg = Config()
    if not UPSTREAM_CACHE_DIR.exists():
        raise FileNotFoundError(f"Missing upstream cache dir: {UPSTREAM_CACHE_DIR}")

    files = sorted(UPSTREAM_CACHE_DIR.glob("*.json"))
    if not files:
        raise RuntimeError("No cached NASA POWER JSON files found.")

    frames = []
    for p in files:
        dfp = _read_power_cache_json(p)
        if not dfp.empty:
            frames.append(dfp)
    if not frames:
        raise RuntimeError("No usable data parsed from cached NASA POWER files.")

    df = pd.concat(frames, ignore_index=True)

    # Standardize missing (NASA POWER sometimes uses -999).
    for c in ["T2M", "RH2M", "WS2M", "PRECTOTCORR"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[df[c] <= -998, c] = np.nan

    df = df[(df["year"] >= cfg.start_year) & (df["year"] <= cfg.end_year)].copy()
    df = df.sort_values([SITE_COLUMN, "year", "month"]).reset_index(drop=True)

    df[ERA_COLUMN] = df["year"].map(_event_era).astype(int)
    df["season_bin"] = pd.cut(
        df["month"].astype(int),
        bins=[0, 3, 6, 9, 12],
        labels=["Q1", "Q2", "Q3", "Q4"],
        include_lowest=True,
    ).astype(str)

    # Coarsened spatial bins.
    df["lat_bin_10"] = np.floor((pd.to_numeric(df["lat"], errors="coerce") + 90.0) / 10.0).astype("Int64")
    df["lon_bin_20"] = np.floor((pd.to_numeric(df["lon"], errors="coerce") + 180.0) / 20.0).astype("Int64")
    df["spatial_bin"] = df["lat_bin_10"].astype(str) + "_" + df["lon_bin_20"].astype(str)

    # Derived dryness/heat proxies.
    t = df["T2M"].to_numpy(dtype=float)
    rh = df["RH2M"].to_numpy(dtype=float)
    ws = df["WS2M"].to_numpy(dtype=float)
    pr = df["PRECTOTCORR"].to_numpy(dtype=float)

    vpd = _vpd_kpa(t, rh)
    df["vpd_kpa"] = vpd
    df["dry_k"] = -np.log1p(np.clip(pr, 0.0, None))  # higher => drier
    df["wdh"] = df["vpd_kpa"] * df["WS2M"]  # windy dry-heat proxy

    g = df.groupby(SITE_COLUMN, sort=False)

    # Past-only lag/rolling features.
    base = ["T2M", "RH2M", "WS2M", "PRECTOTCORR", "vpd_kpa", "dry_k", "wdh"]
    for b in base:
        df[f"{b}_lag1"] = g[b].shift(1)
        df[f"{b}_lag3"] = g[b].shift(3)
        df[f"{b}_mean6"] = g[b].shift(1).rolling(6, min_periods=3).mean().reset_index(level=0, drop=True)
        df[f"{b}_std12"] = g[b].shift(1).rolling(12, min_periods=6).std().reset_index(level=0, drop=True)

    # Split mask (time-based + deterministic bridge).
    year = df["year"].astype(int)
    is_bridge = year.isin(cfg.bridge_years)
    key_pct = (df[SITE_COLUMN].astype(str) + "-" + df["month"].astype(str)).map(_hash_percent).astype(int)
    is_test = year >= cfg.test_min_year
    is_test |= is_bridge & (key_pct < cfg.bridge_test_rate)
    is_test &= year > cfg.train_max_year

    # Deterministic sampling.
    keep_key = df[SITE_COLUMN].astype(str) + "|" + df["year"].astype(int).astype(str) + "-" + df["month"].astype(int).astype(str)
    keep_pct = keep_key.map(_hash_percent).astype(int)
    keep = (~is_test & (keep_pct < cfg.keep_percent_train)) | (is_test & (keep_pct < cfg.keep_percent_test))
    df = df[keep].reset_index(drop=True)
    is_test = is_test[keep].reset_index(drop=True)
    if df.empty:
        raise RuntimeError("No rows after sampling.")

    # Panelize: segment × horizon, with future mean of the segment metric.
    panel_rows = []
    taus: Dict[str, Dict[str, float]] = {}

    for seg_id, metric in cfg.segments:
        for h in cfg.horizons_m:
            sub = df.copy()
            sub[SEGMENT_COLUMN] = int(seg_id)
            sub[HORIZON_COLUMN] = int(h)
            gs = sub.groupby(SITE_COLUMN, sort=False)
            # Future mean over next h months.
            fut_mean = gs[metric].apply(lambda s: s.shift(-1).rolling(int(h), min_periods=max(1, int(h))).mean()).reset_index(level=0, drop=True)
            sub["fut_mean_h"] = fut_mean
            sub = sub[np.isfinite(sub["fut_mean_h"].to_numpy(dtype=float))].copy()
            if sub.empty:
                continue

            train_sub = sub[~is_test.loc[sub.index]].copy()
            if train_sub.empty:
                continue

            global_tau = float(np.nanquantile(train_sub["fut_mean_h"].to_numpy(dtype=float), cfg.tail_quantile))
            thr_by_site: Dict[int, float] = {}
            counts = train_sub.groupby(SITE_COLUMN)["fut_mean_h"].count().to_dict()
            for sid, gg in train_sub.groupby(SITE_COLUMN):
                if int(counts.get(int(sid), 0)) >= cfg.min_train_months_per_site:
                    v = gg["fut_mean_h"].to_numpy(dtype=float)
                    v = v[np.isfinite(v)]
                    if v.size:
                        thr_by_site[int(sid)] = float(np.quantile(v, cfg.tail_quantile))

            sub["tau_site"] = sub[SITE_COLUMN].map(lambda x: float(thr_by_site.get(int(x), global_tau))).astype(float)
            sub[TARGET_COLUMN] = (sub["fut_mean_h"].to_numpy(dtype=float) >= sub["tau_site"].to_numpy(dtype=float)).astype(int)

            taus[f"seg{seg_id}_{metric}_h{h}"] = {"global_tau_p90": global_tau, "n_site_specific": int(len(thr_by_site))}
            panel_rows.append(sub)

    if not panel_rows:
        raise RuntimeError("No panel rows produced.")

    panel = pd.concat(panel_rows, axis=0, ignore_index=True)

    # Recompute is_test for the panel.
    p_year = panel["year"].astype(int)
    p_is_bridge = p_year.isin(cfg.bridge_years)
    p_key_pct = (panel[SITE_COLUMN].astype(str) + "-" + panel["month"].astype(str)).map(_hash_percent).astype(int)
    panel_is_test = p_year >= cfg.test_min_year
    panel_is_test |= p_is_bridge & (p_key_pct < cfg.bridge_test_rate)
    panel_is_test &= p_year > cfg.train_max_year

    train_panel = panel[~panel_is_test].copy()
    if train_panel.empty:
        raise RuntimeError("Empty panel train split.")

    # Slice: arid + windy (train-only thresholds).
    dry_vals = train_panel["dry_k_mean6"].to_numpy(dtype=float)
    dry_vals = dry_vals[np.isfinite(dry_vals)]
    dry_thr = float(np.quantile(dry_vals, 0.75)) if dry_vals.size else float("inf")

    ws_vals = train_panel["WS2M_mean6"].to_numpy(dtype=float)
    ws_vals = ws_vals[np.isfinite(ws_vals)]
    ws_thr = float(np.quantile(ws_vals, 0.75)) if ws_vals.size else float("inf")

    panel[SLICE_COLUMN] = (
        (panel["dry_k_mean6"].to_numpy(dtype=float) >= dry_thr)
        & (panel["WS2M_mean6"].to_numpy(dtype=float) >= ws_thr)
    ).astype(int)

    # Train-only bin edges.
    to_bin = [
        # raw
        "T2M",
        "RH2M",
        "WS2M",
        "PRECTOTCORR",
        "vpd_kpa",
        "dry_k",
        "wdh",
        # spatial coarse
        "lat_bin_10",
        "lon_bin_20",
    ]
    for b in base:
        to_bin += [f"{b}_lag1", f"{b}_lag3", f"{b}_mean6", f"{b}_std12"]
    to_bin = sorted(set(to_bin))

    edges: Dict[str, list] = {}
    for c in to_bin:
        e = _nanquantile_edges(train_panel[c].to_numpy(dtype=float), N_BINS)
        edges[c] = e.tolist()
        panel[f"{c}_bin"] = _bin_with_edges(panel[c], e)

    panel[MISSING_COLUMN] = panel[to_bin].isna().sum(axis=1).astype(int)

    # Stable row ids and permutation.
    panel[ID_COLUMN] = panel.apply(
        lambda r: _row_id(int(r[SITE_COLUMN]), int(r[SEGMENT_COLUMN]), int(r[HORIZON_COLUMN]), int(r["year"]), int(r["month"])),
        axis=1,
    ).astype("int64")

    perm_key = (
        panel[SITE_COLUMN].astype(str)
        + "|"
        + panel["year"].astype(int).astype(str)
        + "|"
        + panel["month"].astype(int).astype(str)
        + "|"
        + panel[SEGMENT_COLUMN].astype(str)
        + "|"
        + panel[HORIZON_COLUMN].astype(str)
    ).map(lambda s: int(hashlib.md5(("perm:" + s).encode("utf-8")).hexdigest()[:8], 16))
    order = np.argsort(perm_key.to_numpy(dtype=np.int64), kind="mergesort")
    panel = panel.iloc[order].reset_index(drop=True)
    panel_is_test = panel_is_test.iloc[order].reset_index(drop=True)

    out_cols = [
        ID_COLUMN,
        SITE_COLUMN,
        SEGMENT_COLUMN,
        HORIZON_COLUMN,
        ERA_COLUMN,
        "season_bin",
        "spatial_bin",
        SLICE_COLUMN,
        MISSING_COLUMN,
    ] + [f"{c}_bin" for c in to_bin]

    out = panel[out_cols + [TARGET_COLUMN]].copy()
    train_out = out[~panel_is_test].copy()
    test_out = out[panel_is_test].copy()
    if train_out.empty or test_out.empty:
        raise RuntimeError("Build produced empty train or test split.")
    if len(train_out) < MIN_TRAIN_ROWS:
        raise RuntimeError(f"Train set too small ({len(train_out)} rows). Need >= {MIN_TRAIN_ROWS}.")

    train_out.to_csv(COMP_DIR / "train.csv", index=False)
    test_out[out_cols].to_csv(COMP_DIR / "test.csv", index=False)
    test_out[[ID_COLUMN, TARGET_COLUMN, SLICE_COLUMN]].to_csv(COMP_DIR / "solution.csv", index=False)

    sample = pd.DataFrame({ID_COLUMN: test_out[ID_COLUMN].to_numpy(), PRED_COLUMN: 0.5})
    sample.to_csv(COMP_DIR / "sample_submission.csv", index=False)

    y = test_out[TARGET_COLUMN].astype(int).to_numpy()
    perf_p = np.where(y == 1, 0.999, 0.001)
    perfect = pd.DataFrame({ID_COLUMN: test_out[ID_COLUMN].to_numpy(), PRED_COLUMN: perf_p})
    perfect.to_csv(COMP_DIR / "perfect_submission.csv", index=False)

    meta = {
        "source_cache_dir": str(UPSTREAM_CACHE_DIR),
        "parameters": "T2M,RH2M,WS2M,PRECTOTCORR",
        "sites": int(panel[SITE_COLUMN].nunique()),
        "segments": [{"segment_id": sid, "metric": m} for sid, m in cfg.segments],
        "horizons_m": list(cfg.horizons_m),
        "tail_quantile": float(cfg.tail_quantile),
        "min_train_months_per_site": int(cfg.min_train_months_per_site),
        "thresholds_summary": taus,
        "slice_thresholds_train_only": {"dry_k_mean6_q75": dry_thr, "WS2M_mean6_q75": ws_thr},
        "split": {
            "train_max_year": int(cfg.train_max_year),
            "bridge_years": list(cfg.bridge_years),
            "test_min_year": int(cfg.test_min_year),
            "bridge_test_rate": int(cfg.bridge_test_rate),
            "keep_percent_train": int(cfg.keep_percent_train),
            "keep_percent_test": int(cfg.keep_percent_test),
        },
        "n_bins": int(N_BINS),
        "bin_edges": edges,
        "row_counts": {"train": int(len(train_out)), "test": int(len(test_out))},
        "positive_rate": {"train": float(train_out[TARGET_COLUMN].mean()), "test": float(test_out[TARGET_COLUMN].mean())},
    }
    (COMP_DIR / "build_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    print("Wrote competition files to", COMP_DIR)
    print("train rows:", int(len(train_out)), "test rows:", int(len(test_out)))
    print("train positive rate:", float(train_out[TARGET_COLUMN].mean()))
    print("test positive rate:", float(test_out[TARGET_COLUMN].mean()))


if __name__ == "__main__":
    main()

