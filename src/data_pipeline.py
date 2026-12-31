"""Public PhysioNet clinical dataset loaders, non-circular outcome mappings, and leak-free splits.

Reads strictly read-only from the shared local PhysioNet cache under
`icml2027/paper3_joao_lead_clinical_frontier/data/raw_cache/` and writes all processed outputs
and audits strictly inside `neurips2027/paper2_joao_lead_queueing_conformal_triage/`:
1. PhysioNet Challenge 2012 (12,000 ICU stays, 48h serial trajectories -> strictly post-48h
   mortality and Length_of_stay outcomes only, with zero severity-score circularity).
2. eICU Collaborative Research Database Demo v2.0.1 (2,500 ICU stays across 186 US hospitals ->
   first-6h vitals/labs & APACHE-IVa wrapper -> independent hospital/unit discharge endpoints).
3. PhysioNet Sepsis 2019 Prospective Admissions (22,245 stays, Unit 1 -> Unit 2 shift,
   non-septic through 6h -> causal 2 - 12h pre-onset trajectory predicting future post-6h Sepsis-3).
4. PTB-XL v1.0.3 Cardiologist-Validated 12-Lead ECGs (10,875 records, validated_by_human == True,
   official folds 1 - 8 train, 9 cal, 10 site <= 1 ID, 10 site >= 2 OOD; acute vs. healed MI).
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


PAPER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_ROOT.parents[1]
SHARED_RAW_CACHE = REPO_ROOT / "icml2027" / "paper3_joao_lead_clinical_frontier" / "data" / "raw_cache"


def require_cached_file(rel_path: str) -> Path:
    """Return read-only path inside SHARED_RAW_CACHE, failing fast if missing."""
    target = SHARED_RAW_CACHE / rel_path
    if not target.exists() or target.stat().st_size == 0:
        raise FileNotFoundError(
            f"Expected read-only cached PhysioNet file at {target}. "
            "Never modify or write to icml2027/paper3_joao_lead_clinical_frontier/."
        )
    return target


def _verify_disjoint_ids(splits: Dict[str, np.ndarray], label: str) -> int:
    """Return total pairwise ID intersection across splits (must equal 0)."""
    keys = list(splits.keys())
    overlap = 0
    for i in range(len(keys)):
        si = set(np.asarray(splits[keys[i]]).tolist())
        for j in range(i + 1, len(keys)):
            sj = set(np.asarray(splits[keys[j]]).tolist())
            overlap += len(si & sj)
    if overlap != 0:
        raise AssertionError(f"Data leakage detected in {label}: {overlap} overlapping IDs")
    return overlap


def _stratified_split_indices(y: np.ndarray, fracs: Sequence[float], seed: int) -> List[np.ndarray]:
    """Stratified integer index partition summing to 1.0."""
    rng = np.random.default_rng(seed)
    buckets: List[List[int]] = [[] for _ in fracs]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        perm = rng.permutation(idx)
        n = len(perm)
        start = 0
        for b_i, f in enumerate(fracs):
            if b_i == len(fracs) - 1:
                take = perm[start:]
            else:
                end = start + int(round(f * n))
                take = perm[start:end]
                start = end
            buckets[b_i].extend(take.tolist())
    return [np.array(sorted(b), dtype=np.int64) for b in buckets]


# ===========================================================================
# 1. PhysioNet Challenge 2012 ICU Trajectory -> Strictly Post-48h Outcomes
# ===========================================================================

C12_CHANNELS = [
    "ALP", "ALT", "AST", "Albumin", "BUN", "Bilirubin", "Cholesterol", "Creatinine",
    "DiasABP", "FiO2", "GCS", "Glucose", "HCO3", "HCT", "HR", "K", "Lactate",
    "MAP", "MechVent", "Mg", "NIDiasABP", "NIMAP", "NISysABP", "Na", "PaCO2",
    "PaO2", "Platelets", "RespRate", "SaO2", "SysABP", "Temp", "TroponinI",
    "TroponinT", "Urine", "WBC", "Weight", "pH",
]
C12_CH_TO_IDX = {name: i for i, name in enumerate(C12_CHANNELS)}
C12_LANDMARKS_H = (6.0, 12.0, 18.0, 24.0, 36.0, 48.0)
C12_OUTCOME_COLS = ["RecordID", "Length_of_stay", "Survival", "In-hospital_death"]


def _c12_post48h_outcome_tier(
    in_hosp_death: int,
    survival_days: float,
    los_days: float,
    imputed_missing_los: float = 10.0,
) -> int:
    """Strictly non-circular ISO-14971 endpoint from post-48h mortality and Length_of_stay only.

    - S5: In-hospital_death == 1 or 0 <= Survival <= 30 days.
    - S4: Survival with Length_of_stay >= 14 days.
    - S3: Survival with Length_of_stay in [8, 13] days (also missing LOS sentinel < 0 imputed via train median).
    - S2: Survival with Length_of_stay in [4, 7] days.
    - S1: Survival with Length_of_stay <= 3 days.
    """
    if int(in_hosp_death) == 1 or (0.0 <= float(survival_days) <= 30.0):
        return 5
    eff_los = float(imputed_missing_los) if float(los_days) < 0.0 else float(los_days)
    if eff_los >= 14.0:
        return 4
    if eff_los >= 8.0:
        return 3
    if eff_los >= 4.0:
        return 2
    return 1


def _parse_c12_record(
    raw_bytes: bytes,
) -> Tuple[int, float, float, float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse one Challenge 2012 patient CSV into 6 causal landmark bin summaries (6, 37)."""
    n_t = len(C12_LANDMARKS_H)
    n_ch = len(C12_CHANNELS)
    sums = np.zeros((n_t, n_ch), dtype=np.float64)
    cnts = np.zeros((n_t, n_ch), dtype=np.int32)
    mins = np.full((n_t, n_ch), np.inf, dtype=np.float32)
    maxs = np.full((n_t, n_ch), -np.inf, dtype=np.float32)
    lasts = np.full((n_t, n_ch), np.nan, dtype=np.float32)
    last_hr = np.full((n_t, n_ch), -1.0, dtype=np.float32)
    rec_id = -1
    age = 64.0
    gender = np.nan
    height = np.nan
    icu_type = 3

    lines = raw_bytes.decode("utf-8", errors="ignore").splitlines()
    for ln in lines[1:]:
        parts = ln.split(",")
        if len(parts) < 3:
            continue
        t_str, param, val_s = parts[0].strip(), parts[1].strip(), parts[2].strip()
        try:
            val = float(val_s)
        except ValueError:
            continue
        if param == "RecordID":
            if val >= 0:
                rec_id = int(val)
            continue
        if param == "Age":
            if val > 0:
                age = float(val)
            continue
        if param == "Gender":
            if val in (0.0, 1.0):
                gender = float(val)
            continue
        if param == "Height":
            if 100.0 <= val <= 230.0:
                height = float(val)
            continue
        if param == "ICUType":
            if int(val) in (1, 2, 3, 4):
                icu_type = int(val)
            continue
        if param == "TropI":
            param = "TroponinI"
        elif param == "TropT":
            param = "TroponinT"
        if param not in C12_CH_TO_IDX:
            continue
        if val < 0.0:
            continue
        try:
            hh, mm = t_str.split(":")
            hr = float(hh) + float(mm) / 60.0
        except Exception:
            continue
        b_idx = n_t - 1
        for k, lim in enumerate(C12_LANDMARKS_H):
            if hr <= lim + 1e-6:
                b_idx = k
                break
        c_idx = C12_CH_TO_IDX[param]
        sums[b_idx, c_idx] += val
        cnts[b_idx, c_idx] += 1
        if val < mins[b_idx, c_idx]:
            mins[b_idx, c_idx] = float(val)
        if val > maxs[b_idx, c_idx]:
            maxs[b_idx, c_idx] = float(val)
        if hr >= last_hr[b_idx, c_idx] - 1e-6:
            last_hr[b_idx, c_idx] = float(hr)
            lasts[b_idx, c_idx] = float(val)

    mins = np.where(cnts > 0, mins, np.nan).astype(np.float32)
    maxs = np.where(cnts > 0, maxs, np.nan).astype(np.float32)
    return rec_id, age, gender, height, icu_type, sums.astype(np.float32), cnts, mins, maxs, lasts


def _build_c12_causal_features(
    sums_s: np.ndarray,
    cnts_s: np.ndarray,
    mins_s: np.ndarray,
    maxs_s: np.ndarray,
    lasts_s: np.ndarray,
    ages_s: np.ndarray,
    genders_s: np.ndarray,
    heights_s: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    height_mean: float,
    height_std: float,
) -> Dict[str, np.ndarray]:
    """Build strictly causal multi-scale tensors (x_seq_gru, x_tab_seq, x_val, x_age, meas_mask) for C12."""
    n_s, n_t, n_ch = sums_s.shape
    dt_steps = np.array([6.0, 6.0, 6.0, 6.0, 12.0, 12.0], dtype=np.float32)
    lm_frac = np.array(C12_LANDMARKS_H, dtype=np.float32) / 48.0

    hr_i = C12_CH_TO_IDX["HR"]
    sys_i = C12_CH_TO_IDX["SysABP"]
    nisys_i = C12_CH_TO_IDX["NISysABP"]
    urine_i = C12_CH_TO_IDX["Urine"]

    raw_last = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_min = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_max = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_mean = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_delta = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    log_cum_cnt = np.zeros((n_s, n_t, n_ch), dtype=np.float32)
    x_age = np.full((n_s, n_t, n_ch), 48.0, dtype=np.float32)
    meas_mask = (cnts_s > 0).astype(np.float32)
    ever_obs = np.zeros((n_s, n_t, n_ch), dtype=np.float32)

    cur_last = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cur_first = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cur_min = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cur_max = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cum_sums = np.zeros((n_s, n_ch), dtype=np.float64)
    cum_cnts = np.zeros((n_s, n_ch), dtype=np.int32)
    cur_age = np.full((n_s, n_ch), 48.0, dtype=np.float32)

    summary_raw = np.full((n_s, n_t, 9), np.nan, dtype=np.float32)
    summary_gru = np.zeros((n_s, n_t, 11), dtype=np.float32)

    g_known = np.isfinite(genders_s).astype(np.float32)
    g_fill = np.where(np.isfinite(genders_s), genders_s, 0.5).astype(np.float32)
    h_known = np.isfinite(heights_s).astype(np.float32)
    h_norm = np.where(np.isfinite(heights_s), (heights_s - height_mean) / height_std, 0.0).astype(np.float32)
    age_norm = (ages_s / 100.0).astype(np.float32)

    for t in range(n_t):
        cur_age = np.minimum(cur_age + dt_steps[t], 48.0)
        obs = cnts_s[:, t, :] > 0
        first_new = obs & np.isnan(cur_first)
        cur_first = np.where(first_new, lasts_s[:, t, :], cur_first)
        cur_last = np.where(obs, lasts_s[:, t, :], cur_last)

        cur_min = np.where(
            obs,
            np.where(np.isnan(cur_min), mins_s[:, t, :], np.minimum(cur_min, mins_s[:, t, :])),
            cur_min,
        )
        cur_max = np.where(
            obs,
            np.where(np.isnan(cur_max), maxs_s[:, t, :], np.maximum(cur_max, maxs_s[:, t, :])),
            cur_max,
        )
        cum_sums += sums_s[:, t, :]
        cum_cnts += cnts_s[:, t, :]
        cur_age = np.where(obs, 0.0, cur_age)

        has_any = cum_cnts > 0
        c_mean = np.where(has_any, cum_sums / np.maximum(cum_cnts, 1), np.nan).astype(np.float32)
        c_delta = np.where(has_any, cur_last - cur_first, np.nan).astype(np.float32)

        raw_last[:, t, :] = cur_last
        raw_min[:, t, :] = cur_min
        raw_max[:, t, :] = cur_max
        raw_mean[:, t, :] = c_mean
        raw_delta[:, t, :] = c_delta
        log_cum_cnt[:, t, :] = np.log1p(cum_cnts.astype(np.float32))
        x_age[:, t, :] = cur_age
        ever_obs[:, t, :] = has_any.astype(np.float32)

        obs_breadth = np.mean(has_any, axis=-1).astype(np.float32)
        log_tot_meas = np.log1p(np.sum(cum_cnts, axis=-1).astype(np.float32))
        log_cum_urine = np.log1p(np.maximum(cum_sums[:, urine_i], 0.0)).astype(np.float32)
        sbp = np.where(np.isfinite(cur_last[:, sys_i]) & (cur_last[:, sys_i] > 20.0), cur_last[:, sys_i], cur_last[:, nisys_i])
        valid_si = np.isfinite(cur_last[:, hr_i]) & np.isfinite(sbp) & (sbp > 20.0)
        shock_idx = np.where(valid_si, cur_last[:, hr_i] / np.maximum(sbp, 20.0), np.nan).astype(np.float32)
        inv_line = has_any[:, sys_i].astype(np.float32)

        summary_raw[:, t, 0] = lm_frac[t]
        summary_raw[:, t, 1] = obs_breadth
        summary_raw[:, t, 2] = log_tot_meas
        summary_raw[:, t, 3] = log_cum_urine
        summary_raw[:, t, 4] = shock_idx
        summary_raw[:, t, 5] = inv_line
        summary_raw[:, t, 6] = ages_s
        summary_raw[:, t, 7] = genders_s
        summary_raw[:, t, 8] = heights_s

        summary_gru[:, t, 0] = lm_frac[t]
        summary_gru[:, t, 1] = obs_breadth
        summary_gru[:, t, 2] = log_tot_meas / 6.0
        summary_gru[:, t, 3] = log_cum_urine / 10.0
        summary_gru[:, t, 4] = np.where(valid_si, np.clip((shock_idx - 0.75) / 0.35, -4.0, 6.0), 0.0)
        summary_gru[:, t, 5] = inv_line
        summary_gru[:, t, 6] = age_norm
        summary_gru[:, t, 7] = g_fill
        summary_gru[:, t, 8] = g_known
        summary_gru[:, t, 9] = h_norm
        summary_gru[:, t, 10] = h_known

    m3 = means[None, None, :]
    s3 = stds[None, None, :]
    x_val = np.where(np.isfinite(raw_last), np.clip((raw_last - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_min_n = np.where(np.isfinite(raw_min), np.clip((raw_min - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_max_n = np.where(np.isfinite(raw_max), np.clip((raw_max - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_mean_n = np.where(np.isfinite(raw_mean), np.clip((raw_mean - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_delta_n = np.where(np.isfinite(raw_delta), np.clip(raw_delta / s3, -8.0, 8.0), 0.0).astype(np.float32)

    x_seq_gru = np.concatenate(
        [
            x_val,
            x_min_n,
            x_max_n,
            x_mean_n,
            x_delta_n,
            meas_mask,
            ever_obs,
            x_age / 48.0,
            log_cum_cnt / 4.0,
            summary_gru,
        ],
        axis=-1,
    ).astype(np.float32)

    x_tab_seq = np.concatenate(
        [
            raw_last,
            raw_min,
            raw_max,
            raw_mean,
            raw_delta,
            log_cum_cnt,
            x_age,
            meas_mask,
            summary_raw,
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "x_val": x_val,
        "x_age": x_age,
        "meas_mask": meas_mask,
        "x_seq_gru": x_seq_gru,
        "x_tab_seq": x_tab_seq,
    }


def load_challenge2012(cfg: dict, seed: int = 2027) -> Tuple[Dict[str, dict], dict]:
    """Load all 12,000 ICU stays from Challenge 2012 with strictly non-circular post-48h outcomes."""
    out_dfs = []
    parsed: Dict[int, Tuple[float, float, float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for subset in ("a", "b", "c"):
        oc_path = require_cached_file(f"challenge2012/Outcomes-{subset}.txt")
        tar_path = require_cached_file(f"challenge2012/set-{subset}.tar.gz")
        df_oc = pd.read_csv(oc_path, usecols=C12_OUTCOME_COLS)
        out_dfs.append(df_oc)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".txt"):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                rid, age, gender, height, icu, sums, cnts, mins, maxs, lasts = _parse_c12_record(f.read())
                if rid < 0:
                    try:
                        rid = int(Path(member.name).stem)
                    except ValueError:
                        continue
                parsed[rid] = (age, gender, height, icu, sums, cnts, mins, maxs, lasts)

    outcomes = pd.concat(out_dfs, ignore_index=True)

    rec_ids, ages, genders, heights, icu_types = [], [], [], [], []
    raw_sums, raw_cnts, raw_mins, raw_maxs, raw_lasts = [], [], [], [], []
    deaths, survs, losses = [], [], []
    for _, r in outcomes.iterrows():
        rid = int(r["RecordID"])
        if rid not in parsed:
            continue
        age, gender, height, icu, sums, cnts, mins, maxs, lasts = parsed[rid]
        rec_ids.append(rid)
        ages.append(age)
        genders.append(gender)
        heights.append(height)
        icu_types.append(icu)
        raw_sums.append(sums)
        raw_cnts.append(cnts)
        raw_mins.append(mins)
        raw_maxs.append(maxs)
        raw_lasts.append(lasts)
        deaths.append(int(r["In-hospital_death"]))
        survs.append(float(r["Survival"]))
        losses.append(float(r["Length_of_stay"]))

    rec_ids_arr = np.array(rec_ids, dtype=np.int64)
    ages_arr = np.array(ages, dtype=np.float32)
    genders_arr = np.array(genders, dtype=np.float32)
    heights_arr = np.array(heights, dtype=np.float32)
    icu_arr = np.array(icu_types, dtype=np.int64)
    sums_arr = np.stack(raw_sums, axis=0)
    cnts_arr = np.stack(raw_cnts, axis=0)
    mins_arr = np.stack(raw_mins, axis=0)
    maxs_arr = np.stack(raw_maxs, axis=0)
    lasts_arr = np.stack(raw_lasts, axis=0)
    deaths_arr = np.array(deaths, dtype=np.int64)
    survs_arr = np.array(survs, dtype=np.float64)
    los_arr = np.array(losses, dtype=np.float64)

    # Preliminary stratification label before computing train-only missing-LOS median
    prelim_y = np.array(
        [_c12_post48h_outcome_tier(d, s, l, imputed_missing_los=10.0) for d, s, l in zip(deaths_arr, survs_arr, los_arr)],
        dtype=np.int64,
    )

    med_idx = np.where(np.isin(icu_arr, [1, 3]))[0]
    surg_idx = np.where(np.isin(icu_arr, [2, 4]))[0]
    tr_rel, cal_rel, id_rel = _stratified_split_indices(prelim_y[med_idx], (0.60, 0.20, 0.20), seed=seed)
    idx_map = {
        "train": med_idx[tr_rel],
        "cal": med_idx[cal_rel],
        "test_id": med_idx[id_rel],
        "test_ood": surg_idx,
    }
    _verify_disjoint_ids({k: rec_ids_arr[v] for k, v in idx_map.items()}, "challenge2012")

    # Impute sentinel Length_of_stay < 0 on non-death stays using strictly Train survivor median LOS
    tr_idx = idx_map["train"]
    tr_surv_mask = (deaths_arr[tr_idx] == 0) & ~((survs_arr[tr_idx] >= 0.0) & (survs_arr[tr_idx] <= 30.0)) & (los_arr[tr_idx] > 0.0)
    train_surv_los_median = float(np.median(los_arr[tr_idx][tr_surv_mask]))

    y_arr = np.array(
        [
            _c12_post48h_outcome_tier(d, s, l, imputed_missing_los=train_surv_los_median)
            for d, s, l in zip(deaths_arr, survs_arr, los_arr)
        ],
        dtype=np.int64,
    )

    # Fit channel means/stds and height normalization strictly on Train observed entries
    tr_bin_means = np.where(cnts_arr[tr_idx] > 0, sums_arr[tr_idx] / np.maximum(cnts_arr[tr_idx], 1), np.nan)
    tr_vals = tr_bin_means.reshape(-1, len(C12_CHANNELS))
    means = np.nanmean(tr_vals, axis=0)
    stds = np.nanstd(tr_vals, axis=0)
    means = np.where(np.isfinite(means), means, 0.0).astype(np.float32)
    stds = np.where(np.isfinite(stds) & (stds > 1e-4), stds, 1.0).astype(np.float32)

    tr_h = heights_arr[tr_idx]
    height_mean = float(np.nanmean(tr_h)) if np.any(np.isfinite(tr_h)) else 170.0
    height_std = float(np.nanstd(tr_h)) if np.any(np.isfinite(tr_h)) else 10.0
    if not np.isfinite(height_std) or height_std < 1e-3:
        height_std = 10.0

    splits_out: Dict[str, dict] = {}
    for sname, idxs in idx_map.items():
        feat_dict = _build_c12_causal_features(
            sums_arr[idxs],
            cnts_arr[idxs],
            mins_arr[idxs],
            maxs_arr[idxs],
            lasts_arr[idxs],
            ages_arr[idxs],
            genders_arr[idxs],
            heights_arr[idxs],
            means=means,
            stds=stds,
            height_mean=height_mean,
            height_std=height_std,
        )
        splits_out[sname] = {
            **feat_dict,
            "y_tier": y_arr[idxs],
            "pat_age": ages_arr[idxs],
            "record_id": rec_ids_arr[idxs],
            "icu_type": icu_arr[idxs],
            "landmarks_h": np.array(C12_LANDMARKS_H, dtype=np.float32),
        }

    n_missing_los_total = int(np.sum(los_arr < 0.0))
    n_missing_los_surv = int(np.sum((los_arr < 0.0) & (deaths_arr == 0) & ~((survs_arr >= 0.0) & (survs_arr <= 30.0))))
    audit = {
        "source": "physionet.org/files/challenge-2012/1.0.0/",
        "outcome_columns_used": list(C12_OUTCOME_COLS),
        "strictly_post48h_no_icu_score_circularity": True,
        "n_dynamic_channels": len(C12_CHANNELS),
        "train_survivor_los_median_imputed_days": round(train_surv_los_median, 2),
        "missing_los_sentinel_total": n_missing_los_total,
        "missing_los_sentinel_survivors_imputed": n_missing_los_surv,
        "n_total_stays": int(len(y_arr)),
        "leakage_id_overlap": 0,
        "id_domain": "Medical & Coronary ICUs (ICUType in {1: CCU, 3: MICU})",
        "ood_domain": "Cardiac & General Surgical ICUs (ICUType in {2: CSRU, 4: SICU})",
        "landmarks_hours": list(C12_LANDMARKS_H),
        "split_sizes": {k: int(len(v["y_tier"])) for k, v in splits_out.items()},
        "tier_counts": {k: {int(t): int(np.sum(v["y_tier"] == t)) for t in range(1, 6)} for k, v in splits_out.items()},
    }
    return splits_out, audit


# ===========================================================================
# 2. eICU Collaborative Research Database Demo v2.0.1 (186 Hospitals + APACHE-IVa)
# ===========================================================================

EICU_LABS = [
    "lactate", "creatinine", "BUN", "platelets x 1000", "WBC x 1000",
    "total bilirubin", "pH", "Hgb", "Hct", "sodium", "potassium",
    "bicarbonate", "glucose", "calcium", "chloride", "bedside glucose",
]
EICU_VITALS = ["heartrate", "respiration", "sao2", "temperature", "systemicsystolic", "systemicdiastolic", "systemicmean"]


def _parse_eicu_age(val) -> float:
    if pd.isna(val):
        return 64.0
    s = str(val).strip()
    if s.startswith(">"):
        return 91.5
    try:
        return float(s)
    except ValueError:
        return 64.0


def _eicu_outcome_tier(row: pd.Series, horizon_min: float = 360.0) -> int:
    """Strictly post-horizon discharge mortality and remaining ICU/hospital length of stay."""
    h_exp = str(row.get("hospitaldischargestatus", "")).strip() == "Expired"
    u_exp = str(row.get("unitdischargestatus", "")).strip() == "Expired"
    if h_exp or u_exp:
        return 5
    unit_min = pd.to_numeric(row.get("unitdischargeoffset", np.nan), errors="coerce")
    hosp_min = pd.to_numeric(row.get("hospitaldischargeoffset", np.nan), errors="coerce")
    rem_icu_h = (float(unit_min) - float(horizon_min)) / 60.0 if pd.notna(unit_min) else 48.0
    rem_hosp_d = (float(hosp_min) - float(horizon_min)) / 1440.0 if pd.notna(hosp_min) else rem_icu_h / 24.0
    if rem_icu_h >= 144.0 or rem_hosp_d >= 14.0:
        return 4
    if rem_icu_h >= 66.0 or rem_hosp_d >= 7.0:
        return 3
    if rem_icu_h >= 24.0:
        return 2
    return 1


def load_eicu_demo(cfg: dict, seed: int = 2027) -> Tuple[Dict[str, dict], dict]:
    """Load eICU CRD Demo v2.0.1 across 186 hospitals (strictly active >6h & >24h APACHE-IVa)."""
    pat_p = require_cached_file("eicu_demo/patient.csv.gz")
    ap_p = require_cached_file("eicu_demo/apachePatientResult.csv.gz")
    lab_p = require_cached_file("eicu_demo/lab.csv.gz")
    vp_p = require_cached_file("eicu_demo/vitalPeriodic.csv.gz")
    va_p = require_cached_file("eicu_demo/vitalAperiodic.csv.gz")

    pat = pd.read_csv(pat_p)
    ap = pd.read_csv(ap_p)
    ap = ap.sort_values(["patientunitstayid", "apacheversion"], ascending=[True, False]).drop_duplicates("patientunitstayid")
    ap_cols = [
        "patientunitstayid", "acutephysiologyscore", "apachescore",
        "predictedhospitalmortality",
    ]
    df = pat.merge(ap[ap_cols], on="patientunitstayid", how="left")
    df["unitdischargeoffset_num"] = pd.to_numeric(df["unitdischargeoffset"], errors="coerce")
    df = df[df["unitdischargeoffset_num"] > 360.0].copy().reset_index(drop=True)
    df["iso_tier"] = df.apply(lambda r: _eicu_outcome_tier(r, horizon_min=360.0), axis=1)
    df["iso_tier_24h"] = df.apply(lambda r: _eicu_outcome_tier(r, horizon_min=1440.0), axis=1)

    stay_ids = df["patientunitstayid"].to_numpy(dtype=np.int64)
    stay_to_pos = {int(sid): i for i, sid in enumerate(stay_ids)}
    n_stays = len(df)

    # First-6h Labs (labresultoffset <= 360 min strictly causal)
    lab = pd.read_csv(lab_p, usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"])
    lab = lab[(lab["labresultoffset"] >= -360) & (lab["labresultoffset"] <= 360) & lab["labname"].isin(EICU_LABS)].copy()
    lab = lab.sort_values(["patientunitstayid", "labresultoffset"])
    lab_agg = lab.groupby(["patientunitstayid", "labname"])["labresult"].agg(["mean", "last"]).reset_index()

    n_labs = len(EICU_LABS)
    lab_feats = np.full((n_stays, n_labs * 3), np.nan, dtype=np.float32)
    lab_idx = {nm: k for k, nm in enumerate(EICU_LABS)}
    for r in lab_agg.itertuples(index=False):
        pos = stay_to_pos.get(int(r.patientunitstayid))
        k = lab_idx.get(str(r.labname))
        if pos is None or k is None:
            continue
        lab_feats[pos, k] = float(r.mean)
        lab_feats[pos, n_labs + k] = float(r.last)
        lab_feats[pos, 2 * n_labs + k] = 1.0
    lab_feats[:, 2 * n_labs :] = np.nan_to_num(lab_feats[:, 2 * n_labs :], nan=0.0)

    # First-6h Periodic Vitals (observationoffset <= 360 min strictly causal)
    vp = pd.read_csv(vp_p, usecols=["patientunitstayid", "observationoffset"] + EICU_VITALS)
    vp = vp[(vp["observationoffset"] >= -60) & (vp["observationoffset"] <= 360)]
    vp_agg = vp.groupby("patientunitstayid")[EICU_VITALS].agg(["mean", "min", "max"])
    vp_flat = np.full((n_stays, len(EICU_VITALS) * 3), np.nan, dtype=np.float32)
    for sid, row in vp_agg.iterrows():
        pos = stay_to_pos.get(int(sid))
        if pos is None:
            continue
        col_i = 0
        for vname in EICU_VITALS:
            for st in ("mean", "min", "max"):
                vp_flat[pos, col_i] = float(row[(vname, st)])
                col_i += 1

    va = pd.read_csv(va_p, usecols=["patientunitstayid", "observationoffset", "noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"])
    va = va[(va["observationoffset"] >= -60) & (va["observationoffset"] <= 360)]
    va_agg = va.groupby("patientunitstayid")[["noninvasivesystolic", "noninvasivediastolic", "noninvasivemean"]].mean()
    nibp = np.full((n_stays, 3), np.nan, dtype=np.float32)
    for sid, row in va_agg.iterrows():
        pos = stay_to_pos.get(int(sid))
        if pos is not None:
            nibp[pos] = row.to_numpy(dtype=np.float32)

    age_vec = df["age"].map(_parse_eicu_age).to_numpy(dtype=np.float32)[:, None]
    sex_vec = (df["gender"].astype(str) == "Male").to_numpy(dtype=np.float32)[:, None]
    wt_vec = pd.to_numeric(df["admissionweight"], errors="coerce").to_numpy(dtype=np.float32)[:, None]
    ht_vec = pd.to_numeric(df["admissionheight"], errors="coerce").to_numpy(dtype=np.float32)[:, None]

    raw_x = np.concatenate([age_vec, sex_vec, wt_vec, ht_vec, nibp, vp_flat, lab_feats], axis=1).astype(np.float32)
    y_arr = df["iso_tier"].to_numpy(dtype=np.int64)
    y_arr_24h = df["iso_tier_24h"].to_numpy(dtype=np.int64)
    unit_disch_min = df["unitdischargeoffset_num"].to_numpy(dtype=np.float64)
    hosp_ids = df["hospitalid"].fillna(-1).to_numpy(dtype=np.int64)
    uniq_pids = df["uniquepid"].astype(str).to_numpy()
    apache_mort = pd.to_numeric(df["predictedhospitalmortality"], errors="coerce").fillna(-1.0).to_numpy(dtype=np.float32)
    apache_score = pd.to_numeric(df["apachescore"], errors="coerce").fillna(-1.0).to_numpy(dtype=np.float32)
    aps_score = pd.to_numeric(df["acutephysiologyscore"], errors="coerce").fillna(-1.0).to_numpy(dtype=np.float32)

    hosp_stats = df.groupby("hospitalid").agg(n=("patientunitstayid", "size"), s5=("iso_tier", lambda s: int(np.sum(s == 5)))).reset_index()
    hosp_stats = hosp_stats.sort_values(["n", "hospitalid"], ascending=[False, True]).reset_index(drop=True)
    tr_h, cal_h, id_h, ood_h = set(), set(), set(), set()
    for rank_i, r in enumerate(hosp_stats.itertuples(index=False)):
        hid = int(r.hospitalid)
        mod = rank_i % 8
        if mod in (0, 1, 2, 3):
            tr_h.add(hid)
        elif mod in (4, 5):
            cal_h.add(hid)
        elif mod == 6:
            id_h.add(hid)
        else:
            ood_h.add(hid)

    tr_pids = set(uniq_pids[np.isin(hosp_ids, list(tr_h))])
    cal_pids = set(uniq_pids[np.isin(hosp_ids, list(cal_h))]) - tr_pids
    id_pids = set(uniq_pids[np.isin(hosp_ids, list(id_h))]) - tr_pids - cal_pids
    ood_pids = set(uniq_pids[np.isin(hosp_ids, list(ood_h))]) - tr_pids - cal_pids - id_pids

    idx_map: Dict[str, np.ndarray] = {
        "train": np.where(np.isin(hosp_ids, list(tr_h)) & np.isin(uniq_pids, list(tr_pids)))[0],
        "cal": np.where(np.isin(hosp_ids, list(cal_h)) & np.isin(uniq_pids, list(cal_pids)))[0],
        "test_id": np.where(np.isin(hosp_ids, list(id_h)) & np.isin(uniq_pids, list(id_pids)))[0],
        "test_ood": np.where(np.isin(hosp_ids, list(ood_h)) & np.isin(uniq_pids, list(ood_pids)))[0],
    }
    _verify_disjoint_ids({k: stay_ids[v] for k, v in idx_map.items()}, "eicu_stay_ids")
    _verify_disjoint_ids({k: uniq_pids[v] for k, v in idx_map.items()}, "eicu_unique_pids")
    _verify_disjoint_ids({k: hosp_ids[v] for k, v in idx_map.items()}, "eicu_hospitals")

    tr_med = np.nanmedian(raw_x[idx_map["train"]], axis=0)
    tr_med = np.where(np.isfinite(tr_med), tr_med, 0.0).astype(np.float32)

    splits_out: Dict[str, dict] = {}
    for sname, idxs in idx_map.items():
        x_imp = np.where(np.isnan(raw_x[idxs]), tr_med[None, :], raw_x[idxs]).astype(np.float32)
        ap_feats = np.stack([apache_mort[idxs], aps_score[idxs], apache_score[idxs]], axis=1).astype(np.float32)
        ap_valid = (apache_mort[idxs] >= 0.0) & (unit_disch_min[idxs] > 1440.0)
        splits_out[sname] = {
            "x_raw": raw_x[idxs],
            "x_imp": x_imp,
            "y_tier": y_arr[idxs],
            "y_tier_24h": y_arr_24h[idxs],
            "hospital_id": hosp_ids[idxs],
            "stay_id": stay_ids[idxs],
            "apache_feats": ap_feats,
            "apache_mort_prob": apache_mort[idxs],
            "apache_valid": ap_valid,
        }

    audit = {
        "source": "physionet.org/files/eicu-crd-demo/2.0.1/",
        "filtered_active_past_6h": True,
        "apache_filtered_active_past_24h": True,
        "total_stays_parsed": int(sum(len(v["y_tier"]) for v in splits_out.values())),
        "total_hospitals": int(len(hosp_stats)),
        "apache_valid_counts": {k: int(np.sum(v["apache_valid"])) for k, v in splits_out.items()},
        "leakage_hospital_and_patient_overlap": 0,
        "split_sizes": {k: int(len(v["y_tier"])) for k, v in splits_out.items()},
        "tier_counts": {k: {int(t): int(np.sum(v["y_tier"] == t)) for t in range(1, 6)} for k, v in splits_out.items()},
    }
    return splits_out, audit


# ===========================================================================
# 3. PhysioNet Sepsis 2019 Prospective Non-Septic Admissions (Unit 1 -> Unit 2)
# ===========================================================================

SEPSIS_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
SEPSIS_ABG = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "Lactate"]
SEPSIS_BMP = ["BUN", "Creatinine", "Glucose", "Calcium", "Chloride", "Magnesium", "Phosphate", "Potassium"]
SEPSIS_CBC_HEP = ["AST", "Alkalinephos", "Bilirubin_direct", "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
SEPSIS_ALL_MEAS = SEPSIS_VITALS + SEPSIS_ABG + SEPSIS_BMP + SEPSIS_CBC_HEP
SEPSIS_LANDMARKS_H = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)


def _build_sepsis_causal_features(
    raw_bins: np.ndarray,
    ages: np.ndarray,
    genders: np.ndarray,
    hosp_adm: np.ndarray,
    feat_means: np.ndarray,
    feat_stds: np.ndarray,
    hosp_log_mean: float,
    hosp_log_std: float,
) -> Dict[str, np.ndarray]:
    """Build strictly causal 1 - 6h multi-scale tensors (x_seq_gru, x_tab_seq, x_val, x_age, meas_mask)."""
    n_s, n_t, n_ch = raw_bins.shape
    lm_frac = np.array(SEPSIS_LANDMARKS_H, dtype=np.float32) / 6.0

    hr_i = SEPSIS_ALL_MEAS.index("HR")
    sbp_i = SEPSIS_ALL_MEAS.index("SBP")
    dbp_i = SEPSIS_ALL_MEAS.index("DBP")
    n_vit = len(SEPSIS_VITALS)
    n_abg = len(SEPSIS_ABG)

    raw_last = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_min = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_max = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_mean = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    raw_delta = np.full((n_s, n_t, n_ch), np.nan, dtype=np.float32)
    log_cum_cnt = np.zeros((n_s, n_t, n_ch), dtype=np.float32)
    x_age = np.full((n_s, n_t, n_ch), 48.0, dtype=np.float32)
    meas_mask = np.isfinite(raw_bins).astype(np.float32)
    ever_obs = np.zeros((n_s, n_t, n_ch), dtype=np.float32)

    cur_last = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cur_first = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cur_min = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cur_max = np.full((n_s, n_ch), np.nan, dtype=np.float32)
    cum_sums = np.zeros((n_s, n_ch), dtype=np.float64)
    cum_cnts = np.zeros((n_s, n_ch), dtype=np.int32)
    cur_age = np.full((n_s, n_ch), 48.0, dtype=np.float32)

    pre_hosp_h = np.where(np.isfinite(hosp_adm), np.clip(-hosp_adm, 0.0, 2000.0), np.nan).astype(np.float32)
    pre_hosp_log = np.where(np.isfinite(pre_hosp_h), np.log1p(pre_hosp_h), np.nan).astype(np.float32)
    hosp_known = np.isfinite(pre_hosp_log).astype(np.float32)
    hosp_log_norm = np.where(np.isfinite(pre_hosp_log), (pre_hosp_log - hosp_log_mean) / hosp_log_std, 0.0).astype(np.float32)
    g_known = np.isfinite(genders).astype(np.float32)
    g_fill = np.where(np.isfinite(genders), genders, 0.5).astype(np.float32)
    age_norm = (ages / 100.0).astype(np.float32)

    summary_raw = np.full((n_s, n_t, 10), np.nan, dtype=np.float32)
    summary_gru = np.zeros((n_s, n_t, 12), dtype=np.float32)

    for t in range(n_t):
        cur_age = np.minimum(cur_age + 1.0, 48.0)
        b_t = raw_bins[:, t, :]
        obs = np.isfinite(b_t)
        first_new = obs & np.isnan(cur_first)
        cur_first = np.where(first_new, b_t, cur_first)
        cur_last = np.where(obs, b_t, cur_last)
        cur_min = np.where(obs, np.where(np.isnan(cur_min), b_t, np.minimum(cur_min, b_t)), cur_min)
        cur_max = np.where(obs, np.where(np.isnan(cur_max), b_t, np.maximum(cur_max, b_t)), cur_max)
        cum_sums += np.where(obs, b_t, 0.0)
        cum_cnts += obs.astype(np.int32)
        cur_age = np.where(obs, 0.0, cur_age)

        has_any = cum_cnts > 0
        c_mean = np.where(has_any, cum_sums / np.maximum(cum_cnts, 1), np.nan).astype(np.float32)
        c_delta = np.where(has_any, cur_last - cur_first, np.nan).astype(np.float32)

        raw_last[:, t, :] = cur_last
        raw_min[:, t, :] = cur_min
        raw_max[:, t, :] = cur_max
        raw_mean[:, t, :] = c_mean
        raw_delta[:, t, :] = c_delta
        log_cum_cnt[:, t, :] = np.log1p(cum_cnts.astype(np.float32))
        x_age[:, t, :] = cur_age
        ever_obs[:, t, :] = has_any.astype(np.float32)

        valid_si = np.isfinite(cur_last[:, hr_i]) & np.isfinite(cur_last[:, sbp_i]) & (cur_last[:, sbp_i] > 20.0)
        shock_idx = np.where(valid_si, cur_last[:, hr_i] / np.maximum(cur_last[:, sbp_i], 20.0), np.nan).astype(np.float32)
        valid_pp = np.isfinite(cur_last[:, sbp_i]) & np.isfinite(cur_last[:, dbp_i])
        pulse_p = np.where(valid_pp, cur_last[:, sbp_i] - cur_last[:, dbp_i], np.nan).astype(np.float32)

        vit_cnt = np.log1p(np.sum(cum_cnts[:, :n_vit], axis=-1).astype(np.float32))
        abg_cnt = np.log1p(np.sum(cum_cnts[:, n_vit : n_vit + n_abg], axis=-1).astype(np.float32))
        lab_breadth = np.mean(has_any[:, n_vit + n_abg :], axis=-1).astype(np.float32)

        summary_raw[:, t, 0] = lm_frac[t]
        summary_raw[:, t, 1] = shock_idx
        summary_raw[:, t, 2] = pulse_p
        summary_raw[:, t, 3] = vit_cnt
        summary_raw[:, t, 4] = abg_cnt
        summary_raw[:, t, 5] = lab_breadth
        summary_raw[:, t, 6] = ages
        summary_raw[:, t, 7] = genders
        summary_raw[:, t, 8] = pre_hosp_h
        summary_raw[:, t, 9] = pre_hosp_log

        summary_gru[:, t, 0] = lm_frac[t]
        summary_gru[:, t, 1] = np.where(valid_si, np.clip((shock_idx - 0.75) / 0.35, -4.0, 6.0), 0.0)
        summary_gru[:, t, 2] = np.where(valid_pp, np.clip((pulse_p - 55.0) / 20.0, -4.0, 6.0), 0.0)
        summary_gru[:, t, 3] = vit_cnt / 4.0
        summary_gru[:, t, 4] = abg_cnt / 3.0
        summary_gru[:, t, 5] = lab_breadth
        summary_gru[:, t, 6] = age_norm
        summary_gru[:, t, 7] = g_fill
        summary_gru[:, t, 8] = g_known
        summary_gru[:, t, 9] = np.clip(hosp_log_norm, -4.0, 6.0)
        summary_gru[:, t, 10] = hosp_known
        summary_gru[:, t, 11] = np.mean(has_any, axis=-1).astype(np.float32)

    m3 = feat_means[None, None, :]
    s3 = feat_stds[None, None, :]
    x_val = np.where(np.isfinite(raw_last), np.clip((raw_last - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_min_n = np.where(np.isfinite(raw_min), np.clip((raw_min - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_max_n = np.where(np.isfinite(raw_max), np.clip((raw_max - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_mean_n = np.where(np.isfinite(raw_mean), np.clip((raw_mean - m3) / s3, -8.0, 8.0), 0.0).astype(np.float32)
    x_delta_n = np.where(np.isfinite(raw_delta), np.clip(raw_delta / s3, -8.0, 8.0), 0.0).astype(np.float32)

    x_seq_gru = np.concatenate(
        [
            x_val,
            x_min_n,
            x_max_n,
            x_mean_n,
            x_delta_n,
            meas_mask,
            ever_obs,
            x_age / 48.0,
            log_cum_cnt / 2.5,
            summary_gru,
        ],
        axis=-1,
    ).astype(np.float32)

    x_tab_seq = np.concatenate(
        [
            raw_last,
            raw_min,
            raw_max,
            raw_mean,
            raw_delta,
            log_cum_cnt,
            x_age,
            meas_mask,
            summary_raw,
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "x_val": x_val,
        "x_age": x_age,
        "meas_mask": meas_mask,
        "x_seq_gru": x_seq_gru,
        "x_tab_seq": x_tab_seq,
    }


def load_sepsis2019(cfg: dict, seed: int = 2027) -> Tuple[Dict[str, dict], dict]:
    """Load strictly prospective hour-1 non-septic Sepsis 2019 stays across Unit 1 -> Unit 2."""
    csv_path = require_cached_file("sepsis2019/Dataset.csv")
    df = pd.read_csv(csv_path)
    df = df.sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)

    early = df[df["ICULOS"] <= 6].groupby("Patient_ID").agg(
        max_s6=("SepsisLabel", "max"),
        min_i=("ICULOS", "min"),
        u1=("Unit1", "first"),
        u2=("Unit2", "first"),
    )
    full = df.groupby("Patient_ID").agg(max_s=("SepsisLabel", "max"), max_los=("ICULOS", "max"), n_rows=("ICULOS", "size"))
    elig = early.join(full)
    elig = elig[(elig["min_i"] <= 3) & (elig["max_s6"] == 0) & (elig["n_rows"] >= 8)]

    u1_pids = np.array(sorted(elig[elig["u1"] == 1].index.tolist()), dtype=np.int64)
    u2_pids = np.array(sorted(elig[elig["u2"] == 1].index.tolist()), dtype=np.int64)

    u1_ybin = elig.loc[u1_pids, "max_s"].to_numpy(dtype=np.int64)
    tr_rel, cal_rel, id_rel = _stratified_split_indices(u1_ybin, (0.55, 0.25, 0.20), seed=seed)

    tr_pids = set(u1_pids[tr_rel].tolist())
    cal_pids = set(u1_pids[cal_rel].tolist())
    id_pids = set(u1_pids[id_rel].tolist())
    ood_pids = set(u2_pids.tolist()) - tr_pids - cal_pids - id_pids
    keep_pids = tr_pids | cal_pids | id_pids | ood_pids
    sub_df = df[df["Patient_ID"].isin(keep_pids)].copy()

    _verify_disjoint_ids(
        {
            "train": np.array(sorted(tr_pids)),
            "cal": np.array(sorted(cal_pids)),
            "test_id": np.array(sorted(id_pids)),
            "test_ood": np.array(sorted(ood_pids)),
        },
        "sepsis2019",
    )

    tr_sub = sub_df[sub_df["Patient_ID"].isin(tr_pids) & (sub_df["ICULOS"] <= 6)]
    feat_means = tr_sub[SEPSIS_ALL_MEAS].mean(skipna=True).fillna(0.0).to_numpy(dtype=np.float32)
    feat_stds = tr_sub[SEPSIS_ALL_MEAS].std(skipna=True).fillna(1.0).replace(0.0, 1.0).to_numpy(dtype=np.float32)

    tr_hosp = tr_sub.groupby("Patient_ID")["HospAdmTime"].first().to_numpy(dtype=np.float64)
    tr_hosp_log = np.log1p(np.clip(-tr_hosp[np.isfinite(tr_hosp)], 0.0, 2000.0))
    hosp_log_mean = float(np.mean(tr_hosp_log)) if len(tr_hosp_log) > 0 else 2.0
    hosp_log_std = float(np.std(tr_hosp_log)) if len(tr_hosp_log) > 0 else 1.5
    if not np.isfinite(hosp_log_std) or hosp_log_std < 1e-3:
        hosp_log_std = 1.5

    # Vectorized post-6h outcome calculation across all kept patients
    post_df = sub_df[sub_df["ICULOS"] > 6.0]
    post_agg = post_df.groupby("Patient_ID").agg(
        has_sep=("SepsisLabel", "max"),
        min_map=("MAP", "min"),
        max_lac=("Lactate", "max"),
        max_cr=("Creatinine", "max"),
        min_plt=("Platelets", "min"),
        max_bil=("Bilirubin_total", "max"),
        max_hr=("HR", "max"),
        max_wbc=("WBC", "max"),
        max_los=("ICULOS", "max"),
    )
    static_agg = sub_df[sub_df["ICULOS"] <= 6.0].groupby("Patient_ID").agg(
        age=("Age", "first"),
        gender=("Gender", "first"),
        hosp_adm=("HospAdmTime", "first"),
    )

    split_pid_lists = {
        "train": np.array(sorted(tr_pids), dtype=np.int64),
        "cal": np.array(sorted(cal_pids), dtype=np.int64),
        "test_id": np.array(sorted(id_pids), dtype=np.int64),
        "test_ood": np.array(sorted(ood_pids), dtype=np.int64),
    }

    early_df = sub_df[(sub_df["ICULOS"] >= 1) & (sub_df["ICULOS"] <= 6)][["Patient_ID", "ICULOS"] + SEPSIS_ALL_MEAS]
    e_pids = early_df["Patient_ID"].to_numpy(dtype=np.int64)
    e_t = early_df["ICULOS"].to_numpy(dtype=np.int64) - 1
    e_vals = early_df[SEPSIS_ALL_MEAS].to_numpy(dtype=np.float32)

    all_pids_ordered = np.concatenate([split_pid_lists[k] for k in ("train", "cal", "test_id", "test_ood")])
    pid_to_row = {int(p): i for i, p in enumerate(all_pids_ordered)}
    row_idx = np.array([pid_to_row[int(p)] for p in e_pids], dtype=np.int64)

    n_all = len(all_pids_ordered)
    n_t = len(SEPSIS_LANDMARKS_H)
    n_ch = len(SEPSIS_ALL_MEAS)
    raw_bins_all = np.full((n_all, n_t, n_ch), np.nan, dtype=np.float32)
    raw_bins_all[row_idx, e_t, :] = e_vals

    pa = post_agg.reindex(all_pids_ordered)
    st = static_agg.reindex(all_pids_ordered)

    has_future_sep = (pa["has_sep"].fillna(0).to_numpy(dtype=np.float64) > 0)
    shock = (pa["min_map"].to_numpy(dtype=np.float64) < 60.0) & (pa["max_lac"].to_numpy(dtype=np.float64) >= 2.5)
    organ = (
        (pa["max_cr"].to_numpy(dtype=np.float64) >= 2.5)
        | (pa["min_plt"].to_numpy(dtype=np.float64) < 80.0)
        | (pa["max_bil"].to_numpy(dtype=np.float64) >= 2.5)
    )
    sirs = (pa["max_hr"].to_numpy(dtype=np.float64) > 110.0) & (pa["max_wbc"].to_numpy(dtype=np.float64) > 14.0)
    rem_los = pa["max_los"].fillna(6.0).to_numpy(dtype=np.float64) - 6.0

    y_all = np.ones(n_all, dtype=np.int64)
    y_all = np.where(rem_los > 22.0, 2, y_all)
    y_all = np.where((rem_los > 42.0) | sirs, 3, y_all)
    y_all = np.where(organ, 4, y_all)
    y_all = np.where(has_future_sep | shock, 5, y_all)

    ages_all = st["age"].fillna(60.0).to_numpy(dtype=np.float32)
    genders_all = st["gender"].to_numpy(dtype=np.float32)
    hosp_all = st["hosp_adm"].to_numpy(dtype=np.float32)

    splits_out: Dict[str, dict] = {}
    offset = 0
    for sname in ("train", "cal", "test_id", "test_ood"):
        n_s = len(split_pid_lists[sname])
        sl = slice(offset, offset + n_s)
        offset += n_s
        feat_dict = _build_sepsis_causal_features(
            raw_bins_all[sl],
            ages_all[sl],
            genders_all[sl],
            hosp_all[sl],
            feat_means=feat_means,
            feat_stds=feat_stds,
            hosp_log_mean=hosp_log_mean,
            hosp_log_std=hosp_log_std,
        )
        splits_out[sname] = {
            **feat_dict,
            "y_tier": y_all[sl],
            "pat_age": ages_all[sl],
            "patient_id": all_pids_ordered[sl],
            "landmarks_h": np.array(SEPSIS_LANDMARKS_H, dtype=np.float32),
        }

    audit = {
        "source": "PhysioNet Sepsis 2019 (Prospective Pre-Onset Cohort >=8h, Unit1 -> Unit2)",
        "total_eligible_patients": int(len(keep_pids)),
        "leakage_patient_overlap": 0,
        "split_sizes": {k: int(len(v["y_tier"])) for k, v in splits_out.items()},
        "tier_counts": {k: {int(t): int(np.sum(v["y_tier"] == t)) for t in range(1, 6)} for k, v in splits_out.items()},
    }
    return splits_out, audit


# ===========================================================================
# 4. PTB-XL v1.0.3 Human-Validated 12-Lead Clinical ECGs (Acute vs Chronic MI)
# ===========================================================================

PTB_S5_CODES = {"INJAS", "INJIL", "INJAL", "INJLA", "INJIN", "STE_", "3AVB", "WPW"}
PTB_S4_CODES = {"ISCA", "ISCI", "ISC_", "NST_", "STTC", "2AVB", "CLBBB", "LPR"}
PTB_MI_CODES = {"AMI", "IMI", "ASMI", "ALMI", "ILMI", "LMI", "PMI"}
PTB_S3_CODES = {"AFIB", "AFLT", "SVTAC", "PSVT", "LVH", "RVH", "CRBBB", "SEHYP", "LAO/LAE", "RAO/RAE", "DIG", "EL", "LNGQT"}
PTB_S2_CODES = {"1AVB", "IRBBB", "LAFB", "LPFB", "IVCD", "PAC", "PVC", "NDT", "LVOLT", "HVOLT", "VCLVH", "ABQRS", "QWAVE", "STD_", "NT_", "TAB_", "INVT", "PRC(S)", "PACE", "BIGU", "TRIGU"}
PTB_S1_CODES = {"NORM", "SR", "SBRAD", "STACH", "SARRH", "SVARR"}
PTB_ACUTE_STADIUMS = {"Stadium I", "Stadium I-II", "Stadium II"}
PTB_CHRONIC_STADIUMS = {"Stadium III", "Stadium II-III"}


def _map_ptb_tier(row: pd.Series) -> int:
    codes = ast.literal_eval(str(row["scp_codes"]))
    stadium = str(row.get("infarction_stadium1", ""))
    active = [c for c, score in codes.items() if float(score) >= 50.0] or list(codes.keys())
    has_mi_code = any(c in PTB_MI_CODES for c in active)
    high_conf_mi = any(c in PTB_MI_CODES and float(codes.get(c, 0.0)) >= 80.0 for c in active)

    best = 1
    if stadium in PTB_ACUTE_STADIUMS or any(c in PTB_S5_CODES for c in active):
        best = max(best, 5)
    elif any(c in PTB_S4_CODES for c in active) or (high_conf_mi and stadium not in PTB_CHRONIC_STADIUMS):
        best = max(best, 4)
    elif (stadium in PTB_CHRONIC_STADIUMS) or has_mi_code or any(c in PTB_S3_CODES for c in active):
        best = max(best, 3)
    elif any(c in PTB_S2_CODES for c in active):
        best = max(best, 2)
    elif any(c in PTB_S1_CODES for c in active):
        best = max(best, 1)
    return best


def _load_cached_ecg(rel_path: str) -> Optional[np.ndarray]:
    try:
        dat_local = require_cached_file(f"ptbxl/{rel_path}.dat")
        raw = np.fromfile(dat_local, dtype="<i2")
        if raw.size != 12000:
            return None
        return raw.reshape(1000, 12).T.astype(np.float32) * 0.001
    except Exception:
        return None


def load_ptbxl(cfg: dict, seed: int = 2027) -> Tuple[Dict[str, dict], dict]:
    """Load cardiologist-validated PTB-XL ECGs with zero patient overlap and acute/chronic MI split."""
    db_path = require_cached_file("ptbxl/ptbxl_database.csv")
    _ = require_cached_file("ptbxl/scp_statements.csv")

    df = pd.read_csv(db_path)
    df = df[df["validated_by_human"] == True].copy()  # noqa: E712
    df["iso_tier"] = df.apply(_map_ptb_tier, axis=1)
    df["site_num"] = df["site"].fillna(-1).astype(int)

    pcfg = cfg.get("cohorts", {}).get("ptbxl", {})
    n_train = int(pcfg.get("n_train", 6500))

    df_tr_pool = df[df["strat_fold"] <= 8]
    if len(df_tr_pool) > n_train:
        tr_idx_rel = _stratified_split_indices(
            df_tr_pool["iso_tier"].to_numpy(),
            [n_train / len(df_tr_pool), 1.0 - n_train / len(df_tr_pool)],
            seed=seed,
        )[0]
        df_tr = df_tr_pool.iloc[tr_idx_rel].copy()
    else:
        df_tr = df_tr_pool.copy()

    df_cal = df[df["strat_fold"] == 9].copy()
    tr_cal_pids = set(df_tr["patient_id"].tolist()) | set(df_cal["patient_id"].tolist())
    df_te_id = df[(df["strat_fold"] == 10) & (df["site_num"] <= 1) & (~df["patient_id"].isin(tr_cal_pids))].copy()
    id_pids_set = tr_cal_pids | set(df_te_id["patient_id"].tolist())
    df_te_ood = df[(df["strat_fold"] == 10) & (df["site_num"] >= 2) & (~df["patient_id"].isin(id_pids_set))].copy()

    _verify_disjoint_ids(
        {
            "train": df_tr["patient_id"].to_numpy(dtype=np.int64),
            "cal": df_cal["patient_id"].to_numpy(dtype=np.int64),
            "test_id": df_te_id["patient_id"].to_numpy(dtype=np.int64),
            "test_ood": df_te_ood["patient_id"].to_numpy(dtype=np.int64),
        },
        "ptbxl_patients",
    )

    def _load_split(sub: pd.DataFrame) -> dict:
        tasks = [str(fn) for fn in sub["filename_lr"].tolist()]
        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
            results = list(ex.map(_load_cached_ecg, tasks))
        sigs, tiers, sites, pids = [], [], [], []
        for sig, t, s, p in zip(results, sub["iso_tier"].to_numpy(), sub["site_num"].to_numpy(), sub["patient_id"].to_numpy()):
            if sig is not None:
                sigs.append(sig)
                tiers.append(int(t))
                sites.append(int(s))
                pids.append(int(p))
        return {
            "x_ecg": np.stack(sigs, axis=0),
            "y_tier": np.array(tiers, dtype=np.int64),
            "site": np.array(sites, dtype=np.int64),
            "patient_id": np.array(pids, dtype=np.int64),
        }

    splits_out = {
        "train": _load_split(df_tr),
        "cal": _load_split(df_cal),
        "test_id": _load_split(df_te_id),
        "test_ood": _load_split(df_te_ood),
    }

    audit = {
        "source": "physionet.org/files/ptb-xl/1.0.3/ (validated_by_human == True only)",
        "acute_mi_stadiums_to_s5": sorted(PTB_ACUTE_STADIUMS),
        "chronic_mi_stadiums_to_s3": sorted(PTB_CHRONIC_STADIUMS),
        "leakage_patient_overlap": 0,
        "split_sizes": {k: int(len(v["y_tier"])) for k, v in splits_out.items()},
        "tier_counts": {k: {int(t): int(np.sum(v["y_tier"] == t)) for t in range(1, 6)} for k, v in splits_out.items()},
    }
    return splits_out, audit


def prepare_and_audit_all(cfg: dict) -> Tuple[dict, dict]:
    """Load all 4 non-circular PhysioNet clinical cohorts and write audit under results/."""
    seed = int(cfg.get("seed", 2027))
    c12, audit_c12 = load_challenge2012(cfg, seed=seed)
    eicu, audit_eicu = load_eicu_demo(cfg, seed=seed)
    sepsis, audit_sep = load_sepsis2019(cfg, seed=seed)
    ptbxl, audit_ptb = load_ptbxl(cfg, seed=seed)

    cohorts = {
        "challenge2012": c12,
        "eicu_demo": eicu,
        "sepsis2019": sepsis,
        "ptbxl": ptbxl,
    }
    audit = {
        "seed": seed,
        "challenge2012": audit_c12,
        "eicu_demo": audit_eicu,
        "sepsis2019": audit_sep,
        "ptbxl": audit_ptb,
    }
    res_dir = PAPER_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "data_quality_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return cohorts, audit
