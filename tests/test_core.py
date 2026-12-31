"""Comprehensive unit tests for LHC-CC v2 queueing economics, minimax invariance, and hygiene."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from src.conformal_minimax import (
    QALY_PRIOR_LAMBDAS,
    MinimaxHarmConeCalibrator,
    beta_binomial_single_split_exceedance_prob,
    clopper_pearson_upper_bound,
    compute_covariate_shift_ks_audit,
    compute_feasible_alphas,
    compute_minimax_lr_score,
    compute_pac_alpha_cones,
    projective_posterior_weights,
    route_barber_weighted_local_recalibration,
    route_em_weighted_qaly_crc,
    split_conformal_upper_pvalues,
)
from src.data_pipeline import (
    C12_CHANNELS,
    C12_OUTCOME_COLS,
    PAPER_ROOT,
    SEPSIS_ALL_MEAS,
    SEPSIS_LANDMARKS_H,
    SHARED_RAW_CACHE,
    _build_c12_causal_features,
    _build_sepsis_causal_features,
    _c12_post48h_outcome_tier,
    _parse_c12_record,
    _verify_disjoint_ids,
    load_eicu_demo,
)
from src.queueing_eval import (
    ACTION_CLEAR,
    ACTION_ESCALATE,
    QueueingConfig,
    compute_breakeven_hazard_multiplier,
    erlang_c_prob,
    evaluate_queueing_economics,
    make_cardiology_ecg_queue_config,
    mmc_boarding_hazard_psi,
    scale_queueing_hazard,
    simulate_mmc_clinical_shifts,
)


def test_c12_zero_sofa_saps_circularity() -> None:
    """Verify Challenge 2012 uses strictly post-48h outcomes with zero SOFA/SAPS-I references."""
    dp_src = (PAPER_ROOT / "src" / "data_pipeline.py").read_text(encoding="utf-8")
    assert "SOFA" not in dp_src
    assert "SAPS-I" not in dp_src
    assert "SAPS" not in dp_src
    assert set(C12_OUTCOME_COLS) == {"RecordID", "Length_of_stay", "Survival", "In-hospital_death"}

    # Boundary tests for post-48h outcome tiers
    assert _c12_post48h_outcome_tier(1, -1, 12, 10.0) == 5
    assert _c12_post48h_outcome_tier(0, 0, 1, 10.0) == 5
    assert _c12_post48h_outcome_tier(0, 30, 5, 10.0) == 5
    assert _c12_post48h_outcome_tier(0, 31, 14, 10.0) == 4
    assert _c12_post48h_outcome_tier(0, -1, 14, 10.0) == 4
    assert _c12_post48h_outcome_tier(0, -1, 13, 10.0) == 3
    assert _c12_post48h_outcome_tier(0, -1, 8, 10.0) == 3
    assert _c12_post48h_outcome_tier(0, -1, -1, 10.0) == 3
    assert _c12_post48h_outcome_tier(0, -1, 7, 10.0) == 2
    assert _c12_post48h_outcome_tier(0, -1, 4, 10.0) == 2
    assert _c12_post48h_outcome_tier(0, -1, 3, 10.0) == 1
    assert _c12_post48h_outcome_tier(0, -1, 2, 10.0) == 1


def test_four_cohort_zero_leakage_and_readonly_cache() -> None:
    """Verify read-only raw_cache availability and zero-overlap enforcement."""
    assert SHARED_RAW_CACHE.exists()
    for sub in ("challenge2012", "eicu_demo", "sepsis2019", "ptbxl"):
        assert (SHARED_RAW_CACHE / sub).exists()

    dp_src = (PAPER_ROOT / "src" / "data_pipeline.py").read_text(encoding="utf-8")
    assert "urllib" not in dp_src
    assert "download_file" not in dp_src

    assert _verify_disjoint_ids(
        {"train": np.array([1, 2]), "cal": np.array([3, 4]), "test": np.array([5])},
        "clean",
    ) == 0
    with pytest.raises(AssertionError):
        _verify_disjoint_ids({"train": np.array([1, 2]), "cal": np.array([2, 3])}, "leaked")


def test_prior_division_invariance_and_minimax_shift() -> None:
    """Verify exact prior cancellation in R_lambda(x) and Theorem 2 validity under 15x S4 surge."""
    rng = np.random.default_rng(2027)
    mus = np.array(
        [
            [-1.2, -0.8, -0.8],
            [-0.6, -0.3, -0.6],
            [1.6, -0.3, -0.5],
            [-0.3, 0.9, -0.4],
            [0.5, 0.5, 2.0],
        ],
        dtype=np.float64,
    )

    def _exact_posteriors(x: np.ndarray, pi: np.ndarray) -> np.ndarray:
        ll = -0.5 * np.sum((x[:, None, :] - mus[None, :, :]) ** 2, axis=-1)
        lp = ll + np.log(pi)[None, :]
        lp -= np.max(lp, axis=-1, keepdims=True)
        e = np.exp(lp)
        return e / np.sum(e, axis=-1, keepdims=True)

    # 1. Exact numerical invariance of R_lambda(x) when source prior shifts by 10x
    x_probe = rng.normal(0.0, 1.0, size=(200, 3))
    pi_a = np.array([0.45, 0.20, 0.25, 0.08, 0.02])
    pi_b = np.array([0.25, 0.15, 0.20, 0.20, 0.20])
    lam = np.array([0.20, 0.40, 0.40])
    wb_fixed = np.array([0.65, 0.35])
    r_a = compute_minimax_lr_score(_exact_posteriors(x_probe, pi_a), pi_a, lam, benign_weights=wb_fixed, eps=1e-9)
    r_b = compute_minimax_lr_score(_exact_posteriors(x_probe, pi_b), pi_b, lam, benign_weights=wb_fixed, eps=1e-9)
    assert np.allclose(r_a, r_b, rtol=1e-5, atol=1e-5)

    # 2. 15x target surge in S4 (0.02 -> 0.43) where v1 posterior-ratio breaches U4 while Minimax holds
    pi_cal = np.array([0.45, 0.20, 0.30, 0.02, 0.03])
    pi_te = np.array([0.30, 0.15, 0.08, 0.43, 0.04])
    y_cal = rng.choice([1, 2, 3, 4, 5], size=8000, p=pi_cal)
    y_te = rng.choice([1, 2, 3, 4, 5], size=10000, p=pi_te)
    p_cal = _exact_posteriors(mus[y_cal - 1] + rng.normal(0, 1.0, size=(len(y_cal), 3)), pi_cal)
    p_te = _exact_posteriors(mus[y_te - 1] + rng.normal(0, 1.0, size=(len(y_te), 3)), pi_cal)

    alphas = compute_feasible_alphas(y_cal, {3: 0.05, 4: 0.025, 5: 0.015})
    assert alphas[5] <= alphas[4] <= alphas[3]

    cal_minimax = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=2027
    ).fit(p_cal, y_cal)
    act_minimax = cal_minimax.route_single_step(p_te)
    for k in (3, 4, 5):
        assert float(np.mean((act_minimax == ACTION_CLEAR)[y_te >= k])) <= alphas[k] + 0.008

    cal_v1 = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="posterior_ratio", cert_mode="pooled_cone", seed=2027
    ).fit(p_cal, y_cal)
    act_v1 = cal_v1.route_single_step(p_te)
    r4_v1 = float(np.mean((act_v1 == ACTION_CLEAR)[y_te >= 4]))
    assert r4_v1 > alphas[4]

    # 3. Small-batch EM-Weighted QALY-CRC suffers high threshold variability when m_target = 15
    qcfg = QueueingConfig()
    _, info_small = route_em_weighted_qaly_crc(p_cal, y_cal, p_te[:600], econ=qcfg, alpha_cones=alphas, target_batch_size=15)
    assert info_small["theta_std"] > 0.005


def test_mmc_queueing_monotonicity_limits_and_des() -> None:
    """Verify Theorem 1 M/M/c properties: monotonicity, convexity, rho->1 collapse, and DES match."""
    qcfg = QueueingConfig(num_servers_c=6, service_rate_mu=1.0)
    assert mmc_boarding_hazard_psi(6, 1.0, 0.0, 0.18) == 0.0
    assert mmc_boarding_hazard_psi(6, 1.0, 1.0, 0.18) == 1.0

    rhos = np.linspace(0.05, 0.98, 25)
    psis = np.array([mmc_boarding_hazard_psi(6, 1.0, float(r), 0.18) for r in rhos])
    assert np.all(np.diff(psis) > 0.0)
    # Convexity check across [0.10, 0.98]
    second_diff = np.diff(psis[1:], n=2)
    assert np.all(second_diff >= -1e-6)
    assert erlang_c_prob(6, 0.999) > 0.99

    # Analytical vs DES agreement at rho0 = 0.92
    rng = np.random.default_rng(99)
    n = 4000
    y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.25, 0.25, 0.20, 0.18, 0.12])
    # Realistic safe triage rule clearing ~50% of benign S1:2 and <= 1% of S4:5
    act = np.full(n, ACTION_ESCALATE, dtype=np.int64)
    ben_idx = np.where(y <= 2)[0]
    act[ben_idx[: int(0.55 * len(ben_idx))]] = ACTION_CLEAR
    s5_idx = np.where(y == 5)[0]
    act[s5_idx[: max(1, int(0.008 * len(s5_idx)))]] = ACTION_CLEAR

    ana = evaluate_queueing_economics(act, y, qcfg, rho0_list=(0.92,))
    q_saved_ana = ana["by_rho0"]["0.92"]["net_qalys_saved_per_1000"]
    assert q_saved_ana > 5.0

    des = simulate_mmc_clinical_shifts(act, y, qcfg, rho0=0.92, n_shifts=120, shift_hours=168.0, warmup_hours=48.0, seed=2027)
    loss_diff = abs(ana["by_rho0"]["0.92"]["qaly_loss_per_arrival"] - des["des_rule_qaly_loss_per_arrival"])
    assert loss_diff < 0.005


def test_landmark_matched_sequential_calibration() -> None:
    """Verify per-landmark calibration (cal_step_scores[:, t]) under score drift and Theorem 3 validity."""
    rng = np.random.default_rng(42)
    n_cal, n_test, t_max = 4000, 3500, 6
    y_cal = rng.choice([1, 2, 3, 4, 5], size=n_cal, p=[0.42, 0.22, 0.14, 0.11, 0.11])
    y_test = rng.choice([1, 2, 3, 4, 5], size=n_test, p=[0.42, 0.22, 0.14, 0.11, 0.11])

    def _sim_seq_with_drift(y: np.ndarray) -> np.ndarray:
        n = len(y)
        seq = np.zeros((n, t_max, 5), dtype=np.float64)
        state = rng.normal(0.0, 1.0, size=(n, 5))
        for t in range(t_max):
            state = 0.88 * state + np.sqrt(1.0 - 0.88**2) * rng.normal(0.0, 1.0, size=(n, 5))
            logits = state.copy()
            # Signal shifts with landmark t so t=0 scores cannot validly calibrate t=5
            gain = 1.6 + 0.25 * t
            for i, tr in enumerate(y):
                logits[i, tr - 1] += gain
            e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            seq[:, t, :] = e / np.sum(e, axis=-1, keepdims=True)
        return seq

    cal_seq = _sim_seq_with_drift(y_cal)
    test_seq = _sim_seq_with_drift(y_test)
    alphas = {3: 0.05, 4: 0.025, 5: 0.015}
    cal = MinimaxHarmConeCalibrator(alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=42).fit(cal_seq, y_cal)

    assert cal.cal_step_scores[5].shape[1] == t_max
    # Landmark-matched single-step at t=5 respects alpha_5
    act_t5 = cal.route_single_step(test_seq[:, 5, :], landmark_t=5)
    assert float(np.mean((act_t5 == ACTION_CLEAR)[y_test >= 5])) <= alphas[5] + 0.012

    act_inf, st_inf = cal.evaluate_sequential(test_seq, anytime_mode="traj_infimum")
    act_spend, st_spend = cal.evaluate_sequential(test_seq, anytime_mode="alpha_spending")
    act_bonf, _ = cal.evaluate_sequential(test_seq, anytime_mode="bonferroni")
    act_naive, _ = cal.evaluate_sequential(test_seq, anytime_mode="naive_repeat")

    r5_inf = float(np.mean((act_inf == ACTION_CLEAR)[y_test >= 5]))
    r5_naive = float(np.mean((act_naive == ACTION_CLEAR)[y_test >= 5]))
    eff_inf = float(np.mean((act_inf == ACTION_CLEAR)[y_test <= 2]))
    eff_bonf = float(np.mean((act_bonf == ACTION_CLEAR)[y_test <= 2]))

    assert r5_inf <= alphas[5] + 0.01
    assert r5_naive >= r5_inf
    assert eff_inf >= eff_bonf - 1e-6
    assert float(np.mean(st_inf)) < float(np.mean(st_spend))

    # Under stationary 0.88-autocorrelated streams, traj_infimum also strictly dominates alpha_spending
    rng_s = np.random.default_rng(77)
    def _sim_stat(y: np.ndarray) -> np.ndarray:
        n = len(y)
        seq = np.zeros((n, t_max, 5), dtype=np.float64)
        state = rng_s.normal(0.0, 1.0, size=(n, 5))
        for t in range(t_max):
            state = 0.88 * state + np.sqrt(1.0 - 0.88**2) * rng_s.normal(0.0, 1.0, size=(n, 5))
            logits = state.copy()
            for i, tr in enumerate(y):
                logits[i, tr - 1] += 2.2
            e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
            seq[:, t, :] = e / np.sum(e, axis=-1, keepdims=True)
        return seq

    cal_s = MinimaxHarmConeCalibrator(alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=77).fit(_sim_stat(y_cal), y_cal)
    ts_s = _sim_stat(y_test)
    act_inf_s, _ = cal_s.evaluate_sequential(ts_s, anytime_mode="traj_infimum")
    act_sp_s, _ = cal_s.evaluate_sequential(ts_s, anytime_mode="alpha_spending")
    assert float(np.mean((act_inf_s == ACTION_CLEAR)[y_test >= 5])) <= alphas[5] + 0.01
    assert float(np.mean((act_inf_s == ACTION_CLEAR)[y_test <= 2])) >= float(np.mean((act_sp_s == ACTION_CLEAR)[y_test <= 2])) - 1e-6


def test_sepsis_and_eicu_strict_horizon_non_circularity() -> None:
    """Verify Sepsis 2019 (1 - 6h) has zero pre_limit censoring leakage and eICU drops actualventdays."""
    assert SEPSIS_LANDMARKS_H == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    dp_src = (PAPER_ROOT / "src" / "data_pipeline.py").read_text(encoding="utf-8")
    assert "pre_limit" not in dp_src
    assert "actualventdays" not in dp_src
    assert "unitdischargeoffset_num" in dp_src
    cm_src = (PAPER_ROOT / "src" / "conformal_minimax.py").read_text(encoding="utf-8")
    assert "paired_queue_nmb_wilcoxon" not in cm_src


def test_priority_queue_subcapacity_vs_overload_regime() -> None:
    """Verify that under surge overload (rho0 > 1), benign clearance restores queue stability even with priority sorting."""
    rng = np.random.default_rng(2027)
    n = 3000
    y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    # Imperfect risk score correlated with severity
    prio = 0.20 * y + rng.normal(0.0, 0.45, size=n)
    act = np.full(n, ACTION_ESCALATE, dtype=np.int64)
    ben_idx = np.where(y <= 2)[0]
    act[ben_idx[: int(0.65 * len(ben_idx))]] = ACTION_CLEAR
    qcfg = QueueingConfig(num_servers_c=6, service_rate_mu=1.0)

    des_over = simulate_mmc_clinical_shifts(
        act, y, qcfg, rho0=1.12, n_shifts=60, shift_hours=168.0, warmup_hours=48.0,
        seed=2027, priority_scores=prio, discipline="priority",
    )
    assert des_over["des_rule_mean_wait_min"] < des_over["des_all_esc_mean_wait_min"]
    assert des_over["des_net_qalys_saved_per_1000"] > 0.0


def test_forbidden_strings_and_typography() -> None:
    """Enforce strict authorship, zero forbidden affiliations, and pure ASCII dashes/decimals."""
    forbidden_patterns = [
        r"\bNR\b",
        r"Norwegian Computing Center",
        r"\bLMU\b",
        r"jonugos@gmail\.com",
        "\u2013",
        "\u2014",
        "\u00b7",
    ]
    exts = {".py", ".yaml", ".yml", ".md", ".tex", ".bib"}
    violations = []
    for p in PAPER_ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if ".venv" in p.parts or "__pycache__" in p.parts:
            continue
        if p.resolve() == Path(__file__).resolve():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in forbidden_patterns:
            if re.search(pat, txt):
                violations.append((str(p.relative_to(PAPER_ROOT)), pat))
    assert violations == [], f"Forbidden strings or Unicode typography found: {violations}"

    main_tex = (PAPER_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    author_match = re.search(r"\\author\{(.*?)\\And", main_tex, flags=re.DOTALL)
    assert author_match is not None, "Could not locate first author block in paper/main.tex"
    first_author_block = author_match.group(1)
    assert "Corresponding author" in first_author_block
    assert "4200-319 Porto, Portugal" in first_author_block
    after_addr = first_author_block.split("4200-319 Porto, Portugal", 1)[1]
    assert r"\texttt{jngomes@med.up.pt}" in after_addr, (
        "Corresponding author email jngomes@med.up.pt must appear in the main first-author header block"
    )


def test_causal_multiscale_prefix_invariance() -> None:
    """Verify multi-scale causal features at landmark <= t are 100% invariant to future mutations > t."""
    base_csv = (
        "Time,Parameter,Value\n"
        "00:00,RecordID,999001\n"
        "00:00,Age,58\n"
        "00:00,Gender,1\n"
        "00:00,Height,175\n"
        "00:00,ICUType,1\n"
        "02:00,HR,82\n"
        "02:00,SysABP,122\n"
        "02:00,pH,7.38\n"
        "10:00,Urine,180\n"
        "15:00,Lactate,1.3\n"
        "22:00,HR,88\n"
        "30:00,HR,95\n"
        "44:00,Lactate,2.1\n"
    )
    # Mutate future readings (> 24h) AND change ICUType (must not leak into features)
    mut_csv = (
        "Time,Parameter,Value\n"
        "00:00,RecordID,999001\n"
        "00:00,Age,58\n"
        "00:00,Gender,1\n"
        "00:00,Height,175\n"
        "00:00,ICUType,4\n"
        "02:00,HR,82\n"
        "02:00,SysABP,122\n"
        "02:00,pH,7.38\n"
        "10:00,Urine,180\n"
        "15:00,Lactate,1.3\n"
        "22:00,HR,88\n"
        "30:00,HR,170\n"
        "44:00,Lactate,11.5\n"
        "45:00,TroponinT,4.2\n"
    )
    _, a1, g1, h1, _, s1, c1, mn1, mx1, l1 = _parse_c12_record(base_csv.encode("utf-8"))
    _, a2, g2, h2, _, s2, c2, mn2, mx2, l2 = _parse_c12_record(mut_csv.encode("utf-8"))
    means = np.zeros(len(C12_CHANNELS), dtype=np.float32)
    stds = np.ones(len(C12_CHANNELS), dtype=np.float32)

    f1 = _build_c12_causal_features(
        s1[None], c1[None], mn1[None], mx1[None], l1[None],
        np.array([a1], dtype=np.float32), np.array([g1], dtype=np.float32), np.array([h1], dtype=np.float32),
        means=means, stds=stds, height_mean=170.0, height_std=10.0,
    )
    f2 = _build_c12_causal_features(
        s2[None], c2[None], mn2[None], mx2[None], l2[None],
        np.array([a2], dtype=np.float32), np.array([g2], dtype=np.float32), np.array([h2], dtype=np.float32),
        means=means, stds=stds, height_mean=170.0, height_std=10.0,
    )
    # Landmarks 0..3 correspond to <= 24h; must match identically
    assert float(np.max(np.abs(f1["x_seq_gru"][:, :4, :] - f2["x_seq_gru"][:, :4, :]))) == 0.0
    t1_pre = np.nan_to_num(f1["x_tab_seq"][:, :4, :], nan=-9999.0)
    t2_pre = np.nan_to_num(f2["x_tab_seq"][:, :4, :], nan=-9999.0)
    assert float(np.max(np.abs(t1_pre - t2_pre))) == 0.0
    # Future landmarks (t=4,5) must reflect the 30h/44h/45h mutation
    assert float(np.max(np.abs(f1["x_seq_gru"][:, 4:, :] - f2["x_seq_gru"][:, 4:, :]))) > 0.5

    # Sepsis 2019 causal prefix invariance (mutate hours 5 - 6, check hours 1 - 4 unchanged)
    rng = np.random.default_rng(123)
    raw_a = rng.normal(50.0, 10.0, size=(5, 6, len(SEPSIS_ALL_MEAS))).astype(np.float32)
    raw_a[rng.random(raw_a.shape) < 0.65] = np.nan
    raw_b = raw_a.copy()
    raw_b[:, 4:, :] = 250.0
    s_means = np.full(len(SEPSIS_ALL_MEAS), 50.0, dtype=np.float32)
    s_stds = np.full(len(SEPSIS_ALL_MEAS), 10.0, dtype=np.float32)
    ages = np.full(5, 62.0, dtype=np.float32)
    gens = np.array([0.0, 1.0, 1.0, np.nan, 0.0], dtype=np.float32)
    hosps = np.array([-2.0, -48.0, -0.5, -120.0, np.nan], dtype=np.float32)

    sa = _build_sepsis_causal_features(raw_a, ages, gens, hosps, s_means, s_stds, 2.0, 1.5)
    sb = _build_sepsis_causal_features(raw_b, ages, gens, hosps, s_means, s_stds, 2.0, 1.5)
    assert float(np.max(np.abs(sa["x_seq_gru"][:, :4, :] - sb["x_seq_gru"][:, :4, :]))) == 0.0
    assert float(np.max(np.abs(np.nan_to_num(sa["x_tab_seq"][:, :4, :], nan=-9999.0) - np.nan_to_num(sb["x_tab_seq"][:, :4, :], nan=-9999.0)))) == 0.0
    assert float(np.max(np.abs(sa["x_seq_gru"][:, 4:, :] - sb["x_seq_gru"][:, 4:, :]))) > 0.5


def test_proposition2_projective_equivalence_and_pooled_dilution() -> None:
    """Verify Proposition 2(a) exact conformal rank equivalence and 2(b) pooled-cone shift breach."""
    rng = np.random.default_rng(2027)
    probs = rng.dirichlet(np.array([3.0, 2.0, 1.5, 1.0, 0.5]), size=600)
    pi_src = np.array([0.42, 0.25, 0.16, 0.12, 0.05], dtype=np.float64)
    lam = np.array([0.15, 0.35, 0.50], dtype=np.float64)
    eps = 1e-6

    # Proposition 2(a): exact projective equivalence in conformal p-values
    u_tilde, scale_c = projective_posterior_weights(lam, pi_src)
    assert abs(float(np.sum(u_tilde)) - 1.0) < 1e-12
    assert scale_c > 0.0

    sc_lr = compute_minimax_lr_score(probs, pi_src, lam, eps=eps)
    sc_proj = (probs[:, 2:5] @ u_tilde) / (probs[:, 0] + probs[:, 1] + eps * (pi_src[0] + pi_src[1]))
    assert float(np.max(np.abs(sc_lr - scale_c * sc_proj))) < 1e-9

    p_lr = split_conformal_upper_pvalues(sc_lr[:300], sc_lr[300:])
    p_proj = split_conformal_upper_pvalues(sc_proj[:300], sc_proj[300:])
    assert float(np.max(np.abs(p_lr - p_proj))) < 1e-12

    # Proposition 2(b): pooled upper-cone calibration breaches U_3 under within-cone shift toward S_3
    def _gen_cone_data(n: int, pi: np.ndarray, seed_i: int) -> tuple[np.ndarray, np.ndarray]:
        r = np.random.default_rng(seed_i)
        y = r.choice([1, 2, 3, 4, 5], size=n, p=pi)
        centers = {
            1: np.array([2.5, 1.0, -1.2, -2.5, -3.2]),
            2: np.array([1.2, 2.2, -0.5, -2.0, -2.8]),
            3: np.array([-0.1, 0.2, 1.5, -0.8, -1.6]),
            4: np.array([-1.6, -1.3, 0.4, 2.0, 0.5]),
            5: np.array([-2.6, -2.4, -0.2, 0.8, 3.0]),
        }
        logits = np.array([centers[int(t)] for t in y]) + r.normal(0.0, 0.75, size=(n, 5))
        e = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True), y

    pi_cal = np.array([0.25, 0.15, 0.15, 0.25, 0.20], dtype=np.float64)  # S3 is only 25% of U3
    pi_target = np.array([0.25, 0.15, 0.56, 0.02, 0.02], dtype=np.float64)  # Within-cone shift onto S3 (93% of U3)
    p_val, y_val = _gen_cone_data(1200, pi_cal, seed_i=11)
    p_cal, y_cal = _gen_cone_data(3000, pi_cal, seed_i=12)
    p_te, y_te = _gen_cone_data(4000, pi_target, seed_i=13)
    alphas = {3: 0.05, 4: 0.025, 5: 0.015}

    cal_pooled = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="minimax_lr", cert_mode="pooled_cone", seed=2027
    ).fit(p_cal, y_cal, tune_probs=p_val, tune_y_tier=y_val)
    cal_stratum = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=2027
    ).fit(p_cal, y_cal, tune_probs=p_val, tune_y_tier=y_val)

    act_pooled = cal_pooled.route_single_step(p_te)
    act_stratum = cal_stratum.route_single_step(p_te)
    r3_pooled = float(np.mean((act_pooled == ACTION_CLEAR)[y_te >= 3]))
    r3_stratum = float(np.mean((act_stratum == ACTION_CLEAR)[y_te >= 3]))
    r4_stratum = float(np.mean((act_stratum == ACTION_CLEAR)[y_te >= 4]))
    r5_stratum = float(np.mean((act_stratum == ACTION_CLEAR)[y_te >= 5]))

    assert r3_pooled > 1.4 * alphas[3], f"Expected pooled_cone dilution breach > 1.4*alpha_3, got {r3_pooled:.4f}"
    assert r3_stratum <= alphas[3] + 0.01
    assert r4_stratum <= alphas[4] + 0.015
    assert r5_stratum <= alphas[5] + 0.015


def test_mmck_finite_buffer_diversion_and_surge_crossover() -> None:
    """Verify M/M/c/K buffer blocking reduction, surge QALY gain, and exact M/M/c/inf equivalence."""
    rng = np.random.default_rng(2027)
    n = 3000
    y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    prio = 0.25 * y + rng.normal(0.0, 0.40, size=n)
    act = np.full(n, ACTION_ESCALATE, dtype=np.int64)
    ben_idx = np.where(y <= 2)[0]
    act[ben_idx[: int(0.55 * len(ben_idx))]] = ACTION_CLEAR
    qcfg = QueueingConfig(num_servers_c=6, service_rate_mu=1.0)

    des_k = simulate_mmc_clinical_shifts(
        act, y, qcfg, rho0=1.10, n_shifts=60, shift_hours=168.0, warmup_hours=48.0,
        seed=2027, priority_scores=prio, discipline="priority", max_wait_buffer_k=12, diversion_delay_hours=4.0,
    )
    assert des_k["des_all_esc_block_prob"] > 0.05
    assert des_k["des_rule_block_prob"] < 0.3 * des_k["des_all_esc_block_prob"]
    assert des_k["des_net_qalys_saved_per_1000"] > 0.5

    # Exact identity with unbuffered M/M/c/inf when K_wait is effectively infinite
    des_inf = simulate_mmc_clinical_shifts(
        act, y, qcfg, rho0=0.90, n_shifts=30, shift_hours=168.0, warmup_hours=48.0,
        seed=2027, priority_scores=prio, discipline="priority", max_wait_buffer_k=None,
    )
    des_huge = simulate_mmc_clinical_shifts(
        act, y, qcfg, rho0=0.90, n_shifts=30, shift_hours=168.0, warmup_hours=48.0,
        seed=2027, priority_scores=prio, discipline="priority", max_wait_buffer_k=1000000,
    )
    assert abs(des_inf["des_net_qalys_saved_per_1000"] - des_huge["des_net_qalys_saved_per_1000"]) < 1e-10
    assert des_huge["des_all_esc_block_prob"] == 0.0


def test_studentized_sequential_scale_alignment_and_validity() -> None:
    """Verify studentized_infimum improves clearance under landmark scale drift while holding alpha_5."""
    rng = np.random.default_rng(101)
    n_val, n_cal, n_te, t_max = 1800, 3000, 3000, 6
    pi = [0.40, 0.22, 0.15, 0.13, 0.10]

    def _sim_scale_drift(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.choice([1, 2, 3, 4, 5], size=n, p=pi)
        seq = np.zeros((n, t_max, 5), dtype=np.float64)
        base = rng.normal(0.0, 1.0, size=(n, 5))
        for t in range(t_max):
            base = 0.85 * base + np.sqrt(1.0 - 0.85**2) * rng.normal(0.0, 1.0, size=(n, 5))
            # Early landmarks (t=0,1) have weak/compressed logits; late landmarks (t=4,5) are sharp
            temp_drift = 0.30 if t < 2 else (1.0 + 0.35 * t)
            lg = base * 0.6
            for i, tr in enumerate(y):
                lg[i, tr - 1] += 1.8 * temp_drift
            # Also add a systematic harm logit offset at early steps to create raw scale mismatch
            if t < 2:
                lg[:, 2:] -= 2.2
            e = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
            seq[:, t, :] = e / np.sum(e, axis=-1, keepdims=True)
        return seq, y

    vp, vy = _sim_scale_drift(n_val)
    cp, cy = _sim_scale_drift(n_cal)
    tp, ty = _sim_scale_drift(n_te)
    alphas = {3: 0.05, 4: 0.03, 5: 0.02}

    cal = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=101
    ).fit(cp, cy, tune_probs=vp, tune_y_tier=vy)
    assert cal.landmark_scales.shape == (t_max,)
    assert cal.landmark_scales[0] < 0.5 * cal.landmark_scales[-1]

    act_raw, _ = cal.evaluate_sequential(tp, anytime_mode="traj_infimum")
    act_std, _ = cal.evaluate_sequential(tp, anytime_mode="studentized_infimum")
    r5_std = float(np.mean((act_std == ACTION_CLEAR)[ty >= 5]))
    eff_raw = float(np.mean((act_raw == ACTION_CLEAR)[ty <= 2]))
    eff_std = float(np.mean((act_std == ACTION_CLEAR)[ty <= 2]))

    assert r5_std <= alphas[5] + 0.012
    assert eff_std > eff_raw + 0.05


def test_qaly_prior_wald_gate_and_shadow_price_duality() -> None:
    """Verify fixed_qaly_lr, small-n_val Wald fallback, and S3-binding departure beating QALY weights."""
    rng = np.random.default_rng(2027)
    centers = {
        1: np.array([2.4, 1.0, -1.5, -2.5, -3.5]),
        2: np.array([1.2, 2.2, -0.4, -2.2, -3.2]),
        3: np.array([0.3, 0.4, 1.6, -1.5, -2.8]),  # S3 heavily overlaps benign S1:2
        4: np.array([-2.2, -2.0, -0.4, 2.8, 0.4]), # S4 well separated
        5: np.array([-3.0, -2.8, -0.8, 0.5, 3.6]), # S5 very well separated
    }

    def _gen(n: int, pi: list[float]) -> tuple[np.ndarray, np.ndarray]:
        y = rng.choice([1, 2, 3, 4, 5], size=n, p=pi)
        lg = np.array([centers[int(t)] for t in y]) + rng.normal(0.0, 0.85, size=(n, 5))
        e = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True), y

    alphas = {3: 0.04, 4: 0.02, 5: 0.015}
    # 1. Small noisy validation set -> Wald gate falls back to QALY_PRIOR_LAMBDAS
    vp_sm, vy_sm = _gen(80, [0.40, 0.25, 0.15, 0.12, 0.08])
    cp, cy = _gen(2500, [0.40, 0.25, 0.15, 0.12, 0.08])
    cal_sm = MinimaxHarmConeCalibrator(alpha_cones=alphas, score_mode="minimax_lr", seed=2027).fit(
        cp, cy, tune_probs=vp_sm, tune_y_tier=vy_sm
    )
    assert cal_sm.wald_gate_triggered is True
    assert np.allclose(cal_sm.lambdas_star, QALY_PRIOR_LAMBDAS)

    # 2. Large validation set where S3 strongly binds -> departs from 32:1 QALY prior & beats fixed_qaly_lr
    vp_lg, vy_lg = _gen(3000, [0.40, 0.25, 0.15, 0.12, 0.08])
    tp, ty = _gen(3000, [0.40, 0.25, 0.15, 0.12, 0.08])
    cal_q = MinimaxHarmConeCalibrator(alpha_cones=alphas, score_mode="fixed_qaly_lr", seed=2027).fit(
        cp, cy, tune_probs=vp_lg, tune_y_tier=vy_lg
    )
    assert np.allclose(cal_q.lambdas_star, QALY_PRIOR_LAMBDAS)
    cal_np = MinimaxHarmConeCalibrator(alpha_cones=alphas, score_mode="minimax_lr", seed=2027).fit(
        cp, cy, tune_probs=vp_lg, tune_y_tier=vy_lg
    )
    assert cal_np.wald_gate_triggered is False
    assert cal_np.lambdas_star[0] > QALY_PRIOR_LAMBDAS[0]
    eff_q = float(np.mean((cal_q.route_single_step(tp) == ACTION_CLEAR)[ty <= 2]))
    eff_np = float(np.mean((cal_np.route_single_step(tp) == ACTION_CLEAR)[ty <= 2]))
    assert eff_np > eff_q + 0.03


def test_beta_binomial_pac_and_barber_local_recalibration() -> None:
    """Verify Vovk PAC Beta cutoffs, exact Beta-Binomial tail, KS audit, and Barber local pooling."""
    from scipy import stats as sp_stats

    rng = np.random.default_rng(2027)
    y_cal = np.array([1] * 300 + [2] * 200 + [3] * 180 + [4] * 140 + [5] * 120, dtype=np.int64)
    target_a = {3: 0.05, 4: 0.03, 5: 0.03}
    pac_a = compute_pac_alpha_cones(y_cal, target_a, delta=0.10)
    for k in (3, 4, 5):
        n_k = int(np.sum(y_cal == k))
        k_pac = int(round(pac_a[k] * (n_k + 1)))
        if k_pac >= 1:
            assert 1.0 - float(sp_stats.beta.cdf(target_a[k], k_pac, n_k + 1 - k_pac)) <= 0.10 + 1e-9

    # PTB-XL ID dimensions: n_cal=62, n_test=25, alpha=0.0318 (exact k_min=2) -> BetaBinom P(M5 >= 1) ~ 0.495
    p_bb = beta_binomial_single_split_exceedance_prob(62, 25, 0.0318)
    assert 0.45 < p_bb < 0.55

    # One-sided KS audit + Barber local recalibration under rightward benign + harm shift
    def _gen_shifted(n: int, shift_right: float) -> tuple[np.ndarray, np.ndarray]:
        y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.35, 0.25, 0.16, 0.14, 0.10])
        base_mu = {1: -2.5, 2: -1.6, 3: 0.2, 4: 1.5, 5: 2.8}
        z = np.array([base_mu[int(t)] for t in y]) + shift_right + rng.normal(0.0, 0.8, size=n)
        lg = np.column_stack([-z, -0.5 * z, 0.2 * z, 0.7 * z, 1.2 * z])
        e = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
        return e / np.sum(e, axis=-1, keepdims=True), y

    vp, vy = _gen_shifted(800, 0.0)
    cp, cy = _gen_shifted(2000, 0.0)
    lp, ly = _gen_shifted(600, 0.85)  # Target hospital scores shifted rightward (more acute baseline)
    tp, ty = _gen_shifted(2000, 0.85)
    alphas = {3: 0.05, 4: 0.03, 5: 0.02}

    cal = MinimaxHarmConeCalibrator(alpha_cones=alphas, score_mode="minimax_lr", seed=2027).fit(
        cp, cy, tune_probs=vp, tune_y_tier=vy
    )
    sc_cal = cal._score_with_params(cp, 5, cal.lambdas_star)
    sc_te = cal._score_with_params(tp, 5, cal.lambdas_star)
    ks = compute_covariate_shift_ks_audit(sc_cal, cy, sc_te, ty)
    assert ks["d_ks_plus_benign"] > 0.20
    assert ks["d_ks_minus_s5"] < 0.05

    act0 = route_barber_weighted_local_recalibration(cal, cp, cy, lp[:0], ly[:0], tp)
    assert np.array_equal(act0, cal.route_single_step(tp))
    act_loc = route_barber_weighted_local_recalibration(cal, cp, cy, lp, ly, tp, tau_prior=15.0)
    eff0 = float(np.mean((act0 == ACTION_CLEAR)[ty <= 2]))
    eff_loc = float(np.mean((act_loc == ACTION_CLEAR)[ty <= 2]))
    r5_loc = float(np.mean((act_loc == ACTION_CLEAR)[ty >= 5]))
    assert eff_loc > eff0 + 0.02
    assert r5_loc <= alphas[5] + 0.015


def test_clopper_pearson_and_breakeven_hazard_monotonicity() -> None:
    """Verify exact one-sided Clopper-Pearson upper bounds, ECG queue config, and break-even kappa* root."""
    assert clopper_pearson_upper_bound(0, 103, 0.95) < 0.03
    assert clopper_pearson_upper_bound(2, 191, 0.95) < 0.0333
    assert clopper_pearson_upper_bound(10, 10, 0.95) == 1.0
    assert clopper_pearson_upper_bound(0, 0, 0.95) == 0.0

    ecg_cfg = make_cardiology_ecg_queue_config()
    assert ecg_cfg.num_servers_c == 2
    assert ecg_cfg.service_rate_mu == 12.0
    assert ecg_cfg.clinician_review_cost_usd == 25.0
    assert ecg_cfg.beta_by_tier[5] == 0.35

    rng = np.random.default_rng(2027)
    n = 3000
    y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.35, 0.25, 0.18, 0.12, 0.10])
    act = np.full(n, ACTION_ESCALATE, dtype=np.int64)
    ben_idx = np.where(y <= 2)[0]
    act[ben_idx[: int(0.35 * len(ben_idx))]] = ACTION_CLEAR
    s5_idx = np.where(y == 5)[0]
    act[s5_idx[: max(1, int(0.01 * len(s5_idx)))]] = ACTION_CLEAR

    be = compute_breakeven_hazard_multiplier(act, y, QueueingConfig(), rho0=0.90)
    assert be["breakeven_kappa"] is not None and 0.0 < be["breakeven_kappa"] < 1.0
    q_at_star = evaluate_queueing_economics(
        act, y, scale_queueing_hazard(QueueingConfig(), be["breakeven_kappa"]), rho0_list=(0.90,)
    )["by_rho0"]["0.90"]["net_qalys_saved_per_1000"]
    assert abs(q_at_star) < 1e-3


def test_modality_matched_fast_ecg_vs_slow_icu_priority_regime() -> None:
    """Verify fast 5-min ECG reads favor AI-Priority at rho0=0.95 while slow 60-min ICU favors clearance."""
    rng = np.random.default_rng(2027)
    n = 3000
    y = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.42, 0.25, 0.20, 0.09, 0.04])
    prio = 0.35 * y + rng.normal(0.0, 0.35, size=n)
    act = np.full(n, ACTION_ESCALATE, dtype=np.int64)
    ben_idx = np.where(y <= 2)[0]
    act[ben_idx[: int(0.22 * len(ben_idx))]] = ACTION_CLEAR
    s5_idx = np.where(y == 5)[0]
    act[s5_idx[: max(3, int(0.03 * len(s5_idx)))]] = ACTION_CLEAR

    ecg_cfg = make_cardiology_ecg_queue_config()
    des_ecg = simulate_mmc_clinical_shifts(
        act, y, ecg_cfg, rho0=0.95, n_shifts=60, shift_hours=48.0, warmup_hours=12.0,
        seed=2027, priority_scores=prio, discipline="priority", max_wait_buffer_k=10, diversion_delay_hours=1.5,
    )
    icu_cfg = QueueingConfig(num_servers_c=6, service_rate_mu=1.0)
    des_icu = simulate_mmc_clinical_shifts(
        act, y, icu_cfg, rho0=1.05, n_shifts=60, shift_hours=168.0, warmup_hours=48.0,
        seed=2027, priority_scores=prio, discipline="priority", max_wait_buffer_k=12, diversion_delay_hours=4.0,
    )
    assert des_ecg["des_net_qalys_saved_per_1000"] < 0.0
    assert des_icu["des_net_qalys_saved_per_1000"] > 0.0


def test_eicu_8fold_hospital_partition_disjointness() -> None:
    """Verify 8-fold eICU hospital rotation has 0 hospital/stay overlap and 100% OOD coverage."""
    import pandas as pd

    splits, _ = load_eicu_demo({}, seed=2027)
    keys = ("train", "cal", "test_id", "test_ood")
    all_h = np.concatenate([splits[k]["hospital_id"] for k in keys], axis=0)
    all_sid = np.concatenate([splits[k]["stay_id"] for k in keys], axis=0)
    hs = (
        pd.DataFrame({"h": all_h})
        .groupby("h")
        .size()
        .reset_index(name="n")
        .sort_values(["n", "h"], ascending=[False, True])
        .reset_index(drop=True)
    )
    h_to_fold = {int(r.h): (i % 8) for i, r in enumerate(hs.itertuples(index=False))}
    fold_vec = np.array([h_to_fold[int(h)] for h in all_h], dtype=np.int64)

    covered = np.zeros(len(all_h), dtype=np.int64)
    for f_ood in range(8):
        f_id = (f_ood - 1) % 8
        f_cal = {(f_ood - 2) % 8, (f_ood - 3) % 8}
        f_tr = {f for f in range(8) if f not in ({f_ood, f_id} | f_cal)}
        h_map = {}
        s_map = {}
        for nm, fset in (("train", f_tr), ("cal", f_cal), ("test_id", {f_id}), ("test_ood", {f_ood})):
            idx = np.where(np.isin(fold_vec, list(fset)))[0]
            h_map[nm] = all_h[idx]
            s_map[nm] = all_sid[idx]
            if nm == "test_ood":
                covered[idx] += 1
        assert _verify_disjoint_ids(h_map, f"h_f{f_ood}") == 0
        assert _verify_disjoint_ids(s_map, f"s_f{f_ood}") == 0
    assert np.all(covered == 1)


def test_zero_magic_constants_and_true_pop_em_monotonicity() -> None:
    """Verify exact k_min=2 1.5x ceilings, no tau_rf=0.45, Q1=25% scale alignment, and EM variance decay."""
    from src.conformal_minimax import estimate_em_label_shift_posteriors

    cal = MinimaxHarmConeCalibrator()
    assert cal.redflag_esc_threshold is None
    assert cal.studentize_pct == 25.0

    # Exact k_min=2 ceiling: n5=62 -> ceil_4dp(2/63) = 0.0318; 1.5x spacing -> 0.0477, 0.0716
    y_ptb = np.array([1] * 943 + [2] * 400 + [3] * 437 + [4] * 341 + [5] * 62, dtype=np.int64)
    al = compute_feasible_alphas(y_ptb, {2: 0.06, 3: 0.04, 4: 0.02, 5: 0.01}, cert_fraction=1.0)
    assert al[5] == 0.0318
    assert al[4] == 0.0477
    assert al[3] == 0.0716

    # True-population EM prior-ratio SD must decrease monotonically with m_target (15 -> 250)
    rng = np.random.default_rng(2027)
    pi_cal = np.array([0.45, 0.25, 0.16, 0.10, 0.04])
    pi_tgt = np.array([0.35, 0.20, 0.20, 0.15, 0.10])
    mus = np.eye(5) * 2.2
    y_c = rng.choice([1, 2, 3, 4, 5], size=2000, p=pi_cal)
    y_t = rng.choice([1, 2, 3, 4, 5], size=3000, p=pi_tgt)

    def _p(y_v: np.ndarray) -> np.ndarray:
        lg = mus[y_v - 1] + rng.normal(0.0, 0.9, size=(len(y_v), 5)) + np.log(pi_cal)[None, :]
        e = np.exp(lg - np.max(lg, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    p_c, p_t = _p(y_c), _p(y_t)
    sds = []
    for m_sz in (15, 60, 250):
        ests = []
        for _ in range(60):
            idx = rng.choice(len(y_t), size=m_sz, replace=False)
            _, pi_hat = estimate_em_label_shift_posteriors(y_c, p_t[idx], cal_probs=p_c)
            ests.append(pi_hat[4] / pi_cal[4])
        sds.append(float(np.std(ests)))
    assert sds[0] > sds[1] > sds[2]
