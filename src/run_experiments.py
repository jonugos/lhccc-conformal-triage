"""End-to-end experiment runner for NeurIPS 2027 LHC-CC v2 across 4 non-circular PhysioNet cohorts.

Phases:
0. Load & audit all 4 non-circular PhysioNet cohorts strictly read-only from shared cache.
1. Train predictors on 85% of D_train (holding out 15% D_val subset D_train for temperature & lambda
   tuning so 100% of D_cal remains untouched for exact split-conformal certification).
2. Evaluate 10 single-horizon methods across 10 ID/OOD cohort tasks (1,000-boot CIs & cohort queueing boot).
3. Evaluate M/M/c FIFO sweeps, break-even cost frontier, 200-shift FIFO DES validation, AND
   3-regime FIFO vs. AI-Priority queue phase transition across sub-capacity and surge overload (rho0 > 1).
4. Evaluate landmark-matched sequential optional-stopping at both strict ISO alpha_5^eff and relaxed 3.5%.
5. Evaluate EM-Weighted QALY-CRC small-batch sensitivity, 5-way score/cert ablation, true 0-parameter
   raw APACHE-IVa conformal shield, server pool sensitivity, and ONNX CPU + shield latency telemetry.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import yaml

from src.conformal_minimax import (
    MinimaxHarmConeCalibrator,
    beta_binomial_single_split_exceedance_prob,
    clopper_pearson_upper_bound,
    compute_covariate_shift_ks_audit,
    compute_feasible_alphas,
    estimate_em_label_shift_posteriors,
    evaluate_predictions,
    fit_temperature,
    mcnemar_benign_pvalue,
    paired_nmb_wilcoxon,
    route_barber_weighted_local_recalibration,
    route_em_weighted_qaly_crc,
    route_mondrian_conformal,
    route_qaly_crc,
    route_raw_scalar_conformal,
    route_s5_only_scp,
    route_scalar_bayes_cost,
    softmax_np,
    split_conformal_upper_pvalues,
    upper_cone_mass,
)
from src.data_pipeline import PAPER_ROOT, _verify_disjoint_ids, load_eicu_demo, prepare_and_audit_all
from src.models import (
    PROCESSED_DIR,
    train_and_benchmark_ptbxl,
    train_and_predict_eicu,
    train_and_predict_icu_gru,
)
from src.queueing_eval import (
    ACTION_CLEAR,
    ACTION_ESCALATE,
    QueueingConfig,
    bootstrap_queueing_qalys,
    compute_breakeven_hazard_multiplier,
    evaluate_queueing_economics,
    make_cardiology_ecg_queue_config,
    scale_queueing_hazard,
    simulate_mmc_clinical_shifts,
)


def _prevent_windows_sleep(enable: bool = True) -> None:
    try:
        flags = 0x80000003 if enable else 0x80000000
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def _task_qcfg(bkey: str, icu_qcfg: QueueingConfig, ecg_qcfg: QueueingConfig) -> QueueingConfig:
    """Return modality-matched QueueingConfig (Cardiology 5-min ECG for PTB-XL; ICU consult otherwise)."""
    return ecg_qcfg if "PTBXL" in str(bkey) else icu_qcfg


def _evaluate_cohort_bundle(
    name: str,
    val_logits: np.ndarray,
    val_y: np.ndarray,
    cal_logits: np.ndarray,
    cal_y: np.ndarray,
    test_logits: np.ndarray,
    test_y: np.ndarray,
    target_alphas: Dict[int, float],
    qcfg: QueueingConfig,
    rho0_list: Tuple[float, ...],
    seed: int = 2027,
) -> Tuple[dict, Dict[str, np.ndarray], np.ndarray]:
    """Evaluate all 10 single-horizon methods identically on one cohort task.

    Temperature T and minimax multipliers lambda* are fit strictly on (val_logits, val_y) subset D_train,
    leaving 100% of (cal_logits, cal_y) untouched for exact finite-sample conformal certification.
    """
    raw_test_p = softmax_np(test_logits, temp=1.0)
    temp = fit_temperature(val_logits, val_y)
    val_p = softmax_np(val_logits, temp=temp)
    cal_p = softmax_np(cal_logits, temp=temp)
    test_p = softmax_np(test_logits, temp=temp)

    alphas = compute_feasible_alphas(cal_y, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)

    act_uncal = np.where(np.argmax(raw_test_p, axis=-1) <= 1, ACTION_CLEAR, ACTION_ESCALATE)
    act_bayes = route_scalar_bayes_cost(test_p, qcfg, safety_multiplier=1.0)
    em_test_p, pi_em = estimate_em_label_shift_posteriors(cal_y, test_p, cal_probs=cal_p)
    act_em = route_scalar_bayes_cost(em_test_p, qcfg, safety_multiplier=1.0)
    act_s5 = route_s5_only_scp(cal_p, cal_y, test_p, alpha_5=alphas[5])
    act_qcrc, qaly_thr = route_qaly_crc(cal_p, cal_y, test_p, econ=qcfg, alpha_cones=alphas)
    act_em_qcrc, em_qcrc_info = route_em_weighted_qaly_crc(
        cal_p, cal_y, test_p, econ=qcfg, alpha_cones=alphas, target_batch_size=None, seed=seed
    )
    act_mond = route_mondrian_conformal(
        cal_p,
        cal_y,
        test_p,
        alpha_per_tier={1: 0.15, 2: 0.15, 3: alphas[3], 4: alphas[4], 5: alphas[5]},
    )

    cal_axis = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="axis_aligned", cert_mode="stratum_minimax", seed=seed
    ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
    act_axis = cal_axis.route_single_step(test_p)

    cal_post = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="posterior_ratio", cert_mode="pooled_cone", seed=seed
    ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
    act_post = cal_post.route_single_step(test_p)

    cal_minimax = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
    ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
    act_minimax = cal_minimax.route_single_step(test_p)

    method_actions: List[Tuple[str, np.ndarray]] = [
        ("Uncalibrated Argmax", act_uncal),
        ("Temp + BayesCost", act_bayes),
        ("EM Label-Shift Bayes", act_em),
        ("QALY-CRC", act_qcrc),
        ("EM-Weighted QALY-CRC", act_em_qcrc),
        ("S5-Only SCP", act_s5),
        ("Mondrian-CP", act_mond),
        ("Axis-Aligned Cone-CP", act_axis),
        ("Posterior-Ratio Cone-CP", act_post),
        ("Minimax LHC-CC (Ours)", act_minimax),
    ]

    rows = []
    act_dict: Dict[str, np.ndarray] = {}
    for m_lbl, m_act in method_actions:
        act_dict[m_lbl] = m_act
        met = asdict(evaluate_predictions(m_lbl, m_act, test_y, econ=qcfg, seed=seed))
        q_econ = evaluate_queueing_economics(m_act, test_y, qcfg, rho0_list=rho0_list)
        met["queueing_by_rho0"] = q_econ["by_rho0"]
        rows.append(met)

    all_esc = np.full_like(test_y, ACTION_ESCALATE)
    sig = {
        "wilcoxon_nmb_lhc_vs_qcrc": paired_nmb_wilcoxon(act_minimax, act_qcrc, test_y, econ=qcfg),
        "wilcoxon_nmb_lhc_vs_em_qcrc": paired_nmb_wilcoxon(act_minimax, act_em_qcrc, test_y, econ=qcfg),
        "wilcoxon_nmb_lhc_vs_mondrian": paired_nmb_wilcoxon(act_minimax, act_mond, test_y, econ=qcfg),
        "wilcoxon_nmb_lhc_vs_axis": paired_nmb_wilcoxon(act_minimax, act_axis, test_y, econ=qcfg),
        "wilcoxon_nmb_lhc_vs_post": paired_nmb_wilcoxon(act_minimax, act_post, test_y, econ=qcfg),
        "boot_queue90_lhc_vs_all_esc": bootstrap_queueing_qalys(act_minimax, all_esc, test_y, qcfg=qcfg, rho0=0.90, n_boot=1000, seed=seed),
        "boot_queue90_lhc_vs_axis": bootstrap_queueing_qalys(act_minimax, act_axis, test_y, qcfg=qcfg, rho0=0.90, n_boot=1000, seed=seed),
        "mcnemar_benign_lhc_vs_axis": mcnemar_benign_pvalue(act_minimax, act_axis, test_y),
        "mcnemar_benign_lhc_vs_mondrian": mcnemar_benign_pvalue(act_minimax, act_mond, test_y),
    }

    bundle = {
        "cohort": name,
        "meta": {
            "n_val": int(len(val_y)),
            "n_cal": int(len(cal_y)),
            "n_test": int(len(test_y)),
            "val_temperature": round(temp, 4),
            "alpha_cones": alphas,
            "used_external_tune": bool(cal_minimax.used_external_tune),
            "lambdas_star": [round(float(v), 4) for v in cal_minimax.lambdas_star],
            "em_estimated_s5_prior": round(float(pi_em[4]), 4),
            "true_test_s5_prior": round(float(np.mean(test_y == 5)), 4),
            "true_test_s4_prior": round(float(np.mean(test_y == 4)), 4),
            "qaly_crc_threshold": round(float(qaly_thr), 5),
            "em_qcrc_info": em_qcrc_info,
        },
        "rows": rows,
        "significance_pvalues": sig,
    }
    return bundle, act_dict, test_p


def run_queueing_study(
    tasks_probs_and_actions: Dict[str, Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]],
    qcfg: QueueingConfig,
    rho0_list: Tuple[float, ...],
    des_shifts: int,
    des_hours: float,
    des_warmup: float,
    seed: int = 2027,
) -> dict:
    """Run FIFO queueing sweeps, break-even curves, 200-shift FIFO DES, & 3-regime Priority/Overload DES."""
    rho_sweep_grid = [round(float(r), 3) for r in np.linspace(0.50, 0.98, 25)]
    c_clin_grid = [50, 85, 150, 250, 400, 600, 800, 1000, 1250, 1500]
    qaly_vec = np.array([float(qcfg.qaly_loss_by_tier[k]) for k in (1, 2, 3, 4, 5)], dtype=np.float64)

    sweep_methods = [
        "EM Label-Shift Bayes",
        "QALY-CRC",
        "EM-Weighted QALY-CRC",
        "Mondrian-CP",
        "Axis-Aligned Cone-CP",
        "Minimax LHC-CC (Ours)",
    ]

    rho_curves: Dict[str, dict] = {}
    breakeven_curves: Dict[str, dict] = {}
    for cname in ("Challenge2012_48h_OOD_Surgical", "Sepsis2019_6h_Prospective_OOD_Unit2"):
        y_te, act_map, _ = tasks_probs_and_actions[cname]
        rho_curves[cname] = {}
        breakeven_curves[cname] = {}
        for mname in sweep_methods:
            act = act_map[mname]
            q_sw = evaluate_queueing_economics(act, y_te, qcfg, rho0_list=rho_sweep_grid)
            rho_curves[cname][mname] = [
                q_sw["by_rho0"][f"{r:.2f}"]
                if f"{r:.2f}" in q_sw["by_rho0"]
                else evaluate_queueing_economics(act, y_te, qcfg, rho0_list=(r,))["by_rho0"][f"{r:.2f}"]
                for r in rho_sweep_grid
            ]
            harm_usd = np.array([qcfg.miss_harm_usd(int(t)) for t in y_te], dtype=np.float64)
            cl = act == ACTION_CLEAR
            nmb_list = []
            for c_val in c_clin_grid:
                base = float(c_val) + qcfg.eta_0 * harm_usd
                inc = np.where(cl, harm_usd, base)
                nmb_list.append({"c_clin_usd": float(c_val), "nmb_uncap_usd_per_case": float(np.mean(base - inc))})
            breakeven_curves[cname][mname] = {
                "breakeven_c_clin_usd": q_sw["uncapacitated"]["breakeven_c_clin_usd"],
                "curve": nmb_list,
            }

    ood_cohorts = (
        "Challenge2012_48h_OOD_Surgical",
        "eICU_6h_HGB_OOD_Hosp",
        "Sepsis2019_6h_Prospective_OOD_Unit2",
        "PTBXL_ECG_OOD_Site",
    )

    # 1. Paired FIFO DES validation on the 4 OOD cohorts across rho0 in {0.80, 0.90, 0.95}
    ecg_qcfg = make_cardiology_ecg_queue_config()
    des_validation: Dict[str, dict] = {}
    for cname in ood_cohorts:
        y_te, act_map, _ = tasks_probs_and_actions[cname]
        c_qcfg = _task_qcfg(cname, qcfg, ecg_qcfg)
        is_ecg = "PTBXL" in cname
        c_sh = 48.0 if is_ecg else des_hours
        c_wu = 12.0 if is_ecg else des_warmup
        des_validation[cname] = {}
        for mname in ("Axis-Aligned Cone-CP", "Minimax LHC-CC (Ours)"):
            act = act_map[mname]
            ana = evaluate_queueing_economics(act, y_te, c_qcfg, rho0_list=(0.80, 0.90, 0.95))["by_rho0"]
            des_rows = []
            for r0 in (0.80, 0.90, 0.95):
                d_res = simulate_mmc_clinical_shifts(
                    act,
                    y_te,
                    c_qcfg,
                    rho0=r0,
                    n_shifts=des_shifts,
                    shift_hours=c_sh,
                    warmup_hours=c_wu,
                    seed=seed,
                    discipline="fifo",
                )
                a_res = ana[f"{r0:.2f}"]
                des_rows.append(
                    {
                        "rho0": r0,
                        "analytical_wait_min": a_res["mean_wait_min"],
                        "des_wait_min": d_res["des_rule_mean_wait_min"],
                        "analytical_qalys_saved_1000": a_res["net_qalys_saved_per_1000"],
                        "des_qalys_saved_1000": d_res["des_net_qalys_saved_per_1000"],
                        "des_qalys_saved_mean_ci95": d_res["des_net_qalys_saved_mean_ci95"],
                        "des_qalys_saved_shift_pi95": d_res["des_net_qalys_saved_shift_pi95"],
                        "analytical_qaly_loss": a_res["qaly_loss_per_arrival"],
                        "des_qaly_loss": d_res["des_rule_qaly_loss_per_arrival"],
                    }
                )
            des_validation[cname][mname] = des_rows

    # 2. Three-Regime Study: FIFO vs. M/M/c/K Monitored-Buffer AI-Priority Across Sub-Capacity & Surge Overload
    priority_vs_overload: Dict[str, list] = {}
    po_cohorts = (
        "Challenge2012_48h_OOD_Surgical",
        "eICU_6h_HGB_OOD_Hosp",
        "eICU_APACHE_IVa_Readout_OOD",
        "Sepsis2019_6h_Prospective_OOD_Unit2",
        "PTBXL_ECG_OOD_Site",
    )
    for cname in po_cohorts:
        y_te, act_map, test_p = tasks_probs_and_actions[cname]
        c_qcfg = _task_qcfg(cname, qcfg, ecg_qcfg)
        is_ecg = "PTBXL" in cname
        c_sh = 48.0 if is_ecg else des_hours
        c_wu = 12.0 if is_ecg else des_warmup
        c_kw = 10 if is_ecg else 12
        c_div = 1.5 if is_ecg else 4.0
        act = act_map["Minimax LHC-CC (Ours)"]
        prio_scores = test_p @ qaly_vec
        q_esc = float(np.mean(act == ACTION_ESCALATE))
        rows_po = []
        for r0 in (0.75, 0.85, 0.95, 1.05, 1.15):
            d_fifo = simulate_mmc_clinical_shifts(
                act, y_te, c_qcfg, rho0=r0, n_shifts=120, shift_hours=c_sh, warmup_hours=c_wu,
                seed=seed, discipline="fifo", max_wait_buffer_k=None,
            )
            d_prio_mmck = simulate_mmc_clinical_shifts(
                act, y_te, c_qcfg, rho0=r0, n_shifts=120, shift_hours=c_sh, warmup_hours=c_wu,
                seed=seed, priority_scores=prio_scores, discipline="priority",
                max_wait_buffer_k=c_kw, diversion_delay_hours=c_div,
            )
            d_prio_unbuf = simulate_mmc_clinical_shifts(
                act, y_te, c_qcfg, rho0=r0, n_shifts=120, shift_hours=c_sh, warmup_hours=c_wu,
                seed=seed, priority_scores=prio_scores, discipline="priority", max_wait_buffer_k=None,
            )
            rows_po.append(
                {
                    "rho0": r0,
                    "q_esc": q_esc,
                    "rho_effective": r0 * q_esc,
                    "stability_ceiling": 1.0 / max(q_esc, 1e-6),
                    "fifo_qalys_saved_1000": d_fifo["des_net_qalys_saved_per_1000"],
                    "fifo_mean_ci95": d_fifo["des_net_qalys_saved_mean_ci95"],
                    "prio_qalys_saved_1000": d_prio_mmck["des_net_qalys_saved_per_1000"],
                    "prio_mean_ci95": d_prio_mmck["des_net_qalys_saved_mean_ci95"],
                    "prio_all_esc_block_prob": d_prio_mmck["des_all_esc_block_prob"],
                    "prio_rule_block_prob": d_prio_mmck["des_rule_block_prob"],
                    "unbuffered_prio_qalys_saved_1000": d_prio_unbuf["des_net_qalys_saved_per_1000"],
                    "fifo_all_esc_wait_min": d_fifo["des_all_esc_mean_wait_min"],
                    "fifo_rule_wait_min": d_fifo["des_rule_mean_wait_min"],
                    "prio_all_esc_wait_min": d_prio_mmck["des_all_esc_mean_wait_min"],
                    "prio_rule_wait_min": d_prio_mmck["des_rule_mean_wait_min"],
                }
            )
        priority_vs_overload[cname] = rows_po

    # 3. 2D Deterioration Hazard Sensitivity, Exact Break-Even Hazard, & Modality-Matched ECG Worklist
    hazard_sensitivity: Dict[str, dict] = {}
    for cname in po_cohorts:
        y_te, act_map, _ = tasks_probs_and_actions[cname]
        act = act_map["Minimax LHC-CC (Ours)"]
        is_ecg = "PTBXL" in cname
        base_cfg = ecg_qcfg if is_ecg else qcfg
        by_kappa: Dict[str, float] = {}
        for kap in (0.25, 0.50, 1.00, 2.00):
            q_k = scale_queueing_hazard(base_cfg, kap)
            by_kappa[f"{kap:.2f}x"] = float(
                evaluate_queueing_economics(act, y_te, q_k, rho0_list=(0.90,))["by_rho0"]["0.90"]["net_qalys_saved_per_1000"]
            )
        by_eta0: Dict[str, float] = {}
        for e0 in (0.02, 0.05, 0.15):
            q_e = scale_queueing_hazard(base_cfg, 1.0, eta_0=e0)
            by_eta0[f"{e0:.2f}"] = float(
                evaluate_queueing_economics(act, y_te, q_e, rho0_list=(0.90,))["by_rho0"]["0.90"]["net_qalys_saved_per_1000"]
            )
        be_haz = compute_breakeven_hazard_multiplier(act, y_te, base_cfg, rho0=0.90)
        hazard_sensitivity[cname] = {
            "profile": "cardiology_ecg_overread" if is_ecg else "icu_consult_stepdown",
            "num_servers_c": int(base_cfg.num_servers_c),
            "service_rate_mu": float(base_cfg.service_rate_mu),
            "clinician_review_cost_usd": float(base_cfg.clinician_review_cost_usd),
            "base_beta5_per_hr": float(base_cfg.beta_by_tier[5]),
            "qalys_rho90_by_hazard_scale": by_kappa,
            "qalys_rho90_by_eta0": by_eta0,
            **be_haz,
        }

    # Modality-matched Cardiology ECG Over-Read DES (PTB-XL OOD: c=2, mu=12/hr, c_clin=$25, K_wait=10, W_div=1.5h)
    y_ptb, act_map_ptb, test_p_ptb = tasks_probs_and_actions["PTBXL_ECG_OOD_Site"]
    act_ptb = act_map_ptb["Minimax LHC-CC (Ours)"]
    prio_ptb = test_p_ptb @ qaly_vec
    ecg_ana = evaluate_queueing_economics(act_ptb, y_ptb, ecg_qcfg, rho0_list=(0.80, 0.90, 0.95))["by_rho0"]
    ecg_des_rows = []
    for r0 in (0.75, 0.85, 0.90, 0.95, 1.05, 1.15):
        d_fifo_e = simulate_mmc_clinical_shifts(
            act_ptb, y_ptb, ecg_qcfg, rho0=r0, n_shifts=des_shifts, shift_hours=48.0, warmup_hours=12.0,
            seed=seed, discipline="fifo", max_wait_buffer_k=None,
        )
        d_prio_e = simulate_mmc_clinical_shifts(
            act_ptb, y_ptb, ecg_qcfg, rho0=r0, n_shifts=des_shifts, shift_hours=48.0, warmup_hours=12.0,
            seed=seed, priority_scores=prio_ptb, discipline="priority",
            max_wait_buffer_k=10, diversion_delay_hours=1.5,
        )
        ecg_des_rows.append(
            {
                "rho0": float(r0),
                "fifo_qalys_saved_1000": d_fifo_e["des_net_qalys_saved_per_1000"],
                "fifo_all_esc_wait_min": d_fifo_e["des_all_esc_mean_wait_min"],
                "fifo_rule_wait_min": d_fifo_e["des_rule_mean_wait_min"],
                "prio_qalys_saved_1000": d_prio_e["des_net_qalys_saved_per_1000"],
                "prio_all_esc_block_prob": d_prio_e["des_all_esc_block_prob"],
                "prio_rule_block_prob": d_prio_e["des_rule_block_prob"],
            }
        )

    return {
        "rho_sweep_grid": rho_sweep_grid,
        "c_clin_grid": c_clin_grid,
        "rho_curves": rho_curves,
        "breakeven_curves": breakeven_curves,
        "des_validation": des_validation,
        "priority_vs_overload_study": priority_vs_overload,
        "hazard_sensitivity_and_modality_audit": hazard_sensitivity,
        "cardiology_ecg_worklist_des": {
            "config": {
                "num_servers_c": int(ecg_qcfg.num_servers_c),
                "service_rate_mu": float(ecg_qcfg.service_rate_mu),
                "clinician_review_cost_usd": float(ecg_qcfg.clinician_review_cost_usd),
                "beta5_per_hr": float(ecg_qcfg.beta_by_tier[5]),
                "max_wait_buffer_k": 10,
                "diversion_delay_hours": 1.5,
            },
            "analytical_fifo_by_rho0": ecg_ana,
            "des_by_rho0": ecg_des_rows,
        },
    }


def _eval_seq_regime(
    val_p: np.ndarray,
    val_y: np.ndarray,
    cal_p: np.ndarray,
    cal_y: np.ndarray,
    te_p: np.ndarray,
    te_y: np.ndarray,
    landmarks_h: List[float],
    alphas: Dict[int, float],
    qcfg: QueueingConfig,
    seed: int = 2027,
) -> dict:
    modes = (
        ("naive_repeat", "Naive-Repeated-Seq"),
        ("bonferroni", "Bonferroni-Seq"),
        ("alpha_spending", "Alpha-Spending-Seq"),
        ("traj_infimum", "LHC-CC-Seq (Unscaled)"),
        ("studentized_infimum", "LHC-CC-Seq (Ours)"),
    )
    cal_seq = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
    ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)

    curves: Dict[str, List[dict]] = {lbl: [] for _, lbl in modes}
    t_total = cal_p.shape[1]
    for mode_key, label in modes:
        act_full, stops_full = cal_seq.evaluate_sequential(te_p, anytime_mode=mode_key)
        for sub_steps in range(1, t_total + 1):
            cleared_by_t = (act_full == ACTION_CLEAR) & (stops_full <= sub_steps)
            act_by_t = np.where(cleared_by_t, ACTION_CLEAR, ACTION_ESCALATE)
            stops_by_t = np.minimum(stops_full, sub_steps)
            m = evaluate_predictions(label, act_by_t, te_y, econ=qcfg, n_boot=300, seed=seed)
            mean_hr = float(np.mean([landmarks_h[s - 1] for s in stops_by_t]))
            clear_hrs = [landmarks_h[s - 1] for s, c_flag in zip(stops_by_t, cleared_by_t) if c_flag]
            mean_clear_hr = float(np.mean(clear_hrs)) if clear_hrs else float(landmarks_h[sub_steps - 1])
            curves[label].append(
                {
                    "step_count": sub_steps,
                    "landmark_hours": float(landmarks_h[sub_steps - 1]),
                    "r_s5": m.r_s5,
                    "r_s4": m.r_s4,
                    "r_s3": m.r_s3,
                    "eff_benign": m.eff_benign,
                    "mean_decision_hour": mean_hr,
                    "mean_clear_hour": mean_clear_hr,
                    "hours_saved_vs_horizon": float(landmarks_h[sub_steps - 1] - mean_hr),
                    "nmb_uncap": m.nmb_usd_per_case,
                }
            )
    return {
        "alpha_cones": alphas,
        "landmarks_h": landmarks_h,
        "curves": curves,
    }


def run_sequential_peeking_study(
    seq_cohorts: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[float]]],
    target_alphas: Dict[int, float],
    qcfg: QueueingConfig,
    seed: int = 2027,
) -> dict:
    """Landmark-matched sequential optional-stopping at both strict ISO alpha_5^eff and relaxed 3.5%."""
    out: Dict[str, dict] = {}
    relaxed_out: Dict[str, dict] = {}
    relaxed_alphas = {3: 0.070, 4: 0.050, 5: 0.035}

    for cname, (val_lg, val_y, cal_lg, cal_y, te_lg, te_y, landmarks_h) in seq_cohorts.items():
        temp = fit_temperature(val_lg[:, -1, :], val_y)
        val_p = softmax_np(val_lg, temp=temp)
        cal_p = softmax_np(cal_lg, temp=temp)
        te_p = softmax_np(te_lg, temp=temp)
        alphas = compute_feasible_alphas(cal_y, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)
        out[cname] = _eval_seq_regime(val_p, val_y, cal_p, cal_y, te_p, te_y, landmarks_h, alphas, qcfg, seed=seed)
        relaxed_out[cname] = _eval_seq_regime(
            val_p, val_y, cal_p, cal_y, te_p, te_y, landmarks_h, relaxed_alphas, qcfg, seed=seed
        )
        if cname == "Sepsis2019_OOD":
            cal_s = MinimaxHarmConeCalibrator(
                alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
            ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
            act_s, _ = cal_s.evaluate_sequential(te_p, anytime_mode="studentized_infimum")
            n5_s = int(np.sum(te_y == 5))
            k5_s = int(np.sum((act_s == ACTION_CLEAR) & (te_y == 5)))
            ci_s = stats.binomtest(k5_s, n5_s).proportion_ci(confidence_level=0.95)

            rng_loc = np.random.default_rng(seed)
            r5_loc, r4_loc, eff_loc = [], [], []
            for _ in range(30):
                perm = rng_loc.permutation(len(te_y))
                li, ei = perm[:400], perm[400:]
                p_pool = np.concatenate([cal_p, te_p[li]], axis=0)
                y_pool = np.concatenate([cal_y, te_y[li]], axis=0)
                cal_loc = MinimaxHarmConeCalibrator(
                    alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
                ).fit(p_pool, y_pool, tune_probs=val_p, tune_y_tier=val_y)
                ac_l, _ = cal_loc.evaluate_sequential(te_p[ei], anytime_mode="studentized_infimum")
                ye = te_y[ei]
                r5_loc.append(float(np.mean((ac_l == ACTION_CLEAR)[ye >= 5])))
                r4_loc.append(float(np.mean((ac_l == ACTION_CLEAR)[ye >= 4])))
                eff_loc.append(float(np.mean((ac_l == ACTION_CLEAR)[ye <= 2])))
            out["sepsis_ood_strict_shift_audit"] = {
                "s5_cleared_count": k5_s,
                "s5_total_count": n5_s,
                "r_s5_point": float(k5_s / max(n5_s, 1)),
                "r_s5_exact_ci95": [float(ci_s.low), float(ci_s.high)],
                "local_recal_n400": {
                    "n_local": 400,
                    "n_draws": 30,
                    "mean_r_s5": float(np.mean(r5_loc)),
                    "mean_r_s4": float(np.mean(r4_loc)),
                    "mean_eff_benign": float(np.mean(eff_loc)),
                },
            }
    out["relaxed_alpha035"] = relaxed_out
    return out


def run_eicu_8fold_hospital_rotation(
    eicu_splits: Dict[str, dict],
    target_alphas: Dict[int, float],
    qcfg: QueueingConfig,
    seed: int = 2027,
) -> dict:
    """8-fold cross-hospital out-of-hospital OOD rotation across all 186 eICU Demo hospitals."""
    split_keys = ("train", "cal", "test_id", "test_ood")
    all_x = np.concatenate([eicu_splits[k]["x_raw"] for k in split_keys], axis=0)
    all_y = np.concatenate([eicu_splits[k]["y_tier"] for k in split_keys], axis=0)
    all_y24 = np.concatenate([eicu_splits[k]["y_tier_24h"] for k in split_keys], axis=0)
    all_h = np.concatenate([eicu_splits[k]["hospital_id"] for k in split_keys], axis=0)
    all_sid = np.concatenate([eicu_splits[k]["stay_id"] for k in split_keys], axis=0)
    all_ap_f = np.concatenate([eicu_splits[k]["apache_feats"] for k in split_keys], axis=0)
    all_ap_m = np.concatenate([eicu_splits[k]["apache_mort_prob"] for k in split_keys], axis=0)
    all_ap_v = np.concatenate([eicu_splits[k]["apache_valid"] for k in split_keys], axis=0)

    df_h = pd.DataFrame({"h": all_h, "y": all_y})
    hs = df_h.groupby("h").agg(n=("y", "size")).reset_index().sort_values(["n", "h"], ascending=[False, True]).reset_index(drop=True)
    h_to_fold = {int(r.h): (i % 8) for i, r in enumerate(hs.itertuples(index=False))}
    fold_vec = np.array([h_to_fold[int(h)] for h in all_h], dtype=np.int64)

    eicu_methods = (
        "Uncalibrated Argmax",
        "EM Label-Shift Bayes",
        "QALY-CRC",
        "EM-Weighted QALY-CRC",
        "S5-Only SCP",
        "Mondrian-CP",
        "Axis-Aligned Cone-CP",
        "Fixed-QALY-LR + Stratum-Cert",
        "Minimax LHC-CC (Ours)",
    )
    ap_methods = eicu_methods + ("0-Param Raw APACHE-IVa",)

    eicu_acts = {m: np.zeros(len(all_y), dtype=np.int64) for m in eicu_methods}
    ap_mask_global = all_ap_v.copy()
    ap_y_global = all_y24[ap_mask_global]
    ap_fold_vec = fold_vec[ap_mask_global]
    ap_acts = {m: np.zeros(len(ap_y_global), dtype=np.int64) for m in ap_methods}

    eicu_a5_folds: List[float] = []
    eicu_a4_folds: List[float] = []
    eicu_a3_folds: List[float] = []
    ap_a5_folds: List[float] = []
    ap_a4_folds: List[float] = []
    ap_a3_folds: List[float] = []

    for f_ood in range(8):
        f_id = (f_ood - 1) % 8
        f_cal = {(f_ood - 2) % 8, (f_ood - 3) % 8}
        f_tr = {f for f in range(8) if f not in ({f_ood, f_id} | f_cal)}
        sp: Dict[str, dict] = {}
        h_check: Dict[str, np.ndarray] = {}
        sid_check: Dict[str, np.ndarray] = {}
        for nm, fset in (("train", f_tr), ("cal", f_cal), ("test_id", {f_id}), ("test_ood", {f_ood})):
            idx = np.where(np.isin(fold_vec, list(fset)))[0]
            h_check[nm] = all_h[idx]
            sid_check[nm] = all_sid[idx]
            sp[nm] = {
                "x_raw": all_x[idx],
                "y_tier": all_y[idx],
                "y_tier_24h": all_y24[idx],
                "apache_feats": all_ap_f[idx],
                "apache_mort_prob": all_ap_m[idx],
                "apache_valid": all_ap_v[idx],
            }
        _verify_disjoint_ids(h_check, f"eicu_8fold_hospitals_f{f_ood}")
        _verify_disjoint_ids(sid_check, f"eicu_8fold_stays_f{f_ood}")

        h_lg, y_val, ap_out = train_and_predict_eicu(sp, seed=seed + f_ood)

        ood_idx = np.where(fold_vec == f_ood)[0]
        t_e = fit_temperature(h_lg["val"], y_val)
        vp, cp, tp = softmax_np(h_lg["val"], t_e), softmax_np(h_lg["cal"], t_e), softmax_np(h_lg["test_ood"], t_e)
        cy = sp["cal"]["y_tier"]
        al = compute_feasible_alphas(cy, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)
        eicu_a5_folds.append(float(al[5]))
        eicu_a4_folds.append(float(al[4]))
        eicu_a3_folds.append(float(al[3]))

        eicu_acts["Uncalibrated Argmax"][ood_idx] = np.where(np.argmax(softmax_np(h_lg["test_ood"], 1.0), axis=-1) <= 1, ACTION_CLEAR, ACTION_ESCALATE)
        em_tp_e, _ = estimate_em_label_shift_posteriors(cy, tp, cal_probs=cp)
        eicu_acts["EM Label-Shift Bayes"][ood_idx] = route_scalar_bayes_cost(em_tp_e, qcfg, safety_multiplier=1.0)
        eicu_acts["QALY-CRC"][ood_idx], _ = route_qaly_crc(cp, cy, tp, qcfg, alpha_cones=al)
        eicu_acts["EM-Weighted QALY-CRC"][ood_idx], _ = route_em_weighted_qaly_crc(cp, cy, tp, qcfg, alpha_cones=al, target_batch_size=None, seed=seed + f_ood)
        eicu_acts["S5-Only SCP"][ood_idx] = route_s5_only_scp(cp, cy, tp, alpha_5=al[5])
        eicu_acts["Mondrian-CP"][ood_idx] = route_mondrian_conformal(
            cp, cy, tp, {1: 0.15, 2: 0.15, 3: al[3], 4: al[4], 5: al[5]}
        )
        eicu_acts["Axis-Aligned Cone-CP"][ood_idx] = MinimaxHarmConeCalibrator(
            al, score_mode="axis_aligned", cert_mode="stratum_minimax", seed=seed + f_ood
        ).fit(cp, cy, vp, y_val).route_single_step(tp)
        eicu_acts["Fixed-QALY-LR + Stratum-Cert"][ood_idx] = MinimaxHarmConeCalibrator(
            al, score_mode="fixed_qaly_lr", cert_mode="stratum_minimax", seed=seed + f_ood
        ).fit(cp, cy, vp, y_val).route_single_step(tp)
        eicu_acts["Minimax LHC-CC (Ours)"][ood_idx] = MinimaxHarmConeCalibrator(
            al, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed + f_ood
        ).fit(cp, cy, vp, y_val).route_single_step(tp)

        ap_ood_idx = np.where(ap_fold_vec == f_ood)[0]
        t_a = fit_temperature(ap_out["val"]["logits"], ap_out["val"]["y_tier"])
        vpa = softmax_np(ap_out["val"]["logits"], t_a)
        cpa = softmax_np(ap_out["cal"]["logits"], t_a)
        tpa = softmax_np(ap_out["test_ood"]["logits"], t_a)
        cya, vya = ap_out["cal"]["y_tier"], ap_out["val"]["y_tier"]
        ala = compute_feasible_alphas(cya, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)
        ap_a5_folds.append(float(ala[5]))
        ap_a4_folds.append(float(ala[4]))
        ap_a3_folds.append(float(ala[3]))

        ap_acts["Uncalibrated Argmax"][ap_ood_idx] = np.where(np.argmax(softmax_np(ap_out["test_ood"]["logits"], 1.0), axis=-1) <= 1, ACTION_CLEAR, ACTION_ESCALATE)
        em_tpa, _ = estimate_em_label_shift_posteriors(cya, tpa, cal_probs=cpa)
        ap_acts["EM Label-Shift Bayes"][ap_ood_idx] = route_scalar_bayes_cost(em_tpa, qcfg, safety_multiplier=1.0)
        ap_acts["QALY-CRC"][ap_ood_idx], _ = route_qaly_crc(cpa, cya, tpa, qcfg, alpha_cones=ala)
        ap_acts["EM-Weighted QALY-CRC"][ap_ood_idx], _ = route_em_weighted_qaly_crc(cpa, cya, tpa, qcfg, alpha_cones=ala, target_batch_size=None, seed=seed + f_ood)
        ap_acts["S5-Only SCP"][ap_ood_idx] = route_s5_only_scp(cpa, cya, tpa, alpha_5=ala[5])
        ap_acts["Mondrian-CP"][ap_ood_idx] = route_mondrian_conformal(
            cpa, cya, tpa, {1: 0.15, 2: 0.15, 3: ala[3], 4: ala[4], 5: ala[5]}
        )
        ap_acts["Axis-Aligned Cone-CP"][ap_ood_idx] = MinimaxHarmConeCalibrator(
            ala, score_mode="axis_aligned", cert_mode="stratum_minimax", seed=seed + f_ood
        ).fit(cpa, cya, vpa, vya).route_single_step(tpa)
        ap_acts["Fixed-QALY-LR + Stratum-Cert"][ap_ood_idx] = MinimaxHarmConeCalibrator(
            ala, score_mode="fixed_qaly_lr", cert_mode="stratum_minimax", seed=seed + f_ood
        ).fit(cpa, cya, vpa, vya).route_single_step(tpa)
        ap_acts["Minimax LHC-CC (Ours)"][ap_ood_idx] = MinimaxHarmConeCalibrator(
            ala, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed + f_ood
        ).fit(cpa, cya, vpa, vya).route_single_step(tpa)
        ap_acts["0-Param Raw APACHE-IVa"][ap_ood_idx] = route_raw_scalar_conformal(
            ap_out["cal"]["raw_mort"], cya, ap_out["test_ood"]["raw_mort"], alpha_cones=ala
        )

    def _summarize(acts_map: Dict[str, np.ndarray], yv: np.ndarray, a5_list: List[float], a4_list: List[float], a3_list: List[float]) -> dict:
        n5 = int(np.sum(yv == 5))
        ma5, ma4, ma3 = float(np.mean(a5_list)), float(np.mean(a4_list)), float(np.mean(a3_list))
        rows = []
        for mname, ac in acts_map.items():
            cl = ac == ACTION_CLEAR
            k5 = int(np.sum(cl[yv == 5]))
            r5 = float(np.mean(cl[yv >= 5]))
            r4 = float(np.mean(cl[yv >= 4]))
            r3 = float(np.mean(cl[yv >= 3]))
            ev = evaluate_predictions(mname, ac, yv, econ=qcfg, n_boot=500, seed=seed)
            q90 = evaluate_queueing_economics(ac, yv, qcfg, rho0_list=(0.90,))["by_rho0"]["0.90"]["net_qalys_saved_per_1000"]
            rows.append(
                {
                    "method": mname,
                    "s5_misses": k5,
                    "s5_total": n5,
                    "r_s5": r5,
                    "r_s5_ub95": clopper_pearson_upper_bound(k5, n5, confidence=0.95),
                    "r_s4": r4,
                    "r_s3": r3,
                    "worst_cone_ratio": float(max(r5 / ma5, r4 / ma4, r3 / ma3)),
                    "eff_benign": float(np.mean(cl[yv <= 2])),
                    "eff_benign_ci": list(ev.eff_benign_ci),
                    "qalys_saved_1000_rho90": float(q90),
                }
            )
        return {
            "n_stays": int(len(yv)),
            "n_hospitals": int(len(hs)),
            "n_s5": n5,
            "mean_alpha5_eff": ma5,
            "mean_alpha4_eff": ma4,
            "mean_alpha3_eff": ma3,
            "rows": rows,
        }

    return {
        "eicu_6h_all_186_hospitals": _summarize(eicu_acts, all_y, eicu_a5_folds, eicu_a4_folds, eicu_a3_folds),
        "apache_24h_all_hospitals": _summarize(ap_acts, ap_y_global, ap_a5_folds, ap_a4_folds, ap_a3_folds),
    }


def run_ablations_and_em_sensitivity(
    cohort_inputs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    eicu_apache: Dict[str, dict],
    ptb_tel: dict,
    target_alphas: Dict[int, float],
    qcfg: QueueingConfig,
    eicu_splits: Dict[str, dict] | None = None,
    seed: int = 2027,
) -> dict:
    """Run EM-Weighted QALY-CRC batch sensitivity, 5-way ablation, 0-param raw APACHE shield, c-sweep, & latency."""
    rng = np.random.default_rng(seed)
    ecg_qcfg = make_cardiology_ecg_queue_config()
    em_sensitivity: Dict[str, dict] = {}
    batch_sizes = [15, 30, 60, 120, 250]

    for cname in ("Challenge2012_48h_OOD_Surgical", "eICU_6h_HGB_OOD_Hosp", "Sepsis2019_6h_Prospective_OOD_Unit2", "PTBXL_ECG_OOD_Site"):
        val_lg, val_y, cal_lg, cal_y, te_lg, te_y = cohort_inputs[cname]
        c_qcfg = _task_qcfg(cname, qcfg, ecg_qcfg)
        temp = fit_temperature(val_lg, val_y)
        val_p = softmax_np(val_lg, temp=temp)
        cal_p = softmax_np(cal_lg, temp=temp)
        te_p = softmax_np(te_lg, temp=temp)
        alphas = compute_feasible_alphas(cal_y, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)

        cal_lhc = MinimaxHarmConeCalibrator(
            alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
        ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
        act_lhc = cal_lhc.route_single_step(te_p)
        m_lhc = evaluate_predictions("Minimax LHC-CC (m_target=0)", act_lhc, te_y, econ=c_qcfg, n_boot=200, seed=seed)

        counts_c = np.bincount(cal_y - 1, minlength=5).astype(np.float64)
        pi_cal_c = (counts_c + 1.0) / (np.sum(counts_c) + 5.0)
        norm_q = np.array(
            [0.0, 0.0, float(c_qcfg.qaly_loss_by_tier[3]), float(c_qcfg.qaly_loss_by_tier[4]), float(c_qcfg.qaly_loss_by_tier[5])],
            dtype=np.float64,
        )
        norm_q /= max(norm_q[-1], 1e-8)
        cal_losses_c = np.where(cal_y >= 3, c_qcfg.normalized_qaly_loss(cal_y), 0.0)

        batch_rows = []
        for m_sz in batch_sizes:
            if m_sz >= len(te_y):
                continue
            act_part, info_part = route_em_weighted_qaly_crc(
                cal_p, cal_y, te_p, econ=c_qcfg, alpha_cones=alphas, target_batch_size=m_sz, seed=seed
            )
            m_part = evaluate_predictions(f"EM-WCRC_m{m_sz}", act_part, te_y, econ=c_qcfg, n_boot=200, seed=seed)

            # Evaluate each small clinic's fitted threshold theta(X_1:m) on TRUE target population (te_p, te_y)
            clinic_r5, clinic_r4, clinic_r3, clinic_wcone, pi5_ratios = [], [], [], [], []
            for _ in range(200):
                idx_u = rng.choice(len(te_y), size=m_sz, replace=False)
                _, pi_tgt = estimate_em_label_shift_posteriors(cal_y, te_p[idx_u], cal_probs=cal_p)
                pi5_ratios.append(float(pi_tgt[4] / pi_cal_c[4]))
                ratio = np.clip(pi_tgt / pi_cal_c, 1e-3, 50.0)
                w_cal = ratio[cal_y - 1]
                w_max = float(np.max(ratio))
                em_cal_p = cal_p * ratio[None, :]
                em_cal_p /= np.maximum(np.sum(em_cal_p, axis=1, keepdims=True), 1e-8)
                em_te_p = te_p * ratio[None, :]
                em_te_p /= np.maximum(np.sum(em_te_p, axis=1, keepdims=True), 1e-8)
                cal_sc = em_cal_p @ norm_q
                te_sc = em_te_p @ norm_q
                budget = sum(norm_q[k - 1] * pi_tgt[k - 1] * alphas[k] for k in (3, 4, 5))
                budget = max(float(budget), w_max / (float(np.sum(w_cal)) + w_max) + 1e-6)
                order = np.argsort(cal_sc, kind="mergesort")
                sorted_s = cal_sc[order]
                cum_w_loss = np.cumsum(w_cal[order] * cal_losses_c[order])
                risk_curve = (cum_w_loss + w_max) / (float(np.sum(w_cal)) + w_max)
                valid = np.where(risk_curve <= budget + 1e-12)[0]
                theta = -1.0 if len(valid) == 0 else float(sorted_s[int(valid[-1])])
                cl = te_sc <= theta
                r5_v = float(np.mean(cl[te_y >= 5]))
                r4_v = float(np.mean(cl[te_y >= 4]))
                r3_v = float(np.mean(cl[te_y >= 3]))
                clinic_r5.append(r5_v)
                clinic_r4.append(r4_v)
                clinic_r3.append(r3_v)
                clinic_wcone.append(max(r5_v / alphas[5], r4_v / alphas[4], r3_v / alphas[3]))

            r5_arr = np.asarray(clinic_r5, dtype=np.float64)
            r4_arr = np.asarray(clinic_r4, dtype=np.float64)
            wc_arr = np.asarray(clinic_wcone, dtype=np.float64)
            batch_rows.append(
                {
                    "m_target": m_sz,
                    "r_s5_pooled": m_part.r_s5,
                    "r_s4_pooled": m_part.r_s4,
                    "eff_benign_pooled": m_part.eff_benign,
                    "theta_std": info_part["theta_std"],
                    "pi_em_s5_std": info_part["pi_em_s5_std"],
                    "pi5_ratio_sd": float(np.std(pi5_ratios)),
                    "clinic_r5_mean": float(np.mean(r5_arr)),
                    "clinic_r5_p95": float(np.percentile(r5_arr, 95)),
                    "clinic_r5_breach_prob": float(np.mean(r5_arr > alphas[5] + 1e-9)),
                    "clinic_r4_breach_prob": float(np.mean(r4_arr > alphas[4] + 1e-9)),
                    "clinic_cone_breach_prob": float(np.mean(wc_arr > 1.0 + 1e-9)),
                    "clinic_worst_cone_p95": float(np.percentile(wc_arr, 95)),
                }
            )

        act_full, _ = route_em_weighted_qaly_crc(
            cal_p, cal_y, te_p, econ=c_qcfg, alpha_cones=alphas, target_batch_size=None, seed=seed
        )
        m_full = evaluate_predictions("EM-WCRC_full", act_full, te_y, econ=c_qcfg, n_boot=200, seed=seed)
        wc_full = max(m_full.r_s5 / alphas[5], m_full.r_s4 / alphas[4], m_full.r_s3 / alphas[3])
        batch_rows.append(
            {
                "m_target": int(len(te_y)),
                "r_s5_pooled": m_full.r_s5,
                "r_s4_pooled": m_full.r_s4,
                "eff_benign_pooled": m_full.eff_benign,
                "theta_std": 0.0,
                "pi_em_s5_std": 0.0,
                "pi5_ratio_sd": 0.0,
                "clinic_r5_mean": m_full.r_s5,
                "clinic_r5_p95": m_full.r_s5,
                "clinic_r5_breach_prob": float(m_full.r_s5 > alphas[5] + 1e-9),
                "clinic_r4_breach_prob": float(m_full.r_s4 > alphas[4] + 1e-9),
                "clinic_cone_breach_prob": float(wc_full > 1.0 + 1e-9),
                "clinic_worst_cone_p95": float(wc_full),
            }
        )

        em_sensitivity[cname] = {
            "alpha_cones": alphas,
            "minimax_lhc_cc": {
                "r_s5": m_lhc.r_s5,
                "r_s4": m_lhc.r_s4,
                "r_s3": m_lhc.r_s3,
                "eff_benign": m_lhc.eff_benign,
            },
            "em_weighted_qcrc_by_m": batch_rows,
        }

    # 2. 7-Way Score & Certification Factorial Ablation on C12 OOD, Sepsis OOD, PTB-XL ID, & PTB-XL OOD
    score_cert_ablation: Dict[str, list] = {}
    for cname in ("Challenge2012_48h_OOD_Surgical", "Sepsis2019_6h_Prospective_OOD_Unit2", "PTBXL_ECG_ID", "PTBXL_ECG_OOD_Site"):
        val_lg, val_y, cal_lg, cal_y, te_lg, te_y = cohort_inputs[cname]
        c_qcfg = _task_qcfg(cname, qcfg, ecg_qcfg)
        temp = fit_temperature(val_lg, val_y)
        val_p = softmax_np(val_lg, temp=temp)
        cal_p = softmax_np(cal_lg, temp=temp)
        te_p = softmax_np(te_lg, temp=temp)
        alphas = compute_feasible_alphas(cal_y, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)

        ab_rows = []
        act_mond = route_mondrian_conformal(
            cal_p, cal_y, te_p, alpha_per_tier={1: 0.15, 2: 0.15, 3: alphas[3], 4: alphas[4], 5: alphas[5]}
        )
        m_mond = asdict(evaluate_predictions("Mondrian-CP", act_mond, te_y, econ=c_qcfg, n_boot=300, seed=seed))
        m_mond["q_rho90"] = evaluate_queueing_economics(act_mond, te_y, c_qcfg, rho0_list=(0.90,))["by_rho0"]["0.90"]
        ab_rows.append(m_mond)

        configs = (
            ("axis_aligned", "stratum_minimax", "Axis-Aligned Cone-CP"),
            ("posterior_ratio", "pooled_cone", "Posterior-Ratio Cone-CP (v1 Pooled)"),
            ("minimax_lr", "pooled_cone", "Minimax-LR + Pooled-Cone"),
            ("posterior_ratio", "stratum_minimax", "Posterior-Ratio + Stratum-Cert"),
            ("fixed_qaly_lr", "stratum_minimax", "Fixed-QALY-LR + Stratum-Cert"),
            ("minimax_lr", "stratum_minimax", "Minimax LHC-CC (Ours)"),
        )
        for smode, cmode, lbl in configs:
            cal_obj = MinimaxHarmConeCalibrator(
                alpha_cones=alphas, score_mode=smode, cert_mode=cmode, seed=seed
            ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
            act_c = cal_obj.route_single_step(te_p)
            met = asdict(evaluate_predictions(lbl, act_c, te_y, econ=c_qcfg, n_boot=300, seed=seed))
            met["q_rho90"] = evaluate_queueing_economics(act_c, te_y, c_qcfg, rho0_list=(0.90,))["by_rho0"]["0.90"]
            ab_rows.append(met)
        score_cert_ablation[cname] = ab_rows

    # 2b. 50-Split Stratified Cal/ID Stability & Exact Beta-Binomial Audit (Upgrade A2)
    beta_binomial_audit: Dict[str, dict] = {}
    id_tasks = (
        "Challenge2012_48h_ID",
        "eICU_6h_HGB_ID",
        "eICU_APACHE_IVa_Readout_ID",
        "Sepsis2019_6h_Prospective_ID",
        "PTBXL_ECG_ID",
    )
    rng_bb = np.random.default_rng(seed)
    for cname in id_tasks:
        val_lg, val_y, cal_lg, cal_y, te_lg, te_y = cohort_inputs[cname]
        temp = fit_temperature(val_lg, val_y)
        val_p = softmax_np(val_lg, temp=temp)
        cal_p = softmax_np(cal_lg, temp=temp)
        te_p = softmax_np(te_lg, temp=temp)
        alphas = compute_feasible_alphas(cal_y, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)
        cal_ref = MinimaxHarmConeCalibrator(
            alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
        ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
        pool_p = np.concatenate([cal_p, te_p], axis=0)
        pool_y = np.concatenate([cal_y, te_y], axis=0)
        sc_pool = cal_ref._score_with_params(pool_p, 5, cal_ref.lambdas_star)
        q5_pool = upper_cone_mass(pool_p, 5)
        r5_l, r4_l, r3_l, eff_l = [], [], [], []
        for _ in range(50):
            c_idx, t_idx = [], []
            for tr in (1, 2, 3, 4, 5):
                ids = np.where(pool_y == tr)[0]
                perm = rng_bb.permutation(ids)
                n_c_tr = int(np.sum(cal_y == tr))
                c_idx.extend(perm[:n_c_tr].tolist())
                t_idx.extend(perm[n_c_tr:].tolist())
            ci_a = np.array(c_idx, dtype=np.int64)
            ti_a = np.array(t_idx, dtype=np.int64)
            p_str = {y_s: split_conformal_upper_pvalues(sc_pool[ci_a][pool_y[ci_a] == y_s], sc_pool[ti_a]) for y_s in (3, 4, 5)}
            ok = np.ones(len(ti_a), dtype=bool)
            if cal_ref.redflag_esc_threshold is not None:
                ok &= q5_pool[ti_a] < cal_ref.redflag_esc_threshold
            for k in (3, 4, 5):
                ok &= np.max(np.stack([p_str[y_s] for y_s in (3, 4, 5) if y_s >= k], axis=0), axis=0) <= alphas[k]
            yt = pool_y[ti_a]
            r5_l.append(float(np.mean(ok[yt >= 5])))
            r4_l.append(float(np.mean(ok[yt >= 4])))
            r3_l.append(float(np.mean(ok[yt >= 3])))
            eff_l.append(float(np.mean(ok[yt <= 2])))
        n_cal_5 = int(np.sum(cal_y == 5))
        n_test_5 = int(np.sum(te_y == 5))
        beta_binomial_audit[cname] = {
            "alpha_cones": alphas,
            "n_cal_s5": n_cal_5,
            "n_test_s5": n_test_5,
            "mean_r_s5": float(np.mean(r5_l)),
            "sd_r_s5": float(np.std(r5_l, ddof=1)),
            "mean_r_s4": float(np.mean(r4_l)),
            "mean_r_s3": float(np.mean(r3_l)),
            "mean_eff_benign": float(np.mean(eff_l)),
            "emp_single_split_s5_exceed_prob": float(np.mean(np.array(r5_l) > alphas[5] + 1e-9)),
            "theory_betabinom_s5_exceed_prob": beta_binomial_single_split_exceedance_prob(n_cal_5, n_test_5, alphas[5]),
        }

    # 2c. Class-Conditional Covariate-Shift KS Audit & Barber Local Recalibration (Upgrade D)
    covariate_shift_and_local_recal: Dict[str, dict] = {}
    rng_loc = np.random.default_rng(seed)
    for cname in ("Challenge2012_48h_OOD_Surgical", "eICU_6h_HGB_OOD_Hosp", "Sepsis2019_6h_Prospective_OOD_Unit2", "PTBXL_ECG_OOD_Site"):
        val_lg, val_y, cal_lg, cal_y, te_lg, te_y = cohort_inputs[cname]
        temp = fit_temperature(val_lg, val_y)
        val_p = softmax_np(val_lg, temp=temp)
        cal_p = softmax_np(cal_lg, temp=temp)
        te_p = softmax_np(te_lg, temp=temp)
        alphas = compute_feasible_alphas(cal_y, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)
        cal_lhc = MinimaxHarmConeCalibrator(
            alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
        ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
        sc_cal = cal_lhc._score_with_params(cal_p, 5, cal_lhc.lambdas_star)
        sc_ood = cal_lhc._score_with_params(te_p, 5, cal_lhc.lambdas_star)
        ks_info = compute_covariate_shift_ks_audit(sc_cal, cal_y, sc_ood, te_y)

        recal_rows = []
        for n_loc in (0, 150, 400, 800):
            if n_loc >= int(0.6 * len(te_y)):
                continue
            if n_loc == 0:
                act0 = cal_lhc.route_single_step(te_p)
                cl0 = act0 == ACTION_CLEAR
                recal_rows.append(
                    {
                        "n_local": 0,
                        "r_s5": float(np.mean(cl0[te_y >= 5])),
                        "r_s4": float(np.mean(cl0[te_y >= 4])),
                        "r_s3": float(np.mean(cl0[te_y >= 3])),
                        "eff_benign": float(np.mean(cl0[te_y <= 2])),
                    }
                )
            else:
                r5s, r4s, r3s, effs = [], [], [], []
                for _ in range(30):
                    perm = rng_loc.permutation(len(te_y))
                    li, ei = perm[:n_loc], perm[n_loc:]
                    act_l = route_barber_weighted_local_recalibration(
                        cal_lhc, cal_p, cal_y, te_p[li], te_y[li], te_p[ei], tau_prior=15.0
                    )
                    cl_l = act_l == ACTION_CLEAR
                    ye = te_y[ei]
                    r5s.append(float(np.mean(cl_l[ye >= 5])))
                    r4s.append(float(np.mean(cl_l[ye >= 4])))
                    r3s.append(float(np.mean(cl_l[ye >= 3])))
                    effs.append(float(np.mean(cl_l[ye <= 2])))
                recal_rows.append(
                    {
                        "n_local": int(n_loc),
                        "r_s5": float(np.mean(r5s)),
                        "r_s4": float(np.mean(r4s)),
                        "r_s3": float(np.mean(r3s)),
                        "eff_benign": float(np.mean(effs)),
                    }
                )
        covariate_shift_and_local_recal[cname] = {
            "alpha_cones": alphas,
            "ks_shift_audit": ks_info,
            "local_recalibration": recal_rows,
        }

    # 3. True 0-Parameter Raw APACHE-IVa Conformal Shield (zero train split, zero fitted weights)
    ap_cal_y = eicu_apache["cal"]["y_tier"]
    ap_cal_raw = eicu_apache["cal"]["raw_mort"]
    ap_alphas = compute_feasible_alphas(ap_cal_y, target_alphas, active_cones=(3, 4, 5), cert_fraction=1.0)
    zero_param_apache: Dict[str, dict] = {"alpha_cones": ap_alphas}
    for sp_key, lbl in (("test_id", "ID"), ("test_ood", "OOD")):
        te_raw = eicu_apache[sp_key]["raw_mort"]
        te_y_ap = eicu_apache[sp_key]["y_tier"]
        act_raw = route_raw_scalar_conformal(ap_cal_raw, ap_cal_y, te_raw, alpha_cones=ap_alphas)
        met = asdict(evaluate_predictions(f"0-Param Raw APACHE-IVa ({lbl})", act_raw, te_y_ap, econ=qcfg, n_boot=300, seed=seed))
        met["q_rho90"] = evaluate_queueing_economics(act_raw, te_y_ap, qcfg, rho0_list=(0.90,))["by_rho0"]["0.90"]
        zero_param_apache[lbl] = met

    # 4. Queueing Server Pool Size Sensitivity c in {4, 6, 10} on Challenge 2012 OOD at rho0 = 0.90
    val_lg, val_y, cal_lg, cal_y, te_lg, te_y = cohort_inputs["Challenge2012_48h_OOD_Surgical"]
    temp = fit_temperature(val_lg, val_y)
    val_p, cal_p, te_p = softmax_np(val_lg, temp=temp), softmax_np(cal_lg, temp=temp), softmax_np(te_lg, temp=temp)
    alphas = compute_feasible_alphas(cal_y, target_alphas, cert_fraction=1.0)
    cal_lhc = MinimaxHarmConeCalibrator(
        alpha_cones=alphas, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
    ).fit(cal_p, cal_y, tune_probs=val_p, tune_y_tier=val_y)
    act_c12 = cal_lhc.route_single_step(te_p)
    server_sensitivity = []
    for c_num in (4, 6, 10):
        q_c = QueueingConfig(
            num_servers_c=c_num,
            service_rate_mu=qcfg.service_rate_mu,
            beta_by_tier=qcfg.beta_by_tier,
            eta_0=qcfg.eta_0,
            qaly_loss_by_tier=qcfg.qaly_loss_by_tier,
            v_qaly_usd=qcfg.v_qaly_usd,
            clinician_review_cost_usd=qcfg.clinician_review_cost_usd,
        )
        res_c = evaluate_queueing_economics(act_c12, te_y, q_c, rho0_list=(0.90,))["by_rho0"]["0.90"]
        res_c["num_servers_c"] = c_num
        server_sensitivity.append(res_c)

    # 5. CPU Shield Latency Telemetry on PTB-XL OOD
    val_lg_p, val_y_p, cal_lg_p, cal_y_p, te_lg_p, _ = cohort_inputs["PTBXL_ECG_OOD_Site"]
    temp_p = fit_temperature(val_lg_p, val_y_p)
    val_pp, cal_pp, te_pp = softmax_np(val_lg_p, temp=temp_p), softmax_np(cal_lg_p, temp=temp_p), softmax_np(te_lg_p, temp=temp_p)
    ap_ptb = compute_feasible_alphas(cal_y_p, target_alphas, cert_fraction=1.0)
    cal_shield = MinimaxHarmConeCalibrator(
        alpha_cones=ap_ptb, score_mode="minimax_lr", cert_mode="stratum_minimax", seed=seed
    ).fit(cal_pp, cal_y_p, tune_probs=val_pp, tune_y_tier=val_y_p)
    sample = te_pp[:1]
    for _ in range(100):
        _ = cal_shield.route_single_step(sample)
    shield_ms = []
    for _ in range(2000):
        t0 = time.perf_counter()
        _ = cal_shield.route_single_step(sample)
        shield_ms.append((time.perf_counter() - t0) * 1000.0)
    s50 = float(np.percentile(shield_ms, 50))
    s95 = float(np.percentile(shield_ms, 95))

    eicu_8fold = (
        run_eicu_8fold_hospital_rotation(eicu_splits, target_alphas, qcfg=qcfg, seed=seed)
        if eicu_splits is not None
        else {}
    )

    return {
        "em_weighted_sensitivity": em_sensitivity,
        "score_cert_ablation": score_cert_ablation,
        "beta_binomial_stability_audit": beta_binomial_audit,
        "covariate_shift_and_local_recal": covariate_shift_and_local_recal,
        "eicu_8fold_all_hospitals_ood": eicu_8fold,
        "zero_param_raw_apache_shield": zero_param_apache,
        "server_pool_sensitivity_c12_ood_rho90": server_sensitivity,
        "latency": {
            "minimax_shield_p50_ms": round(s50, 4),
            "minimax_shield_p95_ms": round(s95, 4),
            "ptbxl_resnet1d": ptb_tel,
            "ptbxl_end_to_end_onnx_cpu_p50_ms": round(float(ptb_tel["onnx_cpu_p50_ms"] + s50), 3),
            "ptbxl_end_to_end_onnx_cpu_p95_ms": round(float(ptb_tel["onnx_cpu_p95_ms"] + s95), 3),
        },
    }


def _write_summary_markdown(
    out_dir: Path,
    audit: dict,
    main_bench: dict,
    queue_res: dict,
    seq_res: dict,
    abl_res: dict,
) -> None:
    lines = ["# NeurIPS 2027 Verified Experimental Digest (LHC-CC v2 Across 4 Non-Circular PhysioNet Cohorts)\n"]
    lines.append("## 0. Cohort Sizes & Zero-Leakage Audit\n")
    lines.append("| Cohort | Source | Train | Cal | Test ID | Test OOD | Overlap |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for ck in ("challenge2012", "eicu_demo", "sepsis2019", "ptbxl"):
        a = audit[ck]
        sz = a["split_sizes"]
        lines.append(f"| {ck} | {a['source']} | {sz['train']} | {sz['cal']} | {sz['test_id']} | {sz['test_ood']} | 0 |")

    lines.append("\n## 1. Main Benchmark & Queueing-Coupled Economics (rho0 = 0.90)\n")
    lines.append("| Cohort | Alpha_5 (%) | Method | R_S5 (%) | R_S4 (%) | R_S3 (%) | Eff_S1:2 (%) | Uncap NMB ($) | QALYs Saved/1k (rho=0.90) | Wait (min) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for bkey, bval in main_bench["main_benchmarks"].items():
        a5 = bval["meta"]["alpha_cones"][5] * 100
        for r in bval["rows"]:
            q90 = r["queueing_by_rho0"]["0.90"]
            lines.append(
                f"| {bkey} | {a5:.2f} | {r['method']} | {r['r_s5']*100:.2f} | {r['r_s4']*100:.2f} | {r['r_s3']*100:.2f} | "
                f"{r['eff_benign']*100:.2f} | {r['nmb_usd_per_case']:.2f} | {q90['net_qalys_saved_per_1000']:+.2f} | {q90['mean_wait_min']:.1f} |"
            )

    lines.append("\n## 2. Analytical M/M/c vs. 200-Shift FIFO DES Validation (rho0 = 0.90)\n")
    lines.append("| Cohort | Method | Ana Wait (m) | DES Wait (m) | Ana QALYs/1k | DES Mean QALYs/1k [95% CI of Mean] |")
    lines.append("|---|---|---:|---:|---:|---|")
    for cname, md in queue_res["des_validation"].items():
        for mname, rows in md.items():
            r90 = next(x for x in rows if abs(x["rho0"] - 0.90) < 1e-6)
            ci = r90["des_qalys_saved_mean_ci95"]
            lines.append(
                f"| {cname} | {mname} | {r90['analytical_wait_min']:.2f} | {r90['des_wait_min']:.2f} | "
                f"{r90['analytical_qalys_saved_1000']:+.2f} | {r90['des_qalys_saved_1000']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |"
            )

    lines.append("\n## 3. Three-Regime FIFO vs. M/M/c/K AI-Priority Queue Phase Transition (DES, K_wait=12)\n")
    lines.append("| Cohort | rho0 | rho_eff | Gain vs FIFO All-Esc (/1k) | Gain vs AI-Priority M/M/c/K (/1k) | Diversion Block (All -> Rule %) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cname, rows in queue_res["priority_vs_overload_study"].items():
        for r in rows:
            lines.append(
                f"| {cname} | {r['rho0']:.2f} | {r['rho_effective']:.2f} | {r['fifo_qalys_saved_1000']:+.2f} | "
                f"{r['prio_qalys_saved_1000']:+.2f} | {r['prio_all_esc_block_prob']*100:.1f} -> {r['prio_rule_block_prob']*100:.1f} |"
            )

    lines.append("\n## 4. Landmark-Matched Sequential Peeking (Final Landmark, Strict vs Relaxed 3.5%)\n")
    lines.append("| Regime | Cohort | Horizon | Method | R_S5 (%) | R_S4 (%) | Eff_S1:2 (%) | Mean Hr | Mean Clear Hr |")
    lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|")
    for reg_lbl, reg_dict in (("Strict ISO", seq_res), ("Relaxed 3.5%", seq_res["relaxed_alpha035"])):
        for ck in ("Challenge2012_ID", "Challenge2012_OOD", "Sepsis2019_ID", "Sepsis2019_OOD"):
            cval = reg_dict[ck]
            for mname, pts in cval["curves"].items():
                p_end = pts[-1]
                lines.append(
                    f"| {reg_lbl} | {ck} | {p_end['landmark_hours']:.1f}h | {mname} | {p_end['r_s5']*100:.2f} | "
                    f"{p_end['r_s4']*100:.2f} | {p_end['eff_benign']*100:.2f} | {p_end['mean_decision_hour']:.2f}h | {p_end['mean_clear_hour']:.2f}h |"
                )

    z_ap = abl_res["zero_param_raw_apache_shield"]
    lines.append("\n## 5. True 0-Parameter Raw APACHE-IVa Conformal Shield (>24h)\n")
    for sp in ("ID", "OOD"):
        r = z_ap[sp]
        lines.append(
            f"- {sp}: R_S5={r['r_s5']*100:.2f}%, R_S4={r['r_s4']*100:.2f}%, R_S3={r['r_s3']*100:.2f}%, "
            f"Eff_S1:2={r['eff_benign']*100:.2f}%, QALYs90={r['q_rho90']['net_qalys_saved_per_1000']:+.2f}/1k"
        )

    lat = abl_res["latency"]
    lines.append("\n## 6. Latency Telemetry\n")
    lines.append(f"- Minimax LHC-CC Shield CPU: p50 = `{lat['minimax_shield_p50_ms']:.4f} ms`, p95 = `{lat['minimax_shield_p95_ms']:.4f} ms`")
    lines.append(f"- PTB-XL End-to-End ONNX CPU: p50 = `{lat['ptbxl_end_to_end_onnx_cpu_p50_ms']:.3f} ms`, p95 = `{lat['ptbxl_end_to_end_onnx_cpu_p95_ms']:.3f} ms`")
    lines.append(f"- PTB-XL PyTorch CUDA: p50 = `{lat['ptbxl_resnet1d']['cuda_p50_ms']:.3f} ms`, p95 = `{lat['ptbxl_resnet1d']['cuda_p95_ms']:.3f} ms`")

    rot = abl_res.get("eicu_8fold_all_hospitals_ood", {})
    if rot:
        lines.append("\n## 7. Full 186-Hospital 8-Fold Cross-Hospital OOD Rotation (Exact 95% Clopper-Pearson UB)\n")
        for rkey, rlbl in (("eicu_6h_all_186_hospitals", "eICU >6h (N=2300, S5=191)"), ("apache_24h_all_hospitals", "APACHE-IVa >24h (N=1205, S5=103)")):
            rd = rot[rkey]
            lines.append(f"### {rlbl} (mean alpha_5^eff = {rd['mean_alpha5_eff']*100:.2f}%)\n")
            lines.append("| Method | R_S5 (%) | Misses | 95% CP UB (%) | R_S4 (%) | R_S3 (%) | Eff_S1:2 (%) | QALYs/1k (rho=0.90) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for r in rd["rows"]:
                lines.append(
                    f"| {r['method']} | {r['r_s5']*100:.2f} | {r['s5_misses']}/{r['s5_total']} | {r['r_s5_ub95']*100:.2f} | "
                    f"{r['r_s4']*100:.2f} | {r['r_s3']*100:.2f} | {r['eff_benign']*100:.2f} | {r['qalys_saved_1000_rho90']:+.2f} |"
                )

    hs = queue_res.get("hazard_sensitivity_and_modality_audit", {})
    if hs:
        lines.append("\n## 8. 2D Hazard Sensitivity & Exact Break-Even Deterioration Hazard (rho0 = 0.90)\n")
        lines.append("| Cohort | Profile | 0.25x | 0.50x | 1.00x | 2.00x | Break-Even kappa* | beta_5* (/hr) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for ck, hd in hs.items():
            bk = hd["qalys_rho90_by_hazard_scale"]
            ks = "N/A" if hd["breakeven_kappa"] is None else f"{hd['breakeven_kappa']:.3f}x"
            b5 = "N/A" if hd["breakeven_beta5_per_hr"] is None else f"{hd['breakeven_beta5_per_hr']:.3f}"
            lines.append(
                f"| {ck} | {hd['profile']} | {bk['0.25x']:+.2f} | {bk['0.50x']:+.2f} | {bk['1.00x']:+.2f} | {bk['2.00x']:+.2f} | {ks} | {b5} |"
            )

    (out_dir / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-cached-logits", action="store_true", help="Reuse data/processed/cohort_logits.npz if present")
    args = parser.parse_args()

    _prevent_windows_sleep(True)
    t0 = time.perf_counter()
    try:
        cfg_path = PAPER_ROOT / "configs" / "experiment_config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        seed = int(cfg.get("seed", 2027))
        iso = cfg["iso14971"]
        qsec = cfg["queueing"]

        target_alphas = {int(k): float(v) for k, v in iso["alpha_cones"].items()}
        qcfg = QueueingConfig(
            num_servers_c=int(qsec["num_servers_c"]),
            service_rate_mu=float(qsec["service_rate_mu_per_hr"]),
            beta_by_tier={int(k): float(v) for k, v in qsec["deterioration_beta_per_hr"].items()},
            eta_0=float(iso.get("escalated_miss_residual_factor", 0.05)),
            qaly_loss_by_tier={int(k): float(v) for k, v in iso["qaly_loss"].items()},
            v_qaly_usd=float(iso["v_qaly_usd"]),
            clinician_review_cost_usd=float(iso["clinician_review_cost_usd"]),
        )
        rho0_list = tuple(float(r) for r in qsec["load_factors_rho0"])

        logits_cache_path = PROCESSED_DIR / "cohort_logits.npz"
        tel_cache_path = PROCESSED_DIR / "ptbxl_telemetry.json"

        if args.reuse_cached_logits and logits_cache_path.exists() and tel_cache_path.exists():
            print("[Phase 0-1] Loading cached predictions from data/processed/cohort_logits.npz...", flush=True)
            eicu_splits_for_rot, _ = load_eicu_demo(cfg, seed=seed)
            npz = np.load(logits_cache_path)
            ptb_tel = json.loads(tel_cache_path.read_text(encoding="utf-8"))
            audit = json.loads((PAPER_ROOT / "results" / "data_quality_audit.json").read_text(encoding="utf-8"))
            c12_logits = {"val": npz["c12_val_lg"], "cal": npz["c12_cal_lg"], "test_id": npz["c12_id_lg"], "test_ood": npz["c12_ood_lg"]}
            c12_y = {"val": npz["c12_val_y"], "cal": npz["c12_cal_y"], "test_id": npz["c12_id_y"], "test_ood": npz["c12_ood_y"]}
            eicu_hgb_logits = {"val": npz["eicu_val_lg"], "cal": npz["eicu_cal_lg"], "test_id": npz["eicu_id_lg"], "test_ood": npz["eicu_ood_lg"]}
            eicu_y = {"val": npz["eicu_val_y"], "cal": npz["eicu_cal_y"], "test_id": npz["eicu_id_y"], "test_ood": npz["eicu_ood_y"]}
            eicu_apache = {
                "val": {"logits": npz["ap_val_lg"], "y_tier": npz["ap_val_y"], "raw_mort": npz["ap_val_raw"]},
                "cal": {"logits": npz["ap_cal_lg"], "y_tier": npz["ap_cal_y"], "raw_mort": npz["ap_cal_raw"]},
                "test_id": {"logits": npz["ap_id_lg"], "y_tier": npz["ap_id_y"], "raw_mort": npz["ap_id_raw"]},
                "test_ood": {"logits": npz["ap_ood_lg"], "y_tier": npz["ap_ood_y"], "raw_mort": npz["ap_ood_raw"]},
            }
            sep_logits = {"val": npz["sep_val_lg"], "cal": npz["sep_cal_lg"], "test_id": npz["sep_id_lg"], "test_ood": npz["sep_ood_lg"]}
            sep_y = {"val": npz["sep_val_y"], "cal": npz["sep_cal_y"], "test_id": npz["sep_id_y"], "test_ood": npz["sep_ood_y"]}
            ptb_logits = {"val": npz["ptb_val_lg"], "cal": npz["ptb_cal_lg"], "test_id": npz["ptb_id_lg"], "test_ood": npz["ptb_ood_lg"]}
            ptb_y = {"val": npz["ptb_val_y"], "cal": npz["ptb_cal_y"], "test_id": npz["ptb_id_y"], "test_ood": npz["ptb_ood_y"]}
        else:
            print("[Phase 0] Loading & auditing all 4 non-circular PhysioNet cohorts (read-only cache)...", flush=True)
            cohorts, audit = prepare_and_audit_all(cfg)
            eicu_splits_for_rot = cohorts["eicu_demo"]

            print("[Phase 1] Training modality predictors on 85% D_train (15% D_val held out for tuning)...", flush=True)
            c12_logits, c12_val_y = train_and_predict_icu_gru(
                cohorts["challenge2012"],
                epochs=int(cfg["cohorts"]["challenge2012"]["epochs"]),
                batch_size=int(cfg["cohorts"]["challenge2012"]["batch_size"]),
                seed=seed,
            )
            eicu_hgb_logits, eicu_val_y, eicu_apache = train_and_predict_eicu(
                cohorts["eicu_demo"], **cfg["cohorts"]["eicu_demo"], seed=seed
            )
            sep_logits, sep_val_y = train_and_predict_icu_gru(
                cohorts["sepsis2019"],
                epochs=int(cfg["cohorts"]["sepsis2019"]["epochs"]),
                batch_size=int(cfg["cohorts"]["sepsis2019"]["batch_size"]),
                seed=seed,
            )
            ptb_logits, ptb_val_y, ptb_tel = train_and_benchmark_ptbxl(
                cohorts["ptbxl"],
                epochs=int(cfg["cohorts"]["ptbxl"]["epochs"]),
                batch_size=int(cfg["cohorts"]["ptbxl"]["batch_size"]),
                seed=seed,
            )

            c12_y = {"val": c12_val_y, **{k: cohorts["challenge2012"][k]["y_tier"] for k in ("cal", "test_id", "test_ood")}}
            eicu_y = {"val": eicu_val_y, **{k: cohorts["eicu_demo"][k]["y_tier"] for k in ("cal", "test_id", "test_ood")}}
            sep_y = {"val": sep_val_y, **{k: cohorts["sepsis2019"][k]["y_tier"] for k in ("cal", "test_id", "test_ood")}}
            ptb_y = {"val": ptb_val_y, **{k: cohorts["ptbxl"][k]["y_tier"] for k in ("cal", "test_id", "test_ood")}}

            PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                logits_cache_path,
                c12_val_lg=c12_logits["val"], c12_cal_lg=c12_logits["cal"], c12_id_lg=c12_logits["test_id"], c12_ood_lg=c12_logits["test_ood"],
                c12_val_y=c12_y["val"], c12_cal_y=c12_y["cal"], c12_id_y=c12_y["test_id"], c12_ood_y=c12_y["test_ood"],
                eicu_val_lg=eicu_hgb_logits["val"], eicu_cal_lg=eicu_hgb_logits["cal"], eicu_id_lg=eicu_hgb_logits["test_id"], eicu_ood_lg=eicu_hgb_logits["test_ood"],
                eicu_val_y=eicu_y["val"], eicu_cal_y=eicu_y["cal"], eicu_id_y=eicu_y["test_id"], eicu_ood_y=eicu_y["test_ood"],
                ap_val_lg=eicu_apache["val"]["logits"], ap_cal_lg=eicu_apache["cal"]["logits"], ap_id_lg=eicu_apache["test_id"]["logits"], ap_ood_lg=eicu_apache["test_ood"]["logits"],
                ap_val_y=eicu_apache["val"]["y_tier"], ap_cal_y=eicu_apache["cal"]["y_tier"], ap_id_y=eicu_apache["test_id"]["y_tier"], ap_ood_y=eicu_apache["test_ood"]["y_tier"],
                ap_val_raw=eicu_apache["val"]["raw_mort"], ap_cal_raw=eicu_apache["cal"]["raw_mort"], ap_id_raw=eicu_apache["test_id"]["raw_mort"], ap_ood_raw=eicu_apache["test_ood"]["raw_mort"],
                sep_val_lg=sep_logits["val"], sep_cal_lg=sep_logits["cal"], sep_id_lg=sep_logits["test_id"], sep_ood_lg=sep_logits["test_ood"],
                sep_val_y=sep_y["val"], sep_cal_y=sep_y["cal"], sep_id_y=sep_y["test_id"], sep_ood_y=sep_y["test_ood"],
                ptb_val_lg=ptb_logits["val"], ptb_cal_lg=ptb_logits["cal"], ptb_id_lg=ptb_logits["test_id"], ptb_ood_lg=ptb_logits["test_ood"],
                ptb_val_y=ptb_y["val"], ptb_cal_y=ptb_y["cal"], ptb_id_y=ptb_y["test_id"], ptb_ood_y=ptb_y["test_ood"],
            )
            tel_cache_path.write_text(json.dumps(ptb_tel, indent=2), encoding="utf-8")

        print("[Phase 2] Evaluating 10 methods across 10 ID/OOD cohort tasks (100% D_cal certified)...", flush=True)
        tasks = [
            ("Challenge2012_48h_ID", c12_logits["val"][:, -1, :], c12_y["val"], c12_logits["cal"][:, -1, :], c12_y["cal"], c12_logits["test_id"][:, -1, :], c12_y["test_id"]),
            ("Challenge2012_48h_OOD_Surgical", c12_logits["val"][:, -1, :], c12_y["val"], c12_logits["cal"][:, -1, :], c12_y["cal"], c12_logits["test_ood"][:, -1, :], c12_y["test_ood"]),
            ("eICU_6h_HGB_ID", eicu_hgb_logits["val"], eicu_y["val"], eicu_hgb_logits["cal"], eicu_y["cal"], eicu_hgb_logits["test_id"], eicu_y["test_id"]),
            ("eICU_6h_HGB_OOD_Hosp", eicu_hgb_logits["val"], eicu_y["val"], eicu_hgb_logits["cal"], eicu_y["cal"], eicu_hgb_logits["test_ood"], eicu_y["test_ood"]),
            ("eICU_APACHE_IVa_Readout_ID", eicu_apache["val"]["logits"], eicu_apache["val"]["y_tier"], eicu_apache["cal"]["logits"], eicu_apache["cal"]["y_tier"], eicu_apache["test_id"]["logits"], eicu_apache["test_id"]["y_tier"]),
            ("eICU_APACHE_IVa_Readout_OOD", eicu_apache["val"]["logits"], eicu_apache["val"]["y_tier"], eicu_apache["cal"]["logits"], eicu_apache["cal"]["y_tier"], eicu_apache["test_ood"]["logits"], eicu_apache["test_ood"]["y_tier"]),
            ("Sepsis2019_6h_Prospective_ID", sep_logits["val"][:, -1, :], sep_y["val"], sep_logits["cal"][:, -1, :], sep_y["cal"], sep_logits["test_id"][:, -1, :], sep_y["test_id"]),
            ("Sepsis2019_6h_Prospective_OOD_Unit2", sep_logits["val"][:, -1, :], sep_y["val"], sep_logits["cal"][:, -1, :], sep_y["cal"], sep_logits["test_ood"][:, -1, :], sep_y["test_ood"]),
            ("PTBXL_ECG_ID", ptb_logits["val"], ptb_y["val"], ptb_logits["cal"], ptb_y["cal"], ptb_logits["test_id"], ptb_y["test_id"]),
            ("PTBXL_ECG_OOD_Site", ptb_logits["val"], ptb_y["val"], ptb_logits["cal"], ptb_y["cal"], ptb_logits["test_ood"], ptb_y["test_ood"]),
        ]

        main_bench: Dict[str, dict] = {}
        tasks_actions_cache: Dict[str, Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]] = {}
        cohort_inputs_map: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        ecg_qcfg = make_cardiology_ecg_queue_config()
        for bkey, vlg, vy, clg, cy, tlg, ty in tasks:
            bundle, act_dict, te_p = _evaluate_cohort_bundle(
                bkey, vlg, vy, clg, cy, tlg, ty, target_alphas, _task_qcfg(bkey, qcfg, ecg_qcfg), rho0_list=rho0_list, seed=seed
            )
            main_bench[bkey] = bundle
            tasks_actions_cache[bkey] = (ty, act_dict, te_p)
            cohort_inputs_map[bkey] = (vlg, vy, clg, cy, tlg, ty)
            rm = {r["method"]: r for r in bundle["rows"]}
            lhc = rm["Minimax LHC-CC (Ours)"]
            axm = rm["Axis-Aligned Cone-CP"]
            qc = rm["QALY-CRC"]
            a5 = bundle["meta"]["alpha_cones"][5] * 100
            print(
                f"  {bkey:36s} (a5={a5:4.2f}%): LHC R5={lhc['r_s5']*100:4.2f}% Eff={lhc['eff_benign']*100:5.2f}% "
                f"Q90={lhc['queueing_by_rho0']['0.90']['net_qalys_saved_per_1000']:+5.2f} | "
                f"Axis Eff={axm['eff_benign']*100:5.2f}% | QCRC R5={qc['r_s5']*100:5.2f}%",
                flush=True,
            )

        res_dir = PAPER_ROOT / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / "main_benchmark_results.json").write_text(
            json.dumps({"main_benchmarks": main_bench}, indent=2), encoding="utf-8"
        )

        print("[Phase 3] Running FIFO M/M/c sweeps, 200-shift FIFO DES, & 3-regime Priority/Overload DES...", flush=True)
        queue_res = run_queueing_study(
            tasks_actions_cache,
            qcfg,
            rho0_list=rho0_list,
            des_shifts=int(qsec["des_num_shifts"]),
            des_hours=float(qsec["des_shift_hours"]),
            des_warmup=float(qsec["des_warmup_hours"]),
            seed=seed,
        )
        (res_dir / "queueing_simulation_results.json").write_text(json.dumps(queue_res, indent=2), encoding="utf-8")

        print("[Phase 4] Running landmark-matched sequential optional-stopping (strict + relaxed 3.5%)...", flush=True)
        seq_in = {
            "Challenge2012_ID": (c12_logits["val"], c12_y["val"], c12_logits["cal"], c12_y["cal"], c12_logits["test_id"], c12_y["test_id"], [6.0, 12.0, 18.0, 24.0, 36.0, 48.0]),
            "Challenge2012_OOD": (c12_logits["val"], c12_y["val"], c12_logits["cal"], c12_y["cal"], c12_logits["test_ood"], c12_y["test_ood"], [6.0, 12.0, 18.0, 24.0, 36.0, 48.0]),
            "Sepsis2019_ID": (sep_logits["val"], sep_y["val"], sep_logits["cal"], sep_y["cal"], sep_logits["test_id"], sep_y["test_id"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            "Sepsis2019_OOD": (sep_logits["val"], sep_y["val"], sep_logits["cal"], sep_y["cal"], sep_logits["test_ood"], sep_y["test_ood"], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        }
        seq_res = run_sequential_peeking_study(seq_in, target_alphas, qcfg=qcfg, seed=seed)
        (res_dir / "sequential_peeking_results.json").write_text(json.dumps(seq_res, indent=2), encoding="utf-8")

        print("[Phase 5] Running EM-Weighted sensitivity, ablations, 8-fold eICU rotation, 0-param raw APACHE, & telemetry...", flush=True)
        abl_res = run_ablations_and_em_sensitivity(
            cohort_inputs_map, eicu_apache, ptb_tel, target_alphas, qcfg=qcfg, eicu_splits=eicu_splits_for_rot, seed=seed
        )
        (res_dir / "ablations_and_em_sensitivity.json").write_text(json.dumps(abl_res, indent=2), encoding="utf-8")

        _write_summary_markdown(res_dir, audit, {"main_benchmarks": main_bench}, queue_res, seq_res, abl_res)
        print(f"ALL NEURIPS 2027 EXPERIMENTS COMPLETE in {(time.perf_counter() - t0)/60.0:.2f} min.", flush=True)
    finally:
        _prevent_windows_sleep(False)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
