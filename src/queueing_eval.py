"""Queueing-coupled clinical triage economics, M/M/c boarding hazards, and DES validation.

Implements Theorem 1 (Queueing-Coupled Defensive Medicine Collapse), closed-form Erlang-C
boarding-delay deterioration hazards, uncapacitated break-even cost frontiers, and a
paired-stream discrete-event simulation (DES) validator.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize


ACTION_CLEAR = 1
ACTION_ESCALATE = 0

DEFAULT_QALY_LOSS: Dict[int, float] = {1: 0.0000, 2: 0.0004, 3: 0.0250, 4: 0.1500, 5: 0.8000}
DEFAULT_BETA_PER_HR: Dict[int, float] = {1: 0.000, 2: 0.005, 3: 0.040, 4: 0.100, 5: 0.180}
CARDIOLOGY_ECG_BETA_PER_HR: Dict[int, float] = {1: 0.000, 2: 0.005, 3: 0.030, 4: 0.120, 5: 0.350}


@dataclass(frozen=True)
class QueueingConfig:
    """Capacity-constrained M/M/c clinician pool and clinical deterioration parameters."""

    num_servers_c: int = 6
    service_rate_mu: float = 1.0
    beta_by_tier: Optional[Dict[int, float]] = None
    eta_0: float = 0.05
    qaly_loss_by_tier: Optional[Dict[int, float]] = None
    v_qaly_usd: float = 100000.0
    clinician_review_cost_usd: float = 85.0

    def __post_init__(self) -> None:
        if self.beta_by_tier is None:
            object.__setattr__(self, "beta_by_tier", dict(DEFAULT_BETA_PER_HR))
        if self.qaly_loss_by_tier is None:
            object.__setattr__(self, "qaly_loss_by_tier", dict(DEFAULT_QALY_LOSS))

    def miss_harm_usd(self, tier: int) -> float:
        return float(self.qaly_loss_by_tier[int(tier)] * self.v_qaly_usd)

    def normalized_qaly_loss(self, y_tier: np.ndarray) -> np.ndarray:
        s5 = max(float(self.qaly_loss_by_tier[5]), 1e-8)
        return np.array([float(self.qaly_loss_by_tier[int(t)]) / s5 for t in y_tier], dtype=np.float64)


def erlang_c_prob(c: int, rho: float) -> float:
    """Compute exact steady-state Erlang-C queueing probability C(c, c*rho) in log-space."""
    if c < 1:
        raise ValueError(f"num_servers_c must be >= 1, got {c}")
    if rho <= 0.0:
        return 0.0
    if rho >= 1.0:
        return 1.0
    a = float(c) * float(rho)
    log_a = math.log(a)
    log_terms = [j * log_a - math.lgamma(j + 1) for j in range(c)]
    log_top = c * log_a - math.lgamma(c + 1) - math.log(1.0 - float(rho))
    m = max(max(log_terms), log_top)
    sum_low = sum(math.exp(lt - m) for lt in log_terms)
    top = math.exp(log_top - m)
    return float(top / (sum_low + top))


def mmc_expected_wait_hours(c: int, mu: float, rho: float) -> float:
    """Expected waiting time in queue W_q (hours) for an M/M/c clinician pool."""
    if rho <= 0.0:
        return 0.0
    if rho >= 1.0:
        return float("inf")
    ec = erlang_c_prob(c, rho)
    return float(ec / (float(c) * float(mu) * (1.0 - float(rho))))


def mmc_boarding_hazard_psi(c: int, mu: float, rho: float, beta_y: float) -> float:
    """Closed-form M/M/c boarding-delay hazard Psi_y(rho) = 1 - E[exp(-beta_y * W_q)].

    In steady-state M/M/c (rho < 1), W_q = 0 with probability 1 - C(c, c*rho) and
    W_q | W_q > 0 ~ Exp(c*mu*(1 - rho)). Therefore:
        Psi_y(rho) = C(c, c*rho) * beta_y / (c*mu*(1 - rho) + beta_y).
    """
    if beta_y <= 0.0 or rho <= 0.0:
        return 0.0
    if rho >= 1.0:
        return 1.0
    ec = erlang_c_prob(c, rho)
    nu = float(c) * float(mu) * (1.0 - float(rho))
    return float(ec * float(beta_y) / (nu + float(beta_y)))


def compute_uncapacitated_breakeven(
    actions: np.ndarray,
    y_tier: np.ndarray,
    qcfg: QueueingConfig,
) -> dict:
    """Compute uncapacitated (rho0=0) NMB and break-even clinician review cost c_clin*."""
    act = np.asarray(actions, dtype=np.int64)
    y = np.asarray(y_tier, dtype=np.int64)
    cleared = act == ACTION_CLEAR
    n_clear = int(np.sum(cleared))

    harm_usd = np.array([qcfg.miss_harm_usd(int(t)) for t in y], dtype=np.float64)
    base_esc = qcfg.clinician_review_cost_usd + qcfg.eta_0 * harm_usd
    incurred = np.where(cleared, harm_usd, base_esc)
    nmb_uncap = float(np.mean(base_esc - incurred))

    if n_clear == 0:
        breakeven_cost: Optional[float] = None
    else:
        breakeven_cost = float((1.0 - qcfg.eta_0) * np.sum(harm_usd[cleared]) / n_clear)

    return {
        "nmb_uncap_usd_per_case": nmb_uncap,
        "clearance_rate": float(np.mean(cleared)),
        "escalation_rate": float(1.0 - np.mean(cleared)),
        "breakeven_c_clin_usd": breakeven_cost,
    }


def evaluate_queueing_economics(
    actions: np.ndarray,
    y_tier: np.ndarray,
    qcfg: QueueingConfig,
    rho0_list: Sequence[float] = (0.65, 0.80, 0.90, 0.95),
) -> dict:
    """Evaluate closed-form M/M/c clinical QALYs saved and NMB across baseline loads rho0."""
    act = np.asarray(actions, dtype=np.int64)
    y = np.asarray(y_tier, dtype=np.int64)
    cleared = act == ACTION_CLEAR
    q_esc = float(np.mean(act == ACTION_ESCALATE))

    qaly_vec = np.array([float(qcfg.qaly_loss_by_tier[int(t)]) for t in y], dtype=np.float64)
    uncap = compute_uncapacitated_breakeven(act, y, qcfg)

    by_rho: Dict[str, dict] = {}
    for rho0 in rho0_list:
        r0 = float(rho0)
        rho_eff = min(0.9999, r0 * q_esc)
        rho_all = min(0.9999, r0)

        wq_min = mmc_expected_wait_hours(qcfg.num_servers_c, qcfg.service_rate_mu, rho_eff) * 60.0
        wq_all_min = mmc_expected_wait_hours(qcfg.num_servers_c, qcfg.service_rate_mu, rho_all) * 60.0

        eta_bar = np.array(
            [
                qcfg.eta_0
                + (1.0 - qcfg.eta_0)
                * mmc_boarding_hazard_psi(qcfg.num_servers_c, qcfg.service_rate_mu, rho_eff, qcfg.beta_by_tier[int(t)])
                for t in y
            ],
            dtype=np.float64,
        )
        eta_all = np.array(
            [
                qcfg.eta_0
                + (1.0 - qcfg.eta_0)
                * mmc_boarding_hazard_psi(qcfg.num_servers_c, qcfg.service_rate_mu, rho_all, qcfg.beta_by_tier[int(t)])
                for t in y
            ],
            dtype=np.float64,
        )

        loss_rule = float(np.mean(qaly_vec * np.where(cleared, 1.0, eta_bar)))
        loss_all_esc = float(np.mean(qaly_vec * eta_all))
        qalys_saved_per_1000 = 1000.0 * (loss_all_esc - loss_rule)
        equiv_s5_prevented_per_10000 = 10.0 * qalys_saved_per_1000 / max(float(qcfg.qaly_loss_by_tier[5]), 1e-8)
        queue_nmb = qcfg.v_qaly_usd * (loss_all_esc - loss_rule) + qcfg.clinician_review_cost_usd * (1.0 - q_esc)

        by_rho[f"{r0:.2f}"] = {
            "rho0": r0,
            "rho_effective": rho_eff,
            "mean_wait_min": wq_min,
            "all_escalate_wait_min": wq_all_min,
            "qaly_loss_per_arrival": loss_rule,
            "all_escalate_qaly_loss_per_arrival": loss_all_esc,
            "net_qalys_saved_per_1000": qalys_saved_per_1000,
            "equiv_s5_deaths_prevented_per_10000": equiv_s5_prevented_per_10000,
            "queue_nmb_usd_per_case": queue_nmb,
        }

    return {
        "uncapacitated": uncap,
        "by_rho0": by_rho,
    }


def _run_single_shift_event_driven(
    arr_times: np.ndarray,
    sample_idx: np.ndarray,
    srv_durations: np.ndarray,
    actions: np.ndarray,
    y_tier: np.ndarray,
    qcfg: QueueingConfig,
    warmup_hours: float,
    priority_scores: Optional[np.ndarray] = None,
    discipline: str = "fifo",
    max_wait_buffer_k: Optional[int] = None,
    diversion_delay_hours: float = 4.0,
) -> Tuple[float, float, float, float]:
    """Run one M/M/c (or finite-buffer M/M/c/K) shift under FIFO or non-preemptive priority."""
    c = qcfg.num_servers_c
    busy_until: List[float] = []
    waiting: List[Tuple[float, float, int, int, float]] = []

    waits_post: List[float] = []
    qaly_losses_post: List[float] = []
    post_arrivals = 0
    blocked_post = 0
    qaly_map = qcfg.qaly_loss_by_tier
    beta_map = qcfg.beta_by_tier
    eta0 = qcfg.eta_0
    use_prio = discipline == "priority" and priority_scores is not None
    k_wait = None if max_wait_buffer_k is None else int(max_wait_buffer_k)
    div_h = float(diversion_delay_hours)

    def _flush(up_to_t: float) -> None:
        while busy_until and busy_until[0] <= up_to_t:
            t_free = heapq.heappop(busy_until)
            if waiting:
                _, t_a, _, idx_w, srv_w = heapq.heappop(waiting)
                wait_h = t_free - t_a if t_free > t_a else 0.0
                heapq.heappush(busy_until, t_free + srv_w)
                if t_a >= warmup_hours:
                    tier_w = int(y_tier[idx_w])
                    dq_w = float(qaly_map[tier_w])
                    beta_w = float(beta_map[tier_w])
                    waits_post.append(wait_h * 60.0)
                    eta_w = 1.0 - (1.0 - eta0) * math.exp(-beta_w * wait_h) if beta_w > 0.0 else eta0
                    qaly_losses_post.append(dq_w * eta_w)

    for seq_id, (t_arr, idx, srv) in enumerate(zip(arr_times, sample_idx, srv_durations)):
        ta = float(t_arr)
        sd = float(srv)
        j = int(idx)
        _flush(ta)

        tier = int(y_tier[j])
        act = int(actions[j])
        dq = float(qaly_map[tier])
        if ta >= warmup_hours:
            post_arrivals += 1

        if act == ACTION_CLEAR:
            if ta >= warmup_hours:
                waits_post.append(0.0)
                qaly_losses_post.append(dq)
            continue

        if len(busy_until) < c:
            heapq.heappush(busy_until, ta + sd)
            if ta >= warmup_hours:
                waits_post.append(0.0)
                qaly_losses_post.append(dq * eta0)
        elif k_wait is not None and len(waiting) >= k_wait:
            # Monitored boarding/telemetry buffer full -> ambulance diversion / unmonitored delay
            if ta >= warmup_hours:
                blocked_post += 1
                waits_post.append(div_h * 60.0)
                beta_t = float(beta_map[tier])
                eta_div = 1.0 - (1.0 - eta0) * math.exp(-beta_t * div_h) if beta_t > 0.0 else eta0
                qaly_losses_post.append(dq * eta_div)
        else:
            p_key = -float(priority_scores[j]) if use_prio else ta
            heapq.heappush(waiting, (p_key, ta, seq_id, j, sd))

    _flush(float("inf"))

    if not qaly_losses_post:
        return 0.0, 0.0, 0.0, 0.0
    w_arr = np.asarray(waits_post, dtype=np.float64)
    block_prob = float(blocked_post / max(post_arrivals, 1))
    return float(np.mean(w_arr)), float(np.percentile(w_arr, 90)), float(np.mean(qaly_losses_post)), block_prob


def simulate_mmc_clinical_shifts(
    actions: np.ndarray,
    y_tier: np.ndarray,
    qcfg: QueueingConfig,
    rho0: float,
    n_shifts: int = 200,
    shift_hours: float = 168.0,
    warmup_hours: float = 48.0,
    seed: int = 2027,
    priority_scores: Optional[np.ndarray] = None,
    discipline: str = "fifo",
    max_wait_buffer_k: Optional[int] = None,
    diversion_delay_hours: float = 4.0,
) -> dict:
    """Paired Common-Random-Numbers Discrete-Event Simulation (DES) of an M/M/c(/K) triage unit."""
    act = np.asarray(actions, dtype=np.int64)
    y = np.asarray(y_tier, dtype=np.int64)
    n = len(y)
    all_esc = np.full(n, ACTION_ESCALATE, dtype=np.int64)

    lam_arr = float(rho0) * float(qcfg.num_servers_c) * float(qcfg.service_rate_mu)
    total_h = float(warmup_hours) + float(shift_hours)
    rng = np.random.default_rng(seed)

    rule_waits, esc_waits, qalys_saved_shifts = [], [], []
    rule_losses, esc_losses = [], []
    rule_blocks, esc_blocks = [], []

    for _ in range(int(n_shifts)):
        n_arr = int(rng.poisson(lam_arr * total_h))
        if n_arr == 0:
            continue
        arr_times = np.sort(rng.uniform(0.0, total_h, size=n_arr))
        sample_idx = rng.integers(0, n, size=n_arr)
        srv_durations = rng.exponential(1.0 / float(qcfg.service_rate_mu), size=n_arr)

        w_rule, _, l_rule, b_rule = _run_single_shift_event_driven(
            arr_times, sample_idx, srv_durations, act, y, qcfg, warmup_hours,
            priority_scores=priority_scores, discipline=discipline,
            max_wait_buffer_k=max_wait_buffer_k, diversion_delay_hours=diversion_delay_hours,
        )
        w_esc, _, l_esc, b_esc = _run_single_shift_event_driven(
            arr_times, sample_idx, srv_durations, all_esc, y, qcfg, warmup_hours,
            priority_scores=priority_scores, discipline=discipline,
            max_wait_buffer_k=max_wait_buffer_k, diversion_delay_hours=diversion_delay_hours,
        )

        rule_waits.append(w_rule)
        esc_waits.append(w_esc)
        rule_losses.append(l_rule)
        esc_losses.append(l_esc)
        rule_blocks.append(b_rule)
        esc_blocks.append(b_esc)
        qalys_saved_shifts.append(1000.0 * (l_esc - l_rule))

    qs = np.asarray(qalys_saved_shifts, dtype=np.float64)
    mean_q = float(np.mean(qs))
    se_q = float(np.std(qs, ddof=1) / math.sqrt(max(len(qs), 1))) if len(qs) > 1 else 0.0
    mean_ci95 = [mean_q - 1.96 * se_q, mean_q + 1.96 * se_q]
    shift_pi95 = [float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))]
    return {
        "rho0": float(rho0),
        "discipline": str(discipline),
        "max_wait_buffer_k": max_wait_buffer_k,
        "n_shifts": int(len(qs)),
        "des_rule_mean_wait_min": float(np.mean(rule_waits)),
        "des_all_esc_mean_wait_min": float(np.mean(esc_waits)),
        "des_rule_block_prob": float(np.mean(rule_blocks)),
        "des_all_esc_block_prob": float(np.mean(esc_blocks)),
        "des_rule_qaly_loss_per_arrival": float(np.mean(rule_losses)),
        "des_all_esc_qaly_loss_per_arrival": float(np.mean(esc_losses)),
        "des_net_qalys_saved_per_1000": mean_q,
        "des_net_qalys_saved_mean_ci95": mean_ci95,
        "des_net_qalys_saved_shift_pi95": shift_pi95,
        "des_net_qalys_saved_ci95": mean_ci95,
    }


def bootstrap_queueing_qalys(
    actions_a: np.ndarray,
    actions_b: np.ndarray,
    y_tier: np.ndarray,
    qcfg: QueueingConfig,
    rho0: float = 0.90,
    n_boot: int = 1000,
    seed: int = 2027,
) -> dict:
    """Patient-level cohort bootstrap for queueing-coupled net QALYs/1,000 difference (A minus B).

    Properly propagates finite-sample variance of both catastrophic miss rates R_y and
    escalation fraction q_esc through the nonlinear Erlang-C hazard Psi_y(rho0 * q_esc).
    """
    act_a = np.asarray(actions_a, dtype=np.int64)
    act_b = np.asarray(actions_b, dtype=np.int64)
    y = np.asarray(y_tier, dtype=np.int64)
    n = len(y)
    qaly_vec = np.array([float(qcfg.qaly_loss_by_tier[int(t)]) for t in y], dtype=np.float64)
    beta_by_t = np.array([float(qcfg.beta_by_tier[int(t)]) for t in y], dtype=np.float64)
    c = qcfg.num_servers_c
    mu = qcfg.service_rate_mu
    eta0 = qcfg.eta_0
    r0 = float(rho0)

    def _loss(cl_m: np.ndarray, q_v: np.ndarray, b_v: np.ndarray) -> float:
        q_esc = float(np.mean(~cl_m))
        rho_eff = min(0.9999, r0 * q_esc)
        ec = erlang_c_prob(c, rho_eff)
        nu = float(c) * float(mu) * (1.0 - rho_eff)
        psi = np.where(b_v > 0.0, ec * b_v / (nu + b_v), 0.0)
        eta_bar = eta0 + (1.0 - eta0) * psi
        return float(np.mean(q_v * np.where(cl_m, 1.0, eta_bar)))

    cl_a = act_a == ACTION_CLEAR
    cl_b = act_b == ACTION_CLEAR
    rng = np.random.default_rng(seed)
    diffs = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        qv = qaly_vec[idx]
        bv = beta_by_t[idx]
        la = _loss(cl_a[idx], qv, bv)
        lb = _loss(cl_b[idx], qv, bv)
        diffs[b] = 1000.0 * (lb - la)

    p_two = float(min(1.0, 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))))
    return {
        "rho0": r0,
        "mean_diff_qalys_1000": float(np.mean(diffs)),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "pvalue_two_sided": p_two,
    }


def make_cardiology_ecg_queue_config() -> QueueingConfig:
    """Modality-matched Cardiology 12-lead ECG stat over-read worklist profile.

    Models c=2 on-call cardiologists reading at mu=12 ECGs/hr (~5 min/ECG), CMS CPT 93010
    professional interpretation cost ($25), and STEMI/acute-MI door-to-balloon delay hazard
    beta_5 = 0.35/hr (De Luca et al. 2004).
    """
    return QueueingConfig(
        num_servers_c=2,
        service_rate_mu=12.0,
        beta_by_tier=dict(CARDIOLOGY_ECG_BETA_PER_HR),
        eta_0=0.05,
        qaly_loss_by_tier=dict(DEFAULT_QALY_LOSS),
        v_qaly_usd=100000.0,
        clinician_review_cost_usd=25.0,
    )


def scale_queueing_hazard(
    qcfg: QueueingConfig,
    hazard_scale: float,
    eta_0: Optional[float] = None,
) -> QueueingConfig:
    """Return a copy of qcfg with every tier deterioration hazard beta_y scaled by hazard_scale."""
    scaled_beta = {int(k): float(v) * float(hazard_scale) for k, v in qcfg.beta_by_tier.items()}
    return QueueingConfig(
        num_servers_c=qcfg.num_servers_c,
        service_rate_mu=qcfg.service_rate_mu,
        beta_by_tier=scaled_beta,
        eta_0=qcfg.eta_0 if eta_0 is None else float(eta_0),
        qaly_loss_by_tier=dict(qcfg.qaly_loss_by_tier),
        v_qaly_usd=qcfg.v_qaly_usd,
        clinician_review_cost_usd=qcfg.clinician_review_cost_usd,
    )


def compute_breakeven_hazard_multiplier(
    actions: np.ndarray,
    y_tier: np.ndarray,
    base_qcfg: QueueingConfig,
    rho0: float = 0.90,
    max_scale: float = 25.0,
) -> dict:
    """Solve for the exact break-even deterioration hazard multiplier kappa_beta* at rho0.

    Returns kappa* such that FIFO net clinical QALYs saved per 1,000 arrivals equals 0 when
    beta_y = kappa* * base_qcfg.beta_by_tier[y].
    """
    r_key = f"{float(rho0):.2f}"

    def _net_q(kappa: float) -> float:
        q_k = scale_queueing_hazard(base_qcfg, max(float(kappa), 1e-6))
        return float(evaluate_queueing_economics(actions, y_tier, q_k, rho0_list=(rho0,))["by_rho0"][r_key]["net_qalys_saved_per_1000"])

    f_lo = _net_q(1e-4)
    f_hi = _net_q(float(max_scale))
    if f_lo >= 0.0:
        kap_star: Optional[float] = 0.0
    elif f_hi <= 0.0:
        kap_star = None
    else:
        kap_star = float(optimize.brentq(_net_q, 1e-4, float(max_scale), xtol=1e-6))

    beta5_star = None if kap_star is None else float(kap_star * float(base_qcfg.beta_by_tier[5]))
    return {
        "rho0": float(rho0),
        "breakeven_kappa": kap_star,
        "breakeven_beta5_per_hr": beta5_star,
    }
