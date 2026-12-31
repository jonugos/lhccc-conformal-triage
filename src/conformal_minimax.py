"""Minimax prior-shift-invariant harm-cone conformal control and sequential stopping.

Implements Theorems 2 and 3 plus all single-horizon and landmark-matched sequential baselines:
1. Prior-divided class-conditional likelihood ratios R_lambda(x) removing source prevalence bias.
2. Stratified 40% D_tune / 60% D_cert split calibration with stratum-monotone minimax upper-cone
   conformal p-values guaranteeing P_{pi'}(Clear | Y >= k) <= alpha_k for all target priors pi'.
3. Landmark-matched sequential monitoring (LHC-CC-Seq via trajectory infimum vs. Naive-Repeated,
   Bonferroni, and geometric Alpha-Spending / Ville e-process conformal barriers).
4. Unlabeled EM-Weighted QALY-CRC baseline for small-batch vs. full-batch target shift comparisons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from src.queueing_eval import ACTION_CLEAR, ACTION_ESCALATE, QueueingConfig


ISO_TIERS = (1, 2, 3, 4, 5)
DEFAULT_ACTIVE_CONES = (3, 4, 5)
DEFAULT_ALPHA_CONES: Dict[int, float] = {2: 0.060, 3: 0.040, 4: 0.020, 5: 0.010}
QALY_PRIOR_LAMBDAS: np.ndarray = np.array([0.025, 0.150, 0.800], dtype=np.float64) / 0.975


@dataclass
class EvaluationMetrics:
    """Single-horizon clinical safety, autonomy, QALY risk, and uncapacitated NMB summary."""

    method: str
    n_cases: int
    r_s5: float
    r_s4: float
    r_s3: float
    r_s2: float
    eff_benign: float
    qaly_risk: float
    escalation_rate: float
    clearance_rate: float
    nmb_usd_per_case: float
    breakeven_c_clin_usd: Optional[float]
    r_s5_ci: Tuple[float, float]
    eff_benign_ci: Tuple[float, float]
    nmb_ci: Tuple[float, float]


def upper_cone_mass(probs: np.ndarray, k: int) -> np.ndarray:
    """Compute upper-cone predicted probability sum_{s >= k} p_s for S1..S5 columns."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape[-1] != 5:
        raise ValueError(f"Expected 5 severity columns S1..S5, got {arr.shape[-1]}")
    if k < 1 or k > 5:
        raise ValueError(f"Cone level k must be in 1..5, got {k}")
    return np.sum(arr[..., (k - 1) :], axis=-1)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-6)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def fit_temperature(logits_cal: np.ndarray, y_tier_cal: np.ndarray) -> float:
    """Fit scalar temperature T > 0 strictly on calibration split minimizing NLL."""
    y_idx = np.asarray(y_tier_cal, dtype=np.int64) - 1
    best_t, best_nll = 1.0, float("inf")
    for t in np.linspace(0.35, 3.5, 64):
        p = softmax_np(logits_cal, temp=float(t))
        nll = -np.mean(np.log(np.clip(p[np.arange(len(y_idx)), y_idx], 1e-9, 1.0)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def compute_feasible_alphas(
    cal_y: np.ndarray,
    target_alphas: Dict[int, float],
    active_cones: Sequence[int] = DEFAULT_ACTIVE_CONES,
    cert_fraction: float = 0.60,
) -> Dict[int, float]:
    """Compute exact k_min=2 finite-sample feasible ceilings with 1.5x ISO severity spacing."""
    y = np.asarray(cal_y, dtype=np.int64)
    floors: Dict[int, float] = {}
    for k in (5, 4, 3):
        n_cert_k = max(1, int(round(cert_fraction * int(np.sum(y == k)))))
        floors[k] = math.ceil(10000.0 * (2.0 / (1.0 + n_cert_k))) / 10000.0

    out = dict(target_alphas)
    a5 = round(min(0.15, max(float(target_alphas[5]), floors[5])), 4)
    a4 = round(min(0.25, max(float(target_alphas[4]), floors[4], math.ceil(10000.0 * 1.5 * a5) / 10000.0)), 4)
    a3 = round(min(0.35, max(float(target_alphas[3]), floors[3], math.ceil(10000.0 * 1.5 * a4) / 10000.0)), 4)
    out[5] = a5
    if 4 in active_cones:
        out[4] = a4
    if 3 in active_cones:
        out[3] = a3
    return out


def split_conformal_upper_pvalues(
    cal_harm_scores: np.ndarray,
    test_harm_scores: np.ndarray,
) -> np.ndarray:
    """Exact split-conformal p-value testing H0: Y = y against benign clearance."""
    n_cal = len(cal_harm_scores)
    if n_cal == 0:
        return np.ones_like(test_harm_scores, dtype=np.float64)
    sorted_cal = np.sort(np.asarray(cal_harm_scores, dtype=np.float64))
    counts = np.searchsorted(sorted_cal, np.asarray(test_harm_scores, dtype=np.float64), side="right")
    return (1.0 + counts) / (1.0 + n_cal)


def projective_posterior_weights(
    lambdas: np.ndarray,
    pi_cal: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Compute Proposition 2(a) projective simplex bijection u_tilde(lambda) and positive scale C.

    Returns:
        u_tilde: normalized harm posterior weights in Delta^2 proportional to lambda_y / pi_cal_y (y in {3,4,5}).
        scale_c: positive x-independent scalar (pi_cal_1 + pi_cal_2) * sum_{j=3}^5 (lambda_j / pi_cal_j).
    """
    lam = np.asarray(lambdas, dtype=np.float64)
    pi = np.clip(np.asarray(pi_cal, dtype=np.float64), 1e-6, 1.0)
    pi = pi / np.sum(pi)
    ratios = lam / pi[2:5]
    denom = float(np.sum(ratios))
    u_tilde = ratios / max(denom, 1e-12)
    scale_c = float((pi[0] + pi[1]) * denom)
    return u_tilde, scale_c


def compute_minimax_lr_score(
    probs: np.ndarray,
    pi_cal: np.ndarray,
    lambdas: np.ndarray,
    benign_weights: Optional[np.ndarray] = None,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute prior-divided class-conditional Neyman-Pearson ratio R_lambda(x).

    Defines ell_y(x) = p_y(x) / pi_cal_y and returns:
        R_lambda(x) = (sum_{y=3}^5 lambda_y * ell_y(x)) / (sum_{b=1}^2 w_b * ell_b(x) + eps).
    """
    p = np.asarray(probs, dtype=np.float64)
    pi = np.clip(np.asarray(pi_cal, dtype=np.float64), 1e-6, 1.0)
    pi = pi / np.sum(pi)
    if benign_weights is None:
        wb = pi[:2] / np.maximum(np.sum(pi[:2]), 1e-8)
    else:
        wb = np.asarray(benign_weights, dtype=np.float64)
        wb = wb / np.maximum(np.sum(wb), 1e-8)

    lam = np.asarray(lambdas, dtype=np.float64)
    ell = p / pi[(None,) * (p.ndim - 1) + (slice(None),)]
    num = lam[0] * ell[..., 2] + lam[1] * ell[..., 3] + lam[2] * ell[..., 4]
    den = wb[0] * ell[..., 0] + wb[1] * ell[..., 1] + float(eps)
    return num / den


def compute_posterior_ratio_score(
    probs: np.ndarray,
    cone_k: int,
    blend_weights: Optional[np.ndarray] = None,
    benign_eps: float = 0.02,
) -> np.ndarray:
    """v1 prior-confounded posterior ratio sum w_j q^(j)(x) / (p_1(x) + p_2(x) + 0.02)."""
    p = np.asarray(probs, dtype=np.float64)
    ben = p[..., 0] + p[..., 1] + float(benign_eps)
    if blend_weights is None:
        num = upper_cone_mass(p, cone_k)
    else:
        w = np.asarray(blend_weights, dtype=np.float64)
        num = w[0] * upper_cone_mass(p, 3) + w[1] * upper_cone_mass(p, 4) + w[2] * upper_cone_mass(p, 5)
    return num / ben


class MinimaxHarmConeCalibrator:
    """Minimax Prior-Shift-Invariant Harm-Cone Conformal Control (Minimax LHC-CC & LHC-CC-Seq).

    Supports clean ablation switches isolating every design choice:
    - score_mode: "minimax_lr" (prior-divided likelihood ratio, Ours),
                  "posterior_ratio" (v1 prior-confounded ratio),
                  "axis_aligned" (raw upper-cone mass q^(k)).
    - cert_mode:  "stratum_minimax" (per-stratum calibration on Y=y with p_cone^(k) = max_{y>=k} p^(y)),
                  "pooled_cone" (v1 pooled U_k calibration on Y>=k).
    """

    def __init__(
        self,
        alpha_cones: Optional[Dict[int, float]] = None,
        active_cones: Sequence[int] = DEFAULT_ACTIVE_CONES,
        score_mode: str = "minimax_lr",
        cert_mode: str = "stratum_minimax",
        tune_fraction: float = 0.40,
        lr_eps: float = 1e-6,
        posterior_eps: float = 0.02,
        redflag_esc_threshold: Optional[float] = None,
        spending_gamma: float = 0.75,
        use_qaly_prior_gate: bool = True,
        studentize_pct: float = 25.0,
        seed: int = 2027,
    ) -> None:
        self.alpha_cones = dict(alpha_cones or DEFAULT_ALPHA_CONES)
        self.active_cones = tuple(sorted(set(int(k) for k in active_cones)))
        self.score_mode = str(score_mode)
        self.cert_mode = str(cert_mode)
        self.tune_fraction = float(tune_fraction)
        self.lr_eps = float(lr_eps)
        self.posterior_eps = float(posterior_eps)
        self.redflag_esc_threshold = None if redflag_esc_threshold is None else float(redflag_esc_threshold)
        self.spending_gamma = float(spending_gamma)
        self.use_qaly_prior_gate = bool(use_qaly_prior_gate)
        self.studentize_pct = float(studentize_pct)
        self.seed = int(seed)

        self.pi_cal_hat: np.ndarray = np.full(5, 0.2, dtype=np.float64)
        self.benign_weights: np.ndarray = np.full(2, 0.5, dtype=np.float64)
        self.lambdas_star: np.ndarray = QALY_PRIOR_LAMBDAS.copy()
        self.landmark_scales: np.ndarray = np.ones(1, dtype=np.float64)
        self.cal_step_scores: Dict[int, np.ndarray] = {}
        self.cal_traj_min_scores: Dict[int, np.ndarray] = {}
        self.cal_traj_studentized_min_scores: Dict[int, np.ndarray] = {}
        self.max_steps: int = 1
        self.used_split_tune: bool = False
        self.used_external_tune: bool = False
        self.wald_gate_triggered: bool = False
        self.gate_mcnemar_pvalue: float = 1.0

    def _simplex_candidates(self) -> List[np.ndarray]:
        vals = sorted(set([0.005, 0.01, 0.02, 0.04] + [round(float(v), 4) for v in np.linspace(0.02, 0.96, 17)]))
        seen: set = set()
        cands: List[np.ndarray] = []
        for a in vals:
            for b in vals:
                c = 1.0 - a - b
                if c >= 0.005 - 1e-9:
                    vec = np.array([a, b, max(0.005, c)], dtype=np.float64)
                    vec = vec / np.sum(vec)
                    key = tuple(np.round(vec, 4).tolist())
                    if key not in seen:
                        seen.add(key)
                        cands.append(vec)
        akey = tuple(np.round(QALY_PRIOR_LAMBDAS, 4).tolist())
        if akey not in seen:
            seen.add(akey)
            cands.append(QALY_PRIOR_LAMBDAS.copy())
        return cands

    def _score_with_params(self, probs: np.ndarray, cone_k: int, lam: np.ndarray) -> np.ndarray:
        if self.score_mode == "axis_aligned":
            return upper_cone_mass(probs, cone_k)
        if self.score_mode == "posterior_ratio":
            return compute_posterior_ratio_score(
                probs, cone_k, blend_weights=lam, benign_eps=self.posterior_eps
            )
        if self.score_mode in ("minimax_lr", "fixed_qaly_lr"):
            return compute_minimax_lr_score(
                probs, self.pi_cal_hat, lam, benign_weights=self.benign_weights, eps=self.lr_eps
            )
        raise ValueError(f"Unknown score_mode: {self.score_mode}")

    def _tune_lambdas(self, tune_probs: np.ndarray, tune_y: np.ndarray) -> None:
        """Select simplex multipliers lambda* on D_val via 5-fold OOF CV + Bonferroni-McNemar gate."""
        p_ref = tune_probs[:, -1, :] if tune_probs.ndim == 3 else tune_probs
        ben_idx = np.where(tune_y <= 2)[0]
        if len(ben_idx) == 0:
            self.lambdas_star = QALY_PRIOR_LAMBDAS.copy()
            self.wald_gate_triggered = True
            self.gate_mcnemar_pvalue = 1.0
            return

        if self.score_mode == "minimax_lr":
            ell = p_ref / self.pi_cal_hat[None, :]
            den = ell[:, 0] * self.benign_weights[0] + ell[:, 1] * self.benign_weights[1] + self.lr_eps
            num_mat = ell[:, 2:5]
        elif self.score_mode == "posterior_ratio":
            den = p_ref[:, 0] + p_ref[:, 1] + self.posterior_eps
            num_mat = np.stack(
                [upper_cone_mass(p_ref, 3), upper_cone_mass(p_ref, 4), upper_cone_mass(p_ref, 5)],
                axis=1,
            )
        else:
            return

        strata = (3, 4, 5) if self.cert_mode == "stratum_minimax" else self.active_cones
        min_stratum_cnt = min(
            int(np.sum((tune_y == k) if self.cert_mode == "stratum_minimax" else (tune_y >= k)))
            for k in strata
        )
        if min_stratum_cnt < 3:
            self.lambdas_star = QALY_PRIOR_LAMBDAS.copy()
            self.wald_gate_triggered = True
            self.gate_mcnemar_pvalue = 1.0
            return

        rng = np.random.default_rng(self.seed)
        n_folds = 5
        folds = np.zeros(len(tune_y), dtype=np.int64)
        for cls in ISO_TIERS:
            c_idx = np.where(tune_y == cls)[0]
            if len(c_idx) == 0:
                continue
            for pos, ii in enumerate(rng.permutation(c_idx)):
                folds[ii] = pos % n_folds

        cands = self._simplex_candidates()

        def _oof_clear_vec(lam_vec: np.ndarray) -> np.ndarray:
            sc = (num_mat @ lam_vec) / den
            cleared_ben = np.zeros(len(ben_idx), dtype=bool)
            for f in range(n_folds):
                cal_m = folds != f
                te_ben_pos = np.where(folds[ben_idx] == f)[0]
                if len(te_ben_pos) == 0:
                    continue
                qs = []
                for k in strata:
                    mk = cal_m & ((tune_y == k) if self.cert_mode == "stratum_minimax" else (tune_y >= k))
                    if np.any(mk):
                        qs.append(float(np.quantile(sc[mk], float(np.clip(self.alpha_cones[k], 0.0, 1.0)))))
                if not qs:
                    continue
                cleared_ben[te_ben_pos] = sc[ben_idx[te_ben_pos]] <= min(qs)
            return cleared_ben

        base_cl = _oof_clear_vec(QALY_PRIOR_LAMBDAS)
        best_lam = QALY_PRIOR_LAMBDAS.copy()
        best_cl = base_cl
        best_score = float(np.mean(base_cl)) - 1e-12

        for lam in cands:
            cl = _oof_clear_vec(lam)
            # Pure Euclidean tie-breaking toward clinical QALY prior
            score = float(np.mean(cl)) - 1e-4 * float(np.sum((lam - QALY_PRIOR_LAMBDAS) ** 2))
            if score > best_score:
                best_score = score
                best_lam = lam.copy()
                best_cl = cl

        self.wald_gate_triggered = False
        self.gate_mcnemar_pvalue = 1.0
        if self.score_mode == "minimax_lr" and self.use_qaly_prior_gate and self.cert_mode == "stratum_minimax":
            n10 = int(np.sum(best_cl & ~base_cl))
            n01 = int(np.sum(~best_cl & base_cl))
            p_mcn = (
                float(stats.binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue)
                if (n10 + n01) > 0
                else 1.0
            )
            self.gate_mcnemar_pvalue = p_mcn
            if not (n10 > n01 and p_mcn < (0.05 / float(len(cands)))):
                self.lambdas_star = QALY_PRIOR_LAMBDAS.copy()
                self.wald_gate_triggered = True
                return

        self.lambdas_star = best_lam

    def fit(
        self,
        cal_probs: np.ndarray,
        cal_y_tier: np.ndarray,
        tune_probs: Optional[np.ndarray] = None,
        tune_y_tier: Optional[np.ndarray] = None,
    ) -> "MinimaxHarmConeCalibrator":
        """Fit two-stage Minimax LHC-CC calibrator.

        When external (tune_probs, tune_y_tier) from D_val subset D_train are provided,
        source priors pi_cal, simplex multipliers lambda*, and sequential landmark scales s_t
        are estimated strictly on D_val so 100% of D_cal is preserved untouched for certification.
        When tune_probs is None (standalone black-box mode), partitions D_cal 40%/60%.
        """
        probs = np.asarray(cal_probs, dtype=np.float64)
        y = np.asarray(cal_y_tier, dtype=np.int64)
        if probs.ndim == 2:
            probs = probs[:, None, :]
        n, t_len, _ = probs.shape
        self.max_steps = t_len

        self.used_split_tune = False
        self.used_external_tune = False
        self.wald_gate_triggered = False
        tune_arr = np.array([], dtype=np.int64)
        cert_arr = np.arange(n, dtype=np.int64)
        tp_seq: Optional[np.ndarray] = None
        ty_seq: Optional[np.ndarray] = None

        if tune_probs is not None and tune_y_tier is not None:
            tp = np.asarray(tune_probs, dtype=np.float64)
            ty = np.asarray(tune_y_tier, dtype=np.int64)
            if tp.ndim == 2:
                tp = tp[:, None, :]
            counts = np.array([float(np.sum(ty == t)) for t in ISO_TIERS], dtype=np.float64)
            self.pi_cal_hat = (counts + 1.0) / (float(np.sum(counts)) + 5.0)
            self.benign_weights = self.pi_cal_hat[:2] / np.maximum(np.sum(self.pi_cal_hat[:2]), 1e-8)
            self.used_external_tune = True
            tp_seq, ty_seq = tp, ty
            if self.score_mode == "fixed_qaly_lr":
                self.lambdas_star = QALY_PRIOR_LAMBDAS.copy()
            elif self.score_mode in ("minimax_lr", "posterior_ratio"):
                self._tune_lambdas(tp, ty)
            else:
                self.lambdas_star = QALY_PRIOR_LAMBDAS.copy()
        else:
            if self.score_mode in ("minimax_lr", "posterior_ratio") and n >= 100:
                rng = np.random.default_rng(self.seed)
                tune_idx: List[int] = []
                cert_idx: List[int] = []
                for tier in ISO_TIERS:
                    t_ids = np.where(y == tier)[0]
                    if len(t_ids) == 0:
                        continue
                    perm = rng.permutation(t_ids)
                    n_t = int(round(self.tune_fraction * len(perm)))
                    tune_idx.extend(perm[:n_t].tolist())
                    cert_idx.extend(perm[n_t:].tolist())
                y_cert_cand = y[np.array(cert_idx, dtype=np.int64)] if cert_idx else y
                min_stratum_cert = min(int(np.sum(y_cert_cand == k)) for k in (3, 4, 5))
                if len(tune_idx) >= 35 and min_stratum_cert >= 8:
                    tune_arr = np.array(sorted(tune_idx), dtype=np.int64)
                    cert_arr = np.array(sorted(cert_idx), dtype=np.int64)
                    self.used_split_tune = True

            y_prior_src = y[tune_arr] if self.used_split_tune else y
            counts = np.array([float(np.sum(y_prior_src == t)) for t in ISO_TIERS], dtype=np.float64)
            self.pi_cal_hat = (counts + 1.0) / (float(np.sum(counts)) + 5.0)
            self.benign_weights = self.pi_cal_hat[:2] / np.maximum(np.sum(self.pi_cal_hat[:2]), 1e-8)

            if self.score_mode == "fixed_qaly_lr":
                self.lambdas_star = QALY_PRIOR_LAMBDAS.copy()
            elif self.used_split_tune:
                tp_seq, ty_seq = probs[tune_arr], y[tune_arr]
                self._tune_lambdas(tp_seq, ty_seq)
            else:
                self.lambdas_star = QALY_PRIOR_LAMBDAS.copy()

        if t_len > 1 and tp_seq is not None and ty_seq is not None and np.any(ty_seq >= 3) and tp_seq.shape[1] == t_len:
            v_sc = self._score_with_params(tp_seq[ty_seq >= 3], 5, self.lambdas_star)
            self.landmark_scales = np.maximum(np.percentile(v_sc, self.studentize_pct, axis=0), 1e-6)
        else:
            self.landmark_scales = np.ones(t_len, dtype=np.float64)

        probs_cert = probs[cert_arr]
        y_cert = y[cert_arr]

        self.cal_step_scores = {}
        self.cal_traj_min_scores = {}
        self.cal_traj_studentized_min_scores = {}
        strata = (3, 4, 5) if self.cert_mode == "stratum_minimax" else self.active_cones
        for k in strata:
            mk = (y_cert == k) if self.cert_mode == "stratum_minimax" else (y_cert >= k)
            # Store full (N_cert_k, T) landmark-matched calibration matrix
            scores_k = self._score_with_params(probs_cert[mk], k, self.lambdas_star)
            self.cal_step_scores[k] = scores_k
            self.cal_traj_min_scores[k] = np.min(scores_k, axis=1)
            self.cal_traj_studentized_min_scores[k] = np.min(scores_k / self.landmark_scales[None, :], axis=1)
        return self

    def step_cone_pvalues(
        self,
        probs_step: np.ndarray,
        landmark_t: int = -1,
        use_traj_infimum: bool = False,
        use_studentized_infimum: bool = False,
        running_min_scores: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[int, np.ndarray]:
        """Compute upper-cone conformal p-values at exact landmark_t."""
        p = np.asarray(probs_step, dtype=np.float64)
        t_idx = int(landmark_t)
        if t_idx < 0:
            t_idx = self.max_steps + t_idx

        if self.cert_mode == "stratum_minimax":
            stratum_p: Dict[int, np.ndarray] = {}
            for y_stratum in (3, 4, 5):
                if running_min_scores is not None and y_stratum in running_min_scores:
                    sc = running_min_scores[y_stratum]
                else:
                    sc = self._score_with_params(p, y_stratum, self.lambdas_star)
                if use_studentized_infimum:
                    ref = self.cal_traj_studentized_min_scores[y_stratum]
                elif use_traj_infimum:
                    ref = self.cal_traj_min_scores[y_stratum]
                else:
                    ref = self.cal_step_scores[y_stratum][:, t_idx]
                stratum_p[y_stratum] = split_conformal_upper_pvalues(ref, sc)

            out: Dict[int, np.ndarray] = {}
            for k in self.active_cones:
                stacked = np.stack([stratum_p[y_s] for y_s in (3, 4, 5) if y_s >= k], axis=0)
                out[k] = np.max(stacked, axis=0)
            return out

        out_pooled: Dict[int, np.ndarray] = {}
        for k in self.active_cones:
            if running_min_scores is not None and k in running_min_scores:
                sc = running_min_scores[k]
            else:
                sc = self._score_with_params(p, k, self.lambdas_star)
            if use_studentized_infimum:
                ref = self.cal_traj_studentized_min_scores[k]
            elif use_traj_infimum:
                ref = self.cal_traj_min_scores[k]
            else:
                ref = self.cal_step_scores[k][:, t_idx]
            out_pooled[k] = split_conformal_upper_pvalues(ref, sc)
        return out_pooled

    def route_single_step(self, probs: np.ndarray, landmark_t: int = -1) -> np.ndarray:
        """Clear iff all upper cones satisfy p_cone^(k) <= alpha_k (plus optional red-flag gate)."""
        p = np.asarray(probs, dtype=np.float64)
        pvals = self.step_cone_pvalues(p, landmark_t=landmark_t, use_traj_infimum=False)
        clear_mask = np.ones(p.shape[0], dtype=bool)
        if self.redflag_esc_threshold is not None:
            clear_mask &= upper_cone_mass(p, 5) < self.redflag_esc_threshold
        for k in self.active_cones:
            clear_mask &= pvals[k] <= self.alpha_cones[k]
        return np.where(clear_mask, ACTION_CLEAR, ACTION_ESCALATE)

    def _alpha_spending_weights(self, t_len: int) -> np.ndarray:
        """Geometric alpha-spending / Ville e-process weights summing to 1 over T landmarks."""
        raw = np.array([self.spending_gamma ** (t_len - 1 - t) for t in range(t_len)], dtype=np.float64)
        return raw / np.sum(raw)

    def evaluate_sequential(
        self,
        probs_seq: np.ndarray,
        anytime_mode: str = "traj_infimum",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Landmark-matched sequential monitoring across T checkpoints.

        anytime_mode in {'studentized_infimum', 'traj_infimum', 'alpha_spending', 'bonferroni', 'naive_repeat'}.
        All modes match calibration scores strictly to landmark t via cal_step_scores[:, t].
        """
        probs = np.asarray(probs_seq, dtype=np.float64)
        n, t_len, _ = probs.shape
        if t_len > self.max_steps:
            raise ValueError(f"probs_seq has {t_len} steps > calibrated max_steps {self.max_steps}")

        actions = np.full(n, ACTION_ESCALATE, dtype=np.int64)
        stop_step = np.full(n, t_len, dtype=np.int64)
        decided = np.zeros(n, dtype=bool)
        spend_w = self._alpha_spending_weights(t_len)

        keys = (3, 4, 5) if self.cert_mode == "stratum_minimax" else self.active_cones
        running_min: Dict[int, np.ndarray] = {k: np.full(n, float("inf"), dtype=np.float64) for k in keys}

        for t in range(t_len):
            p_t = probs[:, t, :]
            if self.redflag_esc_threshold is not None:
                q5 = upper_cone_mass(p_t, 5)
                rf = (~decided) & (q5 >= self.redflag_esc_threshold)
                actions[rf] = ACTION_ESCALATE
                stop_step[rf] = t + 1
                decided |= rf

            if anytime_mode == "studentized_infimum":
                s_t = float(self.landmark_scales[t])
                for k in keys:
                    sc_t = self._score_with_params(p_t, k, self.lambdas_star) / s_t
                    running_min[k] = np.minimum(running_min[k], sc_t)
                pvals_t = self.step_cone_pvalues(
                    p_t, landmark_t=t, use_studentized_infimum=True, running_min_scores=running_min
                )
                mult = 1.0
            elif anytime_mode == "traj_infimum":
                for k in keys:
                    sc_t = self._score_with_params(p_t, k, self.lambdas_star)
                    running_min[k] = np.minimum(running_min[k], sc_t)
                pvals_t = self.step_cone_pvalues(
                    p_t, landmark_t=t, use_traj_infimum=True, running_min_scores=running_min
                )
                mult = 1.0
            elif anytime_mode == "alpha_spending":
                pvals_t = self.step_cone_pvalues(p_t, landmark_t=t, use_traj_infimum=False)
                mult = float(spend_w[t])
            elif anytime_mode == "bonferroni":
                pvals_t = self.step_cone_pvalues(p_t, landmark_t=t, use_traj_infimum=False)
                mult = 1.0 / float(max(t_len, 1))
            elif anytime_mode == "naive_repeat":
                pvals_t = self.step_cone_pvalues(p_t, landmark_t=t, use_traj_infimum=False)
                mult = 1.0
            else:
                raise ValueError(f"Unknown anytime_mode: {anytime_mode}")

            all_safe = np.ones(n, dtype=bool)
            for k in self.active_cones:
                all_safe &= pvals_t[k] <= (self.alpha_cones[k] * mult)

            clear_now = (~decided) & all_safe
            actions[clear_now] = ACTION_CLEAR
            stop_step[clear_now] = t + 1
            decided |= clear_now

        return actions, stop_step


# ===========================================================================
# Baselines: BayesCost, EM Label-Shift, S5-SCP, QALY-CRC, EM-Weighted CRC, Mondrian
# ===========================================================================

def route_scalar_bayes_cost(
    probs: np.ndarray,
    econ: QueueingConfig,
    safety_multiplier: float = 1.0,
) -> np.ndarray:
    """Clear iff unmitigated expected harm <= clinician review + residual escalated harm."""
    losses = np.array([econ.miss_harm_usd(k) for k in ISO_TIERS], dtype=np.float64) * float(safety_multiplier)
    clear_cost = probs @ losses
    esc_cost = econ.clinician_review_cost_usd + econ.eta_0 * clear_cost
    return np.where(clear_cost <= esc_cost, ACTION_CLEAR, ACTION_ESCALATE)


def estimate_em_label_shift_posteriors(
    cal_y_tier: np.ndarray,
    test_probs: np.ndarray,
    cal_probs: Optional[np.ndarray] = None,
    max_iter: int = 80,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Saerens et al. (2002) EM test-time label-shift adaptation from unlabeled test posteriors."""
    counts = np.bincount(np.asarray(cal_y_tier, dtype=np.int64) - 1, minlength=5).astype(np.float64)
    pi_emp = (counts + 1.0) / (np.sum(counts) + 5.0)
    pi_train = (
        np.mean(np.asarray(cal_probs, dtype=np.float64), axis=0)
        if cal_probs is not None
        else pi_emp
    )
    pi_train = np.clip(pi_train, 1e-4, 1.0)
    pi_train = pi_train / np.sum(pi_train)

    p_te = np.clip(np.asarray(test_probs, dtype=np.float64), 1e-8, 1.0)
    pi_cur = pi_train.copy()
    post = p_te.copy()
    for _ in range(max_iter):
        ratio = pi_cur / pi_train
        unnorm = p_te * ratio[None, :]
        post = unnorm / np.sum(unnorm, axis=1, keepdims=True)
        pi_new = np.mean(post, axis=0)
        if np.max(np.abs(pi_new - pi_cur)) < tol:
            pi_cur = pi_new
            break
        pi_cur = pi_new
    return post, pi_cur


def route_s5_only_scp(
    cal_probs: np.ndarray,
    cal_y_tier: np.ndarray,
    test_probs: np.ndarray,
    alpha_5: float = 0.010,
) -> np.ndarray:
    """Split conformal barrier strictly over S5 (leaves S4 and S3 uncontrolled)."""
    m5 = np.asarray(cal_y_tier, dtype=np.int64) >= 5
    cal_s5 = upper_cone_mass(cal_probs[m5], 5)
    test_s5 = upper_cone_mass(test_probs, 5)
    p5 = split_conformal_upper_pvalues(cal_s5, test_s5)
    return np.where(p5 <= alpha_5, ACTION_CLEAR, ACTION_ESCALATE)


def route_qaly_crc(
    cal_probs: np.ndarray,
    cal_y_tier: np.ndarray,
    test_probs: np.ndarray,
    econ: QueueingConfig,
    qaly_budget: Optional[float] = None,
    alpha_cones: Optional[Dict[int, float]] = None,
) -> Tuple[np.ndarray, float]:
    """Angelopoulos et al. (JMLR 2024) Conformal Risk Control over active harm tiers S3 - S5."""
    n = len(cal_y_tier)
    cal_y = np.asarray(cal_y_tier, dtype=np.int64)
    norm_qaly_vec = np.array(
        [0.0, 0.0, float(econ.qaly_loss_by_tier[3]), float(econ.qaly_loss_by_tier[4]), float(econ.qaly_loss_by_tier[5])],
        dtype=np.float64,
    )
    norm_qaly_vec /= max(norm_qaly_vec[-1], 1e-8)

    cal_scores = np.asarray(cal_probs, dtype=np.float64) @ norm_qaly_vec
    test_scores = np.asarray(test_probs, dtype=np.float64) @ norm_qaly_vec
    cal_losses = np.where(cal_y >= 3, econ.normalized_qaly_loss(cal_y), 0.0)

    if qaly_budget is None:
        ac = alpha_cones or DEFAULT_ALPHA_CONES
        pi_cal = np.array([float(np.mean(cal_y == k)) for k in ISO_TIERS], dtype=np.float64)
        qaly_budget = sum(norm_qaly_vec[k - 1] * pi_cal[k - 1] * ac[k] for k in (3, 4, 5))
        qaly_budget = max(float(qaly_budget), 1.5 / (n + 1))

    order = np.argsort(cal_scores, kind="mergesort")
    sorted_s = cal_scores[order]
    cum_losses = np.cumsum(cal_losses[order])
    rhs = (n + 1) * float(qaly_budget) - 1.0
    valid = np.where(cum_losses <= rhs + 1e-12)[0]
    theta_hat = -1.0 if len(valid) == 0 else float(sorted_s[int(valid[-1])])
    actions = np.where(test_scores <= theta_hat, ACTION_CLEAR, ACTION_ESCALATE)
    return actions, theta_hat


def route_em_weighted_qaly_crc(
    cal_probs: np.ndarray,
    cal_y_tier: np.ndarray,
    test_probs: np.ndarray,
    econ: QueueingConfig,
    alpha_cones: Optional[Dict[int, float]] = None,
    target_batch_size: Optional[int] = None,
    max_weight: float = 50.0,
    seed: int = 2027,
) -> Tuple[np.ndarray, dict]:
    """Label-shift importance-weighted QALY-CRC using unlabeled EM target prior estimation.

    When target_batch_size is provided, partitions test_probs into arriving target batches of size
    target_batch_size and runs EM + weighted CRC independently per batch to model small-clinic
    deployment without cross-batch peeking.
    """
    ac = alpha_cones or DEFAULT_ALPHA_CONES
    cal_p = np.asarray(cal_probs, dtype=np.float64)
    cal_y = np.asarray(cal_y_tier, dtype=np.int64)
    te_p = np.asarray(test_probs, dtype=np.float64)
    n_te = len(te_p)

    counts = np.bincount(cal_y - 1, minlength=5).astype(np.float64)
    pi_cal = (counts + 1.0) / (np.sum(counts) + 5.0)
    norm_qaly_vec = np.array(
        [0.0, 0.0, float(econ.qaly_loss_by_tier[3]), float(econ.qaly_loss_by_tier[4]), float(econ.qaly_loss_by_tier[5])],
        dtype=np.float64,
    )
    norm_qaly_vec /= max(norm_qaly_vec[-1], 1e-8)
    cal_losses = np.where(cal_y >= 3, econ.normalized_qaly_loss(cal_y), 0.0)

    def _run_batch(batch_p: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        em_te_p, pi_tgt = estimate_em_label_shift_posteriors(cal_y, batch_p, cal_probs=cal_p)
        ratio = np.clip(pi_tgt / pi_cal, 1e-3, float(max_weight))
        w_cal = ratio[cal_y - 1]
        w_max = float(np.max(ratio))

        em_cal_unnorm = cal_p * ratio[None, :]
        em_cal_p = em_cal_unnorm / np.maximum(np.sum(em_cal_unnorm, axis=1, keepdims=True), 1e-8)

        cal_sc = em_cal_p @ norm_qaly_vec
        te_sc = em_te_p @ norm_qaly_vec
        budget = sum(norm_qaly_vec[k - 1] * pi_tgt[k - 1] * ac[k] for k in (3, 4, 5))
        budget = max(float(budget), w_max / (float(np.sum(w_cal)) + w_max) + 1e-6)

        order = np.argsort(cal_sc, kind="mergesort")
        sorted_s = cal_sc[order]
        cum_w_loss = np.cumsum(w_cal[order] * cal_losses[order])
        denom = float(np.sum(w_cal)) + w_max
        risk_curve = (cum_w_loss + w_max) / denom
        valid = np.where(risk_curve <= budget + 1e-12)[0]
        theta = -1.0 if len(valid) == 0 else float(sorted_s[int(valid[-1])])
        return np.where(te_sc <= theta, ACTION_CLEAR, ACTION_ESCALATE), theta, pi_tgt

    if target_batch_size is None or target_batch_size >= n_te:
        act, theta, pi_tgt = _run_batch(te_p)
        return act, {
            "theta": float(theta),
            "pi_em_s5": float(pi_tgt[4]),
            "pi_em_s4": float(pi_tgt[3]),
            "max_weight": float(np.max(np.clip(pi_tgt / pi_cal, 1e-3, max_weight))),
        }

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_te)
    actions = np.empty(n_te, dtype=np.int64)
    thetas: List[float] = []
    pi_s5_list: List[float] = []
    bsz = max(1, int(target_batch_size))
    for start in range(0, n_te, bsz):
        b_idx = perm[start : start + bsz]
        b_act, b_th, b_pi = _run_batch(te_p[b_idx])
        actions[b_idx] = b_act
        thetas.append(b_th)
        pi_s5_list.append(float(b_pi[4]))
    return actions, {
        "theta_mean": float(np.mean(thetas)),
        "theta_std": float(np.std(thetas)),
        "pi_em_s5_std": float(np.std(pi_s5_list)),
    }


def route_mondrian_conformal(
    cal_probs: np.ndarray,
    cal_y_tier: np.ndarray,
    test_probs: np.ndarray,
    alpha_per_tier: Optional[Dict[int, float]] = None,
) -> np.ndarray:
    """Class-conditional Mondrian Conformal Prediction using exact split_conformal_upper_pvalues."""
    if alpha_per_tier is None:
        alpha_per_tier = {1: 0.15, 2: 0.15, 3: 0.040, 4: 0.020, 5: 0.010}
    clear_mask = np.ones(test_probs.shape[0], dtype=bool)
    for tier in (3, 4, 5):
        mask = cal_y_tier == tier
        if not np.any(mask):
            clear_mask[:] = False
            continue
        p_tier = split_conformal_upper_pvalues(cal_probs[mask, tier - 1], test_probs[:, tier - 1])
        clear_mask &= p_tier <= float(alpha_per_tier[tier])
    return np.where(clear_mask, ACTION_CLEAR, ACTION_ESCALATE)


# ===========================================================================
# Single-Horizon Evaluation & Paired Significance Tests
# ===========================================================================

def evaluate_predictions(
    method: str,
    actions: np.ndarray,
    y_tier: np.ndarray,
    econ: Optional[QueueingConfig] = None,
    n_boot: int = 1000,
    seed: int = 2027,
) -> EvaluationMetrics:
    """Compute upper-cone miss rates, benign autonomy, QALY risk, uncap NMB, and break-even cost."""
    if econ is None:
        econ = QueueingConfig()
    act = np.asarray(actions, dtype=np.int64)
    y = np.asarray(y_tier, dtype=np.int64)
    n = len(y)
    cleared = act == ACTION_CLEAR
    escalated = act == ACTION_ESCALATE

    def _cone_miss(k: int) -> float:
        m = y >= k
        return float(np.mean(cleared[m])) if np.any(m) else 0.0

    r_s5 = _cone_miss(5)
    r_s4 = _cone_miss(4)
    r_s3 = _cone_miss(3)
    r_s2 = _cone_miss(2)
    benign_mask = y <= 2
    eff_benign = float(np.mean(cleared[benign_mask])) if np.any(benign_mask) else 0.0

    qaly_risk = float(np.mean(np.where(cleared, econ.normalized_qaly_loss(y), 0.0)))

    harm_table = np.array([econ.miss_harm_usd(int(t)) for t in y], dtype=np.float64)
    incurred = np.where(cleared, harm_table, econ.clinician_review_cost_usd + econ.eta_0 * harm_table)
    baseline_esc = econ.clinician_review_cost_usd + econ.eta_0 * harm_table
    nmb_per_case = baseline_esc - incurred

    n_clear = int(np.sum(cleared))
    breakeven: Optional[float] = (
        float((1.0 - econ.eta_0) * np.sum(harm_table[cleared]) / n_clear) if n_clear > 0 else None
    )

    rng = np.random.default_rng(seed)
    idx_boot = rng.integers(0, n, size=(n_boot, n))
    s5_boot = np.empty(n_boot, dtype=np.float64)
    eff_boot = np.empty(n_boot, dtype=np.float64)
    nmb_boot = np.mean(nmb_per_case[idx_boot], axis=1)
    y_b = y[idx_boot]
    cl_b = cleared[idx_boot]
    for b in range(n_boot):
        m5 = y_b[b] >= 5
        s5_boot[b] = np.mean(cl_b[b][m5]) if np.any(m5) else 0.0
        mb = y_b[b] <= 2
        eff_boot[b] = np.mean(cl_b[b][mb]) if np.any(mb) else 0.0

    return EvaluationMetrics(
        method=method,
        n_cases=n,
        r_s5=r_s5,
        r_s4=r_s4,
        r_s3=r_s3,
        r_s2=r_s2,
        eff_benign=eff_benign,
        qaly_risk=qaly_risk,
        escalation_rate=float(np.mean(escalated)),
        clearance_rate=float(np.mean(cleared)),
        nmb_usd_per_case=float(np.mean(nmb_per_case)),
        breakeven_c_clin_usd=breakeven,
        r_s5_ci=(float(np.percentile(s5_boot, 2.5)), float(np.percentile(s5_boot, 97.5))),
        eff_benign_ci=(float(np.percentile(eff_boot, 2.5)), float(np.percentile(eff_boot, 97.5))),
        nmb_ci=(float(np.percentile(nmb_boot, 2.5)), float(np.percentile(nmb_boot, 97.5))),
    )


def paired_nmb_wilcoxon(
    actions_a: np.ndarray,
    actions_b: np.ndarray,
    y_tier: np.ndarray,
    econ: Optional[QueueingConfig] = None,
) -> float:
    """Two-sided Wilcoxon signed-rank p-value comparing per-patient uncapacitated NMB of A vs B."""
    if econ is None:
        econ = QueueingConfig()
    harm_table = np.array([econ.miss_harm_usd(int(t)) for t in y_tier], dtype=np.float64)
    base = econ.clinician_review_cost_usd + econ.eta_0 * harm_table

    def _nmb(act: np.ndarray) -> np.ndarray:
        cl = act == ACTION_CLEAR
        loss = np.where(cl, harm_table, base)
        return base - loss

    diff = _nmb(actions_a) - _nmb(actions_b)
    if np.allclose(diff, 0.0):
        return 1.0
    _, p = stats.wilcoxon(diff, alternative="two-sided")
    return float(p)


def route_raw_scalar_conformal(
    cal_scores: np.ndarray,
    cal_y_tier: np.ndarray,
    test_scores: np.ndarray,
    alpha_cones: Dict[int, float],
    active_cones: Sequence[int] = DEFAULT_ACTIVE_CONES,
) -> np.ndarray:
    """True 0-parameter conformal wrapper directly on a hospital-deployed 1D risk score.

    Uses zero training split and zero fitted model parameters: certifies stratum-monotone
    upper-cone split-conformal p-values strictly on cal_scores.
    """
    cs = np.asarray(cal_scores, dtype=np.float64)
    cy = np.asarray(cal_y_tier, dtype=np.int64)
    ts = np.asarray(test_scores, dtype=np.float64)
    stratum_p: Dict[int, np.ndarray] = {}
    for y_s in (3, 4, 5):
        stratum_p[y_s] = split_conformal_upper_pvalues(cs[cy == y_s], ts)
    clear_mask = np.ones(len(ts), dtype=bool)
    for k in active_cones:
        p_cone = np.max(np.stack([stratum_p[y_s] for y_s in (3, 4, 5) if y_s >= k], axis=0), axis=0)
        clear_mask &= p_cone <= float(alpha_cones[k])
    return np.where(clear_mask, ACTION_CLEAR, ACTION_ESCALATE)


def mcnemar_benign_pvalue(
    actions_a: np.ndarray,
    actions_b: np.ndarray,
    y_tier: np.ndarray,
) -> float:
    """Exact two-sided McNemar binomial p-value comparing benign S1:2 clearance of A vs B."""
    ben = np.asarray(y_tier, dtype=np.int64) <= 2
    ca = np.asarray(actions_a, dtype=np.int64)[ben] == ACTION_CLEAR
    cb = np.asarray(actions_b, dtype=np.int64)[ben] == ACTION_CLEAR
    n_10 = int(np.sum(ca & ~cb))
    n_01 = int(np.sum(~ca & cb))
    n_disc = n_10 + n_01
    if n_disc == 0:
        return 1.0
    res = stats.binomtest(n_10, n=n_disc, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def compute_pac_alpha_cones(
    cal_y: np.ndarray,
    target_alphas: Dict[int, float],
    delta: float = 0.10,
) -> Dict[int, float]:
    """Compute exact Vovk (2012) Beta-quantile (1 - delta)-PAC rank cutoffs per harm stratum."""
    y = np.asarray(cal_y, dtype=np.int64)
    out: Dict[int, float] = {}
    for k in (3, 4, 5):
        n_k = int(np.sum(y == k))
        a_k = float(target_alphas[k])
        k_pac = 0
        for cand in range(1, n_k + 1):
            tail_prob = 1.0 - float(stats.beta.cdf(a_k, cand, n_k + 1 - cand))
            if tail_prob <= float(delta) + 1e-12:
                k_pac = cand
            else:
                break
        out[k] = float(k_pac / (n_k + 1.0)) if n_k > 0 else 0.0
    return out


def beta_binomial_single_split_exceedance_prob(
    n_cal_y: int,
    n_test_y: int,
    alpha_y: float,
) -> float:
    """Exact Beta-Binomial probability P(M_y / N_test_y > alpha_y) under continuous i.i.d. scores."""
    n_c = int(n_cal_y)
    n_t = int(n_test_y)
    k_y = int(np.floor((n_c + 1) * float(alpha_y)))
    if k_y < 1 or n_t < 1:
        return 0.0
    max_ok = int(np.floor(n_t * float(alpha_y) + 1e-9))
    return float(1.0 - stats.betabinom.cdf(max_ok, n_t, k_y, n_c + 1 - k_y))


def _one_sided_ks_sup(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Exact one-sided KS supremum sup_r (F_a(r) - F_b(r))_+ without SciPy warnings."""
    a = np.sort(np.asarray(sample_a, dtype=np.float64))
    b = np.sort(np.asarray(sample_b, dtype=np.float64))
    if len(a) == 0 or len(b) == 0:
        return 0.0
    grid = np.unique(np.concatenate([a, b]))
    fa = np.searchsorted(a, grid, side="right") / float(len(a))
    fb = np.searchsorted(b, grid, side="right") / float(len(b))
    return float(np.max(np.maximum(0.0, fa - fb)))


def compute_covariate_shift_ks_audit(
    cal_scores: np.ndarray,
    cal_y: np.ndarray,
    target_scores: np.ndarray,
    target_y: np.ndarray,
) -> dict:
    """Compute directional one-sided KS shifts: d_KS^- (harm leftward) and d_KS^+ (benign rightward)."""
    cs = np.asarray(cal_scores, dtype=np.float64)
    cy = np.asarray(cal_y, dtype=np.int64)
    ts = np.asarray(target_scores, dtype=np.float64)
    ty = np.asarray(target_y, dtype=np.int64)

    d_s5 = _one_sided_ks_sup(ts[ty == 5], cs[cy == 5])
    d_s4 = _one_sided_ks_sup(ts[ty == 4], cs[cy == 4])
    d_s3 = _one_sided_ks_sup(ts[ty == 3], cs[cy == 3])
    d_ben_plus = _one_sided_ks_sup(cs[cy <= 2], ts[ty <= 2])
    return {
        "d_ks_minus_s5": d_s5,
        "d_ks_minus_s4": d_s4,
        "d_ks_minus_s3": d_s3,
        "max_d_ks_minus_u3": float(max(d_s3, d_s4, d_s5)),
        "d_ks_plus_benign": d_ben_plus,
    }


def route_barber_weighted_local_recalibration(
    calibrator: MinimaxHarmConeCalibrator,
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    local_probs: np.ndarray,
    local_y: np.ndarray,
    test_probs: np.ndarray,
    tau_prior: float = 15.0,
) -> np.ndarray:
    """Zero-retraining Barber et al. (2023) weighted source+local stratum-minimax recalibration."""
    loc_y = np.asarray(local_y, dtype=np.int64)
    te_p = np.asarray(test_probs, dtype=np.float64)
    if len(loc_y) == 0:
        return calibrator.route_single_step(te_p)

    c_p = np.asarray(cal_probs, dtype=np.float64)
    c_y = np.asarray(cal_y, dtype=np.int64)
    l_p = np.asarray(local_probs, dtype=np.float64)

    sc_cal = calibrator._score_with_params(c_p, 5, calibrator.lambdas_star)
    sc_loc = calibrator._score_with_params(l_p, 5, calibrator.lambdas_star)
    sc_test = calibrator._score_with_params(te_p, 5, calibrator.lambdas_star)

    stratum_p: Dict[int, np.ndarray] = {}
    for y_s in (3, 4, 5):
        s_src = sc_cal[c_y == y_s]
        s_loc = sc_loc[loc_y == y_s]
        n_ly = len(s_loc)
        w_min_tot = 2.0 / float(calibrator.alpha_cones[y_s])
        gamma_floor = max(0.0, (w_min_tot - n_ly) / max(len(s_src), 1))
        gamma_y = min(1.0, max(gamma_floor, float(tau_prior) / (float(tau_prior) + n_ly)))
        s_all = np.concatenate([s_src, s_loc])
        w_all = np.concatenate([np.full(len(s_src), gamma_y, dtype=np.float64), np.ones(n_ly, dtype=np.float64)])
        order = np.argsort(s_all, kind="mergesort")
        s_sorted = s_all[order]
        w_cum = np.concatenate([[0.0], np.cumsum(w_all[order])])
        idx = np.searchsorted(s_sorted, sc_test, side="right")
        stratum_p[y_s] = (1.0 + w_cum[idx]) / (1.0 + w_cum[-1])

    clear_mask = np.ones(len(te_p), dtype=bool)
    if calibrator.redflag_esc_threshold is not None:
        clear_mask &= upper_cone_mass(te_p, 5) < calibrator.redflag_esc_threshold
    for k in calibrator.active_cones:
        p_cone = np.max(np.stack([stratum_p[y_s] for y_s in (3, 4, 5) if y_s >= k], axis=0), axis=0)
        clear_mask &= p_cone <= float(calibrator.alpha_cones[k])
    return np.where(clear_mask, ACTION_CLEAR, ACTION_ESCALATE)


def clopper_pearson_upper_bound(
    k_failures: int,
    n_trials: int,
    confidence: float = 0.95,
) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound for binomial proportion k/n."""
    k = int(k_failures)
    n = int(n_trials)
    if n <= 0:
        return 0.0
    if k >= n:
        return 1.0
    return float(stats.beta.ppf(float(confidence), k + 1, n - k))
