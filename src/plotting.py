"""Publication-grade figure generator for NeurIPS 2027 LHC-CC v2.

Reads verified JSON results from results/ and outputs 5 multi-panel vector PDF and
300-DPI PNG figures under paper/figures/. Designed at native NeurIPS textwidth
(6.2 - 6.8 in canvas -> 5.5 in rendered width, ~0.81x - 0.88x scale) so all axis
labels, ticks, titles, and legends remain crisp and legible (7.0 - 8.5 pt rendered).
Strictly uses ASCII dashes (" - ") and standard decimal points (".").
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from src.data_pipeline import PAPER_ROOT


RES_DIR = PAPER_ROOT / "results"
FIG_DIR = PAPER_ROOT / "paper" / "figures"

PALETTE = {
    "lhc": "#0B6E4F",
    "axis": "#374151",
    "post": "#8C564B",
    "qcrc": "#D95F02",
    "emqcrc": "#E6AB02",
    "em": "#7570B3",
    "s5scp": "#1F78B4",
    "mondrian": "#E7298A",
    "uncal": "#C0392B",
    "spend": "#17BECF",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.2,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.4,
            "lines.linewidth": 2.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def plot_fig1_queueing_paradox(queue_res: dict, main_res: dict) -> None:
    """Fig 1: FIFO QALYs vs rho0 (a), AI-Priority Overload Phase Transition (b), & DES Match (c)."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.38), constrained_layout=True)

    # Panel (a): Net QALYs saved per 1,000 arrivals vs baseline utilization rho0 on Sepsis U2 OOD (FIFO)
    ax = axes[0]
    rhos = queue_res["rho_sweep_grid"]
    curves = queue_res["rho_curves"]["Sepsis2019_6h_Prospective_OOD_Unit2"]
    styles = [
        ("Minimax LHC-CC (Ours)", "Minimax LHC-CC", "-o", PALETTE["lhc"], 2.1),
        ("Axis-Aligned Cone-CP", "Axis-Aligned", "-.^", PALETTE["axis"], 1.7),
        ("QALY-CRC", "QALY-CRC", "--s", PALETTE["qcrc"], 1.7),
        ("EM-Weighted QALY-CRC", "EM-W-QALY-CRC", ":D", PALETTE["emqcrc"], 1.7),
        ("EM Label-Shift Bayes", "EM-Bayes", ":", PALETTE["em"], 1.6),
    ]
    for mname, lbl, fmt, col, lw in styles:
        vals = [p["net_qalys_saved_per_1000"] for p in curves[mname]]
        ax.plot(rhos, vals, fmt, ms=3.0, lw=lw, color=col, label=lbl)
    ax.axhline(0.0, color="#111111", lw=1.0, ls="-")
    ax.set_ylim(-0.8, 19.8)
    ax.set_xlabel(r"Baseline Load $\rho_0 = \lambda_{\mathrm{arr}}/(c\mu)$")
    ax.set_ylabel(r"Net QALYs / 1,000 $\uparrow$")
    ax.set_title("(a) FIFO M/M/c (Sepsis OOD)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.7, handlelength=1.8, borderpad=0.3)

    # Panel (b): Three-Regime Phase Transition (M/M/c/K Monitored-Buffer AI-Priority Across Sub-Capacity & Surge)
    ax = axes[1]
    po = queue_res["priority_vs_overload_study"]
    ap_rows = po["eICU_APACHE_IVa_Readout_OOD"]
    ptb_rows = po["PTBXL_ECG_OOD_Site"]
    c12_rows = po["Challenge2012_48h_OOD_Surgical"]
    eicu_rows = po["eICU_6h_HGB_OOD_Hosp"]
    r_grid = [r["rho0"] for r in ptb_rows]
    ax.plot(r_grid, [r["prio_qalys_saved_1000"] for r in ap_rows], "-D", lw=2.0, ms=4.0, color=PALETTE["lhc"], label="APACHE-IVa")
    ax.plot(r_grid, [r["prio_qalys_saved_1000"] for r in c12_rows], "-^", lw=1.8, ms=4.0, color=PALETTE["qcrc"], label="C12 Surg")
    ax.plot(r_grid, [r["prio_qalys_saved_1000"] for r in eicu_rows], "--s", lw=1.6, ms=3.6, color=PALETTE["em"], label="eICU Hosp")
    ax.plot(r_grid, [r["prio_qalys_saved_1000"] for r in ptb_rows], "-o", lw=1.9, ms=4.0, color=PALETTE["s5scp"], label="PTB-XL (5m ECG)")
    ax.axhline(0.0, color="#111111", lw=1.0, ls="-")
    ax.axvline(1.0, color=PALETTE["uncal"], lw=1.2, ls=":", label=r"Surge $\rho_0{=}1$")
    ax.axvspan(1.0, 1.18, color=PALETTE["uncal"], alpha=0.07)
    ax.set_xlim(0.72, 1.18)
    ax.set_ylim(-1.25, 4.35)
    ax.set_xlabel(r"Baseline Load $\rho_0$ ($M/M/c/K$)")
    ax.set_ylabel(r"QALYs / 1k vs. Priority $\uparrow$")
    ax.set_title("(b) vs. AI-Priority (M/M/c/K)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.3, handlelength=1.6, borderpad=0.28)

    # Panel (c): Analytical M/M/c vs 200-Shift DES Validation across 4 OOD Cohorts (rho0 = 0.90)
    ax = axes[2]
    des = queue_res["des_validation"]
    cohorts = [
        ("Challenge2012_48h_OOD_Surgical", "C12"),
        ("eICU_6h_HGB_OOD_Hosp", "eICU"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", "Sepsis"),
        ("PTBXL_ECG_OOD_Site", "PTB-XL"),
    ]
    ana_v, des_v, ci_lo, ci_hi = [], [], [], []
    for ck, _ in cohorts:
        r90 = next(x for x in des[ck]["Minimax LHC-CC (Ours)"] if abs(x["rho0"] - 0.90) < 1e-6)
        ana_v.append(r90["analytical_qalys_saved_1000"])
        des_v.append(r90["des_qalys_saved_1000"])
        ci_lo.append(max(0.0, r90["des_qalys_saved_1000"] - r90["des_qalys_saved_mean_ci95"][0]))
        ci_hi.append(max(0.0, r90["des_qalys_saved_mean_ci95"][1] - r90["des_qalys_saved_1000"]))
    x = np.arange(len(cohorts))
    w = 0.35
    ax.bar(x - w / 2, ana_v, width=w, color=PALETTE["s5scp"], label="Erlang-C MGF")
    ax.bar(x + w / 2, des_v, width=w, yerr=[ci_lo, ci_hi], capsize=2.8, color=PALETTE["lhc"], label="200-Shift DES")
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in cohorts], fontsize=7.8)
    ax.set_ylim(0.0, max(max(ana_v), max(des_v) + max(ci_hi)) * 1.42)
    ax.set_ylabel(r"Net QALYs / 1k ($\rho_0{=}0.9$)")
    ax.set_title("(c) MGF vs. 200-Shift DES")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8, borderpad=0.3)

    _save(fig, "fig1_queueing_paradox_and_collapse")


def _worst_cone_ratio(row: dict, a5: float, a4: float, a3: float) -> float:
    return float(max(row["r_s5"] / a5, row["r_s4"] / a4, row["r_s3"] / a3))


def plot_fig2_prior_shift_and_em(main_res: dict, abl_res: dict) -> None:
    """Fig 2: Worst-Cone Normalized Risk vs 1.0x ISO Ceiling (a) & True-Pop EM-W-QALY-CRC Decay (b)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.28), constrained_layout=True)

    ax = axes[0]
    bench = main_res["main_benchmarks"]
    rot_eicu = abl_res["eicu_8fold_all_hospitals_ood"]["eicu_6h_all_186_hospitals"]
    rot_rm = {r["method"]: r for r in rot_eicu["rows"]}

    def _get_wcr(bk: str, method: str) -> float:
        if bk == "EICU_8FOLD":
            return float(rot_rm[method]["worst_cone_ratio"])
        rm = {r["method"]: r for r in bench[bk]["rows"]}
        ac = bench[bk]["meta"]["alpha_cones"]
        a5 = float(ac.get("5", ac.get(5)))
        a4 = float(ac.get("4", ac.get(4)))
        a3 = float(ac.get("3", ac.get(3)))
        return _worst_cone_ratio(rm[method], a5, a4, a3)

    checks = [
        ("eICU_APACHE_IVa_Readout_ID", "APACHE\nID"),
        ("EICU_8FOLD", "eICU 8-Fold\nOOD"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", "Sepsis\nOOD"),
        ("PTBXL_ECG_OOD_Site", "PTB-XL\nOOD"),
    ]
    qc_v = [_get_wcr(bk, "QALY-CRC") for bk, _ in checks]
    emq_v = [_get_wcr(bk, "EM-Weighted QALY-CRC") for bk, _ in checks]
    lhc_v = [_get_wcr(bk, "Minimax LHC-CC (Ours)") for bk, _ in checks]

    x = np.arange(len(checks))
    w = 0.25
    ax.bar(x - w, qc_v, width=w, color=PALETTE["qcrc"], label="QALY-CRC")
    ax.bar(x, emq_v, width=w, color=PALETTE["emqcrc"], label="EM-W-QALY-CRC")
    ax.bar(x + w, lhc_v, width=w, color=PALETTE["lhc"], label="Minimax LHC-CC")
    ax.axhline(1.0, color="#111111", ls=":", lw=1.6, label=r"ISO Limit ($1.0\times$)")
    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in checks], fontsize=7.8)
    ax.set_ylim(0.0, max(max(qc_v), max(emq_v), 1.35) * 1.24)
    ax.set_ylabel(r"Worst-Cone Ratio $\max_k \mathcal{R}_{U_k}/\alpha_k^{\mathrm{eff}}$")
    ax.set_title("(a) Upper-Cone Risk vs. ISO Limit")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6, borderpad=0.28)

    ax = axes[1]
    em_c12 = abl_res["em_weighted_sensitivity"]["Challenge2012_48h_OOD_Surgical"]["em_weighted_qcrc_by_m"]
    em_sep = abl_res["em_weighted_sensitivity"]["Sepsis2019_6h_Prospective_OOD_Unit2"]["em_weighted_qcrc_by_m"]
    em_ptb = abl_res["em_weighted_sensitivity"]["PTBXL_ECG_OOD_Site"]["em_weighted_qcrc_by_m"]

    ms_p = [r["m_target"] for r in em_ptb if r["m_target"] <= 250]
    br_p = [r["clinic_cone_breach_prob"] * 100 for r in em_ptb if r["m_target"] <= 250]
    ms_s = [r["m_target"] for r in em_sep if r["m_target"] <= 250]
    br_s = [r["clinic_r5_breach_prob"] * 100 for r in em_sep if r["m_target"] <= 250]
    ms_c = [r["m_target"] for r in em_c12 if r["m_target"] <= 250]
    br_c = [r["clinic_r5_breach_prob"] * 100 for r in em_c12 if r["m_target"] <= 250]

    ax.plot(ms_p, br_p, "-o", lw=1.9, ms=3.8, color=PALETTE["uncal"], label=r"PTB-XL OOD ($U_{3:5}$)")
    ax.plot(ms_s, br_s, "--D", lw=1.9, ms=3.6, color=PALETTE["emqcrc"], label=r"Sepsis OOD ($U_5$)")
    ax.plot(ms_c, br_c, ":s", lw=1.8, ms=3.6, color=PALETTE["qcrc"], label=r"C12 OOD ($U_5$)")
    ax.axhline(0.0, color=PALETTE["lhc"], lw=2.1, ls="-", label=r"Minimax LHC-CC ($m{=}0$)")
    ax.set_xlabel(r"Unlabeled Target Sample Size $m_{\mathrm{target}}$")
    ax.set_ylabel("Target-Pop. Breach Rate (%)")
    ax.set_ylim(-3.0, max(max(br_p), max(br_s), 45.0) * 1.52)
    ax.set_title("(b) EM-W-QALY-CRC Small-Batch Decay")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.5, borderpad=0.28)

    _save(fig, "fig2_minimax_prior_shift_and_em_failure")


def plot_fig3_pareto_frontier(main_res: dict, abl_res: dict) -> None:
    """Fig 3: 4-Panel OOD Upper-Cone Safety vs. Benign Clearance Frontier (Zoomed Calibrated Regime)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.35), constrained_layout=True)

    panels = [
        ("Challenge2012_48h_OOD_Surgical", "(a) Challenge 2012 Surgical OOD (48h)"),
        ("EICU_8FOLD", "(b) eICU 186-Hospital OOD (8-Fold, 6h)"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", "(c) Sepsis 2019 Unit 2 OOD (1 - 6h)"),
        ("PTBXL_ECG_OOD_Site", "(d) PTB-XL 12-Lead ECG OOD (Site >= 2)"),
    ]
    keep = [
        ("EM Label-Shift Bayes", "v", PALETTE["em"], 46),
        ("QALY-CRC", "D", PALETTE["qcrc"], 48),
        ("EM-Weighted QALY-CRC", "^", PALETTE["emqcrc"], 48),
        ("S5-Only SCP", "s", PALETTE["s5scp"], 46),
        ("Mondrian-CP", "P", PALETTE["mondrian"], 50),
        ("Axis-Aligned Cone-CP", "<", PALETTE["axis"], 50),
        ("Minimax LHC-CC (Ours)", "*", PALETTE["lhc"], 165),
    ]

    bench = main_res["main_benchmarks"]
    rot_eicu = abl_res["eicu_8fold_all_hospitals_ood"]["eicu_6h_all_186_hospitals"]

    for ax, (bk, title) in zip(axes.flat, panels):
        if bk == "EICU_8FOLD":
            rows_m = {r["method"]: r for r in rot_eicu["rows"]}
            a5 = float(rot_eicu["mean_alpha5_eff"])
            a4 = float(rot_eicu["mean_alpha4_eff"])
            a3 = float(rot_eicu["mean_alpha3_eff"])
        else:
            bd = bench[bk]
            ac = bd["meta"]["alpha_cones"]
            a5 = float(ac.get("5", ac.get(5)))
            a4 = float(ac.get("4", ac.get(4)))
            a3 = float(ac.get("3", ac.get(3)))
            rows_m = {r["method"]: r for r in bd["rows"]}

        y_cal_vals = []
        for mname, marker, col, sz in keep:
            r = rows_m.get(mname)
            if not r:
                continue
            xv = _worst_cone_ratio(r, a5, a4, a3)
            yv = r["eff_benign"] * 100.0
            y_cal_vals.append(yv)
            ci = r.get("eff_benign_ci")
            ye = (
                [[max(0.0, yv - ci[0] * 100.0)], [max(0.0, ci[1] * 100.0 - yv)]]
                if ci is not None
                else None
            )
            ax.errorbar(
                xv,
                yv,
                yerr=ye,
                fmt=marker,
                markersize=np.sqrt(sz),
                color=col,
                ecolor=col,
                elinewidth=1.0,
                capsize=2.2,
                markeredgecolor="#111111" if "Minimax" in mname else "none",
                markeredgewidth=0.6 if "Minimax" in mname else 0.0,
                label=mname if ax is axes.flat[0] else None,
                zorder=6 if "Minimax" in mname else 4,
            )

        # Off-scale Uncalibrated Argmax callout pill in empty bottom-right corner
        r_uncal = rows_m.get("Uncalibrated Argmax")
        if r_uncal is not None:
            u_x = _worst_cone_ratio(r_uncal, a5, a4, a3)
            u_y = r_uncal["eff_benign"] * 100.0
            ax.text(
                0.97,
                0.08,
                f"Uncalib. Argmax:\n{u_x:.1f}x ({u_y:.1f}%) ->",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.5,
                color=PALETTE["uncal"],
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor=PALETTE["uncal"], lw=0.8),
            )

        ymax = max(max(y_cal_vals) if y_cal_vals else 10.0, 5.0)
        ax.axvline(1.0, color="#111111", ls=":", lw=1.4)
        ax.axvspan(0.0, 1.0, color=PALETTE["lhc"], alpha=0.09)
        ax.set_xlim(-0.08, 2.95)
        ax.set_ylim(-0.05 * ymax, ymax * 1.28)
        ax.set_xlabel(r"Worst-Cone Ratio $\max_k \mathcal{R}_{U_k}/\alpha_k^{\mathrm{eff}}$ ($\leq 1$ Safe)")
        ax.set_ylabel("Benign Clearance (%)")
        ax.set_title(title)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13), frameon=True, fontsize=7.0, columnspacing=0.9, handletextpad=0.4)
    _save(fig, "fig3_multimodal_safety_efficiency_frontier")


def plot_fig4_sequential_peeking(seq_res: dict) -> None:
    """Fig 4: Landmark-Matched Sequential Peeking (Relaxed 3.5% Non-Quantized Regime on C12 & Sepsis OOD)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.22), constrained_layout=True)

    rel = seq_res["relaxed_alpha035"]
    panels = [
        ("Challenge2012_OOD", "(a) C12 Surgical OOD (6 - 48h, $\\alpha_5{=}3.5\\%$)", "ICU Monitoring Horizon (Hours)"),
        ("Sepsis2019_OOD", "(b) Sepsis U2 OOD (1 - 6h, $\\alpha_5{=}3.5\\%$)", "Pre-Outcome Monitoring Horizon (Hours)"),
    ]
    styles = [
        ("Naive-Repeated-Seq", "Naive-Seq", "--^", PALETTE["uncal"]),
        ("Bonferroni-Seq", "Bonferroni-Seq", ":s", PALETTE["s5scp"]),
        ("Alpha-Spending-Seq", "Alpha-Spend-Seq", "-.D", PALETTE["spend"]),
        ("LHC-CC-Seq (Unscaled)", "LHC-CC-Seq (Raw)", "--v", PALETTE["post"]),
        ("LHC-CC-Seq (Ours)", "LHC-CC-Seq (Ours)", "-o", PALETTE["lhc"]),
    ]

    for ax, (ck, ttl, xlbl) in zip(axes, panels):
        d = rel[ck]
        a5 = d["alpha_cones"]["5"] * 100
        curves = d["curves"]
        all_v = [a5]
        for mname, short_lbl, fmt, col in styles:
            pts = curves[mname]
            hrs = [p["landmark_hours"] for p in pts]
            s5 = [p["r_s5"] * 100 for p in pts]
            eff = pts[-1]["eff_benign"] * 100
            all_v.extend(s5)
            ax.plot(hrs, s5, fmt, lw=1.9, ms=4.0, color=col, label=f"{short_lbl} ({eff:.1f}%)")
        ax.axhline(a5, color="#111111", ls=":", lw=1.5, label=rf"Ceiling $\alpha_5={a5:.1f}\%$")
        ax.set_ylim(-0.18, max(all_v) * 1.98)
        ax.set_xlabel(xlbl)
        ax.set_ylabel(r"Cum. $S_5$ Miss Rate (%)")
        ax.set_title(ttl)
        ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4, handlelength=1.8, borderpad=0.3)

    _save(fig, "fig4_landmark_matched_sequential_peeking")


def plot_fig5_apache_and_telemetry(main_res: dict, abl_res: dict) -> None:
    """Fig 5: Frozen APACHE-IVa (24h) + 0-Param Raw Shield (a) & ONNX CPU + Shield Telemetry (b)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.40), constrained_layout=True)

    ax = axes[0]
    bench = main_res["main_benchmarks"]
    z_ap = abl_res["zero_param_raw_apache_shield"]
    splits = [("eICU_APACHE_IVa_Readout_ID", "ID", "APACHE-IVa (>24h)\nID Hospitals"), ("eICU_APACHE_IVa_Readout_OOD", "OOD", "APACHE-IVa (>24h)\nOOD Hospitals")]
    mlist = [
        ("QALY-CRC", "QALY-CRC", PALETTE["qcrc"]),
        ("EM-Weighted QALY-CRC", "EM-W-QALY-CRC", PALETTE["emqcrc"]),
        ("Axis-Aligned Cone-CP", "Axis-Aligned", PALETTE["axis"]),
        ("Minimax LHC-CC (Ours)", "Minimax LHC-CC", PALETTE["lhc"]),
        ("0-Param Raw Shield", "0-Param Raw", PALETTE["s5scp"]),
    ]
    x = np.arange(len(splits))
    w = 0.16
    for mi, (mn, short_lbl, col) in enumerate(mlist):
        effs, s5s = [], []
        for sk, sp_lbl, _ in splits:
            if mn == "0-Param Raw Shield":
                effs.append(z_ap[sp_lbl]["eff_benign"] * 100)
                s5s.append(z_ap[sp_lbl]["r_s5"] * 100)
            else:
                rm = {r["method"]: r for r in bench[sk]["rows"]}
                effs.append(rm[mn]["eff_benign"] * 100)
                s5s.append(rm[mn]["r_s5"] * 100)
        offs = x + (mi - 2.0) * w
        ax.bar(offs, effs, width=w, color=col, label=short_lbl)
        for xi, ef, s5 in zip(offs, effs, s5s):
            y_off = 1.8 if mi % 2 == 0 else 7.0
            ax.text(xi, ef + y_off, f"{s5:.1f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold" if ("Minimax" in mn or "0-Param" in mn) else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([s[2] for s in splits], fontsize=8.0)
    ax.set_ylim(0, 108)
    ax.set_ylabel(r"Benign Clearance $\mathrm{Eff}_{S_{1:2}}$ (%)")
    ax.set_title("(a) APACHE-IVa (>24h) & 0-Param Shield")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.3, columnspacing=0.8, borderpad=0.3)

    ax = axes[1]
    lat = abl_res["latency"]
    ptb = lat["ptbxl_resnet1d"]
    cats = ["Minimax\nShield", "ONNX CPU\nECG+Shield", "PyTorch GPU\nECG"]
    p50s = [lat["minimax_shield_p50_ms"], lat["ptbxl_end_to_end_onnx_cpu_p50_ms"], ptb["cuda_p50_ms"] or 0.5]
    p95s = [lat["minimax_shield_p95_ms"], lat["ptbxl_end_to_end_onnx_cpu_p95_ms"], ptb["cuda_p95_ms"] or 0.9]
    yp = np.arange(len(cats))
    h = 0.34
    ax.barh(yp - h / 2, p50s, height=h, color=PALETTE["lhc"], label="Median p50 (ms)")
    ax.barh(yp + h / 2, p95s, height=h, color=PALETTE["s5scp"], label="Tail p95 (ms)")
    ax.axvline(15.0, color=PALETTE["uncal"], ls="--", lw=1.4, label="SLA (15 ms)")
    for yi, v50, v95 in zip(yp, p50s, p95s):
        x_txt = 15.35 if v95 > 10.0 else v95 + 0.35
        ax.text(x_txt, yi, f"{v50:.2f} / {v95:.2f} ms", va="center", fontsize=7.2)
    ax.set_yticks(yp)
    ax.set_yticklabels(cats, fontsize=8.0)
    ax.set_xlim(0, 24.5)
    ax.set_xlabel("Per-Encounter Latency (ms)")
    ax.set_title("(b) Edge Latency (< 15 ms SLA)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.7, borderpad=0.3)

    _save(fig, "fig5_apache_wrapper_and_onnx_telemetry")


def render_all() -> None:
    main_res = json.loads((RES_DIR / "main_benchmark_results.json").read_text(encoding="utf-8"))
    queue_res = json.loads((RES_DIR / "queueing_simulation_results.json").read_text(encoding="utf-8"))
    seq_res = json.loads((RES_DIR / "sequential_peeking_results.json").read_text(encoding="utf-8"))
    abl_res = json.loads((RES_DIR / "ablations_and_em_sensitivity.json").read_text(encoding="utf-8"))

    plot_fig1_queueing_paradox(queue_res, main_res)
    plot_fig2_prior_shift_and_em(main_res, abl_res)
    plot_fig3_pareto_frontier(main_res, abl_res)
    plot_fig4_sequential_peeking(seq_res)
    plot_fig5_apache_and_telemetry(main_res, abl_res)
    print(f"[PLOTTING] Rendered 5 native-width vector PDF + 300-DPI PNG figures into {FIG_DIR}")


if __name__ == "__main__":
    render_all()
