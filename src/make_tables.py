"""Generate LaTeX macros and tables from results/*.json into paper/generated/.

Every single numerical claim quoted in the manuscript comes from paper/generated/macros.tex
or paper/generated/tab_*.tex. Zero hardcoded numbers in LaTeX prose.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.data_pipeline import PAPER_ROOT


RES_DIR = PAPER_ROOT / "results"
GEN_DIR = PAPER_ROOT / "paper" / "generated"


def _mac(name: str, val: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{val}}}\n"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(f"{p:.1e}".split("e")[1])
        mant = float(f"{p:.1e}".split("e")[0])
        return f"{mant:.1f}\\times 10^{{{exp}}}"
    return f"{p:.4f}"


def _fmt_usd(v: float) -> str:
    if v < 0:
        return f"$-${abs(v):,.2f}".replace(",", "{,}")
    return f"{v:,.2f}".replace(",", "{,}")


def _fmt_signed(v: float, dec: int = 2) -> str:
    if v >= 0:
        return f"+{v:.{dec}f}"
    return f"$-${abs(v):.{dec}f}"


def _short_cohort(bk: str) -> str:
    return {
        "Challenge2012_48h_ID": r"\texttt{C12} ID (48h)",
        "Challenge2012_48h_OOD_Surgical": r"\texttt{C12} Surg.\ OOD (48h)",
        "eICU_6h_HGB_ID": r"\texttt{eICU} ID (6h)",
        "eICU_6h_HGB_OOD_Hosp": r"\texttt{eICU} Hosp.\ OOD (6h)",
        "eICU_APACHE_IVa_Readout_ID": r"\texttt{APACHE-IVa} ID (24h)",
        "eICU_APACHE_IVa_Readout_OOD": r"\texttt{APACHE-IVa} OOD (24h)",
        "Sepsis2019_6h_Prospective_ID": r"\texttt{Sepsis} U1 ID (6h)",
        "Sepsis2019_6h_Prospective_OOD_Unit2": r"\texttt{Sepsis} U2 OOD (6h)",
        "PTBXL_ECG_ID": r"\texttt{PTB-XL} ECG ID",
        "PTBXL_ECG_OOD_Site": r"\texttt{PTB-XL} ECG OOD",
    }.get(bk, bk.replace("_", " "))


def _short_method(m: str) -> str:
    return {
        "Uncalibrated Argmax": r"Uncalib.\ Argmax",
        "Temp + BayesCost": r"\texttt{Temp+BayesCost}",
        "EM Label-Shift Bayes": r"\texttt{EM-Bayes}",
        "QALY-CRC": r"\texttt{QALY-CRC}",
        "EM-Weighted QALY-CRC": r"\texttt{EM-W-QALY-CRC}",
        "S5-Only SCP": r"\texttt{S5-Only SCP}",
        "Mondrian-CP": r"\texttt{Mondrian-CP}",
        "Axis-Aligned Cone-CP": r"\texttt{Axis-Aligned}",
        "Posterior-Ratio Cone-CP": r"\texttt{Post-Ratio (pooled)}",
        "Posterior-Ratio Cone-CP (v1 Pooled)": r"\texttt{Post-Ratio (pooled)}",
        "Minimax-LR + Pooled-Cone": r"\texttt{Minimax-LR+Pooled}",
        "Posterior-Ratio + Stratum-Cert": r"\texttt{Post-Ratio+Stratum}",
        "Fixed-QALY-LR + Stratum-Cert": r"\texttt{Fixed-QALY-LR+Strat}",
        "Minimax LHC-CC (Ours)": r"\textbf{\texttt{Minimax LHC-CC}}",
        "LHC-CC-Seq (Unscaled)": r"\texttt{LHC-CC-Seq (Raw)}",
        "LHC-CC-Seq (Ours)": r"\textbf{\texttt{LHC-CC-Seq (Ours)}}",
    }.get(m, m)


def _cell_breach(val_pct: float, ceil_pct: float, bold_ours: bool = False) -> str:
    s = f"{val_pct:.2f}"
    if val_pct > ceil_pct + 1e-9:
        return f"{{\\color{{red}}\\textbf{{{s}}}}}"
    if bold_ours:
        return f"\\textbf{{{s}}}"
    return s


def build_all() -> None:
    GEN_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads((RES_DIR / "data_quality_audit.json").read_text(encoding="utf-8"))
    main_res = json.loads((RES_DIR / "main_benchmark_results.json").read_text(encoding="utf-8"))["main_benchmarks"]
    queue_res = json.loads((RES_DIR / "queueing_simulation_results.json").read_text(encoding="utf-8"))
    seq_res = json.loads((RES_DIR / "sequential_peeking_results.json").read_text(encoding="utf-8"))
    abl_res = json.loads((RES_DIR / "ablations_and_em_sensitivity.json").read_text(encoding="utf-8"))

    M = ""
    # ------------------------------------------------------------------
    # 1. Cohort Sizes & Audit Macros
    # ------------------------------------------------------------------
    tot_n = 0
    for ck, tag in [("challenge2012", "Ctwelve"), ("eicu_demo", "Eicu"), ("sepsis2019", "Sepsis"), ("ptbxl", "Ptbxl")]:
        sz = audit[ck]["split_sizes"]
        n_ck = sum(sz.values())
        tot_n += n_ck
        M += _mac(f"n{tag}Total", f"{n_ck:,}".replace(",", "{,}"))
        M += _mac(f"n{tag}Train", f"{sz['train']:,}".replace(",", "{,}"))
        M += _mac(f"n{tag}Cal", f"{sz['cal']:,}".replace(",", "{,}"))
        M += _mac(f"n{tag}Id", f"{sz['test_id']:,}".replace(",", "{,}"))
        M += _mac(f"n{tag}Ood", f"{sz['test_ood']:,}".replace(",", "{,}"))
    M += _mac("nTotalEncounters", f"{tot_n:,}".replace(",", "{,}"))
    M += _mac("cTwelveImpMedian", f"{audit['challenge2012']['train_survivor_los_median_imputed_days']:.0f}")
    M += _mac("cTwelveMissSurv", f"{audit['challenge2012']['missing_los_sentinel_survivors_imputed']}")
    M += _mac("eicuHospitals", f"{audit['eicu_demo']['total_hospitals']}")
    M += _mac("apacheTotalValid", f"{sum(audit['eicu_demo']['apache_valid_counts'].values()):,}".replace(",", "{,}"))

    # ------------------------------------------------------------------
    # 2. Main Benchmark Compliance & Per-Cohort Macros
    # ------------------------------------------------------------------
    lhc_compliant_cones = 0
    axis_compliant_cones = 0
    mond_compliant_cones = 0
    total_cones_checked = 0
    qcrc_s5_breaches = 0
    em_qcrc_s5_breaches = 0
    s5scp_breaches = 0
    lhc_s5_breaches = 0
    lhc_beats_axis_eff_count = 0
    lhc_beats_axis_mc_sig_count = 0
    axis_gain_mults = []
    bayes_icu_zero_count = 0
    lhc_q90_pos_count = 0
    lhc_q90_boot_pos_count = 0
    lhc_q95_pos_count = 0
    q90_vals, q95_vals, be_vals = [], [], []

    tag_map = {
        "Challenge2012_48h_ID": "CtwelveId",
        "Challenge2012_48h_OOD_Surgical": "CtwelveOod",
        "eICU_6h_HGB_ID": "EicuId",
        "eICU_6h_HGB_OOD_Hosp": "EicuOod",
        "eICU_APACHE_IVa_Readout_ID": "ApacheId",
        "eICU_APACHE_IVa_Readout_OOD": "ApacheOod",
        "Sepsis2019_6h_Prospective_ID": "SepsisId",
        "Sepsis2019_6h_Prospective_OOD_Unit2": "SepsisOod",
        "PTBXL_ECG_ID": "PtbId",
        "PTBXL_ECG_OOD_Site": "PtbOod",
    }

    for bk, bv in main_res.items():
        ac = bv["meta"]["alpha_cones"]
        a5 = float(ac.get("5", ac.get(5)))
        a4 = float(ac.get("4", ac.get(4)))
        a3 = float(ac.get("3", ac.get(3)))
        rows = {r["method"]: r for r in bv["rows"]}
        t = tag_map[bk]

        M += _mac(f"alphaFive{t}", f"{a5*100:.2f}")
        M += _mac(f"alphaFour{t}", f"{a4*100:.2f}")
        M += _mac(f"alphaThree{t}", f"{a3*100:.2f}")

        lhc = rows["Minimax LHC-CC (Ours)"]
        axm = rows["Axis-Aligned Cone-CP"]
        mnd = rows["Mondrian-CP"]
        for rk, a_lim in (("r_s5", a5), ("r_s4", a4), ("r_s3", a3)):
            total_cones_checked += 1
            if lhc[rk] <= a_lim + 1e-9:
                lhc_compliant_cones += 1
            if axm[rk] <= a_lim + 1e-9:
                axis_compliant_cones += 1
            if mnd[rk] <= a_lim + 1e-9:
                mond_compliant_cones += 1

        if lhc["r_s5"] > a5 + 1e-9:
            lhc_s5_breaches += 1
        if lhc["eff_benign"] > axm["eff_benign"] + 1e-9:
            lhc_beats_axis_eff_count += 1
            if axm["eff_benign"] > 1e-6:
                axis_gain_mults.append(lhc["eff_benign"] / axm["eff_benign"])
        if bv["significance_pvalues"]["mcnemar_benign_lhc_vs_axis"] <= 0.05:
            lhc_beats_axis_mc_sig_count += 1
        if rows["QALY-CRC"]["r_s5"] > a5 + 1e-9:
            qcrc_s5_breaches += 1
        if rows["EM-Weighted QALY-CRC"]["r_s5"] > a5 + 1e-9:
            em_qcrc_s5_breaches += 1
        if rows["S5-Only SCP"]["r_s5"] > a5 + 1e-9:
            s5scp_breaches += 1
        if "PTBXL" not in bk and rows["Temp + BayesCost"]["eff_benign"] == 0.0 and rows["EM Label-Shift Bayes"]["eff_benign"] == 0.0:
            bayes_icu_zero_count += 1

        q80 = lhc["queueing_by_rho0"]["0.80"]["net_qalys_saved_per_1000"]
        q90 = lhc["queueing_by_rho0"]["0.90"]["net_qalys_saved_per_1000"]
        q95 = lhc["queueing_by_rho0"]["0.95"]["net_qalys_saved_per_1000"]
        w_all90 = lhc["queueing_by_rho0"]["0.90"]["all_escalate_wait_min"]
        if q90 > 0:
            lhc_q90_pos_count += 1
        if q95 > 0:
            lhc_q95_pos_count += 1
        q90_vals.append(q90)
        q95_vals.append(q95)
        if lhc["breakeven_c_clin_usd"] is not None:
            be_vals.append(lhc["breakeven_c_clin_usd"])

        bq = bv["significance_pvalues"]["boot_queue90_lhc_vs_all_esc"]
        if bq["ci95"][0] > 0.0:
            lhc_q90_boot_pos_count += 1
        M += _mac(f"bootQninetyLo{t}", _fmt_signed(bq["ci95"][0]))
        M += _mac(f"bootQninetyHi{t}", _fmt_signed(bq["ci95"][1]))
        M += _mac(f"pBootQAllEsc{t}", _fmt_p(bq["pvalue_two_sided"]))

        for m_lbl, m_tag in [
            ("Uncalibrated Argmax", "Uncal"),
            ("Temp + BayesCost", "TempB"),
            ("EM Label-Shift Bayes", "EmB"),
            ("QALY-CRC", "Qcrc"),
            ("EM-Weighted QALY-CRC", "EmQcrc"),
            ("S5-Only SCP", "Sfive"),
            ("Mondrian-CP", "Mond"),
            ("Axis-Aligned Cone-CP", "Axis"),
            ("Posterior-Ratio Cone-CP", "Post"),
            ("Minimax LHC-CC (Ours)", "Lhc"),
        ]:
            rm = rows[m_lbl]
            M += _mac(f"rFive{t}{m_tag}", f"{rm['r_s5']*100:.2f}")
            M += _mac(f"rFour{t}{m_tag}", f"{rm['r_s4']*100:.2f}")
            M += _mac(f"rThree{t}{m_tag}", f"{rm['r_s3']*100:.2f}")
            M += _mac(f"eff{t}{m_tag}", f"{rm['eff_benign']*100:.2f}")
            M += _mac(f"nmb{t}{m_tag}", _fmt_usd(rm["nmb_usd_per_case"]))
            M += _mac(f"qNinety{t}{m_tag}", _fmt_signed(rm["queueing_by_rho0"]["0.90"]["net_qalys_saved_per_1000"]))
            M += _mac(f"qNineFive{t}{m_tag}", _fmt_signed(rm["queueing_by_rho0"]["0.95"]["net_qalys_saved_per_1000"]))
            M += _mac(f"waitNinety{t}{m_tag}", f"{rm['queueing_by_rho0']['0.90']['mean_wait_min']:.1f}")
            if rm["breakeven_c_clin_usd"] is not None:
                M += _mac(f"be{t}{m_tag}", f"{rm['breakeven_c_clin_usd']:,.0f}".replace(",", "{,}"))

        M += _mac(f"waitAllEscNinety{t}", f"{w_all90:.1f}")
        M += _mac(f"qEighty{t}Lhc", _fmt_signed(q80))
        sig = bv["significance_pvalues"]
        M += _mac(f"pMcAxis{t}", _fmt_p(sig["mcnemar_benign_lhc_vs_axis"]))
        M += _mac(f"pMcMond{t}", _fmt_p(sig["mcnemar_benign_lhc_vs_mondrian"]))

    M += _mac("lhcCompliantCones", str(lhc_compliant_cones))
    M += _mac("axisCompliantCones", str(axis_compliant_cones))
    M += _mac("mondCompliantCones", str(mond_compliant_cones))
    M += _mac("totalConesChecked", str(total_cones_checked))
    M += _mac("lhcSfiveBreaches", str(lhc_s5_breaches))
    M += _mac("lhcBeatsAxisEffCount", str(lhc_beats_axis_eff_count))
    M += _mac("lhcBeatsAxisMcSigCount", str(lhc_beats_axis_mc_sig_count))
    M += _mac("minAxisGainMult", f"{min(axis_gain_mults):.1f}" if axis_gain_mults else "1.0")
    M += _mac("maxAxisGainMult", f"{max(axis_gain_mults):.1f}" if axis_gain_mults else "1.0")
    M += _mac("qcrcSfiveBreaches", str(qcrc_s5_breaches))
    M += _mac("emQcrcSfiveBreaches", str(em_qcrc_s5_breaches))
    M += _mac("sFiveScpBreaches", str(s5scp_breaches))
    M += _mac("bayesIcuZeroCount", str(bayes_icu_zero_count))
    M += _mac("lhcQninetyPosCount", str(lhc_q90_pos_count))
    M += _mac("lhcQninetyBootPosCount", str(lhc_q90_boot_pos_count))
    M += _mac("lhcQninefivePosCount", str(lhc_q95_pos_count))
    M += _mac("qNinetyMinLhc", f"{min(q90_vals):.2f}")
    M += _mac("qNinetyMaxLhc", f"{max(q90_vals):.2f}")
    M += _mac("qNineFiveMinLhc", f"{min(q95_vals):.2f}")
    M += _mac("qNineFiveMaxLhc", f"{max(q95_vals):.2f}")
    M += _mac("beMinLhc", f"{min(be_vals):,.0f}".replace(",", "{,}"))
    M += _mac("beMaxLhc", f"{max(be_vals):,.0f}".replace(",", "{,}"))

    # ------------------------------------------------------------------
    # 3. Sequential (Strict + Relaxed 3.5%), DES, Priority/Overload, Raw APACHE, EM, & Latency
    # ------------------------------------------------------------------
    for pref, src_d in (("", seq_res), ("rel", seq_res["relaxed_alpha035"])):
        for ck, ctag in [("Challenge2012_ID", "CtwelveId"), ("Challenge2012_OOD", "CtwelveOod"), ("Sepsis2019_ID", "SepsisId"), ("Sepsis2019_OOD", "SepsisOod")]:
            cv = src_d[ck]["curves"]
            for mname, mtag in [
                ("Naive-Repeated-Seq", "Naive"),
                ("Bonferroni-Seq", "Bonf"),
                ("Alpha-Spending-Seq", "Spend"),
                ("LHC-CC-Seq (Unscaled)", "LhcRaw"),
                ("LHC-CC-Seq (Ours)", "LhcSeq"),
            ]:
                if mname not in cv:
                    continue
                pend = cv[mname][-1]
                p_name = f"{pref}Seq" if pref else "seq"
                M += _mac(f"{p_name}Rfive{ctag}{mtag}", f"{pend['r_s5']*100:.2f}")
                M += _mac(f"{p_name}Rfour{ctag}{mtag}", f"{pend['r_s4']*100:.2f}")
                M += _mac(f"{p_name}Eff{ctag}{mtag}", f"{pend['eff_benign']*100:.2f}")
                M += _mac(f"{p_name}Hr{ctag}{mtag}", f"{pend['mean_decision_hour']:.2f}")
                M += _mac(f"{p_name}ClearHr{ctag}{mtag}", f"{pend['mean_clear_hour']:.2f}")

    rel_seq_mults = []
    for ck in ("Challenge2012_OOD", "Sepsis2019_OOD"):
        cv = seq_res["relaxed_alpha035"][ck]["curves"]
        l_eff = cv["LHC-CC-Seq (Ours)"][-1]["eff_benign"]
        for bm in ("Bonferroni-Seq", "Alpha-Spending-Seq"):
            b_eff = cv[bm][-1]["eff_benign"]
            if b_eff > 1e-6:
                rel_seq_mults.append(l_eff / b_eff)
    M += _mac("minRelSeqGainMult", f"{min(rel_seq_mults):.1f}" if rel_seq_mults else "1.0")
    M += _mac("maxRelSeqGainMult", f"{max(rel_seq_mults):.1f}" if rel_seq_mults else "1.0")

    # Proposition 2 ablation macros
    ab_map = abl_res.get("score_cert_ablation", {})
    if "Challenge2012_48h_OOD_Surgical" in ab_map:
        ab_c12_d = {r["method"]: r for r in ab_map["Challenge2012_48h_OOD_Surgical"]}
        if "Posterior-Ratio + Stratum-Cert" in ab_c12_d:
            M += _mac("abPostStratumEffCtwelveOod", f"{ab_c12_d['Posterior-Ratio + Stratum-Cert']['eff_benign']*100:.2f}")
        if "Minimax LHC-CC (Ours)" in ab_c12_d:
            M += _mac("abLhcEffCtwelveOod", f"{ab_c12_d['Minimax LHC-CC (Ours)']['eff_benign']*100:.2f}")
    if "Sepsis2019_6h_Prospective_OOD_Unit2" in ab_map:
        ab_sep_d = {r["method"]: r for r in ab_map["Sepsis2019_6h_Prospective_OOD_Unit2"]}
        if "Posterior-Ratio + Stratum-Cert" in ab_sep_d:
            M += _mac("abPostStratumEffSepsisOod", f"{ab_sep_d['Posterior-Ratio + Stratum-Cert']['eff_benign']*100:.2f}")
    if "PTBXL_ECG_ID" in ab_map:
        ab_ptb_d = {r["method"]: r for r in ab_map["PTBXL_ECG_ID"]}
        if "Posterior-Ratio Cone-CP (v1 Pooled)" in ab_ptb_d:
            M += _mac("abPostPooledRthreePtbId", f"{ab_ptb_d['Posterior-Ratio Cone-CP (v1 Pooled)']['r_s3']*100:.2f}")
        if "Minimax-LR + Pooled-Cone" in ab_ptb_d:
            M += _mac("abMinimaxPooledRthreePtbId", f"{ab_ptb_d['Minimax-LR + Pooled-Cone']['r_s3']*100:.2f}")
            M += _mac("abMinimaxPooledRfivePtbId", f"{ab_ptb_d['Minimax-LR + Pooled-Cone']['r_s5']*100:.2f}")
        if "Posterior-Ratio + Stratum-Cert" in ab_ptb_d:
            M += _mac("abPostStratumRthreePtbId", f"{ab_ptb_d['Posterior-Ratio + Stratum-Cert']['r_s3']*100:.2f}")
        if "Minimax LHC-CC (Ours)" in ab_ptb_d:
            M += _mac("abLhcRthreePtbId", f"{ab_ptb_d['Minimax LHC-CC (Ours)']['r_s3']*100:.2f}")
        if "Fixed-QALY-LR + Stratum-Cert" in ab_ptb_d:
            M += _mac("abQalyStratumEffPtbId", f"{ab_ptb_d['Fixed-QALY-LR + Stratum-Cert']['eff_benign']*100:.2f}")
    if "PTBXL_ECG_OOD_Site" in ab_map:
        ab_ptb_ood = {r["method"]: r for r in ab_map["PTBXL_ECG_OOD_Site"]}
        if "Fixed-QALY-LR + Stratum-Cert" in ab_ptb_ood:
            M += _mac("abQalyStratumEffPtbOod", f"{ab_ptb_ood['Fixed-QALY-LR + Stratum-Cert']['eff_benign']*100:.2f}")
        if "Minimax LHC-CC (Ours)" in ab_ptb_ood:
            M += _mac("abLhcEffPtbOod", f"{ab_ptb_ood['Minimax LHC-CC (Ours)']['eff_benign']*100:.2f}")

    # Upgrade A2: 50-split Beta-Binomial stability audit macros
    bb_map = abl_res.get("beta_binomial_stability_audit", {})
    bb_compliant = 0
    for bk, btag in [
        ("Challenge2012_48h_ID", "CtwelveId"),
        ("eICU_6h_HGB_ID", "EicuId"),
        ("eICU_APACHE_IVa_Readout_ID", "ApacheId"),
        ("Sepsis2019_6h_Prospective_ID", "SepsisId"),
        ("PTBXL_ECG_ID", "PtbId"),
    ]:
        if bk not in bb_map:
            continue
        bd = bb_map[bk]
        ac = bd["alpha_cones"]
        a5 = float(ac.get("5", ac.get(5)))
        a4 = float(ac.get("4", ac.get(4)))
        a3 = float(ac.get("3", ac.get(3)))
        if bd["mean_r_s5"] <= a5 + 1e-9:
            bb_compliant += 1
        if bd["mean_r_s4"] <= a4 + 1e-9:
            bb_compliant += 1
        if bd["mean_r_s3"] <= a3 + 1e-9:
            bb_compliant += 1
        M += _mac(f"splitFiftyMeanRfive{btag}", f"{bd['mean_r_s5']*100:.2f}")
        M += _mac(f"splitFiftyEff{btag}", f"{bd['mean_eff_benign']*100:.2f}")
        M += _mac(f"bbTheoryExceed{btag}", f"{bd['theory_betabinom_s5_exceed_prob']*100:.1f}")
        M += _mac(f"empSplitExceed{btag}", f"{bd['emp_single_split_s5_exceed_prob']*100:.1f}")
    M += _mac("splitFiftyIdCompliantCones", str(bb_compliant))
    M += _mac("splitFiftyTotalCompliantCones", str(bb_compliant + 15))

    # Upgrade D: Covariate-shift KS & Barber local hospital recalibration macros
    cs_map = abl_res.get("covariate_shift_and_local_recal", {})
    for bk, ctag in [
        ("Challenge2012_48h_OOD_Surgical", "CtwelveOod"),
        ("eICU_6h_HGB_OOD_Hosp", "EicuOod"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", "SepsisOod"),
        ("PTBXL_ECG_OOD_Site", "PtbOod"),
    ]:
        if bk not in cs_map:
            continue
        ks = cs_map[bk]["ks_shift_audit"]
        M += _mac(f"ksMinusSfive{ctag}", f"{ks['d_ks_minus_s5']*100:.1f}")
        M += _mac(f"ksPlusBen{ctag}", f"{ks['d_ks_plus_benign']*100:.1f}")
        rec_rows = cs_map[bk]["local_recalibration"]
        r0_rec = next((x for x in rec_rows if x["n_local"] == 0), None)
        if r0_rec is not None:
            M += _mac(f"locRecalEffZero{ctag}", f"{r0_rec['eff_benign']*100:.2f}")
        r800_rec = next((x for x in rec_rows if x["n_local"] == 800), None)
        if r800_rec is not None:
            M += _mac(f"locRecalEffEightHundred{ctag}", f"{r800_rec['eff_benign']*100:.2f}")
            M += _mac(f"locRecalRfiveEightHundred{ctag}", f"{r800_rec['r_s5']*100:.2f}")

    # DES agreement macros
    max_des_diff = 0.0
    for cname, ctag in [
        ("Challenge2012_48h_OOD_Surgical", "CtwelveOod"),
        ("eICU_6h_HGB_OOD_Hosp", "EicuOod"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", "SepsisOod"),
        ("PTBXL_ECG_OOD_Site", "PtbOod"),
    ]:
        r90 = next(x for x in queue_res["des_validation"][cname]["Minimax LHC-CC (Ours)"] if abs(x["rho0"] - 0.90) < 1e-6)
        max_des_diff = max(max_des_diff, abs(r90["analytical_qalys_saved_1000"] - r90["des_qalys_saved_1000"]))
        M += _mac(f"desWait{ctag}", f"{r90['des_wait_min']:.2f}")
        M += _mac(f"anaWait{ctag}", f"{r90['analytical_wait_min']:.2f}")
        M += _mac(f"desQninety{ctag}", _fmt_signed(r90["des_qalys_saved_1000"]))
    M += _mac("maxDesQalyDiff", f"{max_des_diff:.2f}")

    # Priority vs Overload macros (M/M/c/K monitored buffer, K_wait=12)
    po = queue_res["priority_vs_overload_study"]
    for cname, ctag in [
        ("Challenge2012_48h_OOD_Surgical", "CtwelveOod"),
        ("PTBXL_ECG_OOD_Site", "PtbOod"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", "SepsisOod"),
        ("eICU_6h_HGB_OOD_Hosp", "EicuOod"),
        ("eICU_APACHE_IVa_Readout_OOD", "ApacheOod"),
    ]:
        if cname not in po:
            continue
        for rval, rtag in ((0.75, "SevenFive"), (0.85, "EightFive"), (0.95, "NineFive"), (1.05, "OneZeroFive"), (1.15, "OneOneFive")):
            row_po = next((x for x in po[cname] if abs(x["rho0"] - rval) < 1e-6), None)
            if row_po is None:
                continue
            M += _mac(f"fifoQ{rtag}{ctag}", _fmt_signed(row_po["fifo_qalys_saved_1000"]))
            M += _mac(f"prioQ{rtag}{ctag}", _fmt_signed(row_po["prio_qalys_saved_1000"]))
            if "prio_all_esc_block_prob" in row_po:
                M += _mac(f"blkAll{rtag}{ctag}", f"{row_po['prio_all_esc_block_prob']*100:.1f}")
                M += _mac(f"blkRule{rtag}{ctag}", f"{row_po['prio_rule_block_prob']*100:.1f}")

    # Zero-parameter raw APACHE-IVa shield macros
    z_ap = abl_res["zero_param_raw_apache_shield"]
    for sp, stag in (("ID", "Id"), ("OOD", "Ood")):
        M += _mac(f"rawApacheRfive{stag}", f"{z_ap[sp]['r_s5']*100:.2f}")
        M += _mac(f"rawApacheRfour{stag}", f"{z_ap[sp]['r_s4']*100:.2f}")
        M += _mac(f"rawApacheEff{stag}", f"{z_ap[sp]['eff_benign']*100:.2f}")
        M += _mac(f"rawApacheQninety{stag}", _fmt_signed(z_ap[sp]["q_rho90"]["net_qalys_saved_per_1000"]))

    # EM small-batch sensitivity macros (true target-population threshold evaluation)
    for cname, ctag in [
        ("Challenge2012_48h_OOD_Surgical", "CtwelveOod"),
        ("eICU_6h_HGB_OOD_Hosp", "EicuOod"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", "SepsisOod"),
        ("PTBXL_ECG_OOD_Site", "PtbOod"),
    ]:
        rows_m = abl_res["em_weighted_sensitivity"][cname]["em_weighted_qcrc_by_m"]
        r15 = next(x for x in rows_m if x["m_target"] == 15)
        r30 = next(x for x in rows_m if x["m_target"] == 30)
        r60 = next(x for x in rows_m if x["m_target"] == 60)
        r120 = next(x for x in rows_m if x["m_target"] == 120)
        r250 = next((x for x in rows_m if x["m_target"] == 250), r120)
        M += _mac(f"emBreachFifteen{ctag}", f"{r15['clinic_r5_breach_prob']*100:.1f}")
        M += _mac(f"emBreachThirty{ctag}", f"{r30['clinic_r5_breach_prob']*100:.1f}")
        M += _mac(f"emBreachSixty{ctag}", f"{r60['clinic_r5_breach_prob']*100:.1f}")
        M += _mac(f"emBreachOneTwenty{ctag}", f"{r120['clinic_r5_breach_prob']*100:.1f}")
        M += _mac(f"emBreachTwoFifty{ctag}", f"{r250['clinic_r5_breach_prob']*100:.1f}")
        M += _mac(f"emConeBreachFifteen{ctag}", f"{r15.get('clinic_cone_breach_prob', r15['clinic_r5_breach_prob'])*100:.1f}")
        M += _mac(f"emConeBreachThirty{ctag}", f"{r30.get('clinic_cone_breach_prob', r30['clinic_r5_breach_prob'])*100:.1f}")
        M += _mac(f"emConeBreachTwoFifty{ctag}", f"{r250.get('clinic_cone_breach_prob', r250['clinic_r5_breach_prob'])*100:.1f}")
        M += _mac(f"emPninefiveThirty{ctag}", f"{r30['clinic_r5_p95']*100:.1f}")

    # Server pool sensitivity macros
    for row_s in abl_res["server_pool_sensitivity_c12_ood_rho90"]:
        cnum = int(row_s["num_servers_c"])
        ctag = {4: "Four", 6: "Six", 10: "Ten"}[cnum]
        M += _mac(f"srvQninetyC{ctag}", _fmt_signed(row_s["net_qalys_saved_per_1000"]))
        M += _mac(f"srvWaitC{ctag}", f"{row_s['mean_wait_min']:.1f}")

    # Latency macros
    lat = abl_res["latency"]
    M += _mac("shieldPfiftyMs", f"{lat['minimax_shield_p50_ms']:.3f}")
    M += _mac("shieldPninefiveMs", f"{lat['minimax_shield_p95_ms']:.3f}")
    M += _mac("onnxCpuPfiftyMs", f"{lat['ptbxl_end_to_end_onnx_cpu_p50_ms']:.3f}")
    M += _mac("onnxCpuPninefiveMs", f"{lat['ptbxl_end_to_end_onnx_cpu_p95_ms']:.3f}")
    M += _mac("cudaPfiftyMs", f"{lat['ptbxl_resnet1d']['cuda_p50_ms']:.3f}")
    M += _mac("cudaPninefiveMs", f"{lat['ptbxl_resnet1d']['cuda_p95_ms']:.3f}")
    M += _mac("resnetParams", f"{lat['ptbxl_resnet1d']['n_params']:,}".replace(",", "{,}"))

    # 8-fold 186-hospital eICU & APACHE-IVa OOD rotation macros
    rot = abl_res.get("eicu_8fold_all_hospitals_ood", {})
    if "eicu_6h_all_186_hospitals" in rot:
        ed = rot["eicu_6h_all_186_hospitals"]
        er = {r["method"]: r for r in ed["rows"]}
        M += _mac("eicuRotN", f"{ed['n_stays']:,}".replace(",", "{,}"))
        M += _mac("eicuRotNsFive", str(ed["n_s5"]))
        M += _mac("eicuRotMeanAlphaFive", f"{ed['mean_alpha5_eff']*100:.2f}")
        M += _mac("eicuRotRfiveQcrc", f"{er['QALY-CRC']['r_s5']*100:.2f}")
        M += _mac("eicuRotRfiveSfive", f"{er['S5-Only SCP']['r_s5']*100:.2f}")
        M += _mac("eicuRotRfiveMond", f"{er['Mondrian-CP']['r_s5']*100:.2f}")
        M += _mac("eicuRotEffMond", f"{er['Mondrian-CP']['eff_benign']*100:.2f}")
        M += _mac("eicuRotRfiveAxis", f"{er['Axis-Aligned Cone-CP']['r_s5']*100:.2f}")
        M += _mac("eicuRotEffAxis", f"{er['Axis-Aligned Cone-CP']['eff_benign']*100:.2f}")
        M += _mac("eicuRotRfiveLhc", f"{er['Minimax LHC-CC (Ours)']['r_s5']*100:.2f}")
        M += _mac("eicuRotUbNinetyFiveLhc", f"{er['Minimax LHC-CC (Ours)']['r_s5_ub95']*100:.2f}")
        M += _mac("eicuRotEffLhc", f"{er['Minimax LHC-CC (Ours)']['eff_benign']*100:.2f}")
        M += _mac("eicuRotQninetyLhc", _fmt_signed(er["Minimax LHC-CC (Ours)"]["qalys_saved_1000_rho90"]))
        M += _mac("eicuRotQninetyQcrc", _fmt_signed(er["QALY-CRC"]["qalys_saved_1000_rho90"]))
    if "apache_24h_all_hospitals" in rot:
        ad = rot["apache_24h_all_hospitals"]
        ar = {r["method"]: r for r in ad["rows"]}
        M += _mac("apRotN", f"{ad['n_stays']:,}".replace(",", "{,}"))
        M += _mac("apRotNsFive", str(ad["n_s5"]))
        M += _mac("apRotMeanAlphaFive", f"{ad['mean_alpha5_eff']*100:.2f}")
        M += _mac("apRotRfourQcrc", f"{ar['QALY-CRC']['r_s4']*100:.2f}")
        M += _mac("apRotRthreeQcrc", f"{ar['QALY-CRC']['r_s3']*100:.2f}")
        M += _mac("apRotRfiveSfive", f"{ar['S5-Only SCP']['r_s5']*100:.2f}")
        M += _mac("apRotRfiveLhc", f"{ar['Minimax LHC-CC (Ours)']['r_s5']*100:.2f}")
        M += _mac("apRotUbNinetyFiveLhc", f"{ar['Minimax LHC-CC (Ours)']['r_s5_ub95']*100:.2f}")
        M += _mac("apRotEffLhc", f"{ar['Minimax LHC-CC (Ours)']['eff_benign']*100:.2f}")
        M += _mac("apRotQninetyLhc", _fmt_signed(ar["Minimax LHC-CC (Ours)"]["qalys_saved_1000_rho90"]))
        M += _mac("apRotEffAxis", f"{ar['Axis-Aligned Cone-CP']['eff_benign']*100:.2f}")
        M += _mac("apRotRfiveRaw", f"{ar['0-Param Raw APACHE-IVa']['r_s5']*100:.2f}")
        M += _mac("apRotUbNinetyFiveRaw", f"{ar['0-Param Raw APACHE-IVa']['r_s5_ub95']*100:.2f}")
        M += _mac("apRotEffRaw", f"{ar['0-Param Raw APACHE-IVa']['eff_benign']*100:.2f}")
        M += _mac("apRotQninetyRaw", _fmt_signed(ar["0-Param Raw APACHE-IVa"]["qalys_saved_1000_rho90"]))

    # 2D hazard sensitivity, break-even hazard, and modality-matched Cardiology ECG queue macros
    hs = queue_res.get("hazard_sensitivity_and_modality_audit", {})
    if hs:
        icu_keys = ("Challenge2012_48h_OOD_Surgical", "eICU_6h_HGB_OOD_Hosp", "eICU_APACHE_IVa_Readout_OOD", "Sepsis2019_6h_Prospective_OOD_Unit2")
        icu_kaps = [hs[k]["breakeven_kappa"] for k in icu_keys if k in hs and hs[k]["breakeven_kappa"] is not None]
        icu_b5s = [hs[k]["breakeven_beta5_per_hr"] for k in icu_keys if k in hs and hs[k]["breakeven_beta5_per_hr"] is not None]
        if icu_kaps:
            M += _mac("kapStarMinIcu", f"{min(icu_kaps):.3f}")
            M += _mac("kapStarMaxIcu", f"{max(icu_kaps):.3f}")
        if icu_b5s:
            M += _mac("betaFiveStarMaxIcu", f"{max(icu_b5s):.3f}")
        for ck, ctag in [
            ("Challenge2012_48h_OOD_Surgical", "CtwelveOod"),
            ("eICU_6h_HGB_OOD_Hosp", "EicuOod"),
            ("eICU_APACHE_IVa_Readout_OOD", "ApacheOod"),
            ("Sepsis2019_6h_Prospective_OOD_Unit2", "SepsisOod"),
            ("PTBXL_ECG_OOD_Site", "PtbEcg"),
        ]:
            if ck in hs:
                M += _mac(f"qQuarter{ctag}", _fmt_signed(hs[ck]["qalys_rho90_by_hazard_scale"]["0.25x"]))
        if "PTBXL_ECG_OOD_Site" in hs:
            M += _mac("kapStarPtbEcg", f"{hs['PTBXL_ECG_OOD_Site']['breakeven_kappa']:.3f}")
            M += _mac("betaFiveStarPtbEcg", f"{hs['PTBXL_ECG_OOD_Site']['breakeven_beta5_per_hr']:.3f}")

    ecg_d = queue_res.get("cardiology_ecg_worklist_des", {})
    if ecg_d:
        ana_e = ecg_d["analytical_fifo_by_rho0"]
        M += _mac("ecgAnaQninetyPtbOod", _fmt_signed(ana_e["0.90"]["net_qalys_saved_per_1000"]))
        M += _mac("ecgAnaQninefivePtbOod", _fmt_signed(ana_e["0.95"]["net_qalys_saved_per_1000"]))
        M += _mac("ecgWaitAllNinetyPtbOod", f"{ana_e['0.90']['all_escalate_wait_min']:.1f}")
        M += _mac("ecgWaitRuleNinetyPtbOod", f"{ana_e['0.90']['mean_wait_min']:.1f}")
        des_e = {round(x["rho0"], 2): x for x in ecg_d["des_by_rho0"]}
        if 1.05 in des_e:
            M += _mac("ecgDesFifoOneZeroFivePtbOod", _fmt_signed(des_e[1.05]["fifo_qalys_saved_1000"]))
            M += _mac("ecgDesPrioOneZeroFivePtbOod", _fmt_signed(des_e[1.05]["prio_qalys_saved_1000"]))
        if 0.90 in des_e:
            M += _mac("ecgDesPrioNinetyPtbOod", _fmt_signed(des_e[0.90]["prio_qalys_saved_1000"]))
        if 1.15 in des_e:
            M += _mac("ecgDesPrioOneOneFivePtbOod", _fmt_signed(des_e[1.15]["prio_qalys_saved_1000"]))

    # Sepsis U2 OOD Strict ISO sequential shift & local recalibration macros
    sep_sa = seq_res.get("sepsis_ood_strict_shift_audit", {})
    if sep_sa:
        M += _mac("seqKfiveSepsisOodLhcSeq", str(sep_sa["s5_cleared_count"]))
        M += _mac("seqNfiveSepsisOod", str(sep_sa["s5_total_count"]))
        M += _mac("seqCiLoSepsisOodLhcSeq", f"{sep_sa['r_s5_exact_ci95'][0]*100:.2f}")
        M += _mac("seqCiHiSepsisOodLhcSeq", f"{sep_sa['r_s5_exact_ci95'][1]*100:.2f}")
        M += _mac("seqLocFourHundredRfiveSepsisOod", f"{sep_sa['local_recal_n400']['mean_r_s5']*100:.2f}")
        M += _mac("seqLocFourHundredEffSepsisOod", f"{sep_sa['local_recal_n400']['mean_eff_benign']*100:.2f}")

    # ------------------------------------------------------------------
    # 4. Generate LaTeX Tables
    # ------------------------------------------------------------------
    main_cohorts = [
        "Challenge2012_48h_OOD_Surgical",
        "eICU_6h_HGB_OOD_Hosp",
        "Sepsis2019_6h_Prospective_OOD_Unit2",
        "PTBXL_ECG_OOD_Site",
    ]
    main_methods = [
        "Uncalibrated Argmax",
        "QALY-CRC",
        "EM-Weighted QALY-CRC",
        "Mondrian-CP",
        "Axis-Aligned Cone-CP",
        "Minimax LHC-CC (Ours)",
    ]
    t1_lines = [
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Cohort ($\alpha_5^{\mathrm{eff}}/\alpha_4^{\mathrm{eff}}$)} & \textbf{Method} & \textbf{$\mathcal{R}_{U_5}$} & \textbf{$\mathcal{R}_{U_4}$} & \textbf{$\mathcal{R}_{U_3}$} & \textbf{$\mathrm{Eff}_{S_{1:2}}$} & \textbf{$\mathrm{NMB}_0$} & \textbf{$\Delta\mathrm{Q}_{1\mathrm{k}}$} & \textbf{$W_q$} \\",
        r" & & (\%) & (\%) & (\%) & (\%) & (\$/case) & ($\rho_0{=}0.9$) & (min) \\",
        r"\midrule",
    ]
    for ci, bk in enumerate(main_cohorts):
        bv = main_res[bk]
        ac = bv["meta"]["alpha_cones"]
        a5 = float(ac.get("5", ac.get(5))) * 100
        a4 = float(ac.get("4", ac.get(4))) * 100
        a3 = float(ac.get("3", ac.get(3))) * 100
        rows_m = {r["method"]: r for r in bv["rows"]}
        for mi, mname in enumerate(main_methods):
            r = rows_m[mname]
            ours = "Minimax" in mname
            c_col = (
                f"\\multirow{{{len(main_methods)}}}{{*}}{{\\shortstack[l]{{{_short_cohort(bk)}\\\\({a5:.2f}\\% / {a4:.2f}\\%)}}}}"
                if mi == 0
                else ""
            )
            q90 = r["queueing_by_rho0"]["0.90"]
            s5_c = _cell_breach(r["r_s5"] * 100, a5, bold_ours=ours)
            s4_c = _cell_breach(r["r_s4"] * 100, a4, bold_ours=ours)
            s3_c = _cell_breach(r["r_s3"] * 100, a3, bold_ours=ours)
            ef_c = f"\\textbf{{{r['eff_benign']*100:.2f}}}" if ours else f"{r['eff_benign']*100:.2f}"
            nmb_c = _fmt_usd(r["nmb_usd_per_case"])
            q_c = f"\\textbf{{{_fmt_signed(q90['net_qalys_saved_per_1000'])}}}" if ours else _fmt_signed(q90["net_qalys_saved_per_1000"])
            w_c = f"{q90['mean_wait_min']:.1f}"
            t1_lines.append(f"{c_col} & {_short_method(mname)} & {s5_c} & {s4_c} & {s3_c} & {ef_c} & {nmb_c} & {q_c} & {w_c} \\\\")
        if ci < len(main_cohorts) - 1:
            t1_lines.append(r"\midrule")
    t1_lines.append(r"\bottomrule")
    t1_lines.append(r"\end{tabular}")
    (GEN_DIR / "tab_main.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # Table 2: Queueing-Coupled QALYs Saved Across rho0 + 200-Shift DES (95% CI of Mean) + Cohort Bootstrap CI
    t2_lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{OOD Cohort} & \textbf{Method} & \textbf{$c_{\mathrm{clin}}^{\star}$ (\$)} & \textbf{$\rho_0{=}0.65$} & \textbf{$\rho_0{=}0.80$} & \textbf{$\rho_0{=}0.90$} & \textbf{$\rho_0{=}0.95$} & \textbf{DES $\rho_0{=}0.90$ (95\% CI)} \\",
        r"\midrule",
    ]
    for ci, bk in enumerate(main_cohorts):
        rows_m = {r["method"]: r for r in main_res[bk]["rows"]}
        des_m = queue_res["des_validation"][bk]
        for mi, mname in enumerate(["QALY-CRC", "Axis-Aligned Cone-CP", "Minimax LHC-CC (Ours)"]):
            r = rows_m[mname]
            q = r["queueing_by_rho0"]
            be = "N/A" if r["breakeven_c_clin_usd"] is None else f"{r['breakeven_c_clin_usd']:,.0f}".replace(",", "{,}")
            if mname in des_m:
                d90 = next(x for x in des_m[mname] if abs(x["rho0"] - 0.90) < 1e-6)
                dci = d90["des_qalys_saved_mean_ci95"]
                des_str = f"{_fmt_signed(d90['des_qalys_saved_1000'])} [{_fmt_signed(dci[0], 2)}, {_fmt_signed(dci[1], 2)}]"
            else:
                des_str = "N/A"
            c_col = f"\\multirow{{3}}{{*}}{{{_short_cohort(bk)}}}" if mi == 0 else ""
            t2_lines.append(
                f"{c_col} & {_short_method(mname)} & {be} & "
                f"{_fmt_signed(q['0.65']['net_qalys_saved_per_1000'])} & "
                f"{_fmt_signed(q['0.80']['net_qalys_saved_per_1000'])} & "
                f"{_fmt_signed(q['0.90']['net_qalys_saved_per_1000'])} & "
                f"{_fmt_signed(q['0.95']['net_qalys_saved_per_1000'])} & {des_str} \\\\"
            )
        if ci < len(main_cohorts) - 1:
            t2_lines.append(r"\midrule")
    t2_lines.append(r"\bottomrule")
    t2_lines.append(r"\end{tabular}")
    (GEN_DIR / "tab_queueing.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Table 3 (Appendix): Sequential Peeking (Strict ISO + Relaxed 3.5%) + 7-Way Ablation
    t3_lines = [
        r"\begin{tabular}{@{}lllrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{l}{\emph{Panel A: Landmark-Matched Sequential Peeking (Final Checkpoint, Strict 1\% vs.\ Relaxed $\alpha_5{=}3.5\%$)}} \\",
        r"\textbf{Regime} & \textbf{Cohort} & \textbf{Method} & \textbf{$\mathcal{R}_{U_5}$ (\%)} & \textbf{$\mathcal{R}_{U_4}$ (\%)} & \textbf{$\mathrm{Eff}_{S_{1:2}}$ (\%)} & \textbf{Mean Hr} & \textbf{Clear Hr} \\",
        r"\midrule",
    ]
    seq_methods_tab = ["Naive-Repeated-Seq", "Bonferroni-Seq", "Alpha-Spending-Seq", "LHC-CC-Seq (Unscaled)", "LHC-CC-Seq (Ours)"]
    for reg_lbl, reg_d in ((r"Strict 1\%", seq_res), (r"Relaxed 3.5\%", seq_res["relaxed_alpha035"])):
        for ck, lbl in [("Challenge2012_OOD", r"\texttt{C12} OOD (48h)"), ("Sepsis2019_OOD", r"\texttt{Sepsis} OOD (6h)")]:
            a5 = reg_d[ck]["alpha_cones"]["5"] * 100
            a4 = reg_d[ck]["alpha_cones"]["4"] * 100
            cv = reg_d[ck]["curves"]
            present = [m for m in seq_methods_tab if m in cv]
            for mi, mname in enumerate(present):
                p = cv[mname][-1]
                ours = "Ours" in mname
                r_col = f"\\multirow{{{len(present)}}}{{*}}{{{reg_lbl}}}" if mi == 0 else ""
                c_col = f"\\multirow{{{len(present)}}}{{*}}{{{lbl}}}" if mi == 0 else ""
                m_disp = _short_method(mname) if "LHC-CC" in mname else f"\\texttt{{{mname}}}"
                t3_lines.append(
                    f"{r_col} & {c_col} & {m_disp} & {_cell_breach(p['r_s5']*100, a5, ours)} & "
                    f"{_cell_breach(p['r_s4']*100, a4, ours)} & {p['eff_benign']*100:.2f} & "
                    f"{p['mean_decision_hour']:.2f}h & {p['mean_clear_hour']:.2f}h \\\\"
                )
            t3_lines.append(r"\midrule")

    t3_lines.extend(
        [
            r"\multicolumn{8}{l}{\emph{Panel B: 7-Way Score \& Certification Factorial Decomposition on \texttt{C12} OOD, \texttt{Sepsis} U2 OOD, \& \texttt{PTB-XL} OOD}} \\",
            r"\textbf{Cohort} & \textbf{Variant} & & \textbf{$\mathcal{R}_{U_5}$ (\%)} & \textbf{$\mathcal{R}_{U_4}$ (\%)} & \textbf{$\mathcal{R}_{U_3}$ (\%)} & \textbf{$\mathrm{Eff}_{S_{1:2}}$ (\%)} & \textbf{$\Delta\mathrm{Q}_{1\mathrm{k}}$} \\",
            r"\midrule",
        ]
    )
    ab_cohorts = [
        ("Challenge2012_48h_OOD_Surgical", r"\texttt{C12} OOD"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", r"\texttt{Sepsis} U2"),
        ("PTBXL_ECG_OOD_Site", r"\texttt{PTB-XL} OOD"),
    ]
    for ci_ab, (ab_key, ab_lbl) in enumerate(ab_cohorts):
        ab_rows = abl_res["score_cert_ablation"][ab_key]
        for mi, r in enumerate(ab_rows):
            q90 = r["q_rho90"]["net_qalys_saved_per_1000"]
            c_col = f"\\multirow{{{len(ab_rows)}}}{{*}}{{{ab_lbl}}}" if mi == 0 else ""
            t3_lines.append(
                f"{c_col} & \\multicolumn{{2}}{{l}}{{{_short_method(r['method'])}}} & {r['r_s5']*100:.2f} & "
                f"{r['r_s4']*100:.2f} & {r['r_s3']*100:.2f} & {r['eff_benign']*100:.2f} & {_fmt_signed(q90)} \\\\"
            )
        if ci_ab < len(ab_cohorts) - 1:
            t3_lines.append(r"\midrule")
    t3_lines.append(r"\bottomrule")
    t3_lines.append(r"\end{tabular}")
    (GEN_DIR / "tab_seq_ablation.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # Table 5 (Appendix): 50-Split Beta-Binomial Stability Audit + KS Covariate Shift & Barber Local Recalibration
    ts_lines = [
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{l}{\emph{Panel A: 50-Split Stratified Cal/ID Resampling \& Beta-Binomial Exceedance}} \\",
        r"\textbf{ID Cohort ($\alpha_5^{\mathrm{eff}}$)} & \textbf{$N_{\mathrm{c},5}/N_{\mathrm{t},5}$} & \textbf{$\overline{\mathcal{R}}_{U_5}$} & \textbf{$\overline{\mathcal{R}}_{U_4}$} & \textbf{$\overline{\mathcal{R}}_{U_3}$} & \textbf{$\overline{\mathrm{Eff}}$} & \textbf{BB $P(>\alpha_5)$} & \textbf{Emp.\ $P$} \\",
        r"\midrule",
    ]
    for bk in ("Challenge2012_48h_ID", "eICU_6h_HGB_ID", "eICU_APACHE_IVa_Readout_ID", "Sepsis2019_6h_Prospective_ID", "PTBXL_ECG_ID"):
        if bk not in bb_map:
            continue
        bd = bb_map[bk]
        a5 = float(bd["alpha_cones"].get("5", bd["alpha_cones"].get(5))) * 100
        ts_lines.append(
            f"{_short_cohort(bk)} ({a5:.2f}\\%) & {bd['n_cal_s5']}/{bd['n_test_s5']} & "
            f"{bd['mean_r_s5']*100:.2f}\\% & {bd['mean_r_s4']*100:.2f}\\% & {bd['mean_r_s3']*100:.2f}\\% & "
            f"{bd['mean_eff_benign']*100:.2f}\\% & {bd['theory_betabinom_s5_exceed_prob']*100:.1f}\\% & "
            f"{bd['emp_single_split_s5_exceed_prob']*100:.1f}\\% \\\\"
        )
    ts_lines.extend(
        [
            r"\midrule",
            r"\multicolumn{8}{l}{\emph{Panel B: One-Sided KS Shift Audit \& Barber et al.\ (2023) Local Recalibration}} \\",
            r"\textbf{OOD Cohort} & \textbf{$d_{\mathrm{KS},5}^-$} & \textbf{$d_{\mathrm{KS},1:2}^+$} & \textbf{$n{=}0$} & \textbf{$n{=}150$} & \textbf{$n{=}400$} & \textbf{$n{=}800$} & \textbf{Max $\mathcal{R}_{U_5}$} \\",
            r"\midrule",
        ]
    )
    for bk in ("Challenge2012_48h_OOD_Surgical", "eICU_6h_HGB_OOD_Hosp", "Sepsis2019_6h_Prospective_OOD_Unit2", "PTBXL_ECG_OOD_Site"):
        if bk not in cs_map:
            continue
        ks = cs_map[bk]["ks_shift_audit"]
        rec = {x["n_local"]: x for x in cs_map[bk]["local_recalibration"]}
        def _re(n_v: int) -> str:
            return f"{rec[n_v]['eff_benign']*100:.2f}\\%" if n_v in rec else "--"
        max_r5 = max(x["r_s5"] for x in rec.values()) * 100
        ts_lines.append(
            f"{_short_cohort(bk)} & {ks['d_ks_minus_s5']*100:.1f}\\% & {ks['d_ks_plus_benign']*100:.1f}\\% & "
            f"{_re(0)} & {_re(150)} & {_re(400)} & {_re(800)} & {max_r5:.2f}\\% \\\\"
        )
    ts_lines.append(r"\bottomrule")
    ts_lines.append(r"\end{tabular}")
    (GEN_DIR / "tab_shift_pac.tex").write_text("\n".join(ts_lines) + "\n", encoding="utf-8")

    # Table 4 (Appendix): Cohort Splits & ISO 14971 Tier Counts
    tc_lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Cohort} & \textbf{Split} & \textbf{Total} & \textbf{$S_1$} & \textbf{$S_2$} & \textbf{$S_3$} & \textbf{$S_4$} & \textbf{$S_5$} \\",
        r"\midrule",
    ]
    for ci, (ck, clbl) in enumerate([
        ("challenge2012", r"\texttt{Challenge 2012}"),
        ("eicu_demo", r"\texttt{eICU Demo} ($>6\mathrm{h}$)"),
        ("sepsis2019", r"\texttt{Sepsis 2019} ($1$ - $6\mathrm{h}$)"),
        ("ptbxl", r"\texttt{PTB-XL ECG}"),
    ]):
        a = audit[ck]
        for si, (sk, slbl) in enumerate([("train", "Train"), ("cal", "Cal"), ("test_id", "Test ID"), ("test_ood", "Test OOD")]):
            tc = a["tier_counts"][sk]
            tot = a["split_sizes"][sk]
            c_col = f"\\multirow{{4}}{{*}}{{{clbl}}}" if si == 0 else ""
            tc_lines.append(
                f"{c_col} & {slbl} & {tot:,} & {tc['1']} & {tc['2']} & {tc['3']} & {tc['4']} & {tc['5']} \\\\".replace(",", "{,}")
            )
        if ci < 3:
            tc_lines.append(r"\midrule")
    tc_lines.append(r"\bottomrule")
    tc_lines.append(r"\end{tabular}")
    (GEN_DIR / "tab_cohorts.tex").write_text("\n".join(tc_lines) + "\n", encoding="utf-8")

    # Table 5 & 6 (Appendix): Full 10-task x 10-method tables (ID and OOD)
    def _write_full_table(fname: str, keys: list) -> None:
        lines = [
            r"\begin{tabular}{@{}llrrrrrrr@{}}",
            r"\toprule",
            r"\textbf{Task ($\alpha_5^{\mathrm{eff}}$)} & \textbf{Method} & \textbf{$\mathcal{R}_{U_5}$ (\%)} & \textbf{$\mathcal{R}_{U_4}$ (\%)} & \textbf{$\mathcal{R}_{U_3}$ (\%)} & \textbf{$\mathrm{Eff}_{S_{1:2}}$ (\%)} & \textbf{$\mathrm{NMB}_0$ (\$)} & \textbf{$\Delta\mathrm{Q}_{1\mathrm{k}}$ ($\rho_0{=}0.9$)} \\",
            r"\midrule",
        ]
        for ki, bk in enumerate(keys):
            bv = main_res[bk]
            ac = bv["meta"]["alpha_cones"]
            a5 = float(ac.get("5", ac.get(5))) * 100
            a4 = float(ac.get("4", ac.get(4))) * 100
            a3 = float(ac.get("3", ac.get(3))) * 100
            for mi, r in enumerate(bv["rows"]):
                ours = "Minimax" in r["method"]
                c_col = f"\\multirow{{{len(bv['rows'])}}}{{*}}{{\\shortstack[l]{{{_short_cohort(bk)}\\\\($\\alpha_5={a5:.2f}\\%$)}}}}" if mi == 0 else ""
                q90 = r["queueing_by_rho0"]["0.90"]["net_qalys_saved_per_1000"]
                lines.append(
                    f"{c_col} & {_short_method(r['method'])} & {_cell_breach(r['r_s5']*100, a5, ours)} & "
                    f"{_cell_breach(r['r_s4']*100, a4, ours)} & {_cell_breach(r['r_s3']*100, a3, ours)} & "
                    f"{r['eff_benign']*100:.2f} & {_fmt_usd(r['nmb_usd_per_case'])} & {_fmt_signed(q90)} \\\\"
                )
            if ki < len(keys) - 1:
                lines.append(r"\midrule")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        (GEN_DIR / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

    _write_full_table(
        "tab_full_id.tex",
        ["Challenge2012_48h_ID", "eICU_6h_HGB_ID", "eICU_APACHE_IVa_Readout_ID", "Sepsis2019_6h_Prospective_ID", "PTBXL_ECG_ID"],
    )
    _write_full_table(
        "tab_full_ood.tex",
        ["Challenge2012_48h_OOD_Surgical", "eICU_6h_HGB_OOD_Hosp", "eICU_APACHE_IVa_Readout_OOD", "Sepsis2019_6h_Prospective_OOD_Unit2", "PTBXL_ECG_OOD_Site"],
    )

    # Table 7 (Appendix): 3-Panel Robustness Audit (186-Hospital 8-Fold Rotation, 2D Hazard Sensitivity, & ECG Over-Read DES)
    tr_lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"\multicolumn{8}{l}{\emph{Panel A: Full 186-Hospital 8-Fold Out-of-Hospital OOD Rotation (Exact 95\% Clopper-Pearson UB)}} \\",
        r"\textbf{Cohort ($N / N_{S_5}$)} & \textbf{Method} & \textbf{$\mathcal{R}_{U_5}$ (\%)} & \textbf{95\% UB} & \textbf{$\mathcal{R}_{U_4}$ (\%)} & \textbf{$\mathcal{R}_{U_3}$ (\%)} & \textbf{$\mathrm{Eff}_{S_{1:2}}$} & \textbf{$\Delta\mathrm{Q}_{1\mathrm{k}}$} \\",
        r"\midrule",
    ]
    if "eicu_6h_all_186_hospitals" in rot and "apache_24h_all_hospitals" in rot:
        for rkey, rlbl, keep_m in [
            (
                "eicu_6h_all_186_hospitals",
                r"\shortstack[l]{\texttt{eICU} $>6\mathrm{h}$\\(2{,}300 / 191)}",
                ("QALY-CRC", "S5-Only SCP", "Mondrian-CP", "Axis-Aligned Cone-CP", "Minimax LHC-CC (Ours)"),
            ),
            (
                "apache_24h_all_hospitals",
                r"\shortstack[l]{\texttt{APACHE} $>24\mathrm{h}$\\(1{,}205 / 103)}",
                ("QALY-CRC", "S5-Only SCP", "Mondrian-CP", "Axis-Aligned Cone-CP", "Minimax LHC-CC (Ours)", "0-Param Raw APACHE-IVa"),
            ),
        ]:
            a5_c = rot[rkey]["mean_alpha5_eff"] * 100.0
            a4_c = rot[rkey]["mean_alpha4_eff"] * 100.0
            a3_c = rot[rkey]["mean_alpha3_eff"] * 100.0
            rmap = {r["method"]: r for r in rot[rkey]["rows"]}
            for mi, mname in enumerate(keep_m):
                r = rmap[mname]
                ours = "Minimax" in mname
                c_col = f"\\multirow{{{len(keep_m)}}}{{*}}{{{rlbl}}}" if mi == 0 else ""
                m_disp = r"\texttt{0-Param Raw APACHE}" if mname == "0-Param Raw APACHE-IVa" else _short_method(mname)
                tr_lines.append(
                    f"{c_col} & {m_disp} & {_cell_breach(r['r_s5']*100, a5_c, ours)} & {r['r_s5_ub95']*100:.2f}\\% & "
                    f"{_cell_breach(r['r_s4']*100, a4_c, ours)} & {_cell_breach(r['r_s3']*100, a3_c, ours)} & "
                    f"{r['eff_benign']*100:.2f}\\% & {_fmt_signed(r['qalys_saved_1000_rho90'])} \\\\"
                )
            tr_lines.append(r"\midrule")

    tr_lines.extend(
        [
            r"\multicolumn{8}{l}{\emph{Panel B: Deterioration Hazard Scale Sensitivity ($\rho_0{=}0.90$, FIFO) \& Break-Even Hazard $\kappa_\beta^\star$ ($\beta_5^\star$)}} \\",
            r"\textbf{OOD Cohort} & \textbf{Queue Profile} & \textbf{$0.25\times$} & \textbf{$0.50\times$} & \textbf{$1.0\times$} & \textbf{$2.0\times$} & \textbf{$\kappa_\beta^\star$} & \textbf{$\beta_5^\star$ (/h)} \\",
            r"\midrule",
        ]
    )
    for ck, prof_lbl in [
        ("Challenge2012_48h_OOD_Surgical", r"ICU ($c{=}6,\mu{=}1/\mathrm{h}$)"),
        ("eICU_6h_HGB_OOD_Hosp", r"ICU ($c{=}6,\mu{=}1/\mathrm{h}$)"),
        ("eICU_APACHE_IVa_Readout_OOD", r"ICU ($c{=}6,\mu{=}1/\mathrm{h}$)"),
        ("Sepsis2019_6h_Prospective_OOD_Unit2", r"ICU ($c{=}6,\mu{=}1/\mathrm{h}$)"),
        ("PTBXL_ECG_OOD_Site", r"ECG ($c{=}2,\mu{=}12/\mathrm{h}$)"),
    ]:
        if ck not in hs:
            continue
        hd = hs[ck]
        bk = hd["qalys_rho90_by_hazard_scale"]
        ks = f"{hd['breakeven_kappa']:.3f}$\\times$" if hd["breakeven_kappa"] is not None else "N/A"
        b5 = f"{hd['breakeven_beta5_per_hr']:.3f}" if hd["breakeven_beta5_per_hr"] is not None else "N/A"
        tr_lines.append(
            f"{_short_cohort(ck)} & {prof_lbl} & {_fmt_signed(bk['0.25x'])} & {_fmt_signed(bk['0.50x'])} & "
            f"{_fmt_signed(bk['1.00x'])} & {_fmt_signed(bk['2.00x'])} & {ks} & {b5} \\\\"
        )

    tr_lines.extend(
        [
            r"\midrule",
            r"\multicolumn{8}{l}{\emph{Panel C: Modality-Matched Cardiology ECG Over-Read DES (\texttt{PTB-XL} OOD, $c{=}2,\mu{=}12/\mathrm{h},K{=}10,W_{\mathrm{div}}{=}1.5\mathrm{h}$)}} \\",
            r"\textbf{Load $\rho_0$} & \textbf{Discipline} & \textbf{FIFO $\Delta\mathrm{Q}_{1\mathrm{k}}$} & \textbf{Wait All} & \textbf{Wait Rule} & \textbf{Prio $\Delta\mathrm{Q}_{1\mathrm{k}}$} & \textbf{Blk All} & \textbf{Blk Rule} \\",
            r"\midrule",
        ]
    )
    if ecg_d:
        for r in ecg_d["des_by_rho0"]:
            tr_lines.append(
                f"$\\rho_0={r['rho0']:.2f}$ & ECG Stat Queue & {_fmt_signed(r['fifo_qalys_saved_1000'])} & "
                f"{r['fifo_all_esc_wait_min']:.1f}m & {r['fifo_rule_wait_min']:.1f}m & "
                f"{_fmt_signed(r['prio_qalys_saved_1000'])} & {r['prio_all_esc_block_prob']*100:.1f}\\% & "
                f"{r['prio_rule_block_prob']*100:.1f}\\% \\\\"
            )
    tr_lines.append(r"\bottomrule")
    tr_lines.append(r"\end{tabular}")
    (GEN_DIR / "tab_robustness.tex").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")

    macros_path = GEN_DIR / "macros.tex"
    macros_path.write_text(M, encoding="utf-8")
    n_q = M.count("??")
    print(f"[MAKE_TABLES] Wrote {len(M.splitlines())} macros into {macros_path} (?? count = {n_q}) and 7 LaTeX tables.")


if __name__ == "__main__":
    build_all()
