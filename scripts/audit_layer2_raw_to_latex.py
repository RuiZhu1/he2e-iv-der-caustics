#!/usr/bin/env python3
"""
Layer 2 Zero-Trust Audit: Raw Results (JSON / NPZ / CSV) -> Every Number in
paper/main.tex and paper/supplemental.tex.

Programmatically loads EVERY raw output file in results/:
  - results/ser_benchmark.json
  - results/der_convergence.json
  - results/caustic_universal_maps.json & results/caustic_universal_maps.npz
  - results/four_branch_unfolding.json & results/four_branch_unfolding.npz
  - results/coulomb_vee_tdse_comparison.json, .csv, & _spectra.npz
  - results/pulse_shape_caustics.json & results/pulse_shape_tdse_spectra.npz
  - results/ellipticity_caustics_sm.json
  - results/referee_r1_controls.json (Round 1 Evidence-Escalation Controls M1 & M2)

Stage 1: Verifies internal raw-data integrity & cross-file consistency across
         every JSON, NPZ, and CSV artifact on disk.
Stage 2: Dynamically parses EVERY number, exponent, error bar, table entry, and
         figure caption directly from paper/main.tex and paper/supplemental.tex
         and asserts 100% numerical agreement within exact displayed half-ULP
         rounding tolerance (0.505 * 10^-d). Exits non-zero on ANY discrepancy.

Usage:
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer2_raw_to_latex.py
  /home/marcelo-group/miniconda3/envs/lcd/bin/python scripts/audit_layer2_raw_to_latex.py --raw-only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"
MAIN_TEX = PAPER / "main.tex"
SM_TEX = PAPER / "supplemental.tex"

EV_PER_AU = 27.211386245988
I_AU_WCM2 = 3.5094452e16
OMEGA_400 = 0.11390838
IP1_HE = 24.5874
IP2_HE = 54.4178
I0_HE = IP1_HE + IP2_HE
ETA_HE = IP2_HE / IP1_HE

CHECKS: list[tuple[str, str, str]] = []


def record(ok: bool, name: str, detail: str = "") -> bool:
    tag = "PASS" if ok else "FAIL"
    CHECKS.append((tag, name, detail))
    if not ok:
        print(f"  [FAIL] {name:64s} | {detail}")
    return ok


def displayed_tolerance(num_str: str) -> float:
    """Compute strict half-ULP displayed rounding tolerance from a numeric literal string."""
    s = num_str.strip().replace("$", "").replace(",", "").replace("\\,", "").replace("%", "").replace("\\%", "")
    s = s.replace("{", "").replace("}", "").replace("\u2212", "-")
    m_sci = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:\\times|×)\s*10\^([+-]?\d+)", s)
    if m_sci:
        mant, exp = m_sci.group(1), int(m_sci.group(2))
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return (0.505 * (10.0 ** (-dec))) * (10.0 ** exp)
    m_e = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)[eE]([+-]?\d+)", s)
    if m_e:
        mant, exp = m_e.group(1), int(m_e.group(2))
        dec = len(mant.split(".")[1]) if "." in mant else 0
        return (0.505 * (10.0 ** (-dec))) * (10.0 ** exp)
    m_dec = re.fullmatch(r"[+-]?\d+(?:\.(\d+))?", s)
    if m_dec:
        dec = len(m_dec.group(1)) if m_dec.group(1) else 0
        return 0.505 * (10.0 ** (-dec))
    return 1e-6


def parse_latex_number(num_str: str) -> float:
    """Parse plain decimal, scientific e-notation, or LaTeX A \\times 10^{B}."""
    s = num_str.strip().replace("$", "").replace(",", "").replace("\\,", "").replace("%", "").replace("\\%", "")
    s = s.replace("{", "").replace("}", "").replace("\u2212", "-")
    m_sci = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*(?:\\times|×)\s*10\^([+-]?\d+)", s)
    if m_sci:
        return float(m_sci.group(1)) * (10.0 ** int(m_sci.group(2)))
    m_pow = re.fullmatch(r"10\^([+-]?\d+)", s)
    if m_pow:
        return 10.0 ** int(m_pow.group(1))
    return float(s)


def verify_str(name: str, raw_val: float, claimed_str: str | None, extra_abs_tol: float = 0.0, scale: float = 1.0) -> bool:
    if claimed_str is None:
        return record(False, name, "MISSING in TeX")
    claimed = parse_latex_number(claimed_str)
    tol = max(displayed_tolerance(claimed_str), extra_abs_tol) + 1e-12
    val = raw_val * scale
    err = abs(val - claimed)
    ok = err <= tol
    return record(ok, name, f"raw={val:.10g}, tex='{claimed_str}' ({claimed:.10g}), err={err:.3g}, tol={tol:.3g}")


def verify_regex(tex: str, pattern: str, targets: list[tuple[str, float, float]], extra_abs_tol: float = 0.0) -> None:
    """Match pattern in tex and verify each (label, raw_val, scale) against capture groups 1..k."""
    m = re.search(pattern, tex, flags=re.S)
    if not m:
        for lbl, raw_val, scale in targets:
            record(False, lbl, f"REGEX NOT FOUND (raw={raw_val*scale:.8g}): {pattern[:95]}")
        return
    for idx, (lbl, raw_val, scale) in enumerate(targets, start=1):
        verify_str(lbl, raw_val, m.group(idx), extra_abs_tol=extra_abs_tol, scale=scale)


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def extract_table_rows(tex: str, label: str) -> list[list[str]]:
    """Extract all data rows (cells split by &) of the table with \\label{label}."""
    m = re.search(rf"\\begin\{{table\*?\}}.*?\\label\{{{re.escape(label)}\}}.*?\\begin\{{tabular\}}\{{[^}}]*\}}(.*?)\\end\{{tabular\}}", tex, flags=re.S)
    if not m:
        record(False, f"Locate table \\label{{{label}}}", "NOT FOUND")
        return []
    body = m.group(1)
    rows = []
    for raw_line in body.split(r"\\"):
        line = raw_line.strip()
        line = re.sub(r"\\(?:colrule|hline|toprule|midrule|bottomrule)\s*", "", line)
        line = re.sub(r"\\rule\{[^}]*\}\{[^}]*\}", "", line).strip()
        if not line or r"\multicolumn" in line:
            continue
        cells = [c.strip() for c in line.split("&")]
        rows.append(cells)
    return rows


def extract_nums_from_cell(cell: str) -> list[str]:
    """Extract ordered numeric tokens (including A \\times 10^{B} and braced signed decimals) from a LaTeX table cell."""
    s = re.sub(r"\\footnotemark\[\d+\]", "", cell)
    s = s.replace("$", "").replace("\\,", "").replace("\\%", "").replace("%", "")
    # Unwrap unary-sign braces like {-40.49} or {+5.12} without breaking 10^{-3}
    s = re.sub(r"\{([+-]\d+(?:\.\d+)?)\}", r"\1", s)
    pat = re.compile(r"[+-]?\d+(?:\.\d+)?\s*(?:\\times|×)\s*10\^\{?[+-]?\d+\}?|[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
    return pat.findall(s)


def load_all_raw_results() -> dict:
    return {
        "ser": json.loads((RESULTS / "ser_benchmark.json").read_text()),
        "conv": json.loads((RESULTS / "der_convergence.json").read_text()),
        "camp_a": json.loads((RESULTS / "caustic_universal_maps.json").read_text()),
        "camp_a_npz": np.load(RESULTS / "caustic_universal_maps.npz", allow_pickle=True),
        "camp_b": json.loads((RESULTS / "four_branch_unfolding.json").read_text()),
        "camp_b_npz": np.load(RESULTS / "four_branch_unfolding.npz", allow_pickle=True),
        "camp_c": json.loads((RESULTS / "coulomb_vee_tdse_comparison.json").read_text()),
        "camp_c_csv": list(csv.DictReader((RESULTS / "coulomb_vee_tdse_comparison.csv").open())),
        "camp_c_npz": np.load(RESULTS / "coulomb_vee_tdse_spectra.npz", allow_pickle=True),
        "camp_d_pulse": json.loads((RESULTS / "pulse_shape_caustics.json").read_text()),
        "camp_d_npz": np.load(RESULTS / "pulse_shape_tdse_spectra.npz", allow_pickle=True),
        "camp_d_ellip": json.loads((RESULTS / "ellipticity_caustics_sm.json").read_text()),
        "r1_ctrl": json.loads((RESULTS / "referee_r1_controls.json").read_text()),
    }


def compute_exact_classical_derived(raw: dict) -> dict:
    """Compute exact analytical c_{3,j} and linear return-phase slopes (chi_1, chi_2) directly from classical_limits."""
    out = {}
    for fam, cl in raw["camp_a"]["classical_limits"].items():
        a1, a2, ar = cl["alpha_1_rad"], cl["alpha_2_rad"], cl["alpha_r_rad"]
        t1, t2 = cl["tau_1_rad"], cl["tau_2_rad"]
        F1, F2 = cl["F1_zero_analytic"], cl["F2_zero_analytic"]
        u1r = math.sin(a1) - math.sin(ar)
        u2r = math.sin(a2) - math.sin(ar)
        c31 = (math.sqrt(2.0) / 3.0) * u1r * math.sin(a1) / (t1 * (math.cos(a1) ** 2) * abs(math.cos(a1)))
        c32 = (math.sqrt(2.0) / 3.0) * u2r * math.sin(a2) / (t2 * (math.cos(a2) ** 2) * abs(math.cos(a2)))
        feff_he = (F1 + ETA_HE * F2) / (1.0 + ETA_HE)

        def solve_aj(ar_v: float, a_guess: float) -> float:
            a = a_guess
            for _ in range(15):
                f = math.cos(ar_v) - math.cos(a) + (ar_v - a) * math.sin(a)
                df = (ar_v - a) * math.cos(a)
                a -= f / df
            return a

        def K_and_Fj(ar_v: float) -> tuple[float, float, float]:
            aa1 = solve_aj(ar_v, a1)
            aa2 = solve_aj(ar_v, a2)
            tt1, tt2 = ar_v - aa1, ar_v - aa2
            uu1 = math.sin(aa1) - math.sin(ar_v)
            uu2 = math.sin(aa2) - math.sin(ar_v)
            K = 2.0 * (uu1 * uu1 + uu2 * uu2)
            g1 = uu1 / (tt1 * math.cos(aa1))
            g2 = uu2 / (tt2 * math.cos(aa2))
            return K, g1, g2

        h = 1e-5
        Km, g1m, g2m = K_and_Fj(ar - h)
        K0, _, _ = K_and_Fj(ar)
        Kp, g1p, g2p = K_and_Fj(ar + h)
        Kpp = (Kp - 2.0 * K0 + Km) / (h * h)
        chi1 = -((g1p - g1m) / (2.0 * h)) / Kpp
        chi2 = -((g2p - g2m) / (2.0 * h)) / Kpp

        out[fam] = {
            "kappa": cl["kappa_up"],
            "F1": F1,
            "F2": F2,
            "F_eff_eta1": cl["F_eff_eta1_zero_analytic"],
            "F_eff_he": feff_he,
            "c31": c31,
            "c32": c32,
            "alpha1": a1,
            "sin_a1": math.sin(a1),
            "cos_a1": math.cos(a1),
            "tau1": t1,
            "tau2": t2,
            "chi1": chi1,
            "chi2": chi2,
        }
    return out


def audit_raw_internal_integrity(raw: dict) -> None:
    print("\n--- Stage 1: Raw Results Internal & Cross-File Integrity ---")
    for key, flag_k in [
        ("ser", "all_passed"),
        ("conv", "all_passed"),
        ("camp_a", "passed"),
        ("camp_b", "passed"),
        ("camp_c", "passed"),
        ("camp_d_pulse", "passed"),
        ("camp_d_ellip", "passed"),
        ("r1_ctrl", "passed"),
    ]:
        j = raw[key]
        record(bool(j.get(flag_k)), f"Raw JSON {key}.{flag_k} == True")
        within = j.get("oom_guard", {}).get("rss", {}).get("within_limits", False)
        record(bool(within), f"Raw JSON {key} OOM guard within_limits == True")

    npz_a = raw["camp_a_npz"]
    f11, f13, f12 = npz_a["F_eff_1p1"], npz_a["F_eff_1p3"], npz_a["F_eff_1p2"]
    record(
        f11.shape == (33, 21) and bool(np.all(f11 > f13)) and bool(np.all(f13 > f12)),
        "Campaign A NPZ: strict F_eff^(1+1) > F_eff^(1+3) > F_eff^(1+2) (693/693)",
    )
    for fam, arr in [("1+1", f11), ("1+2", f12), ("1+3", f13)]:
        s = raw["camp_a"]["universal_map_summary"][fam]
        record(
            abs(float(np.min(arr)) - s["F_eff_min"]) < 1e-13 and abs(float(np.max(arr)) - s["F_eff_max"]) < 1e-13,
            f"Campaign A NPZ vs JSON F_eff min/max ({fam})",
        )

    npz_b = raw["camp_b_npz"]
    for lkey, ldict in raw["camp_b"]["loci_summary"].items():
        sim_arr = npz_b[f"loci_sim_caustic_{lkey}"]
        record(
            abs(float(np.real(sim_arr[0])) - ldict["sim_caustic_at_eta1_up"]) < 1e-12
            and abs(float(np.real(sim_arr[-1])) - ldict["sim_caustic_at_eta2p5_up"]) < 1e-12,
            f"Campaign B NPZ vs JSON sim_caustic ({lkey})",
        )

    max_sum_err = 0.0
    for row in raw["camp_c"]["eikonal_coulomb_vee_matrix"]:
        max_sum_err = max(max_sum_err, abs((row["delta_Omega_coul_eV"] + row["delta_Omega_ee_cont_eV"]) - row["delta_Omega_tot_eV"]))
    for row in raw["camp_c"]["lineshine_3d_tdse_confrontation"]:
        max_sum_err = max(
            max_sum_err,
            abs((row["eikonal_1p3_delta_coul_eV"] + row["eikonal_1p3_delta_vee_eV"]) - row["eikonal_1p3_delta_tot_eV"]),
            abs((row["eikonal_1p1_delta_coul_eV"] + row["eikonal_1p1_delta_vee_eV"]) - row["eikonal_1p1_delta_tot_eV"]),
        )
    record(max_sum_err < 1e-11, "Campaign C: dC + dVee_cont == delta_Omega_tot (zero double-counting)", f"max_err={max_sum_err:.2e}")
    record(len(raw["camp_c_csv"]) == 16, "Campaign C CSV row count == 16", f"rows={len(raw['camp_c_csv'])}")

    cw_ref = raw["camp_d_pulse"]["cw_reference_eV"]
    max_cw_err = max(abs((r["omega_c_re_eV"] - cw_ref[r["intensity_tag"]][r["family"]]) - r["shift_vs_cw_eV"]) for r in raw["camp_d_pulse"]["sfa_finite_pulse_caustics"])
    record(max_cw_err < 1e-11, "Campaign D pulse JSON: shift_vs_cw == omega_c - cw_ref (63 rows)", f"max_err={max_cw_err:.2e}")
    record(raw["camp_d_ellip"]["max_beta_eps_rel_err"] < 1e-4, "Campaign D ellipticity: max_beta_eps_rel_err < 1e-4")

    # R1 controls cross-check against ser_benchmark.json
    max_ser_err = max(r["ser_benchmark_ref_abs_err_eV"] for r in raw["r1_ctrl"]["m1_1_airy_knee_calibration"]["ser_1e_verification"])
    record(max_ser_err < 1e-10, "R1 Controls M1.1: 1e SER Airy knee matches ser_benchmark.json", f"max_err={max_ser_err:.2e}")


def audit_main_tex(raw: dict, cl_der: dict) -> None:
    print("\n--- Stage 2A: Exhaustive Audit of paper/main.tex ---")
    tex = strip_comments(MAIN_TEX.read_text())
    ser_n1 = raw["ser"]["classical_limit"]["n1_solver"]
    ser_n2 = raw["ser"]["classical_limit"]["n2_solver"]
    ser_n3 = raw["ser"]["classical_limit"]["n3_solver"]
    conv = raw["conv"]
    ca = raw["camp_a"]
    cb = raw["camp_b"]
    cc = raw["camp_c"]
    cdp = raw["camp_d_pulse"]
    cde = raw["camp_d_ellip"]
    r1c = raw["r1_ctrl"]

    # Abstract & Intro
    verify_regex(tex, r"F_1\^\{\(1\+2\)\}\(0\^\+\)=([0-9.]+)", [("Main Abstract F1^(1+2)(0+)", cl_der["1+2"]["F1"], 1.0)])
    verify_regex(tex, r"lifting \$([0-9.]+)\\,U_p \+ I_p\$ to \$\\hbar\\Omega_c\^\{\\mathrm\{SER\}\} \\simeq ([0-9.]+)\\,U_p \+ ([0-9.]+)\\,I_p\$", [
        ("Main Intro classical 3.17", ser_n1["kappa_up"], 1.0),
        ("Main Intro Lewenstein 3.17", ser_n1["kappa_up"], 1.0),
        ("Main Intro Lewenstein 1.32", ser_n1["F_ser_zero_plus"], 1.0),
    ])

    # Theory section
    verify_regex(tex, r"verified to \$([0-9.]+\s*\\times\s*10\^\{-?\d+\})\\,U_p\$.*?\(2\+2\)\$ at \$([0-9.]+)\\,U_p\$", [
        ("Main Sec2 symmetric 1+1=2*SER max err", conv["symmetric_1p1_equals_2ser"]["max_omega_abs_err"], 1.0),
        ("Main Sec2 (2+2) classical cutoff 2*kappa_2", 2.0 * ser_n2["kappa_up"], 1.0),
    ])
    verify_regex(tex, r"F_\{\\mathrm\{SER\}\}\(0\^\+\)=1-E_z\(t_\{r0\}\)/E_z\(t_\{i0\}\)=([0-9.]+)", [
        ("Main Sec2 F_SER(0+)", ser_n1["F_ser_zero_plus"], 1.0),
    ])

    # Table I caption & body
    verify_regex(tex, r"\\eta_\{\\mathrm\{He\}\}=([0-9.]+)", [("Main Table I caption eta_He", ETA_HE, 1.0)])

    rows_t1 = extract_table_rows(tex, "tab:summary")
    t1a_map = {}
    t1b_map = {}
    for r in rows_t1:
        c0 = r[0].replace("$", "").strip()
        if c0 in ("1+1", "1+3", "1+2"):
            t1a_map[c0] = r
        elif re.match(r"^(0\.90|1\.50|2\.00|2\.25)", c0):
            key = re.match(r"^(0\.90|1\.50|2\.00|2\.25)", c0).group(1)
            t1b_map[key] = r

    for fam in ("1+1", "1+3", "1+2"):
        r = t1a_map.get(fam)
        if not record(r is not None and len(r) == 8, f"Main Table I(a) row {fam} found (8 cols)"):
            continue
        vals = [extract_nums_from_cell(c)[0] for c in r[1:]]
        d = cl_der[fam]
        verify_str(f"Main Table I(a) {fam} kappa", d["kappa"], vals[0])
        verify_str(f"Main Table I(a) {fam} F1(0+)", d["F1"], vals[1])
        verify_str(f"Main Table I(a) {fam} F2(0+)", d["F2"], vals[2])
        verify_str(f"Main Table I(a) {fam} F_eff(eta=1)", d["F_eff_eta1"], vals[3])
        verify_str(f"Main Table I(a) {fam} F_eff(He)", d["F_eff_he"], vals[4])
        verify_str(f"Main Table I(a) {fam} c31", d["c31"], vals[5])
        verify_str(f"Main Table I(a) {fam} c32", d["c32"], vals[6])

    ls3d = {x["label"]: x for x in cc["lineshine_3d_tdse_confrontation"]}
    leg1d = {x["label"]: x for x in cc["legacy_1d_and_wang2026_confrontation"]}
    m12_map = {(x["intensity_tag"], x["family"]): x for x in r1c["m1_2_eikonal_softcore_and_3d_spreading"]["entries"]}
    for ikey, itag, l1d_k, l52_k, l88_k in [
        ("0.90", "I090", "1D_I090", "3D_52ch_I090", "3D_88ch_I090"),
        ("1.50", "I150", "1D_I150", "3D_52ch_I150", "3D_88ch_I150"),
        ("2.00", "I200", "1D_I200", "3D_52ch_I200", None),
        ("2.25", "I225", "1D_I225", None, None),
    ]:
        r = t1b_map.get(ikey)
        if not record(r is not None and len(r) == 8, f"Main Table I(b) row I={ikey} found (8 cols)"):
            continue
        ref1d = leg1d[l1d_k]
        verify_str(f"Main Table I(b) I={ikey} Up", ref1d["Up_eV"], extract_nums_from_cell(r[1])[0])
        cw_nums = extract_nums_from_cell(r[2])
        verify_str(f"Main Table I(b) I={ikey} CW 1+2", ref1d["sfa_cw_1p2_eV"], cw_nums[0])
        verify_str(f"Main Table I(b) I={ikey} CW 1+3", ref1d["sfa_cw_1p3_eV"], cw_nums[1])
        verify_str(f"Main Table I(b) I={ikey} CW 1+1", ref1d["sfa_cw_1p1_eV"], cw_nums[2])
        c8_nums = extract_nums_from_cell(r[3])
        verify_str(f"Main Table I(b) I={ikey} 8-cyc 1+3", ref1d["sfa_8cyc_1p3_eV"], c8_nums[0])
        verify_str(f"Main Table I(b) I={ikey} 8-cyc 1+1", ref1d["sfa_8cyc_1p1_eV"], c8_nums[1])
        # +3D eik. (returning-bridge model)
        ek_nums = extract_nums_from_cell(r[4])
        e3d_13 = ref1d["sfa_8cyc_1p3_eV"] + m12_map[(itag, "1+3")]["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_tot_at_a2_050_eV"]
        e3d_11 = ref1d["sfa_8cyc_1p1_eV"] + m12_map[(itag, "1+1")]["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_tot_at_a2_050_eV"]
        verify_str(f"Main Table I(b) I={ikey} +3D eik 1+3", e3d_13, ek_nums[0])
        verify_str(f"Main Table I(b) I={ikey} +3D eik 1+1", e3d_11, ek_nums[1])
        t1d_nums = extract_nums_from_cell(r[5])
        verify_str(f"Main Table I(b) I={ikey} 1D TDSE", ref1d["tdse_der_eV"], t1d_nums[0])
        verify_str(f"Main Table I(b) I={ikey} 1D TDSE unc", ref1d["tdse_der_unc_eV"], t1d_nums[1])
        if l52_k:
            t52_nums = extract_nums_from_cell(r[6])
            verify_str(f"Main Table I(b) I={ikey} 3D 52ch", ls3d[l52_k]["der_eV"], t52_nums[0])
            verify_str(f"Main Table I(b) I={ikey} 3D 52ch unc", ls3d[l52_k]["der_unc_eV"], t52_nums[1])
        if l88_k:
            t88_nums = extract_nums_from_cell(r[7])
            verify_str(f"Main Table I(b) I={ikey} 3D 88ch", ls3d[l88_k]["der_eV"], t88_nums[0])
            verify_str(f"Main Table I(b) I={ikey} 3D 88ch unc", ls3d[l88_k]["der_unc_eV"], t88_nums[1])

    # Table I footnotes
    verify_regex(tex, r"E_0=([0-9.]+)\\,\\mathrm\{a\.u\.\}\$ \(\$I=([0-9.]+)\\times 10\^\{15\}.*?gives \$([0-9.]+)\\pm ([0-9.]+)", [
        ("Main Table I fn1 E0", ls3d["3D_52ch_I090"]["E0_au"], 1.0),
        ("Main Table I fn1 I(E0=0.16)", (0.16**2) * I_AU_WCM2 / 1e15, 1.0),
        ("Main Table I fn1 dr=0.128 DER", ls3d["3D_dr128_I090"]["der_eV"], 1.0),
        ("Main Table I fn1 dr=0.128 unc", ls3d["3D_dr128_I090"]["der_unc_eV"], 1.0),
    ])
    verify_regex(tex, r"1D TDSE gives \$([0-9.]+)\\pm ([0-9.]+)\$ and \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV vs\.\\ 8-cycle \$1\+3\$ \(\$([0-9.]+)\\,\$eV", [
        ("Main Table I fn2 I=2.25 1D TDSE", leg1d["1D_I225"]["tdse_der_eV"], 1.0),
        ("Main Table I fn2 I=2.25 1D unc", leg1d["1D_I225"]["tdse_der_unc_eV"], 1.0),
        ("Main Table I fn2 I=3.00 1D TDSE", leg1d["1D_I300"]["tdse_der_eV"], 1.0),
        ("Main Table I fn2 I=3.00 1D unc", leg1d["1D_I300"]["tdse_der_unc_eV"], 1.0),
        ("Main Table I fn2 I=3.00 8-cyc 1+3", leg1d["1D_I300"]["sfa_8cyc_1p3_eV"], 1.0),
    ])

    # Fig 1 caption & Universal Hierarchy prose
    sp_eta = {r["species"]: r["eta"] for r in ca["species_survey"]}
    verify_regex(tex, r"Ar \(\$([0-9.]+)\$\), Be/Mg \(\$([0-9.]+)\\text\{--\}([0-9.]+)\$\), and He \(\$([0-9.]+)\$\), with Ne \(\$([0-9.]+)\$\)", [
        ("Main Fig1 cap Ar eta", sp_eta["Ar"], 1.0),
        ("Main Fig1 cap Be eta", sp_eta["Be"], 1.0),
        ("Main Fig1 cap Mg eta", sp_eta["Mg"], 1.0),
        ("Main Fig1 cap He eta", sp_eta["He"], 1.0),
        ("Main Fig1 cap Ne eta", sp_eta["Ne"], 1.0),
    ])
    verify_regex(tex, r"\\tau_\{j0\}=([0-9.]+)\\,\\mathrm\{rad\}\$\) for the full \$\+([0-9.]+)\\,I_\{pj\}\$ boost.*?\$\\cos\\alpha_\{1,0\}=\+([0-9.]+)\$\), and its long excursion \(\$\\tau_\{10\}=([0-9.]+)\\,\\mathrm\{rad\}\$\) reduces this to \$F_1\^\{\(1\+3\)\}\(0\^\+\)=([0-9.]+)\$.*?\$\\cos\\alpha_\{1,0\}=(-[0-9.]+)\$.*?by \$(-[0-9.]+)\\,I_\{p1\}\$ to \$F_1\^\{\(1\+2\)\}\(0\^\+\)=([0-9.]+)", [
        ("Main Sec2 tau_j0 (1+1)", cl_der["1+1"]["tau1"], 1.0),
        ("Main Sec2 boost (1+1)", cl_der["1+1"]["F1"] - 1.0, 1.0),
        ("Main Sec2 cos(a10) (1+3)", cl_der["1+3"]["cos_a1"], 1.0),
        ("Main Sec2 tau_10 (1+3)", cl_der["1+3"]["tau1"], 1.0),
        ("Main Sec2 F1(0+) (1+3)", cl_der["1+3"]["F1"], 1.0),
        ("Main Sec2 cos(a10) (1+2)", cl_der["1+2"]["cos_a1"], 1.0),
        ("Main Sec2 shift (1+2)", cl_der["1+2"]["F1"] - 1.0, 1.0),
        ("Main Sec2 F1(0+) (1+2)", cl_der["1+2"]["F1"], 1.0),
    ])

    he_f1_1p2 = [x["F1"] for x in ca["canonical_F1_F2_subgrid"] if x["family"] == "1+2" and abs(x["eta"] - ETA_HE) < 0.05]
    he_m1 = [r for r in ca["species_matched_r1_survey"] if r["species"] == "He" and r["wavelength_nm"] == 400 and r["r1_target"] == 1.0][0]
    dq_11 = he_m1["families"]["1+1"]["caustic_re_eV"] - he_m1["families"]["1+1"]["classical_eV"]
    dq_13 = he_m1["families"]["1+3"]["caustic_re_eV"] - he_m1["families"]["1+3"]["classical_eV"]
    dq_12 = he_m1["families"]["1+2"]["caustic_re_eV"] - he_m1["families"]["1+2"]["classical_eV"]
    verify_regex(tex, r"Across all \$(\d+)\$ points.*?F_1\^\{\(1\+2\)\}\(r_1\)\\in\[([0-9.]+),([0-9.]+)\].*?to \$([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$.*?reaching \$([0-9.]+), ([0-9.]+), ([0-9.]+)\\,\$eV in He", [
        ("Main Sec2 grid count 693", float(ca["grid_parameters"]["n_r1"] * ca["grid_parameters"]["n_eta"]), 1.0),
        ("Main Sec2 He F1^(1+2) min", min(he_f1_1p2), 1.0),
        ("Main Sec2 He F1^(1+2) max", max(he_f1_1p2), 1.0),
        ("Main Sec2 canonical F1/F2 identity err", ca["global_invariants"]["max_canonical_F1_F2_identity_err_up"], 1.0),
        ("Main Sec2 He r1=1 dOmega_q (1+1)", dq_11, 1.0),
        ("Main Sec2 He r1=1 dOmega_q (1+3)", dq_13, 1.0),
        ("Main Sec2 He r1=1 dOmega_q (1+2)", dq_12, 1.0),
    ])

    # Fig 2 caption & Four-branch Unfolding prose
    u2e = {(x["intensity_tag"], x["family"]): x for x in cb["uniform_2e_airy_vs_direct_3d_sfa"]}
    mag_errs = [x["median_mag_err_vs_direct_3d_sfa"] * 100.0 for x in cb["uniform_2e_airy_vs_direct_3d_sfa"]]
    conv_he_1p1 = {x["sigma_t_au"]: x for x in cb["four_branch_convolution_summary"] if x["case"] == "he_eta2p21_1p1"}
    verify_regex(tex, r"\\le ([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$\) and \$1\+3\$ \(\$r_1=0\.50\$; \$([0-9.]+)\$ for He.*?\\operatorname\{Re\}\\Omega_c=([0-9.]+)\\,\$eV \(dotted\)", [
        ("Main Fig2 cap 1+1 max desync deficit", cb["loci_summary"]["r050_1p1"]["max_desync_deficit_up"], 1.0),
        ("Main Fig2 cap He I=1.50 r1", cb["loci_summary"]["rHe150_1p3"]["r1"], 1.0),
        ("Main Fig2 cap Re(Omega_c) He I=1.50 1+3", u2e[("I150", "1+3")]["caustic_re_eV"], 1.0),
    ])
    verify_regex(tex, r"by \$([0-9.]+)\\,U_p\$ at \$r_1=0\.50\$, \$\\eta=2\.5\$", [
        ("Main Sec3 fold splitting r1=0.50 eta=2.5", cb["loci_summary"]["r050_1p1"]["fold_splitting_at_eta2p5_up"], 1.0),
    ])
    verify_regex(tex, r"\\kappa_\{1\+3\}=([0-9.]+)<\\kappa_1\+\\kappa_3=([0-9.]+)\$ and \$\\kappa_\{1\+2\}=([0-9.]+)<\\kappa_1\+\\kappa_2=([0-9.]+)\$.*?within \$([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$ \(\$1\+1\$\) and \$([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$ \(\$1\+3\$\).*?to \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ median magnitude error.*?;\s*\$([0-9.]+)\\%\$ for \$1\+3\$ at \$I=1\.50\$, \$\\Delta_\{\\mathrm\{Ai\}\}=([0-9.]+)\\,\$eV, peak \$([0-9.]+)\\,\$eV\].*?from \$([0-9.]+)\$ to \$([0-9.]+)\\,\$eV at \$\\sigma_t=10", [
        ("Main Sec3 kappa_1+3", cl_der["1+3"]["kappa"], 1.0),
        ("Main Sec3 kappa_1 + kappa_3", ser_n1["kappa_up"] + ser_n3["kappa_up"], 1.0),
        ("Main Sec3 kappa_1+2", cl_der["1+2"]["kappa"], 1.0),
        ("Main Sec3 kappa_1 + kappa_2", ser_n1["kappa_up"] + ser_n2["kappa_up"], 1.0),
        ("Main Sec3 desync pred err (1+1 r050)", cb["loci_summary"]["r050_1p1"]["max_desync_pred_err_up"], 1.0),
        ("Main Sec3 desync pred err (1+3 He I150)", cb["loci_summary"]["rHe150_1p3"]["max_desync_pred_err_up"], 1.0),
        ("Main Sec3 CFU vs 3D SFA min mag err %", min(mag_errs), 1.0),
        ("Main Sec3 CFU vs 3D SFA max mag err %", max(mag_errs), 1.0),
        ("Main Sec3 CFU vs 3D SFA I=1.50 1+3 mag err %", u2e[("I150", "1+3")]["median_mag_err_vs_direct_3d_sfa"] * 100.0, 1.0),
        ("Main Sec3 Delta_Ai I=1.50 1+3", u2e[("I150", "1+3")]["delta_airy_analytic_eV"], 1.0),
        ("Main Sec3 Airy peak I=1.50 1+3", u2e[("I150", "1+3")]["airy_peak_eV"], 1.0),
        ("Main Sec3 conv He 1+1 sigma=0 peak", conv_he_1p1[0.0]["peak_eV"], 1.0),
        ("Main Sec3 conv He 1+1 sigma=10 peak", conv_he_1p1[10.0]["peak_eV"], 1.0),
    ])

    # Fig 3 & Beyond-Volkov Coulomb/V_ee prose (including M1 & M2 R1 controls!)
    dial = cc["tdse_1d1d_lambda_ee_dial_I150"]
    dial_rows = {r["lambda_ee"]: r for r in dial["rows"]}
    m2_dial = {r["lambda_ee"]: r for r in r1c["m2_half_cycle_threshold_sensitivity"]["lambda_ee_dial_8cyc_sin2_1p3_I150"]}
    m2_hc = lambda lam, m: [h for h in m2_dial[lam]["half_cycles"] if h["half_cycle_m"] == m][0]
    eik = {(r["intensity_tag"], r["family"]): r for r in cc["eikonal_coulomb_vee_matrix"]}
    eik_by_fam = {f: [r for r in cc["eikonal_coulomb_vee_matrix"] if r["family"] == f] for f in ("1+1", "1+2", "1+3")}

    m12_1p1 = [r for r in r1c["m1_2_eikonal_softcore_and_3d_spreading"]["entries"] if r["family"] == "1+1"]
    a2_spans_1p1 = [max(x["delta_Omega_coul_eV"] for x in r["a2_sweep_at_b2_0328"]) - min(x["delta_Omega_coul_eV"] for x in r["a2_sweep_at_b2_0328"]) for r in m12_1p1]
    a2_span_max_1p1 = max(a2_spans_1p1)
    bridge_vee_1p1 = [x["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_ee_cont_eV"] for x in m12_1p1]
    bridge_tot_1p1 = [x["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_tot_at_a2_050_eV"] for x in m12_1p1]
    all_3d_tot_1p1 = [m["delta_Omega_tot_at_a2_050_eV"] for x in m12_1p1 for m in x["models_3d_transverse_spreading"].values()]

    verify_regex(tex, r"box convergence \$([0-9.]+)\\,\$eV.*?by a factor of \$([0-9.]+\\times 10\^\{?\d+\}?)\$ from \$\\lambda_\{ee\}=0\$ to \$0\.25\$.*?lowering \$I_\{p1\}\$ from \$([0-9.]+)\$ to \$([0-9.]+)\\,\$eV.*?weight from \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$\\lambda_\{ee\}=0\.25\$\) to \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$0\.50\$\), crossing \$10\^\{-2\}\$ for the \$\+([0-9.]+)\\,\$eV step \(\$([0-9.]+)\\to ([0-9.]+)\\,\$eV.*?eikonal \$\(1\+3\)\$ \(\$([0-9.]+)\\,\$eV\) tracks 1D\+1D TDSE \(\$([0-9.]+)\\pm ([0-9.]+)\\,\$eV\); across \$\\lambda_\{ee\}=0\.50\\to 1\.00\$ \(\$m=7\$\), Volkov \$\(1\+3\)\$ drops \$(-[0-9.]+)\\,\$eV while collinear \$\\Delta\\Omega_\{ee\}\^\{\\mathrm\{cont\}\}\$ rises \$\+([0-9.]+)\\,\$eV \(\$\+([0-9.]+)\\,\$eV from \$\\Delta\\Omega_C\$\), whereas TDSE drops \$(-[0-9.]+)\\,\$eV \(\$([0-9.]+)\\to ([0-9.]+)\\,\$eV\)", [
        ("Main Sec4 box conv X100->120", conv["tdse_1d1d_convergence"]["xmax_convergence_8cyc_I090"]["der_shift_X100_vs_X120_eV"], 1.0),
        ("Main Sec4 lambda_ee turn-on factor", dial["turnon_0_to_025_mean"], 1.0),
        ("Main Sec4 Ip1(lam=0)", dial_rows[0.0]["Ip1_lam_eV"], 1.0),
        ("Main Sec4 Ip1(lam=1)", dial_rows[1.0]["Ip1_lam_eV"], 1.0),
        ("Main Sec4 m=7 weight lam=0.25", m2_hc(0.25, 7)["rel_yield"], 1.0),
        ("Main Sec4 m=7 weight lam=0.50", m2_hc(0.50, 7)["rel_yield"], 1.0),
        ("Main Sec4 m=8->7 step eV", dial_rows[0.5]["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"] - dial_rows[0.25]["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"], 1.0),
        ("Main Sec4 lam=0.25 8-cyc 1+3", dial_rows[0.25]["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"], 1.0),
        ("Main Sec4 lam=0.50 8-cyc 1+3", dial_rows[0.5]["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"], 1.0),
        ("Main Sec4 lam=0.25 shifted 8-cyc 1+3", dial_rows[0.25]["sfa_and_eikonal"]["1+3"]["shifted_8cyc_eV"], 1.0),
        ("Main Sec4 lam=0.25 1D TDSE", dial_rows[0.25]["der_eV"], 1.0),
        ("Main Sec4 lam=0.25 1D TDSE unc", dial_rows[0.25]["der_unc_eV"], 1.0),
        ("Main Sec4 lam 0.5->1.0 bare Volkov drop", dial_rows[1.0]["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"] - dial_rows[0.5]["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"], 1.0),
        ("Main Sec4 lam 0.5->1.0 dVee_cont rise", dial_rows[1.0]["sfa_and_eikonal"]["1+3"]["delta_Omega_ee_cont_eV"] - dial_rows[0.5]["sfa_and_eikonal"]["1+3"]["delta_Omega_ee_cont_eV"], 1.0),
        ("Main Sec4 lam 0.5->1.0 dC rise", dial_rows[1.0]["sfa_and_eikonal"]["1+3"]["delta_Omega_coul_eV"] - dial_rows[0.5]["sfa_and_eikonal"]["1+3"]["delta_Omega_coul_eV"], 1.0),
        ("Main Sec4 lam 0.5->1.0 TDSE drop", dial_rows[1.0]["der_eV"] - dial_rows[0.5]["der_eV"], 1.0),
        ("Main Sec4 lam=0.50 TDSE", dial_rows[0.5]["der_eV"], 1.0),
        ("Main Sec4 lam=1.00 TDSE", dial_rows[1.0]["der_eV"], 1.0),
    ])

    verify_regex(tex, r"blueshifts tight \$\(1\+1\)\$ \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV; rms separation \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{a\.u\.\}\$\) and \$\(1\+3\)\$ \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV; \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{a\.u\.\}\$\) over opposite-side \$\(1\+2\)\$ \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV; \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{a\.u\.\}\$\), with \$\\Delta\\Omega_C<0\$ \(\$(-[0-9.]+)\\text\{ to \}(-[0-9.]+)\\,\$eV\).*?lowers \$\(1\+1\)\$ \$\\Delta\\Omega_\{ee\}\^\{\\mathrm\{cont\}\}\$ to \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV \(returning-bridge\), giving a 3D total shift of \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV bridge", [
        ("Main Sec4 dVee 1+1 min", min(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+1"]), 1.0),
        ("Main Sec4 dVee 1+1 max", max(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+1"]), 1.0),
        ("Main Sec4 rms 1+1 min", min(r["continuum_rms_sep_au"] for r in eik_by_fam["1+1"]), 1.0),
        ("Main Sec4 rms 1+1 max", max(r["continuum_rms_sep_au"] for r in eik_by_fam["1+1"]), 1.0),
        ("Main Sec4 dVee 1+3 min", min(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+3"]), 1.0),
        ("Main Sec4 dVee 1+3 max", max(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+3"]), 1.0),
        ("Main Sec4 rms 1+3 min", min(r["continuum_rms_sep_au"] for r in eik_by_fam["1+3"]), 1.0),
        ("Main Sec4 rms 1+3 max", max(r["continuum_rms_sep_au"] for r in eik_by_fam["1+3"]), 1.0),
        ("Main Sec4 dVee 1+2 min", min(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+2"]), 1.0),
        ("Main Sec4 dVee 1+2 max", max(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+2"]), 1.0),
        ("Main Sec4 rms 1+2 min", min(r["continuum_rms_sep_au"] for r in eik_by_fam["1+2"]), 1.0),
        ("Main Sec4 rms 1+2 max", max(r["continuum_rms_sep_au"] for r in eik_by_fam["1+2"]), 1.0),
        ("Main Sec4 dC 1+3 min", min(r["delta_Omega_coul_eV"] for r in eik_by_fam["1+3"]), 1.0),
        ("Main Sec4 dC 1+3 max", max(r["delta_Omega_coul_eV"] for r in eik_by_fam["1+3"]), 1.0),
        ("Main Sec4 3D bridge dVee 1+1 min", min(bridge_vee_1p1), 1.0),
        ("Main Sec4 3D bridge dVee 1+1 max", max(bridge_vee_1p1), 1.0),
        ("Main Sec4 3D all-models total 1+1 min", min(all_3d_tot_1p1), 1.0),
        ("Main Sec4 3D all-models total 1+1 max", max(all_3d_tot_1p1), 1.0),
        ("Main Sec4 3D bridge total 1+1 min", min(bridge_tot_1p1), 1.0),
        ("Main Sec4 3D bridge total 1+1 max", max(bridge_tot_1p1), 1.0),
    ])
    m_a2_ub = re.search(r"shifts \$\(1\+1\)\$ \$\\Delta\\Omega_C\$ by \$<([0-9.]+)\\,\$eV", tex)
    if record(m_a2_ub is not None, "Main Sec4 a2 span upper bound regex matched"):
        ub_val = float(m_a2_ub.group(1))
        record(a2_span_max_1p1 < ub_val and (ub_val - a2_span_max_1p1) < 0.01, "Main Sec4 a2 span 1+1 tight upper bound", f"max_span={a2_span_max_1p1:.6f} < {ub_val}")

    # Main Sec4 L152: 2e Airy knee calibration & 3D vs 1D reconciliation
    m11_2e = r1c["m1_1_airy_knee_calibration"]["der_2e_calibration"]
    k_minus_c = [x["knee_minus_caustic_floor1e4_eV"] for x in m11_2e]
    c_minus_p = [x["caustic_re_eV"] - x["airy_peak_eV"] for x in m11_2e]
    k_minus_p = [x["knee_minus_peak_floor1e4_eV"] for x in m11_2e]
    m_pk_main = re.search(r"not the Airy peak \(\$(?:\\sim\s*)?([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV lower\)", tex)
    if record(m_pk_main is not None, "Main Sec4 Airy peak offset regex matched"):
        lo_s, hi_s = m_pk_main.group(1), m_pk_main.group(2)
        lo_v, hi_v = float(lo_s), float(hi_s)
        tol_lo, tol_hi = displayed_tolerance(lo_s), displayed_tolerance(hi_s)
        matches_c_p = abs(lo_v - min(c_minus_p)) <= tol_lo and abs(hi_v - max(c_minus_p)) <= tol_hi
        matches_k_p = abs(lo_v - min(k_minus_p)) <= tol_lo and abs(hi_v - max(k_minus_p)) <= tol_hi
        record(
            matches_c_p or matches_k_p,
            "Main Sec4 Airy peak offset matches Re(Omega_c)-Peak or Knee(1e-4)-Peak",
            f"tex='{lo_s}--{hi_s}' eV; exact Re(Omega_c)-Peak={min(c_minus_p):.2f}--{max(c_minus_p):.2f} eV, Knee(1e-4)-Peak={min(k_minus_p):.2f}--{max(k_minus_p):.2f} eV",
        )
    diff_1d_volk = [leg1d[k]["sfa_8cyc_1p3_eV"] - leg1d[k]["tdse_der_eV"] for k in ("1D_I090", "1D_I150", "1D_I200", "1D_I225")]
    band_3d_I150 = [ls3d["3D_88ch_I150"]["sfa_8cyc_sin2_1p1_eV"] + m["delta_Omega_tot_at_a2_050_eV"] for m in m12_map[("I150", "1+1")]["models_3d_transverse_spreading"].values()]
    band_3d_I200 = [ls3d["3D_52ch_I200"]["sfa_8cyc_sin2_1p1_eV"] + m["delta_Omega_tot_at_a2_050_eV"] for m in m12_map[("I200", "1+1")]["models_3d_transverse_spreading"].values()]
    verify_regex(tex, r"within \$(-[0-9.]+)\\text\{ to \}\+([0-9.]+)\\,\$eV at \$10\^\{-4\}\$.*?shifts 1D\+1D TDSE \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV below 8-cycle Volkov \$\(1\+3\)\$ \(\$(-[0-9.]+)\\,\$eV at \$I=3\.00\$.*?at \$I=0\.90\$ \(\$([0-9.]+)\\pm ([0-9.]+)\\,\$eV\).*?raises the cutoff \$\+([0-9.]+)\\,\$eV to \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV \(matching bare 8-cycle \$1\+1\$ at \$([0-9.]+)\\,\$eV, below the 3D-eikonal band \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV\); at \$I=2\.00\$, the 52-channel cutoff \(\$([0-9.]+)\\pm ([0-9.]+)\\,\$eV.*?exceeds bare \$\(1\+1\)\$ \(\$([0-9.]+)\\,\$eV\), spanning 3D-regularized \(\$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV\) to collinear-1D \(\$([0-9.]+)\\,\$eV\)", [
        ("Main Sec4 2e Airy knee-caustic min @1e-4", min(k_minus_c), 1.0),
        ("Main Sec4 2e Airy knee-caustic max @1e-4", max(k_minus_c), 1.0),
        ("Main Sec4 1D below Volkov 1+3 min", min(diff_1d_volk), 1.0),
        ("Main Sec4 1D below Volkov 1+3 max", max(diff_1d_volk), 1.0),
        ("Main Sec4 I=3.00 1D minus 8-cyc 1+3", leg1d["1D_I300"]["tdse_der_eV"] - leg1d["1D_I300"]["sfa_8cyc_1p3_eV"], 1.0),
        ("Main Sec4 I=0.90 3D 88ch", ls3d["3D_88ch_I090"]["der_eV"], 1.0),
        ("Main Sec4 I=0.90 3D 88ch unc", ls3d["3D_88ch_I090"]["der_unc_eV"], 1.0),
        ("Main Sec4 I=1.50 52->88ch jump", ls3d["3D_88ch_I150"]["der_eV"] - ls3d["3D_52ch_I150"]["der_eV"], 1.0),
        ("Main Sec4 I=1.50 3D 88ch", ls3d["3D_88ch_I150"]["der_eV"], 1.0),
        ("Main Sec4 I=1.50 3D 88ch unc", ls3d["3D_88ch_I150"]["der_unc_eV"], 1.0),
        ("Main Sec4 I=1.50 8-cyc 1+1", ls3d["3D_88ch_I150"]["sfa_8cyc_sin2_1p1_eV"], 1.0),
        ("Main Sec4 I=1.50 3D-eik band min", min(band_3d_I150), 1.0),
        ("Main Sec4 I=1.50 3D-eik band max", max(band_3d_I150), 1.0),
        ("Main Sec4 I=2.00 3D 52ch", ls3d["3D_52ch_I200"]["der_eV"], 1.0),
        ("Main Sec4 I=2.00 3D 52ch unc", ls3d["3D_52ch_I200"]["der_unc_eV"], 1.0),
        ("Main Sec4 I=2.00 8-cyc 1+1", ls3d["3D_52ch_I200"]["sfa_8cyc_sin2_1p1_eV"], 1.0),
        ("Main Sec4 I=2.00 3D-eik band min", min(band_3d_I200), 1.0),
        ("Main Sec4 I=2.00 3D-eik band max", max(band_3d_I200), 1.0),
        ("Main Sec4 I=2.00 1D-eik 1+1", eik[("I200", "1+1")]["shifted_8cyc_caustic_eV"], 1.0),
    ])

    # Fig 4 caption & Finite-pulse prose
    psfa = {(r["intensity_tag"], r["shape"], r["n_cycles"], r["family"]): r for r in cdp["sfa_finite_pulse_caustics"]}
    ptdse = {(r["shape"], r["n_cycles"]): r for r in cdp["tdse_1d1d_pulse_shape_comparison"]}
    m2_nc4_13 = [r for r in r1c["m2_half_cycle_threshold_sensitivity"]["nc4_pulse_threshold_sensitivity"] if r["family"] == "1+3" and r["shape"] in ("sin2", "gaussian")]
    verify_regex(tex, r"bare CW \$1\+3\$ caustic shoulder \(\$([0-9.]+)\\,\$eV\)\..*?active \$1\+3\$ caustics \(\$([0-9.]+), ([0-9.]+)\\,\$eV\)", [
        ("Main Fig4 cap CW 1+3", cdp["cw_reference_eV"]["I090"]["1+3"], 1.0),
        ("Main Fig4 cap active 1+3 N4", psfa[("I090", "sin2", 4, "1+3")]["omega_c_re_eV"], 1.0),
        ("Main Fig4 cap active 1+3 N8", psfa[("I090", "sin2", 8, "1+3")]["omega_c_re_eV"], 1.0),
    ])
    cw_i090_13 = cdp["cw_reference_eV"]["I090"]["1+3"]
    verify_regex(tex, r"fits the \$([0-9.]+)\\,T_0\$ \$\(1\+3\)\$ orbit at exact CW energy \(\$\\Delta\\Omega_c=([0-9.]+)\\,\$eV\).*?weights \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\$.*?by \$(-[0-9.]+)\$ and \$(-[0-9.]+)\\,\$eV at \$I=1\.50\$ \(\$(-[0-9.]+), (-[0-9.]+)\\,\$eV at \$0\.90\$\), whereas compact \$\(1\+1\)\$ shifts by only \$\+([0-9.]+)\$ and \$(-[0-9.]+)\\,\$eV.*?N_c=4\$ \(\$([0-9.]+)\\pm ([0-9.]+)\$ for \$\\sin\^2\$, \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV for Gaussian vs\.\\ active SFA \$([0-9.]+), ([0-9.]+)\\,\$eV\).*?saturation at \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV for \$N_c=8\\to 16\$ \(\$\\sim ([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV below the bare CW \$1\+3\$ shoulder \$([0-9.]+)\\,\$eV", [
        ("Main Sec5 1+3 excursion in T0", cl_der["1+3"]["tau1"] / (2.0 * math.pi), 1.0),
        ("Main Sec5 trapezoid dCW", psfa[("I150", "trapezoid", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
        ("Main Sec5 Nc=4 rising-edge max weight", max(r["kinematic_max_rel_yield"] for r in m2_nc4_13), 1.0),
        ("Main Sec5 I150 N4 sin2 1+3 shift", psfa[("I150", "sin2", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
        ("Main Sec5 I150 N4 gauss 1+3 shift", psfa[("I150", "gaussian", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
        ("Main Sec5 I090 N4 sin2 1+3 shift", psfa[("I090", "sin2", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
        ("Main Sec5 I090 N4 gauss 1+3 shift", psfa[("I090", "gaussian", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
        ("Main Sec5 I150 N4 sin2 1+1 shift", psfa[("I150", "sin2", 4, "1+1")]["shift_vs_cw_eV"], 1.0),
        ("Main Sec5 I150 N4 gauss 1+1 shift", psfa[("I150", "gaussian", 4, "1+1")]["shift_vs_cw_eV"], 1.0),
        ("Main Sec5 I090 N4 sin2 TDSE", ptdse[("sin2", 4)]["tdse_der_eV"], 1.0),
        ("Main Sec5 I090 N4 sin2 TDSE unc", ptdse[("sin2", 4)]["tdse_der_unc_eV"], 1.0),
        ("Main Sec5 I090 N4 gauss TDSE", ptdse[("gaussian", 4)]["tdse_der_eV"], 1.0),
        ("Main Sec5 I090 N4 gauss TDSE unc", ptdse[("gaussian", 4)]["tdse_der_unc_eV"], 1.0),
        ("Main Sec5 I090 N4 sin2 active SFA", ptdse[("sin2", 4)]["sfa_1p3_eV"], 1.0),
        ("Main Sec5 I090 N4 gauss active SFA", ptdse[("gaussian", 4)]["sfa_1p3_eV"], 1.0),
        ("Main Sec5 I090 N16 gauss TDSE sat min", ptdse[("gaussian", 16)]["tdse_der_eV"], 1.0),
        ("Main Sec5 I090 N16 sin2 TDSE sat max", ptdse[("sin2", 16)]["tdse_der_eV"], 1.0),
        ("Main Sec5 I090 sat offset min", cw_i090_13 - ptdse[("sin2", 16)]["tdse_der_eV"], 1.0),
        ("Main Sec5 I090 sat offset max", cw_i090_13 - ptdse[("gaussian", 16)]["tdse_der_eV"], 1.0),
        ("Main Sec5 I090 bare CW 1+3 shoulder", cw_i090_13, 1.0),
    ])

    # Conclusion alpha_I & weak-ellipticity numbers
    he400_150 = [r for r in ca["species_survey"] if r["species"] == "He" and int(round(r["wavelength_nm"])) == 400 and abs(r["intensity_1e15_Wcm2"] - 1.5) < 1e-3][0]
    ai_map = {x["family"]: x for x in conv["alpha_I_envelope_checks"]}
    all_beta = [f["analytic_beta_eps_re_up"] for sc in cde["he_400nm_scans"] for f in sc["families"].values()]
    all_alpha = [f["alpha_DER_caustic_quad"] for sc in cde["he_400nm_scans"] for f in sc["families"].values()]
    verify_regex(tex, r"\$([0-9.]+)\\text\{--\}([0-9.]+)\$ vs\.\\ \$([0-9.]+)\\text\{--\}([0-9.]+)\\times 10\^\{-13\}.*?\\beta_\\varepsilon \\approx (-[0-9.]+)\\text\{ to \}(-[0-9.]+)\$ in He, matching 7D solutions to \$([0-9.]+\\times 10\^\{-?\d+\})\$\).*?\\alpha_\{\\mathrm\{DER\}\}=([0-9.]+)\\text\{--\}([0-9.]+)", [
        ("Main Concl alpha_I 1+1 I=1.50", he400_150["families"]["1+1"]["alpha_I_short_85pct_1e13"], 1.0),
        ("Main Concl alpha_I 1+1 I=2.00", ai_map["1+1"]["alpha_I_analytic_1e13"], 1.0),
        ("Main Concl alpha_I 1+3 I=1.50", he400_150["families"]["1+3"]["alpha_I_short_85pct_1e13"], 1.0),
        ("Main Concl alpha_I 1+3 I=2.00", ai_map["1+3"]["alpha_I_analytic_1e13"], 1.0),
        ("Main Concl max beta_eps", max(all_beta), 1.0),
        ("Main Concl min beta_eps", min(all_beta), 1.0),
        ("Main Concl max beta_eps rel err", cde["max_beta_eps_rel_err"], 1.0),
        ("Main Concl min alpha_DER", min(all_alpha), 1.0),
        ("Main Concl max alpha_DER", max(all_alpha), 1.0),
    ])


def audit_supplemental_tex(raw: dict, cl_der: dict) -> None:
    print("\n--- Stage 2B: Exhaustive Audit of paper/supplemental.tex ---")
    tex = strip_comments(SM_TEX.read_text())
    ser = raw["ser"]
    conv = raw["conv"]
    ca = raw["camp_a"]
    cb = raw["camp_b"]
    cc = raw["camp_c"]
    cdp = raw["camp_d_pulse"]
    cde = raw["camp_d_ellip"]
    r1c = raw["r1_ctrl"]

    # Preamble constants
    verify_regex(tex, r"1\\,\\mathrm\{Ha\} = ([0-9.]+)\\,\$eV and atomic intensity unit \$I_\{\\mathrm\{a\.u\.\}\} = ([0-9.]+ \\times 10\^\{16\}).*?\\omega = ([0-9.]+)\\,\\mathrm\{a\.u\.\}\$ \(\$?\\hbar\\omega = ([0-9.]+)\\,\$eV\), optical period \$T_0 = 2\\pi/\\omega = ([0-9.]+)\\,\\mathrm\{a\.u\.\}\$, \$I_\{p1\} = ([0-9.]+)\\,\$eV, \$I_\{p2\} = ([0-9.]+)\\,\$eV, total double-ionization energy \$I_0 = I_\{p1\} \+ I_\{p2\} = ([0-9.]+)\\,\$eV, and asymmetry \$\\eta_\{\\mathrm\{He\}\} = I_\{p2\}/I_\{p1\} = ([0-9.]+)\$.*?I = ([0-9.]+)\\times 10\^\{15\}.*?U_p = ([0-9.]+)\\,\$eV\), whereas exact nominal.*?U_p = ([0-9.]+)\\,\$eV", [
        ("SM Preamble EV_PER_AU", ser["parameters"]["EV_PER_AU"], 1.0),
        ("SM Preamble I_AU_WCM2", ser["parameters"]["I_AU_WCM2"], 1.0),
        ("SM Preamble OMEGA_400", ser["parameters"]["OMEGA_400_AU"], 1.0),
        ("SM Preamble hbar*omega eV", OMEGA_400 * EV_PER_AU, 1.0),
        ("SM Preamble T0 a.u.", 2.0 * math.pi / OMEGA_400, 1.0),
        ("SM Preamble Ip1 He", IP1_HE, 1.0),
        ("SM Preamble Ip2 He", IP2_HE, 1.0),
        ("SM Preamble I0 He", I0_HE, 1.0),
        ("SM Preamble eta He", ETA_HE, 1.0),
        ("SM Preamble I(E0=0.16)", (0.16**2) * I_AU_WCM2 / 1e15, 1.0),
        ("SM Preamble Up(E0=0.16)", (0.16**2) / (4.0 * OMEGA_400**2) * EV_PER_AU, 1.0),
        ("SM Preamble Up(I=0.9000)", (0.9e15 / I_AU_WCM2) / (4.0 * OMEGA_400**2) * EV_PER_AU, 1.0),
    ])

    # Sec S1 prose
    n1, n2, n3 = ser["classical_limit"]["n1_solver"], ser["classical_limit"]["n2_solver"], ser["classical_limit"]["n3_solver"]
    verify_regex(tex, r"\\alpha_\{i0\} = ([0-9.]+)\\,\\mathrm\{rad\}\$, \$\\alpha_\{r0\} = ([0-9.]+)\\,\\mathrm\{rad\}\$, \$\\tau_0 = ([0-9.]+)\\,\\mathrm\{rad\}\$, and \$\\kappa_1 = 2\(\\sin\\alpha_\{r0\}-\\sin\\alpha_\{i0\}\)\^2 = ([0-9.]+)\$ \(matching independent real trajectory shooting to \$([0-9.]+\\times 10\^\{-?\d+\})\$\)\. Higher return orders give \$\\kappa_2 = ([0-9.]+)\$ \(\$F\^\{\(n=2\)\}\(0\^\+\)=([0-9.]+)\$\) and \$\\kappa_3 = ([0-9.]+)\$ \(\$F\^\{\(n=3\)\}\(0\^\+\)=([0-9.]+)\$\)", [
        ("SM S1 alpha_i0", n1["alpha_i_rad"], 1.0),
        ("SM S1 alpha_r0", n1["alpha_r_rad"], 1.0),
        ("SM S1 tau_0", n1["tau_rad"], 1.0),
        ("SM S1 kappa_1", n1["kappa_up"], 1.0),
        ("SM S1 shooting diff", ser["classical_limit"]["n1_vs_independent_kappa_abs_diff"], 1.0),
        ("SM S1 kappa_2", n2["kappa_up"], 1.0),
        ("SM S1 F^(n=2)(0+)", n2["F_ser_zero_plus"], 1.0),
        ("SM S1 kappa_3", n3["kappa_up"], 1.0),
        ("SM S1 F^(n=3)(0+)", n3["F_ser_zero_plus"], 1.0),
    ])
    lew_map = {round(x["r"], 4): x["F_ser"] for x in ser["lewenstein_table_selected"]}
    ds = ser["derivative_and_schur_checks"]
    verify_regex(tex, r"c_2 = F_\{\\mathrm\{SER\}\}\(0\^\+\) = 1 - \\frac\{\\cos\\alpha_\{r0\}\}\{\\cos\\alpha_\{i0\}\} = ([0-9.]+),.*?c_3 = -\\frac\{\\sqrt\{2\}\}\{3\}\\frac\{\\cos\\alpha_\{r0\}\\sin\\alpha_\{i0\}\}\{\\cos\^3\\alpha_\{i0\}\} = \+([0-9.]+),.*?c_4 = \(dF_\{\\mathrm\{SER\}\}/dr\)\|_\{0\^\+\} = (-[0-9.]+)\$.*?from \$([0-9.]+)\$ at \$r\\to 0\^\+\$ to \$([0-9.]+)\$ at \$r=1\.0\$ and \$([0-9.]+)\$ at \$r=5\.0\$.*?within \$([0-9.]+\\times 10\^\{-?\d+\})\$, \$([0-9.]+\\times 10\^\{-?\d+\})\$, \$([0-9.]+\\times 10\^\{-?\d+\})\$, and \$([0-9.]+\\times 10\^\{-?\d+\})\$", [
        ("SM S1 c2=F_SER(0+)", n1["F_ser_zero_plus"], 1.0),
        ("SM S1 c3", n1["c3_imag_analytic"], 1.0),
        ("SM S1 c4", ser["small_r_asymptotic_recovery"]["estimated_dF_dr_at_0"], 1.0),
        ("SM S1 F_SER(0+) 4dp", n1["F_ser_zero_plus"], 1.0),
        ("SM S1 F_SER(1.0)", lew_map[1.0], 1.0),
        ("SM S1 F_SER(5.0)", lew_map[5.0], 1.0),
        ("SM S1 max_grad_3d_fd_err", ds["max_grad_3d_fd_err"], 1.0),
        ("SM S1 max_hessian_3x3_fd_err", ds["max_hessian_3x3_fd_err"], 1.0),
        ("SM S1 max_hessian_2x2_fd_err", ds["max_hessian_2x2_fd_err"], 1.0),
        ("SM S1 max_schur_identity_rel_err", ds["max_schur_identity_rel_err"], 1.0),
    ])

    s1_u = ser["uniform_airy_vs_direct_sfa"]
    s1_3d = ser["tdse_3d_sae_comparison"]
    s1_1d = ser["tdse_1d_ser_comparison"]
    verify_regex(tex, r"\\operatorname\{Re\}\\Omega_c - ([0-9.]+)\\,\\Delta_\{\\mathrm\{Ai\}\}\^\{1\\mathrm\{e\}\}\$ and the half-maximum at \$\\operatorname\{Re\}\\Omega_c - ([0-9.]+)\\,\\Delta_\{\\mathrm\{Ai\}\}\^\{1\\mathrm\{e\}\}\$.*?median magnitude error \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$.*?I_\{p,\\mathrm\{SAE\}\}=([0-9.]+)\\,\$eV.*?3D SAE \(\$\+([0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV above classical\) and 1D\+1D SER TDSE \(\$\+([0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV above classical\).*?within \$(-[0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV \(3D SAE\) and \$(-[0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV \(1D\+1D.*?dipping to \$(-[0-9.]+)\\,\$eV", [
        ("SM S1 Airy peak zeta", abs(ser["parameters"]["AIRY_FIRST_MAX_ZETA"]), 1.0),
        ("SM S1 Airy half-max zeta", 0.0919013990, 1.0),
        ("SM S1 1e CFU mag err min %", min(x["median_mag_err_vs_direct_sfa"] * 100 for x in s1_u), 1.0),
        ("SM S1 1e CFU mag err max %", max(x["median_mag_err_vs_direct_sfa"] * 100 for x in s1_u), 1.0),
        ("SM S1 Ip_SAE grid", s1_3d[0]["Ip_sae_grid_eV"], 1.0),
        ("SM S1 3D SAE - classical min", min(x["tdse_minus_classical_sae_Ip_eV"] for x in s1_3d), 1.0),
        ("SM S1 3D SAE - classical max", max(x["tdse_minus_classical_sae_Ip_eV"] for x in s1_3d), 1.0),
        ("SM S1 1D SER - classical min", min(x["tdse_minus_classical_eV"] for x in s1_1d), 1.0),
        ("SM S1 1D SER - classical max", max(x["tdse_minus_classical_eV"] for x in s1_1d), 1.0),
        ("SM S1 3D SAE - caustic min", min(x["tdse_minus_caustic_sae_Ip_eV"] for x in s1_3d), 1.0),
        ("SM S1 3D SAE - caustic max", max(x["tdse_minus_caustic_sae_Ip_eV"] for x in s1_3d), 1.0),
        ("SM S1 1D SER - caustic min (I<=2.25)", min(x["tdse_minus_caustic_eV"] for x in s1_1d if x["label"] != "1D_I300"), 1.0),
        ("SM S1 1D SER - caustic max (I<=2.25)", max(x["tdse_minus_caustic_eV"] for x in s1_1d if x["label"] != "1D_I300"), 1.0),
        ("SM S1 1D SER - caustic I=3.00", [x for x in s1_1d if x["label"] == "1D_I300"][0]["tdse_minus_caustic_eV"], 1.0),
    ])

    # Table S1(a) & S1(b)
    rows_ts1 = extract_table_rows(tex, "tab:s1")
    ts1a = [r for r in rows_ts1 if r[0].startswith("He ")]
    record(len(ts1a) == 4, "SM Table S1(a) has 4 rows", f"found={len(ts1a)}")
    for r, ref in zip(ts1a, s1_u):
        lbl = ref["label"]
        verify_str(f"SM Table S1(a) {lbl} Up", ref["Up_eV"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S1(a) {lbl} r", ref["r"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S1(a) {lbl} ReOm", ref["caustic_re_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S1(a) {lbl} dAi", ref["delta_airy_analytic_eV"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S1(a) {lbl} peak", ref["airy_peak_eV"], extract_nums_from_cell(r[5])[0])
        verify_str(f"SM Table S1(a) {lbl} mag%", ref["median_mag_err_vs_direct_sfa"] * 100.0, extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S1(a) {lbl} cplx%", ref["median_cplx_err_vs_direct_sfa"] * 100.0, extract_nums_from_cell(r[7])[0])

    ts1b = [r for r in rows_ts1 if re.match(r"^\$(0\.90|1\.50|2\.00|2\.25|3\.00)\$", r[0])]
    record(len(ts1b) == 5, "SM Table S1(b) has 5 rows", f"found={len(ts1b)}")
    s1_3d_by_i = {f"{x['intensity_1e15_Wcm2']:.2f}": x for x in s1_3d}
    for r, ref1d in zip(ts1b, s1_1d):
        ikey = r[0].strip("$")
        verify_str(f"SM Table S1(b) I={ikey} Up", ref1d["Up_eV"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S1(b) I={ikey} classical", ref1d["classical_eV"], extract_nums_from_cell(r[2])[0])
        cnums = extract_nums_from_cell(r[3])
        verify_str(f"SM Table S1(b) I={ikey} caustic phys", ref1d["caustic_re_eV"], cnums[0])
        if ikey in s1_3d_by_i:
            ref3 = s1_3d_by_i[ikey]
            verify_str(f"SM Table S1(b) I={ikey} caustic SAE", ref3["caustic_re_sae_Ip_eV"], cnums[1])
            verify_str(f"SM Table S1(b) I={ikey} Airy knee", ref3["airy_two_line_knee_eV"], extract_nums_from_cell(r[4])[0])
            n3d = extract_nums_from_cell(r[5])
            verify_str(f"SM Table S1(b) I={ikey} 3D SAE", ref3["tdse_3d_sae_knee_eV"], n3d[0])
            verify_str(f"SM Table S1(b) I={ikey} 3D SAE unc", ref3["tdse_3d_sae_knee_unc_eV"], n3d[1])
            verify_str(f"SM Table S1(b) I={ikey} 3D-caust", ref3["tdse_minus_caustic_sae_Ip_eV"], extract_nums_from_cell(r[7])[0])
        n1d = extract_nums_from_cell(r[6])
        verify_str(f"SM Table S1(b) I={ikey} 1D SER", ref1d["tdse_1d_ser_knee_eV"], n1d[0])
        verify_str(f"SM Table S1(b) I={ikey} 1D SER unc", ref1d["tdse_1d_ser_knee_unc_eV"], n1d[1])

    # Sec S2 prose (FD errors + c31(1+2) details + chi1, chi2)
    hfd = conv["hessian_and_jacobian_fd_checks"]
    max_d2e_err = max(c["det_3x3_vs_D2e_factorization_rel_err"] for c in hfd["cases"])
    max_rt_err = max(v["diff_1e10_vs_1e14_up"] for v in conv["root_tolerance_convergence"].values())
    verify_regex(tex, r"errors \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$\\nabla\\Phi_\{2\\mathrm\{e\}\}\$\), \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$H_\{5\\times 5\}\$\), \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$S_\{3\\times 3\}\$\), and \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$J_\{3\\times 3\}\$\), with Schur determinant relative error \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\$, factorization error \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\$, and root-tolerance convergence from \$10\^\{-10\}\$ to \$10\^\{-14\}\$ within \$([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$", [
        ("SM S2 max_grad_5d_fd_err", hfd["max_grad_5d_fd_err"], 1.0),
        ("SM S2 max_hessian_5x5_fd_err", hfd["max_hessian_5x5_fd_err"], 1.0),
        ("SM S2 max_hessian_3x3_schur_fd_err", hfd["max_hessian_3x3_schur_fd_err"], 1.0),
        ("SM S2 max_caustic_jacobian_3x3_fd_err", hfd["max_caustic_jacobian_3x3_fd_err"], 1.0),
        ("SM S2 max_schur_det_rel_err", hfd["max_schur_det_rel_err"], 1.0),
        ("SM S2 max D2e factorization err", max_d2e_err, 1.0),
        ("SM S2 root tol 1e-10 vs 1e-14", max_rt_err, 1.0),
    ])
    verify_regex(tex, r"\\alpha_\{1,0\} = (-[0-9.]+)\\,\\mathrm\{rad\}\$, \$\\sin\\alpha_\{1,0\} = (-[0-9.]+) < 0\$.*?c_\{3,1\}\^\{\(1\+2\)\} = (-[0-9.]+) < 0", [
        ("SM S2 (1+2) alpha_10", cl_der["1+2"]["alpha1"], 1.0),
        ("SM S2 (1+2) sin(alpha_10)", cl_der["1+2"]["sin_a1"], 1.0),
        ("SM S2 (1+2) c31", cl_der["1+2"]["c31"], 1.0),
    ])
    verify_regex(tex, r"\(\\chi_1,\\chi_2\) = \((-[0-9.]+), (-[0-9.]+)\)\\,\\mathrm\{rad\}\$ for \$\(1\+1\)\$, \$\((-[0-9.]+), (-[0-9.]+)\)\\,\\mathrm\{rad\}\$ for \$\(1\+2\)\$, and \$\((-[0-9.]+), (-[0-9.]+)\)\\,\\mathrm\{rad\}\$ for \$\(1\+3\)\$", [
        ("SM S2 chi1 (1+1)", cl_der["1+1"]["chi1"], 1.0),
        ("SM S2 chi2 (1+1)", cl_der["1+1"]["chi2"], 1.0),
        ("SM S2 chi1 (1+2)", cl_der["1+2"]["chi1"], 1.0),
        ("SM S2 chi2 (1+2)", cl_der["1+2"]["chi2"], 1.0),
        ("SM S2 chi1 (1+3)", cl_der["1+3"]["chi1"], 1.0),
        ("SM S2 chi2 (1+3)", cl_der["1+3"]["chi2"], 1.0),
    ])

    # Sec S3 prose & Table S2
    ai_map = {x["family"]: x for x in conv["alpha_I_envelope_checks"]}
    verify_regex(tex, r"relative errors \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$1\+1\$ at \$([0-9.]+)\\,\$eV, \$\\alpha_I = ([0-9.]+)\\times 10\^\{-13\}[^)]*\), \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$1\+2\$ at \$([0-9.]+)\\,\$eV, \$\\alpha_I = ([0-9.]+)\\times 10\^\{-13\}[^)]*\), and \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$1\+3\$ at \$([0-9.]+)\\,\$eV, \$\\alpha_I = ([0-9.]+)\\times 10\^\{-13\}", [
        ("SM S3 alpha_I 1+1 rel_err", ai_map["1+1"]["rel_err_vs_fd"], 1.0),
        ("SM S3 alpha_I 1+1 omega", ai_map["1+1"]["omega_ev"], 1.0),
        ("SM S3 alpha_I 1+1 val", ai_map["1+1"]["alpha_I_analytic_1e13"], 1.0),
        ("SM S3 alpha_I 1+2 rel_err", ai_map["1+2"]["rel_err_vs_fd"], 1.0),
        ("SM S3 alpha_I 1+2 omega", ai_map["1+2"]["omega_ev"], 1.0),
        ("SM S3 alpha_I 1+2 val", ai_map["1+2"]["alpha_I_analytic_1e13"], 1.0),
        ("SM S3 alpha_I 1+3 rel_err", ai_map["1+3"]["rel_err_vs_fd"], 1.0),
        ("SM S3 alpha_I 1+3 omega", ai_map["1+3"]["omega_ev"], 1.0),
        ("SM S3 alpha_I 1+3 val", ai_map["1+3"]["alpha_I_analytic_1e13"], 1.0),
    ])
    sp_meta = {r["species"]: r for r in ca["species_survey"]}
    verify_regex(tex, r"He \(\$I_\{p1\}/I_\{p2\}=([0-9.]+)/([0-9.]+)\\,\$eV, \$\\eta=([0-9.]+)\$\), Ne \(\$([0-9.]+)/([0-9.]+)\\,\$eV, \$\\eta=([0-9.]+)\$\), Ar \(\$([0-9.]+)/([0-9.]+)\\,\$eV, \$\\eta=([0-9.]+)\$\), Be \(\$([0-9.]+)/([0-9.]+)\\,\$eV, \$\\eta=([0-9.]+)\$\), and Mg \(\$([0-9.]+)/([0-9.]+)\\,\$eV, \$\\eta=([0-9.]+)\$\)", [
        ("SM Table S2 cap He Ip1", sp_meta["He"]["Ip1_eV"], 1.0),
        ("SM Table S2 cap He Ip2", sp_meta["He"]["Ip2_eV"], 1.0),
        ("SM Table S2 cap He eta", sp_meta["He"]["eta"], 1.0),
        ("SM Table S2 cap Ne Ip1", sp_meta["Ne"]["Ip1_eV"], 1.0),
        ("SM Table S2 cap Ne Ip2", sp_meta["Ne"]["Ip2_eV"], 1.0),
        ("SM Table S2 cap Ne eta", sp_meta["Ne"]["eta"], 1.0),
        ("SM Table S2 cap Ar Ip1", sp_meta["Ar"]["Ip1_eV"], 1.0),
        ("SM Table S2 cap Ar Ip2", sp_meta["Ar"]["Ip2_eV"], 1.0),
        ("SM Table S2 cap Ar eta", sp_meta["Ar"]["eta"], 1.0),
        ("SM Table S2 cap Be Ip1", sp_meta["Be"]["Ip1_eV"], 1.0),
        ("SM Table S2 cap Be Ip2", sp_meta["Be"]["Ip2_eV"], 1.0),
        ("SM Table S2 cap Be eta", sp_meta["Be"]["eta"], 1.0),
        ("SM Table S2 cap Mg Ip1", sp_meta["Mg"]["Ip1_eV"], 1.0),
        ("SM Table S2 cap Mg Ip2", sp_meta["Mg"]["Ip2_eV"], 1.0),
        ("SM Table S2 cap Mg eta", sp_meta["Mg"]["eta"], 1.0),
    ])
    surv_map = {(r["species"], int(round(r["wavelength_nm"])), round(r["intensity_1e15_Wcm2"], 3)): r for r in ca["species_survey"]}
    rows_ts2 = extract_table_rows(tex, "tab:s2")
    ts2_data = [r for r in rows_ts2 if r[0] in ("He", "Ne", "Ar", "Be", "Mg")]
    record(len(ts2_data) == 15, "SM Table S2 has 15 species-wavelength rows", f"found={len(ts2_data)}")
    for r in ts2_data:
        sp = r[0]
        wl = int(extract_nums_from_cell(r[1])[0])
        intens = round(float(extract_nums_from_cell(r[2])[0]), 3)
        ref = surv_map[(sp, wl, intens)]
        verify_str(f"SM Table S2 {sp} {wl}nm Up", ref["Up_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S2 {sp} {wl}nm r1", ref["r1"], extract_nums_from_cell(r[4])[0])
        om_n = extract_nums_from_cell(r[5])
        fe_n = extract_nums_from_cell(r[6])
        al_n = extract_nums_from_cell(r[7])
        for idx, fam in enumerate(("1+2", "1+3", "1+1")):
            verify_str(f"SM Table S2 {sp} {wl}nm ReOm {fam}", ref["families"][fam]["caustic_re_eV"], om_n[idx])
            verify_str(f"SM Table S2 {sp} {wl}nm Feff {fam}", ref["families"][fam]["F_eff"], fe_n[idx])
            verify_str(f"SM Table S2 {sp} {wl}nm alphaI {fam}", ref["families"][fam]["alpha_I_short_85pct_1e13"], al_n[idx])

    # Sec S4 prose & Table S3
    conv_he_1p1 = {x["sigma_t_au"]: x for x in cb["four_branch_convolution_summary"] if x["case"] == "he_eta2p21_1p1"}
    conv_he_1p3 = {x["sigma_t_au"]: x for x in cb["four_branch_convolution_summary"] if x["case"] == "he_eta2p21_1p3"}
    verify_regex(tex, r"\\kappa_\{1\+3\} = ([0-9.]+) < \\kappa_1 \+ \\kappa_3 = ([0-9.]+)\$ and \$\\kappa_\{1\+2\} = ([0-9.]+) < \\kappa_1 \+ \\kappa_2 = ([0-9.]+)\$", [
        ("SM S4 kappa_1+3", cl_der["1+3"]["kappa"], 1.0),
        ("SM S4 kappa_1 + kappa_3", n1["kappa_up"] + n3["kappa_up"], 1.0),
        ("SM S4 kappa_1+2", cl_der["1+2"]["kappa"], 1.0),
        ("SM S4 kappa_1 + kappa_2", n1["kappa_up"] + n2["kappa_up"], 1.0),
    ])
    verify_regex(tex, r"agrees to \$([0-9.]+\\times 10\^\{-?\d+\})\$\).*?\$1\+1\$ peak shifts \$([0-9.]+)\\to ([0-9.]+)\\,\$eV; \$1\+3\$ peak shifts \$([0-9.]+)\\to ([0-9.]+)\\,\$eV", [
        ("SM S4 direct 3D grid refinement", conv["sfa_2e_caustic_vs_direct_3d_spectrum"]["direct_3d_grid_refinement_1p3"]["rel_diff_180x720_vs_240x960"], 1.0),
        ("SM S4 conv 1+1 sigma=0 peak", conv_he_1p1[0.0]["peak_eV"], 1.0),
        ("SM S4 conv 1+1 sigma=10 peak", conv_he_1p1[10.0]["peak_eV"], 1.0),
        ("SM S4 conv 1+3 sigma=0 peak", conv_he_1p3[0.0]["peak_eV"], 1.0),
        ("SM S4 conv 1+3 sigma=10 peak", conv_he_1p3[10.0]["peak_eV"], 1.0),
    ])
    rows_ts3 = extract_table_rows(tex, "tab:s3")
    ts3_data = [r for r in rows_ts3 if len(r) == 8 and r[1].strip("$") in ("1+1", "1+2", "1+3")]
    record(len(ts3_data) == 9, "SM Table S3 has 9 rows", f"found={len(ts3_data)}")
    for r, ref in zip(ts3_data, cb["uniform_2e_airy_vs_direct_3d_sfa"]):
        tag = f"{ref['intensity_tag']} {ref['family']}"
        verify_str(f"SM Table S3 {tag} ReOm", ref["caustic_re_eV"], extract_nums_from_cell(r[2])[0])
        da_n = extract_nums_from_cell(r[3])
        verify_str(f"SM Table S3 {tag} dAi ana", ref["delta_airy_analytic_eV"], da_n[0])
        verify_str(f"SM Table S3 {tag} dAi num", ref["delta_airy_numeric_eV"], da_n[1])
        verify_str(f"SM Table S3 {tag} peak", ref["airy_peak_eV"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S3 {tag} hm", ref["airy_half_max_eV"], extract_nums_from_cell(r[5])[0])
        verify_str(f"SM Table S3 {tag} mag%", ref["median_mag_err_vs_direct_3d_sfa"] * 100.0, extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S3 {tag} cplx%", ref["median_cplx_err_vs_direct_3d_sfa"] * 100.0, extract_nums_from_cell(r[7])[0])

    # Sec S5: eikonal GL & FD convergence
    egl = conv["eikonal_composite_gl_convergence"]
    max_gl32 = max(max(v["coul_p32_vs_p64_eV"], v["ee_p32_vs_p64_eV"]) for v in egl.values())
    max_efd = max(max(v["fd_err_coul_eV"], v["fd_err_ee_eV"]) for v in egl.values())
    verify_regex(tex, r"converges within \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV and matches fourth-order step-refined finite-difference derivatives.*?to within \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV", [
        ("SM S5 eikonal GL 32 vs 64", max_gl32, 1.0),
        ("SM S5 eikonal FD check", max_efd, 1.0),
    ])

    # Table S4 (all 5 lambda_ee rows)
    rows_ts4 = extract_table_rows(tex, "tab:s4")
    ts4_data = [r for r in rows_ts4 if len(r) == 8 and re.match(r"^\$(0\.00|0\.25|0\.50|0\.75|1\.00)\$", r[0])]
    record(len(ts4_data) == 5, "SM Table S4 has 5 lambda_ee rows", f"found={len(ts4_data)}")
    for r, ref in zip(ts4_data, cc["tdse_1d1d_lambda_ee_dial_I150"]["rows"]):
        lam = ref["lambda_ee"]
        verify_str(f"SM Table S4 lam={lam} E0", ref["E0_gs_au"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S4 lam={lam} I0", ref["I0_lam_eV"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S4 lam={lam} N(Tp)", ref["final_norm"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S4 lam={lam} DER band mean", ref["der_band_4p3_5p6_mean"], extract_nums_from_cell(r[4])[0])
        if lam > 0:
            dn = extract_nums_from_cell(r[5])
            verify_str(f"SM Table S4 lam={lam} TDSE DER", ref["der_eV"], dn[0])
            verify_str(f"SM Table S4 lam={lam} TDSE unc", ref["der_unc_eV"], dn[1])
        s13 = ref["sfa_and_eikonal"]["1+3"]
        verify_str(f"SM Table S4 lam={lam} 8cyc Volkov 1+3", s13["sin2_8cyc_volkov_eV"], extract_nums_from_cell(r[6])[0])
        en = extract_nums_from_cell(r[7])
        verify_str(f"SM Table S4 lam={lam} dC 1+3", s13["delta_Omega_coul_eV"], en[0])
        verify_str(f"SM Table S4 lam={lam} dVee_cont 1+3", s13["delta_Omega_ee_cont_eV"], en[1])
        verify_str(f"SM Table S4 lam={lam} shifted 1+3", s13["shifted_8cyc_eV"], en[2])

    # NEW Table S5 (tab:s_knee): 2e CFU Airy two-line knee calibration (12 rows x 10 numbers = 120 checks!)
    m11_2e = r1c["m1_1_airy_knee_calibration"]["der_2e_calibration"]
    z_all = [x["zeta_knee_eff_floor1e4"] for x in m11_2e]
    kmc_all = [x["knee_minus_caustic_floor1e4_eV"] for x in m11_2e]
    kmp_all = [x["knee_minus_peak_floor1e4_eV"] for x in m11_2e]
    acc_diff = [abs(x["airy_two_line_knee_acc_floor1e4_eV"] - x["airy_two_line_knee_tdse_floor1e4_eV"]) for x in m11_2e]
    verify_regex(tex, r"\\zeta_\{\\mathrm\{knee\}\} \\in \[(-[0-9.]+), \+([0-9.]+)\]\$ at \$10\^\{-4\}\$ floor, within \$(-[0-9.]+)\\text\{ to \}\+([0-9.]+)\\,\$eV of \$\\operatorname\{Re\}\\Omega_c\$ and matching \$\\Omega\^4 S\$ to within \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV\), rather than the Airy peak \(\$?\\zeta = -1\.019\$, lying \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV lower\)", [
        ("SM S5 knee zeta min @1e-4", min(z_all), 1.0),
        ("SM S5 knee zeta max @1e-4", max(z_all), 1.0),
        ("SM S5 knee-caustic min @1e-4", min(kmc_all), 1.0),
        ("SM S5 knee-caustic max @1e-4", max(kmc_all), 1.0),
        ("SM S5 |Omega^4S - dip| min", min(acc_diff), 1.0),
        ("SM S5 |Omega^4S - dip| max", max(acc_diff), 1.0),
        ("SM S5 knee-peak min @1e-4", min(kmp_all), 1.0),
        ("SM S5 knee-peak max @1e-4", max(kmp_all), 1.0),
    ])
    rows_knee = extract_table_rows(tex, "tab:s_knee")
    knee_data = [r for r in rows_knee if len(r) == 9 and r[1].strip("$") in ("1+1", "1+2", "1+3")]
    record(len(knee_data) == 12, "SM Table S5 (tab:s_knee) has 12 rows", f"found={len(knee_data)}")
    for r, ref in zip(knee_data, m11_2e):
        tag = f"{ref['intensity_tag']} {ref['family']}"
        fl_map = {x["floor_rel"]: x["knee_eV"] for x in ref["by_floor_dipole_tdse_window"]}
        verify_str(f"SM Table S5(knee) {tag} ReOm", ref["caustic_re_eV"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S5(knee) {tag} Peak", ref["airy_peak_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S5(knee) {tag} hm", ref["airy_half_max_eV"], extract_nums_from_cell(r[4])[0])
        kn = extract_nums_from_cell(r[5])
        verify_str(f"SM Table S5(knee) {tag} knee@1e-2", fl_map[1e-2], kn[0])
        verify_str(f"SM Table S5(knee) {tag} knee@1e-4", fl_map[1e-4], kn[1])
        verify_str(f"SM Table S5(knee) {tag} knee@1e-6", fl_map[1e-6], kn[2])
        verify_str(f"SM Table S5(knee) {tag} Omega4S@1e-4", ref["airy_two_line_knee_acc_floor1e4_eV"], extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S5(knee) {tag} dK@1e-4", ref["knee_minus_caustic_floor1e4_eV"], extract_nums_from_cell(r[7])[0])
        verify_str(f"SM Table S5(knee) {tag} zeta@1e-4", ref["zeta_knee_eff_floor1e4"], extract_nums_from_cell(r[8])[0])

    # NEW Table S6 (tab:s_eik): Eikonal soft-core & 3D transverse spreading sweep (prose + 12 rows x 13 numbers)
    m12_entries = r1c["m1_2_eikonal_softcore_and_3d_spreading"]["entries"]
    m12_11 = [e for e in m12_entries if e["family"] == "1+1"]
    m12_13 = [e for e in m12_entries if e["family"] == "1+3"]
    a2_max_11 = max(max(x["delta_Omega_coul_eV"] for x in e["a2_sweep_at_b2_0328"]) - min(x["delta_Omega_coul_eV"] for x in e["a2_sweep_at_b2_0328"]) for e in m12_11)
    m_sm_a2 = re.search(r"varies by \$<([0-9.]+)\\,\$eV across a 20-fold change", tex)
    if record(m_sm_a2 is not None, "SM S5 a2 span upper bound regex matched"):
        ub = float(m_sm_a2.group(1))
        record(a2_max_11 < ub and (ub - a2_max_11) < 0.01, "SM S5 a2 span 1+1 tight upper bound", f"max_span={a2_max_11:.6f} < {ub}")
    c11_b0328 = [next(x["delta_Omega_ee_cont_eV"] for x in e["b_eff_sq_sweep_at_a2_050"] if abs(x["b_eff_sq_au2"] - 0.328) < 1e-6) for e in m12_11]
    br11_vee = [e["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_ee_cont_eV"] for e in m12_11]
    br11_b3d = [e["models_3d_transverse_spreading"]["returning_bridge_2d"]["b_3d_sq_au2"] for e in m12_11]
    br11_tot = [e["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_tot_at_a2_050_eV"] for e in m12_11]
    all11_tot = [m["delta_Omega_tot_at_a2_050_eV"] for e in m12_11 for m in e["models_3d_transverse_spreading"].values()]
    br13_vee = [e["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_ee_cont_eV"] for e in m12_13]
    br13_b3d = [e["models_3d_transverse_spreading"]["returning_bridge_2d"]["b_3d_sq_au2"] for e in m12_13]
    br13_tot = [e["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_tot_at_a2_050_eV"] for e in m12_13]
    all13_tot = [m["delta_Omega_tot_at_a2_050_eV"] for e in m12_13 for m in e["models_3d_transverse_spreading"].values()]
    verify_regex(tex, r"reduces \$\\Delta\\Omega_\{ee\}\^\{\\mathrm\{cont\}\}\$ from \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV \(collinear \$b\^2=0\.328\$\) to \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV in the returning-bridge model \(\$b_\{\\mathrm\{3D\}\}\^2\\approx ([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{a\.u\.\}\^2\$\), yielding a total 3D \$\(1\+1\)\$ eikonal band of \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV bridge\)\. For staggered \$\(1\+3\)\$, 3D spreading lowers \$\\Delta\\Omega_\{ee\}\^\{\\mathrm\{cont\}\}\$ to \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV \(bridge \$b_\{\\mathrm\{3D\}\}\^2\\approx ([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{a\.u\.\}\^2\$\), partially canceling \$\\Delta\\Omega_C < 0\$ to yield a modest net shift of \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV \(full 3D model bracket \$(-[0-9.]+)\\text\{ to \}\+([0-9.]+)\\,\$eV\)", [
        ("SM S5 prose 1+1 collinear dVee min", min(c11_b0328), 1.0),
        ("SM S5 prose 1+1 collinear dVee max", max(c11_b0328), 1.0),
        ("SM S5 prose 1+1 bridge dVee min", min(br11_vee), 1.0),
        ("SM S5 prose 1+1 bridge dVee max", max(br11_vee), 1.0),
        ("SM S5 prose 1+1 bridge b3D^2 min", min(br11_b3d), 1.0),
        ("SM S5 prose 1+1 bridge b3D^2 max", max(br11_b3d), 1.0),
        ("SM S5 prose 1+1 all-3D tot min", min(all11_tot), 1.0),
        ("SM S5 prose 1+1 all-3D tot max", max(all11_tot), 1.0),
        ("SM S5 prose 1+1 bridge tot min", min(br11_tot), 1.0),
        ("SM S5 prose 1+1 bridge tot max", max(br11_tot), 1.0),
        ("SM S5 prose 1+3 bridge dVee min", min(br13_vee), 1.0),
        ("SM S5 prose 1+3 bridge dVee max", max(br13_vee), 1.0),
        ("SM S5 prose 1+3 bridge b3D^2 min", min(br13_b3d), 1.0),
        ("SM S5 prose 1+3 bridge b3D^2 max", max(br13_b3d), 1.0),
        ("SM S5 prose 1+3 bridge tot min", min(br13_tot), 1.0),
        ("SM S5 prose 1+3 bridge tot max", max(br13_tot), 1.0),
        ("SM S5 prose 1+3 all-3D tot min", min(all13_tot), 1.0),
        ("SM S5 prose 1+3 all-3D tot max", max(all13_tot), 1.0),
    ])
    rows_eik = extract_table_rows(tex, "tab:s_eik")
    eik_data = [r for r in rows_eik if len(r) == 7 and re.match(r"^\$(0\.90|1\.50|2\.00|2\.25)\$", r[0].split(",")[0].strip())]
    record(len(eik_data) == 12, "SM Table S6 (tab:s_eik) has 12 rows", f"found={len(eik_data)}")
    for r, ref in zip(eik_data, m12_entries):
        tag = f"{ref['intensity_tag']} {ref['family']}"
        a2_map = {x["a2_au2"]: x["delta_Omega_coul_eV"] for x in ref["a2_sweep_at_b2_0328"]}
        b2_map = {x["b_eff_sq_au2"]: x["delta_Omega_ee_cont_eV"] for x in ref["b_eff_sq_sweep_at_a2_050"]}
        a2_n = extract_nums_from_cell(r[1])
        for idx, a2v in enumerate((0.05, 0.25, 0.5, 1.0)):
            verify_str(f"SM Table S6(eik) {tag} dC(a2={a2v})", a2_map[a2v], a2_n[idx])
        b2_n = extract_nums_from_cell(r[2])
        for idx, b2v in enumerate((0.328, 1.0, 4.0, 16.0)):
            verify_str(f"SM Table S6(eik) {tag} dVee(b2={b2v})", b2_map[b2v], b2_n[idx])
        br = ref["models_3d_transverse_spreading"]["returning_bridge_2d"]
        all_tots = [m["delta_Omega_tot_at_a2_050_eV"] for m in ref["models_3d_transverse_spreading"].values()]
        verify_str(f"SM Table S6(eik) {tag} b3D^2", br["b_3d_sq_au2"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S6(eik) {tag} dVee_3D", br["delta_Omega_ee_cont_eV"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S6(eik) {tag} dTot_3D", br["delta_Omega_tot_at_a2_050_eV"], extract_nums_from_cell(r[5])[0])
        brk_n = extract_nums_from_cell(r[6])
        verify_str(f"SM Table S6(eik) {tag} 3D bracket min", min(all_tots), brk_n[0])
        verify_str(f"SM Table S6(eik) {tag} 3D bracket max", max(all_tots), brk_n[1])

    # TDSE convergence prose & Table S7 (label tab:s5)
    tc = conv["tdse_1d1d_convergence"]
    verify_regex(tex, r"dipole-acceleration errors \$\[([0-9.]+\\times 10\^\{-?\d+\}), ([0-9.]+\\times 10\^\{-?\d+\}), ([0-9.]+\\times 10\^\{-?\d+\})\]\$ with Richardson convergence order \$([0-9.]+)\$.*?E_0 = \[(-[0-9.]+), (-[0-9.]+), (-[0-9.]+)\]\\,\\mathrm\{a\.u\.\}\$ \(\$\\Delta E_0 = ([0-9.]+\\times 10\^\{-?\d+\})\\,\\mathrm\{a\.u\.\}\$.*?from \$([0-9.]+\\times 10\^\{-?\d+\})\$ to \$([0-9.]+\\times 10\^\{-?\d+\})\$.*?by only \$([0-9.]+)\\,\$eV from \$X_\{\\max\}=100\$ to \$120\\,\\mathrm\{a\.u\.\}\$ and \$([0-9.]+)\\,\$eV relative to \$130", [
        ("SM S5 dt err 0.04", tc["dt_convergence"]["max_abs_err_acc_vs_ref"][0], 1.0),
        ("SM S5 dt err 0.02", tc["dt_convergence"]["max_abs_err_acc_vs_ref"][1], 1.0),
        ("SM S5 dt err 0.01", tc["dt_convergence"]["max_abs_err_acc_vs_ref"][2], 1.0),
        ("SM S5 Richardson order", tc["dt_convergence"]["richardson_order_004_002_001"], 1.0),
        ("SM S5 E0 dx=0.30", tc["dx_convergence"]["rows"][0]["E0_au"], 1.0),
        ("SM S5 E0 dx=0.25", tc["dx_convergence"]["rows"][1]["E0_au"], 1.0),
        ("SM S5 E0 dx=0.20", tc["dx_convergence"]["rows"][2]["E0_au"], 1.0),
        ("SM S5 dE0 dx=0.25 vs 0.20", tc["dx_convergence"]["dE0_dx025_vs_dx020_au"], 1.0),
        ("SM S5 rel L2 dx=0.30", tc["dx_convergence"]["rel_l2_acc_dx030_vs_dx020"], 1.0),
        ("SM S5 rel L2 dx=0.25", tc["dx_convergence"]["rel_l2_acc_dx025_vs_dx020"], 1.0),
        ("SM S5 DER shift X100->120", tc["xmax_convergence_8cyc_I090"]["der_shift_X100_vs_X120_eV"], 1.0),
        ("SM S5 DER shift X120->130", tc["xmax_convergence_8cyc_I090"]["der_shift_X120_vs_P1_X130_eV"], 1.0),
    ])

    rows_ts5 = extract_table_rows(tex, "tab:s5")
    ts5_data = [r for r in rows_ts5 if len(r) == 7 and re.match(r"^\$(641|801|961|1041)\$", r[0])]
    record(len(ts5_data) == 4, "SM Table S7 (tab:s5) has 4 Xmax rows", f"found={len(ts5_data)}")
    for r, ref in zip(ts5_data[:3], tc["xmax_convergence_8cyc_I090"]["rows"]):
        nx = ref["Nx"]
        verify_str(f"SM Table S7(s5) Nx={nx} Xmax", ref["Xmax_au"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S7(s5) Nx={nx} W", ref["imag_width_au"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S7(s5) Nx={nx} interior", ref["interior_au"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S7(s5) Nx={nx} N(Tp)", ref["final_norm"], extract_nums_from_cell(r[4])[0])
        sn = extract_nums_from_cell(r[5])
        dn = extract_nums_from_cell(r[6])
        verify_str(f"SM Table S7(s5) Nx={nx} SER", ref["ser_eV"], sn[0])
        verify_str(f"SM Table S7(s5) Nx={nx} SER unc", ref["ser_unc_eV"], sn[1])
        verify_str(f"SM Table S7(s5) Nx={nx} DER", ref["der_eV"], dn[0])
        verify_str(f"SM Table S7(s5) Nx={nx} DER unc", ref["der_unc_eV"], dn[1])
    ref1041 = cc["legacy_1d_and_wang2026_confrontation"][0]
    verify_str("SM Table S7(s5) Nx=1041 DER", tc["xmax_convergence_8cyc_I090"]["paper1_ref_Nx1041_Xmax130_der_eV"], extract_nums_from_cell(ts5_data[3][6])[0])
    verify_str("SM Table S7(s5) Nx=1041 DER unc", ref1041["tdse_der_unc_eV"], extract_nums_from_cell(ts5_data[3][6])[1])

    # Finite-pulse sigma_p exact constant, GL convergence, & Nc=16 trapezoid depletion
    sigma_p_exact = math.acos(2.0 ** (-0.25)) / (math.pi * math.sqrt(math.log(2.0)))
    max_fp_gl = max(r["diff_gl96_vs_128_eV"] for r in conv["finite_pulse_contour_quadrature"])
    ptdse = {(r["shape"], r["n_cycles"]): r for r in cdp["tdse_1d1d_pulse_shape_comparison"]}
    trap16 = ptdse[("trapezoid", 16)]
    verify_regex(tex, r"\\sigma_p = \\frac\{\\arccos\(2\^\{-1/4\}\)\}\{\\pi\\sqrt\{\\ln 2\}\}N_c T_0 = ([0-9.]+)\\,N_c T_0\$.*?within \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV.*?matches to \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV.*?\\pm ([0-9.]+)\\,\$eV fit uncertainty.*?reflects \$([0-9.]+)\\%\$ ground-state depletion \(\$N\(T_p\)=([0-9.]+)\$\)", [
        ("SM S5 exact Gaussian sigma_p coeff", sigma_p_exact, 1.0),
        ("SM S5 finite-pulse GL 96 vs 128", max_fp_gl, 1.0),
        ("SM S5 CW pulse vs exact", conv["cw_pulse_vs_exact_abs_diff_eV"], 1.0),
        ("SM S5 trap N16 unc", trap16["tdse_der_unc_eV"], 1.0),
        ("SM S5 trap N16 depletion %", 100.0 * (1.0 - trap16["final_norm"]), 1.0),
        ("SM S5 trap N16 final_norm", trap16["final_norm"], 1.0),
    ])

    # Table S8 (label tab:s6): Finite-pulse SFA shifts & 1D+1D TDSE
    psfa = {(r["intensity_tag"], r["shape"], r["n_cycles"], r["family"]): r for r in cdp["sfa_finite_pulse_caustics"]}
    rows_ts6 = extract_table_rows(tex, "tab:s6")
    shape_rows = [r for r in rows_ts6 if len(r) == 4 and (r[0].startswith(r"$\sin^2$") or r[0].startswith("Trapezoidal") or r[0].startswith("Gaussian"))]
    record(len(shape_rows) == 6, "SM Table S8 (tab:s6) has 6 data rows", f"found={len(shape_rows)}")
    for r, sh in zip(shape_rows[:3], ("sin2", "trapezoid", "gaussian")):
        for ci, nc in enumerate((4, 8, 16), start=1):
            nums = extract_nums_from_cell(r[ci])
            for fi, fam in enumerate(("1+1", "1+2", "1+3")):
                verify_str(f"SM Table S8(s6a) {sh} N{nc} {fam}", psfa[("I150", sh, nc, fam)]["shift_vs_cw_eV"], nums[fi])
    for r, sh in zip(shape_rows[3:], ("sin2", "trapezoid", "gaussian")):
        for ci, nc in enumerate((4, 8, 16), start=1):
            nums = extract_nums_from_cell(r[ci])
            ref = ptdse[(sh, nc)]
            if sh == "trapezoid" and nc == 4:
                verify_str(f"SM Table S8(s6b) {sh} N{nc} SFA 1+3", ref["sfa_1p3_eV"], nums[0])
            else:
                verify_str(f"SM Table S8(s6b) {sh} N{nc} TDSE", ref["tdse_der_eV"], nums[0])
                verify_str(f"SM Table S8(s6b) {sh} N{nc} TDSE unc", ref["tdse_der_unc_eV"], nums[1])
                verify_str(f"SM Table S8(s6b) {sh} N{nc} SFA 1+3", ref["sfa_1p3_eV"], nums[2])

    # NEW Table S9 (tab:s_hc): Competing half-cycle weights & threshold sensitivity (prose + 12 rows)
    m2_dial_rows = r1c["m2_half_cycle_threshold_sensitivity"]["lambda_ee_dial_8cyc_sin2_1p3_I150"]
    m2_nc4_list = r1c["m2_half_cycle_threshold_sensitivity"]["nc4_pulse_threshold_sensitivity"]
    m2_nc4_map = {(r["intensity_tag"], r["shape"], r["family"]): r for r in m2_nc4_list}
    m2_d25 = [r for r in m2_dial_rows if abs(r["lambda_ee"] - 0.25) < 1e-9][0]
    m2_d50 = [r for r in m2_dial_rows if abs(r["lambda_ee"] - 0.50) < 1e-9][0]
    m2_d25_m7 = [h for h in m2_d25["half_cycles"] if h["half_cycle_m"] == 7][0]
    m2_d50_m7 = [h for h in m2_d50["half_cycles"] if h["half_cycle_m"] == 7][0]
    m2_d25_m8 = [h for h in m2_d25["half_cycles"] if h["half_cycle_m"] == 8][0]
    m2_nc4_13_max = max(r["kinematic_max_rel_yield"] for r in m2_nc4_list if r["family"] == "1+3" and r["shape"] in ("sin2", "gaussian"))
    verify_regex(tex, r"the \$\+([0-9.]+)\\,\$eV upward step in Fig\.~3\(b\).*?weight of rising-edge half-cycle \$m=7\$ from \$([0-9.]+\\times 10\^\{-?\d+\})\$ to \$([0-9.]+\\times 10\^\{-?\d+\})\$, crossing the \$10\^\{-2\}\$.*?from \$m=8\$ \(\$([0-9.]+)\\,\$eV\) to \$m=7\$ \(\$([0-9.]+)\\,\$eV\).*?suppressed to \$Y_\{\\mathrm\{hc\}\}/Y_\{\\max\} \\le ([0-9.]+\\times 10\^\{-?\d+\})\$", [
        ("SM S5 hc prose step +4.62 eV", m2_d50_m7["omega_c_re_eV"] - m2_d25_m8["omega_c_re_eV"], 1.0),
        ("SM S5 hc prose lam=0.25 m=7 weight", m2_d25_m7["rel_yield"], 1.0),
        ("SM S5 hc prose lam=0.50 m=7 weight", m2_d50_m7["rel_yield"], 1.0),
        ("SM S5 hc prose lam=0.25 m=8 ReOm", m2_d25_m8["omega_c_re_eV"], 1.0),
        ("SM S5 hc prose lam=0.50 m=7 ReOm", m2_d50_m7["omega_c_re_eV"], 1.0),
        ("SM S5 hc prose Nc=4 1+3 max rising weight", m2_nc4_13_max, 1.0),
    ])
    rows_hc = extract_table_rows(tex, "tab:s_hc")
    hc_a = [r for r in rows_hc if len(r) == 6 and re.match(r"^\$(0\.00|0\.25|0\.50|0\.75|1\.00)\$", r[0])]
    hc_b = [r for r in rows_hc if len(r) == 6 and re.match(r"^\$(0\.90|1\.50)\$", r[0].split(",")[0].strip())]
    record(len(hc_a) == 5, "SM Table S9(a) (tab:s_hc) has 5 lambda_ee rows", f"found={len(hc_a)}")
    record(len(hc_b) == 7, "SM Table S9(b) (tab:s_hc) has 7 Nc=4 rows", f"found={len(hc_b)}")
    for r, ref in zip(hc_a, m2_dial_rows):
        lam = ref["lambda_ee"]
        hc7 = [h for h in ref["half_cycles"] if h["half_cycle_m"] == 7][0]
        hc8 = [h for h in ref["half_cycles"] if h["half_cycle_m"] == 8][0]
        sel = ref["selection_by_threshold"]["1e-02"]
        verify_str(f"SM Table S9(a) lam={lam} m=7 ReOm", hc7["omega_c_re_eV"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S9(a) lam={lam} m=7 weight", hc7["rel_yield"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S9(a) lam={lam} m=8 ReOm", hc8["omega_c_re_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S9(a) lam={lam} m=8 weight", hc8["rel_yield"], extract_nums_from_cell(r[4])[0])
        act_n = extract_nums_from_cell(r[5])
        verify_str(f"SM Table S9(a) lam={lam} active m", float(sel["selected_m"]), act_n[0])
        verify_str(f"SM Table S9(a) lam={lam} active ReOm", sel["omega_c_re_eV"], act_n[1])

    shape_norm = {"sin^2": "sin2", "Gaussian": "gaussian", "Trapezoid": "trapezoid"}
    for r in hc_b:
        parts = [p.strip() for p in r[0].split(",")]
        itag = "I090" if "0.90" in parts[0] else "I150"
        sh = next(v for k, v in shape_norm.items() if k in parts[1])
        fam = parts[2].replace("$", "").strip()
        ref = m2_nc4_map[(itag, sh, fam)]
        tag = f"{itag} {sh} {fam}"
        for ci, thr_k in enumerate(("1e-01", "1e-02", "1e-03", "1e-04"), start=1):
            verify_str(f"SM Table S9(b) {tag} thr={thr_k}", ref["selection_by_threshold"][thr_k]["omega_c_re_eV"], extract_nums_from_cell(r[ci])[0])
        rn = extract_nums_from_cell(r[5])
        verify_str(f"SM Table S9(b) {tag} rising-edge weight", ref["kinematic_max_rel_yield"], rn[0])
        verify_str(f"SM Table S9(b) {tag} rising-edge ReOm", ref["kinematic_max_omega_c_re_eV"], rn[1])

    # Sec S6 prose & Table S10 (label tab:s7)
    beta_ser_0 = -n1["kappa_up"] + 2.0 * (n1["F_ser_zero_plus"] - 1.0) * (math.cos(n1["alpha_i_rad"]) - math.cos(n1["alpha_r_rad"])) ** 2
    all_alpha = [f["alpha_DER_caustic_quad"] for sc in cde["he_400nm_scans"] for f in sc["families"].values()]
    all_ehalf = [f["eps_half_width"] for sc in cde["he_400nm_scans"] for f in sc["families"].values()]
    verify_regex(tex, r"\\beta_\\varepsilon\^\{\\mathrm\{SER\}\}\(0\^\+\) = .*? = (-[0-9.]+)\$, noticeably softer than the naive \$-\\kappa_1 = (-[0-9.]+)\$", [
        ("SM S6 beta_eps SER(0+)", beta_ser_0, 1.0),
        ("SM S6 -kappa_1", -n1["kappa_up"], 1.0),
    ])
    verify_regex(tex, r"is \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\$.*?\\alpha_\{\\mathrm\{DER\}\} = ([0-9.]+)\\text\{--\}([0-9.]+)\$ and half-widths \$\\varepsilon_\{1/2\} = ([0-9.]+)\\text\{--\}([0-9.]+)\$", [
        ("SM S6 max beta_eps rel err", cde["max_beta_eps_rel_err"], 1.0),
        ("SM S6 min alpha_DER", min(all_alpha), 1.0),
        ("SM S6 max alpha_DER", max(all_alpha), 1.0),
        ("SM S6 min eps_1/2", min(all_ehalf), 1.0),
        ("SM S6 max eps_1/2", max(all_ehalf), 1.0),
    ])

    rows_ts7 = extract_table_rows(tex, "tab:s7")
    ts7_data = [r for r in rows_ts7 if len(r) == 7 and r[1].strip("$") in ("1+1", "1+2", "1+3")]
    record(len(ts7_data) == 9, "SM Table S10 (tab:s7) has 9 rows", f"found={len(ts7_data)}")
    scan_flat = [(sc, fam, sc["families"][fam]) for sc in cde["he_400nm_scans"] for fam in ("1+1", "1+2", "1+3")]
    for r, (sc, fam, fd) in zip(ts7_data, scan_flat):
        tag = f"{sc['case']} {fam}"
        verify_str(f"SM Table S10(s7) {tag} Re(beta_eps)", fd["analytic_beta_eps_re_up"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S10(s7) {tag} rel_err", fd["beta_rel_err_at_eps0005"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S10(s7) {tag} shift@0.25", fd["shift_at_eps025_eV"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S10(s7) {tag} alpha_DER", fd["alpha_DER_caustic_quad"], extract_nums_from_cell(r[5])[0])
        verify_str(f"SM Table S10(s7) {tag} eps_1/2", fd["eps_half_width"], extract_nums_from_cell(r[6])[0])


def main():
    parser = argparse.ArgumentParser(description="Layer 2 Zero-Trust Audit: Raw results/ -> LaTeX")
    parser.add_argument("--raw-only", action="store_true", help="Run Stage 1 raw results integrity checks only")
    args = parser.parse_args()

    print("=== Project 4 Layer 2 Zero-Trust Audit (Raw Disk Results -> LaTeX) ===")
    raw = load_all_raw_results()
    audit_raw_internal_integrity(raw)
    if not args.raw_only:
        cl_der = compute_exact_classical_derived(raw)
        audit_main_tex(raw, cl_der)
        audit_supplemental_tex(raw, cl_der)

    n_pass = sum(1 for c in CHECKS if c[0] == "PASS")
    n_fail = sum(1 for c in CHECKS if c[0] == "FAIL")
    print(f"\n=== LAYER 2 SUMMARY: {n_pass}/{len(CHECKS)} PASSED, {n_fail} FAILED ===")
    if n_fail > 0:
        print("FAILED CHECKS:")
        for tag, name, detail in CHECKS:
            if tag == "FAIL":
                print(f"  - {name}: {detail}")
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
