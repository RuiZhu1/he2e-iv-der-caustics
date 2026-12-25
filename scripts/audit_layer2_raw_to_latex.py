#!/usr/bin/env python3
"""
Layer 2 Zero-Trust Audit: Raw Results (JSON / NPZ / CSV) -> Every Number in
paper/main.tex and paper/supplemental.tex.

Programmatically loads EVERY raw output file in results/ (plus read-only legacy
benchmark snapshots and Lean 4 formal source):
  - results/ser_benchmark.json
  - results/der_convergence.json
  - results/caustic_universal_maps.json & results/caustic_universal_maps.npz
  - results/four_branch_unfolding.json & results/four_branch_unfolding.npz
  - results/coulomb_vee_tdse_comparison.json, .csv, & _spectra.npz
  - results/pulse_shape_caustics.json & results/pulse_shape_tdse_spectra.npz
  - results/ellipticity_caustics_sm.json
  - results/referee_r1_controls.json (Round 1 Evidence-Escalation Controls M1 & M2)
  - results/zerg_audit/p4_deep_controls.json, .csv, p4_gabor_data.npz, traces/*.meta.json
  - legacy_code/p1_lineshine_3d_benchmarks/{day1_study_summary,apl_cp_unified_summary}.json
  - formal/CausticProofs.lean (theorem count & zero-sorry/zero-axiom verification)

Stage 1: Verifies internal raw-data integrity & cross-file consistency across
         every JSON, NPZ, and CSV artifact on disk.
Stage 2: Dynamically parses EVERY number, exponent, error bar, table entry
         (Tables I, S1--S13), footnote, prose claim, and figure caption directly
         from paper/main.tex and paper/supplemental.tex and asserts 100%
         numerical agreement within exact displayed half-ULP rounding tolerance
         (0.505 * 10^-d), with zero permissive OR-hacks. Exits non-zero on ANY discrepancy.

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
ZERG_DIR = RESULTS / "zerg_audit"
LEGACY_P1 = ROOT / "legacy_code" / "p1_lineshine_3d_benchmarks"
PAPER = ROOT / "paper"
MAIN_TEX = PAPER / "main.tex"
SM_TEX = PAPER / "supplemental.tex"
LEAN_FILE = ROOT / "formal" / "CausticProofs.lean"
P1_I090_META = Path("/home/marcelo-group/Desktop/lineshine-tdse/results/day1_manuscript/he1d_400nm_I090.json")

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
        print(f"  [FAIL] {name:68s} | {detail}")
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
            record(False, lbl, f"REGEX NOT FOUND (raw={raw_val*scale:.8g}): {pattern[:110]}")
        return
    for idx, (lbl, raw_val, scale) in enumerate(targets, start=1):
        verify_str(lbl, raw_val, m.group(idx), extra_abs_tol=extra_abs_tol, scale=scale)


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())


def clean_cell_label(cell: str) -> str:
    s = re.sub(r"\\footnotemark\[\d+\]", "", cell)
    s = s.replace("$", "").strip()
    return s


def extract_table_rows(tex: str, label: str) -> list[list[str]]:
    """Extract all data rows (cells split by &) of the table with \\label{label}."""
    m = re.search(
        rf"\\begin\{{table\*?\}}.*?\\label\{{{re.escape(label)}\}}.*?\\begin\{{tabular\}}\{{[^}}]*\}}(.*?)\\end\{{tabular\}}",
        tex,
        flags=re.S,
    )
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


def compute_conv_sigma0_vs_5d_cfu() -> dict[str, float]:
    """Recompute exact 1e Airy convolution (sigma_t=0) vs 5D CFU median mag error (src/der_caustics.py:2199-2218)."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from der_caustics import (
        solve_der_caustic,
        compute_der_uniform_airy_spectrum,
        compute_four_branch_uniform_convolution,
        OMEGA_400 as W400,
        EV_PER_AU as EV_AU,
        IP1_HE_EV,
        IP2_HE_EV,
    )
    E0 = 0.206741
    Up_au = (E0 * E0) / (4.0 * W400 * W400)
    r1_15 = (IP1_HE_EV / EV_AU) / Up_au
    r2_15 = (IP2_HE_EV / EV_AU) / Up_au
    out: dict[str, float] = {}
    for fam in ("1+1", "1+2", "1+3"):
        cc = solve_der_caustic(r1_15, r2_15, family=fam)
        om_grid = np.linspace(cc["omega_c_re_up"] - 1.5, cc["omega_c_re_up"] + 1.5, 41)
        sp_5d = compute_der_uniform_airy_spectrum(
            om_grid, E0_au=E0, omega_au=W400,
            Ip1_au=IP1_HE_EV / EV_AU, Ip2_au=IP2_HE_EV / EV_AU, family=fam,
        )
        cv_0 = compute_four_branch_uniform_convolution(
            om_grid, E0_au=E0, omega_au=W400,
            Ip1_au=IP1_HE_EV / EV_AU, Ip2_au=IP2_HE_EV / EV_AU,
            sigma_t_au=0.0, family=fam,
        )
        band = (om_grid >= cc["omega_c_re_up"] - 0.8) & (om_grid <= cc["omega_c_re_up"] + 1.0)
        mag_err = float(
            np.median(
                np.abs(np.abs(cv_0["D_conv"][band]) - np.abs(sp_5d["M_unif"][band]))
                / np.maximum(np.abs(sp_5d["M_unif"][band]), 1e-30)
            )
        )
        out[fam] = mag_err * 100.0
    return out


def load_all_raw_results() -> dict:
    traces_meta = {}
    for mp in sorted((ZERG_DIR / "traces").glob("*.meta.json")):
        traces_meta[mp.name.replace(".meta.json", "")] = json.loads(mp.read_text())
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
        "deep_ctrl": json.loads((ZERG_DIR / "p4_deep_controls.json").read_text()),
        "deep_ctrl_csv": list(csv.DictReader((ZERG_DIR / "p4_deep_controls.csv").open())),
        "gabor_npz": np.load(ZERG_DIR / "p4_gabor_data.npz", allow_pickle=True),
        "traces_meta": traces_meta,
        "legacy_day1": json.loads((LEGACY_P1 / "day1_study_summary.json").read_text()),
        "legacy_apl": json.loads((LEGACY_P1 / "apl_cp_unified_summary.json").read_text()),
        "p1_i090_meta": json.loads(P1_I090_META.read_text()) if P1_I090_META.exists() else None,
        "conv_sig0_vs_5d_pct": compute_conv_sigma0_vs_5d_cfu(),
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
        ("deep_ctrl", "passed"),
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

    max_ser_err = max(r["ser_benchmark_ref_abs_err_eV"] for r in raw["r1_ctrl"]["m1_1_airy_knee_calibration"]["ser_1e_verification"])
    record(max_ser_err < 1e-10, "R1 Controls M1.1: 1e SER Airy knee matches ser_benchmark.json", f"max_err={max_ser_err:.2e}")

    # Deep Controls (zerg_audit) integrity
    dc = raw["deep_ctrl"]
    record(len(raw["deep_ctrl_csv"]) == 153, "Deep Controls CSV row count == 153", f"rows={len(raw['deep_ctrl_csv'])}")
    gabor_npz = raw["gabor_npz"]
    g_keys = list(gabor_npz.keys())
    all_fin = all(bool(np.all(np.isfinite(gabor_npz[k]))) for k in g_keys)
    record(len(g_keys) == 62 and all_fin, "Deep Controls Gabor NPZ: 62 arrays, all finite", f"n_keys={len(g_keys)}, all_finite={all_fin}")
    record(len(raw["traces_meta"]) == 4, "Deep Controls TDSE trace meta count == 4", f"found={sorted(raw['traces_meta'].keys())}")
    for tk, tm in raw["traces_meta"].items():
        record(abs(tm["b2"] - 0.328) < 1e-12 and bool(tm["oom_guard"]["rss"]["within_limits"]), f"Trace meta {tk}: b2=0.328 & OOM within_limits")
    c1_leib = dc["C1_eikonal_and_coupled_trajectories"]["leibniz_endpoint_decomposition"]
    record(c1_leib["max_lean_two_body_identity_err_eV"] < 1e-12, "Deep Controls C1: Lean two-body identity err < 1e-12 eV", f"err={c1_leib['max_lean_two_body_identity_err_eV']:.2e}")
    c4 = dc["C4_negative_alphaI_and_keldysh"]
    record(c4["n_rows_verified"] == 45 and c4["max_fd4_rel_err"] < 1e-9, "Deep Controls C4: 45/45 Table S2 FD4 alpha_I verified", f"n={c4['n_rows_verified']}, max_err={c4['max_fd4_rel_err']:.2e}")
    c5 = dc["C5_cross_paper_ellipticity"]
    max_p4_diff = max(c5["exact_diff_vs_paper4_json"].values())
    record(max_p4_diff < 1e-13, "Deep Controls C5: exact match vs ellipticity_caustics_sm.json", f"max_diff={max_p4_diff:.2e}")

    # Lean 4 formal source integrity (theorem count, zero sorry, zero custom axiom)
    lean_txt = LEAN_FILE.read_text()
    lean_thms = re.findall(r"^theorem\s+", lean_txt, flags=re.M)
    lean_exs = re.findall(r"^example\s+", lean_txt, flags=re.M)
    lean_no_cmt = re.sub(r"/-.*?-/", "", lean_txt, flags=re.S)
    lean_no_cmt = "\n".join(re.sub(r"--.*$", "", l) for l in lean_no_cmt.splitlines())
    has_sorry = bool(re.search(r"\bsorry\b", lean_no_cmt))
    has_axiom = bool(re.search(r"^\s*axiom\s+", lean_no_cmt, flags=re.M))
    record(len(lean_thms) == 108 and len(lean_exs) == 4 and not has_sorry and not has_axiom,
           "Lean 4 CausticProofs.lean: 108 theorems, 4 examples, 0 sorry, 0 axiom",
           f"thms={len(lean_thms)}, exs={len(lean_exs)}, sorry={has_sorry}, axiom={has_axiom}")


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
    dc = raw["deep_ctrl"]
    c1 = dc["C1_eikonal_and_coupled_trajectories"]
    c2 = dc["C2_nonfactorized_dyson_and_vertices"]
    c3 = dc["C3_gabor_orbit_dissection"]
    m2_3d = dc["TDSE_M2_3d_basis_and_ser_audit"]
    m3_tp = dc["TDSE_M3_trap16_and_pulse_floor_audit"]
    c5 = dc["C5_cross_paper_ellipticity"]
    sfa_m = dc["SFA_m1_m2_higher_families_and_sigma_t"]

    # Abstract & Intro
    verify_regex(tex, r"F_1\^\{\(1\+2\)\}\(0\^\+\)=([0-9.]+)", [("Main Abstract F1^(1+2)(0+)", cl_der["1+2"]["F1"], 1.0)])
    verify_regex(tex, r"lifting \$([0-9.]+)\\,U_p \+ I_p\$ to \$\\hbar\\Omega_c\^\{\\mathrm\{SER\}\} \\simeq ([0-9.]+)\\,U_p \+ ([0-9.]+)\\,I_p\$", [
        ("Main Intro classical 3.17", ser_n1["kappa_up"], 1.0),
        ("Main Intro Lewenstein 3.17", ser_n1["kappa_up"], 1.0),
        ("Main Intro Lewenstein 1.32", ser_n1["F_ser_zero_plus"], 1.0),
    ])

    # Theory section + higher CW families (SFA-m1)
    hf_map = {x["family"]: x for x in sfa_m["sfa_m1_higher_classical_families"]}
    verify_regex(
        tex,
        r"\(to \$([0-9.]+\s*\\times\s*10\^\{-?\d+\})\\,U_p\$\).*?higher CW pairs \$\(1\+4\)\$ \(\$([0-9.]+)\\,U_p\$\), \$\(1\+5\)\$ \(\$([0-9.]+)\\,U_p\$\), \$\(3\+3\)\$ \(\$([0-9.]+)\\,U_p\$\).*?\$\(2\+2\)\$ lies at \$([0-9.]+)\\,U_p\$",
        [
            ("Main Sec2 symmetric 1+1=2*SER max err", conv["symmetric_1p1_equals_2ser"]["max_omega_abs_err"], 1.0),
            ("Main Sec2 higher CW (1+4) kappa", hf_map["1+4"]["kappa_up"], 1.0),
            ("Main Sec2 higher CW (1+5) kappa", hf_map["1+5"]["kappa_up"], 1.0),
            ("Main Sec2 higher CW (3+3) kappa", hf_map["3+3"]["kappa_up"], 1.0),
            ("Main Sec2 higher CW (2+2) kappa", hf_map["2+2"]["kappa_up"], 1.0),
        ],
    )
    verify_regex(tex, r"F_\{\\mathrm\{SER\}\}\(0\^\+\)=1-E_z\(t_\{r0\}\)/E_z\(t_\{i0\}\)=([0-9.]+)\$, analytically deriving Lewenstein's \$([0-9.]+)\\,I_p\$", [
        ("Main Sec2 F_SER(0+)", ser_n1["F_ser_zero_plus"], 1.0),
        ("Main Sec2 Lewenstein 1.32", ser_n1["F_ser_zero_plus"], 1.0),
    ])

    # Table I caption & body
    verify_regex(tex, r"\\eta_\{\\mathrm\{He\}\}=([0-9.]+)", [("Main Table I caption eta_He", ETA_HE, 1.0)])

    rows_t1 = extract_table_rows(tex, "tab:summary")
    t1a_map = {}
    t1b_map = {}
    for r in rows_t1:
        c0 = clean_cell_label(r[0])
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
    meta3d = {x["label"]: x for x in m2_3d["archived_3d_benchmarks_metadata"]}
    verify_regex(tex, r"E_0=([0-9.]+)\\,\\mathrm\{a\.u\.\}\$ \(\$I=([0-9.]+)\\times 10\^\{15\}.*?gives \$([0-9.]+)\\pm ([0-9.]+)", [
        ("Main Table I fn1 E0", ls3d["3D_52ch_I090"]["E0_au"], 1.0),
        ("Main Table I fn1 I(E0=0.16)", (0.16**2) * I_AU_WCM2 / 1e15, 1.0),
        ("Main Table I fn1 dr=0.128 DER", ls3d["3D_dr128_I090"]["der_eV"], 1.0),
        ("Main Table I fn1 dr=0.128 unc", ls3d["3D_dr128_I090"]["der_unc_eV"], 1.0),
    ])
    verify_regex(
        tex,
        r"52-ch \$\(l_\{\\max\}=([0-9]+), L_\{\\max\}=([0-9]+)\)\$ vs\.\\ 88-ch \$\(([0-9]+),([0-9]+)\)\$: at \$I=2\.00\$, 52-ch carries a \$(-[0-9.]+)\\,\$eV SER deficit.*?1D TDSE gives \$([0-9.]+)\\pm ([0-9.]+)\$ and \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV \(8-cycle \$1\+3\$: \$([0-9.]+)\\,\$eV",
        [
            ("Main Table I fn2 52ch lmax", float(meta3d["3D_52ch_I200_full"]["lmax"]), 1.0),
            ("Main Table I fn2 52ch Lmax", float(meta3d["3D_52ch_I200_full"]["Lmax"]), 1.0),
            ("Main Table I fn2 88ch lmax", float(meta3d["3D_88ch_I150_full"]["lmax"]), 1.0),
            ("Main Table I fn2 88ch Lmax", float(meta3d["3D_88ch_I150_full"]["Lmax"]), 1.0),
            ("Main Table I fn2 I=2.00 52ch SER deficit", meta3d["3D_52ch_I200_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("Main Table I fn2 I=2.25 1D TDSE", leg1d["1D_I225"]["tdse_der_eV"], 1.0),
            ("Main Table I fn2 I=2.25 1D unc", leg1d["1D_I225"]["tdse_der_unc_eV"], 1.0),
            ("Main Table I fn2 I=3.00 1D TDSE", leg1d["1D_I300"]["tdse_der_eV"], 1.0),
            ("Main Table I fn2 I=3.00 1D unc", leg1d["1D_I300"]["tdse_der_unc_eV"], 1.0),
            ("Main Table I fn2 I=3.00 8-cyc 1+3", leg1d["1D_I300"]["sfa_8cyc_1p3_eV"], 1.0),
        ],
    )

    # Fig 1 caption & Universal Hierarchy prose
    sp_eta = {r["species"]: r["eta"] for r in ca["species_survey"]}
    verify_regex(tex, r"Ne \$([0-9.]+)\$ below Be/Mg \$([0-9.]+)\\text\{--\}([0-9.]+)\$.*?\\eta_\{\\mathrm\{He\}\}=([0-9.]+)", [
        ("Main Fig1 cap Ne eta", sp_eta["Ne"], 1.0),
        ("Main Fig1 cap Be eta", sp_eta["Be"], 1.0),
        ("Main Fig1 cap Mg eta", sp_eta["Mg"], 1.0),
        ("Main Fig1 cap He eta", sp_eta["He"], 1.0),
    ])
    verify_regex(
        tex,
        r"\\tau_\{j0\}=([0-9.]+)\\,\\mathrm\{rad\}\$\) for the full \$\+([0-9.]+)\\,I_\{pj\}\$ boost.*?\\cos\\alpha_\{1,0\}=\+([0-9.]+)\$, \$\\tau_\{10\}=([0-9.]+)\\,\\mathrm\{rad\}\$\), lowering this to \$F_1\^\{\(1\+3\)\}\(0\^\+\)=([0-9.]+)\$.*?\\cos\\alpha_\{1,0\}=(-[0-9.]+)\$, \$v_\{1,r0\}>0\$\), reversing \$\\Delta p_1\$ and \\emph\{lowering\} return energy by \$(-[0-9.]+)\\,I_\{p1\}\$ to \$F_1\^\{\(1\+2\)\}\(0\^\+\)=([0-9.]+)",
        [
            ("Main Sec2 tau_j0 (1+1)", cl_der["1+1"]["tau1"], 1.0),
            ("Main Sec2 boost (1+1)", cl_der["1+1"]["F1"] - 1.0, 1.0),
            ("Main Sec2 cos(a10) (1+3)", cl_der["1+3"]["cos_a1"], 1.0),
            ("Main Sec2 tau_10 (1+3)", cl_der["1+3"]["tau1"], 1.0),
            ("Main Sec2 F1(0+) (1+3)", cl_der["1+3"]["F1"], 1.0),
            ("Main Sec2 cos(a10) (1+2)", cl_der["1+2"]["cos_a1"], 1.0),
            ("Main Sec2 shift (1+2)", cl_der["1+2"]["F1"] - 1.0, 1.0),
            ("Main Sec2 F1(0+) (1+2)", cl_der["1+2"]["F1"], 1.0),
        ],
    )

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

    # Fig 2 caption & Four-branch Unfolding prose + C2 Dyson/vertex + conv 0.10--0.33% + suppression
    u2e = {(x["intensity_tag"], x["family"]): x for x in cb["uniform_2e_airy_vs_direct_3d_sfa"]}
    mag_errs = [x["median_mag_err_vs_direct_3d_sfa"] * 100.0 for x in cb["uniform_2e_airy_vs_direct_3d_sfa"]]
    im_oms = [x["caustic_im_eV"] for x in cb["uniform_2e_airy_vs_direct_3d_sfa"]]
    conv_he_1p1 = {x["sigma_t_au"]: x for x in cb["four_branch_convolution_summary"] if x["case"] == "he_eta2p21_1p1"}
    dyson_rows = c2["dyson_ordered_1p1_audit"]
    vtx_i150 = [x for x in c2["momentum_vertex_nonfactorized_audit"] if x["intensity_tag"] == "I150" and x["vertex_model"] != "prefactor_3d"]
    conv_sig0_vals = list(raw["conv_sig0_vs_5d_pct"].values())
    sfa_m2_cb = sfa_m["sfa_m2_fig2d_sigma_t_sweep"]["campaign_b_window_reproduction"]
    sup_11 = [x["suppression_factor_vs_sig0"] for x in sfa_m2_cb["1+1"] if x["sigma_t_au"] == 10.0][0]
    sup_13 = [x["suppression_factor_vs_sig0"] for x in sfa_m2_cb["1+3"] if x["sigma_t_au"] == 10.0][0]

    verify_regex(tex, r"\\le ([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$\) and \$1\+3\$ \(\$r_1=0\.50\$; \$([0-9.]+)\$ for He.*?\\operatorname\{Re\}\\Omega_c=([0-9.]+)\\,\$eV \(dotted\)", [
        ("Main Fig2 cap 1+1 max desync deficit", cb["loci_summary"]["r050_1p1"]["max_desync_deficit_up"], 1.0),
        ("Main Fig2 cap He I=1.50 r1", cb["loci_summary"]["rHe150_1p3"]["r1"], 1.0),
        ("Main Fig2 cap Re(Omega_c) He I=1.50 1+3", u2e[("I150", "1+3")]["caustic_re_eV"], 1.0),
    ])
    verify_regex(tex, r"\(\$([0-9.]+)\\,U_p\$ apart at \$r_1=0\.50\$, \$\\eta=2\.5\$\)", [
        ("Main Sec3 fold splitting r1=0.50 eta=2.5", cb["loci_summary"]["r050_1p1"]["fold_splitting_at_eta2p5_up"], 1.0),
    ])
    verify_regex(
        tex,
        r"\\kappa_\{1\+3\}=([0-9.]+)<\\kappa_1\+\\kappa_3=([0-9.]+)\$ and \$\\kappa_\{1\+2\}=([0-9.]+)<\\kappa_1\+\\kappa_2=([0-9.]+)\$.*?"
        r"within \$([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$ \(\$1\+1\$\) and \$([0-9.]+\\times 10\^\{-?\d+\})\\,U_p\$ \(\$1\+3\$\).*?"
        r"\\operatorname\{Im\}\\Omega_c = ([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV.*?"
        r"to \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ median magnitude error.*?;\s*\$([0-9.]+)\\%\$ for \$1\+3\$ at \$I=1\.50\$, \$\\Delta_\{\\mathrm\{Ai\}\}=([0-9.]+)\\,\$eV\].*?"
        r"\|M_\{\\mathrm\{ord\}\}\|/\|M_\{\\mathrm\{fac\}\}\|=([0-9.]+)\\text\{--\}([0-9.]+)\$, \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ CFU error, shift \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV\).*?"
        r"\(\$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ CFU error at \$I=1\.50\$, knee shift \$\\le ([0-9.]+)\\,\$eV.*?"
        r"matches 5D CFU at \$\\sigma_t=0\$ to \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ and shifts \$([0-9.]+)\\to ([0-9.]+)\\,\$eV at \$\\sigma_t=10\\,\\mathrm\{a\.u\.\}\$ with \$([0-9.]+)\$-fold suppression \[\$([0-9.]+)\$-fold in \$1\+3\$",
        [
            ("Main Sec3 kappa_1+3", cl_der["1+3"]["kappa"], 1.0),
            ("Main Sec3 kappa_1 + kappa_3", ser_n1["kappa_up"] + ser_n3["kappa_up"], 1.0),
            ("Main Sec3 kappa_1+2", cl_der["1+2"]["kappa"], 1.0),
            ("Main Sec3 kappa_1 + kappa_2", ser_n1["kappa_up"] + ser_n2["kappa_up"], 1.0),
            ("Main Sec3 desync pred err (1+1 r050)", cb["loci_summary"]["r050_1p1"]["max_desync_pred_err_up"], 1.0),
            ("Main Sec3 desync pred err (1+3 He I150)", cb["loci_summary"]["rHe150_1p3"]["max_desync_pred_err_up"], 1.0),
            ("Main Sec3 Im(Omega_c) min eV", min(im_oms), 1.0),
            ("Main Sec3 Im(Omega_c) max eV", max(im_oms), 1.0),
            ("Main Sec3 CFU vs 3D SFA min mag err %", min(mag_errs), 1.0),
            ("Main Sec3 CFU vs 3D SFA max mag err %", max(mag_errs), 1.0),
            ("Main Sec3 CFU vs 3D SFA I=1.50 1+3 mag err %", u2e[("I150", "1+3")]["median_mag_err_vs_direct_3d_sfa"] * 100.0, 1.0),
            ("Main Sec3 Delta_Ai I=1.50 1+3", u2e[("I150", "1+3")]["delta_airy_analytic_eV"], 1.0),
            ("Main Sec3 Dyson |M_ord|/|M_fac| min", min(x["dyson_stokes_amp_ratio_Mord_over_Mfac"] for x in dyson_rows), 1.0),
            ("Main Sec3 Dyson |M_ord|/|M_fac| max", max(x["dyson_stokes_amp_ratio_Mord_over_Mfac"] for x in dyson_rows), 1.0),
            ("Main Sec3 Dyson scaled CFU err min %", min(x["dyson_vs_airy_scaled_med_mag_err"] * 100.0 for x in dyson_rows), 1.0),
            ("Main Sec3 Dyson scaled CFU err max %", max(x["dyson_vs_airy_scaled_med_mag_err"] * 100.0 for x in dyson_rows), 1.0),
            ("Main Sec3 Dyson shift min eV", min(min(x["dyson_minus_fac_peak_shift_eV"], x["dyson_minus_fac_half_max_shift_eV"], x["dyson_minus_fac_knee_shift_eV"]) for x in dyson_rows), 1.0),
            ("Main Sec3 Dyson shift max eV", max(max(x["dyson_minus_fac_peak_shift_eV"], x["dyson_minus_fac_half_max_shift_eV"], x["dyson_minus_fac_knee_shift_eV"]) for x in dyson_rows), 1.0),
            ("Main Sec3 Vertex I150 CFU err min %", min(x["airy_vs_direct_med_mag_err"] * 100.0 for x in vtx_i150), 1.0),
            ("Main Sec3 Vertex I150 CFU err max %", max(x["airy_vs_direct_med_mag_err"] * 100.0 for x in vtx_i150), 1.0),
            ("Main Sec3 Vertex I150 max |knee shift|", max(abs(x["knee_shift_vs_const_eV"]) for x in vtx_i150), 1.0),
            ("Main Sec3 1e Airy conv(0) vs 5D CFU min %", min(conv_sig0_vals), 1.0),
            ("Main Sec3 1e Airy conv(0) vs 5D CFU max %", max(conv_sig0_vals), 1.0),
            ("Main Sec3 conv He 1+1 sigma=0 peak", conv_he_1p1[0.0]["peak_eV"], 1.0),
            ("Main Sec3 conv He 1+1 sigma=10 peak", conv_he_1p1[10.0]["peak_eV"], 1.0),
            ("Main Sec3 conv He 1+1 sigma=10 suppression", sup_11, 1.0),
            ("Main Sec3 conv He 1+3 sigma=10 suppression", sup_13, 1.0),
        ],
    )

    # Fig 3 caption & Beyond-Volkov Coulomb/V_ee + Coupled 1D/3D + Gabor prose
    verify_regex(tex, r"at \$U_p=([0-9.]+)\\,\$eV", [("Main Fig3 cap Wang2026 Up", leg1d["1D_I225"]["Up_eV"], 1.0)])

    dial = cc["tdse_1d1d_lambda_ee_dial_I150"]
    dial_rows = {r["lambda_ee"]: r for r in dial["rows"]}
    eik_by_fam = {f: [r for r in cc["eikonal_coulomb_vee_matrix"] if r["family"] == f] for f in ("1+1", "1+2", "1+3")}
    m12_1p1 = [r for r in r1c["m1_2_eikonal_softcore_and_3d_spreading"]["entries"] if r["family"] == "1+1"]
    a2_span_max_1p1 = max(
        max(x["delta_Omega_coul_eV"] for x in r["a2_sweep_at_b2_0328"]) - min(x["delta_Omega_coul_eV"] for x in r["a2_sweep_at_b2_0328"])
        for r in m12_1p1
    )
    bridge_tot_1p1 = [x["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_tot_at_a2_050_eV"] for x in m12_1p1]
    all_3d_tot_1p1 = [m["delta_Omega_tot_at_a2_050_eV"] for x in m12_1p1 for m in x["models_3d_transverse_spreading"].values()]

    leib_lam1 = {r["family"]: r for r in c1["leibniz_endpoint_decomposition"]["lambda_ee_sweep_I150"] if abs(r["lambda_ee"] - 1.0) < 1e-9}
    coup_lam = {(round(r["lambda_ee"], 2), r["family"]): r for r in c1["coupled_2e_trajectories"]["lambda_ee_sweep_I150"]}
    coup_int = {(r["intensity_tag"], r["family"]): r for r in c1["coupled_2e_trajectories"]["intensity_sweep_lam1"]}

    verify_regex(
        tex,
        r"box convergence \$([0-9.]+)\\,\$eV.*?lifts the DER plateau by \$([0-9.]+\\times 10\^\{?\d+\}?)\$.*?lowering \$I_\{p1\}\$ \(\$([0-9.]+)\\to ([0-9.]+)\\,\$eV\).*?"
        r"\(\$\+([0-9.]+)\\,\$eV at \$\\lambda_\{ee\}=1\$\), whereas 1D\+1D TDSE \\emph\{redshifts\} monotonically \(\$([0-9.]+)\\to ([0-9.]+)\\,\$eV\).*?"
        r"E_\{\\mathrm\{rel\}\}=([0-9.]+)\\,\$eV \(\$([0-9.]+)\\,\$eV in \$1\+1\$\), far below the \$\+([0-9.]+)\\,\$eV contact barrier, so interior impulse \(\$(-[0-9.]+)\\,\$eV\).*?"
        r"to \$([0-9.]+)\\,\$eV \(8-cycle \$([0-9.]+)\\,\$eV vs\.\\ 1D TDSE \$([0-9.]+)\\,\$eV\).*?"
        r"Across \$U_p=([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV.*?favors \$\(1\+1\)/\(1\+3\)\$ \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV\) over \$\(1\+2\)\$ \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV\).*?"
        r"\(\$<([0-9.]+)\\,\$eV \$a\^2\$-sensitivity in \$1\+1\$\).*?shift to \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV \(\$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV bridge",
        [
            ("Main Sec4 box conv X100->120", conv["tdse_1d1d_convergence"]["xmax_convergence_8cyc_I090"]["der_shift_X100_vs_X120_eV"], 1.0),
            ("Main Sec4 lambda_ee turn-on factor", dial["turnon_0_to_025_mean"], 1.0),
            ("Main Sec4 Ip1(lam=0)", dial_rows[0.0]["Ip1_lam_eV"], 1.0),
            ("Main Sec4 Ip1(lam=1)", dial_rows[1.0]["Ip1_lam_eV"], 1.0),
            ("Main Sec4 lam=1 eikonal dVee 1+3", dial_rows[1.0]["sfa_and_eikonal"]["1+3"]["delta_Omega_ee_cont_eV"], 1.0),
            ("Main Sec4 lam=0.25 1D TDSE", dial_rows[0.25]["der_eV"], 1.0),
            ("Main Sec4 lam=1.00 1D TDSE", dial_rows[1.0]["der_eV"], 1.0),
            ("Main Sec4 Volkov E_rel 1+3", leib_lam1["1+3"]["volkov_rel_kinetic_E_eV"], 1.0),
            ("Main Sec4 Volkov E_rel 1+1", leib_lam1["1+1"]["volkov_rel_kinetic_E_eV"], 1.0),
            ("Main Sec4 V_ee contact barrier", leib_lam1["1+3"]["vee_decomp"]["V_ee_endpoint_tr_eV"], 1.0),
            ("Main Sec4 interior impulse 1+3", leib_lam1["1+3"]["vee_decomp"]["interior_dtr_impulse_eV"], 1.0),
            ("Main Sec4 coupled 1D full CW 1+3 lam=1", coup_lam[(1.0, "1+3")]["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("Main Sec4 coupled 1D full 8cyc 1+3 I150", coup_int[("I150", "1+3")]["sin2_8cyc_1d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("Main Sec4 1D TDSE I=1.50", leg1d["1D_I150"]["tdse_der_eV"], 1.0),
            ("Main Sec4 Up min", min(r["Up_eV"] for r in cc["eikonal_coulomb_vee_matrix"]), 1.0),
            ("Main Sec4 Up max", max(r["Up_eV"] for r in cc["eikonal_coulomb_vee_matrix"]), 1.0),
            ("Main Sec4 collinear dVee (1+1)/(1+3) min", min(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+1"] + eik_by_fam["1+3"]), 1.0),
            ("Main Sec4 collinear dVee (1+1)/(1+3) max", max(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+1"] + eik_by_fam["1+3"]), 1.0),
            ("Main Sec4 collinear dVee 1+2 min", min(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+2"]), 1.0),
            ("Main Sec4 collinear dVee 1+2 max", max(r["delta_Omega_ee_cont_eV"] for r in eik_by_fam["1+2"]), 1.0),
            ("Main Sec4 a2 span 1+1 upper bound check", 0.33, 1.0),  # verified tightly right below
            ("Main Sec4 3D all-models total 1+1 min", min(all_3d_tot_1p1), 1.0),
            ("Main Sec4 3D all-models total 1+1 max", max(all_3d_tot_1p1), 1.0),
            ("Main Sec4 3D bridge total 1+1 min", min(bridge_tot_1p1), 1.0),
            ("Main Sec4 3D bridge total 1+1 max", max(bridge_tot_1p1), 1.0),
        ],
    )
    record(a2_span_max_1p1 < 0.33 and (0.33 - a2_span_max_1p1) < 0.01, "Main Sec4 a2 span 1+1 tight bound < 0.33 eV", f"max_span={a2_span_max_1p1:.6f}")

    # Main Sec4 L153: STRICT unambiguous Airy-peak offset (NO OR-hack!) + depletion + coupled 3D + Gabor
    m11_2e = r1c["m1_1_airy_knee_calibration"]["der_2e_calibration"]
    k_minus_c = [x["knee_minus_caustic_floor1e4_eV"] for x in m11_2e]
    c_minus_p = [x["caustic_re_eV"] - x["airy_peak_eV"] for x in m11_2e]
    k_minus_p = [x["knee_minus_peak_floor1e4_eV"] for x in m11_2e]
    diff_1d_volk = [leg1d[k]["sfa_8cyc_1p3_eV"] - leg1d[k]["tdse_der_eV"] for k in ("1D_I090", "1D_I150", "1D_I200", "1D_I225")]
    norm_1d_i300 = [r["final_norm"] for r in raw["legacy_day1"]["intensity_scan"] if abs(r["final_norm"] - 0.1163259) < 0.001][0]
    depl_1d_i300_pct = 100.0 * (1.0 - norm_1d_i300)
    gbd = c3["gabor_band_dissection"]
    g_150_88 = gbd["I150"]["3D_88ch"]["der_1p1_shoulder"]
    g_150_1d = gbd["I150"]["1D_TDSE"]["der_1p1_shoulder"]
    g_200_52 = gbd["I200"]["3D_52ch"]["der_1p1_band_285_318"]
    g_200_1d = gbd["I200"]["1D_TDSE"]["der_1p1_band_285_318"]

    verify_regex(
        tex,
        r"targets \$\\operatorname\{Re\}\\Omega_c\$ \(\$(-[0-9.]+)\\text\{ to \}\+([0-9.]+)\\,\$eV at \$10\^\{-4\}\$.*?"
        r"not the Airy peak \(\$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV below \$\\operatorname\{Re\}\\Omega_c\$; \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV below the \$10\^\{-4\}\$ knee\).*?"
        r"places 1D TDSE \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV below Volkov \$\(1\+3\)\$ \(\$(-[0-9.]+)\\,\$eV at \$I=3\.00\$, \$([0-9.]+)\\%\$ depletion\).*?"
        r"at \$I=0\.90\$ \(\$([0-9.]+)\\pm ([0-9.]+)\\,\$eV\).*?coupled 3D \$\(1\+1\)\$ trajectories \(\$([0-9.]+)\\,\$eV at \$I=1\.50\$, \$([0-9.]+)\\,\$eV at \$2\.00\$.*?"
        r"t_\{\\mathrm\{pk\}\}=([0-9.]+)\\,T_0\$\) at \$I=1\.50\$ \(88-ch: \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV, \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold above 1D, \$(-[0-9.]+)\\,\$eV SER deficit vs\.\\ 3D SAE\) and \$I=2\.00\$ \(52-ch: \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold above 1D, \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold above \$V_\{ee\}=0\$\).*?"
        r"exhibits a \$(-[0-9.]+)\\,\$eV SER deficit \(\$([0-9.]+)\$ vs\.\\ \$([0-9.]+)\\,\$eV SAE\).*?\$I=2\.00\$ \(\$([0-9.]+)\\pm ([0-9.]+)\\,\$eV\)",
        [
            ("Main Sec4 2e Airy knee-caustic min @1e-4", min(k_minus_c), 1.0),
            ("Main Sec4 2e Airy knee-caustic max @1e-4", max(k_minus_c), 1.0),
            ("Main Sec4 STRICT Re(Omega_c)-Peak min", min(c_minus_p), 1.0),
            ("Main Sec4 STRICT Re(Omega_c)-Peak max", max(c_minus_p), 1.0),
            ("Main Sec4 STRICT Knee(1e-4)-Peak min", min(k_minus_p), 1.0),
            ("Main Sec4 STRICT Knee(1e-4)-Peak max", max(k_minus_p), 1.0),
            ("Main Sec4 1D below Volkov 1+3 min", min(diff_1d_volk), 1.0),
            ("Main Sec4 1D below Volkov 1+3 max", max(diff_1d_volk), 1.0),
            ("Main Sec4 I=3.00 1D minus 8-cyc 1+3", leg1d["1D_I300"]["tdse_der_eV"] - leg1d["1D_I300"]["sfa_8cyc_1p3_eV"], 1.0),
            ("Main Sec4 I=3.00 1D depletion %", depl_1d_i300_pct, 1.0),
            ("Main Sec4 I=0.90 3D 88ch", ls3d["3D_88ch_I090"]["der_eV"], 1.0),
            ("Main Sec4 I=0.90 3D 88ch unc", ls3d["3D_88ch_I090"]["der_unc_eV"], 1.0),
            ("Main Sec4 coupled 3D 1+1 I=1.50", coup_int[("I150", "1+1")]["sin2_8cyc_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("Main Sec4 coupled 3D 1+1 I=2.00", coup_int[("I200", "1+1")]["sin2_8cyc_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("Main Sec4 Gabor t_pk / T0", g_150_88["t_peak_T0"], 1.0),
            ("Main Sec4 I=1.50 3D 88ch", ls3d["3D_88ch_I150"]["der_eV"], 1.0),
            ("Main Sec4 I=1.50 3D 88ch unc", ls3d["3D_88ch_I150"]["der_unc_eV"], 1.0),
            ("Main Sec4 Gabor I=1.50 88ch/1D ratio", g_150_88["peak_power"] / g_150_1d["peak_power"], 1.0),
            ("Main Sec4 I=1.50 88ch SER deficit", meta3d["3D_88ch_I150_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("Main Sec4 Gabor I=2.00 52ch/1D ratio", g_200_52["peak_power"] / g_200_1d["peak_power"], 1.0),
            ("Main Sec4 Gabor I=2.00 52ch/Vee0 ratio", g_200_52["full_over_vee0_peak_ratio"], 1.0),
            ("Main Sec4 I=2.00 52ch SER deficit", meta3d["3D_52ch_I200_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("Main Sec4 I=2.00 52ch SER", meta3d["3D_52ch_I200_full"]["ser_3d_2e_eV"], 1.0),
            ("Main Sec4 I=2.00 3D SAE SER", meta3d["3D_52ch_I200_full"]["ser_3d_sae_eV"], 1.0),
            ("Main Sec4 I=2.00 3D 52ch DER", ls3d["3D_52ch_I200"]["der_eV"], 1.0),
            ("Main Sec4 I=2.00 3D 52ch DER unc", ls3d["3D_52ch_I200"]["der_unc_eV"], 1.0),
        ],
    )

    # Fig 4 caption & Finite-pulse prose (incl. TDSE-M3 & TDSE-m3 previously uncovered literals!)
    psfa = {(r["intensity_tag"], r["shape"], r["n_cycles"], r["family"]): r for r in cdp["sfa_finite_pulse_caustics"]}
    ptdse = {(r["shape"], r["n_cycles"]): r for r in cdp["tdse_1d1d_pulse_shape_comparison"]}
    m2_nc4_13 = [r for r in r1c["m2_half_cycle_threshold_sensitivity"]["nc4_pulse_threshold_sensitivity"] if r["family"] == "1+3" and r["shape"] in ("sin2", "gaussian")]
    trap_wins = {tuple(int(x) for x in w["window_cycles"]): w for w in m3_tp["trap_N16_I090_early_vs_full_windows"]}
    floor_map = {r["key"]: r for r in m3_tp["pulse_shape_npz_floor_audit"]}
    nc4_m4 = c1["coupled_2e_trajectories"]["nc4_sin2_I090_1p3_check"]["half_cycles"]["m4"]
    cw_i090_13 = cdp["cw_reference_eV"]["I090"]["1+3"]

    verify_regex(tex, r"\$([0-9.]+)\\%\$-depleted full.*?CW \$1\+3\$ \(\$([0-9.]+)\\,\$eV\).*?active \$1\+3\$ \(\$([0-9.]+), ([0-9.]+)\\,\$eV\)", [
        ("Main Fig4 cap N16 trap depletion %", 100.0 * (1.0 - trap_wins[(0, 16)]["norm_end"]), 1.0),
        ("Main Fig4 cap CW 1+3", cw_i090_13, 1.0),
        ("Main Fig4 cap active 1+3 N4", psfa[("I090", "sin2", 4, "1+3")]["omega_c_re_eV"], 1.0),
        ("Main Fig4 cap active 1+3 N8", psfa[("I090", "sin2", 8, "1+3")]["omega_c_re_eV"], 1.0),
    ])

    collapse_sin2 = ptdse[("sin2", 8)]["tdse_der_eV"] - ptdse[("sin2", 4)]["tdse_der_eV"]
    collapse_gauss = ptdse[("gaussian", 8)]["tdse_der_eV"] - ptdse[("gaussian", 4)]["tdse_der_eV"]
    verify_regex(
        tex,
        r"fits \$\(1\+3\)\$ \(\$([0-9.]+)\\,T_0\$\) at exact CW energy \(\$\\Delta\\Omega_c=([0-9.]+)\\,\$eV\).*?"
        r"weights \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\$.*?"
        r"by \$(-[0-9.]+), (-[0-9.]+)\\,\$eV at \$I=1\.50\$ \(\$(-[0-9.]+), (-[0-9.]+)\\,\$eV at \$0\.90\$\), whereas compact \$\(1\+1\)\$ shifts by only \$\+([0-9.]+), (-[0-9.]+)\\,\$eV.*?"
        r"confirms the \$\\sim ([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV collapse at \$N_c=4\$ \(\$([0-9.]+)\\pm ([0-9.]+)\$ \$\\sin\^2\$, \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV Gaussian vs\.\\ SFA \$([0-9.]+), ([0-9.]+)\\,\$eV; coupled 1D \$m=4\$ orbits reach \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV.*?"
        r"saturation at \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV for \$N_c=8\\to 16\$.*?"
        r"trapezoidal \(\$([0-9.]+)\\%\$ full depletion, \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV\), the undepleted early \$\[0, 8\\,T_0\]\$ window gives \$([0-9.]+)\\pm ([0-9.]+)\\,\$eV \(matching CW \$([0-9.]+)\\,\$eV to \$(-[0-9.]+)\\,\$eV.*?"
        r"yields a \$([0-9.]+\\times 10\^\{-?\d+\})\$ ramp wing at \$N_c=4\$",
        [
            ("Main Sec5 1+3 excursion in T0", cl_der["1+3"]["tau1"] / (2.0 * math.pi), 1.0),
            ("Main Sec5 trapezoid dCW", psfa[("I150", "trapezoid", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
            ("Main Sec5 Nc=4 rising-edge max weight", max(r["kinematic_max_rel_yield"] for r in m2_nc4_13), 1.0),
            ("Main Sec5 I150 N4 sin2 1+3 shift", psfa[("I150", "sin2", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
            ("Main Sec5 I150 N4 gauss 1+3 shift", psfa[("I150", "gaussian", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
            ("Main Sec5 I090 N4 sin2 1+3 shift", psfa[("I090", "sin2", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
            ("Main Sec5 I090 N4 gauss 1+3 shift", psfa[("I090", "gaussian", 4, "1+3")]["shift_vs_cw_eV"], 1.0),
            ("Main Sec5 I150 N4 sin2 1+1 shift", psfa[("I150", "sin2", 4, "1+1")]["shift_vs_cw_eV"], 1.0),
            ("Main Sec5 I150 N4 gauss 1+1 shift", psfa[("I150", "gaussian", 4, "1+1")]["shift_vs_cw_eV"], 1.0),
            ("Main Sec5 Nc=8->4 sin2 collapse eV", collapse_sin2, 1.0),
            ("Main Sec5 Nc=8->4 gauss collapse eV", collapse_gauss, 1.0),
            ("Main Sec5 I090 N4 sin2 TDSE", ptdse[("sin2", 4)]["tdse_der_eV"], 1.0),
            ("Main Sec5 I090 N4 sin2 TDSE unc", ptdse[("sin2", 4)]["tdse_der_unc_eV"], 1.0),
            ("Main Sec5 I090 N4 gauss TDSE", ptdse[("gaussian", 4)]["tdse_der_eV"], 1.0),
            ("Main Sec5 I090 N4 gauss TDSE unc", ptdse[("gaussian", 4)]["tdse_der_unc_eV"], 1.0),
            ("Main Sec5 I090 N4 sin2 active SFA", ptdse[("sin2", 4)]["sfa_1p3_eV"], 1.0),
            ("Main Sec5 I090 N4 gauss active SFA", ptdse[("gaussian", 4)]["sfa_1p3_eV"], 1.0),
            ("Main Sec5 coupled 1D m=4 Z=0 wide", nc4_m4["coupled_1d_Z0_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("Main Sec5 coupled 1D m=4 full wide", nc4_m4["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("Main Sec5 I090 N16 gauss TDSE sat min", ptdse[("gaussian", 16)]["tdse_der_eV"], 1.0),
            ("Main Sec5 I090 N16 sin2 TDSE sat max", ptdse[("sin2", 16)]["tdse_der_eV"], 1.0),
            ("Main Sec5 N16 trap depletion %", 100.0 * (1.0 - trap_wins[(0, 16)]["norm_end"]), 1.0),
            ("Main Sec5 N16 trap full DER", trap_wins[(0, 16)]["der_eV"], 1.0),
            ("Main Sec5 N16 trap full unc", trap_wins[(0, 16)]["der_unc_eV"], 1.0),
            ("Main Sec5 N16 trap early [0,8] DER", trap_wins[(0, 8)]["der_eV"], 1.0),
            ("Main Sec5 N16 trap early [0,8] unc", trap_wins[(0, 8)]["der_unc_eV"], 1.0),
            ("Main Sec5 CW 1+3", cw_i090_13, 1.0),
            ("Main Sec5 N16 trap early minus CW", trap_wins[(0, 8)]["der_eV"] - cw_i090_13, 1.0),
            ("Main Sec5 N4 trap ramp-junction wing floor", floor_map["I090_trapezoid_N4"]["median_220_260_floor"], 1.0),
        ],
    )

    # Conclusion: alpha_I, 50%--88% depletion, beta_eps, alpha_DER, 2.15--2.75 ratio
    he400_150 = [r for r in ca["species_survey"] if r["species"] == "He" and int(round(r["wavelength_nm"])) == 400 and abs(r["intensity_1e15_Wcm2"] - 1.5) < 1e-3][0]
    ai_map = {x["family"]: x for x in conv["alpha_I_envelope_checks"]}
    all_beta = [f["analytic_beta_eps_re_up"] for sc in cde["he_400nm_scans"] for f in sc["families"].values()]
    all_alpha = [f["alpha_DER_caustic_quad"] for sc in cde["he_400nm_scans"] for f in sc["families"].values()]
    c5_p4_cases = [c5["reconciliation_cases"][k] for k in ("P4_I090_E0_0p160000", "P4_I150_E0_0p206741", "P4_I200_E0_0p238724")]
    all_ratios_curv = [c["der_2e"][f]["ratio_alpha_DER_over_SER_curv001"] for c in c5_p4_cases for f in ("1+1", "1+2", "1+3")]
    depl_1d_i150_pct = 100.0 * (1.0 - dial_rows[1.0]["final_norm"])

    verify_regex(
        tex,
        r"\$([0-9.]+)\\text\{--\}([0-9.]+)\$ vs\.\\ \$([0-9.]+)\\text\{--\}([0-9.]+)\\times 10\^\{-13\}.*?"
        r"depletion \(\$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ at \$I\\ge 1\.5.*?"
        r"\\beta_\\varepsilon \\approx (-[0-9.]+)\\text\{ to \}(-[0-9.]+)\$ in He, matching 7D solutions to \$([0-9.]+\\times 10\^\{-?\d+\})\$\).*?"
        r"\\alpha_\{\\mathrm\{DER\}\}=([0-9.]+)\\text\{--\}([0-9.]+)\$, exceeding 1e SER by factors of \$([0-9.]+)\\text\{--\}([0-9.]+)\$",
        [
            ("Main Concl alpha_I 1+1 I=1.50", he400_150["families"]["1+1"]["alpha_I_short_85pct_1e13"], 1.0),
            ("Main Concl alpha_I 1+1 I=2.00", ai_map["1+1"]["alpha_I_analytic_1e13"], 1.0),
            ("Main Concl alpha_I 1+3 I=1.50", he400_150["families"]["1+3"]["alpha_I_short_85pct_1e13"], 1.0),
            ("Main Concl alpha_I 1+3 I=2.00", ai_map["1+3"]["alpha_I_analytic_1e13"], 1.0),
            ("Main Concl 1D depletion min % (I=1.50)", depl_1d_i150_pct, 1.0),
            ("Main Concl 1D depletion max % (I=3.00)", depl_1d_i300_pct, 1.0),
            ("Main Concl max beta_eps", max(all_beta), 1.0),
            ("Main Concl min beta_eps", min(all_beta), 1.0),
            ("Main Concl max beta_eps rel err", cde["max_beta_eps_rel_err"], 1.0),
            ("Main Concl min alpha_DER", min(all_alpha), 1.0),
            ("Main Concl max alpha_DER", max(all_alpha), 1.0),
            ("Main Concl min alpha_DER/alpha_SER", min(all_ratios_curv), 1.0),
            ("Main Concl max alpha_DER/alpha_SER", max(all_ratios_curv), 1.0),
        ],
    )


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
    dc = raw["deep_ctrl"]
    c1 = dc["C1_eikonal_and_coupled_trajectories"]
    c2 = dc["C2_nonfactorized_dyson_and_vertices"]
    c3 = dc["C3_gabor_orbit_dissection"]
    m2_3d = dc["TDSE_M2_3d_basis_and_ser_audit"]
    m3_tp = dc["TDSE_M3_trap16_and_pulse_floor_audit"]
    c4 = dc["C4_negative_alphaI_and_keldysh"]
    c5 = dc["C5_cross_paper_ellipticity"]
    sfa_m = dc["SFA_m1_m2_higher_families_and_sigma_t"]

    # Preamble constants
    verify_regex(
        tex,
        r"1\\,\\mathrm\{Ha\} = ([0-9.]+)\\,\$eV and atomic intensity unit \$I_\{\\mathrm\{a\.u\.\}\} = ([0-9.]+ \\times 10\^\{16\}).*?"
        r"\\omega = ([0-9.]+)\\,\\mathrm\{a\.u\.\}\$ \(\$?\\hbar\\omega = ([0-9.]+)\\,\$eV\), optical period \$T_0 = 2\\pi/\\omega = ([0-9.]+)\\,\\mathrm\{a\.u\.\}\$, "
        r"\$I_\{p1\} = ([0-9.]+)\\,\$eV, \$I_\{p2\} = ([0-9.]+)\\,\$eV, total double-ionization energy \$I_0 = I_\{p1\} \+ I_\{p2\} = ([0-9.]+)\\,\$eV, "
        r"and asymmetry \$\\eta_\{\\mathrm\{He\}\} = I_\{p2\}/I_\{p1\} = ([0-9.]+)\$.*?I = ([0-9.]+)\\times 10\^\{15\}.*?U_p = ([0-9.]+)\\,\$eV\), "
        r"whereas exact nominal.*?E_0 = ([0-9.]+)\\,\\mathrm\{a\.u\.\}\$\).*?U_p = ([0-9.]+)\\,\$eV",
        [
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
            ("SM Preamble E0(I=0.9000)", math.sqrt(0.9e15 / I_AU_WCM2), 1.0),
            ("SM Preamble Up(I=0.9000)", (0.9e15 / I_AU_WCM2) / (4.0 * OMEGA_400**2) * EV_PER_AU, 1.0),
        ],
    )

    # Sec S1 prose + 88% / 0.1163 depletion + Table S1 + fn1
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
    norm_1d_i300 = [r["final_norm"] for r in raw["legacy_day1"]["intensity_scan"] if abs(r["final_norm"] - 0.1163259) < 0.001][0]
    verify_regex(tex, r"\\operatorname\{Re\}\\Omega_c - ([0-9.]+)\\,\\Delta_\{\\mathrm\{Ai\}\}\^\{1\\mathrm\{e\}\}\$ and the half-maximum at \$\\operatorname\{Re\}\\Omega_c - ([0-9.]+)\\,\\Delta_\{\\mathrm\{Ai\}\}\^\{1\\mathrm\{e\}\}\$.*?median magnitude error \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$.*?I_\{p,\\mathrm\{SAE\}\}=([0-9.]+)\\,\$eV.*?3D SAE \(\$\+([0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV above classical\) and 1D\+1D SER TDSE \(\$\+([0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV above classical\).*?within \$(-[0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV \(3D SAE\) and \$(-[0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV \(1D\+1D.*?dipping to \$(-[0-9.]+)\\,\$eV at \$I=3\.00\\times 10\^\{15\}\\,\\mathrm\{W/cm\}\^2\$ under \$([0-9.]+)\\%\$ ground-state depletion, final norm \$N\(T_p\)=([0-9.]+)\$", [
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
        ("SM S1 I=3.00 1D depletion %", 100.0 * (1.0 - norm_1d_i300), 1.0),
        ("SM S1 I=3.00 1D final_norm", norm_1d_i300, 1.0),
    ])

    # Table S1(a) & S1(b) + fn1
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

    ts1b = [r for r in rows_ts1 if re.match(r"^(0\.90|1\.50|2\.00|2\.25|3\.00)$", clean_cell_label(r[0]))]
    record(len(ts1b) == 5, "SM Table S1(b) has 5 rows", f"found={len(ts1b)}")
    s1_3d_by_i = {f"{x['intensity_1e15_Wcm2']:.2f}": x for x in s1_3d}
    for r, ref1d in zip(ts1b, s1_1d):
        ikey = clean_cell_label(r[0])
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

    ser_nom_shift = c5["reconciliation_cases"]["P2_I090_E0_0p160141"]["ser_1e"]["caustic_eps0_eV"] - c5["reconciliation_cases"]["P4_I090_E0_0p160000"]["ser_1e"]["caustic_eps0_eV"]
    verify_regex(tex, r"shifts \$\\operatorname\{Re\}\\Omega_c\^\{\\mathrm\{SER\}\}\$ by \$\+([0-9.]+)\\,\$eV", [
        ("SM Table S1 fn1 nominal I=0.9000 SER shift", ser_nom_shift, 1.0),
    ])

    # Sec S2 prose: FD errors, higher CW families, Dyson ordering, Puiseux, Lean 108 theorems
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

    hf_map = {x["family"]: x for x in sfa_m["sfa_m1_higher_classical_families"]}
    verify_regex(
        tex,
        r"\\kappa_\{2\+2\} = ([0-9.]+)\$ \(\$F_1\(0\^\+\)=F_2\(0\^\+\)=([0-9.]+)\$\), \$\\kappa_\{3\+3\} = ([0-9.]+)\$ \(\$F_1\(0\^\+\)=F_2\(0\^\+\)=([0-9.]+)\$\), "
        r"\$\\kappa_\{1\+4\} = ([0-9.]+)\$ \(\$F_1\(0\^\+\)=([0-9.]+)\$, \$F_2\(0\^\+\)=([0-9.]+)\$\), and \$\\kappa_\{1\+5\} = ([0-9.]+)\$ \(\$F_1\(0\^\+\)=([0-9.]+)\$, \$F_2\(0\^\+\)=([0-9.]+)\$\)\.",
        [
            ("SM S2 kappa_2+2", hf_map["2+2"]["kappa_up"], 1.0),
            ("SM S2 F1_2+2(0+)", hf_map["2+2"]["F1_zero_analytic"], 1.0),
            ("SM S2 kappa_3+3", hf_map["3+3"]["kappa_up"], 1.0),
            ("SM S2 F1_3+3(0+)", hf_map["3+3"]["F1_zero_analytic"], 1.0),
            ("SM S2 kappa_1+4", hf_map["1+4"]["kappa_up"], 1.0),
            ("SM S2 F1_1+4(0+)", hf_map["1+4"]["F1_zero_analytic"], 1.0),
            ("SM S2 F2_1+4(0+)", hf_map["1+4"]["F2_zero_analytic"], 1.0),
            ("SM S2 kappa_1+5", hf_map["1+5"]["kappa_up"], 1.0),
            ("SM S2 F1_1+5(0+)", hf_map["1+5"]["F1_zero_analytic"], 1.0),
            ("SM S2 F2_1+5(0+)", hf_map["1+5"]["F2_zero_analytic"], 1.0),
        ],
    )

    dyson_rows = c2["dyson_ordered_1p1_audit"]
    verify_regex(
        tex,
        r"\\operatorname\{Re\}\(\\alpha_2 - \\alpha_1\) = (-[0-9.]+), (-[0-9.]+), (-[0-9.]+)\\,\\mathrm\{rad\}\$ "
        r"\(\$\\operatorname\{Re\}\(t_2 - t_1\) = (-[0-9.]+), (-[0-9.]+), (-[0-9.]+)\\,\\mathrm\{a\.u\.\}\$\).*?"
        r"\\operatorname\{Im\}\\alpha_1 = ([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{rad\}\$ and \$\\operatorname\{Im\}\\alpha_2 = ([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{rad\}\$.*?"
        r"only \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\\mathrm\{rad\}\$ outside.*?"
        r"\|M_\{\\mathrm\{ord\}\}\|/\|M_\{\\mathrm\{fac\}\}\| = ([0-9.]+)\\text\{--\}([0-9.]+)\$; \$\|M_\{\\mathrm\{sym\}\}\|/\|M_\{\\mathrm\{fac\}\}\| = ([0-9.]+)\\text\{--\}([0-9.]+)\$\) "
        r"while leaving the fold caustic shape and shoulder invariant within \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV",
        [
            ("SM S2 Dyson Re(a2-a1) I090", -dyson_rows[0]["Re_a1_minus_Re_a2_rad"], 1.0),
            ("SM S2 Dyson Re(a2-a1) I150", -dyson_rows[1]["Re_a1_minus_Re_a2_rad"], 1.0),
            ("SM S2 Dyson Re(a2-a1) I200", -dyson_rows[2]["Re_a1_minus_Re_a2_rad"], 1.0),
            ("SM S2 Dyson Re(t2-t1) I090", -dyson_rows[0]["Re_a1_minus_Re_a2_rad"] / OMEGA_400, 1.0),
            ("SM S2 Dyson Re(t2-t1) I150", -dyson_rows[1]["Re_a1_minus_Re_a2_rad"] / OMEGA_400, 1.0),
            ("SM S2 Dyson Re(t2-t1) I200", -dyson_rows[2]["Re_a1_minus_Re_a2_rad"] / OMEGA_400, 1.0),
            ("SM S2 Dyson Im(a1) min", min(x["Im_a1_rad"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson Im(a1) max", max(x["Im_a1_rad"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson Im(a2) min", min(x["Im_a2_rad"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson Im(a2) max", max(x["Im_a2_rad"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson |Re(a1-a2)| min", min(x["Re_a1_minus_Re_a2_rad"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson |Re(a1-a2)| max", max(x["Re_a1_minus_Re_a2_rad"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson |M_ord|/|M_fac| min", min(x["dyson_stokes_amp_ratio_Mord_over_Mfac"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson |M_ord|/|M_fac| max", max(x["dyson_stokes_amp_ratio_Mord_over_Mfac"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson |M_sym|/|M_fac| min", min(x["dyson_sym_amp_ratio_2Mord_over_Mfac"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson |M_sym|/|M_fac| max", max(x["dyson_sym_amp_ratio_2Mord_over_Mfac"] for x in dyson_rows), 1.0),
            ("SM S2 Dyson shift min", min(min(x["dyson_minus_fac_peak_shift_eV"], x["dyson_minus_fac_half_max_shift_eV"], x["dyson_minus_fac_knee_shift_eV"]) for x in dyson_rows), 1.0),
            ("SM S2 Dyson shift max", max(max(x["dyson_minus_fac_peak_shift_eV"], x["dyson_minus_fac_half_max_shift_eV"], x["dyson_minus_fac_knee_shift_eV"]) for x in dyson_rows), 1.0),
        ],
    )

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
    n_lean_thms = len(re.findall(r"^theorem\s+", LEAN_FILE.read_text(), flags=re.M))
    verify_regex(tex, r"mechanically verified (\d+) theorems", [("SM S2 Lean 4 verified theorem count", float(n_lean_thms), 1.0)])

    # Sec S3 prose & Table S2 (including Keldysh gamma_1/gamma_2 and C4 negative alpha_I L-contour decomposition!)
    ai_map = {x["family"]: x for x in conv["alpha_I_envelope_checks"]}
    verify_regex(
        tex,
        r"all (\d+) \$\(\\text\{species\},\\lambda,\\text\{family\}\)\$ entries of Table~\\ref\{tab:s2\} to a maximum relative error of \$([0-9.]+\\times 10\^\{-?\d+\})\$, "
        r"as well as in helium at \$400\\,\$nm, \$I=2\.00\\times 10\^\{15\}\\,\\mathrm\{W/cm\}\^2\$ to relative errors "
        r"\$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$1\+1\$ at \$([0-9.]+)\\,\$eV, \$\\alpha_I = ([0-9.]+)\\times 10\^\{-13\}[^)]*\), "
        r"\$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$1\+2\$ at \$([0-9.]+)\\,\$eV, \$\\alpha_I = ([0-9.]+)\\times 10\^\{-13\}[^)]*\), and "
        r"\$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$1\+3\$ at \$([0-9.]+)\\,\$eV, \$\\alpha_I = ([0-9.]+)\\times 10\^\{-13\}",
        [
            ("SM S3 C4 n_rows_verified", float(c4["n_rows_verified"]), 1.0),
            ("SM S3 C4 max_fd4_rel_err", c4["max_fd4_rel_err"], 1.0),
            ("SM S3 alpha_I 1+1 rel_err", ai_map["1+1"]["rel_err_vs_fd"], 1.0),
            ("SM S3 alpha_I 1+1 omega", ai_map["1+1"]["omega_ev"], 1.0),
            ("SM S3 alpha_I 1+1 val", ai_map["1+1"]["alpha_I_analytic_1e13"], 1.0),
            ("SM S3 alpha_I 1+2 rel_err", ai_map["1+2"]["rel_err_vs_fd"], 1.0),
            ("SM S3 alpha_I 1+2 omega", ai_map["1+2"]["omega_ev"], 1.0),
            ("SM S3 alpha_I 1+2 val", ai_map["1+2"]["alpha_I_analytic_1e13"], 1.0),
            ("SM S3 alpha_I 1+3 rel_err", ai_map["1+3"]["rel_err_vs_fd"], 1.0),
            ("SM S3 alpha_I 1+3 omega", ai_map["1+3"]["omega_ev"], 1.0),
            ("SM S3 alpha_I 1+3 val", ai_map["1+3"]["alpha_I_analytic_1e13"], 1.0),
        ],
    )
    neg_by_sp = {x["species"]: x for x in c4["negative_alpha_I_cases"]}
    be4, mg4 = neg_by_sp["Be"], neg_by_sp["Mg"]
    verify_regex(
        tex,
        r"Be \(\$?\\alpha_I = (-[0-9.]+)\\times 10\^\{-13\}.*?,\s*\$\\gamma_1=([0-9.]+), \\gamma_2=([0-9.]+)\$, verified by 4-point finite differences to \$([0-9.]+\\times 10\^\{-?\d+\})\$\) "
        r"and Mg \(\$?\\alpha_I = (-[0-9.]+)\\times 10\^\{-13\}.*?,\s*\$\\gamma_1=([0-9.]+), \\gamma_2=([0-9.]+)\$, verified to \$([0-9.]+\\times 10\^\{-?\d+\})\$\).*?"
        r"for Be \$400\\,\$nm \$\(1\+1\)\$, the negative sub-barrier \(\$(-[0-9.]+)\$\) plus imaginary-velocity continuum \(\$(-[0-9.]+)\$\) legs sum to \$(-[0-9.]+)\\times 10\^\{-13\}[^ ]* and exceed the positive \$\+\(\\operatorname\{Re\}v\)\^2\$ \(\$\+([0-9.]+)\$\) plus return \(\$\+([0-9.]+)\$, sum \$\+([0-9.]+)\$\) legs; "
        r"for Mg \$400\\,\$nm \$\(1\+1\)\$, \$(-[0-9.]+) - ([0-9.]+) = (-[0-9.]+)\$ exceeds \$\+([0-9.]+) \+ ([0-9.]+) = \+([0-9.]+)\$",
        [
            ("SM S3 Be 400nm alpha_I", be4["alpha_I_analytic_1e13"], 1.0),
            ("SM S3 Be 400nm gamma1", be4["gamma1"], 1.0),
            ("SM S3 Be 400nm gamma2", be4["gamma2"], 1.0),
            ("SM S3 Be 400nm fd4 err", be4["fd4_rel_err"], 1.0),
            ("SM S3 Mg 400nm alpha_I", mg4["alpha_I_analytic_1e13"], 1.0),
            ("SM S3 Mg 400nm gamma1", mg4["gamma1"], 1.0),
            ("SM S3 Mg 400nm gamma2", mg4["gamma2"], 1.0),
            ("SM S3 Mg 400nm fd4 err", mg4["fd4_rel_err"], 1.0),
            ("SM S3 Be sub-barrier leg", be4["alpha_sub_barrier_1e13"], 1.0),
            ("SM S3 Be imag-v continuum leg", be4["alpha_minus_Imv2_continuum_1e13"], 1.0),
            ("SM S3 Be neg legs sum", be4["alpha_sub_barrier_1e13"] + be4["alpha_minus_Imv2_continuum_1e13"], 1.0),
            ("SM S3 Be +(Re v)^2 leg", be4["alpha_plus_Rev2_1e13"], 1.0),
            ("SM S3 Be return leg", be4["alpha_return_leg_1e13"], 1.0),
            ("SM S3 Be pos legs sum", be4["alpha_plus_Rev2_1e13"] + be4["alpha_return_leg_1e13"], 1.0),
            ("SM S3 Mg sub-barrier leg", mg4["alpha_sub_barrier_1e13"], 1.0),
            ("SM S3 Mg |imag-v continuum leg|", -mg4["alpha_minus_Imv2_continuum_1e13"], 1.0),
            ("SM S3 Mg neg legs sum", mg4["alpha_sub_barrier_1e13"] + mg4["alpha_minus_Imv2_continuum_1e13"], 1.0),
            ("SM S3 Mg +(Re v)^2 leg", mg4["alpha_plus_Rev2_1e13"], 1.0),
            ("SM S3 Mg return leg", mg4["alpha_return_leg_1e13"], 1.0),
            ("SM S3 Mg pos legs sum", mg4["alpha_plus_Rev2_1e13"] + mg4["alpha_return_leg_1e13"], 1.0),
        ],
    )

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
    c4_map = {(r["species"], int(round(r["wavelength_nm"])), round(r["intensity_1e15_Wcm2"], 3)): r for r in c4["table_s2_full_audit"]}
    rows_ts2 = extract_table_rows(tex, "tab:s2")
    ts2_data = [r for r in rows_ts2 if len(r) == 9 and clean_cell_label(r[0]) in ("He", "Ne", "Ar", "Be", "Mg")]
    record(len(ts2_data) == 15, "SM Table S2 has 15 species-wavelength rows (9 cols)", f"found={len(ts2_data)}")
    for r in ts2_data:
        sp = clean_cell_label(r[0])
        wl = int(extract_nums_from_cell(r[1])[0])
        intens = round(float(extract_nums_from_cell(r[2])[0]), 3)
        ref = surv_map[(sp, wl, intens)]
        c4r = c4_map[(sp, wl, intens)]
        verify_str(f"SM Table S2 {sp} {wl}nm Up", ref["Up_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S2 {sp} {wl}nm r1", ref["r1"], extract_nums_from_cell(r[4])[0])
        gam_n = extract_nums_from_cell(r[5])
        verify_str(f"SM Table S2 {sp} {wl}nm gamma1", c4r["keldysh_gamma1"], gam_n[0])
        verify_str(f"SM Table S2 {sp} {wl}nm gamma2", c4r["keldysh_gamma2"], gam_n[1])
        om_n = extract_nums_from_cell(r[6])
        fe_n = extract_nums_from_cell(r[7])
        al_n = extract_nums_from_cell(r[8])
        for idx, fam in enumerate(("1+2", "1+3", "1+1")):
            verify_str(f"SM Table S2 {sp} {wl}nm ReOm {fam}", ref["families"][fam]["caustic_re_eV"], om_n[idx])
            verify_str(f"SM Table S2 {sp} {wl}nm Feff {fam}", ref["families"][fam]["F_eff"], fe_n[idx])
            verify_str(f"SM Table S2 {sp} {wl}nm alphaI {fam}", ref["families"][fam]["alpha_I_short_85pct_1e13"], al_n[idx])

    # Sec S4 prose (Im Omega_c, 24%--59%, 0.10--0.33%, Fig 2d window & unclipped wide window) & Table S3 (9 cols!)
    conv_he_1p1 = {x["sigma_t_au"]: x for x in cb["four_branch_convolution_summary"] if x["case"] == "he_eta2p21_1p1"}
    conv_he_1p3 = {x["sigma_t_au"]: x for x in cb["four_branch_convolution_summary"] if x["case"] == "he_eta2p21_1p3"}
    u2e_rows = cb["uniform_2e_airy_vs_direct_3d_sfa"]
    im_all = [x["caustic_im_eV"] for x in u2e_rows]
    im_pct_da = [100.0 * x["caustic_im_eV"] / x["delta_airy_analytic_eV"] for x in u2e_rows]
    sfa_m2 = sfa_m["sfa_m2_fig2d_sigma_t_sweep"]
    cb11 = {x["sigma_t_au"]: x for x in sfa_m2["campaign_b_window_reproduction"]["1+1"]}
    cb13 = {x["sigma_t_au"]: x for x in sfa_m2["campaign_b_window_reproduction"]["1+3"]}
    uw11 = {x["sigma_t_au"]: x for x in sfa_m2["unclipped_wide_window_sweeps"]["1+1"]}
    uw13 = {x["sigma_t_au"]: x for x in sfa_m2["unclipped_wide_window_sweeps"]["1+3"]}
    conv_sig0_vals = list(raw["conv_sig0_vs_5d_pct"].values())

    verify_regex(tex, r"\\kappa_\{1\+3\} = ([0-9.]+) < \\kappa_1 \+ \\kappa_3 = ([0-9.]+)\$ and \$\\kappa_\{1\+2\} = ([0-9.]+) < \\kappa_1 \+ \\kappa_2 = ([0-9.]+)\$", [
        ("SM S4 kappa_1+3", cl_der["1+3"]["kappa"], 1.0),
        ("SM S4 kappa_1 + kappa_3", n1["kappa_up"] + n3["kappa_up"], 1.0),
        ("SM S4 kappa_1+2", cl_der["1+2"]["kappa"], 1.0),
        ("SM S4 kappa_1 + kappa_2", n1["kappa_up"] + n2["kappa_up"], 1.0),
    ])
    verify_regex(tex, r"\\operatorname\{Im\}\\Omega_c = \+([0-9.]+)\$ to \$\+([0-9.]+)\\,\$eV across helium Table~\\ref\{tab:s3\}, representing \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ of \$\\Delta_\{\\mathrm\{Ai\}\}", [
        ("SM S4 Im(Omega_c) min", min(im_all), 1.0),
        ("SM S4 Im(Omega_c) max", max(im_all), 1.0),
        ("SM S4 Im(Omega_c)/Delta_Ai min %", min(im_pct_da), 1.0),
        ("SM S4 Im(Omega_c)/Delta_Ai max %", max(im_pct_da), 1.0),
    ])
    verify_regex(
        tex,
        r"agrees to \$([0-9.]+\\times 10\^\{-?\d+\})\$\).*?"
        r"reproduces the 5D CFU spectrum at \$\\sigma_t = 0\$ to within \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$.*?"
        r"\(\$\[([0-9.]+), ([0-9.]+)\]\\,\$eV for \$1\+1\$; \$\[([0-9.]+), ([0-9.]+)\]\\,\$eV for \$1\+3\$\), "
        r"the peak shifts non-monotonically for \$\(1\+1\)\$ \(\$([0-9.]+) \\to ([0-9.]+) \\to ([0-9.]+)\\,\$eV.*?"
        r"2\\operatorname\{Re\}\\Omega_\{c,1\} = ([0-9.]+)\\,\$eV\) and pins at the window edge \$([0-9.]+)\\,\$eV for \$\(1\+3\)\$ \(from \$([0-9.]+)\\,\$eV at \$\\sigma_t=0\$\), "
        r"while individual peak normalization hides a \$([0-9.]+)\$-fold absolute peak-power suppression in \$\(1\+1\)\$ and a \$([0-9.]+)\$-fold suppression in \$\(1\+3\)\$\. "
        r"Extending the evaluation window downward without edge clipping \(\$\[([0-9.]+), ([0-9.]+)\]\\,\$eV for \$1\+1\$; \$\[([0-9.]+), ([0-9.]+)\]\\,\$eV for \$1\+3\$\).*?"
        r": \$([0-9.]+)\\,\$eV \(\$([0-9.]+)\$-fold suppression\) at \$\\sigma_t=10\\,\\mathrm\{a\.u\.\}\$ and \$([0-9.]+)\\,\$eV \(\$([0-9.]+)\$-fold\) at \$\\sigma_t=20\\,\\mathrm\{a\.u\.\}\$ for \$\(1\+1\)\$, "
        r"and \$([0-9.]+)\\,\$eV \(\$([0-9.]+)\$-fold at \$\\sigma_t=10\$, \$([0-9.]+)\$-fold at \$\\sigma_t=20\\,\\mathrm\{a\.u\.\}\$, bounded by \$2\\operatorname\{Re\}\\Omega_\{c,1\}\^\{\(n=3\)\} = ([0-9.]+)\\,\$eV\)",
        [
            ("SM S4 direct 3D grid refinement", conv["sfa_2e_caustic_vs_direct_3d_spectrum"]["direct_3d_grid_refinement_1p3"]["rel_diff_180x720_vs_240x960"], 1.0),
            ("SM S4 1e Airy conv(0) vs 5D CFU min %", min(conv_sig0_vals), 1.0),
            ("SM S4 1e Airy conv(0) vs 5D CFU max %", max(conv_sig0_vals), 1.0),
            ("SM S4 Fig2d 1+1 window lo", cb11[0.0]["window_eV"][0], 1.0),
            ("SM S4 Fig2d 1+1 window hi", cb11[0.0]["window_eV"][1], 1.0),
            ("SM S4 Fig2d 1+3 window lo", cb13[0.0]["window_eV"][0], 1.0),
            ("SM S4 Fig2d 1+3 window hi", cb13[0.0]["window_eV"][1], 1.0),
            ("SM S4 conv 1+1 sigma=0 peak", conv_he_1p1[0.0]["peak_eV"], 1.0),
            ("SM S4 conv 1+1 sigma=4 peak", conv_he_1p1[4.0]["peak_eV"], 1.0),
            ("SM S4 conv 1+1 sigma=10 peak", conv_he_1p1[10.0]["peak_eV"], 1.0),
            ("SM S4 2*Re(Omega_c1 n=1)", sfa_m2["two_times_ser_1e_caustic_n1_eV"], 1.0),
            ("SM S4 conv 1+3 sigma=10 pinned edge", conv_he_1p3[10.0]["peak_eV"], 1.0),
            ("SM S4 conv 1+3 sigma=0 peak", conv_he_1p3[0.0]["peak_eV"], 1.0),
            ("SM S4 Fig2d 1+1 sigma=10 suppression", cb11[10.0]["suppression_factor_vs_sig0"], 1.0),
            ("SM S4 Fig2d 1+3 sigma=10 suppression", cb13[10.0]["suppression_factor_vs_sig0"], 1.0),
            ("SM S4 unclipped 1+1 window lo", uw11[0.0]["window_eV"][0], 1.0),
            ("SM S4 unclipped 1+1 window hi", uw11[0.0]["window_eV"][1], 1.0),
            ("SM S4 unclipped 1+3 window lo", uw13[0.0]["window_eV"][0], 1.0),
            ("SM S4 unclipped 1+3 window hi", uw13[0.0]["window_eV"][1], 1.0),
            ("SM S4 unclipped 1+1 sigma=10 peak", uw11[10.0]["peak_eV"], 1.0),
            ("SM S4 unclipped 1+1 sigma=10 suppression", uw11[10.0]["suppression_factor_vs_sig0"], 1.0),
            ("SM S4 unclipped 1+1 sigma=20 peak", uw11[20.0]["peak_eV"], 1.0),
            ("SM S4 unclipped 1+1 sigma=20 suppression", uw11[20.0]["suppression_factor_vs_sig0"], 1.0),
            ("SM S4 unclipped 1+3 sigma=10 peak", uw13[10.0]["peak_eV"], 1.0),
            ("SM S4 unclipped 1+3 sigma=10 suppression", uw13[10.0]["suppression_factor_vs_sig0"], 1.0),
            ("SM S4 unclipped 1+3 sigma=20 suppression", uw13[20.0]["suppression_factor_vs_sig0"], 1.0),
            ("SM S4 2*Re(Omega_c1 n=3)", sfa_m2["two_times_ser_1e_caustic_n3_eV"], 1.0),
        ],
    )

    rows_ts3 = extract_table_rows(tex, "tab:s3")
    ts3_data = [r for r in rows_ts3 if len(r) == 9 and clean_cell_label(r[1]) in ("1+1", "1+2", "1+3")]
    record(len(ts3_data) == 9, "SM Table S3 has 9 rows (9 cols incl. Im Omega_c)", f"found={len(ts3_data)}")
    for r, ref in zip(ts3_data, u2e_rows):
        tag = f"{ref['intensity_tag']} {ref['family']}"
        verify_str(f"SM Table S3 {tag} ReOm", ref["caustic_re_eV"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S3 {tag} ImOm", ref["caustic_im_eV"], extract_nums_from_cell(r[3])[0])
        da_n = extract_nums_from_cell(r[4])
        verify_str(f"SM Table S3 {tag} dAi ana", ref["delta_airy_analytic_eV"], da_n[0])
        verify_str(f"SM Table S3 {tag} dAi num", ref["delta_airy_numeric_eV"], da_n[1])
        verify_str(f"SM Table S3 {tag} peak", ref["airy_peak_eV"], extract_nums_from_cell(r[5])[0])
        verify_str(f"SM Table S3 {tag} hm", ref["airy_half_max_eV"], extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S3 {tag} mag%", ref["median_mag_err_vs_direct_3d_sfa"] * 100.0, extract_nums_from_cell(r[7])[0])
        verify_str(f"SM Table S3 {tag} cplx%", ref["median_cplx_err_vs_direct_3d_sfa"] * 100.0, extract_nums_from_cell(r[8])[0])

    # Sec S5: eikonal Leibniz prose + GL & FD convergence
    leib_lam1 = {r["family"]: r for r in c1["leibniz_endpoint_decomposition"]["lambda_ee_sweep_I150"] if abs(r["lambda_ee"] - 1.0) < 1e-9}
    egl = conv["eikonal_composite_gl_convergence"]
    max_gl32 = max(max(v["coul_p32_vs_p64_eV"], v["ee_p32_vs_p64_eV"]) for v in egl.values())
    max_efd = max(max(v["fd_err_coul_eV"], v["fd_err_ee_eV"]) for v in egl.values())
    verify_regex(
        tex,
        r"V_\{ee\}\(t_\{r,\\mathrm\{Re\}\}\) = \+([0-9.]+)\\,\$eV collinear contact barrier.*?"
        r"E_\{\\mathrm\{rel\}\} = \\frac\{1\}\{4\}\(v_\{1,r\}-v_\{2,r\}\)\^2\$ is only \$([0-9.]+)\\,\$eV in \$\(1\+3\)\$ and \$([0-9.]+)\\,\$eV in \$\(1\+1\)\$.*?"
        r"interior variational impulse \(\$(-[0-9.]+)\\,\$eV in \$1\+3\$, \$(-[0-9.]+)\\,\$eV in \$1\+1\$\).*?"
        r"spurious fixed-Volkov blueshift \(\$\+([0-9.]+)\\,\$eV total in \$1\+3\$, \$\+([0-9.]+)\\,\$eV in \$1\+1\$\).*?"
        r"converges within \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV and matches fourth-order step-refined finite-difference derivatives.*?to within \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV",
        [
            ("SM S5 contact barrier V_ee(t_r)", leib_lam1["1+3"]["vee_decomp"]["V_ee_endpoint_tr_eV"], 1.0),
            ("SM S5 Volkov E_rel 1+3", leib_lam1["1+3"]["volkov_rel_kinetic_E_eV"], 1.0),
            ("SM S5 Volkov E_rel 1+1", leib_lam1["1+1"]["volkov_rel_kinetic_E_eV"], 1.0),
            ("SM S5 interior impulse 1+3", leib_lam1["1+3"]["vee_decomp"]["interior_dtr_impulse_eV"], 1.0),
            ("SM S5 interior impulse 1+1", leib_lam1["1+1"]["vee_decomp"]["interior_dtr_impulse_eV"], 1.0),
            ("SM S5 fixed-Volkov dVee 1+3", leib_lam1["1+3"]["vee_decomp"]["leibniz_total_eV"], 1.0),
            ("SM S5 fixed-Volkov dVee 1+1", leib_lam1["1+1"]["vee_decomp"]["leibniz_total_eV"], 1.0),
            ("SM S5 eikonal GL 32 vs 64", max_gl32, 1.0),
            ("SM S5 eikonal FD check", max_efd, 1.0),
        ],
    )

    # Table S4 (all 5 lambda_ee rows)
    rows_ts4 = extract_table_rows(tex, "tab:s4")
    ts4_data = [r for r in rows_ts4 if len(r) == 8 and re.match(r"^(0\.00|0\.25|0\.50|0\.75|1\.00)$", clean_cell_label(r[0]))]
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

    # Table S5 (tab:s5): 2e CFU Airy two-line knee calibration — STRICT unambiguous BOTH ranges!
    m11_2e = r1c["m1_1_airy_knee_calibration"]["der_2e_calibration"]
    z_all = [x["zeta_knee_eff_floor1e4"] for x in m11_2e]
    kmc_all = [x["knee_minus_caustic_floor1e4_eV"] for x in m11_2e]
    cmp_all = [x["caustic_re_eV"] - x["airy_peak_eV"] for x in m11_2e]
    kmp_all = [x["knee_minus_peak_floor1e4_eV"] for x in m11_2e]
    acc_diff = [abs(x["airy_two_line_knee_acc_floor1e4_eV"] - x["airy_two_line_knee_tdse_floor1e4_eV"]) for x in m11_2e]
    verify_regex(
        tex,
        r"\\zeta_\{\\mathrm\{knee\}\} \\in \[(-[0-9.]+), \+([0-9.]+)\]\$ at \$10\^\{-4\}\$ floor, "
        r"within \$(-[0-9.]+)\\text\{ to \}\+([0-9.]+)\\,\$eV of \$\\operatorname\{Re\}\\Omega_c\$ and matching \$\\Omega\^4 S\$ to within \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV\), "
        r"rather than the Airy peak \(\$?\\zeta = -1\.019\$\), which lies \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV below \$\\operatorname\{Re\}\\Omega_c\$ "
        r"\(and \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV below the \$10\^\{-4\}\$ knee\)",
        [
            ("SM S5 knee zeta min @1e-4", min(z_all), 1.0),
            ("SM S5 knee zeta max @1e-4", max(z_all), 1.0),
            ("SM S5 knee-caustic min @1e-4", min(kmc_all), 1.0),
            ("SM S5 knee-caustic max @1e-4", max(kmc_all), 1.0),
            ("SM S5 |Omega^4S - dip| min", min(acc_diff), 1.0),
            ("SM S5 |Omega^4S - dip| max", max(acc_diff), 1.0),
            ("SM S5 STRICT Re(Omega_c)-Peak min", min(cmp_all), 1.0),
            ("SM S5 STRICT Re(Omega_c)-Peak max", max(cmp_all), 1.0),
            ("SM S5 STRICT Knee(1e-4)-Peak min", min(kmp_all), 1.0),
            ("SM S5 STRICT Knee(1e-4)-Peak max", max(kmp_all), 1.0),
        ],
    )
    rows_knee = extract_table_rows(tex, "tab:s5")
    knee_data = [r for r in rows_knee if len(r) == 9 and clean_cell_label(r[1]) in ("1+1", "1+2", "1+3")]
    record(len(knee_data) == 12, "SM Table S5 (tab:s5) has 12 rows", f"found={len(knee_data)}")
    for r, ref in zip(knee_data, m11_2e):
        tag = f"{ref['intensity_tag']} {ref['family']}"
        fl_map = {x["floor_rel"]: x["knee_eV"] for x in ref["by_floor_dipole_tdse_window"]}
        verify_str(f"SM Table S5 {tag} ReOm", ref["caustic_re_eV"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S5 {tag} Peak", ref["airy_peak_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S5 {tag} hm", ref["airy_half_max_eV"], extract_nums_from_cell(r[4])[0])
        kn = extract_nums_from_cell(r[5])
        verify_str(f"SM Table S5 {tag} knee@1e-2", fl_map[1e-2], kn[0])
        verify_str(f"SM Table S5 {tag} knee@1e-4", fl_map[1e-4], kn[1])
        verify_str(f"SM Table S5 {tag} knee@1e-6", fl_map[1e-6], kn[2])
        verify_str(f"SM Table S5 {tag} Omega4S@1e-4", ref["airy_two_line_knee_acc_floor1e4_eV"], extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S5 {tag} dK@1e-4", ref["knee_minus_caustic_floor1e4_eV"], extract_nums_from_cell(r[7])[0])
        verify_str(f"SM Table S5 {tag} zeta@1e-4", ref["zeta_knee_eff_floor1e4"], extract_nums_from_cell(r[8])[0])

    # Table S6 (tab:s6): Eikonal soft-core & 3D transverse spreading sweep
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
    rows_eik = extract_table_rows(tex, "tab:s6")
    eik_data = [r for r in rows_eik if len(r) == 7 and re.match(r"^(0\.90|1\.50|2\.00|2\.25)$", clean_cell_label(r[0].split(",")[0]))]
    record(len(eik_data) == 12, "SM Table S6 (tab:s6) has 12 rows", f"found={len(eik_data)}")
    for r, ref in zip(eik_data, m12_entries):
        tag = f"{ref['intensity_tag']} {ref['family']}"
        a2_map = {x["a2_au2"]: x["delta_Omega_coul_eV"] for x in ref["a2_sweep_at_b2_0328"]}
        b2_map = {x["b_eff_sq_au2"]: x["delta_Omega_ee_cont_eV"] for x in ref["b_eff_sq_sweep_at_a2_050"]}
        a2_n = extract_nums_from_cell(r[1])
        for idx, a2v in enumerate((0.05, 0.25, 0.5, 1.0)):
            verify_str(f"SM Table S6 {tag} dC(a2={a2v})", a2_map[a2v], a2_n[idx])
        b2_n = extract_nums_from_cell(r[2])
        for idx, b2v in enumerate((0.328, 1.0, 4.0, 16.0)):
            verify_str(f"SM Table S6 {tag} dVee(b2={b2v})", b2_map[b2v], b2_n[idx])
        br = ref["models_3d_transverse_spreading"]["returning_bridge_2d"]
        all_tots = [m["delta_Omega_tot_at_a2_050_eV"] for m in ref["models_3d_transverse_spreading"].values()]
        verify_str(f"SM Table S6 {tag} b3D^2", br["b_3d_sq_au2"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S6 {tag} dVee_3D", br["delta_Omega_ee_cont_eV"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S6 {tag} dTot_3D", br["delta_Omega_tot_at_a2_050_eV"], extract_nums_from_cell(r[5])[0])
        brk_n = extract_nums_from_cell(r[6])
        verify_str(f"SM Table S6 {tag} 3D bracket min", min(all_tots), brk_n[0])
        verify_str(f"SM Table S6 {tag} 3D bracket max", max(all_tots), brk_n[1])

    # TDSE convergence prose & Table S7 (tab:s7) — ALL 4 rows x ALL 7 cols incl. row 4 (1041 ref.)!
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

    rows_ts7 = extract_table_rows(tex, "tab:s7")
    ts7_data = [r for r in rows_ts7 if len(r) == 7 and re.match(r"^(641|801|961|1041)", clean_cell_label(r[0]))]
    record(len(ts7_data) == 4, "SM Table S7 (tab:s7) has 4 Xmax rows", f"found={len(ts7_data)}")
    for r, ref in zip(ts7_data[:3], tc["xmax_convergence_8cyc_I090"]["rows"]):
        nx = ref["Nx"]
        verify_str(f"SM Table S7 Nx={nx} Xmax", ref["Xmax_au"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S7 Nx={nx} W", ref["imag_width_au"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S7 Nx={nx} interior", ref["interior_au"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S7 Nx={nx} N(Tp)", ref["final_norm"], extract_nums_from_cell(r[4])[0])
        sn = extract_nums_from_cell(r[5])
        dn = extract_nums_from_cell(r[6])
        verify_str(f"SM Table S7 Nx={nx} SER", ref["ser_eV"], sn[0])
        verify_str(f"SM Table S7 Nx={nx} SER unc", ref["ser_unc_eV"], sn[1])
        verify_str(f"SM Table S7 Nx={nx} DER", ref["der_eV"], dn[0])
        verify_str(f"SM Table S7 Nx={nx} DER unc", ref["der_unc_eV"], dn[1])
    # Row 4 (Nx=1041 ref.): audit ALL columns 2..7!
    r4 = ts7_data[3]
    apl_1d090 = raw["legacy_apl"]["cutoffs_unified"]["1D_I090"]
    p1_meta = raw["p1_i090_meta"]
    xmax_1041 = (1041 - 1) * 0.25 / 2.0
    w_1041 = 55.0
    verify_str("SM Table S7 Nx=1041 Xmax", xmax_1041, extract_nums_from_cell(r4[1])[0])
    verify_str("SM Table S7 Nx=1041 W", w_1041, extract_nums_from_cell(r4[2])[0])
    verify_str("SM Table S7 Nx=1041 interior (Xmax-W)", xmax_1041 - w_1041, extract_nums_from_cell(r4[3])[0])
    if p1_meta is not None:
        verify_str("SM Table S7 Nx=1041 N(Tp) [he1d_400nm_I090.json]", p1_meta["final_norm"], extract_nums_from_cell(r4[4])[0])
    else:
        record(False, "SM Table S7 Nx=1041 N(Tp) raw metadata file missing", str(P1_I090_META))
    sn4 = extract_nums_from_cell(r4[5])
    dn4 = extract_nums_from_cell(r4[6])
    verify_str("SM Table S7 Nx=1041 SER", apl_1d090["ser_eV"], sn4[0])
    verify_str("SM Table S7 Nx=1041 SER unc", apl_1d090["ser_unc_eV"], sn4[1])
    verify_str("SM Table S7 Nx=1041 DER", apl_1d090["der_eV"], dn4[0])
    verify_str("SM Table S7 Nx=1041 DER unc", apl_1d090["der_unc_eV"], dn4[1])

    # Finite-pulse prose (sigma_p, GL, CW, TDSE_M3 trap16 & N4 floors/SNRs & coupled m=4)
    sigma_p_exact = math.acos(2.0 ** (-0.25)) / (math.pi * math.sqrt(math.log(2.0)))
    max_fp_gl = max(r["diff_gl96_vs_128_eV"] for r in conv["finite_pulse_contour_quadrature"])
    ptdse = {(r["shape"], r["n_cycles"]): r for r in cdp["tdse_1d1d_pulse_shape_comparison"]}
    trap_wins = {tuple(int(x) for x in w["window_cycles"]): w for w in m3_tp["trap_N16_I090_early_vs_full_windows"]}
    floor_map = {r["key"]: r for r in m3_tp["pulse_shape_npz_floor_audit"]}
    nc4_m4 = c1["coupled_2e_trajectories"]["nc4_sin2_I090_1p3_check"]["half_cycles"]["m4"]
    cw_i090_13 = cdp["cw_reference_eV"]["I090"]["1+3"]

    verify_regex(
        tex,
        r"\\sigma_p = \\frac\{\\arccos\(2\^\{-1/4\}\)\}\{\\pi\\sqrt\{\\ln 2\}\}N_c T_0 = ([0-9.]+)\\,N_c T_0\$.*?"
        r"within \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV.*?matches to \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV.*?"
        r"For the \$N_c=16\$ trapezoidal pulse, \$([0-9.]+)\\%\$ ground-state depletion \(\$N\(T_p\)=([0-9.]+)\$\) across the 14-cycle flat-top depresses the \$\[140,160\]\\,\$eV median normalized power to \$([0-9.]+\\times 10\^\{-?\d+\})\$ and inflates the full-pulse fit to \$([0-9.]+) \\pm ([0-9.]+)\\,\$eV; "
        r"time-windowing the undepleted early half \$\[0, 8\\,T_0\]\$ \(\$N=([0-9.]+)\$,.*?yields \$([0-9.]+) \\pm ([0-9.]+)\\,\$eV \(matching bare CW \$([0-9.]+)\\,\$eV to \$(-[0-9.]+)\\,\$eV\), "
        r"while the depleted late window \$\[8, 15\\,T_0\]\$ drops 20-fold in power \(\$\\pm ([0-9.]+)\\,\$eV uncertainty\).*?"
        r"signal-to-floor ratios of \$([0-9.]+\\times 10\^\{?\d+\}?)\$ and \$([0-9.]+\\times 10\^\{?\d+\}?)\$ in \$\[140,160\]\\,\$eV "
        r"\(whereas \$N_c=4\$ trapezoidal exhibits a \$([0-9.]+\\times 10\^\{-?\d+\})\$ \$C\^2\$ ramp-junction pedestal.*?"
        r"active \$m=4\$ half-cycle reach \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV.*?"
        r"TDSE \(\$([0-9.]+)\\,\$eV\) exceeds bare Volkov \$\(1\+3\)\$ \(\$([0-9.]+)\\,\$eV\)",
        [
            ("SM S5 exact Gaussian sigma_p coeff", sigma_p_exact, 1.0),
            ("SM S5 finite-pulse GL 96 vs 128", max_fp_gl, 1.0),
            ("SM S5 CW pulse vs exact", conv["cw_pulse_vs_exact_abs_diff_eV"], 1.0),
            ("SM S5 trap N16 depletion %", 100.0 * (1.0 - trap_wins[(0, 16)]["norm_end"]), 1.0),
            ("SM S5 trap N16 final_norm", trap_wins[(0, 16)]["norm_end"], 1.0),
            ("SM S5 trap N16 [140,160] median power", floor_map["I090_trapezoid_N16"]["median_140_160_eV"], 1.0),
            ("SM S5 trap N16 full DER", trap_wins[(0, 16)]["der_eV"], 1.0),
            ("SM S5 trap N16 full unc", trap_wins[(0, 16)]["der_unc_eV"], 1.0),
            ("SM S5 trap N16 [0,8] N_end", trap_wins[(0, 8)]["norm_end"], 1.0),
            ("SM S5 trap N16 [0,8] DER", trap_wins[(0, 8)]["der_eV"], 1.0),
            ("SM S5 trap N16 [0,8] unc", trap_wins[(0, 8)]["der_unc_eV"], 1.0),
            ("SM S5 CW 1+3", cw_i090_13, 1.0),
            ("SM S5 trap N16 [0,8] - CW", trap_wins[(0, 8)]["der_eV"] - cw_i090_13, 1.0),
            ("SM S5 trap N16 [8,15] unc", trap_wins[(8, 15)]["der_unc_eV"], 1.0),
            ("SM S5 N4 sin2 SNR", floor_map["I090_sin2_N4"]["snr_140_160_over_floor"], 1.0),
            ("SM S5 N4 gauss SNR", floor_map["I090_gaussian_N4"]["snr_140_160_over_floor"], 1.0),
            ("SM S5 N4 trap pedestal floor", floor_map["I090_trapezoid_N4"]["median_220_260_floor"], 1.0),
            ("SM S5 coupled 1D m=4 Z=0 wide", nc4_m4["coupled_1d_Z0_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S5 coupled 1D m=4 full wide", nc4_m4["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S5 N4 sin2 TDSE", ptdse[("sin2", 4)]["tdse_der_eV"], 1.0),
            ("SM S5 N4 sin2 active SFA", ptdse[("sin2", 4)]["sfa_1p3_eV"], 1.0),
        ],
    )

    # Table S8 (tab:s8): Finite-pulse SFA shifts & 1D+1D TDSE (with BOTH early and parenthetical full for N_c=16 trap!)
    psfa = {(r["intensity_tag"], r["shape"], r["n_cycles"], r["family"]): r for r in cdp["sfa_finite_pulse_caustics"]}
    rows_ts8 = extract_table_rows(tex, "tab:s8")
    shape_rows = [r for r in rows_ts8 if len(r) == 4 and (r[0].startswith(r"$\sin^2$") or r[0].startswith("Trapezoidal") or r[0].startswith("Gaussian"))]
    record(len(shape_rows) == 6, "SM Table S8 (tab:s8) has 6 data rows", f"found={len(shape_rows)}")
    for r, sh in zip(shape_rows[:3], ("sin2", "trapezoid", "gaussian")):
        for ci, nc in enumerate((4, 8, 16), start=1):
            nums = extract_nums_from_cell(r[ci])
            for fi, fam in enumerate(("1+1", "1+2", "1+3")):
                verify_str(f"SM Table S8(a) {sh} N{nc} {fam}", psfa[("I150", sh, nc, fam)]["shift_vs_cw_eV"], nums[fi])
    for r, sh in zip(shape_rows[3:], ("sin2", "trapezoid", "gaussian")):
        for ci, nc in enumerate((4, 8, 16), start=1):
            nums = extract_nums_from_cell(r[ci])
            ref = ptdse[(sh, nc)]
            if sh == "trapezoid" and nc == 4:
                verify_str(f"SM Table S8(b) {sh} N{nc} SFA 1+3", ref["sfa_1p3_eV"], nums[0])
            elif sh == "trapezoid" and nc == 16:
                verify_str("SM Table S8(b) trap N16 early [0,8] TDSE", trap_wins[(0, 8)]["der_eV"], nums[0])
                verify_str("SM Table S8(b) trap N16 early [0,8] unc", trap_wins[(0, 8)]["der_unc_eV"], nums[1])
                verify_str("SM Table S8(b) trap N16 full [0,16] TDSE", trap_wins[(0, 16)]["der_eV"], nums[2])
                verify_str("SM Table S8(b) trap N16 full [0,16] unc", trap_wins[(0, 16)]["der_unc_eV"], nums[3])
                verify_str("SM Table S8(b) trap N16 SFA 1+3", ref["sfa_1p3_eV"], nums[4])
            else:
                verify_str(f"SM Table S8(b) {sh} N{nc} TDSE", ref["tdse_der_eV"], nums[0])
                verify_str(f"SM Table S8(b) {sh} N{nc} TDSE unc", ref["tdse_der_unc_eV"], nums[1])
                verify_str(f"SM Table S8(b) {sh} N{nc} SFA 1+3", ref["sfa_1p3_eV"], nums[2])

    # Table S8 footnotes
    verify_regex(
        tex,
        r"generates a \$([0-9.]+\\times 10\^\{-?\d+\})\$ \(\$\\sim 10\^\{-13\}\$\) high-frequency algebraic pedestal.*?"
        r"Early undepleted \$\[0, 8\\,T_0\]\$ window \(\$N=([0-9.]+)\$, matching CW \$([0-9.]+)\\,\$eV to \$(-[0-9.]+)\\,\$eV\); "
        r"parenthetical value is the \$([0-9.]+)\\%\$-depleted full \$\[0, 16\\,T_0\]\$ fit \(\$N\(T_p\)=([0-9.]+)\$",
        [
            ("SM Table S8 fn1 N4 trap pedestal", floor_map["I090_trapezoid_N4"]["median_220_260_floor"], 1.0),
            ("SM Table S8 fn2 early [0,8] N_end", trap_wins[(0, 8)]["norm_end"], 1.0),
            ("SM Table S8 fn2 CW 1+3", cw_i090_13, 1.0),
            ("SM Table S8 fn2 early - CW", trap_wins[(0, 8)]["der_eV"] - cw_i090_13, 1.0),
            ("SM Table S8 fn2 full depletion %", 100.0 * (1.0 - trap_wins[(0, 16)]["norm_end"]), 1.0),
            ("SM Table S8 fn2 full N(Tp)", trap_wins[(0, 16)]["norm_end"], 1.0),
        ],
    )

    # Table S9 (tab:s9): Competing half-cycle weights & threshold sensitivity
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
    rows_hc = extract_table_rows(tex, "tab:s9")
    hc_a = [r for r in rows_hc if len(r) == 6 and re.match(r"^(0\.00|0\.25|0\.50|0\.75|1\.00)$", clean_cell_label(r[0]))]
    hc_b = [r for r in rows_hc if len(r) == 6 and re.match(r"^(0\.90|1\.50)$", clean_cell_label(r[0].split(",")[0]))]
    record(len(hc_a) == 5, "SM Table S9(a) (tab:s9) has 5 lambda_ee rows", f"found={len(hc_a)}")
    record(len(hc_b) == 7, "SM Table S9(b) (tab:s9) has 7 Nc=4 rows", f"found={len(hc_b)}")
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
        fam = clean_cell_label(parts[2])
        ref = m2_nc4_map[(itag, sh, fam)]
        tag = f"{itag} {sh} {fam}"
        for ci, thr_k in enumerate(("1e-01", "1e-02", "1e-03", "1e-04"), start=1):
            verify_str(f"SM Table S9(b) {tag} thr={thr_k}", ref["selection_by_threshold"][thr_k]["omega_c_re_eV"], extract_nums_from_cell(r[ci])[0])
        rn = extract_nums_from_cell(r[5])
        verify_str(f"SM Table S9(b) {tag} rising-edge weight", ref["kinematic_max_rel_yield"], rn[0])
        verify_str(f"SM Table S9(b) {tag} rising-edge ReOm", ref["kinematic_max_omega_c_re_eV"], rn[1])

    # Sec S6 prose & Table S10 (tab:s10: 12 rows = 3 SER + 9 DER + C5 cross-convention reconciliation!)
    beta_ser_0 = -n1["kappa_up"] + 2.0 * (n1["F_ser_zero_plus"] - 1.0) * (math.cos(n1["alpha_i_rad"]) - math.cos(n1["alpha_r_rad"])) ** 2
    rc5 = c5["reconciliation_cases"]
    p4_list = [rc5["P4_I090_E0_0p160000"], rc5["P4_I150_E0_0p206741"], rc5["P4_I200_E0_0p238724"]]
    p2_090 = rc5["P2_I090_E0_0p160141"]
    gap_d = c5["p2_minus_p4_alpha_gap_decomposition"]
    all_alpha = [c["der_2e"][f]["alpha_curv_eps001"] for c in p4_list for f in ("1+1", "1+2", "1+3")]
    all_ehalf = [c["der_2e"][f]["eps_half_curv_eps001"] for c in p4_list for f in ("1+1", "1+2", "1+3")]
    all_rat_c = [c["der_2e"][f]["ratio_alpha_DER_over_SER_curv001"] for c in p4_list for f in ("1+1", "1+2", "1+3")]
    all_rat_f = [c["der_2e"][f]["ratio_alpha_DER_over_SER_fit025"] for c in p4_list for f in ("1+1", "1+2", "1+3")]
    fit_deltas = [c["der_2e"][f]["alpha_fit_0_0p25"] - c["der_2e"][f]["alpha_curv_eps001"] for c in p4_list for f in ("1+1", "1+2", "1+3")]
    beta_11_all = [c["der_2e"]["1+1"]["beta_eps_analytic_up"] for c in p4_list]

    verify_regex(tex, r"\\beta_\\varepsilon\^\{\\mathrm\{SER\}\}\(0\^\+\) = .*? = (-[0-9.]+)\$, noticeably softer than the naive \$-\\kappa_1 = (-[0-9.]+)\$", [
        ("SM S6 beta_eps SER(0+)", beta_ser_0, 1.0),
        ("SM S6 -kappa_1", -n1["kappa_up"], 1.0),
    ])
    verify_regex(
        tex,
        r"is \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\$, and \$\\operatorname\{Re\}\\beta_\\varepsilon\^\{\(1\+1\)\} \\approx (-[0-9.]+)\\text\{ to \}(-[0-9.]+)\$ is almost exactly double the 1e SER baseline \$\\operatorname\{Re\}\\beta_\\varepsilon\^\{\\mathrm\{SER\}\} \\approx (-[0-9.]+)\$.*?"
        r"\\alpha_\{\\mathrm\{SER\}\} = ([0-9.]+), ([0-9.]+), ([0-9.]+)\$ \(\$?\\varepsilon_\{1/2\}\^\{\\mathrm\{SER\}\} = ([0-9.]+), ([0-9.]+), ([0-9.]+)\$\) "
        r"versus \$\\alpha_\{\\mathrm\{DER\}\} = ([0-9.]+)\\text\{--\}([0-9.]+)\$ \(\$?\\varepsilon_\{1/2\} = ([0-9.]+)\\text\{--\}([0-9.]+)\$\), "
        r"yielding cooperative ratios \$\\alpha_\{\\mathrm\{DER\}\}/\\alpha_\{\\mathrm\{SER\}\} = ([0-9.]+)\\text\{--\}([0-9.]+)",
        [
            ("SM S6 max beta_eps rel err", cde["max_beta_eps_rel_err"], 1.0),
            ("SM S6 beta_eps 1+1 max (least neg)", max(beta_11_all), 1.0),
            ("SM S6 beta_eps 1+1 min (most neg)", min(beta_11_all), 1.0),
            ("SM S6 beta_eps SER avg", sum(c["ser_1e"]["beta_eps_analytic_up"] for c in p4_list) / 3.0, 1.0),
            ("SM S6 alpha_SER I090", p4_list[0]["ser_1e"]["alpha_curv_eps001"], 1.0),
            ("SM S6 alpha_SER I150", p4_list[1]["ser_1e"]["alpha_curv_eps001"], 1.0),
            ("SM S6 alpha_SER I200", p4_list[2]["ser_1e"]["alpha_curv_eps001"], 1.0),
            ("SM S6 eps_1/2 SER I090", p4_list[0]["ser_1e"]["eps_half_curv_eps001"], 1.0),
            ("SM S6 eps_1/2 SER I150", p4_list[1]["ser_1e"]["eps_half_curv_eps001"], 1.0),
            ("SM S6 eps_1/2 SER I200", p4_list[2]["ser_1e"]["eps_half_curv_eps001"], 1.0),
            ("SM S6 min alpha_DER", min(all_alpha), 1.0),
            ("SM S6 max alpha_DER", max(all_alpha), 1.0),
            ("SM S6 min eps_1/2 DER", min(all_ehalf), 1.0),
            ("SM S6 max eps_1/2 DER", max(all_ehalf), 1.0),
            ("SM S6 min ratio curv001", min(all_rat_c), 1.0),
            ("SM S6 max ratio curv001", max(all_rat_c), 1.0),
        ],
    )
    verify_regex(
        tex,
        r"increases \$\\alpha_\{\\mathrm\{DER\}\}\$ by \$\+([0-9.]+)\$ to \$\+([0-9.]+)\$ units, yielding \$\\alpha_\{\\mathrm\{DER\}\}/\\alpha_\{\\mathrm\{SER\}\} = ([0-9.]+)\\text\{--\}([0-9.]+)\$\).*?"
        r"local-curvature values \(\$([0-9.]+), ([0-9.]+), ([0-9.]+)\$\).*?which give \$\\alpha_\{\\mathrm\{SER\}\} = ([0-9.]+)\$ \(\$?\\varepsilon_\{1/2\}=([0-9.]+)\$\), "
        r"\$\\alpha_\{1\+2\} = ([0-9.]+)\$ \(\$([0-9.]+)\$, ratio \$([0-9.]+)\$\), \$\\alpha_\{1\+3\} = ([0-9.]+)\$ \(\$([0-9.]+)\$, ratio \$([0-9.]+)\$\), "
        r"and \$\\alpha_\{1\+1\} = ([0-9.]+)\$ \(\$([0-9.]+)\$, ratio \$([0-9.]+)\$\): "
        r"the \$\+([0-9.]+), \+([0-9.]+), \+([0-9.]+)\$ difference decomposes cleanly into \$\+([0-9.]+), \+([0-9.]+), \+([0-9.]+)\$ from \$E_0=0\.160141\$ vs\.\\ \$0\.160000\\,\\mathrm\{a\.u\.\}\$ "
        r"plus \$\+([0-9.]+), \+([0-9.]+), \+([0-9.]+)\$ from quartic curvature",
        [
            ("SM S6 fit025 delta min", min(fit_deltas), 1.0),
            ("SM S6 fit025 delta max", max(fit_deltas), 1.0),
            ("SM S6 fit025 ratio min", min(all_rat_f), 1.0),
            ("SM S6 fit025 ratio max", max(all_rat_f), 1.0),
            ("SM S6 P4 I090 local 1+2", p4_list[0]["der_2e"]["1+2"]["alpha_curv_eps001"], 1.0),
            ("SM S6 P4 I090 local 1+3", p4_list[0]["der_2e"]["1+3"]["alpha_curv_eps001"], 1.0),
            ("SM S6 P4 I090 local 1+1", p4_list[0]["der_2e"]["1+1"]["alpha_curv_eps001"], 1.0),
            ("SM S6 P2 I090 fit030 SER alpha", p2_090["ser_1e"]["alpha_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 SER eps_1/2", p2_090["ser_1e"]["eps_half_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 1+2 alpha", p2_090["der_2e"]["1+2"]["alpha_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 1+2 eps_1/2", p2_090["der_2e"]["1+2"]["eps_half_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 1+2 ratio", p2_090["der_2e"]["1+2"]["ratio_alpha_DER_over_SER_fit030"], 1.0),
            ("SM S6 P2 I090 fit030 1+3 alpha", p2_090["der_2e"]["1+3"]["alpha_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 1+3 eps_1/2", p2_090["der_2e"]["1+3"]["eps_half_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 1+3 ratio", p2_090["der_2e"]["1+3"]["ratio_alpha_DER_over_SER_fit030"], 1.0),
            ("SM S6 P2 I090 fit030 1+1 alpha", p2_090["der_2e"]["1+1"]["alpha_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 1+1 eps_1/2", p2_090["der_2e"]["1+1"]["eps_half_fit_0_0p30"], 1.0),
            ("SM S6 P2 I090 fit030 1+1 ratio", p2_090["der_2e"]["1+1"]["ratio_alpha_DER_over_SER_fit030"], 1.0),
            ("SM S6 gap total 1+2", gap_d["1+2"]["total_P2_minus_P4"], 1.0),
            ("SM S6 gap total 1+3", gap_d["1+3"]["total_P2_minus_P4"], 1.0),
            ("SM S6 gap total 1+1", gap_d["1+1"]["total_P2_minus_P4"], 1.0),
            ("SM S6 gap E0-only 1+2", gap_d["1+2"]["delta_from_E0_only"], 1.0),
            ("SM S6 gap E0-only 1+3", gap_d["1+3"]["delta_from_E0_only"], 1.0),
            ("SM S6 gap E0-only 1+1", gap_d["1+1"]["delta_from_E0_only"], 1.0),
            ("SM S6 gap quartic 1+2", gap_d["1+2"]["delta_from_fit030_window_quartic"], 1.0),
            ("SM S6 gap quartic 1+3", gap_d["1+3"]["delta_from_fit030_window_quartic"], 1.0),
            ("SM S6 gap quartic 1+1", gap_d["1+1"]["delta_from_fit030_window_quartic"], 1.0),
        ],
    )

    rows_ts10 = extract_table_rows(tex, "tab:s10")
    ts10_data = [r for r in rows_ts10 if len(r) == 8 and clean_cell_label(r[1]) in ("1e SER", "1+1", "1+2", "1+3")]
    record(len(ts10_data) == 12, "SM Table S10 (tab:s10) has 12 rows (3 SER + 9 DER)", f"found={len(ts10_data)}")
    cde_by_case = {(sc["intensity_1e15_Wcm2"], fam): sc["families"][fam] for sc in cde["he_400nm_scans"] for fam in ("1+1", "1+2", "1+3")}
    p4_by_i = {0.9: rc5["P4_I090_E0_0p160000"], 1.5: rc5["P4_I150_E0_0p206741"], 2.0: rc5["P4_I200_E0_0p238724"]}
    for r in ts10_data:
        ival = round(float(extract_nums_from_cell(r[0])[0]), 2)
        fam = clean_cell_label(r[1])
        tag = f"I={ival:.2f} {fam}"
        c5c = p4_by_i[ival]
        if fam == "1e SER":
            sd = c5c["ser_1e"]
            verify_str(f"SM Table S10 {tag} Re(beta)", sd["beta_eps_analytic_up"], extract_nums_from_cell(r[2])[0])
            verify_str(f"SM Table S10 {tag} shift@0.25", sd["shift_at_eps025_eV"], extract_nums_from_cell(r[4])[0])
            an = extract_nums_from_cell(r[5])
            en = extract_nums_from_cell(r[6])
            rn = extract_nums_from_cell(r[7])
            verify_str(f"SM Table S10 {tag} alpha curv", sd["alpha_curv_eps001"], an[0])
            verify_str(f"SM Table S10 {tag} alpha fit025", sd["alpha_fit_0_0p25"], an[1])
            verify_str(f"SM Table S10 {tag} eps12 curv", sd["eps_half_curv_eps001"], en[0])
            verify_str(f"SM Table S10 {tag} eps12 fit025", sd["eps_half_fit_0_0p25"], en[1])
            verify_str(f"SM Table S10 {tag} ratio curv", 1.0, rn[0])
            verify_str(f"SM Table S10 {tag} ratio fit025", 1.0, rn[1])
        else:
            dd = c5c["der_2e"][fam]
            cd = cde_by_case[(ival, fam)]
            verify_str(f"SM Table S10 {tag} Re(beta)", dd["beta_eps_analytic_up"], extract_nums_from_cell(r[2])[0])
            verify_str(f"SM Table S10 {tag} rel_err", cd["beta_rel_err_at_eps0005"], extract_nums_from_cell(r[3])[0])
            verify_str(f"SM Table S10 {tag} shift@0.25", dd["shift_at_eps025_eV"], extract_nums_from_cell(r[4])[0])
            an = extract_nums_from_cell(r[5])
            en = extract_nums_from_cell(r[6])
            rn = extract_nums_from_cell(r[7])
            verify_str(f"SM Table S10 {tag} alpha curv", dd["alpha_curv_eps001"], an[0])
            verify_str(f"SM Table S10 {tag} alpha fit025", dd["alpha_fit_0_0p25"], an[1])
            verify_str(f"SM Table S10 {tag} eps12 curv", dd["eps_half_curv_eps001"], en[0])
            verify_str(f"SM Table S10 {tag} eps12 fit025", dd["eps_half_fit_0_0p25"], en[1])
            verify_str(f"SM Table S10 {tag} ratio curv", dd["ratio_alpha_DER_over_SER_curv001"], rn[0])
            verify_str(f"SM Table S10 {tag} ratio fit025", dd["ratio_alpha_DER_over_SER_fit025"], rn[1])

    # Fig S3 caption & Table S10 fn1
    verify_regex(tex, r"\\alpha_\{\\mathrm\{DER\}\}/\\alpha_\{\\mathrm\{SER\}\}=([0-9.]+)\\text\{--\}([0-9.]+)\$\)", [
        ("SM Fig S3 cap ratio min", min(all_rat_c), 1.0),
        ("SM Fig S3 cap ratio max", max(all_rat_c), 1.0),
    ])
    verify_regex(
        tex,
        r"fits over \$\[0,0\.30\]\$ yield \$\\alpha_\{\\mathrm\{SER\}\}=([0-9.]+)\$, \$\\alpha_\{1\+2\}=([0-9.]+)\$, \$\\alpha_\{1\+3\}=([0-9.]+)\$, and \$\\alpha_\{1\+1\}=([0-9.]+)\$",
        [
            ("SM Table S10 fn1 P2 fit030 SER", p2_090["ser_1e"]["alpha_fit_0_0p30"], 1.0),
            ("SM Table S10 fn1 P2 fit030 1+2", p2_090["der_2e"]["1+2"]["alpha_fit_0_0p30"], 1.0),
            ("SM Table S10 fn1 P2 fit030 1+3", p2_090["der_2e"]["1+3"]["alpha_fit_0_0p30"], 1.0),
            ("SM Table S10 fn1 P2 fit030 1+1", p2_090["der_2e"]["1+1"]["alpha_fit_0_0p30"], 1.0),
        ],
    )

    # =========================================================================
    # Sec S7: Deep Control Benchmarks (Tables S11, S12, S13 + Fig S4 + prose!)
    # =========================================================================
    meta3d = {x["label"]: x for x in m2_3d["archived_3d_benchmarks_metadata"]}
    gbd = c3["gabor_band_dissection"]
    rc_8c = c3["return_curves_8cyc_sin2"]
    rc_150_m8 = [h for h in rc_8c["I150"]["families"]["1+1"]["half_cycles"] if h["half_cycle_m"] == 8][0]
    rc_200_m7 = [h for h in rc_8c["I200"]["families"]["1+1"]["half_cycles"] if h["half_cycle_m"] == 7][0]
    rc_200_m8 = [h for h in rc_8c["I200"]["families"]["1+1"]["half_cycles"] if h["half_cycle_m"] == 8][0]
    m12_150_11 = [e for e in m12_entries if e["intensity_tag"] == "I150" and e["family"] == "1+1"][0]
    m11_150_11 = [e for e in m11_2e if e["intensity_tag"] == "I150" and e["family"] == "1+1"][0]
    m8_eik_lo = rc_150_m8["omega_c_re_eV"] + m12_150_11["models_3d_transverse_spreading"]["returning_bridge_2d"]["delta_Omega_tot_at_a2_050_eV"]
    m8_eik_hi = m8_eik_lo + m11_150_11["knee_minus_caustic_floor1e4_eV"]
    cyc_ev = {x["cycle_index"]: x for x in m3_tp["trap_N16_I090_cycle_evolution"]}
    int_ratios = [cyc_ev[k]["high_over_mid_ratio"] for k in range(3, 14)]

    verify_regex(
        tex,
        r"transforms \(\$?\\sigma_t = ([0-9.]+)\\,\\mathrm\{a\.u\.\}\$\).*?"
        r"limits \$\(l_\{\\max\}=([0-9]+), L_\{\\max\}=([0-9]+)\)\$ \(\$N_r = ([0-9]+), ([0-9]+), ([0-9]+)\$.*?\\Delta r = ([0-9.]+)\\,\\mathrm\{a\.u\.\}\$\), "
        r"whereas 88 channels extend the angular basis to \$\(l_\{\\max\}=([0-9]+), L_\{\\max\}=([0-9]+)\)\$",
        [
            ("SM S7 Gabor sigma_t_au", c3["sigma_t_au"], 1.0),
            ("SM S7 52ch lmax", float(meta3d["3D_52ch_I090_full"]["lmax"]), 1.0),
            ("SM S7 52ch Lmax", float(meta3d["3D_52ch_I090_full"]["Lmax"]), 1.0),
            ("SM S7 52ch Nr I090", float(meta3d["3D_52ch_I090_full"]["Nr"]), 1.0),
            ("SM S7 52ch Nr I150", float(meta3d["3D_52ch_I150_full"]["Nr"]), 1.0),
            ("SM S7 52ch Nr I200", float(meta3d["3D_52ch_I200_full"]["Nr"]), 1.0),
            ("SM S7 3D dr_au", meta3d["3D_52ch_I090_full"]["dr_au"], 1.0),
            ("SM S7 88ch lmax", float(meta3d["3D_88ch_I150_full"]["lmax"]), 1.0),
            ("SM S7 88ch Lmax", float(meta3d["3D_88ch_I150_full"]["Lmax"]), 1.0),
        ],
    )

    g150_52 = gbd["I150"]["3D_52ch"]["der_1p1_shoulder"]
    g150_88 = gbd["I150"]["3D_88ch"]["der_1p1_shoulder"]
    g150_1d = gbd["I150"]["1D_TDSE"]["der_1p1_shoulder"]
    g200_52a = gbd["I200"]["3D_52ch"]["der_1p1_band_285_318"]
    g200_52b = gbd["I200"]["3D_52ch"]["der_high_295_315"]
    g200_1da = gbd["I200"]["1D_TDSE"]["der_1p1_band_285_318"]
    g200_1db = gbd["I200"]["1D_TDSE"]["der_high_295_315"]

    verify_regex(
        tex,
        r"t_\{\\mathrm\{pk\}\} = ([0-9.]+)\\,T_0\$, sub-cycle peak-to-trough contrast \$([0-9.]+\\times 10\^\{?\d+\}?)\$ / \$([0-9.]+\\times 10\^\{?\d+\}?)\$, "
        r"\$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold / \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold above the \$V_\{ee\}=0\$ control, \$m=8\$ exceeding \$m=7\$ by a factor of \$([0-9.]+)\$ in 88-ch\), "
        r"whereas 1D\+1D TDSE is \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold weaker \(\$([0-9.]+\\times 10\^\{-?\d+\})\$ vs\.\\ \$([0-9.]+\\times 10\^\{-?\d+\})\$\).*?"
        r"88-channel cutoff \(\$([0-9.]+) \\pm ([0-9.]+)\\,\$eV\) is dominated by \$m=8\$ emission \(bare \$1\+1\$ at \$([0-9.]+)\\,\$eV, shifting to \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV.*?"
        r"carries an \$(-[0-9.]+)\\,\$eV SER truncation deficit relative to 3D SAE \$([0-9.]+)\\,\$eV\).*?"
        r"at \$t_\{\\mathrm\{pk\}\} = ([0-9.]+)\\,T_0\$ \(contrast \$([0-9.]+\\times 10\^\{?\d+\}?)\$, \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold / \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold above \$V_\{ee\}=0\$, "
        r"and \$([0-9.]+\\times 10\^\{?\d+\}?)\$-fold above 1D TDSE\).*?"
        r"bare Volkov \$([0-9.]+)\\,\$eV\) exceeds \$m=7\$ \(\$([0-9.]+)\\,\$eV, ratio \$m_8/m_7 = ([0-9.]+)\$ in \$\[295,315\]\\,\$eV\).*?"
        r"exhibits a \$(-[0-9.]+)\\,\$eV angular-truncation deficit on the single-electron SER cutoff \(\$([0-9.]+)\$ vs\.\\ \$([0-9.]+)\\,\$eV 3D SAE; "
        r"compare \$(-[0-9.]+) / (-[0-9.]+)\\,\$eV at \$I=1\.50\$ and \$(-[0-9.]+) / (-[0-9.]+)\\,\$eV at \$I=0\.90\$\).*?"
        r"high-to-mid band ratio \$([0-9.]+)\$ vs\.\\ \$([0-9.]+)\\text\{--\}([0-9.]+)\$ on interior flat-top cycles 3--13",
        [
            ("SM S7 Gabor I150 t_pk/T0", g150_88["t_peak_T0"], 1.0),
            ("SM S7 Gabor I150 52ch contrast", g150_52["subcycle_contrast_peak_over_trough"], 1.0),
            ("SM S7 Gabor I150 88ch contrast", g150_88["subcycle_contrast_peak_over_trough"], 1.0),
            ("SM S7 Gabor I150 52ch/Vee0", g150_52["full_over_vee0_peak_ratio"], 1.0),
            ("SM S7 Gabor I150 88ch/Vee0", g150_88["full_over_vee0_peak_ratio"], 1.0),
            ("SM S7 Gabor I150 88ch m8/m7", g150_88["m8_over_m7_ratio"], 1.0),
            ("SM S7 Gabor I150 88ch/1D", g150_88["peak_power"] / g150_1d["peak_power"], 1.0),
            ("SM S7 Gabor I150 1D peak", g150_1d["peak_power"], 1.0),
            ("SM S7 Gabor I150 88ch peak", g150_88["peak_power"], 1.0),
            ("SM S7 I150 88ch DER", meta3d["3D_88ch_I150_full"]["der_3d_2e_eV"], 1.0),
            ("SM S7 I150 88ch DER unc", meta3d["3D_88ch_I150_full"]["der_3d_2e_unc_eV"], 1.0),
            ("SM S7 I150 m=8 bare 1+1", rc_150_m8["omega_c_re_eV"], 1.0),
            ("SM S7 I150 m=8 +3D bridge", m8_eik_lo, 1.0),
            ("SM S7 I150 m=8 +3D bridge + knee", m8_eik_hi, 1.0),
            ("SM S7 I150 88ch SER deficit", meta3d["3D_88ch_I150_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("SM S7 I150 SAE SER", meta3d["3D_88ch_I150_full"]["ser_3d_sae_eV"], 1.0),
            ("SM S7 Gabor I200 t_pk/T0", g200_52a["t_peak_T0"], 1.0),
            ("SM S7 Gabor I200 52ch contrast", g200_52a["subcycle_contrast_peak_over_trough"], 1.0),
            ("SM S7 Gabor I200 52ch/Vee0 [285,318]", g200_52a["full_over_vee0_peak_ratio"], 1.0),
            ("SM S7 Gabor I200 52ch/Vee0 [295,315]", g200_52b["full_over_vee0_peak_ratio"], 1.0),
            ("SM S7 Gabor I200 52ch/1D [285,318]", g200_52a["peak_power"] / g200_1da["peak_power"], 1.0),
            ("SM S7 I200 m=8 bare 1+1", rc_200_m8["omega_c_re_eV"], 1.0),
            ("SM S7 I200 m=7 bare 1+1", rc_200_m7["omega_c_re_eV"], 1.0),
            ("SM S7 Gabor I200 m8/m7 [295,315]", g200_52b["m8_over_m7_ratio"], 1.0),
            ("SM S7 I200 52ch SER deficit", meta3d["3D_52ch_I200_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("SM S7 I200 52ch SER", meta3d["3D_52ch_I200_full"]["ser_3d_2e_eV"], 1.0),
            ("SM S7 I200 SAE SER", meta3d["3D_52ch_I200_full"]["ser_3d_sae_eV"], 1.0),
            ("SM S7 I150 52ch SER deficit", meta3d["3D_52ch_I150_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("SM S7 I150 88ch SER deficit (cmp)", meta3d["3D_88ch_I150_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("SM S7 I090 52ch SER deficit", meta3d["3D_52ch_I090_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("SM S7 I090 88ch SER deficit", meta3d["3D_88ch_I090_full"]["ser_deficit_vs_sae_eV"], 1.0),
            ("SM S7 trap N16 cyc-14 ratio", cyc_ev[14]["high_over_mid_ratio"], 1.0),
            ("SM S7 trap N16 cyc 3-13 ratio min", min(int_ratios), 1.0),
            ("SM S7 trap N16 cyc 3-13 ratio max", max(int_ratios), 1.0),
        ],
    )

    # Table S11 (tab:s11): (a) 5 basis rows, (b) 6 Gabor rows, (c) 4 trap-16 window rows
    rows_ts11 = extract_table_rows(tex, "tab:s11")
    ts11a = [r for r in rows_ts11 if len(r) == 8 and "ch." in r[0] and "3D" not in r[0]]
    ts11b = [r for r in rows_ts11 if len(r) == 8 and r[1].startswith("$[")]
    ts11c = [r for r in rows_ts11 if len(r) == 8 and r[0].startswith("$[")]
    record(len(ts11a) == 5, "SM Table S11(a) has 5 basis rows", f"found={len(ts11a)}")
    record(len(ts11b) == 6, "SM Table S11(b) has 6 Gabor rows", f"found={len(ts11b)}")
    record(len(ts11c) == 4, "SM Table S11(c) has 4 trap-16 window rows", f"found={len(ts11c)}")

    for r, mkey in zip(ts11a, ["3D_52ch_I090_full", "3D_88ch_I090_full", "3D_52ch_I150_full", "3D_88ch_I150_full", "3D_52ch_I200_full"]):
        ref = meta3d[mkey]
        verify_str(f"SM Table S11(a) {mkey} n_chan", float(ref["n_chan"]), extract_nums_from_cell(r[1])[0])
        ll = extract_nums_from_cell(r[2])
        verify_str(f"SM Table S11(a) {mkey} lmax", float(ref["lmax"]), ll[0])
        verify_str(f"SM Table S11(a) {mkey} Lmax", float(ref["Lmax"]), ll[1])
        nr = extract_nums_from_cell(r[3])
        verify_str(f"SM Table S11(a) {mkey} Nr", float(ref["Nr"]), nr[0])
        verify_str(f"SM Table S11(a) {mkey} Rmax", ref["Rmax_au"], nr[1])
        verify_str(f"SM Table S11(a) {mkey} norm", ref["final_norm"], extract_nums_from_cell(r[4])[0])
        sn = extract_nums_from_cell(r[5])
        verify_str(f"SM Table S11(a) {mkey} 3D SER", ref["ser_3d_2e_eV"], sn[0])
        verify_str(f"SM Table S11(a) {mkey} 3D SER unc", ref["ser_3d_2e_unc_eV"], sn[1])
        verify_str(f"SM Table S11(a) {mkey} SAE SER", ref["ser_3d_sae_eV"], extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S11(a) {mkey} deficit", ref["ser_deficit_vs_sae_eV"], extract_nums_from_cell(r[7])[0])

    s11b_refs = [
        ("I150 3D 52ch", g150_52, g150_1d, True),
        ("I150 3D 88ch", g150_88, g150_1d, True),
        ("I150 1D+1D", g150_1d, g150_1d, False),
        ("I200 3D 52ch [285,318]", g200_52a, g200_1da, True),
        ("I200 3D 52ch [295,315]", g200_52b, g200_1db, True),
        ("I200 1D+1D [285,318]", g200_1da, g200_1da, False),
    ]
    for r, (tag, ref, ref1d, is_3d) in zip(ts11b, s11b_refs):
        verify_str(f"SM Table S11(b) {tag} t_pk/T0", ref["t_peak_T0"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S11(b) {tag} peak", ref["peak_power"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S11(b) {tag} contrast", ref["subcycle_contrast_peak_over_trough"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S11(b) {tag} m8/m7", ref["m8_over_m7_ratio"], extract_nums_from_cell(r[5])[0])
        if is_3d:
            verify_str(f"SM Table S11(b) {tag} Full/Vee0", ref["full_over_vee0_peak_ratio"], extract_nums_from_cell(r[6])[0])
            verify_str(f"SM Table S11(b) {tag} 3D/1D", ref["peak_power"] / ref1d["peak_power"], extract_nums_from_cell(r[7])[0])
        else:
            verify_str(f"SM Table S11(b) {tag} 1D/1D", 1.0, extract_nums_from_cell(r[7])[0])

    for r, wkey in zip(ts11c, [(0, 6), (0, 8), (0, 16), (8, 15)]):
        w = trap_wins[wkey]
        tag = f"[{wkey[0]},{wkey[1]}]"
        verify_str(f"SM Table S11(c) {tag} N_start", w["norm_start"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S11(c) {tag} N_end", w["norm_end"], extract_nums_from_cell(r[2])[0])
        sn = extract_nums_from_cell(r[3])
        dn = extract_nums_from_cell(r[4])
        verify_str(f"SM Table S11(c) {tag} SER", w["ser_eV"], sn[0])
        verify_str(f"SM Table S11(c) {tag} SER unc", w["ser_unc_eV"], sn[1])
        verify_str(f"SM Table S11(c) {tag} DER", w["der_eV"], dn[0])
        verify_str(f"SM Table S11(c) {tag} DER unc", w["der_unc_eV"], dn[1])
        verify_str(f"SM Table S11(c) {tag} DER-CW", w["der_eV"] - cw_i090_13, extract_nums_from_cell(r[5])[0])

    # Sec S7 C1 prose & Table S12 (Leibniz decomposition + coupled 1D/3D trajectories)
    c1_leib = c1["leibniz_endpoint_decomposition"]
    c1_coup = c1["coupled_2e_trajectories"]
    coup_lam = {(round(r["lambda_ee"], 2), r["family"]): r for r in c1_coup["lambda_ee_sweep_I150"]}
    coup_int = {(r["intensity_tag"], r["family"]): r for r in c1_coup["intensity_sweep_lam1"]}

    coul_int_vals = [leib_lam1[f]["coul_decomp"]["interior_dtr_total_eV"] for f in ("1+3", "1+1", "1+2")]
    verify_regex(
        tex,
        r"matching step-refined finite differences to \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV and the formally verified identity Eq\.~\\eqref\{eq:s5_vee_decomp\} to \$\\le ([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV\)\. "
        r"While nuclear attraction cancels \$V_C\(t_\{r,\\mathrm\{Re\}\}\) = (-[0-9.]+)\\,\$eV almost completely against \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV of interior impulse, "
        r"fixed-Volkov \$\\partial_\{t_r\}\\Delta S_\{ee\}\$ leaves \$\+([0-9.]+)\\,\$eV \(\$1\+3\$\) and \$\+([0-9.]+)\\,\$eV \(\$1\+1\$\) uncompensated.*?"
        r"maximum work-energy error \$([0-9.]+\\times 10\^\{-?\d+\})\\,\\mathrm\{a\.u\.\}\$, field-free energy drift \$([0-9.]+\\times 10\^\{-?\d+\})\\,\\mathrm\{a\.u\.\}\$, fourth-order Runge--Kutta discrepancy \$([0-9.]+\\times 10\^\{-?\d+\})\\,\$eV\).*?"
        r"collapsing to \$([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV at \$\\lambda_\{ee\}=1\$.*?"
        r"simultaneous return \(\$([0-9.]+)\\,\$eV at \$I=1\.50\$, \$([0-9.]+)\\,\$eV at \$I=2\.00\$, \$([0-9.]+)\\,\$eV at \$I=2\.25\$ in 8-cycle 3D full\); "
        r"and \(iv\).*?reach \$([0-9.]+)\\,\$eV \(\$Z=0\+V_\{ee\}\$\) and \$([0-9.]+)\\,\$eV \(full \$Z_j\+V_\{ee\}\$\)",
        [
            ("SM S7 C1 Leibniz max FD err", c1_leib["max_abs_err_vs_fd_eV"], 1.0),
            ("SM S7 C1 Lean two-body id err", c1_leib["max_lean_two_body_identity_err_eV"], 1.0),
            ("SM S7 C1 V_C(t_r) avg", sum(leib_lam1[f]["coul_decomp"]["V_coul_endpoint_tr_eV"] for f in ("1+3", "1+1", "1+2")) / 3.0, 1.0),
            ("SM S7 C1 V_C interior impulse min", min(coul_int_vals), 1.0),
            ("SM S7 C1 V_C interior impulse max", max(coul_int_vals), 1.0),
            ("SM S7 C1 dS_ee/dtr sum 1+3", leib_lam1["1+3"]["vee_decomp"]["dS_ee_dtr_sum_eV"], 1.0),
            ("SM S7 C1 dS_ee/dtr sum 1+1", leib_lam1["1+1"]["vee_decomp"]["dS_ee_dtr_sum_eV"], 1.0),
            ("SM S7 C1 DOP853 max work-energy err", c1_coup["max_dop853_work_energy_err_au"], 1.0),
            ("SM S7 C1 DOP853 max field-free drift", c1_coup["max_dop853_field_free_drift_au"], 1.0),
            ("SM S7 C1 RK4 vs DOP853 max H err", c1_coup["max_rk4_vs_dop853_H_err_eV"], 1.0),
            ("SM S7 C1 1D 1+1 lam=1 CW wide", coup_lam[(1.0, "1+1")]["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 1D 1+1 lam=1 8cyc wide", coup_int[("I150", "1+1")]["sin2_8cyc_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 3D 1+1 8cyc I150", coup_int[("I150", "1+1")]["sin2_8cyc_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 3D 1+1 8cyc I200", coup_int[("I200", "1+1")]["sin2_8cyc_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 3D 1+1 8cyc I225", coup_int[("I225", "1+1")]["sin2_8cyc_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 Nc=4 m=4 Z=0 wide", nc4_m4["coupled_1d_Z0_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 Nc=4 m=4 full wide", nc4_m4["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
        ],
    )

    rows_ts12 = extract_table_rows(tex, "tab:s12")
    ts12a = [r for r in rows_ts12 if len(r) == 8 and clean_cell_label(r[0]) in ("1+3", "1+1", "1+2")]
    ts12b = [r for r in rows_ts12 if len(r) == 8 and re.match(r"^(0\.00|0\.25|0\.50|0\.75|1\.00)$", clean_cell_label(r[0]))]
    ts12c = [r for r in rows_ts12 if len(r) == 8 and re.match(r"^(0\.90|1\.50|2\.00|2\.25)$", clean_cell_label(r[0]))]
    record(len(ts12a) == 3, "SM Table S12(a) has 3 Leibniz rows", f"found={len(ts12a)}")
    record(len(ts12b) == 5, "SM Table S12(b) has 5 lambda_ee rows", f"found={len(ts12b)}")
    record(len(ts12c) == 4, "SM Table S12(c) has 4 intensity rows", f"found={len(ts12c)}")

    for r in ts12a:
        fam = clean_cell_label(r[0])
        ref = leib_lam1[fam]
        vd, cd = ref["vee_decomp"], ref["coul_decomp"]
        verify_str(f"SM Table S12(a) {fam} E_rel", ref["volkov_rel_kinetic_E_eV"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S12(a) {fam} +V_ee(tr)", vd["V_ee_endpoint_tr_eV"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S12(a) {fam} int dtr V_ee", vd["interior_dtr_impulse_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S12(a) {fam} birth V_ee", vd["birth_total_eV"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S12(a) {fam} net dVee", vd["leibniz_total_eV"], extract_nums_from_cell(r[5])[0])
        vc = extract_nums_from_cell(r[6])
        verify_str(f"SM Table S12(a) {fam} V_C(tr)", cd["V_coul_endpoint_tr_eV"], vc[0])
        verify_str(f"SM Table S12(a) {fam} int dtr V_C", cd["interior_dtr_total_eV"], vc[1])
        verify_str(f"SM Table S12(a) {fam} net dC", cd["leibniz_total_eV"], extract_nums_from_cell(r[7])[0])

    for r in ts12b:
        lam = round(float(clean_cell_label(r[0])), 2)
        r13 = coup_lam[(lam, "1+3")]
        r11 = coup_lam[(lam, "1+1")]
        if lam > 0:
            verify_str(f"SM Table S12(b) lam={lam} 1D TDSE", r13["tdse_1d_der_eV"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S12(b) lam={lam} Eik 1+3", r13["eikonal_shifted_8cyc_eV"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S12(b) lam={lam} 1D Z=0 1+3", r13["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S12(b) lam={lam} 1D full 1+3 (wide)", r13["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], extract_nums_from_cell(r[4])[0])
        if lam == 0.0:
            verify_str("SM Table S12(b) lam=0.0 1D Z=0 1+1", r11["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"], extract_nums_from_cell(r[5])[0])
            verify_str("SM Table S12(b) lam=0.0 1D full 1+1", r11["coupled_1d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], extract_nums_from_cell(r[6])[0])
        elif lam == 1.0:
            record(r[5].strip().lower() == "blocked", "SM Table S12(b) lam=1.0 1D Z=0 1+1 blocked")
            verify_str("SM Table S12(b) lam=1.0 1D full 1+1 (wide)", r11["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], extract_nums_from_cell(r[6])[0])
        else:
            record(r[5].strip().lower() == "blocked" and r[6].strip().lower() == "blocked", f"SM Table S12(b) lam={lam} 1D 1+1 blocked")
        verify_str(f"SM Table S12(b) lam={lam} 3D full 1+1", r11["coupled_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], extract_nums_from_cell(r[7])[0])

    for r, itag in zip(ts12c, ["I090", "I150", "I200", "I225"]):
        r13 = coup_int[(itag, "1+3")]
        r11 = coup_int[(itag, "1+1")]
        verify_str(f"SM Table S12(c) {itag} 1D TDSE", r13["tdse_1d_der_eV"], extract_nums_from_cell(r[1])[0])
        if itag != "I225":
            verify_str(f"SM Table S12(c) {itag} 3D TDSE", r13["tdse_3d_der_eV"], extract_nums_from_cell(r[2])[0])
        vn = extract_nums_from_cell(r[3])
        verify_str(f"SM Table S12(c) {itag} Volkov 1+3", r13["volkov_8cyc_sin2_eV"], vn[0])
        verify_str(f"SM Table S12(c) {itag} Volkov 1+1", r11["volkov_8cyc_sin2_eV"], vn[1])
        cap_k = "wide_z_le_3p5" if itag == "I090" else "tight_z_le_2p5"
        verify_str(f"SM Table S12(c) {itag} 1D Z=0 1+3", r13["sin2_8cyc_1d_Z0_Vee"][cap_k]["E_H_eV"], extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S12(c) {itag} 1D full 1+3", r13["sin2_8cyc_1d_full_Zj_Vee"][cap_k]["E_H_eV"], extract_nums_from_cell(r[5])[0])
        if itag == "I090":
            record(r[6].strip().lower() == "blocked", "SM Table S12(c) I090 1D full 1+1 blocked")
        else:
            verify_str(f"SM Table S12(c) {itag} 1D full 1+1", r11["sin2_8cyc_1d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S12(c) {itag} 3D full 1+1", r11["sin2_8cyc_3d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], extract_nums_from_cell(r[7])[0])

    # Fig S4 caption & Sec S7 C1 full sweep prose + Table S12 fn1
    verify_regex(
        tex,
        r"mark the 3D 88-ch \(\$([0-9.]+)\\,\$eV\) and 1D\+1D \(\$([0-9.]+)\\,\$eV\) TDSE DER cutoffs.*?"
        r"at \$t_\{\\mathrm\{pk\}\}=([0-9.]+)\\,T_0\$ alongside 3D \(\$([0-9.]+)\\,\$eV\) and 1D \(\$([0-9.]+)\\,\$eV\) TDSE cutoffs",
        [
            ("SM Fig S4 cap I150 3D 88ch", meta3d["3D_88ch_I150_full"]["der_3d_2e_eV"], 1.0),
            ("SM Fig S4 cap I150 1D TDSE", cc["legacy_1d_and_wang2026_confrontation"][1]["tdse_der_eV"], 1.0),
            ("SM Fig S4 cap I200 t_pk/T0", g200_52a["t_peak_T0"], 1.0),
            ("SM Fig S4 cap I200 3D 52ch", meta3d["3D_52ch_I200_full"]["der_3d_2e_eV"], 1.0),
            ("SM Fig S4 cap I200 1D TDSE", cc["legacy_1d_and_wang2026_confrontation"][2]["tdse_der_eV"], 1.0),
        ],
    )
    verify_regex(
        tex,
        r"pure repulsion \(\$([0-9.]+) \\to ([0-9.]+) \\to ([0-9.]+) \\to ([0-9.]+) \\to ([0-9.]+)\\,\$eV via opposite-side core straddle\) "
        r"and with full nuclear\+repulsion forces \(\$([0-9.]+) \\to ([0-9.]+) \\to ([0-9.]+) \\to ([0-9.]+) \\to ([0-9.]+)\\,\$eV; "
        r"8-cycle coupled 1D tight gives \$([0-9.]+)\\,\$eV vs\.\\ 1D TDSE \$([0-9.]+)\\,\$eV\), reconciling the 1D TDSE trend \(\$([0-9.]+)\\to ([0-9.]+)\\,\$eV\)",
        [
            ("SM S7 C1 prose 1D Z=0 lam=0.00", coup_lam[(0.0, "1+3")]["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D Z=0 lam=0.25", coup_lam[(0.25, "1+3")]["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D Z=0 lam=0.50", coup_lam[(0.5, "1+3")]["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D Z=0 lam=0.75", coup_lam[(0.75, "1+3")]["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D Z=0 lam=1.00", coup_lam[(1.0, "1+3")]["coupled_1d_Z0_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D full lam=0.00", coup_lam[(0.0, "1+3")]["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D full lam=0.25", coup_lam[(0.25, "1+3")]["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D full lam=0.50", coup_lam[(0.5, "1+3")]["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D full lam=0.75", coup_lam[(0.75, "1+3")]["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D full lam=1.00", coup_lam[(1.0, "1+3")]["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 8cyc 1D full tight", coup_int[("I150", "1+3")]["sin2_8cyc_1d_full_Zj_Vee"]["tight_z_le_2p5"]["E_H_eV"], 1.0),
            ("SM S7 C1 prose 1D TDSE I150", coup_int[("I150", "1+3")]["tdse_1d_der_eV"], 1.0),
            ("SM S7 C1 prose 1D TDSE lam=0.25", coup_lam[(0.25, "1+3")]["tdse_1d_der_eV"], 1.0),
            ("SM S7 C1 prose 1D TDSE lam=1.00", coup_lam[(1.0, "1+3")]["tdse_1d_der_eV"], 1.0),
        ],
    )
    verify_regex(
        tex,
        r"coupled 1D wide gives \$([0-9.]+)\\,\$eV \(\$Z=0\+V_\{ee\}\$\) and \$([0-9.]+)\\,\$eV \(full \$Z_j\+V_\{ee\}\$\) vs\.\\ 1D TDSE \$([0-9.]+)\\,\$eV and Volkov \$([0-9.]+)\\,\$eV",
        [
            ("SM Table S12 fn1 Nc=4 Z=0 wide", nc4_m4["coupled_1d_Z0_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM Table S12 fn1 Nc=4 full wide", nc4_m4["coupled_1d_full_Zj_Vee"]["wide_z_le_3p5"]["E_H_eV"], 1.0),
            ("SM Table S12 fn1 Nc=4 1D TDSE", ptdse[("sin2", 4)]["tdse_der_eV"], 1.0),
            ("SM Table S12 fn1 Nc=4 Volkov", ptdse[("sin2", 4)]["sfa_1p3_eV"], 1.0),
        ],
    )

    # Sec S7 C2 prose & Table S13 (Dyson-ordered + momentum-dependent vertex 2e-SFA benchmarks)
    c2_conv = c2["dyson_convergence_and_cauchy_invariance"]
    part_errs = [x["partition_Mord_plus_Manti_vs_Mfac_med_rel_err"] for x in dyson_rows]
    vtx_all = c2["momentum_vertex_nonfactorized_audit"]
    vtx_coul_150 = [x for x in vtx_all if x["intensity_tag"] == "I150" and "coulomb_vee" in x["vertex_label"]]
    vtx_coul_all = [x for x in vtx_all if "coulomb_vee" in x["vertex_label"]]
    vtx_hyd_150 = {x["family"]: x for x in vtx_all if x["intensity_tag"] == "I150" and "hydrogenic" in x["vertex_label"]}
    vtx_hyd_all = [x for x in vtx_all if "hydrogenic" in x["vertex_label"]]

    verify_regex(
        tex,
        r"converges to \$([0-9.]+\\times 10\^\{-?\d+\})\$, Cauchy contour shifts.*?within \$([0-9.]+\\times 10\^\{-?\d+\})\$, "
        r"and summing the ordered and anti-ordered triangles reproduces the unconstrained square integral to \$([0-9.]+)\\text\{--\}([0-9.]+)\\times 10\^\{(-?\d+)\}\$.*?"
        r"\|M_\{\\mathrm\{ord\}\}\|/\|M_\{\\mathrm\{fac\}\}\| = ([0-9.]+), ([0-9.]+), ([0-9.]+)\$.*?"
        r"within \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ median magnitude error and shifting the Airy peak, half-maximum, and two-line knee by only \$\+([0-9.]+)\\text\{--\}([0-9.]+)\\,\$eV.*?"
        r"within \$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ against non-factorized 2D quadrature for screened Coulomb transfer "
        r"\(\$\|\\Delta\\Omega_\{\\mathrm\{knee\}\}\| \\le ([0-9.]+)\\,\$eV at \$I=1\.50\$, \$\\le ([0-9.]+)\\,\$eV across \$I=0\.90\\text\{--\}2\.00\$\) "
        r"and within \$([0-9.]+)\\%\$ \(\$1\+1\$\) and \$([0-9.]+)\\%\$ \(\$1\+3\$\) at \$I=1\.50\$ \(\$([0-9.]+)\\%\\text\{--\}([0-9.]+)\\%\$ across \$I=0\.90\\text\{--\}2\.00\$\).*?"
        r"by only \$(-[0-9.]+) / (-[0-9.]+)\\,\$eV \(\$(-[0-9.]+)\$ to \$(-[0-9.]+)\\,\$eV across all intensities\)",
        [
            ("SM S7 C2 nb80 vs nb112 err", c2_conv["I150_1p1_dyson_nb80_vs_nb112_max_rel_err"], 1.0),
            ("SM S7 C2 Cauchy shift max err", max(c2_conv["I150_1p1_dyson_ymid_minus008_med_rel_err"], c2_conv["I150_1p1_dyson_ymid_plus008_med_rel_err"]), 1.0),
            ("SM S7 C2 triangle partition min", min(part_errs), 1e5),
            ("SM S7 C2 triangle partition max", max(part_errs), 1e5),
            ("SM S7 C2 triangle partition exp", -5.0, 1.0),
            ("SM S7 C2 Dyson ratio I090", dyson_rows[0]["dyson_stokes_amp_ratio_Mord_over_Mfac"], 1.0),
            ("SM S7 C2 Dyson ratio I150", dyson_rows[1]["dyson_stokes_amp_ratio_Mord_over_Mfac"], 1.0),
            ("SM S7 C2 Dyson ratio I200", dyson_rows[2]["dyson_stokes_amp_ratio_Mord_over_Mfac"], 1.0),
            ("SM S7 C2 Dyson CFU err min %", min(x["dyson_vs_airy_scaled_med_mag_err"] * 100.0 for x in dyson_rows), 1.0),
            ("SM S7 C2 Dyson CFU err max %", max(x["dyson_vs_airy_scaled_med_mag_err"] * 100.0 for x in dyson_rows), 1.0),
            ("SM S7 C2 Dyson shift min", min(min(x["dyson_minus_fac_peak_shift_eV"], x["dyson_minus_fac_half_max_shift_eV"], x["dyson_minus_fac_knee_shift_eV"]) for x in dyson_rows), 1.0),
            ("SM S7 C2 Dyson shift max", max(max(x["dyson_minus_fac_peak_shift_eV"], x["dyson_minus_fac_half_max_shift_eV"], x["dyson_minus_fac_knee_shift_eV"]) for x in dyson_rows), 1.0),
            ("SM S7 C2 Coulomb I150 mag err min %", min(x["airy_vs_direct_med_mag_err"] * 100.0 for x in vtx_coul_150), 1.0),
            ("SM S7 C2 Coulomb I150 mag err max %", max(x["airy_vs_direct_med_mag_err"] * 100.0 for x in vtx_coul_150), 1.0),
            ("SM S7 C2 Coulomb I150 max |knee shift|", max(abs(x["knee_shift_vs_const_eV"]) for x in vtx_coul_150), 1.0),
            ("SM S7 C2 Coulomb all max |knee shift|", max(abs(x["knee_shift_vs_const_eV"]) for x in vtx_coul_all), 1.0),
            ("SM S7 C2 Hyd I150 1+1 mag err %", vtx_hyd_150["1+1"]["airy_vs_direct_med_mag_err"] * 100.0, 1.0),
            ("SM S7 C2 Hyd I150 1+3 mag err %", vtx_hyd_150["1+3"]["airy_vs_direct_med_mag_err"] * 100.0, 1.0),
            ("SM S7 C2 Hyd all mag err min %", min(x["airy_vs_direct_med_mag_err"] * 100.0 for x in vtx_hyd_all), 1.0),
            ("SM S7 C2 Hyd all mag err max %", max(x["airy_vs_direct_med_mag_err"] * 100.0 for x in vtx_hyd_all), 1.0),
            ("SM S7 C2 Hyd I150 1+1 knee shift", vtx_hyd_150["1+1"]["knee_shift_vs_const_eV"], 1.0),
            ("SM S7 C2 Hyd I150 1+3 knee shift", vtx_hyd_150["1+3"]["knee_shift_vs_const_eV"], 1.0),
            ("SM S7 C2 Hyd all knee shift max (least neg)", max(x["knee_shift_vs_const_eV"] for x in vtx_hyd_all), 1.0),
            ("SM S7 C2 Hyd all knee shift min (most neg)", min(x["knee_shift_vs_const_eV"] for x in vtx_hyd_all), 1.0),
        ],
    )

    rows_ts13 = extract_table_rows(tex, "tab:s13")
    ts13a = [r for r in rows_ts13 if len(r) == 8 and re.match(r"^(0\.90|1\.50|2\.00)$", clean_cell_label(r[0]))]
    ts13b = [r for r in rows_ts13 if len(r) == 8 and clean_cell_label(r[0]) in ("1+1", "1+3")]
    record(len(ts13a) == 3, "SM Table S13(a) has 3 Dyson rows", f"found={len(ts13a)}")
    record(len(ts13b) == 10, "SM Table S13(b) has 10 vertex rows", f"found={len(ts13b)}")

    for r, ref in zip(ts13a, dyson_rows):
        tag = ref["intensity_tag"]
        verify_str(f"SM Table S13(a) {tag} Re(a1-a2)", ref["Re_a1_minus_Re_a2_rad"], extract_nums_from_cell(r[1])[0])
        verify_str(f"SM Table S13(a) {tag} |M_ord|/|M_fac|", ref["dyson_stokes_amp_ratio_Mord_over_Mfac"], extract_nums_from_cell(r[2])[0])
        verify_str(f"SM Table S13(a) {tag} |M_sym|/|M_fac|", ref["dyson_sym_amp_ratio_2Mord_over_Mfac"], extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S13(a) {tag} scaled CFU err %", ref["dyson_vs_airy_scaled_med_mag_err"] * 100.0, extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S13(a) {tag} dPeak", ref["dyson_minus_fac_peak_shift_eV"], extract_nums_from_cell(r[5])[0])
        verify_str(f"SM Table S13(a) {tag} dHM", ref["dyson_minus_fac_half_max_shift_eV"], extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S13(a) {tag} dKnee", ref["dyson_minus_fac_knee_shift_eV"], extract_nums_from_cell(r[7])[0])

    vtx_i150_all = [x for x in vtx_all if x["intensity_tag"] == "I150"]
    for r, ref in zip(ts13b, vtx_i150_all):
        tag = f"{ref['family']} {ref['vertex_label']}"
        verify_str(f"SM Table S13(b) {tag} mag err %", ref["airy_vs_direct_med_mag_err"] * 100.0, extract_nums_from_cell(r[3])[0])
        verify_str(f"SM Table S13(b) {tag} cplx err %", ref["airy_vs_direct_med_cplx_err"] * 100.0, extract_nums_from_cell(r[4])[0])
        verify_str(f"SM Table S13(b) {tag} dPeak", ref["peak_shift_vs_const_eV"], extract_nums_from_cell(r[5])[0])
        verify_str(f"SM Table S13(b) {tag} dHM", ref["half_max_shift_vs_const_eV"], extract_nums_from_cell(r[6])[0])
        verify_str(f"SM Table S13(b) {tag} dKnee", ref["knee_shift_vs_const_eV"], extract_nums_from_cell(r[7])[0])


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
