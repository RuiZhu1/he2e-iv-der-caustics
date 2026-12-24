#!/usr/bin/env python3
"""
Phase 1 — Campaign C: Coulomb / Mutual V_ee Caustic Shifts & 3D/1D TDSE Confrontation
=====================================================================================
Produces:
  - results/coulomb_vee_tdse_comparison.json
  - results/coulomb_vee_tdse_comparison.csv
  - results/coulomb_vee_tdse_spectra.npz     (1D+1D lambda_ee sweep spectra for diagnostics)

Covers:
  1. Exact three-term first-order eikonal nuclear-Coulomb + mutual V_ee caustic shifts
     (notes/theory.md Eqs. 64-65) across He 400 nm intensities I = 0.90, 1.50, 2.00,
     2.25 x 10^15 W/cm^2 and all three return families (1+2, 1+3, 1+1).
  2. Converged 1D+1D TDSE (bin/tdse2e_1d1d, strictly OOM-guarded, reflection-free quartic CAP)
     continuous correlation dial lambda_ee in {0.0, 0.25, 0.50, 0.75, 1.0} at He 400 nm
     I = 1.50 x 10^15 W/cm^2 (Nx = 961, dx = 0.25, Xmax = 120 a.u., W = 50 a.u., dt = 0.04),
     explicitly separating:
       (a) static ground-state binding shift Ip1(lambda_ee) = E_He+ - E0(lambda_ee)
       (b) dynamic continuum eikonal Coulomb + V_ee shift Delta_Omega_(Coul+ee)(lambda_ee)
     and confronting against extracted 1D+1D TDSE SER & DER knees and plateau yields.
  3. Direct confrontation against ALL verified LineShine 3D+3D TDSE benchmarks in
     legacy_code/p1_lineshine_3d_benchmarks/ (I = 0.90 [52ch/88ch/dr128], 1.50 [52ch/88ch],
     2.00 [52ch] x 10^15 W/cm^2), legacy Paper I 1D+1D intensity & lambda_ee scans, and
     Wang et al. (Nat. Photon. 2026) 400 nm I = 2.25 x 10^15 W/cm^2 reference.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.coulomb_vee_tdse import (
    WANG_2026_REF,
    compute_eikonal_coulomb_vee_shift,
    extract_unified_ser_der_cutoffs,
    load_lineshine_3d_benchmarks,
    run_tdse2e_1d1d,
)
from src.der_caustics import (
    LaserPulse,
    compute_der_uniform_airy_spectrum,
    solve_der_caustic,
    solve_finite_pulse_2e_caustic,
)
from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report
from src.ser_caustics import (
    EV_PER_AU,
    I0_HE_EV,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    hhg_hann2_spectrum,
    load_trace_csv,
)
from tests.tdse_benchmark_utils import LEGACY_BENCH, load_json, load_legacy_1d_ser_summary

RESULTS_DIR = ROOT / "results"
JSON_OUT = RESULTS_DIR / "coulomb_vee_tdse_comparison.json"
CSV_OUT = RESULTS_DIR / "coulomb_vee_tdse_comparison.csv"
SPEC_NPZ_OUT = RESULTS_DIR / "coulomb_vee_tdse_spectra.npz"

# Exact soft-core 1D He+(1s) binding energy for Z=2, a2=0.50 (dx=0.25): E_He+ = -2.0000545 a.u.
IP2_1D_HEPLUS_AU = 2.0000545237
IP2_1D_HEPLUS_EV = IP2_1D_HEPLUS_AU * EV_PER_AU


def main() -> int:
    parser = argparse.ArgumentParser(description="Campaign C Coulomb/V_ee & TDSE confrontation.")
    parser.add_argument(
        "--reuse-tdse",
        action="store_true",
        help="Reuse verified unchanged 1D+1D lambda_ee TDSE rows/spectra from existing Campaign C outputs.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    est = estimate_array_bytes([((1000, 100), np.float64)], safety_factor=4.0)

    prev_dial = None
    prev_rss_child_mib = 0.0
    if args.reuse_tdse and JSON_OUT.exists() and SPEC_NPZ_OUT.exists():
        prev_doc = json.loads(JSON_OUT.read_text(encoding="utf-8"))
        prev_dial = prev_doc["tdse_1d1d_lambda_ee_dial_I150"]
        prev_rss_child_mib = float(prev_doc.get("oom_guard", {}).get("rss", {}).get("children_peak_rss_mib", 0.0))

    eikonal_matrix: List[Dict[str, Any]] = []
    tdse_dial_rows: List[Dict[str, Any]] = []
    tdse_spectra_npz: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    with OOMGuard(label="campaign_c_coulomb_tdse", estimated_bytes=est) as guard:
        # 1. Exact eikonal Coulomb + V_ee shifts across I = 0.90, 1.50, 2.00, 2.25 x 10^15 W/cm^2
        ip1_au, ip2_au = IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU
        intensities = [
            ("I090", 0.90, 0.160000),
            ("I150", 1.50, 0.206741),
            ("I200", 2.00, 0.238724),
            ("I225_Wang2026", 2.25, 0.253204),
        ]
        for tag, I15, E0_v in intensities:
            Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
            Up_eV = Up_au * EV_PER_AU
            p8 = LaserPulse("sin2", E0=E0_v, omega=OMEGA_400, n_cycles=8.0, n_gl=96)
            for fam in ("1+2", "1+3", "1+1"):
                eik = compute_eikonal_coulomb_vee_shift(
                    E0_v, OMEGA_400, Ip1_au=ip1_au, Ip2_au=ip2_au, family=fam, lambda_ee=1.0
                )
                fp8 = solve_finite_pulse_2e_caustic(p8, ip1_au, ip2_au, family=fam)
                # Uniform Airy peak offset for this family
                c2e = solve_der_caustic(ip1_au / Up_au, ip2_au / Up_au, family=fam)
                om_g = np.linspace(c2e["omega_c_re_up"] - 1.4, c2e["omega_c_re_up"] + 1.0, 49)
                sp_a = compute_der_uniform_airy_spectrum(
                    om_g, E0_v, OMEGA_400, ip1_au, ip2_au, family=fam, include_direct_sfa=False
                )
                row = {
                    "intensity_tag": tag,
                    "intensity_1e15_Wcm2": I15,
                    "E0_au": E0_v,
                    "Up_eV": Up_eV,
                    "family": fam,
                    "classical_cw_eV": c2e["kappa_classical_up"] * Up_eV + I0_HE_EV,
                    "sfa_cw_caustic_re_eV": eik["volkov_caustic_re_eV"],
                    "sfa_8cyc_sin2_re_eV": fp8["omega_c_re_eV"],
                    "airy_peak_eV": sp_a["omega_airy_peak_eV"],
                    "delta_airy_eV": float(np.real(sp_a["delta_airy_analytic_eV"])),
                    "delta_Omega_coul_eV": eik["delta_Omega_coul_eV"],
                    "delta_Omega_coul_bare_eV": eik["delta_Omega_coul_bare_eV"],
                    "delta_Omega_ee_screen_eV": eik["delta_Omega_ee_screen_eV"],
                    "delta_Omega_ee_cont_eV": eik["delta_Omega_ee_cont_eV"],
                    "delta_Omega_ee_tot_eV": eik["delta_Omega_ee_tot_eV"],
                    "delta_Omega_tot_eV": eik["delta_Omega_tot_eV"],
                    "shifted_cw_caustic_eV": eik["shifted_caustic_eV"],
                    "shifted_8cyc_caustic_eV": fp8["omega_c_re_eV"] + eik["delta_Omega_tot_eV"],
                    "fd_check_coul_err_eV": eik["fd_check_coul_abs_err_eV"],
                    "fd_check_ee_err_eV": eik["fd_check_ee_abs_err_eV"],
                    "continuum_rms_sep_au": eik["continuum_rms_e1_e2_sep_au"],
                }
                eikonal_matrix.append(row)

        # 2. Converged 1D+1D TDSE lambda_ee sweep at I = 1.50 x 10^15 W/cm^2 (Nx=961, Xmax=120, W=50)
        E0_dial = 0.206741
        Up_dial_au = (E0_dial * E0_dial) / (4.0 * OMEGA_400 * OMEGA_400)
        Up_dial_eV = Up_dial_au * EV_PER_AU
        p8_dial = LaserPulse("sin2", E0=E0_dial, omega=OMEGA_400, n_cycles=8.0, n_gl=96)
        lambda_grid = [0.0, 0.25, 0.50, 0.75, 1.0]

        if prev_dial is not None:
            # Reuse verified 1D+1D C++ TDSE rows while recomputing all SFA/eikonal annotations fresh
            for r_old in prev_dial["rows"]:
                lam = float(r_old["lambda_ee"])
                ip1_lam_au = float(r_old["Ip1_lam_eV"]) / EV_PER_AU
                sfa_lam: Dict[str, Any] = {}
                for fam in ("1+2", "1+3", "1+1"):
                    eik_l = compute_eikonal_coulomb_vee_shift(
                        E0_dial, OMEGA_400, Ip1_au=ip1_lam_au, Ip2_au=IP2_1D_HEPLUS_AU,
                        family=fam, Z=2.0, lambda_ee=lam, a2=0.50, b2=0.328,
                    )
                    fp8_l = solve_finite_pulse_2e_caustic(p8_dial, ip1_lam_au, IP2_1D_HEPLUS_AU, family=fam)
                    sfa_lam[fam] = {
                        "cw_volkov_eV": eik_l["volkov_caustic_re_eV"],
                        "sin2_8cyc_volkov_eV": fp8_l["omega_c_re_eV"],
                        "delta_Omega_coul_eV": eik_l["delta_Omega_coul_eV"],
                        "delta_Omega_ee_cont_eV": eik_l["delta_Omega_ee_cont_eV"],
                        "delta_Omega_ee_screen_eV": eik_l["delta_Omega_ee_screen_eV"],
                        "delta_Omega_tot_eV": eik_l["delta_Omega_tot_eV"],
                        "shifted_cw_eV": eik_l["shifted_caustic_eV"],
                        "shifted_8cyc_eV": fp8_l["omega_c_re_eV"] + eik_l["delta_Omega_tot_eV"],
                    }
                row_new = dict(r_old)
                row_new["sfa_and_eikonal"] = sfa_lam
                tdse_dial_rows.append(row_new)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                for lam in lambda_grid:
                    ltag = f"lam{int(round(lam * 100)):03d}"
                    tr_p = tmp_p / f"tdse1d_I150_{ltag}.csv"
                    out = run_tdse2e_1d1d(
                        Nx=961, dx=0.25, Z=2.0, a2=0.50, b2=0.328,
                        vee_scale=lam, pulse="sin2", omega=OMEGA_400, E0=E0_dial,
                        cycles=8.0, dt=0.04, imag_width=50.0, imag_vmax=5.0, imag_order=4,
                        imag_steps=900, imag_dt=0.04, sample_every=4, ent_every=120,
                        trace_csv=tr_p, label=f"campC_1d_I150_{ltag}",
                    )
                    tr = load_trace_csv(tr_p)
                    ev, sp = hhg_hann2_spectrum(tr["t"], tr["acc"])

                    # Exact ground-state Ip1(lambda_ee) from imaginary-time E0(lambda_ee)
                    e0_au = float(out["imag_final_energy"])
                    ip1_lam_au = max(0.05, (-e0_au) - IP2_1D_HEPLUS_AU)
                    ip1_lam_eV = ip1_lam_au * EV_PER_AU
                    i0_lam_eV = (-e0_au) * EV_PER_AU

                    # Normalize to SER plateau peak for consistent yield metrics
                    ref_m = (ev >= 10.0) & (ev <= ip1_lam_eV + 3.17 * Up_dial_eV)
                    pn = sp / max(float(np.max(sp[ref_m])), 1e-300)
                    m_der_band = (ev >= i0_lam_eV + 4.3 * Up_dial_eV) & (ev <= i0_lam_eV + 5.6 * Up_dial_eV)
                    der_band_mean = float(np.mean(pn[m_der_band]))
                    der_band_med = float(np.median(pn[m_der_band]))

                    # Extract unified SER and DER cutoffs using the exact lambda-dependent (Ip1, Ip2)
                    cu = extract_unified_ser_der_cutoffs(
                        ev, sp, E0=E0_dial, omega=OMEGA_400,
                        Ip1_eV=ip1_lam_eV, Ip2_eV=IP2_1D_HEPLUS_EV, floor_thr=1e-17,
                    )
                    print(
                        f"  [CampC I=1.50 lam={lam:.2f}] E0={e0_au:.5f} Ip1={ip1_lam_eV:.2f} norm={out['final_norm']:.4f} "
                        f"SER={cu['ser_eV']:.2f} DER={cu['der_eV']:.2f} mean_band={der_band_mean:.2e} "
                        f"(wall={out['oom_guard']['wall_time_sec']:.1f}s)",
                        flush=True,
                    )

                    # Compute exact 2e-SFA (CW & 8-cycle) and eikonal Coulomb+V_ee shifts at this exact (Ip1(lam), Ip2)
                    sfa_lam: Dict[str, Any] = {}
                    for fam in ("1+2", "1+3", "1+1"):
                        eik_l = compute_eikonal_coulomb_vee_shift(
                            E0_dial, OMEGA_400, Ip1_au=ip1_lam_au, Ip2_au=IP2_1D_HEPLUS_AU,
                            family=fam, Z=2.0, lambda_ee=lam, a2=0.50, b2=0.328,
                        )
                        fp8_l = solve_finite_pulse_2e_caustic(p8_dial, ip1_lam_au, IP2_1D_HEPLUS_AU, family=fam)
                        sfa_lam[fam] = {
                            "cw_volkov_eV": eik_l["volkov_caustic_re_eV"],
                            "sin2_8cyc_volkov_eV": fp8_l["omega_c_re_eV"],
                            "delta_Omega_coul_eV": eik_l["delta_Omega_coul_eV"],
                            "delta_Omega_ee_cont_eV": eik_l["delta_Omega_ee_cont_eV"],
                            "delta_Omega_ee_screen_eV": eik_l["delta_Omega_ee_screen_eV"],
                            "delta_Omega_tot_eV": eik_l["delta_Omega_tot_eV"],
                            "shifted_cw_eV": eik_l["shifted_caustic_eV"],
                            "shifted_8cyc_eV": fp8_l["omega_c_re_eV"] + eik_l["delta_Omega_tot_eV"],
                        }

                    # Save spectrum up to 380 eV for plotting (compact)
                    m_save = ev <= 380.0
                    if "ev_I150_dial" not in tdse_spectra_npz:
                        tdse_spectra_npz["ev_I150_dial"] = ev[m_save]
                    tdse_spectra_npz[f"S_norm_I150_{ltag}"] = pn[m_save]

                    if lam == 0.0:
                        assert out["final_s_lin"] < 1e-12, f"Vee=0 must stay separable: S_lin={out['final_s_lin']}"

                    tdse_dial_rows.append({
                        "lambda_ee": lam,
                        "Nx": 961,
                        "dx": 0.25,
                        "imag_width": 50.0,
                        "dt": 0.04,
                        "E0_gs_au": e0_au,
                        "Ip1_lam_eV": ip1_lam_eV,
                        "Ip2_eV": IP2_1D_HEPLUS_EV,
                        "I0_lam_eV": i0_lam_eV,
                        "final_norm": float(out["final_norm"]),
                        "gs_s_lin": float(out["gs_s_lin"]),
                        "final_s_lin": float(out["final_s_lin"]),
                        "ser_eV": cu["ser_eV"],
                        "ser_unc_eV": cu["ser_unc_eV"],
                        "der_eV": float("nan") if lam == 0.0 else cu["der_eV"],
                        "der_unc_eV": float("nan") if lam == 0.0 else cu["der_unc_eV"],
                        "der_over_Up": float("nan") if lam == 0.0 else cu["der_over_Up"],
                        "der_band_4p3_5p6_mean": der_band_mean,
                        "der_band_4p3_5p6_median": der_band_med,
                        "sfa_and_eikonal": sfa_lam,
                        "wall_time_sec": out["oom_guard"]["wall_time_sec"],
                    })

        # Verify dramatic DER turn-on from lambda_ee = 0.0 to 0.25
        turnon_0_to_025 = tdse_dial_rows[1]["der_band_4p3_5p6_mean"] / max(tdse_dial_rows[0]["der_band_4p3_5p6_mean"], 1e-300)
        assert turnon_0_to_025 > 1e3, f"Expected massive DER turn-on 0->0.25, got {turnon_0_to_025}"

        # 3. Verified LineShine 3D+3D TDSE & Wang et al. (2026) + Legacy 1D+1D confrontation
        b3d = load_lineshine_3d_benchmarks()
        leg_1d = load_legacy_1d_ser_summary()
        leg_summary = load_json(LEGACY_BENCH / "swarm_apl_cp_unified_summary.json")

        # Enrich Wang 2026 & Legacy 1D intensity scan with exact 2e-SFA + eikonal shifts
        legacy_1d_confrontation = []
        for lbl_1d, I15, E0_v in [
            ("1D_I090", 0.90, 0.160000),
            ("1D_I150", 1.50, 0.206741),
            ("1D_I200", 2.00, 0.238724),
            ("1D_I225", 2.25, 0.253204),
            ("1D_I300", 3.00, 0.292375),
        ]:
            v = leg_1d[lbl_1d]
            Up_eV = v["Up_eV"]
            p8_i = LaserPulse("sin2", E0=E0_v, omega=OMEGA_400, n_cycles=8.0, n_gl=96)
            c12 = solve_der_caustic(IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV, "1+2")
            c13 = solve_der_caustic(IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV, "1+3")
            c11 = solve_der_caustic(IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV, "1+1")
            fp13 = solve_finite_pulse_2e_caustic(p8_i, ip1_au, ip2_au, "1+3")
            fp11 = solve_finite_pulse_2e_caustic(p8_i, ip1_au, ip2_au, "1+1")
            eik13 = compute_eikonal_coulomb_vee_shift(E0_v, OMEGA_400, family="1+3")
            eik11 = compute_eikonal_coulomb_vee_shift(E0_v, OMEGA_400, family="1+1")
            legacy_1d_confrontation.append({
                "label": lbl_1d,
                "intensity_1e15_Wcm2": I15,
                "E0_au": E0_v,
                "Up_eV": Up_eV,
                "tdse_ser_eV": v["ser_eV"],
                "tdse_ser_unc_eV": v["ser_unc_eV"],
                "tdse_der_eV": v["der_eV"],
                "tdse_der_unc_eV": v["der_unc_eV"],
                "tdse_der_over_Up": v["der_over_Up"],
                "sfa_cw_1p2_eV": c12["omega_c_re_up"] * Up_eV,
                "sfa_cw_1p3_eV": c13["omega_c_re_up"] * Up_eV,
                "sfa_cw_1p1_eV": c11["omega_c_re_up"] * Up_eV,
                "sfa_8cyc_1p3_eV": fp13["omega_c_re_eV"],
                "sfa_8cyc_1p1_eV": fp11["omega_c_re_eV"],
                "eikonal_1p3_shifted_8cyc_eV": fp13["omega_c_re_eV"] + eik13["delta_Omega_tot_eV"],
                "eikonal_1p1_shifted_8cyc_eV": fp11["omega_c_re_eV"] + eik11["delta_Omega_tot_eV"],
            })

        # Build clean unified CSV rows comparing 3D LineShine, 1D Legacy, and 1D lambda_ee dial
        for r in b3d:
            tot13 = r["eikonal_1p3_delta_coul_eV"] + r["eikonal_1p3_delta_vee_eV"]
            tot11 = r["eikonal_1p1_delta_coul_eV"] + r["eikonal_1p1_delta_vee_eV"]
            assert abs(tot13 - r["eikonal_1p3_delta_tot_eV"]) < 1e-11, "Double-counting detected in 1+3 eikonal shift"
            assert abs(tot11 - r["eikonal_1p1_delta_tot_eV"]) < 1e-11, "Double-counting detected in 1+1 eikonal shift"
            csv_rows.append({
                "dataset": "LineShine_3D",
                "label": r["label"],
                "intensity_1e15_Wcm2": r["intensity_1e15_Wcm2"],
                "lambda_ee": 1.0,
                "Up_eV": r["Up_eV"],
                "tdse_ser_eV": r["ser_eV"],
                "tdse_der_eV": r["der_eV"],
                "tdse_der_unc_eV": r["der_unc_eV"],
                "tdse_der_over_Up": r["der_over_Up"],
                "sfa_cw_1p2_eV": r["sfa_cw_1p2_eV"],
                "sfa_cw_1p3_eV": r["sfa_cw_1p3_eV"],
                "sfa_cw_1p1_eV": r["sfa_cw_1p1_eV"],
                "sfa_8cyc_1p3_eV": r["sfa_8cyc_sin2_1p3_eV"],
                "sfa_8cyc_1p1_eV": r["sfa_8cyc_sin2_1p1_eV"],
                "eik_1p3_tot_shift_eV": r["eikonal_1p3_delta_tot_eV"],
                "eik_1p1_tot_shift_eV": r["eikonal_1p1_delta_tot_eV"],
            })
        for r in legacy_1d_confrontation:
            csv_rows.append({
                "dataset": "Paper1_1D_Wang2026" if r["label"] == "1D_I225" else "Paper1_1D",
                "label": r["label"],
                "intensity_1e15_Wcm2": r["intensity_1e15_Wcm2"],
                "lambda_ee": 1.0,
                "Up_eV": r["Up_eV"],
                "tdse_ser_eV": r["tdse_ser_eV"],
                "tdse_der_eV": r["tdse_der_eV"],
                "tdse_der_unc_eV": r["tdse_der_unc_eV"],
                "tdse_der_over_Up": r["tdse_der_over_Up"],
                "sfa_cw_1p2_eV": r["sfa_cw_1p2_eV"],
                "sfa_cw_1p3_eV": r["sfa_cw_1p3_eV"],
                "sfa_cw_1p1_eV": r["sfa_cw_1p1_eV"],
                "sfa_8cyc_1p3_eV": r["sfa_8cyc_1p3_eV"],
                "sfa_8cyc_1p1_eV": r["sfa_8cyc_1p1_eV"],
                "eik_1p3_tot_shift_eV": r["eikonal_1p3_shifted_8cyc_eV"] - r["sfa_8cyc_1p3_eV"],
                "eik_1p1_tot_shift_eV": r["eikonal_1p1_shifted_8cyc_eV"] - r["sfa_8cyc_1p1_eV"],
            })
        for r in tdse_dial_rows:
            csv_rows.append({
                "dataset": "P4_1D_lambda_dial_I150",
                "label": f"1D_I150_lam{r['lambda_ee']:.2f}",
                "intensity_1e15_Wcm2": 1.50,
                "lambda_ee": r["lambda_ee"],
                "Up_eV": Up_dial_eV,
                "tdse_ser_eV": r["ser_eV"],
                "tdse_der_eV": r["der_eV"],
                "tdse_der_unc_eV": r["der_unc_eV"],
                "tdse_der_over_Up": r["der_over_Up"],
                "sfa_cw_1p2_eV": r["sfa_and_eikonal"]["1+2"]["cw_volkov_eV"],
                "sfa_cw_1p3_eV": r["sfa_and_eikonal"]["1+3"]["cw_volkov_eV"],
                "sfa_cw_1p1_eV": r["sfa_and_eikonal"]["1+1"]["cw_volkov_eV"],
                "sfa_8cyc_1p3_eV": r["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"],
                "sfa_8cyc_1p1_eV": r["sfa_and_eikonal"]["1+1"]["sin2_8cyc_volkov_eV"],
                "eik_1p3_tot_shift_eV": r["sfa_and_eikonal"]["1+3"]["delta_Omega_tot_eV"],
                "eik_1p1_tot_shift_eV": r["sfa_and_eikonal"]["1+1"]["delta_Omega_tot_eV"],
            })

    # Write CSV, NPZ, and JSON
    with CSV_OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    if prev_dial is None:
        np.savez_compressed(SPEC_NPZ_OUT, **tdse_spectra_npz)
    elapsed = time.perf_counter() - t0
    rss_final = get_rss_report()
    assert rss_final["within_limits"]

    # Cross-check zero double-counting consistency between LineShine_3D and Paper1_1D rows at matched I
    by_ds_i = {(r["dataset"], r["intensity_1e15_Wcm2"]): r for r in csv_rows}
    for I_chk in (0.90, 1.50, 2.00):
        assert abs(by_ds_i[("LineShine_3D", I_chk)]["eik_1p3_tot_shift_eV"] - by_ds_i[("Paper1_1D", I_chk)]["eik_1p3_tot_shift_eV"]) < 1e-11
        assert abs(by_ds_i[("LineShine_3D", I_chk)]["eik_1p1_tot_shift_eV"] - by_ds_i[("Paper1_1D", I_chk)]["eik_1p1_tot_shift_eV"]) < 1e-11

    report = {
        "campaign": "Campaign C - Coulomb/V_ee Eikonal Shifts & 3D/1D TDSE Confrontation",
        "passed": True,
        "script": "tests/run_campaign_c_coulomb_tdse.py",
        "csv_file": "results/coulomb_vee_tdse_comparison.csv",
        "spectra_npz_file": "results/coulomb_vee_tdse_spectra.npz",
        "wall_time_sec": elapsed,
        "eikonal_coulomb_vee_matrix": eikonal_matrix,
        "tdse_1d1d_lambda_ee_dial_I150": {
            "E0_au": E0_dial,
            "Up_eV": Up_dial_eV,
            "turnon_0_to_025_mean": turnon_0_to_025,
            "rows": tdse_dial_rows,
        },
        "lineshine_3d_tdse_confrontation": b3d,
        "legacy_1d_and_wang2026_confrontation": legacy_1d_confrontation,
        "wang2026_reference": WANG_2026_REF,
        "legacy_dial_1d_I225_reference": leg_summary["dial_1d_I225"],
        "oom_guard": {
            "guard_report": guard.report,
            "rss": rss_final,
        },
    }
    JSON_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== CAMPAIGN C COMPLETE in {elapsed:.2f}s ===\n"
        f"1D I=1.50 lambda_ee turn-on (0->0.25): {turnon_0_to_025:.2e}x | "
        f"LineShine 3D rows: {len(b3d)} | CSV rows: {len(csv_rows)}\n"
        f"Peak Python RSS: {rss_final['self_peak_rss_mib']:.2f} MiB | "
        f"Peak Child RSS: {rss_final['children_peak_rss_mib']:.2f} MiB\n"
        f"Saved -> {JSON_OUT}, {CSV_OUT}, {SPEC_NPZ_OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
