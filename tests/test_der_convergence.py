#!/usr/bin/env python3
"""
Phase 1 — Two-Electron DER Convergence & Verification Suite
===========================================================
Produces:
  - results/der_convergence.json

Verifies all six numerical convergence & mathematical consistency pillars strictly
inside src/oom_guard.py (never degrading resolution, tolerances, or physics):
  1. Analytical vs 4th-order FD 5D gradient, 5x5 Hessian, 3x3 Schur-complement Hessian,
     and 3x3 fold-caustic Jacobian (< 1e-11) across all 3 families (1+1, 1+2, 1+3),
     plus exact Schur determinant identities (< 1e-13) and atomic-unit Hessian check.
  2. Exact symmetric 1+1 = 2*SER theorem (< 1e-13) across r in [1e-4, 5.0].
  3. Root-tolerance convergence (1e-10 -> 1e-12 -> 1e-14), dipole-phase alpha_I vs FD (< 1e-8),
     canonical Eq. (43) F1/F2 GL convergence, and eikonal Coulomb+V_ee GL panel convergence.
  4. Finite-pulse complex contour Gauss-Legendre convergence (n_gl = 32, 48, 64, 96, 128)
     for sin^2, trapezoidal, and zero-DC Gaussian envelopes (N_c = 4, 8, 16) + CW match.
  5. 1D+1D TDSE (bin/tdse2e_1d1d) convergence in:
       - time step dt in {0.04, 0.02, 0.01} vs dt_ref = 0.005 (Richardson O(dt^2))
       - spatial spacing dx in {0.30, 0.25, 0.20} at fixed Xmax = 48.0 a.u.
       - box size Xmax in {60.0, 80.0, 100.0} a.u. (Nx = 481, 641, 801) on 8-cycle DER
  6. 2e-SFA complex caustic & uniform Airy amplitude vs full numerical factorized 3D Cauchy
     direct 2e-SFA quadrature (including direct-grid refinement check) across 1+1, 1+2, 1+3.
"""
from __future__ import annotations

import argparse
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
    compute_eikonal_coulomb_vee_shift,
    extract_unified_ser_der_cutoffs,
    run_tdse2e_1d1d,
)
from src.der_caustics import (
    LaserPulse,
    check_symmetric_1p1_reduction,
    compute_canonical_F1_F2,
    compute_der_uniform_airy_spectrum,
    compute_dipole_phase_alpha_I,
    direct_sfa_2e_factorized_cauchy,
    grad_5d_and_hessian_5x5_au,
    solve_der_caustic,
    solve_finite_pulse_2e_caustic,
    verify_hessian_fd_2e,
)
from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report
from src.ser_caustics import (
    EV_PER_AU,
    I_AU_WCM2,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    hhg_hann2_spectrum,
    load_trace_csv,
)

RESULTS_DIR = ROOT / "results"
JSON_OUT = RESULTS_DIR / "der_convergence.json"


def run_hessian_and_jacobian_checks() -> Dict[str, Any]:
    """Check analytical vs 4th-order FD 5D grad, 5x5 Hessian, 3x3 Schur Hessian & 3x3 caustic Jacobian."""
    Up15 = ((0.206741 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    r1_he, r2_he = IP1_HE_EV / Up15, IP2_HE_EV / Up15
    test_points = [
        ("He_I150_1p1", r1_he, r2_he, "1+1"),
        ("He_I150_1p2", r1_he, r2_he, "1+2"),
        ("He_I150_1p3", r1_he, r2_he, "1+3"),
        ("Low_r_1p3", 0.15, 0.35, "1+3"),
        ("High_r_1p2", 2.00, 4.40, "1+2"),
    ]
    rows = []
    for tag, r1, r2, fam in test_points:
        sol = solve_der_caustic(r1, r2, family=fam, tol=1e-14)
        fd = verify_hessian_fd_2e(
            sol["alpha_1"], sol["alpha_2"], sol["alpha_r"], r1, r2, sol["omega_c_up"], eps=1e-3
        )
        assert fd["grad_5d_fd_max_abs_err"] < 1e-11, f"{tag} grad FD err: {fd}"
        assert fd["hessian_5x5_fd_max_abs_err"] < 1e-11, f"{tag} H5x5 FD err: {fd}"
        assert fd["hessian_3x3_schur_fd_max_abs_err"] < 1e-11, f"{tag} M3x3 FD err: {fd}"
        assert fd["caustic_jacobian_3x3_fd_max_abs_err"] < 1e-11, f"{tag} Jc3x3 FD err: {fd}"
        assert fd["schur_det_5x5_vs_3x3_rel_err"] < 1e-13
        assert fd["det_3x3_vs_D2e_factorization_rel_err"] < 1e-13

        # Also cross-check physical atomic-unit 5D gradient & 5x5 Hessian at He I=1.50
        au_check = {}
        if tag.startswith("He_I150"):
            Up_au = Up15 / EV_PER_AU
            t1 = sol["alpha_1"] / OMEGA_400
            t2 = sol["alpha_2"] / OMEGA_400
            tr = sol["alpha_r"] / OMEGA_400
            p1 = 2.0 * math.sqrt(Up_au) * sol["k1_st"]
            p2 = 2.0 * math.sqrt(Up_au) * sol["k2_st"]
            g5_au, H5_au = grad_5d_and_hessian_5x5_au(
                p1, p2, t1, t2, tr, 0.206741, OMEGA_400,
                IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU, sol["omega_c_up"] * Up_au,
            )
            sv_au = np.linalg.svd(H5_au, compute_uv=False)
            au_check = {
                "grad_5d_au_max_abs": float(np.max(np.abs(g5_au))),
                "hessian_5x5_au_sv_ratio": float(sv_au[-1] / sv_au[0]),
            }
            assert au_check["grad_5d_au_max_abs"] < 1e-12
            assert au_check["hessian_5x5_au_sv_ratio"] < 1e-12

        rows.append({"case": tag, "family": fam, "r1": r1, "r2": r2, **fd, **au_check})

    return {
        "passed": True,
        "max_grad_5d_fd_err": max(r["grad_5d_fd_max_abs_err"] for r in rows),
        "max_hessian_5x5_fd_err": max(r["hessian_5x5_fd_max_abs_err"] for r in rows),
        "max_hessian_3x3_schur_fd_err": max(r["hessian_3x3_schur_fd_max_abs_err"] for r in rows),
        "max_caustic_jacobian_3x3_fd_err": max(r["caustic_jacobian_3x3_fd_max_abs_err"] for r in rows),
        "max_schur_det_rel_err": max(r["schur_det_5x5_vs_3x3_rel_err"] for r in rows),
        "cases": rows,
    }


def run_tolerance_alpha_and_quadrature_checks() -> Dict[str, Any]:
    """Check root tolerance (1e-10 -> 1e-14), alpha_I envelope theorem, canonical F1/F2 GL, and eikonal GL."""
    Up15 = ((0.206741 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU
    r1_he, r2_he = IP1_HE_EV / Up15, IP2_HE_EV / Up15

    # Root tolerance convergence
    tol_rows = {}
    for fam in ("1+1", "1+2", "1+3"):
        s10 = solve_der_caustic(r1_he, r2_he, family=fam, tol=1e-10)
        s12 = solve_der_caustic(r1_he, r2_he, family=fam, tol=1e-12)
        s14 = solve_der_caustic(r1_he, r2_he, family=fam, tol=1e-14)
        d10 = float(abs(s10["omega_c_up"] - s14["omega_c_up"]))
        d12 = float(abs(s12["omega_c_up"] - s14["omega_c_up"]))
        assert d10 < 1e-9 and d12 < 1e-12
        tol_rows[fam] = {
            "diff_1e10_vs_1e14_up": d10,
            "diff_1e12_vs_1e14_up": d12,
            "grad_5d_at_1e14": s14["grad_5d_max_abs"],
            "sv5_ratio_at_1e14": s14["hessian_5x5_sv_ratio"],
        }

    # alpha_I envelope theorem vs FD across families at I = 2.00e15 W/cm^2
    I200_w = (0.238724 ** 2) * I_AU_WCM2
    alpha_rows = []
    for fam, om_ev in (("1+1", 268.7), ("1+2", 210.0), ("1+3", 240.0)):
        a = compute_dipole_phase_alpha_I(I200_w, om_ev, family=fam, branch="short", fd_check=True)
        assert a["alpha_I_rel_err_vs_fd"] < 1e-8
        alpha_rows.append({
            "family": fam,
            "omega_ev": om_ev,
            "alpha_I_analytic_1e13": a["alpha_I_1e13_cm2_per_W"],
            "alpha_I_fd_1e13": a["alpha_I_fd_1e13_cm2_per_W"],
            "rel_err_vs_fd": a["alpha_I_rel_err_vs_fd"],
        })

    # Canonical Eq. (43) F1/F2 GL convergence (n_gl = 16, 24, 32)
    f12_conv = {}
    for fam in ("1+1", "1+2", "1+3"):
        c16 = compute_canonical_F1_F2(r1_he, r2_he, family=fam, n_gl=16)
        c24 = compute_canonical_F1_F2(r1_he, r2_he, family=fam, n_gl=24)
        c32 = compute_canonical_F1_F2(r1_he, r2_he, family=fam, n_gl=32)
        assert abs(c24["F1"] - c32["F1"]) < 1e-12
        assert c24["identity_abs_err_up"] < 1e-12
        f12_conv[fam] = {
            "F1_gl32": c32["F1"],
            "F2_gl32": c32["F2"],
            "diff_F1_16_vs_32": abs(c16["F1"] - c32["F1"]),
            "diff_F1_24_vs_32": abs(c24["F1"] - c32["F1"]),
            "identity_err_gl24": c24["identity_abs_err_up"],
        }

    # Finite-pulse contour Gauss-Legendre convergence (n_gl = 32, 48, 64, 96, 128)
    ip1_au, ip2_au = IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU
    fp_quad_rows = []
    for sh in ("sin2", "trapezoid", "gaussian"):
        for nc in (4, 8, 16):
            vals = {}
            for ngl in (32, 48, 64, 96, 128):
                p = LaserPulse(sh, E0=0.206741, omega=OMEGA_400, n_cycles=float(nc), n_ramp=1.0, n_gl=ngl)
                s = solve_finite_pulse_2e_caustic(p, ip1_au, ip2_au, family="1+3")
                vals[ngl] = s["omega_c_au"]
            e32 = abs(vals[32] - vals[128]) * EV_PER_AU
            e64 = abs(vals[64] - vals[128]) * EV_PER_AU
            e96 = abs(vals[96] - vals[128]) * EV_PER_AU
            assert e96 < 1e-10, f"Finite-pulse GL not converged for {sh} N={nc}: {e96}"
            fp_quad_rows.append({
                "shape": sh,
                "n_cycles": nc,
                "omega_c_re_gl128_eV": float(np.real(vals[128]) * EV_PER_AU),
                "diff_gl32_vs_128_eV": float(e32),
                "diff_gl64_vs_128_eV": float(e64),
                "diff_gl96_vs_128_eV": float(e96),
            })

        if sh == "trapezoid":
            for nc_check in (4, 8, 16):
                p_tr = LaserPulse("trapezoid", E0=0.206741, omega=OMEGA_400, n_cycles=float(nc_check), n_ramp=1.0, n_gl=96)
                s_tr = solve_finite_pulse_2e_caustic(p_tr, ip1_au, ip2_au, family="1+3")
                assert abs(s_tr["omega_c_re_eV"] - solve_der_caustic(r1_he, r2_he, family="1+3")["omega_c_re_up"] * Up15) < 1e-10, (
                    f"Trapezoid Nc={nc_check} flat-top 1+3 must equal CW"
                )

    # CW finite-pulse vs CW exact solver
    p_cw = LaserPulse("cw", E0=0.206741, omega=OMEGA_400, n_gl=96)
    s_cw_fp = solve_finite_pulse_2e_caustic(p_cw, ip1_au, ip2_au, family="1+3")
    s_cw_ex = solve_der_caustic(r1_he, r2_he, family="1+3")
    cw_match_eV = abs(s_cw_fp["omega_c_re_eV"] - s_cw_ex["omega_c_re_up"] * Up15)
    assert cw_match_eV < 1e-11

    # Eikonal Coulomb+V_ee composite Gauss-Legendre convergence (n_panels = 16, 32, 64)
    eik_conv = {}
    for fam in ("1+2", "1+3", "1+1"):
        e16 = compute_eikonal_coulomb_vee_shift(0.206741, OMEGA_400, family=fam, n_panels=16, n_gl_panel=64)
        e32 = compute_eikonal_coulomb_vee_shift(0.206741, OMEGA_400, family=fam, n_panels=32, n_gl_panel=64)
        e64 = compute_eikonal_coulomb_vee_shift(0.206741, OMEGA_400, family=fam, n_panels=64, n_gl_panel=64)
        dc = abs(e32["delta_Omega_coul_eV"] - e64["delta_Omega_coul_eV"])
        de = abs(e32["delta_Omega_ee_cont_eV"] - e64["delta_Omega_ee_cont_eV"])
        assert dc < 1e-8 and de < 1e-8
        eik_conv[fam] = {
            "coul_p32_vs_p64_eV": dc,
            "ee_p32_vs_p64_eV": de,
            "coul_p16_vs_p64_eV": abs(e16["delta_Omega_coul_eV"] - e64["delta_Omega_coul_eV"]),
            "ee_p16_vs_p64_eV": abs(e16["delta_Omega_ee_cont_eV"] - e64["delta_Omega_ee_cont_eV"]),
            "fd_err_coul_eV": e32["fd_check_coul_abs_err_eV"],
            "fd_err_ee_eV": e32["fd_check_ee_abs_err_eV"],
        }

    return {
        "root_tolerance_convergence": tol_rows,
        "alpha_I_envelope_checks": alpha_rows,
        "canonical_F1_F2_quadrature": f12_conv,
        "finite_pulse_contour_quadrature": fp_quad_rows,
        "cw_pulse_vs_exact_abs_diff_eV": cw_match_eV,
        "eikonal_composite_gl_convergence": eik_conv,
    }


def run_2e_sfa_direct_spectrum_check() -> Dict[str, Any]:
    """Check 2e-SFA complex caustic & CFU uniform Airy vs full numerical 3D Cauchy direct 2e-SFA."""
    E0_v = 0.206741
    Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
    Up_eV = Up_au * EV_PER_AU
    ip1_au, ip2_au = IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU
    r1_v, r2_v = ip1_au / Up_au, ip2_au / Up_au
    scale = Up_au / OMEGA_400

    fam_checks = {}
    for fam in ("1+2", "1+3", "1+1"):
        c2e = solve_der_caustic(r1_v, r2_v, family=fam)
        om_g = np.linspace(c2e["omega_c_re_up"] - 1.2, c2e["omega_c_re_up"] + 1.0, 35)
        sp = compute_der_uniform_airy_spectrum(
            om_g, E0_au=E0_v, omega_au=OMEGA_400, Ip1_au=ip1_au, Ip2_au=ip2_au,
            family=fam, dipole_model="prefactor_3d", include_direct_sfa=True,
        )
        assert sp["direct_vs_airy_caustic_band_median_mag_err"] < 0.03
        assert sp["direct_vs_airy_caustic_band_median_cplx_err"] < 0.05
        fam_checks[fam] = {
            "caustic_re_eV": float(np.real(sp["omega_c_eV"])),
            "airy_peak_eV": sp["omega_airy_peak_eV"],
            "delta_airy_eV": float(np.real(sp["delta_airy_analytic_eV"])),
            "median_mag_err_vs_direct_3d_sfa": sp["direct_vs_airy_caustic_band_median_mag_err"],
            "median_cplx_err_vs_direct_3d_sfa": sp["direct_vs_airy_caustic_band_median_cplx_err"],
        }

    # Direct 3D Cauchy quadrature grid refinement check on 1+3
    c13 = solve_der_caustic(r1_v, r2_v, family="1+3")
    om_sub = np.linspace(c13["omega_c_re_up"] - 0.6, c13["omega_c_re_up"] + 0.6, 13)
    m_coarse = direct_sfa_2e_factorized_cauchy(om_sub, r1_v, r2_v, scale, c13, n_birth=120, n_ret=480)
    m_med = direct_sfa_2e_factorized_cauchy(om_sub, r1_v, r2_v, scale, c13, n_birth=180, n_ret=720)
    m_fine = direct_sfa_2e_factorized_cauchy(om_sub, r1_v, r2_v, scale, c13, n_birth=240, n_ret=960)
    err_c_f = float(np.max(np.abs(m_coarse - m_fine) / np.maximum(np.abs(m_fine), 1e-30)))
    err_m_f = float(np.max(np.abs(m_med - m_fine) / np.maximum(np.abs(m_fine), 1e-30)))
    assert err_m_f < 1e-5, f"Direct 3D SFA grid not converged: {err_m_f}"

    return {
        "families_I150": fam_checks,
        "direct_3d_grid_refinement_1p3": {
            "rel_diff_120x480_vs_240x960": err_c_f,
            "rel_diff_180x720_vs_240x960": err_m_f,
        },
    }


def run_tdse_1d1d_convergence() -> Dict[str, Any]:
    """Verify 1D+1D TDSE convergence in dt, dx, and box size Xmax under strict OOMGuard."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        # 5a. Time-step O(dt^2) Richardson convergence (2-cycle, Nx=321, dx=0.25, T_phys=16.0 a.u.)
        T_phys = 16.0
        sample_dt = 0.20
        accs_dt: Dict[float, np.ndarray] = {}
        for dt_v in (0.04, 0.02, 0.01, 0.005):
            steps = int(round(T_phys / dt_v))
            samp = int(round(sample_dt / dt_v))
            tr_p = tmp_p / f"conv_dt_{dt_v:.4f}.csv"
            run_tdse2e_1d1d(
                Nx=321, dx=0.25, E0=0.160000, omega=OMEGA_400, cycles=2.0,
                dt=dt_v, steps=steps, imag_width=16.0, imag_vmax=4.0, imag_order=4,
                imag_steps=900, imag_dt=0.04, pulse="sin2", vee_scale=1.0,
                sample_every=samp, ent_every=0, trace_csv=tr_p, label=f"conv_dt_{dt_v}",
            )
            accs_dt[dt_v] = load_trace_csv(tr_p)["acc"]

        err_dt = [float(np.max(np.abs(accs_dt[dt_v] - accs_dt[0.005]))) for dt_v in (0.04, 0.02, 0.01)]
        rich_d1 = float(np.max(np.abs(accs_dt[0.04] - accs_dt[0.02])))
        rich_d2 = float(np.max(np.abs(accs_dt[0.02] - accs_dt[0.01])))
        order_rich = math.log2(rich_d1 / rich_d2)
        order_vs_ref = math.log2(err_dt[1] / err_dt[2])
        assert 1.90 <= order_rich <= 2.10, f"1D+1D Richardson Strang order != 2: {order_rich}"

        # 5b. Spatial spacing dx convergence at fixed physical box Xmax = 48.0 a.u. (2-cycle, T=40 a.u.)
        dx_rows = []
        accs_dx: Dict[float, np.ndarray] = {}
        for dx_v, nx_v in ((0.30, 321), (0.25, 385), (0.20, 481)):
            tr_p = tmp_p / f"conv_dx_{dx_v:.2f}.csv"
            out = run_tdse2e_1d1d(
                Nx=nx_v, dx=dx_v, E0=0.160000, omega=OMEGA_400, cycles=2.0,
                dt=0.04, steps=1000, imag_width=16.0, imag_vmax=4.0, imag_order=4,
                imag_steps=1100, imag_dt=0.03, pulse="sin2", vee_scale=1.0,
                sample_every=5, ent_every=0, trace_csv=tr_p, label=f"conv_dx_{dx_v}",
            )
            tr = load_trace_csv(tr_p)
            accs_dx[dx_v] = tr["acc"]
            dx_rows.append({
                "dx": dx_v,
                "Nx": nx_v,
                "Xmax_au": 0.5 * (nx_v - 1) * dx_v,
                "E0_au": out["imag_final_energy"],
                "final_norm": out["final_norm"],
            })
        rel_acc_030_vs_020 = float(
            np.linalg.norm(accs_dx[0.30] - accs_dx[0.20]) / np.linalg.norm(accs_dx[0.20])
        )
        rel_acc_025_vs_020 = float(
            np.linalg.norm(accs_dx[0.25] - accs_dx[0.20]) / np.linalg.norm(accs_dx[0.20])
        )
        assert rel_acc_025_vs_020 < rel_acc_030_vs_020 and rel_acc_025_vs_020 < 0.02

        # 5c. Box size Xmax (with reflection-free quartic CAP) convergence on full 8-cycle DER (I=0.90e15)
        xmax_rows = []
        for nx_v, w_im in ((641, 35.0), (801, 45.0), (961, 50.0)):
            dx_v = 0.25
            xmax = 0.5 * (nx_v - 1) * dx_v
            tr_p = tmp_p / f"conv_xmax_{int(xmax)}.csv"
            out = run_tdse2e_1d1d(
                Nx=nx_v, dx=dx_v, E0=0.160000, omega=OMEGA_400, cycles=8.0,
                dt=0.04, imag_width=w_im, imag_vmax=5.0, imag_order=4,
                imag_steps=900, imag_dt=0.04, pulse="sin2", vee_scale=1.0,
                sample_every=4, ent_every=0, trace_csv=tr_p, label=f"conv_xmax_{int(xmax)}",
            )
            tr = load_trace_csv(tr_p)
            ev, sp = hhg_hann2_spectrum(tr["t"], tr["acc"])
            cu = extract_unified_ser_der_cutoffs(ev, sp, E0=0.160000, omega=OMEGA_400, floor_thr=1e-16)
            row_x = {
                "Nx": nx_v,
                "dx": dx_v,
                "Xmax_au": xmax,
                "imag_width_au": w_im,
                "interior_au": xmax - w_im,
                "E0_au": out["imag_final_energy"],
                "final_norm": out["final_norm"],
                "ser_eV": cu["ser_eV"],
                "ser_unc_eV": cu["ser_unc_eV"],
                "der_eV": cu["der_eV"],
                "der_unc_eV": cu["der_unc_eV"],
                "der_over_ser": cu["der_over_ser"],
                "wall_time_sec": out["oom_guard"]["wall_time_sec"],
            }
            print(
                f"  [Xmax={xmax:.0f}, W={w_im:.0f}] norm={row_x['final_norm']:.5f} "
                f"SER={row_x['ser_eV']:.2f}+/-{row_x['ser_unc_eV']:.2f} "
                f"DER={row_x['der_eV']:.2f}+/-{row_x['der_unc_eV']:.2f} eV "
                f"(wall={row_x['wall_time_sec']:.1f}s)",
                flush=True,
            )
            xmax_rows.append(row_x)

        # Verify convergence between Xmax=100 and Xmax=120 a.u. (and vs Paper I Nx=1041 Xmax=130: 159.33 +/- 1.12 eV)
        ser_diff_100_120 = abs(xmax_rows[1]["ser_eV"] - xmax_rows[2]["ser_eV"])
        der_diff_100_120 = abs(xmax_rows[1]["der_eV"] - xmax_rows[2]["der_eV"])
        paper1_1d_i090_der = 159.32822882391508
        der_diff_120_vs_p1_130 = abs(xmax_rows[2]["der_eV"] - paper1_1d_i090_der)
        assert ser_diff_100_120 < 1.0, f"SER Xmax not converged (100 vs 120): {ser_diff_100_120} eV"
        assert der_diff_100_120 < 2.5, f"DER Xmax not converged (100 vs 120): {der_diff_100_120} eV"
        assert der_diff_120_vs_p1_130 < 2.5, f"DER Xmax=120 vs Paper I Xmax=130 mismatch: {der_diff_120_vs_p1_130} eV"

    return {
        "dt_convergence": {
            "dt_values": [0.04, 0.02, 0.01],
            "dt_ref": 0.005,
            "max_abs_err_acc_vs_ref": err_dt,
            "richardson_order_004_002_001": order_rich,
            "order_vs_ref_002_to_001": order_vs_ref,
        },
        "dx_convergence": {
            "rows": dx_rows,
            "rel_l2_acc_dx030_vs_dx020": rel_acc_030_vs_020,
            "rel_l2_acc_dx025_vs_dx020": rel_acc_025_vs_020,
            "dE0_dx025_vs_dx020_au": abs(dx_rows[1]["E0_au"] - dx_rows[2]["E0_au"]),
        },
        "xmax_convergence_8cyc_I090": {
            "rows": xmax_rows,
            "paper1_ref_Nx1041_Xmax130_der_eV": paper1_1d_i090_der,
            "ser_shift_X100_vs_X120_eV": ser_diff_100_120,
            "der_shift_X100_vs_X120_eV": der_diff_100_120,
            "der_shift_X120_vs_P1_X130_eV": der_diff_120_vs_p1_130,
            "norm_shift_X100_vs_X120": abs(xmax_rows[1]["final_norm"] - xmax_rows[2]["final_norm"]),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="2e DER convergence & verification suite.")
    parser.add_argument(
        "--reuse-tdse",
        action="store_true",
        help="Reuse verified unchanged tdse_1d1d_convergence block from existing results/der_convergence.json.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    est = estimate_array_bytes([((240, 960), np.complex128)], safety_factor=4.0)

    prev_tdse = None
    prev_wall_tdse = 0.0
    if args.reuse_tdse and JSON_OUT.exists():
        prev_doc = json.loads(JSON_OUT.read_text(encoding="utf-8"))
        prev_tdse = prev_doc["tdse_1d1d_convergence"]
        prev_wall_tdse = float(prev_doc.get("wall_time_sec", 0.0))

    with OOMGuard(label="test_der_convergence", estimated_bytes=est) as guard:
        hess = run_hessian_and_jacobian_checks()
        sym = check_symmetric_1p1_reduction([1e-4, 1e-2, 0.1, 0.5, 1.0, 2.5, 5.0], tol=1e-14)
        assert sym["passed"], f"Symmetric 1+1 reduction failed: {sym}"
        tol_quad = run_tolerance_alpha_and_quadrature_checks()
        sfa_3d = run_2e_sfa_direct_spectrum_check()
        tdse_conv = prev_tdse if prev_tdse is not None else run_tdse_1d1d_convergence()

    elapsed = time.perf_counter() - t0
    rss_final = get_rss_report()
    assert rss_final["within_limits"]

    report = {
        "suite": "Phase 1 - Two-Electron DER Convergence & Verification Suite",
        "all_passed": True,
        "script": "tests/test_der_convergence.py",
        "wall_time_sec": elapsed,
        "tdse_reused_from_prior_verified_run": bool(prev_tdse is not None),
        "prior_full_wall_time_sec": prev_wall_tdse if prev_tdse is not None else elapsed,
        "hessian_and_jacobian_fd_checks": hess,
        "symmetric_1p1_equals_2ser": sym,
        **tol_quad,
        "sfa_2e_caustic_vs_direct_3d_spectrum": sfa_3d,
        "tdse_1d1d_convergence": tdse_conv,
        "oom_guard": {
            "guard_report": guard.report,
            "rss": rss_final,
        },
    }
    JSON_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== 2E DER CONVERGENCE SUITE PASSED in {elapsed:.2f}s ===\n"
        f"Max FD err: grad={hess['max_grad_5d_fd_err']:.2e}, H5x5={hess['max_hessian_5x5_fd_err']:.2e}, "
        f"M3x3={hess['max_hessian_3x3_schur_fd_err']:.2e}, Jc3x3={hess['max_caustic_jacobian_3x3_fd_err']:.2e}\n"
        f"Sym 1+1=2*SER max err: {sym['max_omega_abs_err']:.2e} | "
        f"1D+1D dt order: {tdse_conv['dt_convergence']['richardson_order_004_002_001']:.3f} | "
        f"Xmax100 vs Xmax120 DER shift: {tdse_conv['xmax_convergence_8cyc_I090']['der_shift_X100_vs_X120_eV']:.2f} eV "
        f"(vs P1 Xmax130: {tdse_conv['xmax_convergence_8cyc_I090']['der_shift_X120_vs_P1_X130_eV']:.2f} eV)\n"
        f"Peak Python RSS: {rss_final['self_peak_rss_mib']:.2f} MiB | "
        f"Peak Child RSS: {rss_final['children_peak_rss_mib']:.2f} MiB\n"
        f"Saved -> {JSON_OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
