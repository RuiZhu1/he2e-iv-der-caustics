#!/usr/bin/env python3
"""
Phase 1 — Campaign B: Four-Branch Catastrophe Unfolding & Uniform Diffraction
=============================================================================
Produces:
  - results/four_branch_unfolding.npz   (branch trajectories, coalescence loci, uniform diffraction spectra)
  - results/four_branch_unfolding.json  (summary metrics, desync checks, direct 3D SFA errors, RSS log)

Covers:
  1. Coalescence & unfolding loci across eta in [1.0, 2.5] (31 points) at r1 = 0.50 and r1 = 1.097 (He I=1.50)
     for 1+1 and 1+3:
       - Unfolded A2 x A2 double-fold positions 2*Omega_c^(1)(r1) and 2*Omega_c^(2)(eta*r1)
       - Exact simultaneous DER caustic Omega_c^(n1+n2), sheet classification (C1C2 -> S1L2),
         quadrant-traversal energies Omega_cross_e1, Omega_cross_e2 (notes/theory.md Eq. 60)
       - Two-Airy Desynchronization deficit exact vs Eq. (61) analytical prediction
  2. Explicit 4-branch trajectories (S1S2, S1L2, L1S2, L1L2) vs photon energy at r1 = 0.50
     across eta in {1.0, 1.25, 1.5, 2.0, 2.21324, 2.5} for both uncoupled (gamma=0) and
     temporally coupled (gamma = 0.25, 1.0, 4.0) 4-time correlation action.
  3. Uniform diffraction envelopes across the caustic:
       - Exact 2e CFU uniform Airy spectra vs factorized 3D Cauchy direct 2e-SFA quadrature
         across all 3 families (1+1, 1+2, 1+3) for He 400 nm at I = 0.90, 1.50, 2.00 x 10^15 W/cm^2
       - Finite-correlation-time four-branch uniform multi-branch convolution (Eq. 63) across
         sigma_t in {0.0, 0.5, 1.5, 4.0, 10.0} a.u. for eta = 1.0 vs He eta = 2.21324.

All calculations run strictly inside src/oom_guard.py.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.der_caustics import (
    compute_der_uniform_airy_spectrum,
    compute_four_branch_uniform_convolution,
    solve_der_caustic,
    solve_four_branch_unfolding,
    two_airy_desynchronization_prediction,
)
from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report
from src.ser_caustics import (
    EV_PER_AU,
    IP1_HE_EV,
    IP2_HE_EV,
    OMEGA_400,
    solve_ser_caustic,
)

RESULTS_DIR = ROOT / "results"
NPZ_OUT = RESULTS_DIR / "four_branch_unfolding.npz"
JSON_OUT = RESULTS_DIR / "four_branch_unfolding.json"


def main() -> int:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    est = estimate_array_bytes([((240, 720), np.complex128)], safety_factor=4.0)
    npz_data: Dict[str, Any] = {}

    eta_loci = np.linspace(1.0, 2.5, 31)
    eta_he = IP2_HE_EV / IP1_HE_EV
    r1_he15 = IP1_HE_EV / (((0.206741 ** 2) / (4.0 * OMEGA_400 ** 2)) * EV_PER_AU)

    loci_summary: Dict[str, Any] = {}
    branch_tracks_summary: List[Dict[str, Any]] = []
    airy_vs_direct_summary: List[Dict[str, Any]] = []
    conv_summary: List[Dict[str, Any]] = []

    with OOMGuard(label="campaign_b_four_branch", estimated_bytes=est) as guard:
        # 1. Coalescence & quadrant-traversal loci across eta in [1.0, 2.5]
        for tag_r, r1_val in (("r050", 0.50), ("rHe150", r1_he15)):
            for fam in ("1+1", "1+3"):
                n_e = len(eta_loci)
                om_f1 = np.empty(n_e, dtype=np.complex128)
                om_f2 = np.empty(n_e, dtype=np.complex128)
                om_sim = np.empty(n_e, dtype=np.complex128)
                om_cr1 = np.empty(n_e, dtype=np.complex128)
                om_cr2 = np.empty(n_e, dtype=np.complex128)
                ar_1 = np.empty(n_e, dtype=np.float64)
                ar_2 = np.empty(n_e, dtype=np.float64)
                ar_2e = np.empty(n_e, dtype=np.float64)
                desync_ex = np.empty(n_e, dtype=np.float64)
                desync_pr = np.empty(n_e, dtype=np.float64)
                sheets: List[str] = []

                for idx, ev in enumerate(eta_loci):
                    r2_val = r1_val * float(ev)
                    c1 = solve_ser_caustic(r1_val, return_order=1 if fam == "1+1" else 3)
                    c2 = solve_ser_caustic(r2_val, return_order=1)
                    # Call solve_four_branch_unfolding on a minimal 2-point omega grid to get exact quadrant crossings
                    om_min = min(2.0 * c1["omega_c_re_up"], 2.0 * c2["omega_c_re_up"]) - 0.8
                    unf = solve_four_branch_unfolding(
                        r1_val, float(ev), [om_min, om_min + 0.2], gamma_coupling=0.0, family=fam
                    )
                    dp = two_airy_desynchronization_prediction(r1_val, r2_val, family=fam)
                    om_f1[idx] = unf["unfolded_fold_1_up"]
                    om_f2[idx] = unf["unfolded_fold_2_up"]
                    om_sim[idx] = unf["simultaneous_caustic_up"]
                    om_cr1[idx] = unf["omega_cross_e1_up"]
                    om_cr2[idx] = unf["omega_cross_e2_up"]
                    ar_1[idx] = unf["ar_c_1e_e1"]
                    ar_2[idx] = unf["ar_c_1e_e2"]
                    ar_2e[idx] = unf["ar_c_2e"]
                    desync_ex[idx] = dp["desync_deficit_exact_up"]
                    desync_pr[idx] = dp["desync_deficit_pred_up"]
                    sheets.append(unf["simultaneous_caustic_sheet"])

                key = f"{tag_r}_{fam.replace('+', 'p')}"
                npz_data[f"loci_eta_{key}"] = eta_loci
                npz_data[f"loci_fold1_{key}"] = om_f1
                npz_data[f"loci_fold2_{key}"] = om_f2
                npz_data[f"loci_sim_caustic_{key}"] = om_sim
                npz_data[f"loci_cross_e1_{key}"] = om_cr1
                npz_data[f"loci_cross_e2_{key}"] = om_cr2
                npz_data[f"loci_ar1_{key}"] = ar_1
                npz_data[f"loci_ar2_{key}"] = ar_2
                npz_data[f"loci_ar2e_{key}"] = ar_2e
                npz_data[f"loci_desync_exact_{key}"] = desync_ex
                npz_data[f"loci_desync_pred_{key}"] = desync_pr

                loci_summary[key] = {
                    "r1": float(r1_val),
                    "family": fam,
                    "eta_range": [float(eta_loci[0]), float(eta_loci[-1])],
                    "sheet_at_eta1": sheets[0],
                    "sheet_at_eta2p5": sheets[-1],
                    "fold_splitting_at_eta1_up": float(np.real(om_f2[0] - om_f1[0])),
                    "fold_splitting_at_eta2p5_up": float(np.real(om_f2[-1] - om_f1[-1])),
                    "sim_caustic_at_eta1_up": float(np.real(om_sim[0])),
                    "sim_caustic_at_eta2p5_up": float(np.real(om_sim[-1])),
                    "max_desync_deficit_up": float(np.max(desync_ex)),
                    "max_desync_pred_err_up": float(np.max(np.abs(desync_ex - desync_pr))),
                }

        # 2. Explicit 4-branch trajectories (S1S2, S1L2, L1S2, L1L2) across eta & coupling gamma (1+1 at r1=0.50)
        for eta_v in (1.0, 1.25, 1.5, 2.0, eta_he, 2.5):
            c1 = solve_ser_caustic(0.50, return_order=1)
            c2 = solve_ser_caustic(0.50 * eta_v, return_order=1)
            c2e = solve_der_caustic(0.50, 0.50 * eta_v, family="1+1")
            om_lo = 2.0 * c1["omega_c_re_up"] - 1.2
            om_hi = max(2.0 * c2["omega_c_re_up"], c2e["omega_c_re_up"]) + 0.6
            om_g = np.linspace(om_lo, om_hi, 65)

            for gam in (0.0, 0.25, 1.0, 4.0):
                unf = solve_four_branch_unfolding(0.50, eta_v, om_g, gamma_coupling=gam, family="1+1")
                etag = f"eta{int(round(eta_v*1000)):04d}_g{int(round(gam*100)):03d}"
                npz_data[f"track_om_{etag}"] = om_g
                for bname in ("S1S2", "S1L2", "L1S2", "L1L2"):
                    br = unf["branches"][bname]
                    npz_data[f"track_{etag}_{bname}_ar1"] = br["alpha_r1"]
                    npz_data[f"track_{etag}_{bname}_ar2"] = br["alpha_r2"]
                    npz_data[f"track_{etag}_{bname}_phi"] = br["phi_dimless"]
                    npz_data[f"track_{etag}_{bname}_det"] = br["det_M4"]

                # Record mixed-branch separation |ar1 - ar2| and suppression Im(Phi) near simultaneous caustic
                ic = int(np.argmin(np.abs(om_g - c2e["omega_c_re_up"])))
                branch_tracks_summary.append({
                    "r1": 0.50,
                    "eta": float(eta_v),
                    "gamma_coupling": float(gam),
                    "fold_splitting_up": unf["fold_splitting_up"],
                    "simultaneous_caustic_re_up": float(np.real(unf["simultaneous_caustic_up"])),
                    "simultaneous_caustic_sheet": unf["simultaneous_caustic_sheet"],
                    "at_sim_caustic_ar_diff_S1S2": float(abs(unf["branches"]["S1S2"]["alpha_r1"][ic] - unf["branches"]["S1S2"]["alpha_r2"][ic])),
                    "at_sim_caustic_ar_diff_S1L2": float(abs(unf["branches"]["S1L2"]["alpha_r1"][ic] - unf["branches"]["S1L2"]["alpha_r2"][ic])),
                    "at_sim_caustic_im_phi_S1S2": float(np.imag(unf["branches"]["S1S2"]["phi_dimless"][ic])),
                    "at_sim_caustic_im_phi_S1L2": float(np.imag(unf["branches"]["S1L2"]["phi_dimless"][ic])),
                    "at_sim_caustic_im_phi_L1S2": float(np.imag(unf["branches"]["L1S2"]["phi_dimless"][ic])),
                })

        # 3a. Exact 2e CFU uniform Airy diffraction envelopes vs factorized 3D Cauchy direct 2e-SFA
        ip1_au, ip2_au = IP1_HE_EV / EV_PER_AU, IP2_HE_EV / EV_PER_AU
        for tag_i, E0_v in (("I090", 0.160000), ("I150", 0.206741), ("I200", 0.238724)):
            Up_au = (E0_v * E0_v) / (4.0 * OMEGA_400 * OMEGA_400)
            Up_eV = Up_au * EV_PER_AU
            r1_v, r2_v = IP1_HE_EV / Up_eV, IP2_HE_EV / Up_eV
            for fam in ("1+2", "1+3", "1+1"):
                c2e = solve_der_caustic(r1_v, r2_v, family=fam)
                om_g = np.linspace(c2e["omega_c_re_up"] - 1.6, c2e["omega_c_re_up"] + 1.4, 61)
                sp = compute_der_uniform_airy_spectrum(
                    om_g,
                    E0_au=E0_v,
                    omega_au=OMEGA_400,
                    Ip1_au=ip1_au,
                    Ip2_au=ip2_au,
                    family=fam,
                    dipole_model="prefactor_3d",
                    include_direct_sfa=True,
                )
                assert sp["direct_vs_airy_caustic_band_median_mag_err"] < 0.04
                ktag = f"airy2e_{tag_i}_{fam.replace('+', 'p')}"
                npz_data[f"{ktag}_omega_eV"] = sp["omega_eV"]
                npz_data[f"{ktag}_S_unif"] = sp["S_unif"]
                npz_data[f"{ktag}_S_direct"] = sp["S_direct_sfa"]
                npz_data[f"{ktag}_S_sp_sum"] = np.abs(sp["M_sp_sum"]) ** 2
                npz_data[f"{ktag}_zeta"] = sp["zeta"]

                # Compute numerical dOmega/dzeta near Re(Omega_c) and half/quarter-max crossings
                om_ev = sp["omega_eV"]
                zeta_v = sp["zeta"]
                s_u = sp["S_unif"]
                om_c_re = float(np.real(sp["omega_c_eV"]))
                ic = int(np.argmin(np.abs(om_ev - om_c_re)))
                i0, i1 = max(0, ic - 1), min(len(om_ev) - 1, ic + 1)
                da_num = complex((om_ev[i1] - om_ev[i0]) / (zeta_v[i1] - zeta_v[i0]))
                pk_idx = int(np.argmin(np.abs(om_ev - sp["omega_airy_peak_eV"])))
                tail_s = s_u[pk_idx:] / max(float(s_u[pk_idx]), 1e-300)
                tail_e = om_ev[pk_idx:]

                def _cross(frac: float) -> float:
                    idx_c = np.where(tail_s <= frac)[0]
                    if len(idx_c) == 0 or idx_c[0] == 0:
                        return float("nan")
                    k1 = int(idx_c[0])
                    k0 = k1 - 1
                    t = (frac - tail_s[k0]) / (tail_s[k1] - tail_s[k0])
                    return float(tail_e[k0] + t * (tail_e[k1] - tail_e[k0]))

                airy_vs_direct_summary.append({
                    "intensity_tag": tag_i,
                    "E0_au": E0_v,
                    "Up_eV": Up_eV,
                    "family": fam,
                    "caustic_re_eV": om_c_re,
                    "caustic_im_eV": float(np.imag(sp["omega_c_eV"])),
                    "delta_airy_analytic_eV": float(np.real(sp["delta_airy_analytic_eV"])),
                    "delta_airy_numeric_eV": float(np.real(da_num)),
                    "airy_peak_eV": sp["omega_airy_peak_eV"],
                    "airy_peak_offset_eV": sp["airy_peak_offset_eV"],
                    "airy_half_max_eV": _cross(0.5),
                    "airy_quarter_max_eV": _cross(0.25),
                    "median_mag_err_vs_direct_3d_sfa": sp["direct_vs_airy_caustic_band_median_mag_err"],
                    "median_cplx_err_vs_direct_3d_sfa": sp["direct_vs_airy_caustic_band_median_cplx_err"],
                })

        # 3b. Finite-correlation-time four-branch uniform convolution (Eq. 63) across sigma_t
        E0_conv = 0.206741
        Up_conv_au = (E0_conv * E0_conv) / (4.0 * OMEGA_400 * OMEGA_400)
        for case_lbl, ip1_c, ip2_c, fam in [
            ("sym_eta1_1p1", 0.50 * Up_conv_au, 0.50 * Up_conv_au, "1+1"),
            ("he_eta2p21_1p1", ip1_au, ip2_au, "1+1"),
            ("he_eta2p21_1p3", ip1_au, ip2_au, "1+3"),
        ]:
            c2e = solve_der_caustic(ip1_c / Up_conv_au, ip2_c / Up_conv_au, family=fam)
            om_g = np.linspace(c2e["omega_c_re_up"] - 2.0, c2e["omega_c_re_up"] + 1.5, 91)
            npz_data[f"conv_{case_lbl}_omega_eV"] = om_g * Up_conv_au * EV_PER_AU
            for sig_t in (0.0, 0.5, 1.5, 4.0, 10.0):
                cv = compute_four_branch_uniform_convolution(
                    om_g, E0_conv, OMEGA_400, ip1_c, ip2_c, sigma_t_au=sig_t, family=fam, n_conv=240
                )
                stag = f"conv_{case_lbl}_st{int(round(sig_t*10)):03d}"
                npz_data[f"{stag}_S"] = cv["S_conv"]
                s_norm = cv["S_conv"] / max(float(np.max(cv["S_conv"])), 1e-300)
                pk_idx = int(np.argmax(s_norm))
                # Half-max past peak
                tail = s_norm[pk_idx:]
                e_tail = cv["omega_eV"][pk_idx:]
                ih = np.where(tail <= 0.5)[0]
                e_hm = float(e_tail[ih[0]]) if len(ih) > 0 else float("nan")
                conv_summary.append({
                    "case": case_lbl,
                    "family": fam,
                    "sigma_t_au": float(sig_t),
                    "caustic_re_eV": c2e["omega_c_re_up"] * Up_conv_au * EV_PER_AU,
                    "peak_eV": float(cv["omega_eV"][pk_idx]),
                    "half_max_eV": e_hm,
                    "max_S_unnorm": float(np.max(cv["S_conv"])),
                })

    np.savez_compressed(NPZ_OUT, **npz_data)
    elapsed = time.perf_counter() - t0
    rss_final = get_rss_report()
    assert rss_final["within_limits"]

    report = {
        "campaign": "Campaign B - Four-Branch Catastrophe Unfolding & Uniform Diffraction",
        "passed": True,
        "script": "tests/run_campaign_b_four_branch.py",
        "npz_file": "results/four_branch_unfolding.npz",
        "wall_time_sec": elapsed,
        "loci_summary": loci_summary,
        "four_branch_tracks_summary": branch_tracks_summary,
        "uniform_2e_airy_vs_direct_3d_sfa": airy_vs_direct_summary,
        "four_branch_convolution_summary": conv_summary,
        "oom_guard": {
            "guard_report": guard.report,
            "rss": rss_final,
        },
    }
    JSON_OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"=== CAMPAIGN B COMPLETE in {elapsed:.2f}s ===\n"
        f"Loci sets: {len(loci_summary)} | 4-branch tracks: {len(branch_tracks_summary)} | "
        f"2e Airy vs 3D SFA cases: {len(airy_vs_direct_summary)} | Conv curves: {len(conv_summary)}\n"
        f"Peak Python RSS: {rss_final['self_peak_rss_mib']:.2f} MiB | Saved -> {NPZ_OUT}, {JSON_OUT}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
