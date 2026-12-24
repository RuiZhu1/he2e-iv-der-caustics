#!/usr/bin/env python3
"""
Phase 1 Diagnostic Figure Generator for Campaigns A, B, C, and D
================================================================
Reads machine-readable outputs in `results/` and generates crisp,
multi-panel diagnostic PNGs in `results/diagnostics/` strictly inside
`src/oom_guard.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.oom_guard import OOMGuard, estimate_array_bytes, get_rss_report

RESULTS = ROOT / "results"
DIAG = RESULTS / "diagnostics"


def plot_campaign_a() -> Path:
    j = json.loads((RESULTS / "caustic_universal_maps.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / "caustic_universal_maps.npz")
    r1 = z["r1_grid"]
    eta = z["eta_grid"]
    R1, ETA = np.meshgrid(r1, eta, indexing="ij")

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.30)

    # (a) F_eff^(1+3)(r1, eta) contour map with real atomic species eta lines
    ax = axes[0, 0]
    fe13 = z["F_eff_1p3"]
    cf = ax.contourf(R1, ETA, fe13, levels=18, cmap="viridis")
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label(r"$F_{\mathrm{eff}}^{(1+3)}(r_1, \eta)$")
    species_etas = [("He", 2.213), ("Ne", 1.900), ("Ar", 1.753), ("Mg", 1.966)]
    for name, et_v in species_etas:
        ax.axhline(et_v, color="white", ls="--", lw=1.0, alpha=0.85)
        ax.text(2.88, et_v + 0.03, name, color="white", fontsize=8.5, ha="right", fontweight="bold")
    ax.set_xlabel(r"$r_1 = I_{p1} / U_p$")
    ax.set_ylabel(r"Asymmetry $\eta = I_{p2} / I_{p1}$")
    ax.text(-0.14, 1.03, "(a)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (b) Ordering F_eff^(1+1) > F_eff^(1+3) > F_eff^(1+2) vs r1 at eta=1 and eta=2.2 (He)
    ax = axes[0, 1]
    j_he = int(np.argmin(np.abs(eta - 2.2)))
    colors = {"1+1": "#1f4e79", "1+3": "#c0392b", "1+2": "#27ae60"}
    for fam in ("1+1", "1+3", "1+2"):
        tag = fam.replace("+", "p")
        fe = z[f"F_eff_{tag}"]
        ax.plot(r1, fe[:, j_he], "-", lw=2.2, color=colors[fam], label=rf"{fam} ($\eta=2.2$)")
        ax.plot(r1, fe[:, 0], "--", lw=1.5, color=colors[fam], alpha=0.75, label=rf"{fam} ($\eta=1.0$)")
    ax.set_xlabel(r"$r_1 = I_{p1} / U_p$")
    ax.set_ylabel(r"Effective Lewenstein coefficient $F_{\mathrm{eff}}$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, ncol=2, loc="lower left")
    ax.text(-0.14, 1.03, "(b)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (c) Canonical (F1, F2, F_eff) vs r1 at He eta=2.21324
    ax = axes[1, 0]
    sub = [r for r in j["canonical_F1_F2_subgrid"] if abs(r["eta"] - 2.21324) < 1e-3]
    for fam in ("1+1", "1+3", "1+2"):
        rows = sorted([r for r in sub if r["family"] == fam], key=lambda x: x["r1"])
        rs = [x["r1"] for x in rows]
        ax.plot(rs, [x["F1"] for x in rows], "o--", lw=1.6, ms=4.5, color=colors[fam], label=rf"$F_1^{{({fam})}}$")
        ax.plot(rs, [x["F2"] for x in rows], "s-", lw=2.0, ms=4.5, color=colors[fam], label=rf"$F_2^{{({fam})}}$")
    ax.axhline(1.0, color="#7f8c8d", ls=":", lw=1.3, label="Classical unity (=1)")
    ax.set_xlabel(r"$r_1 = I_{p1} / U_p$ (at He $\eta = 2.213$)")
    ax.set_ylabel(r"Canonical marginal weights $F_1, F_2$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2, loc="lower right")
    ax.text(-0.14, 1.03, "(c)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (d) Real atomic species matched r1=1.0 quantum extension (eV) at 400 nm
    ax = axes[1, 1]
    sp_order = ["He", "Ne", "Ar", "Be", "Mg"]
    x_pos = np.arange(len(sp_order))
    width = 0.25
    m_rows = [r for r in j["species_matched_r1_survey"] if abs(r["r1_target"] - 1.0) < 1e-6 and abs(r["wavelength_nm"] - 400.0) < 1e-3]
    m_map = {r["species"]: r for r in m_rows}
    for idx_f, fam in enumerate(("1+1", "1+3", "1+2")):
        exts = [m_map[s]["families"][fam]["caustic_re_eV"] - m_map[s]["families"][fam]["classical_eV"] for s in sp_order]
        ax.bar(x_pos + (idx_f - 1) * width, exts, width=width, color=colors[fam], label=fam)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(sp_order)
    ax.set_xlabel(r"Atomic species (matched $r_1 = 1.0$, $\lambda = 400$ nm)")
    ax.set_ylabel(r"Quantum extension $\mathrm{Re}(\Omega_c) - (\kappa U_p + I_0)$ (eV)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.text(-0.14, 1.03, "(d)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    out = DIAG / "campaign_a_universal_maps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_campaign_b() -> Path:
    j = json.loads((RESULTS / "four_branch_unfolding.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / "four_branch_unfolding.npz")

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.30)

    # (a) Coalescence & unfolding loci vs eta (r1=0.50, 1+1)
    ax = axes[0, 0]
    eta = z["loci_eta_r050_1p1"]
    ax.plot(eta, np.real(z["loci_fold1_r050_1p1"]), "--", lw=1.8, color="#27ae60", label=r"Unfolded fold $2\Omega_c^{(1)}(r_1)$")
    ax.plot(eta, np.real(z["loci_fold2_r050_1p1"]), "--", lw=1.8, color="#8e44ad", label=r"Unfolded fold $2\Omega_c^{(2)}(\eta r_1)$")
    ax.plot(eta, np.real(z["loci_sim_caustic_r050_1p1"]), "-", lw=2.4, color="#c0392b", label=r"Simultaneous DER caustic $\Omega_c^{(1+1)}$")
    ax.plot(eta, np.real(z["loci_cross_e1_r050_1p1"]), ":", lw=1.6, color="#1f4e79", label=r"Quadrant crossing $\Omega_{\mathrm{cross}}^{(1)}$")
    ax.set_xlabel(r"Asymmetry $\eta = I_{p2}/I_{p1}$ ($r_1 = 0.50$, $1+1$)")
    ax.set_ylabel(r"Caustic energy $\mathrm{Re}(\Omega) / U_p$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper left")
    ax.text(-0.14, 1.03, "(a)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (b) Two-Airy Desynchronization Theorem exact vs Eq. (61)
    ax = axes[0, 1]
    for key, lbl, col in [
        ("r050_1p1", r"$1+1$ ($r_1=0.50$)", "#1f4e79"),
        ("r050_1p3", r"$1+3$ ($r_1=0.50$)", "#c0392b"),
        ("rHe150_1p3", r"$1+3$ (He $I=1.50$)", "#27ae60"),
    ]:
        et = z[f"loci_eta_{key}"]
        ax.plot(et, z[f"loci_desync_exact_{key}"] * 1e3, "-", lw=2.2, color=col, label=f"{lbl} exact")
        ax.plot(et[::3], z[f"loci_desync_pred_{key}"][::3] * 1e3, "o", ms=4.5, color=col, mfc="white", label=f"{lbl} Eq. (61)")
    ax.set_xlabel(r"Asymmetry $\eta = I_{p2}/I_{p1}$")
    ax.set_ylabel(r"Desynchronization deficit $10^3\,\Delta\Omega_{\mathrm{desync}} / U_p$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, loc="center right")
    ax.text(-0.14, 1.03, "(b)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (c) Exact 2e CFU uniform Airy vs 3D Cauchy direct 2e-SFA at He I=1.50 (1+3)
    ax = axes[1, 0]
    ev = z["airy2e_I150_1p3_omega_eV"]
    su = z["airy2e_I150_1p3_S_unif"]
    pk = float(np.max(su))
    sd = z["airy2e_I150_1p3_S_direct"] / pk
    ssp = z["airy2e_I150_1p3_S_sp_sum"] / pk
    su = su / pk
    row13 = next(r for r in j["uniform_2e_airy_vs_direct_3d_sfa"] if r["intensity_tag"] == "I150" and r["family"] == "1+3")
    ax.semilogy(ev, np.maximum(sd, 1e-12), "o", ms=3.5, color="#2c3e50", label="Direct 3D Cauchy 2e-SFA")
    ax.semilogy(ev, np.maximum(su, 1e-12), "-", lw=2.2, color="#c0392b", label="Uniform 2e CFU Airy")
    ax.semilogy(ev, np.maximum(ssp, 1e-12), "--", lw=1.2, color="#7f8c8d", label="Naive 2e SP")
    ax.axvline(row13["caustic_re_eV"], color="#1f4e79", ls=":", lw=1.6, label=rf"$\mathrm{{Re}}(\Omega_c)={row13['caustic_re_eV']:.1f}$ eV")
    ax.set_ylim(1e-5, 10.0)
    ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV) [He $I=1.50$, $1+3$]")
    ax.set_ylabel("Normalized half-cycle 2e HHG yield")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.text(-0.14, 1.03, "(c)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (d) Four-branch uniform convolution across sigma_t (He eta=2.213, 1+1)
    ax = axes[1, 1]
    ev_c = z["conv_he_eta2p21_1p1_omega_eV"]
    cols_s = ["#1f4e79", "#2980b9", "#27ae60", "#d35400", "#c0392b"]
    for col, st in zip(cols_s, (0.0, 0.5, 1.5, 4.0, 10.0)):
        S_c = z[f"conv_he_eta2p21_1p1_st{int(round(st*10)):03d}_S"]
        ax.semilogy(ev_c, np.maximum(S_c / np.max(S_c), 1e-8), lw=1.8, color=col, label=rf"$\sigma_t = {st:.1f}$ a.u.")
    ax.set_ylim(1e-6, 2.0)
    ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV) [He $I=1.50$, $1+1$]")
    ax.set_ylabel("Normalized 4-branch convolution yield")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left")
    ax.text(-0.14, 1.03, "(d)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    out = DIAG / "campaign_b_four_branch.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_campaign_c() -> Path:
    j = json.loads((RESULTS / "coulomb_vee_tdse_comparison.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / "coulomb_vee_tdse_spectra.npz")

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.30)

    # (a) 1D+1D TDSE lambda_ee spectra at I=1.50
    ax = axes[0, 0]
    ev = z["ev_I150_dial"]
    cols = ["#7f8c8d", "#2980b9", "#27ae60", "#d35400", "#c0392b"]
    for col, lam in zip(cols, (0.0, 0.25, 0.50, 0.75, 1.0)):
        s = z[f"S_norm_I150_lam{int(round(lam*100)):03d}"]
        # light smoothing for readability
        k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
        k /= np.sum(k)
        sm = np.convolve(np.maximum(s, 1e-22), k, mode="same")
        ax.semilogy(ev, sm, lw=1.6, color=col, label=rf"$\lambda_{{ee}} = {lam:.2f}$")
    ax.set_xlim(20.0, 310.0)
    ax.set_ylim(1e-18, 2.0)
    ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV) [1D+1D $I=1.50$]")
    ax.set_ylabel("Normalized HHG spectral power")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left")
    ax.text(-0.14, 1.03, "(a)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (b) Static vs dynamic V_ee cutoff shift across lambda_ee = 0.25..1.0
    ax = axes[0, 1]
    dial = [r for r in j["tdse_1d1d_lambda_ee_dial_I150"]["rows"] if r["lambda_ee"] > 0.0]
    lams = [r["lambda_ee"] for r in dial]
    ax.errorbar(
        lams, [r["der_eV"] for r in dial], yerr=[r["der_unc_eV"] for r in dial],
        fmt="o-", ms=6.5, lw=2.0, capsize=3.5, color="#c0392b", label="1D+1D TDSE DER knee",
    )
    ax.plot(lams, [r["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"] for r in dial], "s--", lw=1.8, color="#1f4e79", label=r"8-cyc Volkov $1+3$ (static $I_{p1}(\lambda_{ee})$)")
    ax.plot(lams, [r["sfa_and_eikonal"]["1+3"]["shifted_8cyc_eV"] for r in dial], "^-", lw=1.8, color="#27ae60", label=r"8-cyc $1+3$ + eikonal $(\Delta\Omega_C + \Delta\Omega_{ee})$")
    ax.plot(lams, [r["sfa_and_eikonal"]["1+1"]["sin2_8cyc_volkov_eV"] for r in dial], "d:", lw=1.5, color="#8e44ad", label=r"8-cyc Volkov $1+1$")
    ax.set_xlabel(r"Mutual repulsion scaling $\lambda_{ee}$ ($I=1.50 \times 10^{15}\ \mathrm{W/cm^2}$)")
    ax.set_ylabel(r"DER cutoff photon energy (eV)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right")
    ax.text(-0.14, 1.03, "(b)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (c) Eikonal nuclear-Coulomb vs mutual V_ee shifts vs intensity
    ax = axes[1, 0]
    em = j["eikonal_coulomb_vee_matrix"]
    fcols = {"1+1": "#1f4e79", "1+3": "#c0392b", "1+2": "#27ae60"}
    for fam in ("1+1", "1+3", "1+2"):
        rows = sorted([r for r in em if r["family"] == fam], key=lambda x: x["Up_eV"])
        ups = [r["Up_eV"] for r in rows]
        ax.plot(ups, [r["delta_Omega_coul_eV"] for r in rows], "o--", lw=1.6, color=fcols[fam], label=rf"$\Delta\Omega_C$ ({fam})")
        ax.plot(ups, [r["delta_Omega_ee_cont_eV"] for r in rows], "s-", lw=2.0, color=fcols[fam], label=rf"$\Delta\Omega_{{ee}}^{{\mathrm{{cont}}}}$ ({fam})")
    ax.axhline(0.0, color="#7f8c8d", ls=":", lw=1.2)
    ax.set_xlabel(r"Ponderomotive energy $U_p$ (eV)")
    ax.set_ylabel(r"First-order eikonal caustic shift (eV)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, loc="center left")
    ax.text(-0.14, 1.03, "(c)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (d) LineShine 3D+3D TDSE & 1D+1D / Wang 2026 confrontation vs 2e-SFA caustics
    ax = axes[1, 1]
    l1d = j["legacy_1d_and_wang2026_confrontation"]
    ups_1d = [r["Up_eV"] for r in l1d]
    ax.plot(ups_1d, [r["sfa_cw_1p2_eV"] for r in l1d], "--", lw=1.5, color="#27ae60", label="2e-SFA CW 1+2")
    ax.plot(ups_1d, [r["sfa_8cyc_1p3_eV"] for r in l1d], "-", lw=2.0, color="#c0392b", label="2e-SFA 8-cyc 1+3")
    ax.plot(ups_1d, [r["sfa_8cyc_1p1_eV"] for r in l1d], "-", lw=2.0, color="#1f4e79", label="2e-SFA 8-cyc 1+1")
    ax.plot(ups_1d, [r["eikonal_1p1_shifted_8cyc_eV"] for r in l1d], ":", lw=1.7, color="#1f4e79", label="8-cyc 1+1 + eikonal")
    b3d = j["lineshine_3d_tdse_confrontation"]
    b52 = [r for r in b3d if "52ch" in r["label"]]
    b88 = [r for r in b3d if "88ch" in r["label"]]
    ax.errorbar([r["Up_eV"] for r in b52], [r["der_eV"] for r in b52], yerr=[r["der_unc_eV"] for r in b52], fmt="o", ms=7.0, capsize=3.5, color="#c0392b", label="LineShine 3D 52ch")
    ax.errorbar([r["Up_eV"] for r in b88], [r["der_eV"] for r in b88], yerr=[r["der_unc_eV"] for r in b88], fmt="*", ms=9.5, capsize=3.5, color="#000000", label="LineShine 3D 88ch")
    ax.errorbar(ups_1d, [r["tdse_der_eV"] for r in l1d], yerr=[r["tdse_der_unc_eV"] for r in l1d], fmt="D", ms=5.5, capsize=3.0, color="#d35400", label="1D+1D He (incl. Wang 2026)")
    ax.set_xlabel(r"Ponderomotive energy $U_p$ (eV) [400 nm He]")
    ax.set_ylabel(r"DER cutoff photon energy (eV)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="upper left")
    ax.text(-0.14, 1.03, "(d)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    out = DIAG / "campaign_c_coulomb_tdse.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_campaign_d() -> Path:
    jp = json.loads((RESULTS / "pulse_shape_caustics.json").read_text(encoding="utf-8"))
    je = json.loads((RESULTS / "ellipticity_caustics_sm.json").read_text(encoding="utf-8"))
    zp = np.load(RESULTS / "pulse_shape_tdse_spectra.npz")

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 8.6), dpi=180)
    plt.subplots_adjust(hspace=0.32, wspace=0.30)

    # (a) Finite-pulse 2e-SFA shifts vs CW across N_c = 4, 8, 16 (I=1.50, 1+3 & 1+1)
    ax = axes[0, 0]
    scols = {"sin2": "#c0392b", "trapezoid": "#1f4e79", "gaussian": "#27ae60"}
    srows = [r for r in jp["sfa_finite_pulse_caustics"] if r["intensity_tag"] == "I150"]
    for sh in ("sin2", "trapezoid", "gaussian"):
        r13 = sorted([r for r in srows if r["shape"] == sh and r["family"] == "1+3"], key=lambda x: x["n_cycles"])
        r11 = sorted([r for r in srows if r["shape"] == sh and r["family"] == "1+1"], key=lambda x: x["n_cycles"])
        ax.plot([x["n_cycles"] for x in r13], [x["shift_vs_cw_eV"] for x in r13], "o-", lw=2.0, color=scols[sh], label=f"{sh} (1+3)")
        ax.plot([x["n_cycles"] for x in r11], [x["shift_vs_cw_eV"] for x in r11], "s--", lw=1.5, color=scols[sh], alpha=0.8, label=f"{sh} (1+1)")
    ax.axhline(0.0, color="#7f8c8d", ls=":", lw=1.2)
    ax.set_xticks([4, 8, 16])
    ax.set_xlabel(r"Pulse duration $N_c$ (optical cycles, He $I=1.50$)")
    ax.set_ylabel(r"Finite-pulse shift $\mathrm{Re}(\Omega_c - \Omega_c^{\mathrm{CW}})$ (eV)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2, loc="lower right")
    ax.text(-0.14, 1.03, "(a)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (b) 1D+1D TDSE pulse-shape spectra at I=0.90, N_c=8
    ax = axes[0, 1]
    for sh in ("sin2", "trapezoid", "gaussian"):
        ev = zp[f"ev_I090_{sh}_N8"]
        sp = zp[f"S_norm_I090_{sh}_N8"]
        k = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
        k /= np.sum(k)
        sm = np.convolve(np.maximum(sp, 1e-22), k, mode="same")
        ax.semilogy(ev, sm, lw=1.8, color=scols[sh], label=f"1D+1D {sh} ($N_c=8$)")
    trows = [r for r in jp["tdse_1d1d_pulse_shape_comparison"] if r["intensity_tag"] == "I090" and r["n_cycles"] == 8]
    for r in trows:
        ax.axvline(r["sfa_1p3_eV"], color=scols[r["shape"]], ls=":", lw=1.3)
    ax.set_xlim(30.0, 220.0)
    ax.set_ylim(1e-17, 2.0)
    ax.set_xlabel(r"Photon energy $\hbar\Omega$ (eV) [He $I=0.90$, $N_c=8$]")
    ax.set_ylabel("Normalized HHG spectral power")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left")
    ax.text(-0.14, 1.03, "(b)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (c) Weak-ellipticity caustic shift vs closed-form Eq. (74b) at He I=0.90
    ax = axes[1, 0]
    he09 = next(s for s in je["he_400nm_scans"] if s["case"] == "He_400nm_I090")
    fcols = {"1+1": "#1f4e79", "1+3": "#c0392b", "1+2": "#27ae60"}
    for fam in ("1+1", "1+3", "1+2"):
        fr = he09["families"][fam]
        eps = np.array([r["eps"] for r in fr["rows"]])
        d_num = np.array([r["delta_omega_c_re_eV"] for r in fr["rows"]])
        d_q = np.array([r["delta_omega_c_quad_pred_eV"] for r in fr["rows"]])
        ax.plot(eps, d_num, "o", ms=4.5, color=fcols[fam], label=f"{fam} exact 7D→3×3")
        ax.plot(eps, d_q, "-", lw=1.6, color=fcols[fam], alpha=0.8, label=rf"{fam} Eq. (74b) $\beta_\varepsilon \varepsilon^2$")
    ax.set_xlabel(r"Laser ellipticity $\varepsilon$ (He 400 nm, $I=0.90 \times 10^{15}\ \mathrm{W/cm^2}$)")
    ax.set_ylabel(r"Caustic shift $\mathrm{Re}[\Omega_c(\varepsilon) - \Omega_c(0)]$ (eV)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2, loc="lower left")
    ax.text(-0.14, 1.03, "(c)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    # (d) Weak-ellipticity caustic tunneling yield decay Y(eps)/Y(0)
    ax = axes[1, 1]
    for fam in ("1+1", "1+3", "1+2"):
        fr = he09["families"][fam]
        eps = np.array([r["eps"] for r in fr["rows"]])
        yrel = np.array([r["caustic_yield_ratio"] for r in fr["rows"]])
        ax.semilogy(eps, np.maximum(yrel, 1e-12), "o-", ms=4.0, lw=1.8, color=fcols[fam],
                    label=rf"{fam} ($\alpha_{{\mathrm{{DER}}}}={fr['alpha_DER_caustic_quad']:.1f}$, $\varepsilon_{{1/2}}={fr['eps_half_width']:.3f}$)")
    ax.set_ylim(1e-6, 1.5)
    ax.set_xlabel(r"Laser ellipticity $\varepsilon$ (He 400 nm, $I=0.90 \times 10^{15}\ \mathrm{W/cm^2}$)")
    ax.set_ylabel(r"Caustic tunneling weight $Y(\varepsilon)/Y(0)$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.text(-0.14, 1.03, "(d)", transform=ax.transAxes, fontsize=12, fontweight="bold")

    out = DIAG / "campaign_d_pulse_ellip.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    DIAG.mkdir(parents=True, exist_ok=True)
    est = estimate_array_bytes([((1000, 1000), np.float64)], safety_factor=4.0)
    with OOMGuard(label="make_phase1_diagnostics", estimated_bytes=est):
        outs = [
            plot_campaign_a(),
            plot_campaign_b(),
            plot_campaign_c(),
            plot_campaign_d(),
        ]
    rss = get_rss_report()
    print("Generated diagnostics:", [str(p) for p in outs])
    print(f"Peak Python RSS: {rss['self_peak_rss_mib']:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
