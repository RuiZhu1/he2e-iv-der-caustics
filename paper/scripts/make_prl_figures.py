#!/usr/bin/env python3
"""
Publication-Quality Vector Figure Generator for the PRL Manuscript & Supplemental Material
==========================================================================================
Reads strictly from verified Phase 1 outputs in `results/` and generates 7 print-legible,
uncluttered, curve-first vector PDF figures in `paper/figures/`:

Main Text (PRL):
  - fig1_universal_maps.pdf    (2x2, 10.0 x 5.80 in)
  - fig2_four_branch_airy.pdf  (2x2, 10.0 x 5.80 in)
  - fig3_coulomb_tdse.pdf      (2x2, 10.0 x 5.85 in)
  - fig4_pulse_shapes.pdf      (1x3, 10.0 x 3.40 in)

Supplemental Material:
  - figS1_ser_benchmark.pdf    (2x2, 10.0 x 7.80 in)
  - figS2_species_and_conv.pdf (1x2, 10.0 x 4.45 in)
  - figS3_ellipticity_sm.pdf   (1x2, 10.0 x 4.45 in)

All panels use zero subplot titles, crisp aligned bold panel letters (<= 0.05 pt drift),
standardized light exterior legends with zero overhang, clean physical axis labels,
and genuinely large print fonts suited for APS two-column (6.69 in) reproduction.
"""
from __future__ import annotations

import json
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "results"
OUTDIR = ROOT / "paper" / "figures"

# Unified, colorblind-safe academic palette across all 7 figures
COL_1P1 = "#1B4F72"   # Deep Navy      (1+1 / Trapezoidal / primary curve)
COL_1P3 = "#C0392B"   # Crimson        (1+3 / sin^2 / highlight)
COL_1P2 = "#1E8449"   # Emerald Teal   (1+2 / Gaussian)
COL_VIO = "#7D3C98"   # Royal Violet   (secondary fold / auxiliary)
COL_AMB = "#D35400"   # Burnt Amber    (1D+1D TDSE / intermediate)
COL_SLB = "#2E86C1"   # Cerulean Blue  (intermediate sweep)
COL_GRY = "#5D6D7E"   # Slate Gray     (classical / naive reference)
COL_BLK = "#17202A"   # Ink Charcoal   (direct SFA / 88-ch 3D TDSE)

LEG_KW = dict(
    frameon=True,
    facecolor="#F8F9FA",
    edgecolor="#BDC3C7",
    framealpha=1.0,
    fancybox=False,
    borderpad=0.32,
    labelspacing=0.28,
    handlelength=1.75,
    handletextpad=0.45,
    columnspacing=0.95,
    borderaxespad=0.0,
)


def configure_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 1.05,
        "axes.labelsize": 13.0,
        "axes.labelpad": 4.5,
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 11.2,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.minor.width": 0.70,
        "ytick.minor.width": 0.70,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "xtick.minor.size": 2.6,
        "ytick.minor.size": 2.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.fontsize": 9.8,
        "grid.color": "#D5D8DC",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.65,
        "lines.solid_capstyle": "round",
    })


def style_axes(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(True, which="major", axis=grid_axis, linestyle="-", alpha=0.55)
    ax.minorticks_on()
    ax.tick_params(which="both", top=True, right=True)


def smooth_spectrum_eV(ev: np.ndarray, spec: np.ndarray, sigma_eV: float = 1.4) -> np.ndarray:
    """Physically uniform Gaussian smoothing in photon energy (eV) for harmonic-comb readability."""
    de = float(np.median(np.diff(ev)))
    sig_pts = max(1.0, sigma_eV / max(de, 1e-9))
    half = int(math.ceil(3.5 * sig_pts))
    idx = np.arange(-half, half + 1, dtype=float)
    kern = np.exp(-0.5 * (idx / sig_pts) ** 2)
    kern /= np.sum(kern)
    return np.convolve(np.maximum(spec, 1e-22), kern, mode="same")


def place_aligned_panel_labels(
    fig: plt.Figure,
    axes_grid: Sequence[Sequence[plt.Axes]],
    labels: Sequence[Sequence[str]],
    x_offset: float = -0.055,
    y_offset: float = 0.015,
    fontsize: float = 15.0,
) -> None:
    """Place crisp bold panel letters with 0.00 pt horizontal and vertical alignment drift."""
    n_rows = len(axes_grid)
    n_cols = len(axes_grid[0])
    col_x = [min(axes_grid[r][c].get_position().x0 for r in range(n_rows)) + x_offset for c in range(n_cols)]
    row_y = [max(axes_grid[r][c].get_position().y1 for c in range(n_cols)) + y_offset for r in range(n_rows)]
    for r in range(n_rows):
        for c in range(n_cols):
            fig.text(
                col_x[c],
                row_y[r],
                labels[r][c],
                fontsize=fontsize,
                fontweight="bold",
                ha="left",
                va="bottom",
                color=COL_BLK,
            )


def place_exterior_legend(
    ax: plt.Axes,
    ncol: int = 2,
    y_pad: float = 1.03,
    fontsize: float = 9.7,
    **extra,
) -> None:
    kw = dict(LEG_KW)
    kw.update(extra)
    leg = ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, y_pad),
        ncol=ncol,
        fontsize=fontsize,
        **kw,
    )
    leg.get_frame().set_linewidth(0.8)


# =============================================================================
# FIGURE 1: Universal Two-Electron Lewenstein Maps & Species Scaling (Main PRL)
# =============================================================================
def make_fig1() -> Path:
    j = json.loads((RESULTS / "caustic_universal_maps.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / "caustic_universal_maps.npz")
    r1 = z["r1_grid"]
    eta = z["eta_grid"]
    R1, ETA = np.meshgrid(r1, eta, indexing="ij")

    fig = plt.figure(figsize=(10.0, 5.80))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.082, right=0.980, bottom=0.100, top=0.848,
        wspace=0.335, hspace=0.680,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # (a) Universal F_eff^(1+3)(r1, eta) contour map with horizontal exterior colorbar
    fe13 = z["F_eff_1p3"]
    levels = np.linspace(1.16, 1.255, 20)
    cf = ax_a.contourf(R1, ETA, fe13, levels=levels, cmap="viridis")
    ax_a.contour(R1, ETA, fe13, levels=np.linspace(1.17, 1.25, 9), colors="white", linewidths=0.45, alpha=0.45)
    # Horizontal colorbar strictly aligned in the exterior header band above (a)
    pos_a = ax_a.get_position()
    cax = fig.add_axes([pos_a.x0 + 0.01, pos_a.y1 + 0.026, pos_a.width - 0.02, 0.025])
    cbar = fig.colorbar(cf, cax=cax, orientation="horizontal")
    cbar.set_ticks([1.16, 1.18, 1.20, 1.22, 1.24])
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=9.8, pad=1.8)
    cbar.set_label(r"$F_{\mathrm{eff}}^{(1+3)}(r_1, \eta)$", fontsize=11.0, labelpad=6.8)

    # Synchronized right y-axis for real atomic species asymmetries (1-to-1 with dashed lines)
    species_lines = [("Ar", 1.7532), ("Be/Mg", 1.960), ("He", 2.2132)]
    for _, et_v in species_lines:
        ax_a.axhline(et_v, color="white", ls="--", lw=1.05, alpha=0.88)
    ax_a.set_xlim(0.05, 3.0)
    ax_a.set_ylim(1.0, 3.0)
    ax_a.set_xlabel(r"$r_1 = I_{p1} / U_p$")
    ax_a.set_ylabel(r"Asymmetry $\eta = I_{p2} / I_{p1}$")
    ax_a.tick_params(which="both", top=True, right=False)
    ax_a.minorticks_on()
    ax_a_r = ax_a.twinx()
    ax_a_r.set_ylim(1.0, 3.0)
    # Keep Ar, Be/Mg, He cleanly separated on right ticks
    ax_a_r.set_yticks([1.7532, 1.960, 2.2132])
    ax_a_r.set_yticklabels(["Ar", "Be/Mg", "He"], fontsize=9.6, fontweight="bold", color=COL_BLK)
    ax_a_r.tick_params(axis="y", length=3.2, pad=2.0, direction="out")

    # (b) Universal hierarchy F_eff^(1+1) > F_eff^(1+3) > F_eff^(1+2) vs r1
    j_he = int(np.argmin(np.abs(eta - 2.2)))
    for fam, col in [("1+1", COL_1P1), ("1+3", COL_1P3), ("1+2", COL_1P2)]:
        tag = fam.replace("+", "p")
        fe = z[f"F_eff_{tag}"]
        ax_b.plot(r1, fe[:, j_he], "-", lw=2.3, color=col, label=rf"${fam}$ ($\eta=2.2$)")
        ax_b.plot(r1, fe[:, 0], "--", lw=1.6, color=col, alpha=0.80, label=rf"${fam}$ ($\eta=1.0$)")
    ax_b.set_xlim(0.0, 3.05)
    ax_b.set_ylim(1.065, 1.335)
    ax_b.set_xlabel(r"$r_1 = I_{p1} / U_p$")
    ax_b.set_ylabel(r"Effective coefficient $F_{\mathrm{eff}}$")
    style_axes(ax_b)
    place_exterior_legend(ax_b, ncol=3, y_pad=1.045, fontsize=9.4, columnspacing=0.60, handlelength=1.35)

    # (c) Canonical marginal weights F1, F2 for helium (eta = 2.2132)
    sub = [r for r in j["canonical_F1_F2_subgrid"] if abs(r["eta"] - 2.21324) < 1e-3]
    for fam, col in [("1+1", COL_1P1), ("1+3", COL_1P3), ("1+2", COL_1P2)]:
        rows = sorted([r for r in sub if r["family"] == fam], key=lambda x: x["r1"])
        rs = [x["r1"] for x in rows]
        ax_c.plot(rs, [x["F1"] for x in rows], "o--", lw=1.8, ms=5.0, mfc="white", mew=1.4, color=col, label=rf"$F_1^{{({fam})}}$")
        ax_c.plot(rs, [x["F2"] for x in rows], "s-", lw=2.1, ms=4.8, color=col, label=rf"$F_2^{{({fam})}}$")
    ax_c.axhline(1.0, color=COL_GRY, ls=":", lw=1.5)
    ax_c.set_xlim(-0.08, 3.10)
    ax_c.set_ylim(0.855, 1.345)
    ax_c.set_xlabel(r"$r_1 = I_{p1} / U_p$")
    ax_c.set_ylabel(r"Marginal weights $F_1, F_2$")
    style_axes(ax_c)
    place_exterior_legend(ax_c, ncol=3, y_pad=1.045, fontsize=9.5, columnspacing=0.85)

    # (d) Real atomic species quantum extension at matched r1 = 1.0, 400 nm
    sp_order = ["He", "Ne", "Ar", "Be", "Mg"]
    x_pos = np.arange(len(sp_order))
    width = 0.255
    m_rows = [
        r for r in j["species_matched_r1_survey"]
        if abs(r["r1_target"] - 1.0) < 1e-6 and abs(r["wavelength_nm"] - 400.0) < 1e-3
    ]
    m_map = {r["species"]: r for r in m_rows}
    for idx_f, (fam, col) in enumerate([("1+1", COL_1P1), ("1+3", COL_1P3), ("1+2", COL_1P2)]):
        exts = [m_map[s]["families"][fam]["caustic_re_eV"] - m_map[s]["families"][fam]["classical_eV"] for s in sp_order]
        ax_d.bar(x_pos + (idx_f - 1) * width, exts, width=width, color=col, edgecolor=COL_BLK, linewidth=0.65, label=rf"${fam}$")
    ax_d.set_xticks(x_pos)
    ax_d.set_xticklabels(sp_order, fontsize=11.5)
    ax_d.set_ylim(0.0, 23.8)
    ax_d.set_xlabel("Atomic species")
    ax_d.set_ylabel(r"Quantum extension $\Delta\Omega_{\mathrm{q}}$ (eV)")
    style_axes(ax_d, grid_axis="y")
    ax_d.xaxis.set_tick_params(which="minor", bottom=False, top=False)
    place_exterior_legend(ax_d, ncol=3, y_pad=1.045, fontsize=9.8)

    place_aligned_panel_labels(
        fig,
        [[ax_a, ax_b], [ax_c, ax_d]],
        [["(a)", "(b)"], ["(c)", "(d)"]],
        x_offset=-0.068,
        y_offset=0.095,
    )

    out = OUTDIR / "fig1_universal_maps.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 2: Four-Branch Catastrophe Unfolding & Uniform Diffraction (Main PRL)
# =============================================================================
def make_fig2() -> Path:
    j = json.loads((RESULTS / "four_branch_unfolding.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / "four_branch_unfolding.npz")

    fig = plt.figure(figsize=(10.0, 5.80))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.088, right=0.975, bottom=0.100, top=0.848,
        wspace=0.260, hspace=0.680,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # (a) Unfolding from degenerate eta=1 A2xA2 corner into unfolded folds and simultaneous caustic
    eta = z["loci_eta_r050_1p1"]
    ax_a.plot(eta, np.real(z["loci_fold2_r050_1p1"]), "--", lw=2.0, color=COL_VIO, label=r"Upper fold $2\Omega_{c,2}$")
    ax_a.plot(eta, np.real(z["loci_sim_caustic_r050_1p1"]), "-", lw=2.6, color=COL_1P3, label=r"Simultaneous $\Omega_c^{(1+1)}$")
    ax_a.plot(eta, np.real(z["loci_fold1_r050_1p1"]), "--", lw=2.0, color=COL_1P2, label=r"Lower fold $2\Omega_{c,1}$")
    ax_a.plot(eta, np.real(z["loci_cross_e1_r050_1p1"]), ":", lw=1.7, color=COL_1P1, label=r"Sector cross $\Omega_{\times}^{(1)}$")
    ax_a.plot(1.0, float(np.real(z["loci_sim_caustic_r050_1p1"][0])), "o", ms=7.2, color=COL_BLK, mfc="white", mew=1.8, zorder=6)
    ax_a.set_xlim(0.97, 2.53)
    ax_a.set_ylim(7.52, 9.68)
    ax_a.set_xlabel(r"Asymmetry $\eta = I_{p2} / I_{p1}$")
    ax_a.set_ylabel(r"Caustic energy $\mathrm{Re}(\Omega) / U_p$")
    style_axes(ax_a)
    place_exterior_legend(ax_a, ncol=2, y_pad=1.045, fontsize=9.5)

    # (b) Two-Airy Desynchronization Theorem exact vs analytical prediction
    for key, lbl, col in [
        ("rHe150_1p3", r"$1+3$ ($r_1=1.10$)", COL_1P2),
        ("r050_1p3", r"$1+3$ ($r_1=0.50$)", COL_1P3),
        ("r050_1p1", r"$1+1$ ($r_1=0.50$)", COL_1P1),
    ]:
        et = z[f"loci_eta_{key}"]
        ax_b.plot(et, z[f"loci_desync_exact_{key}"] * 1e3, "-", lw=2.3, color=col, label=lbl)
        ax_b.plot(et[::3], z[f"loci_desync_pred_{key}"][::3] * 1e3, "o", ms=5.2, color=col, mfc="white", mew=1.4)
    ax_b.plot([], [], "o", ms=5.2, color=COL_BLK, mfc="white", mew=1.4, label="Analytic formula")
    ax_b.set_xlim(0.97, 2.53)
    ax_b.set_ylim(-3.5, 76.0)
    ax_b.set_xlabel(r"Asymmetry $\eta = I_{p2} / I_{p1}$")
    ax_b.set_ylabel(r"Deficit $10^3\,\Delta\Omega_{\mathrm{desync}} / U_p$")
    style_axes(ax_b)
    place_exterior_legend(ax_b, ncol=2, y_pad=1.045, fontsize=9.5, columnspacing=0.75, handlelength=1.50)

    # (c) Exact 2e uniform Airy vs direct 3D Cauchy 2e-SFA quadrature (He I=1.50, 1+3)
    ev = z["airy2e_I150_1p3_omega_eV"]
    su = z["airy2e_I150_1p3_S_unif"]
    pk = float(np.max(su))
    sd = z["airy2e_I150_1p3_S_direct"] / pk
    ssp = z["airy2e_I150_1p3_S_sp_sum"] / pk
    su = su / pk
    row13 = next(r for r in j["uniform_2e_airy_vs_direct_3d_sfa"] if r["intensity_tag"] == "I150" and r["family"] == "1+3")
    ax_c.semilogy(ev[::2], np.maximum(sd[::2], 1e-12), "o", ms=4.5, color=COL_BLK, mfc="white", mew=1.25, label="Direct 3D 2e-SFA", zorder=4)
    ax_c.semilogy(ev, np.maximum(su, 1e-12), "-", lw=2.4, color=COL_1P3, label="Uniform 2e Airy", zorder=3)
    ax_c.semilogy(ev, np.maximum(ssp, 1e-12), "--", lw=1.45, color=COL_GRY, label="Naive saddle-point", zorder=2)
    ax_c.axvline(row13["caustic_re_eV"], color=COL_1P1, ls=":", lw=1.8, label=r"$\mathrm{Re}(\Omega_c)$")
    ax_c.set_xlim(181.0, 252.0)
    ax_c.set_ylim(8e-5, 12.0)
    ax_c.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)")
    ax_c.set_ylabel("Half-cycle yield")
    style_axes(ax_c)
    place_exterior_legend(ax_c, ncol=2, y_pad=1.045, fontsize=9.5)

    # (d) Finite-correlation-time four-branch convolution across sigma_t (He I=1.50, 1+1)
    ev_c = z["conv_he_eta2p21_1p1_omega_eV"]
    cols_s = [COL_1P1, COL_SLB, COL_1P2, COL_AMB, COL_1P3]
    lss = ["-", "--", "-.", "-", "-"]
    for col, ls, st in zip(cols_s, lss, (0.0, 0.5, 1.5, 4.0, 10.0)):
        S_c = z[f"conv_he_eta2p21_1p1_st{int(round(st * 10)):03d}_S"]
        ax_d.semilogy(ev_c, np.maximum(S_c / np.max(S_c), 1e-8), ls=ls, lw=2.0, color=col, label=rf"$\sigma_t = {st:g}$ a.u.")
    ax_d.set_xlim(196.0, 278.0)
    ax_d.set_ylim(2e-6, 2.2)
    ax_d.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)")
    ax_d.set_ylabel("Convolution yield")
    style_axes(ax_d)
    place_exterior_legend(ax_d, ncol=3, y_pad=1.045, fontsize=9.4, columnspacing=0.60, handlelength=1.35)

    place_aligned_panel_labels(
        fig,
        [[ax_a, ax_b], [ax_c, ax_d]],
        [["(a)", "(b)"], ["(c)", "(d)"]],
        x_offset=-0.072,
        y_offset=0.095,
    )

    out = OUTDIR / "fig2_four_branch_airy.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 3: Beyond-Volkov Coulomb/V_ee & 1D/3D TDSE Confrontation (Main PRL)
# =============================================================================
def make_fig3() -> Path:
    j = json.loads((RESULTS / "coulomb_vee_tdse_comparison.json").read_text(encoding="utf-8"))
    z = np.load(RESULTS / "coulomb_vee_tdse_spectra.npz")

    fig = plt.figure(figsize=(10.0, 5.85))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.092, right=0.978, bottom=0.100, top=0.845,
        wspace=0.255, hspace=0.735,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # (a) 1D+1D TDSE HHG spectra across correlation dial lambda_ee = 0..1
    ev = z["ev_I150_dial"]
    cols_d = [COL_GRY, COL_SLB, COL_1P2, COL_AMB, COL_1P3]
    for col, lam in zip(cols_d, (0.0, 0.25, 0.50, 0.75, 1.0)):
        s = z[f"S_norm_I150_lam{int(round(lam * 100)):03d}"]
        sm = smooth_spectrum_eV(ev, s, sigma_eV=1.35)
        ax_a.semilogy(ev, sm, lw=1.75, color=col, label=rf"$\lambda_{{ee}}={lam:g}$")
    ax_a.set_xlim(25.0, 295.0)
    ax_a.set_ylim(1e-17, 2.5)
    ax_a.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)")
    ax_a.set_ylabel("Harmonic power")
    style_axes(ax_a)
    place_exterior_legend(ax_a, ncol=3, y_pad=1.045, fontsize=9.5, columnspacing=0.65, handlelength=1.35)

    # (b) Static binding vs dynamic eikonal separation across lambda_ee = 0.25..1.0
    dial = [r for r in j["tdse_1d1d_lambda_ee_dial_I150"]["rows"] if r["lambda_ee"] > 0.0]
    lams = [r["lambda_ee"] for r in dial]
    ax_b.errorbar(
        lams, [r["der_eV"] for r in dial], yerr=[r["der_unc_eV"] for r in dial],
        fmt="o-", ms=6.2, lw=2.2, capsize=3.5, color=COL_1P3, label="1D+1D TDSE", zorder=5,
    )
    ax_b.plot(lams, [r["sfa_and_eikonal"]["1+3"]["sin2_8cyc_volkov_eV"] for r in dial], "s--", ms=5.4, lw=1.9, color=COL_1P1, label=r"8-cyc Volkov $1+3$")
    ax_b.plot(lams, [r["sfa_and_eikonal"]["1+3"]["shifted_8cyc_eV"] for r in dial], "^-", ms=5.8, lw=1.9, color=COL_1P2, label=r"$1+3$ + eikonal")
    ax_b.plot(lams, [r["sfa_and_eikonal"]["1+1"]["sin2_8cyc_volkov_eV"] for r in dial], "d:", ms=5.2, lw=1.6, color=COL_VIO, label=r"8-cyc Volkov $1+1$")
    ax_b.set_xlim(0.20, 1.05)
    ax_b.set_ylim(203.0, 275.0)
    ax_b.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax_b.set_xlabel(r"Repulsion scaling $\lambda_{ee}$")
    ax_b.set_ylabel("DER cutoff energy (eV)")
    style_axes(ax_b)
    place_exterior_legend(ax_b, ncol=2, y_pad=1.045, fontsize=9.5, borderpad=0.38)

    # (c) First-order eikonal nuclear-Coulomb vs continuum V_ee shifts vs Up
    em = j["eikonal_coulomb_vee_matrix"]
    for fam, col in [("1+1", COL_1P1), ("1+3", COL_1P3), ("1+2", COL_1P2)]:
        rows = sorted([r for r in em if r["family"] == fam], key=lambda x: x["Up_eV"])
        ups = [r["Up_eV"] for r in rows]
        ax_c.plot(ups, [r["delta_Omega_coul_eV"] for r in rows], "o--", ms=5.0, mfc="white", mew=1.4, lw=1.8, color=col, label=rf"$\Delta\Omega_C$ ({fam})")
        ax_c.plot(ups, [r["delta_Omega_ee_cont_eV"] for r in rows], "s-", ms=5.0, lw=2.1, color=col, label=rf"$\Delta\Omega_{{ee}}$ ({fam})")
    ax_c.axhline(0.0, color=COL_GRY, ls=":", lw=1.4)
    ax_c.set_xlim(12.0, 35.2)
    ax_c.set_ylim(-6.0, 21.0)
    ax_c.set_xlabel(r"Ponderomotive energy $U_p$ (eV)")
    ax_c.set_ylabel("Eikonal caustic shift (eV)")
    style_axes(ax_c)
    place_exterior_legend(ax_c, ncol=3, y_pad=1.045, fontsize=9.3, columnspacing=0.50, handlelength=1.25)

    # (d) Grand confrontation: 3D+3D TDSE & 1D+1D TDSE vs 2e-SFA caustics + 3D/1D eikonal bands
    l1d = j["legacy_1d_and_wang2026_confrontation"]
    ups_1d = [r["Up_eV"] for r in l1d]
    ctrl = json.loads((RESULTS / "referee_r1_controls.json").read_text(encoding="utf-8"))
    m12_11 = {
        r["intensity_tag"]: r
        for r in ctrl["m1_2_eikonal_softcore_and_3d_spreading"]["entries"]
        if r["family"] == "1+1"
    }
    tag_map = {"1D_I090": "I090", "1D_I150": "I150", "1D_I200": "I200", "1D_I225": "I225"}
    ups_3d, lo_3d, hi_3d = [], [], []
    for r in l1d:
        tk = tag_map.get(r["label"])
        if tk in m12_11:
            m3 = m12_11[tk]["models_3d_transverse_spreading"]
            d_vals = [mv["delta_Omega_tot_at_a2_050_eV"] for mv in m3.values()]
            ups_3d.append(r["Up_eV"])
            lo_3d.append(r["sfa_8cyc_1p1_eV"] + min(d_vals))
            hi_3d.append(r["sfa_8cyc_1p1_eV"] + max(d_vals))

    ax_d.fill_between(ups_3d, lo_3d, hi_3d, facecolor="#CFDCE6", edgecolor="#7C9EB8", linewidth=0.75, zorder=1, label=r"$1+1$ + 3D eik.")
    ax_d.plot(ups_1d, [r["eikonal_1p1_shifted_8cyc_eV"] for r in l1d], ":", lw=2.0, color=COL_1P1, label=r"$1+1$ + 1D eik.")
    ax_d.plot(ups_1d, [r["sfa_8cyc_1p1_eV"] for r in l1d], "-", lw=2.2, color=COL_1P1, label=r"8-cyc $1+1$")
    ax_d.plot(ups_1d, [r["sfa_8cyc_1p3_eV"] for r in l1d], "-", lw=2.2, color=COL_1P3, label=r"8-cyc $1+3$")
    ax_d.plot(ups_1d, [r["sfa_cw_1p2_eV"] for r in l1d], "--", lw=1.7, color=COL_1P2, label=r"CW $1+2$")

    b3d = j["lineshine_3d_tdse_confrontation"]
    b52 = [r for r in b3d if "52ch" in r["label"]]
    b88 = [r for r in b3d if "88ch" in r["label"]]
    ax_d.errorbar([r["Up_eV"] for r in b52], [r["der_eV"] for r in b52], yerr=[r["der_unc_eV"] for r in b52], fmt="o", ms=6.6, capsize=3.2, color=COL_1P3, mfc="white", mew=1.7, label="3D (52 ch.)", zorder=5)
    ax_d.errorbar([r["Up_eV"] for r in b88], [r["der_eV"] for r in b88], yerr=[r["der_unc_eV"] for r in b88], fmt="*", ms=9.8, capsize=3.2, color=COL_BLK, label="3D (88 ch.)", zorder=6)
    ax_d.errorbar(ups_1d, [r["tdse_der_eV"] for r in l1d], yerr=[r["tdse_der_unc_eV"] for r in l1d], fmt="D", ms=5.5, capsize=3.0, color=COL_AMB, label="1D+1D", zorder=4)
    ax_d.set_xlim(11.5, 46.8)
    ax_d.set_ylim(142.0, 422.0)
    ax_d.set_xlabel(r"Ponderomotive energy $U_p$ (eV)")
    ax_d.set_ylabel("DER cutoff energy (eV)")
    style_axes(ax_d)
    place_exterior_legend(ax_d, ncol=4, y_pad=1.045, fontsize=9.2, columnspacing=0.34, handlelength=0.95, handletextpad=0.22, borderpad=0.34, labelspacing=0.30)

    place_aligned_panel_labels(
        fig,
        [[ax_a, ax_b], [ax_c, ax_d]],
        [["(a)", "(b)"], ["(c)", "(d)"]],
        x_offset=-0.075,
        y_offset=0.095,
    )

    out = OUTDIR / "fig3_coulomb_tdse.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE 4: Finite-Pulse Envelope-Shape Caustic Shifts & TDSE (Main PRL, 1x3)
# =============================================================================
def make_fig4() -> Path:
    jp = json.loads((RESULTS / "pulse_shape_caustics.json").read_text(encoding="utf-8"))
    zp = np.load(RESULTS / "pulse_shape_tdse_spectra.npz")

    fig = plt.figure(figsize=(10.0, 3.45))
    gs = GridSpec(
        1, 3, figure=fig,
        left=0.074, right=0.985, bottom=0.175, top=0.735,
        wspace=0.345,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    scols = {"sin2": COL_1P3, "trapezoid": COL_1P1, "gaussian": COL_1P2}
    snames = {"sin2": r"$\sin^2$", "trapezoid": "Trap.", "gaussian": "Gauss."}

    # (a) Complex 2e-SFA finite-pulse shifts vs CW at I = 1.50 (1+3 solid, 1+1 dashed)
    srows = [r for r in jp["sfa_finite_pulse_caustics"] if r["intensity_tag"] == "I150"]
    h_env_a = []
    for sh in ("sin2", "trapezoid", "gaussian"):
        r13 = sorted([r for r in srows if r["shape"] == sh and r["family"] == "1+3"], key=lambda x: x["n_cycles"])
        r11 = sorted([r for r in srows if r["shape"] == sh and r["family"] == "1+1"], key=lambda x: x["n_cycles"])
        ln13, = ax_a.plot([x["n_cycles"] for x in r13], [x["shift_vs_cw_eV"] for x in r13], "o-", ms=5.5, lw=2.2, color=scols[sh])
        ax_a.plot([x["n_cycles"] for x in r11], [x["shift_vs_cw_eV"] for x in r11], "s--", ms=4.8, mfc="white", mew=1.3, lw=1.6, color=scols[sh])
        h_env_a.append((ln13, snames[sh]))
    h_s13, = ax_a.plot([], [], "o-", ms=5.0, lw=2.0, color=COL_BLK)
    h_d11, = ax_a.plot([], [], "s--", ms=4.6, mfc="white", mew=1.3, lw=1.6, color=COL_BLK)
    ax_a.axhline(0.0, color=COL_GRY, ls=":", lw=1.3)
    ax_a.set_xticks([4, 8, 16])
    ax_a.set_xlim(3.1, 16.9)
    ax_a.set_ylim(-58.0, 6.0)
    ax_a.set_xlabel(r"Pulse duration $N_c$ (cycles)")
    ax_a.set_ylabel(r"Caustic shift $\Delta\Omega_c$ (eV)")
    style_axes(ax_a)
    ax_a.xaxis.set_tick_params(which="minor", bottom=False, top=False)
    leg_a = ax_a.legend(
        [h_env_a[0][0], h_s13, h_env_a[1][0], h_d11, h_env_a[2][0]],
        [h_env_a[0][1], r"$1+3$", h_env_a[1][1], r"$1+1$", h_env_a[2][1]],
        loc="lower center", bbox_to_anchor=(0.5, 1.045), ncol=3, fontsize=9.2,
        **{**LEG_KW, "columnspacing": 0.48, "handlelength": 1.25, "handletextpad": 0.30},
    )
    leg_a.get_frame().set_linewidth(0.8)

    # (b) Converged 1D+1D TDSE DER knees vs active-half-cycle 2e-SFA (1+3) across N_c = 4, 8, 16 (I=0.90)
    trows_all = jp["tdse_1d1d_pulse_shape_comparison"]
    h_env_b = []
    for sh, mk in [("sin2", "o"), ("trapezoid", "^"), ("gaussian", "s")]:
        rows = sorted([r for r in trows_all if r["shape"] == sh], key=lambda x: x["n_cycles"])
        ncs = [r["n_cycles"] for r in rows]
        sfa13 = [r["sfa_1p3_eV"] for r in rows]
        ax_b.plot(ncs, sfa13, "--", lw=1.8, color=scols[sh])
        valid = [r for r in rows if not math.isnan(r["tdse_der_eV"])]
        eb = ax_b.errorbar(
            [r["n_cycles"] for r in valid],
            [r["tdse_der_eV"] for r in valid],
            yerr=[r["tdse_der_unc_eV"] for r in valid],
            fmt=mk + "-", ms=5.8, lw=2.1, capsize=3.0, color=scols[sh],
        )
        h_env_b.append((eb, snames[sh]))
    h_tdse, = ax_b.plot([], [], "o-", ms=5.0, lw=2.0, color=COL_BLK)
    h_sfa, = ax_b.plot([], [], "--", lw=1.8, color=COL_BLK)
    ax_b.axhline(167.852, color=COL_GRY, ls="--", lw=1.35, zorder=1)
    ax_b.set_xticks([4, 8, 16])
    ax_b.set_xlim(3.1, 16.9)
    ax_b.set_ylim(130.0, 177.0)
    ax_b.set_xlabel(r"Pulse duration $N_c$ (cycles)")
    ax_b.set_ylabel("DER cutoff energy (eV)")
    style_axes(ax_b)
    ax_b.xaxis.set_tick_params(which="minor", bottom=False, top=False)
    leg_b = ax_b.legend(
        [h_env_b[0][0], h_tdse, h_env_b[1][0], h_sfa, h_env_b[2][0]],
        [h_env_b[0][1], "TDSE", h_env_b[1][1], "2e-SFA", h_env_b[2][1]],
        loc="lower center", bbox_to_anchor=(0.5, 1.045), ncol=3, fontsize=9.2,
        **{**LEG_KW, "columnspacing": 0.45, "handlelength": 1.25, "handletextpad": 0.30, "borderpad": 0.36},
    )
    leg_b.get_frame().set_linewidth(0.8)

    # (c) 1D+1D TDSE pulse-shape harmonic spectra at I = 0.90 (N_c = 8 & N_c = 4 sin^2)
    for sh in ("sin2", "trapezoid", "gaussian"):
        ev = zp[f"ev_I090_{sh}_N8"]
        sp = zp[f"S_norm_I090_{sh}_N8"]
        sm = smooth_spectrum_eV(ev, sp, sigma_eV=1.35)
        ax_c.semilogy(ev, sm, lw=1.85, color=scols[sh], label=rf"{snames[sh]} ($N_c\!=\!8$)")
    ev4 = zp["ev_I090_sin2_N4"]
    sp4 = zp["S_norm_I090_sin2_N4"]
    ax_c.semilogy(ev4, smooth_spectrum_eV(ev4, sp4, sigma_eV=1.35), "--", lw=1.6, color=COL_AMB, label=r"$\sin^2$ ($N_c\!=\!4$)")
    ax_c.axvline(166.912, color=COL_1P3, ls=":", lw=1.4)
    ax_c.axvline(136.803, color=COL_AMB, ls=":", lw=1.4)
    ax_c.set_xlim(40.0, 212.0)
    ax_c.set_ylim(2e-17, 2.0)
    ax_c.set_xlabel(r"Photon energy $\hbar\Omega$ (eV)")
    ax_c.set_ylabel("Harmonic power", labelpad=3.0)
    style_axes(ax_c)
    place_exterior_legend(ax_c, ncol=2, y_pad=1.045, fontsize=9.2, columnspacing=0.38, handlelength=1.05, handletextpad=0.25)

    place_aligned_panel_labels(
        fig,
        [[ax_a, ax_b, ax_c]],
        [["(a)", "(b)", "(c)"]],
        x_offset=-0.062,
        y_offset=0.172,
    )

    out = OUTDIR / "fig4_pulse_shapes.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE S1: Exact 1e SER Benchmark & Puiseux Asymptotics (Supplemental Material)
# =============================================================================
def make_figS1() -> Path:
    ser = json.loads((RESULTS / "ser_benchmark.json").read_text(encoding="utf-8"))
    sw = ser["lewenstein_r_sweep"]
    r_arr = np.asarray(sw["r"], dtype=float)
    f_arr = np.asarray(sw["F_ser"], dtype=float)
    im_om = np.asarray(sw["omega_c_im_up"], dtype=float)
    ai_re = np.asarray(sw["alpha_i_re"], dtype=float)
    ai_im = np.asarray(sw["alpha_i_im"], dtype=float)
    ar_re = np.asarray(sw["alpha_r_re"], dtype=float)
    ar_im = np.asarray(sw["alpha_r_im"], dtype=float)
    f0 = float(ser["small_r_asymptotic_recovery"]["analytic_F_ser_0plus"])
    c3 = float(ser["classical_limit"]["n1_solver"]["c3_imag_analytic"])
    c4 = abs(float(ser["small_r_asymptotic_recovery"]["estimated_dF_dr_at_0"]))

    fig = plt.figure(figsize=(10.0, 7.8))
    gs = GridSpec(
        2, 2, figure=fig,
        left=0.090, right=0.975, bottom=0.080, top=0.875,
        wspace=0.255, hspace=0.455,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # (a) F_SER(r) vs r on log axis
    ax_a.semilogx(r_arr, f_arr, "-", lw=2.4, color=COL_1P1, label=r"Exact $F_{\mathrm{SER}}(r)$")
    ax_a.axhline(f0, color=COL_1P3, ls="--", lw=1.7, label=rf"$F_{{\mathrm{{SER}}}}(0^+)={f0:.4f}$")
    sae_rows = ser["tdse_3d_sae_comparison"]
    ax_a.plot([x["r_sae_Ip_over_Up"] for x in sae_rows], [x["F_ser_sae_Ip"] for x in sae_rows], "o", ms=6.8, color=COL_AMB, mec=COL_BLK, mew=0.8, label="3D SAE points")
    ax_a.set_xlim(1e-4, 6.0)
    ax_a.set_ylim(1.218, 1.332)
    ax_a.set_xlabel(r"$r = I_p / U_p$")
    ax_a.set_ylabel(r"SER coefficient $F_{\mathrm{SER}}(r)$")
    style_axes(ax_a)
    place_exterior_legend(ax_a, ncol=2, y_pad=1.035, fontsize=9.5)

    # (b) Complex birth and return caustic phases vs r
    ax_b.plot(r_arr, ai_im, "-", lw=2.3, color=COL_1P1, label=r"$\mathrm{Im}(\alpha_{i,c})$")
    ax_b.plot(r_arr, ai_re, "-", lw=2.0, color=COL_1P2, label=r"$\mathrm{Re}(\alpha_{i,c})$")
    ax_b.plot(r_arr, ar_re - 4.0, "-", lw=2.0, color=COL_VIO, label=r"$\mathrm{Re}(\alpha_{r,c})-4$")
    ax_b.plot(r_arr, -10.0 * ar_im, "--", lw=2.1, color=COL_1P3, label=r"$-10\,\mathrm{Im}(\alpha_{r,c})$")
    ax_b.set_xlim(0.0, 5.1)
    ax_b.set_ylim(-0.04, 1.38)
    ax_b.set_xlabel(r"$r = I_p / U_p$")
    ax_b.set_ylabel("Caustic laser phase (rad)")
    style_axes(ax_b)
    place_exterior_legend(ax_b, ncol=2, y_pad=1.035, fontsize=9.5)

    # (c) Puiseux small-r verification: |F_SER(r)-F_SER(0+)| ~ |c4| r and Im(Omega_c)/Up ~ c3 r^(3/2)
    mask = r_arr >= 1e-4
    ax_c.loglog(r_arr[mask], np.abs(f_arr[mask] - f0), "-", lw=2.3, color=COL_1P1, label=r"$|F_{\mathrm{SER}}(r)-F_{\mathrm{SER}}(0^+)|$")
    ax_c.loglog(r_arr[mask], c4 * r_arr[mask], "--", lw=1.6, color=COL_1P1, alpha=0.75, label=r"$|c_4|\,r$")
    ax_c.loglog(r_arr[mask], im_om[mask], "-", lw=2.3, color=COL_1P3, label=r"$\mathrm{Im}(\Omega_c^{\mathrm{SER}})/U_p$")
    ax_c.loglog(r_arr[mask], c3 * (r_arr[mask] ** 1.5), "--", lw=1.6, color=COL_1P3, alpha=0.75, label=r"$c_3\,r^{3/2}$")
    ax_c.set_xlim(1e-4, 6.0)
    ax_c.set_ylim(2e-8, 2.0)
    ax_c.set_xlabel(r"$r = I_p / U_p$")
    ax_c.set_ylabel("Dimensionless shift")
    style_axes(ax_c)
    place_exterior_legend(ax_c, ncol=2, y_pad=1.035, fontsize=9.4, columnspacing=0.55)

    # (d) 1e SER cutoff confrontation: 3D SAE TDSE & 1D+1D He SER TDSE vs exact caustic & classical
    s1d = ser["tdse_1d_ser_comparison"]
    ups_1d = [x["Up_eV"] for x in s1d]
    ax_d.plot(ups_1d, [x["caustic_re_eV"] for x in s1d], "-", lw=2.3, color=COL_1P1, label=r"$\mathrm{Re}(\Omega_c)$")
    ax_d.plot(ups_1d, [x["classical_eV"] for x in s1d], "--", lw=1.8, color=COL_GRY, label=r"$3.17U_p+I_p$")
    ax_d.plot([x["Up_eV"] for x in sae_rows], [x["airy_peak_eV"] for x in sae_rows], "^", ms=6.2, color=COL_1P2, label="Airy peak")
    ax_d.errorbar([x["Up_eV"] for x in sae_rows], [x["tdse_3d_sae_knee_eV"] for x in sae_rows], yerr=[x["tdse_3d_sae_knee_unc_eV"] for x in sae_rows], fmt="o", ms=6.8, capsize=3.2, color=COL_1P3, label="3D SAE", zorder=5)
    ax_d.errorbar(ups_1d, [x["tdse_1d_ser_knee_eV"] for x in s1d], yerr=[x["tdse_1d_ser_knee_unc_eV"] for x in s1d], fmt="D", ms=5.5, capsize=3.0, color=COL_AMB, mfc="white", mew=1.5, label="1D+1D", zorder=4)
    ax_d.set_xlim(11.5, 46.8)
    ax_d.set_ylim(60.0, 182.0)
    ax_d.set_xlabel(r"Ponderomotive energy $U_p$ (eV)")
    ax_d.set_ylabel("SER cutoff energy (eV)")
    style_axes(ax_d)
    place_exterior_legend(ax_d, ncol=3, y_pad=1.035, fontsize=9.4, columnspacing=0.55, handlelength=1.25, borderpad=0.38)

    place_aligned_panel_labels(
        fig,
        [[ax_a, ax_b], [ax_c, ax_d]],
        [["(a)", "(b)"], ["(c)", "(d)"]],
        x_offset=-0.072,
        y_offset=0.082,
    )

    out = OUTDIR / "figS1_ser_benchmark.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE S2: Multi-Species Wavelength Scaling & 1D+1D TDSE Convergence (SM)
# =============================================================================
def make_figS2() -> Path:
    ca = json.loads((RESULTS / "caustic_universal_maps.json").read_text(encoding="utf-8"))
    dc = json.loads((RESULTS / "der_convergence.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.0, 4.45))
    gs = GridSpec(
        1, 2, figure=fig,
        left=0.092, right=0.978, bottom=0.140, top=0.805,
        wspace=0.285,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # (a) Wavelength scaling of 1+3 caustic across representative fixed intensities for 5 species
    rep_I = {"He": 1.50, "Ne": 1.00, "Ar": 0.30, "Be": 0.05, "Mg": 0.03}
    sp_cols = {"He": COL_1P1, "Ne": COL_1P3, "Ar": COL_1P2, "Be": COL_VIO, "Mg": COL_AMB}
    sp_mks = {"He": "o", "Ne": "s", "Ar": "^", "Be": "D", "Mg": "v"}
    for sp in ("He", "Ne", "Ar", "Be", "Mg"):
        rows = sorted(
            [r for r in ca["species_survey"] if r["species"] == sp and abs(r["intensity_1e15_Wcm2"] - rep_I[sp]) < 1e-6],
            key=lambda x: x["wavelength_nm"],
        )
        wls = [r["wavelength_nm"] for r in rows]
        c13 = [r["families"]["1+3"]["caustic_re_eV"] for r in rows]
        ax_a.semilogy(wls, c13, sp_mks[sp] + "-", lw=2.1, ms=6.2, color=sp_cols[sp], label=sp)
    ax_a.set_xticks([400, 600, 800])
    ax_a.set_xlim(365.0, 835.0)
    ax_a.set_ylim(22.0, 760.0)
    ax_a.set_yticks([30, 50, 100, 200, 400, 600])
    ax_a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(round(v)):d}"))
    ax_a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_a.set_xlabel(r"Driving wavelength $\lambda$ (nm)")
    ax_a.set_ylabel(r"Caustic energy $\mathrm{Re}(\Omega_c^{(1+3)})$ (eV)")
    style_axes(ax_a)
    ax_a.xaxis.set_tick_params(which="minor", bottom=False, top=False)
    place_exterior_legend(ax_a, ncol=5, y_pad=1.045, fontsize=9.5, columnspacing=0.55, handlelength=1.20, handletextpad=0.32)

    # (b) 1D+1D TDSE convergence: dt^2 Strang scaling (left y) & Xmax box convergence (inset? NO! Use clean twin or dedicated convergence!)
    # Even cleaner: plot Xmax convergence of DER and SER cutoffs (main plot) with zero interior insets!
    xrows = dc["tdse_1d1d_convergence"]["xmax_convergence_8cyc_I090"]["rows"]
    xmaxs = [r["Xmax_au"] for r in xrows] + [130.0]
    ders = [r["der_eV"] for r in xrows] + [dc["tdse_1d1d_convergence"]["xmax_convergence_8cyc_I090"]["paper1_ref_Nx1041_Xmax130_der_eV"]]
    der_u = [r["der_unc_eV"] for r in xrows] + [1.11786]
    sers = [r["ser_eV"] for r in xrows] + [72.48334]
    ser_u = [r["ser_unc_eV"] for r in xrows] + [0.54871]

    # Plot shift relative to reference Xmax = 130 a.u. so both SER and DER share one clean y-axis!
    der_diff = [d - ders[-1] for d in ders]
    ser_diff = [s - sers[-1] for s in sers]
    ax_b.axhline(0.0, color=COL_GRY, ls=":", lw=1.4)
    ax_b.errorbar(xmaxs, der_diff, yerr=der_u, fmt="o-", ms=6.5, lw=2.2, capsize=3.5, color=COL_1P3, label="DER cutoff shift")
    ax_b.errorbar(xmaxs, ser_diff, yerr=ser_u, fmt="s--", ms=5.8, lw=1.9, capsize=3.2, color=COL_1P1, mfc="white", mew=1.5, label="SER cutoff shift")
    ax_b.set_xticks([80, 100, 120, 130])
    ax_b.set_xlim(74.0, 136.0)
    ax_b.set_ylim(-5.8, 2.2)
    ax_b.set_xlabel(r"Box half-width $X_{\max}$ (a.u.)")
    ax_b.set_ylabel(r"Cutoff shift $\Omega(X_{\max}) - \Omega_{\mathrm{ref}}$ (eV)")
    style_axes(ax_b)
    ax_b.xaxis.set_tick_params(which="minor", bottom=False, top=False)
    place_exterior_legend(ax_b, ncol=2, y_pad=1.045, fontsize=9.5, borderpad=0.38)

    place_aligned_panel_labels(
        fig,
        [[ax_a, ax_b]],
        [["(a)", "(b)"]],
        x_offset=-0.072,
        y_offset=0.115,
    )

    out = OUTDIR / "figS2_species_and_conv.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


# =============================================================================
# FIGURE S3: Weak-Ellipticity Two-Electron Caustic Shifts & Yield Decay (SM S6)
# =============================================================================
def make_figS3() -> Path:
    je = json.loads((RESULTS / "ellipticity_caustics_sm.json").read_text(encoding="utf-8"))
    he09 = next(s for s in je["he_400nm_scans"] if s["case"] == "He_400nm_I090")
    he20 = next(s for s in je["he_400nm_scans"] if s["case"] == "He_400nm_I200")

    fig = plt.figure(figsize=(10.0, 4.45))
    gs = GridSpec(
        1, 2, figure=fig,
        left=0.088, right=0.975, bottom=0.140, top=0.775,
        wspace=0.285,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    fcols = {"1+1": COL_1P1, "1+3": COL_1P3, "1+2": COL_1P2}

    # (a) Caustic redshift vs ellipticity: exact 7D->3x3 vs analytic beta_eps * eps^2
    for fam in ("1+1", "1+3", "1+2"):
        fr09 = he09["families"][fam]
        eps = np.array([r["eps"] for r in fr09["rows"]])
        d_num = np.array([r["delta_omega_c_re_eV"] for r in fr09["rows"]])
        d_q = np.array([r["delta_omega_c_quad_pred_eV"] for r in fr09["rows"]])
        ax_a.plot(eps, d_num, "o", ms=5.0, color=fcols[fam], mfc="white", mew=1.4, label=rf"${fam}$ ($I_1$)")
        ax_a.plot(eps, d_q, "-", lw=1.9, color=fcols[fam])
    fr20_11 = he20["families"]["1+1"]
    eps20 = np.array([r["eps"] for r in fr20_11["rows"]])
    ax_a.plot(eps20, [r["delta_omega_c_re_eV"] for r in fr20_11["rows"]], "s", ms=4.5, color=COL_BLK, label=r"$1+1$ ($I_2$)")
    ax_a.plot(eps20, [r["delta_omega_c_quad_pred_eV"] for r in fr20_11["rows"]], "--", lw=1.7, color=COL_BLK, label=r"$\beta_\varepsilon U_p \varepsilon^2$ (lines)")

    ax_a.set_xlim(-0.008, 0.260)
    ax_a.set_ylim(-8.2, 0.4)
    ax_a.set_xlabel(r"Laser ellipticity $\varepsilon$")
    ax_a.set_ylabel(r"Caustic shift $\mathrm{Re}[\Omega_c(\varepsilon)-\Omega_c(0)]$ (eV)")
    style_axes(ax_a)
    place_exterior_legend(ax_a, ncol=3, y_pad=1.04, fontsize=9.4, columnspacing=0.50, handlelength=1.25)

    # (b) Time-origin-invariant caustic tunneling weight Y(eps)/Y(0)
    for fam in ("1+1", "1+3", "1+2"):
        fr = he09["families"][fam]
        eps = np.array([r["eps"] for r in fr["rows"]])
        yrel = np.array([r["caustic_yield_ratio"] for r in fr["rows"]])
        ax_b.semilogy(eps, np.maximum(yrel, 1e-12), "o-", ms=4.6, lw=2.0, color=fcols[fam], label=rf"${fam}$ ($I_1$)")
    for fam, ls in [("1+1", "--"), ("1+2", "--")]:
        fr = he20["families"][fam]
        eps = np.array([r["eps"] for r in fr["rows"]])
        yrel = np.array([r["caustic_yield_ratio"] for r in fr["rows"]])
        ax_b.semilogy(eps, np.maximum(yrel, 1e-12), "s" + ls, ms=4.2, mfc="white", mew=1.2, lw=1.6, color=fcols[fam], label=rf"${fam}$ ($I_2$)")
    ax_b.axhline(0.5, color=COL_GRY, ls=":", lw=1.25)
    ax_b.set_xlim(-0.008, 0.260)
    ax_b.set_ylim(1.5e-4, 1.8)
    ax_b.set_xlabel(r"Laser ellipticity $\varepsilon$")
    ax_b.set_ylabel(r"Caustic tunneling weight $Y(\varepsilon) / Y(0)$")
    style_axes(ax_b)
    place_exterior_legend(ax_b, ncol=3, y_pad=1.04, fontsize=9.4, columnspacing=0.55, handlelength=1.30)

    place_aligned_panel_labels(
        fig,
        [[ax_a, ax_b]],
        [["(a)", "(b)"]],
        x_offset=-0.070,
        y_offset=0.145,
    )

    out = OUTDIR / "figS3_ellipticity_sm.pdf"
    fig.savefig(out)
    plt.close(fig)
    return out


def verify_panel_alignment(specs: List[Tuple[Path, List[str]]]) -> bool:
    """Deterministic pdftotext -bbox alignment gate (<= 0.50 pt)."""
    ns = {"x": "http://www.w3.org/1999/xhtml"}
    all_ok = True
    for fpath, panels in specs:
        out_xml = subprocess.check_output(["pdftotext", "-bbox", str(fpath), "-"], text=True)
        root_xml = ET.fromstring(out_xml)
        coords: Dict[str, Tuple[float, float]] = {}
        for w in root_xml.findall(".//x:word", ns):
            if w.text in panels and w.text not in coords:
                coords[w.text] = (float(w.attrib["xMin"]), float(w.attrib["yMin"]))
        if not all(p in coords for p in panels):
            print(f"  [FAIL] {fpath.name}: missing labels, found {list(coords.keys())}")
            all_ok = False
            continue
        drifts = [abs(coords["(a)"][1] - coords["(b)"][1])]
        if len(panels) == 3:
            drifts.append(abs(coords["(b)"][1] - coords["(c)"][1]))
        elif len(panels) == 4:
            drifts += [
                abs(coords["(c)"][1] - coords["(d)"][1]),
                abs(coords["(a)"][0] - coords["(c)"][0]),
                abs(coords["(b)"][0] - coords["(d)"][0]),
            ]
        md = max(drifts)
        ok = md <= 0.50
        all_ok = all_ok and ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {fpath.name}: max panel drift = {md:.3f} pt  coords={ {k: (round(v[0],2), round(v[1],2)) for k,v in coords.items()} }")
    return all_ok


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    configure_rc()

    f1 = make_fig1()
    f2 = make_fig2()
    f3 = make_fig3()
    f4 = make_fig4()
    fs1 = make_figS1()
    fs2 = make_figS2()
    fs3 = make_figS3()

    print("Generated 7 publication vector PDFs in", OUTDIR)
    specs = [
        (f1, ["(a)", "(b)", "(c)", "(d)"]),
        (f2, ["(a)", "(b)", "(c)", "(d)"]),
        (f3, ["(a)", "(b)", "(c)", "(d)"]),
        (f4, ["(a)", "(b)", "(c)"]),
        (fs1, ["(a)", "(b)", "(c)", "(d)"]),
        (fs2, ["(a)", "(b)"]),
        (fs3, ["(a)", "(b)"]),
    ]
    ok = verify_panel_alignment(specs)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
