# Physical Review Letters — Anonymous Referee Report (Round 2)

**Manuscript:** *Quantum-Orbit Caustics and the Generalized Two-Electron Lewenstein Cutoff Law in Double-Electron Recombination*
**Authors:** Rui Zhu and Marcelo F. Ciappina
**Revised Format:** Physical Review Letters (7 pp. main Letter, 3,644 / 3,750 APS word equivalents; 13 pp. Supplemental Material; `response_round_1.md` + `results/referee_r1_controls.json`)
**Recommendation:** **Minor Revision** (All Round-1 Major Comments M1–M5 Resolved; 4 Surgical Minor Revisions R2.1–R2.4 Required Prior to Acceptance)

---

## Overall Re-Evaluation of the Revised Manuscript

The authors have carried out an exemplary, thorough, and scientifically candid revision in response to Round 1. In particular, the new numerical control calculations (`results/referee_r1_controls.json`, documented in new SM Tables S5, S6, and S9) have decisively strengthened the physical story of the Letter:

- **M1 (Resolved):** Calibrating the unified $3\times 3$ two-line log-power knee extractor directly on analytical 2e CFU Airy spectra across five dynamic-range floors ($10^{-2}\text{--}10^{-6}$, SM Table S5) objectively proves that the two-line knee measures the **caustic shoulder $\operatorname{Re}\Omega_c$** ($\zeta_{\mathrm{knee}}\in[-0.10,+0.27]$ at $10^{-4}$ floor), *not* the Airy diffraction peak ($6.9\text{--}14.1\,$eV lower). Restructuring Table I(b), Fig. 3(d), and p. 4 around this single calibrated observable—together with the 20-fold $a^2$ sweep, the four-model 3D transverse wavepacket-spreading bracket ($b_{\mathrm{3D}}^2 = \sigma_{\perp,1}^2 + \sigma_{\perp,2}^2$, reducing 3D $(1+1)$ $\Delta\Omega_{ee}^{\mathrm{cont}}$ to $+5.5\text{--}6.2\,$eV in the returning-bridge model; SM Table S6), and the explicit $\gtrsim 7\,$eV finite-channel truncation caveat at $I=2.00\times 10^{15}\,\mathrm{W/cm}^2$—eliminates all observable switching and overclaims from Draft v1.
- **M2 (Resolved):** SM Table S9(a) and the revised text/captions transparently explain the $+4.62\,$eV upward step at $\lambda_{ee}=0.25\to 0.50$ in Fig. 3(b) via rising-edge half-cycle $m=7$ crossing the $10^{-2}$ weight threshold ($5.90\times 10^{-3}\to 1.97\times 10^{-2}$), while SM Table S9(b) demonstrates that the four-cycle $(1+3)$ cutoff collapse is strictly invariant across thresholds $10^{-1}\text{--}10^{-4}$ ($Y_{\mathrm{hc}}/Y_{\max}\le 5.4\times 10^{-5}$). Equation (S25) cleanly defines $\Phi_c^{\mathrm{inv}}$ and proves its real time-translation invariance.
- **M3 (Resolved):** SM Sec. S5 Eqs. (S20)–(S24) and `main.tex` Eq. (9) now rigorously separate complex saddle quantities from real post-tunneling trajectories, explicitly write out the core-cancellation integration by parts and the piecewise $t_{2,\mathrm{Re}}$ screening-switchover and $t_{\mathrm{hi}}$ repulsion-onset boundary terms, and state the post-tunneling physical approximation clearly.
- **M4 (Resolved):** The 9D-to-5D reduction and $(\tau_1\tau_2)^{-3/2}$ vs. $(\tau_1\tau_2)^{-1/2}$ spreading prefactors, Dyson contour deformation in $(1+1)$ at $\eta>1$, electron-indexed Eq. (8) and $T_0/2, T_0$ timing units, and the $\sigma_t\to\infty$ midpoint unfolding into $2\Omega_{c,1}, 2\Omega_{c,2}$ together with the helium overlap estimate $\sigma_t^{\mathrm{phys}}\sim R_0/v_r \lesssim 0.5\,\mathrm{a.u.}$ are all mathematically airtight (including the new two-electron Puiseux formula Eq. (S13) for $c_{3,j}$).
- **M5 & m1–m5, m7 (Resolved):** Provenance of the 1D+1D and 3D+3D TDSE benchmarks, ground-state depletion, macroscopic phase-matching implications of $\alpha_I$, symbol definitions, $\mathcal{E}_j(t_{rj})$ notation, panel-letter visual clearances in Figs. 2 and 3, and the 3,644 / 3,750 APS word budget are all well handled.

Upon close inspection of the revised compiled PDFs (`main.pdf` pp. 1–7 and `supplemental.pdf` pp. 1–13) and `paper/refs.bib`, **zero Major Comments remain**, and only **four focused Minor Comments (R2.1–R2.4)** require attention before final acceptance in *Physical Review Letters* (no new TDSE or SFA solver runs are needed).

---

## Remaining Minor Comments for Round 2 Revision

### R2.1. Residual Airy-Peak vs. Collinear-Offset Inconsistency in Fig. 4(b), `main.tex` p. 5 (L157, L161), and SM Table S8

On p. 4 (`main.tex` L152) and in SM Table S5, you now prove that the unified two-line knee extractor measures the caustic shoulder $\operatorname{Re}\Omega_c$ (not the Airy peak), and that at $I=0.90\times 10^{15}\,\mathrm{W/cm}^2$ collinear repulsion/back-reaction shifts the 8-cycle 1D+1D TDSE cutoff ($159.3\pm 1.1\,$eV) $\sim 7.6\,$eV *below* the bare 8-cycle Volkov $(1+3)$ shoulder ($166.9\,$eV).

However, in Fig. 4(b) (`main.pdf` p. 6), its caption (`main.tex` L157), L161, and SM Table S8's caption (`supplemental.tex` L430), a vestige of Draft v1's Airy-peak narrative remains:
1. Figure 4(b) still plots an unlabeled gray dotted horizontal line at the **CW Airy peak ($159.8\,$eV)** below the gray dashed horizontal line at the **CW $(1+3)$ caustic ($167.9\,$eV)** (without even stating in the caption which line style is $167.9\,$eV and which is $159.8\,$eV).
2. Meanwhile, `main.tex` L161 claims that 1D+1D TDSE confirms *"convergence toward the CW $(1+3)$ shoulder [Fig. 4(b)]"*, even though visually in Fig. 4(b) the $\sin^2$ ($143.0\to 159.2\to 160.5\,$eV) and Gaussian ($137.6\to 157.2\to 159.5\,$eV) 1D+1D TDSE curves visibly plateau at **$\sim 159.5\text{--}160.5\,$eV**—i.e., $7\text{--}8\,$eV *below* the bare CW $(1+3)$ Volkov shoulder ($167.9\,$eV) and right on top of the $159.8\,$eV Airy-peak line!

A careful reader comparing p. 4 and p. 6 will immediately find this confusing. **Fix:** Remove the misleading $159.8\,$eV Airy-peak reference line from Fig. 4(b) (and SM Table S8's caption), keep the gray dashed CW $(1+3)$ Volkov shoulder line ($167.9\,$eV, stating `"gray dashed line"` in Fig. 4(b)'s caption), and state accurately on L161 that for $N_c=8\to 16$ the 1D+1D TDSE cutoffs saturate at $\sim 159.5\text{--}160.5\,$eV—tracking the active $(1+3)$ pulse-duration trend up to the same $\sim 7\text{--}8\,$eV collinear back-reaction offset below the bare CW $(1+3)$ Volkov shoulder ($167.9\,$eV).

---

### R2.2. Define $\alpha_I$ and $\alpha_{\mathrm{DER}}$ on First Use & Clarify Depletion Clause in `main.tex` (L116 and L163)

1. **`$\alpha_I$` on L116 (`main.pdf` p. 2, bottom of left column):** Bare `$\alpha_I$` is dropped on L116 (*"($400\text{--}800\,$nm tables and $\alpha_I$ in Sec.~S3 [31])"*) without defining what $\alpha_I$ is until L163 on p. 5. Write *"dipole-phase intensity slopes $\alpha_I$"* on first mention at L116.
2. **`$\alpha_{\mathrm{DER}}$` on L163 (`main.pdf` p. 5, left column):** *"and steep decay ($\alpha_{\mathrm{DER}}=78.6\text{--}121.9$; Sec.~S6 [31])"* drops $\alpha_{\mathrm{DER}}$ without defining its physical meaning. Write *"and steep yield decay $\propto e^{-\alpha_{\mathrm{DER}}\varepsilon^2}$ ($\alpha_{\mathrm{DER}}=78.6\text{--}121.9$; Sec.~S6 [31])"* (or *"ellipticity decay exponent $\alpha_{\mathrm{DER}}$"*).
3. **Ambiguous depletion wording on L163 (`main.pdf` p. 5, left column):** *"favoring $(1+1)$ focal-volume phase matching alongside $50\%\text{--}88\%$ high-intensity depletion"* reads grammatically as though depletion favors phase matching. Reword concisely so the physical role of depletion is unmistakable (e.g., *"favoring $(1+1)$ focal-volume phase matching before ground-state depletion ($50\%\text{--}88\%$ at $I\ge 1.5\times 10^{15}\,\mathrm{W/cm}^2$) saturates the cutoff"*).

---

### R2.3. Distinguish Finite-$r$ Non-Adiabatic Tunnel Exit from Quasistatic $z_{\mathrm{exit},j}$ in SM Sec. S5 [L310, L321, and Eq. (S24)]

In `main.tex` L114, $z_{\mathrm{exit},j} \equiv -I_{pj}/E_z(t_{j0})$ is defined specifically as the small-$r$ quasistatic tunnel exit. In SM Sec. S5 (L310, L321–328, Eq. (S24)), the exact finite-$r$ real-projected starting coordinate $x_j(t_{j,\mathrm{Re}})$ from Eq. (S20) is equated to the same symbol $z_{\mathrm{exit},j}$. Because $x_j(t_{j,\mathrm{Re}})$ equals $-I_{pj}/E_z(t_{j0})$ only in the $r_j\to 0^+$ limit, denote the exact finite-$r$ exit in SM Sec. S5 as $x_{\mathrm{exit},j} \equiv x_j(t_{j,\mathrm{Re}})$ (noting $x_{\mathrm{exit},j} \to z_{\mathrm{exit},j}$ as $r_j\to 0^+$).

---

### R2.4. Consistent DOI Hygiene Across Non-APS `[VERIFY_REF]` Entries in `paper/refs.bib`

In response to Round-1 comment **m6**, you tagged all 15 external references with `% [VERIFY_REF]` and omitted the active `doi` field on `Salieres2001Science` so no unverified hyperlink appears in the PDF, while leaving active opaque publisher `doi = {...}` fields on eight other non-APS `% [VERIFY_REF]` entries that were not verified from `legacy_code/p1_refs.bib` (`Kopold2000OC`, `Faria2005JPB`, `Faria2011JMO`, `Raz2012NatPhot`, `Amini2019RPP`, `Chester1957PCPS`, `Berry1980PO`, and `NIST_ASD`). For uniform citation integrity prior to human proof verification, move those eight unverified opaque `doi` strings into their respective `% [VERIFY_REF]` comment lines in `paper/refs.bib` (matching `Salieres2001Science`), while keeping `paper/main.tex` strictly $\le 3,750$ official APS words and documenting the changes in `paper/response_round_2.md`.
