# Response to Anonymous Referee Report — Round 2

**Manuscript:** *Quantum-Orbit Caustics and the Generalized Two-Electron Lewenstein Cutoff Law in Double-Electron Recombination*  
**Authors:** Rui Zhu and Marcelo F. Ciappina  
**Final Revised Files:** `paper/main.tex` (`main.pdf`, 7 pp., **3,670 / 3,750** official APS PRL word equivalents; 546-character abstract), `paper/supplemental.tex` (`supplemental.pdf`, 13 pp., 10 Tables S1–S10, 3 Figs. S1–S3), `paper/refs.bib`, `paper/scripts/make_prl_figures.py`, and `paper/figures/*.pdf`.

We thank the Referee for the careful re-evaluation confirming that all five Round-1 Major Comments (**M1–M5**) are completely resolved, and for catching the four remaining surgical polish items (**R2.1–R2.4**). We have implemented all four revisions cleanly, regenerated the figures and PDFs (**0** LaTeX/BibTeX errors or warnings, **0** Overfull `\hbox` in both PDFs, `0.000 pt` panel drift across all 7 vector figures, **3,670 / 3,750** official APS PRL word equivalents), and visually verified every modified compiled PDF page.

---

## Point-by-Point Response to Round 2 Minor Comments

### R2.1. Removal of Residual Airy-Peak Reference Line and Collinear-Offset Consistency in Fig. 4(b), `main.tex`, and SM Table S8

- **`paper/scripts/make_prl_figures.py` (`make_fig4`, panel (b)):** Removed the leftover `159.8 eV` CW Airy-peak horizontal line completely and set the bare CW $(1+3)$ caustic shoulder reference line at `167.852 eV` to a crisp gray dashed line (`ls="--"`, `zorder=1`).
- **`paper/main.tex` (Fig. 4(b) caption, p. 6; main prose, p. 5):** Updated Fig. 4(b)'s caption to state explicitly `"gray dashed line marks the bare CW 1+3 caustic shoulder (167.9 eV)"` (removing any mention of the Airy peak). Updated the main text to state accurately that converged 1D+1D TDSE at $I=0.90\times 10^{15}\,\mathrm{W/cm}^2$ confirms `"saturation at 159.5–160.5 eV for N_c = 8 -> 16 (~7–8 eV below the bare CW 1+3 shoulder 167.9 eV from the same collinear back-reaction offset) [Fig. 4(b)]"`, making Fig. 4(b) 100% consistent with the calibrated $\operatorname{Re}\Omega_c$ knee analysis on p. 4 and SM Table S5.
- **`paper/supplemental.tex` (Table S8 caption, p. 11):** Removed `"Airy peak 159.80 eV"` and updated to `"bare CW 1+3 caustic shoulder 167.85 eV"`.

### R2.2. First-Use Definitions of $\alpha_I$ and $\alpha_{\mathrm{DER}}$ and Unambiguous Depletion Clause (`paper/main.tex`)

1. **`paper/main.tex` (p. 2):** Defined $\alpha_I$ on first mention as `"dipole-phase intensity slopes \alpha_I in Sec. S3 [31]"`.
2. **`paper/main.tex` (p. 5, *Conclusion and outlook*):** Defined $\alpha_{\mathrm{DER}}$ explicitly upon use as `"steep yield decay \propto e^{-\alpha_{\mathrm{DER}}\varepsilon^2} (\alpha_{\mathrm{DER}} = 78.6–121.9; Sec. S6 [31])"`.
3. **`paper/main.tex` (p. 5, *Conclusion and outlook*):** Reworded the depletion clause so its physical cutoff-limiting role is unmistakable: `"favoring (1+1) focal-volume phase matching before ground-state depletion (50%–88% at I >= 1.5 x 10^{15} W/cm^2) saturates the cutoff"`.

### R2.3. Finite-$r$ Non-Adiabatic Tunnel Exit $x_{\mathrm{exit},j}$ vs. Quasistatic $z_{\mathrm{exit},j}$ (`paper/supplemental.tex` Sec. S5)

- In SM Sec. S5 (p. 8, immediately after Eq. (S20), before Eq. (S23), and in Eq. (S24)), denoted the exact finite-$r$ real-projected starting coordinate as $x_{\mathrm{exit},j} \equiv x_j(t_{j,\mathrm{Re}}) \neq 0$, noting explicitly that it approaches the small-$r$ quasistatic tunnel exit $z_{\mathrm{exit},j} = -I_{pj}/E_z(t_{j0})$ as $r_j \to 0^+$, and updated both the tunnel-exit boundary term $-V_j(x_{\mathrm{exit},j})$ and Eq. (S24) ($Z/\sqrt{x_{\mathrm{exit},2}^2 + a^2}$) accordingly.

### R2.4. Uniform DOI Hygiene Across All Non-APS `[VERIFY_REF]` Entries (`paper/refs.bib`)

- Moved the active non-APS `doi = {...}` strings on all eight listed external `% [VERIFY_REF]` entries (`Kopold2000OC`, `Faria2005JPB`, `Faria2011JMO`, `Raz2012NatPhot`, `Amini2019RPP`, `Chester1957PCPS`, `Berry1980PO`, and `NIST_ASD`) into their respective `% [VERIFY_REF]` comment lines in `paper/refs.bib` (matching `Salieres2001Science`), so zero unverified opaque external DOI hyperlinks appear in either `main.pdf` or `supplemental.pdf`.
- All 31 entries inherited from `legacy_code/p1_refs.bib` remain untouched verbatim, all 15 external entries carry explicit `% [VERIFY_REF]` tags for author proof verification, and the main Letter stands cleanly at **3,670 / 3,750** official APS PRL words (**80 words** below the limit).
