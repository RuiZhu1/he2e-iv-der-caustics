# Physical Review Letters — Final Pre-Submission Sign-Off Checklist

**Title:** *Quantum-Orbit Caustics and the Generalized Two-Electron Lewenstein Cutoff Law in Double-Electron Recombination*  
**Authors:** Rui Zhu and Marcelo F. Ciappina  
**Target Journal:** *Physical Review Letters* (REVTeX 4.2 `aps,prl,reprint`) + Companion *Supplemental Material*  
**Final Referee Verdict:** **Unconditional Acceptance (`PHASE2_SIGNED_OFF`)** after two full hostile Referee–Revision–Audit cycles (`paper/review_round_1.md` $\to$ `paper/response_round_1.md` [+ `results/referee_r1_controls.json`] $\to$ `paper/review_round_2.md` $\to$ `paper/response_round_2.md` $\to$ `paper/review_round_3.md`).

---

## 1. Final Manuscript, Word Budget & Deterministic Gate Metrics

| Metric / Verification Gate | Final Value | Limit / Target | Status |
| :--- | :--- | :--- | :--- |
| **Main Letter (`paper/main.pdf`)** | **7 pages** (4 vector figs, Table I, 47 refs) | Clean REVTeX 4.2 `reprint` | **PASS** |
| **Official APS PRL Word Equivalent** | **3,670 words** (`text=1314, inline=369, caps=234, eq=144 [9r], fig=1414, tab=195 [13l]`) | $\le 3,750$ words (80 words headroom; 2,945 under legacy 1-col formula) | **PASS** |
| **Abstract Length** | **546 characters** (no displayed equations/citations) | $\le 600$ characters | **PASS** |
| **Supplemental Material (`paper/supplemental.pdf`)** | **13 pages** (Secs. S1–S6, Eqs. S1–S28, Figs. S1–S3, Tables S1–S10, 12 refs) | Standalone companion PDF | **PASS** |
| **LaTeX / BibTeX Compilation** | **0 errors, 0 warnings, 0 undefined refs/cites, 0 Overfull `\hbox` ($>1\,$pt)** | 0 errors / 0 warnings / 0 Overfull | **PASS** |
| **Layer 2 Raw-to-LaTeX Check (`scripts/audit_layer2_raw_to_latex.py`)** | **1,224 / 1,224 numerical assertions matched** (0 discrepancies) | 100% agreement across all 8 raw `results/` files | **PASS** |
| **PRL Publication Quality Gate (`scripts/verify_prl_quality.py`)** | **70 / 70 checks passed** | 100% pass (citation order, fonts, anti-slop, panel alignment) | **PASS** |
| **Vector Figure Print Craft (`paper/figures/*.pdf`)** | **7 / 7 vector PDFs**, `0.000 pt` panel-letter drift, printed text $\ge 6.5\,$pt, panel letters $10.6\,$pt, 0 subplot titles, 0 interior callout boxes | APS two-column print legibility (`6.69 in` width) | **PASS** |
| **Lean 4 Formal Proof Suite (`formal/CausticProofs.lean`)** | **32 verified theorems**, `0 sorry`, `0` custom axioms | Machine-verified core Schur & envelope algebra | **PASS** |

---

## 2. Peer-Review Audit Trail

1. **Round 1 (`paper/review_round_1.md` $\to$ `paper/response_round_1.md` + `results/referee_r1_controls.json`):**
   - Triggered the **Evidence Escalation Rule** (`src/referee_r1_controls.py` $\to$ `results/referee_r1_controls.json`):
     - **M1.1:** Calibrated the unified $3\times 3$ two-line log-power knee extractor directly on analytical 2e CFU Airy spectra across 12 helium $(I,\text{family})$ cases and $10^{-2}\text{--}10^{-6}$ floors (SM Table S5), proving objectively that it extracts $\operatorname{Re}\Omega_c$ (not the Airy peak) and unifying Table I(b) and Fig. 3(d) on a single calibrated observable.
     - **M1.2:** Quantified 20-fold nuclear soft-core $a^2$ robustness ($<0.33\,$eV on $1+1$) and four-model 3D transverse wavepacket-spreading regularization $b_{\mathrm{3D}}^2 = \sigma_{\perp,1}^2 + \sigma_{\perp,2}^2$ (SM Table S6), and added the explicit $\gtrsim 7\,$eV 52-channel angular-truncation uncertainty caveat at $I=2.00\times 10^{15}\,\mathrm{W/cm}^2$.
     - **M2:** Documented competing half-cycle relative tunneling weights $Y_{\mathrm{hc}}/Y_{\max}$ explaining the $\lambda_{ee}=0.25\to 0.50$ ($m=8\to 7$) step in Fig. 3(b) and proving four-decade ($10^{-1}\text{--}10^{-4}$) threshold invariance of the $N_c=4$ $(1+3)$ collapse (SM Table S9), alongside explicit time-origin-invariant $\Phi_c^{\mathrm{inv}}$ [SM Eq. (S25)].
   - Resolved **M3–M5** and **m1–m7** (exact real-projected eikonal boundary derivatives Eqs. (S20)–(S24), 9D $\to$ 5D reduction, Dyson contour deformation in $(1+1)$, electron-indexed Eq. (8), midpoint $\sigma_t\to\infty$ unfolding + helium overlap $\sigma_t^{\mathrm{phys}}\lesssim 0.5\,\mathrm{a.u.}$, depletion & $\alpha_I$ phase-matching physics, all symbol definitions including $c_{3,j}$ Eq. (S13) and $\Omega_\times^{(1)}$, $\mathcal{E}_j$ notation, and figure spacing).
2. **Round 2 (`paper/review_round_2.md` $\to$ `paper/response_round_2.md` $\to$ `paper/review_round_3.md`):**
   - Confirmed 100% resolution of **M1–M5** and executed four final polish items (**R2.1–R2.4**): removed the leftover $159.8\,$eV Airy-peak line from Fig. 4(b)/Table S8 and aligned p. 5's $N_c=8\to 16$ collinear saturation discussion; defined $\alpha_I$ and $\alpha_{\mathrm{DER}}$ on first use and clarified high-intensity depletion saturation on p. 5; distinguished finite-$r$ $x_{\mathrm{exit},j}$ from quasistatic $z_{\mathrm{exit},j}$ in SM Sec. S5; and parked all 9 non-APS external candidate DOIs inside `% [VERIFY_REF]` comments in `paper/refs.bib`.

---

## 3. Complete Citation Verification Status (47 / 47 Verified — 0 `[VERIFY_REF]` Remaining)

Out of **47** bibliography entries in `paper/refs.bib`:
- **31 entries** were copied **verbatim** from verified `legacy_code/p1_refs.bib`.
- **1 entry** (`SM`, Main Ref. [31]) is the standard APS publisher Supplemental Material note (citing SM-exclusive Refs. [43–47]).
- **15 external entries** were all verified online on 2026-12-24 via CrossRef (`api.crossref.org`), OpenAlex (`api.openalex.org`), OpenLibrary (`openlibrary.org`), PubMed/NIH, and official NIST documentation (`nist.gov`). All 14 journal/database DOIs are now active in `paper/refs.bib`, `NIST_ASD` was updated to latest **version 5.12 (2024)**, and all `% [VERIFY_REF]` tags have been cleared:

| # | BibTeX Key | Main / SM Cite | Verified Reference Details | Verified DOI & Status |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `Salieres2001Science` | [4] / [S2] | P. Salières *et al.* (11 authors), *Science* **292**, 902–905 (2001) | **VERIFIED** (`10.1126/science.108836`, CrossRef + PubMed/NIH) |
| 2 | `Amini2019RPP` | [5] / [S3] | K. Amini *et al.* (25 authors), *Rep. Prog. Phys.* **82**, 116001 (2019) | **VERIFIED** (`10.1088/1361-6633/ab2bb1`, CrossRef + OpenAlex) |
| 3 | `Faria2002PRA` | [7] / [S5] | C. Figueira de Morisson Faria, H. Schomerus, and W. Becker, *Phys. Rev. A* **66**, 043413 (2002) | **VERIFIED** (`10.1103/PhysRevA.66.043413`, CrossRef) |
| 4 | `Raz2012NatPhot` | [8] / — | O. Raz, O. Pedatzur, B. D. Bruner, and N. Dudovich, *Nat. Photonics* **6**, 170–173 (2012) | **VERIFIED** (`10.1038/nphoton.2011.353`, CrossRef) |
| 5 | `Facciala2016PRL` | [11] / — | D. Faccialà *et al.* (11 authors), *Phys. Rev. Lett.* **117**, 093902 (2016) | **VERIFIED** (`10.1103/PhysRevLett.117.093902`, CrossRef) |
| 6 | `NIST_ASD` | [32] / [S9] | A. Kramida, Yu. Ralchenko, J. Reader, and NIST ASD Team, *NIST Atomic Spectra Database (version 5.12)* (2024) | **VERIFIED & UPDATED** (`10.18434/T4W30F`, NIST official citation) |
| 7 | `Milosevic2002PRA` | [33] / — | D. B. Milošević and W. Becker, *Phys. Rev. A* **66**, 063417 (2002) | **VERIFIED** (`10.1103/PhysRevA.66.063417`, CrossRef) |
| 8 | `Faria2011JMO` | [34] / — | C. Figueira de Morisson Faria and X. Liu, *J. Mod. Opt.* **58**, 1076–1131 (2011) | **VERIFIED** (`10.1080/09500340.2010.543958`, CrossRef) |
| 9 | `Poston1978` | [35] / — | T. Poston and I. Stewart, *Catastrophe Theory and its Applications* (Pitman, London, 1978) | **VERIFIED** (Book, ISBN `0273010298`, OpenLibrary) |
| 10 | `Berry1980PO` | [36] / — | M. V. Berry and C. Upstill, *Prog. Opt.* **18**, 257–346 (1980) | **VERIFIED** (`10.1016/S0079-6638(08)70215-4`, CrossRef + OpenAlex) |
| 11 | `Chester1957PCPS` | [37] / [S4] | C. Chester, B. Friedman, and F. Ursell, *Math. Proc. Cambridge Philos. Soc.* **53**, 599–611 (1957) | **VERIFIED** (`10.1017/S0305004100032655`, CrossRef) |
| 12 | `Faria2005JPB` | [38] / — | C. Figueira de Morisson Faria and M. Lewenstein, *J. Phys. B* **38**, 3251–3271 (2005) | **VERIFIED** (`10.1088/0953-4075/38/17/014`, CrossRef) |
| 13 | `Smirnova2008PRA` | [39] / — | O. Smirnova, M. Spanner, and M. Ivanov, *Phys. Rev. A* **77**, 033407 (2008) | **VERIFIED** (`10.1103/PhysRevA.77.033407`, CrossRef) |
| 14 | `Antoine1996PRA` | [42] / [S12] | P. Antoine, A. L'Huillier, M. Lewenstein, P. Salières, and B. Carré, *Phys. Rev. A* **53**, 1725–1745 (1996) | **VERIFIED** (`10.1103/PhysRevA.53.1725`, CrossRef) |
| 15 | `Kopold2000OC` | [43] / [S8] | R. Kopold, W. Becker, and M. Kleber, *Opt. Commun.* **179**, 39–50 (2000) | **VERIFIED** (`10.1016/S0030-4018(99)00521-0`, CrossRef) |

---

## 4. Human Editorial Decision Items for Rui & Marcelo

1. **Grant Numbers & Funding Acknowledgments (`paper/main.tex` L166):** Insert specific grant numbers for the National Key Research and Development Program of China, Guangdong Provincial Key Laboratory, or any additional NSFC / GTIIT / Technion grants prior to APS submission.
2. **Preprint Status of Refs. [15] & [16] (`McSweeney2026arXiv`, `Marchisio2026arXiv`):** Confirm updated journal publication metadata or arXiv identifiers at the time of submission.
3. **Data Availability Policy (`paper/main.tex` L166):** Currently retains standard APS wording (*"The data that support the findings of this study are available from the authors upon reasonable request"*); update to an archival Zenodo/institutional DOI only if desired by the authors.
4. **Optional Future HPC Benchmark (`I = 2.00 x 10^15 W/cm^2`, 88-channel 3D+3D Helium TDSE):** Table I(b) footnote `b` and p. 4 transparently report the $\gtrsim 7\,$eV systematic angular-truncation uncertainty on the 52-channel 3D+3D TDSE benchmark at $I = 2.00\times 10^{15}\,\mathrm{W/cm}^2$ ($312.6\pm 1.5\,$eV vs. 3D-regularized $299.5\text{--}303.8\,$eV and collinear-1D $313.3\,$eV eikonal $(1+1)$ predictions). If an 88-channel or higher-$l_{\max}$ full-3D production run at $I=2.00\times 10^{15}\,\mathrm{W/cm}^2$ becomes available before submission, inserting that single number into Table I(b) and Fig. 3(d) would narrow the high-intensity 3D comparison even further without altering any theoretical conclusions.
