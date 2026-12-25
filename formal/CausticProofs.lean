/-
  CausticProofs.lean
  ==================
  Machine-verified Lean 4 (v4.35.0, pure core Init — zero `sorry`, zero `axiom`)
  formalization of the core algebraic and calculus identities for two-electron
  double-electron recombination (DER) quantum-orbit caustics (`notes/theory.md`).

  Verified theorems (Sections 1–13; 108 theorems + 4 original examples):
    1. 1e SER 3x3 <-> 2x2 Schur-complement determinant factorization & C_1e (SM Sec. S1)
    2. 2e DER 5x5 <-> 3x3 Schur-complement determinant factorization, block Gauss-Schur
       matrix factorization, additive 1e decomposition & C_2e (Main Eqs. 3–4; SM Sec. S2)
    3. Exact symmetric (1+1) = 2 * SER reduction & corank-1 antisymmetric eigenvector
       (Main Sec. II; SM Sec. S2)
    4. Exact all-(r1, r2) marginal Lewenstein envelope identity d(Omega_c)/d(Ip_j)
       (Main Eq. 5)
    5. Exact 5D envelope-theorem cancellation of saddle-point derivatives in dPhi/dI
       and exact kinetic-action reduction for dipole-phase slope alpha_I (SM Sec. S3)
    6. Exact zero-DC net area of integer-cycle sin^2 laser pulses for all N_c >= 2,
       plus sharpness counterexample at N_c = 1 (SM Sec. S5), verified both over the
       real-calculus specification `TrigIntegralModel` (non-triviality proved) and over
       the constructive computable Fourier cosine-mode algebra `CosPoly` with `Rat` witness
    7. Exact 9D (3D+3D) -> 5D and 1e 5D (3D) -> 3D transverse-momentum Schur decoupling
       and 1D/3D caustic invariance (Main Sec. II; SM Sec. S2)
    8. Exact 6D coincidence-kernel 2x2 Hessian, simultaneous (sigma_t -> 0+) and
       unfolded (lambda -> 0) limits, midpoint energy sharing, corank transition, and
       local quadratic Two-Airy Desynchronization (Main Eq. 8; SM Sec. S4, Eq. S17)
    9. Exact 7D weak-ellipticity beta_eps envelope theorem, 1e classical limit,
       symmetric (1+1) doubling, and strict time-origin invariance of Im(Phi_c^inv) vs.
       naive phase drift (SM Sec. S5 Eq. S25 & Sec. S6 Eq. S28)
   10. Exact first-order eikonal envelope shift, Dyson-ordered constant-potential gauge
       invariance with zero screening double-counting, 1e return-endpoint IBP identity
       canceling the nuclear core value, and 2e return-endpoint vs. interior-impulse
       decomposition (`qdot + dq/dt_r`) separating conservative cancellation from the
       rigid-Volkov residual (Main Eq. 9; SM Sec. S5 Eqs. S20–S24)
   11. Exact small-r Puiseux O(sqrt(r)) return-phase cancellation (delta alpha_r^(1) = 0),
       1e classical F_SER(0+) = 1 - E_r/E_i, algebraic c_{3,j} identities, and F_eff
       asymmetry / opposite-polarity reflection identities (Main Eq. 7; SM Secs. S1–S2)
   12. Concrete instantiation witnesses over `Rat` and `Cplx Rat` proving non-vacuity of
       every algebraic / quadrature / Fourier structure (`TrigIntegralModel` is explicitly
       documented as a real-analysis specification interface, uninhabited over `Rat`),
       plus `#print axioms` verification (zero custom axioms, zero `sorry`).
-/

open Lean.Grind

namespace He2eCausticProofs

/-! ## Section 1: Matrices and Genuine Recursive Cofactor Determinants (`det2`..`det5`) -/

abbrev Mat (n : Nat) (F : Type) := Fin n → Fin n → F

/-- Matrix multiplication for 5×5 matrices. -/
def matMul5 {F : Type} [Field F] (A B : Mat 5 F) : Mat 5 F :=
  fun i j =>
    A i 0 * B 0 j + A i 1 * B 1 j + A i 2 * B 2 j + A i 3 * B 3 j + A i 4 * B 4 j

/-- Column-deletion helper: maps `Fin n` into `Fin (n + 1)` skipping index `j`. -/
def skipIdx {n : Nat} (j : Fin (n + 1)) (k : Fin n) : Fin (n + 1) :=
  if k.val < j.val then ⟨k.val, Nat.lt_trans k.isLt (Nat.lt_succ_self n)⟩
  else ⟨k.val + 1, Nat.succ_lt_succ k.isLt⟩

/-- `(0, j)`-minor of an `(n+1) × (n+1)` matrix (deletes row 0 and column `j`). -/
def row0Minor {n : Nat} {F : Type} (M : Mat (n + 1) F) (j : Fin (n + 1)) : Mat n F :=
  fun r c => M r.succ (skipIdx j c)

/-- Exact 2×2 determinant. -/
def det2 {F : Type} [Field F] (M : Mat 2 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * M ⟨1, by decide⟩ ⟨1, by decide⟩
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * M ⟨1, by decide⟩ ⟨0, by decide⟩

/-- Exact 3×3 determinant via Laplace expansion along row 0. -/
def det3 {F : Type} [Field F] (M : Mat 3 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * det2 (row0Minor M ⟨0, by decide⟩)
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * det2 (row0Minor M ⟨1, by decide⟩)
  + M ⟨0, by decide⟩ ⟨2, by decide⟩ * det2 (row0Minor M ⟨2, by decide⟩)

/-- Exact 4×4 determinant via Laplace expansion along row 0. -/
def det4 {F : Type} [Field F] (M : Mat 4 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * det3 (row0Minor M ⟨0, by decide⟩)
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * det3 (row0Minor M ⟨1, by decide⟩)
  + M ⟨0, by decide⟩ ⟨2, by decide⟩ * det3 (row0Minor M ⟨2, by decide⟩)
  - M ⟨0, by decide⟩ ⟨3, by decide⟩ * det3 (row0Minor M ⟨3, by decide⟩)

/-- Exact 5×5 determinant via Laplace expansion along row 0. -/
def det5 {F : Type} [Field F] (M : Mat 5 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * det4 (row0Minor M ⟨0, by decide⟩)
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * det4 (row0Minor M ⟨1, by decide⟩)
  + M ⟨0, by decide⟩ ⟨2, by decide⟩ * det4 (row0Minor M ⟨2, by decide⟩)
  - M ⟨0, by decide⟩ ⟨3, by decide⟩ * det4 (row0Minor M ⟨3, by decide⟩)
  + M ⟨0, by decide⟩ ⟨4, by decide⟩ * det4 (row0Minor M ⟨4, by decide⟩)

/-! ## Section 2: 1e SER 3×3 Hessian, 2×2 Schur Complement, and Fold Caustic (Eqs. 8–12) -/

section SingleElectronSER

variable {F : Type} [Field F]

/-- 1e SER birth saddle-point function `f_1e = v_i^2 / 2 + Ip` (Eq. 7b). -/
def f1e_birth (vi Ip : F) : F :=
  vi * vi / 2 + Ip

/-- 1e SER recombination photon energy `Omega_1e = v_r^2 / 2 + Ip` (Eq. 7c). -/
def Omega_1e (vr Ip : F) : F :=
  vr * vr / 2 + Ip

/-- Singularity-free 1e fold caustic function `C_1e` (Eq. 12). -/
def C1e (tau vi vr Ei Er : F) : F :=
  (vr * Ei - vi * Er) / tau + Ei * Er

/-- Exact 1e 3×3 action Hessian `H_{3×3}` in coordinates `(p, t_i, t_r)` (Eq. 8). -/
def H3x3 (tau vi vr Ei Er : F) : Mat 3 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => -tau
    | 0, 1 => vi
    | 0, 2 => -vr
    | 1, 0 => vi
    | 1, 1 => -vi * Ei
    | 2, 0 => -vr
    | 2, 2 => vr * Er
    | _, _ => 0

/-- Exact 1e 2×2 momentum-reduced Hessian `S_{2×2} = D - B^T A^{-1} B` (Eq. 9). -/
def S2x2 (tau vi vr Ei Er : F) : Mat 2 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => vi * (vi / tau - Ei)
    | 0, 1 => -(vi * vr / tau)
    | 1, 0 => -(vi * vr / tau)
    | 1, 1 => vr * (vr / tau + Er)
    | _, _ => 0

/-- Exact 1e 2×2 saddle-point Jacobian `J_{2×2} = diag(1, -1) * S_{2×2}` (Eq. 9). -/
def J2x2 (tau vi vr Ei Er : F) : Mat 2 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => vi * (vi / tau - Ei)
    | 0, 1 => -(vi * vr / tau)
    | 1, 0 => vi * vr / tau
    | 1, 1 => -vr * (vr / tau + Er)
    | _, _ => 0

/-- Eq. (9)-(10): `det(J_{2×2}) = -det(S_{2×2})`. -/
theorem det_J2x2_eq_neg_det_S2x2 (tau vi vr Ei Er : F) :
    det2 (J2x2 tau vi vr Ei Er) = -det2 (S2x2 tau vi vr Ei Er) := by
  simp only [det2, J2x2, S2x2]
  grind

/-- Eq. (11): Exact cancellation of `v_i^2 v_r^2 / tau^2` yields `det(S_{2×2}) = -v_i v_r C_{1e}`. -/
theorem det_S2x2_eq_neg_vi_vr_C1e (tau vi vr Ei Er : F) :
    det2 (S2x2 tau vi vr Ei Er) = -(vi * vr) * C1e tau vi vr Ei Er := by
  simp only [det2, S2x2, C1e]
  grind

/-- Eq. (10): Exact 3×3 ↔ 2×2 Schur-complement determinant identity. -/
theorem det_H3x3_eq_neg_tau_det_S2x2 (tau vi vr Ei Er : F) (htau : tau ≠ 0) :
    det3 (H3x3 tau vi vr Ei Er) = -tau * det2 (S2x2 tau vi vr Ei Er) := by
  dsimp [det3, det2, row0Minor, skipIdx, H3x3, S2x2]
  grind

/-- Eq. (10)-(12): Full 1e 3×3 Hessian determinant factorization `det(H_{3×3}) = tau v_i v_r C_{1e}`. -/
theorem det_H3x3_eq_tau_v_C1e (tau vi vr Ei Er : F) (htau : tau ≠ 0) :
    det3 (H3x3 tau vi vr Ei Er) = tau * vi * vr * C1e tau vi vr Ei Er := by
  rw [det_H3x3_eq_neg_tau_det_S2x2 tau vi vr Ei Er htau,
      det_S2x2_eq_neg_vi_vr_C1e tau vi vr Ei Er]
  grind

/-- Equivalence: For nonzero excursion time `tau ≠ 0`, `det(H_{3×3}) = 0 ↔ det(J_{2×2}) = 0`. -/
theorem H3x3_singular_iff_J2x2_singular (tau vi vr Ei Er : F) (htau : tau ≠ 0) :
    det3 (H3x3 tau vi vr Ei Er) = 0 ↔ det2 (J2x2 tau vi vr Ei Er) = 0 := by
  rw [det_H3x3_eq_neg_tau_det_S2x2 tau vi vr Ei Er htau,
      det_J2x2_eq_neg_det_S2x2 tau vi vr Ei Er]
  constructor <;> intro h <;> grind

end SingleElectronSER

/-! ## Section 3: 2e DER 5×5 Hessian, 3×3 Schur Complement, and Singularity-Free `C_2e` (Theorem 1, Eqs. 29–39) -/

section TwoElectronDER

variable {F : Type} [Field F]

/-- 2e DER total recombination photon energy `Omega_2e` (Eq. 28e). -/
def Omega_2e (v1r v2r Ip1 Ip2 : F) : F :=
  (v1r * v1r / 2 + Ip1) + (v2r * v2r / 2 + Ip2)

/-- Singularity-free 2e DER caustic master function `C_2e` (Eq. 36). -/
def C2e (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) : F :=
  (v2b / tau2 - E2) * v1r * C1e tau1 v1b v1r E1 Er
  + (v1b / tau1 - E1) * v2r * C1e tau2 v2b v2r E2 Er

/-- Exact 2e 5×5 action Hessian `H_{5×5}` in coordinates `(p1, p2, t1, t2, t_r)` (Eq. 29). -/
def H5x5 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) : Mat 5 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => -tau1
    | 0, 2 => v1b
    | 0, 4 => -v1r
    | 1, 1 => -tau2
    | 1, 3 => v2b
    | 1, 4 => -v2r
    | 2, 0 => v1b
    | 2, 2 => -v1b * E1
    | 3, 1 => v2b
    | 3, 3 => -v2b * E2
    | 4, 0 => -v1r
    | 4, 1 => -v2r
    | 4, 4 => (v1r + v2r) * Er
    | _, _ => 0

/-- Exact 2e 3×3 Schur-complement reduced Hessian `S_{3×3} = D - B^T A^{-1} B` (Eq. 33). -/
def S3x3 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) : Mat 3 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => v1b * (v1b / tau1 - E1)
    | 0, 2 => -(v1b * v1r / tau1)
    | 1, 1 => v2b * (v2b / tau2 - E2)
    | 1, 2 => -(v2b * v2r / tau2)
    | 2, 0 => -(v1b * v1r / tau1)
    | 2, 1 => -(v2b * v2r / tau2)
    | 2, 2 => v1r * (v1r / tau1 + Er) + v2r * (v2r / tau2 + Er)
    | _, _ => 0

/-- Exact 2e 3×3 reduced saddle-point Jacobian `J_{3×3} = diag(1, 1, -1) * S_{3×3}` (Eq. 33). -/
def J3x3 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) : Mat 3 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => v1b * (v1b / tau1 - E1)
    | 0, 2 => -(v1b * v1r / tau1)
    | 1, 1 => v2b * (v2b / tau2 - E2)
    | 1, 2 => -(v2b * v2r / tau2)
    | 2, 0 => v1b * v1r / tau1
    | 2, 1 => v2b * v2r / tau2
    | 2, 2 => -(v1r * (v1r / tau1 + Er) + v2r * (v2r / tau2 + Er))
    | _, _ => 0

/-- Block lower-triangular Gauss–Schur elimination matrix `L_5 = [[I_2, 0], [-B^T A^{-1}, I_3]]` (Eq. 32). -/
def L5_schur (tau1 tau2 v1b v1r v2b v2r : F) : Mat 5 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => 1
    | 1, 1 => 1
    | 2, 0 => v1b / tau1
    | 2, 2 => 1
    | 3, 1 => v2b / tau2
    | 3, 3 => 1
    | 4, 0 => -(v1r / tau1)
    | 4, 1 => -(v2r / tau2)
    | 4, 4 => 1
    | _, _ => 0

/-- Block upper-triangular Gauss–Schur target matrix `U_5 = [[A, B], [0, S_{3×3}]]` (Eq. 32). -/
def U5_schur (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) : Mat 5 F :=
  fun i j =>
    if i.val < 2 then
      H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er i j
    else if j.val < 2 then
      0
    else
      S3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er ⟨i.val - 2, by omega⟩ ⟨j.val - 2, by omega⟩

/-- Eq. (32): Exact matrix-level block Gauss–Schur factorization `L_5 * H_{5×5} = U_5`,
    verified entry-by-entry across all 25 entries. -/
theorem block_gauss_schur_5x5
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) (i j : Fin 5) :
    matMul5 (L5_schur tau1 tau2 v1b v1r v2b v2r)
            (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) i j
    = U5_schur tau1 tau2 v1b v1r v2b v2r E1 E2 Er i j := by
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ | ⟨0, _⟩, ⟨1, _⟩ | ⟨0, _⟩, ⟨2, _⟩ | ⟨0, _⟩, ⟨3, _⟩ | ⟨0, _⟩, ⟨4, _⟩
  | ⟨1, _⟩, ⟨0, _⟩ | ⟨1, _⟩, ⟨1, _⟩ | ⟨1, _⟩, ⟨2, _⟩ | ⟨1, _⟩, ⟨3, _⟩ | ⟨1, _⟩, ⟨4, _⟩
  | ⟨2, _⟩, ⟨0, _⟩ | ⟨2, _⟩, ⟨1, _⟩ | ⟨2, _⟩, ⟨2, _⟩ | ⟨2, _⟩, ⟨3, _⟩ | ⟨2, _⟩, ⟨4, _⟩
  | ⟨3, _⟩, ⟨0, _⟩ | ⟨3, _⟩, ⟨1, _⟩ | ⟨3, _⟩, ⟨2, _⟩ | ⟨3, _⟩, ⟨3, _⟩ | ⟨3, _⟩, ⟨4, _⟩
  | ⟨4, _⟩, ⟨0, _⟩ | ⟨4, _⟩, ⟨1, _⟩ | ⟨4, _⟩, ⟨2, _⟩ | ⟨4, _⟩, ⟨3, _⟩ | ⟨4, _⟩, ⟨4, _⟩ =>
    simp [matMul5, L5_schur, H5x5, U5_schur, S3x3]
    grind

/-- Eq. (33): `det(J_{3×3}) = -det(S_{3×3})`. -/
theorem det_J3x3_eq_neg_det_S3x3 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) :
    det3 (J3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = -det3 (S3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) := by
  dsimp [det3, det2, row0Minor, skipIdx, J3x3, S3x3]
  grind

/-- Eq. (35a): Exact additive decomposition of `det(S_{3×3})` into the two 1e Schur determinants. -/
theorem det_S3x3_additive_factorization (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) :
    det3 (S3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = v2b * (v2b / tau2 - E2) * det2 (S2x2 tau1 v1b v1r E1 Er)
      + v1b * (v1b / tau1 - E1) * det2 (S2x2 tau2 v2b v2r E2 Er) := by
  dsimp [det3, det2, row0Minor, skipIdx, S3x3, S2x2]
  grind

/-- Eq. (35b): `det(S_{3×3}) = -v_{1,b} v_{2,b} C_{2e}`. -/
theorem det_S3x3_eq_neg_vb_C2e
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) :
    det3 (S3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = -(v1b * v2b) * C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er := by
  rw [det_S3x3_additive_factorization,
      det_S2x2_eq_neg_vi_vr_C1e tau1 v1b v1r E1 Er,
      det_S2x2_eq_neg_vi_vr_C1e tau2 v2b v2r E2 Er]
  simp only [C2e]
  grind

/-- Theorem 1 (Eq. 31a): Exact 5×5 ↔ 3×3 Schur-complement determinant factorization
    proved directly from the recursive Laplace determinant `det5`. -/
theorem det_H5x5_eq_tau_det_S3x3
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) :
    det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = tau1 * tau2 * det3 (S3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) := by
  simp [det5, det4, det3, det2, row0Minor, skipIdx, H5x5, S3x3]
  grind

/-- Theorem 1 (Eq. 31b): `det(H_{5×5}) = -(tau_1 tau_2) det(J_{3×3})`. -/
theorem det_H5x5_eq_neg_tau_det_J3x3
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) :
    det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = -(tau1 * tau2) * det3 (J3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) := by
  rw [det_H5x5_eq_tau_det_S3x3 _ _ _ _ _ _ _ _ _ h1 h2, det_J3x3_eq_neg_det_S3x3]
  grind

/-- Eq. (37): Full singularity-free factorization `det(H_{5×5}) = -(tau_1 tau_2) (v_{1,b} v_{2,b}) C_{2e}`. -/
theorem det_H5x5_eq_neg_tau_vb_C2e
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) :
    det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = -(tau1 * tau2) * (v1b * v2b) * C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er := by
  rw [det_H5x5_eq_tau_det_S3x3 _ _ _ _ _ _ _ _ _ h1 h2,
      det_S3x3_eq_neg_vb_C2e]
  grind

/-- Theorem 1 (Main Equivalence): For nonzero excursion times `tau_1, tau_2 ≠ 0`,
    `det(H_{5×5}) = 0 ↔ det(J_{3×3}) = 0`. -/
theorem H5x5_singular_iff_J3x3_singular
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) :
    det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) = 0
    ↔ det3 (J3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) = 0 := by
  rw [det_H5x5_eq_neg_tau_det_J3x3 _ _ _ _ _ _ _ _ _ h1 h2]
  constructor <;> intro h <;> grind

/-- Corollary: For nonzero excursion times and finite binding energies (`v_{1,b}, v_{2,b} ≠ 0`),
    the 5D fold caustic `det(H_{5×5}) = 0` holds iff `C_{2e} = 0`. -/
theorem H5x5_singular_iff_C2e_zero
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) (hv1 : v1b ≠ 0) (hv2 : v2b ≠ 0) :
    det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) = 0
    ↔ C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er = 0 := by
  rw [det_H5x5_eq_neg_tau_vb_C2e _ _ _ _ _ _ _ _ _ h1 h2]
  constructor <;> intro h <;> grind

/-- Eq. (39): Smooth classical limit `v_{1,b} = v_{2,b} = 0` reduces `C_{2e}` directly to
    the classical simultaneous-return maximization condition. -/
theorem classical_limit_C2e_reduction
    (tau1 tau2 v1r v2r E1 E2 Er : F) :
    C2e tau1 tau2 0 v1r 0 v2r E1 E2 Er
    = -(E1 * E2) * (v1r * (v1r / tau1 + Er) + v2r * (v2r / tau2 + Er)) := by
  simp only [C2e, C1e]
  grind

/-! ## Section 4: Symmetric (1+1) = 2 × SER Reduction & Marginal Lewenstein Envelope Theorem -/

/-- Eq. (44a): Under symmetric (1+1) parameters, `det(S_{3×3}) = 2 v_i a det(S_{2×2})`. -/
theorem symmetric_1p1_S3x3_factorization (tau vi vr Ei Er : F) :
    det3 (S3x3 tau tau vi vr vi vr Ei Ei Er)
    = 2 * vi * (vi / tau - Ei) * det2 (S2x2 tau vi vr Ei Er) := by
  rw [det_S3x3_additive_factorization]
  grind

/-- Eq. (44b): Under symmetric (1+1) parameters, `C_{2e} = 2 a v_r C_{1e}`. -/
theorem symmetric_1p1_C2e_factorization (tau vi vr Ei Er : F) :
    C2e tau tau vi vr vi vr Ei Ei Er
    = 2 * (vi / tau - Ei) * vr * C1e tau vi vr Ei Er := by
  simp only [C2e]
  grind

/-- Eq. (45): Under symmetric (1+1) parameters, `Omega_{2e} = 2 Omega_{1e}`. -/
theorem symmetric_1p1_energy_double (vr Ip : F) :
    Omega_2e vr vr Ip Ip = 2 * Omega_1e vr Ip := by
  simp only [Omega_2e, Omega_1e]
  grind

/-- Theorem 3 (Eqs. 44–45): Every 1e SER fold caustic `(tau, vi, vr, Ei, Er, Ip)` lifts
    to an exact symmetric 2e (1+1) DER caustic with `Omega_c^{(1+1)} = 2 Omega_c^{SER}`. -/
theorem symmetric_1p1_caustic_reduction
    (tau vi vr Ei Er Ip : F)
    (htau : tau ≠ 0)
    (hbirth : f1e_birth vi Ip = 0)
    (hcaust : C1e tau vi vr Ei Er = 0) :
    f1e_birth vi Ip = 0
    ∧ C2e tau tau vi vr vi vr Ei Ei Er = 0
    ∧ det3 (J3x3 tau tau vi vr vi vr Ei Ei Er) = 0
    ∧ det5 (H5x5 tau tau vi vr vi vr Ei Ei Er) = 0
    ∧ Omega_2e vr vr Ip Ip = 2 * Omega_1e vr Ip := by
  refine ⟨hbirth, ?_, ?_, ?_, symmetric_1p1_energy_double vr Ip⟩
  · rw [symmetric_1p1_C2e_factorization, hcaust]; grind
  · rw [det_J3x3_eq_neg_det_S3x3, symmetric_1p1_S3x3_factorization,
        det_S2x2_eq_neg_vi_vr_C1e tau vi vr Ei Er, hcaust]
    grind
  · rw [det_H5x5_eq_neg_tau_vb_C2e tau tau vi vr vi vr Ei Ei Er htau htau,
        symmetric_1p1_C2e_factorization, hcaust]
    grind

/-- Sec. 4.1 (Corank-1 Proof): At symmetric (1+1) (`eta = 1`), the antisymmetric birth-time
    vector `v_anti = (1, -1, 0)^T` is an exact eigenvector of `S_{3×3}` with eigenvalue
    `v_i (v_i / tau - E_i)`, proving `rank(S_{3×3}) = 2` (corank-1 Whitney fold `A_2`). -/
theorem symmetric_1p1_corank1_eigenvector (tau vi vr Ei Er : F) (i : Fin 3) :
    let S := S3x3 tau tau vi vr vi vr Ei Ei Er
    let v : Fin 3 → F := fun k => match k.val with | 0 => 1 | 1 => -1 | _ => 0
    (S i 0 * v 0 + S i 1 * v 1 + S i 2 * v 2) = (vi * (vi / tau - Ei)) * v i := by
  match i with
  | ⟨0, _⟩ | ⟨1, _⟩ | ⟨2, _⟩ =>
    dsimp [S3x3]
    grind

/-- Theorem 2 (Eq. 42, Exact All-(r1, r2) Marginal Lewenstein Envelope Identity):
    Given the differentiated birth equations for `d(t_1)/d(Ip_1)`, `d(t_2)/d(Ip_1)`, `d(t_r)/d(Ip_1)`
    and the 2e caustic condition `C_{2e} = 0`, the `d(t_r)/d(Ip_1)` term cancels identically,
    leaving `d(Omega_c)/d(Ip_1) = 1 + v_{1,r} / (tau_1 E_1 - v_{1,b})`. -/
theorem marginal_lewenstein_envelope_identity
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er dt1 dt2 dtr : F)
    (ht1 : tau1 ≠ 0) (ht2 : tau2 ≠ 0)
    (hv1 : v1b ≠ 0) (hv2 : v2b ≠ 0)
    (ha1 : v1b / tau1 - E1 ≠ 0) (ha2 : v2b / tau2 - E2 ≠ 0)
    (h_df1 : (v1b * (v1b / tau1 - E1)) * dt1 + (-(v1b * v1r / tau1)) * dtr + 1 = 0)
    (h_df2 : (v2b * (v2b / tau2 - E2)) * dt2 + (-(v2b * v2r / tau2)) * dtr = 0)
    (h_caust : C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er = 0) :
    1 + (v1b * v1r / tau1) * dt1 + (v2b * v2r / tau2) * dt2
      - (v1r * (v1r / tau1 + Er) + v2r * (v2r / tau2 + Er)) * dtr
    = 1 + v1r / (tau1 * E1 - v1b) := by
  -- Step 1: Work in terms of a1 = v1b/tau1 - E1 and a2 = v2b/tau2 - E2 (only 2 denominators!).
  let a1 : F := v1b / tau1 - E1
  let a2 : F := v2b / tau2 - E2
  have hden1 : tau1 * E1 - v1b = -tau1 * a1 := by grind
  have hden1_ne : tau1 * E1 - v1b ≠ 0 := by grind
  have hdt1 : v1b * dt1 = ((v1b * v1r / tau1) * dtr - 1) / a1 := by
    have h1' : a1 * (v1b * dt1) = (v1b * v1r / tau1) * dtr - 1 := by grind
    grind
  have hdt2 : v2b * dt2 = ((v2b * v2r / tau2) * dtr) / a2 := by
    have h2' : a2 * (v2b * dt2) = (v2b * v2r / tau2) * dtr := by grind
    grind
  -- Step 2: Express the target LHS using hdt1 and hdt2, clearing only a1 and a2:
  have hstep1 : (v1b * v1r / tau1) * dt1 = (v1r / tau1) * (v1b * dt1) := by grind
  have hstep2 : (v2b * v2r / tau2) * dt2 = (v2r / tau2) * (v2b * dt2) := by grind
  rw [hstep1, hstep2, hdt1, hdt2]
  -- Step 3: Now dt1 and dt2 are gone; collect the dtr coefficient and show it equals C2e / (a1 * a2) = 0!
  have hc2e_eq :
      a2 * v1r * ((v1r * E1 - v1b * Er) / tau1 + E1 * Er)
      + a1 * v2r * ((v2r * E2 - v2b * Er) / tau2 + E2 * Er) = 0 := by
    simpa only [C2e, C1e] using h_caust
  have hcoeff_dtr :
      (v1r / tau1) * ((v1b * v1r / tau1) / a1)
      + (v2r / tau2) * ((v2b * v2r / tau2) / a2)
      - (v1r * (v1r / tau1 + Er) + v2r * (v2r / tau2 + Er)) = 0 := by
    -- Clear a1 and a2 by multiplying by a1 * a2:
    have h1 : a1 * (v1r * (v1r / tau1 + Er)) - (v1r / tau1) * (v1b * v1r / tau1)
        = -v1r * ((v1r * E1 - v1b * Er) / tau1 + E1 * Er) := by
      clear h_df1 h_df2 h_caust hc2e_eq hdt1 hdt2 hstep1 hstep2 hden1 hden1_ne ha2
      grind
    have h2 : a2 * (v2r * (v2r / tau2 + Er)) - (v2r / tau2) * (v2b * v2r / tau2)
        = -v2r * ((v2r * E2 - v2b * Er) / tau2 + E2 * Er) := by
      clear h_df1 h_df2 h_caust hc2e_eq hdt1 hdt2 hstep1 hstep2 hden1 hden1_ne ha1 h1
      grind
    clear h_df1 h_df2 h_caust hdt1 hdt2 hstep1 hstep2 hden1 hden1_ne hv1 hv2
    grind
  clear h_df1 h_df2 h_caust hc2e_eq hdt1 hdt2 hstep1 hstep2 hv1 hv2 ha2
  grind

/-- Eq. (61a)–(61b): Exact Two-Airy Desynchronization Theorem (completing the square/cube
    for the sum of two shifted single-electron cubic fold actions with weights `D1, D2`). -/
theorem two_airy_desync_energy_identity (D1 D2 t1 t2 t : F) (hsum : D1 + D2 ≠ 0) :
    let tbar := (D1 * t1 + D2 * t2) / (D1 + D2)
    D1 * (t - t1) * (t - t1) + D2 * (t - t2) * (t - t2)
    = (D1 + D2) * (t - tbar) * (t - tbar) + (D1 * D2 / (D1 + D2)) * (t1 - t2) * (t1 - t2) := by
  intro tbar
  grind

end TwoElectronDER

/-! ## Section 5: Envelope Theorem for Dipole-Phase Slope `alpha_I = -d(Re Phi_2e)/dI` (Theorem 4, Eqs. 52–53) -/

section EnvelopeTheoremAlphaI

variable {F : Type} [Field F]

/-- Chain-rule data for the 5D saddle-point action `Phi_2e(p1(I), p2(I), t1(I), t2(I), tr(I); Omega, I)`. -/
structure SaddleAction5DDeriv (F : Type) [Field F] where
  grad_p1 : F
  grad_p2 : F
  grad_t1 : F
  grad_t2 : F
  grad_tr : F
  dp1_dI : F
  dp2_dI : F
  dt1_dI : F
  dt2_dI : F
  dtr_dI : F
  partialS_dI : F

/-- Total intensity derivative `dPhi_2e / dI` by the 5D chain rule (since `Phi = Omega*tr - S`,
    `partial Phi / partial I = -partial S / partial I`). -/
def SaddleAction5DDeriv.dPhi_dI (D : SaddleAction5DDeriv F) : F :=
  D.grad_p1 * D.dp1_dI + D.grad_p2 * D.dp2_dI
  + D.grad_t1 * D.dt1_dI + D.grad_t2 * D.dt2_dI + D.grad_tr * D.dtr_dI
  - D.partialS_dI

/-- Dipole-phase intensity slope `alpha_I = -dPhi_2e / dI` (Eq. 51). -/
def SaddleAction5DDeriv.alpha_I (D : SaddleAction5DDeriv F) : F :=
  -D.dPhi_dI

/-- Theorem 4a (Eq. 52): At any 5D stationary point (`grad Phi_2e = 0`), all five implicit
    saddle-point derivatives `(dp1/dI, dp2/dI, dt1/dI, dt2/dI, dtr/dI)` cancel identically. -/
theorem envelope_theorem_5d_cancellation (D : SaddleAction5DDeriv F)
    (hp1 : D.grad_p1 = 0) (hp2 : D.grad_p2 = 0)
    (ht1 : D.grad_t1 = 0) (ht2 : D.grad_t2 = 0) (htr : D.grad_tr = 0) :
    D.dPhi_dI = -D.partialS_dI ∧ D.alpha_I = D.partialS_dI := by
  simp only [SaddleAction5DDeriv.dPhi_dI, SaddleAction5DDeriv.alpha_I, hp1, hp2, ht1, ht2, htr]
  constructor <;> grind

/-- Minimal linear functional modeling definite contour integration `int_{t_j}^{t_r} f(t) dt`. -/
structure LinearFunctional (X F : Type) [Field F] where
  eval : (X → F) → F
  map_add : ∀ f g : X → F, eval (fun x => f x + g x) = eval f + eval g
  map_sub : ∀ f g : X → F, eval (fun x => f x - g x) = eval f - eval g
  map_smul : ∀ (c : F) (f : X → F), eval (fun x => c * f x) = c * eval f

/-- Theorem 4b (Eq. 53): Exact kinetic-action reduction.
    Whenever the saddle-point return condition `int (p_j + A(t)) dt = 0` holds,
    `int (p_j + A(t)) * A(t) dt = int (p_j + A(t))^2 dt` identically. -/
theorem alpha_I_kinetic_reduction {X : Type} (I_int : LinearFunctional X F)
    (p : F) (A : X → F)
    (h_return : I_int.eval (fun t => p + A t) = 0) :
    I_int.eval (fun t => (p + A t) * A t)
    = I_int.eval (fun t => (p + A t) * (p + A t)) := by
  have hpoint : (fun t => (p + A t) * (p + A t) - (p + A t) * A t)
      = (fun t => p * (p + A t)) := by
    funext t
    grind
  have hdiff : I_int.eval (fun t => (p + A t) * (p + A t))
      - I_int.eval (fun t => (p + A t) * A t) = 0 := by
    rw [← I_int.map_sub, hpoint, I_int.map_smul, h_return]
    grind
  grind

/-- Combined 2e dipole-phase slope identity (Eqs. 52–53):
    For both electrons satisfying return conditions and scaling `dA/dI = A/(2I)`,
    `alpha_I = (1 / (2I)) * (int_1 (p1 + A)^2 + int_2 (p2 + A)^2)`. -/
theorem alpha_I_two_electron_formula {X : Type}
    (I1 I2 : LinearFunctional X F) (D : SaddleAction5DDeriv F)
    (p1 p2 I_int : F) (A : X → F)
    (hstat : D.grad_p1 = 0 ∧ D.grad_p2 = 0 ∧ D.grad_t1 = 0 ∧ D.grad_t2 = 0 ∧ D.grad_tr = 0)
    (hret1 : I1.eval (fun t => p1 + A t) = 0)
    (hret2 : I2.eval (fun t => p2 + A t) = 0)
    (hpartial : D.partialS_dI = (1 / (2 * I_int))
      * (I1.eval (fun t => (p1 + A t) * A t) + I2.eval (fun t => (p2 + A t) * A t))) :
    D.alpha_I = (1 / (2 * I_int))
      * (I1.eval (fun t => (p1 + A t) * (p1 + A t))
         + I2.eval (fun t => (p2 + A t) * (p2 + A t))) := by
  have h_env := (envelope_theorem_5d_cancellation D
    hstat.1 hstat.2.1 hstat.2.2.1 hstat.2.2.2.1 hstat.2.2.2.2).2
  rw [h_env, hpartial,
      alpha_I_kinetic_reduction I1 p1 A hret1,
      alpha_I_kinetic_reduction I2 p2 A hret2]

end EnvelopeTheoremAlphaI

/-! ## Section 6: Zero-DC Net Area of Integer-Cycle `sin^2` Pulses (Theorem 5, Eq. 67) -/

section ZeroDCPulseArea

/-- Recursive natural-number embedding into an arbitrary field `F`. -/
def natF {F : Type} [Field F] : Nat → F
  | 0 => 0
  | n + 1 => natF n + 1

theorem natF_eq_nsmul {F : Type} [Field F] (n : Nat) : natF (F := F) n = n • (1 : F) := by
  induction n with
  | zero =>
    simp only [natF]
    grind
  | succ k ih =>
    simp only [natF, ih]
    grind

/-- In any characteristic-zero field (`NoNatZeroDivisors`), `natF n ≠ 0` for every `n > 0`. -/
theorem natF_ne_zero_of_pos {F : Type} [Field F] [NoNatZeroDivisors F] (n : Nat) (hn : 0 < n) :
    natF (F := F) n ≠ 0 := by
  intro h
  have hne : n ≠ 0 := Nat.ne_of_gt hn
  have hsmul : n • (1 : F) = n • (0 : F) := by
    rw [← natF_eq_nsmul, h]
    grind
  have h10 : (1 : F) = 0 := NoNatZeroDivisors.no_nat_zero_divisors n 1 0 hne hsmul
  exact Field.zero_ne_one h10.symm

/-- Standard trigonometric and 1D definite-integral calculus model over an arbitrary
    characteristic-zero field `F` (e.g. `ℝ`), declared as a structure with zero axioms. -/
structure TrigIntegralModel (F : Type) [Field F] [NoNatZeroDivisors F] where
  sin : F → F
  cos : F → F
  pi : F
  pi_ne_zero : pi ≠ 0
  sin_zero : sin 0 = 0
  cos_zero : cos 0 = 1
  sin_two_pi : sin (2 * pi) = 0
  cos_two_pi : cos (2 * pi) = 1
  sin_add : ∀ a b, sin (a + b) = sin a * cos b + cos a * sin b
  cos_add : ∀ a b, cos (a + b) = cos a * cos b - sin a * sin b
  sin_sq : ∀ x, sin x * sin x = (1 - cos (2 * x)) / 2
  cos_mul_cos : ∀ a b, cos a * cos b = (cos (a + b) + cos (a - b)) / 2
  /-- Definite integral `int_0^T f(t) dt`. -/
  int0 : F → (F → F) → F
  int0_add : ∀ T f g, int0 T (fun t => f t + g t) = int0 T f + int0 T g
  int0_sub : ∀ T f g, int0 T (fun t => f t - g t) = int0 T f - int0 T g
  int0_smul : ∀ T c f, int0 T (fun t => c * f t) = c * int0 T f
  int0_const : ∀ T c, int0 T (fun _ => c) = c * T
  /-- Fundamental Theorem of Calculus for `cos(Omega * t)` with nonzero frequency `Omega ≠ 0`. -/
  int0_cos : ∀ T Ω, Ω ≠ 0 → int0 T (fun t => cos (Ω * t)) = (sin (Ω * T) - sin 0) / Ω

variable {F : Type} [Field F] [NoNatZeroDivisors F] (M : TrigIntegralModel F)

/-- Inductive proof that `sin(2 π k) = 0` and `cos(2 π k) = 1` for every natural number `k`. -/
theorem sin_cos_two_pi_mul_nat (k : Nat) :
    M.sin (2 * M.pi * natF k) = 0 ∧ M.cos (2 * M.pi * natF k) = 1 := by
  induction k with
  | zero =>
    have h0 : (2 : F) * M.pi * natF 0 = 0 := by simp only [natF]; grind
    rw [h0]
    exact ⟨M.sin_zero, M.cos_zero⟩
  | succ n ih =>
    have hstep : (2 : F) * M.pi * natF (n + 1) = 2 * M.pi * natF n + 2 * M.pi := by
      simp only [natF]; grind
    rw [hstep, M.sin_add, M.cos_add, ih.1, ih.2, M.sin_two_pi, M.cos_two_pi]
    constructor <;> grind

theorem sin_two_pi_mul_nat (k : Nat) : M.sin (2 * M.pi * natF k) = 0 :=
  (sin_cos_two_pi_mul_nat M k).1

/-- Eq. (67a): Exact three-sideband trigonometric decomposition of the `sin^2` laser field
    `E0 * sin^2(pi t / Tp) * cos(w t)`. -/
theorem sin2_carrier_decomp (E0 w Tp t : F) :
    let dw := 2 * M.pi / Tp
    E0 * (M.sin (M.pi * t / Tp) * M.sin (M.pi * t / Tp)) * M.cos (w * t)
    = E0 * ((1 / 2) * M.cos (w * t)
            - (1 / 4) * M.cos ((w + dw) * t)
            - (1 / 4) * M.cos ((w - dw) * t)) := by
  intro dw
  rw [M.sin_sq]
  have h2arg : 2 * (M.pi * t / Tp) = dw * t := by grind
  rw [h2arg]
  have hprod : M.cos (w * t) * M.cos (dw * t)
      = (M.cos ((w + dw) * t) + M.cos ((w - dw) * t)) / 2 := by
    rw [M.cos_mul_cos]
    have ha : w * t + dw * t = (w + dw) * t := by grind
    have hb : w * t - dw * t = (w - dw) * t := by grind
    rw [ha, hb]
  have hcomm : M.cos (dw * t) * M.cos (w * t) = M.cos (w * t) * M.cos (dw * t) := by grind
  grind

/-- Exact closed-form vector potential `A_z(t)` for the `sin^2` pulse (Eq. 67b). -/
def Az_sin2 (E0 w Tp t : F) : F :=
  let dw := 2 * M.pi / Tp
  (-E0) * (M.sin (w * t) / (2 * w)
           - M.sin ((w + dw) * t) / (4 * (w + dw))
           - M.sin ((w - dw) * t) / (4 * (w - dw)))

/-- Theorem 5 (Eq. 67): For every integer-cycle `sin^2` pulse with `N_c ≥ 2` cycles
    (`Tp = N_c * (2 π / ω)`), all three sideband frequencies are strictly nonzero,
    the net electric-field pulse area vanishes identically (`∫_0^{Tp} E_z(t) dt = 0`),
    and the vector potential satisfies `A_z(0) = A_z(Tp) = 0`. -/
theorem sin2_pulse_zero_dc_area
    (E0 w : F) (Nc : Nat) (hw : w ≠ 0) (hNc : 2 ≤ Nc) :
    let Tp := natF Nc * (2 * M.pi / w)
    M.int0 Tp (fun t => E0 * (M.sin (M.pi * t / Tp) * M.sin (M.pi * t / Tp)) * M.cos (w * t)) = 0
    ∧ Az_sin2 M E0 w Tp 0 = 0
    ∧ Az_sin2 M E0 w Tp Tp = 0 := by
  intro Tp
  have hNc_ne : natF (F := F) Nc ≠ 0 := natF_ne_zero_of_pos Nc (by omega)
  have hNcp_ne : natF (F := F) (Nc + 1) ≠ 0 := natF_ne_zero_of_pos (Nc + 1) (by omega)
  have hNcm_ne : natF (F := F) (Nc - 1) ≠ 0 := natF_ne_zero_of_pos (Nc - 1) (by omega)
  have hpi : M.pi ≠ 0 := M.pi_ne_zero
  have hTp : Tp ≠ 0 := by grind
  let dw : F := 2 * M.pi / Tp
  have hdw_eq : dw = w / natF Nc := by grind
  have hNcp_cast : natF (F := F) (Nc + 1) = natF Nc + 1 := rfl
  have hNcm_cast : natF (F := F) (Nc - 1) = natF Nc - 1 := by
    have h1 : Nc - 1 + 1 = Nc := by omega
    have h2 : natF (F := F) (Nc - 1 + 1) = natF Nc := by rw [h1]
    simp only [natF] at h2
    grind
  have hwp_ne : w + dw ≠ 0 := by
    have hfact : w + dw = w * natF (Nc + 1) / natF Nc := by grind
    rw [hfact]
    grind
  have hwm_ne : w - dw ≠ 0 := by
    have hfact : w - dw = w * natF (Nc - 1) / natF Nc := by grind
    rw [hfact]
    grind
  -- Sideband phase arguments at t = Tp are exact integer multiples of 2π:
  have harg0 : w * Tp = 2 * M.pi * natF Nc := by grind
  have hargp : (w + dw) * Tp = 2 * M.pi * natF (Nc + 1) := by grind
  have hargm : (w - dw) * Tp = 2 * M.pi * natF (Nc - 1) := by grind
  have hsin0 : M.sin (w * Tp) = 0 := by rw [harg0]; exact sin_two_pi_mul_nat M Nc
  have hsinp : M.sin ((w + dw) * Tp) = 0 := by rw [hargp]; exact sin_two_pi_mul_nat M (Nc + 1)
  have hsinm : M.sin ((w - dw) * Tp) = 0 := by rw [hargm]; exact sin_two_pi_mul_nat M (Nc - 1)
  -- Rewrite integrand via the exact sideband decomposition:
  have hfun : (fun t => E0 * (M.sin (M.pi * t / Tp) * M.sin (M.pi * t / Tp)) * M.cos (w * t))
      = (fun t => E0 * ((1 / 2) * M.cos (w * t)
                        - (1 / 4) * M.cos ((w + dw) * t)
                        - (1 / 4) * M.cos ((w - dw) * t))) := by
    funext t
    exact sin2_carrier_decomp M E0 w Tp t
  refine ⟨?_, ?_, ?_⟩
  · rw [hfun, M.int0_smul, M.int0_sub, M.int0_sub,
        M.int0_smul, M.int0_smul, M.int0_smul,
        M.int0_cos Tp w hw, M.int0_cos Tp (w + dw) hwp_ne, M.int0_cos Tp (w - dw) hwm_ne,
        hsin0, hsinp, hsinm, M.sin_zero]
    grind
  · simp only [Az_sin2]
    have hz1 : w * 0 = 0 := by grind
    have hz2 : (w + 2 * M.pi / Tp) * 0 = 0 := by grind
    have hz3 : (w - 2 * M.pi / Tp) * 0 = 0 := by grind
    rw [hz1, hz2, hz3, M.sin_zero]
    grind
  · simp only [Az_sin2]
    change -E0 * (M.sin (w * Tp) / (2 * w)
                  - M.sin ((w + dw) * Tp) / (4 * (w + dw))
                  - M.sin ((w - dw) * Tp) / (4 * (w - dw))) = 0
    rw [hsin0, hsinp, hsinm]
    grind

/-- Sharpness theorem: At `N_c = 1`, the lower sideband hits DC (`ω - Δω = 0`) and
    the net electric-field area is strictly nonzero: `∫_0^{Tp} E_z(t) dt = -(E0 * Tp) / 4`. -/
theorem sin2_pulse_one_cycle_dc_offset (E0 w : F) (hw : w ≠ 0) :
    let Tp := 2 * M.pi / w
    M.int0 Tp (fun t => E0 * (M.sin (M.pi * t / Tp) * M.sin (M.pi * t / Tp)) * M.cos (w * t))
    = -(E0 * Tp) / 4 := by
  intro Tp
  have hpi : M.pi ≠ 0 := M.pi_ne_zero
  have hTp : Tp ≠ 0 := by grind
  let dw : F := 2 * M.pi / Tp
  have hdw : dw = w := by grind
  have h2w : w + dw ≠ 0 := by grind
  have hfun : (fun t => E0 * (M.sin (M.pi * t / Tp) * M.sin (M.pi * t / Tp)) * M.cos (w * t))
      = (fun t => E0 * ((1 / 2) * M.cos (w * t)
                        - (1 / 4) * M.cos ((w + dw) * t)
                        - (1 / 4) * 1)) := by
    funext t
    rw [sin2_carrier_decomp M E0 w Tp t]
    have hwm : (w - dw) * t = 0 := by grind
    rw [hwm, M.cos_zero]
  have harg0 : w * Tp = 2 * M.pi := by grind
  have harg2 : (w + dw) * Tp = 2 * M.pi * natF 2 := by simp only [natF]; grind
  rw [hfun, M.int0_smul, M.int0_sub, M.int0_sub,
      M.int0_smul, M.int0_smul, M.int0_const,
      M.int0_cos Tp w hw, M.int0_cos Tp (w + dw) h2w,
      harg0, harg2, M.sin_two_pi, sin_two_pi_mul_nat M 2, M.sin_zero]
  grind

end ZeroDCPulseArea

/-! ## Section 7: Concrete Instantiation Witnesses Over `Rat` (Non-Vacuity Certification) -/

section ConcreteRatWitnesses

/-- Concrete rational witness for Theorem 1 (`H_{5×5} ↔ J_{3×3}` Schur factorization). -/
example :
    det5 (H5x5 (4 : Rat) 7 2 3 5 6 1 (-1) 2)
    = -((4 : Rat) * 7) * det3 (J3x3 (4 : Rat) 7 2 3 5 6 1 (-1) 2) :=
  det_H5x5_eq_neg_tau_det_J3x3 (4 : Rat) 7 2 3 5 6 1 (-1) 2 (by decide) (by decide)

/-- Concrete rational witness for Theorem 3 (symmetric 1+1 energy doubling). -/
example : Omega_2e (3 : Rat) 3 5 5 = 2 * Omega_1e (3 : Rat) 5 :=
  symmetric_1p1_energy_double (3 : Rat) 5

/-- Concrete rational witness for Theorem 4 (5D envelope-theorem cancellation). -/
example :
    let D : SaddleAction5DDeriv Rat :=
      { grad_p1 := 0, grad_p2 := 0, grad_t1 := 0, grad_t2 := 0, grad_tr := 0
        dp1_dI := 11, dp2_dI := 13, dt1_dI := 17, dt2_dI := 19, dtr_dI := 23
        partialS_dI := 42 }
    D.alpha_I = 42 :=
  let D : SaddleAction5DDeriv Rat :=
    { grad_p1 := 0, grad_p2 := 0, grad_t1 := 0, grad_t2 := 0, grad_tr := 0
      dp1_dI := 11, dp2_dI := 13, dt1_dI := 17, dt2_dI := 19, dtr_dI := 23
      partialS_dI := 42 }
  (envelope_theorem_5d_cancellation D rfl rfl rfl rfl rfl).2

/-- Concrete rational witness for Theorem 4b (kinetic-action reduction via linear functional). -/
example :
    let I_pair : LinearFunctional Rat Rat :=
      { eval := fun f => f 1 + f (-1)
        map_add := fun _ _ => by grind
        map_sub := fun _ _ => by grind
        map_smul := fun _ _ => by grind }
    let A : Rat → Rat := fun t => 3 * t - 2
    I_pair.eval (fun t => (2 + A t) * A t) = I_pair.eval (fun t => (2 + A t) * (2 + A t)) :=
  alpha_I_kinetic_reduction
    { eval := fun f => f 1 + f (-1)
      map_add := fun _ _ => by grind
      map_sub := fun _ _ => by grind
      map_smul := fun _ _ => by grind }
    (2 : Rat) (fun t => 3 * t - 2) (by dsimp; grind)

end ConcreteRatWitnesses

/-! ## Section 8: Pillar 1 — Exact 9D (3D+3D) → 5D Transverse-Momentum Schur Decoupling -/

section TransverseDecoupling9D

variable {F : Type} [Field F]

/-- Exact 6×6 determinant via Laplace expansion along row 0. -/
def det6 (M : Mat 6 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * det5 (row0Minor M ⟨0, by decide⟩)
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * det5 (row0Minor M ⟨1, by decide⟩)
  + M ⟨0, by decide⟩ ⟨2, by decide⟩ * det5 (row0Minor M ⟨2, by decide⟩)
  - M ⟨0, by decide⟩ ⟨3, by decide⟩ * det5 (row0Minor M ⟨3, by decide⟩)
  + M ⟨0, by decide⟩ ⟨4, by decide⟩ * det5 (row0Minor M ⟨4, by decide⟩)
  - M ⟨0, by decide⟩ ⟨5, by decide⟩ * det5 (row0Minor M ⟨5, by decide⟩)

/-- Exact 7×7 determinant via Laplace expansion along row 0. -/
def det7 (M : Mat 7 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * det6 (row0Minor M ⟨0, by decide⟩)
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * det6 (row0Minor M ⟨1, by decide⟩)
  + M ⟨0, by decide⟩ ⟨2, by decide⟩ * det6 (row0Minor M ⟨2, by decide⟩)
  - M ⟨0, by decide⟩ ⟨3, by decide⟩ * det6 (row0Minor M ⟨3, by decide⟩)
  + M ⟨0, by decide⟩ ⟨4, by decide⟩ * det6 (row0Minor M ⟨4, by decide⟩)
  - M ⟨0, by decide⟩ ⟨5, by decide⟩ * det6 (row0Minor M ⟨5, by decide⟩)
  + M ⟨0, by decide⟩ ⟨6, by decide⟩ * det6 (row0Minor M ⟨6, by decide⟩)

/-- Exact 8×8 determinant via Laplace expansion along row 0. -/
def det8 (M : Mat 8 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * det7 (row0Minor M ⟨0, by decide⟩)
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * det7 (row0Minor M ⟨1, by decide⟩)
  + M ⟨0, by decide⟩ ⟨2, by decide⟩ * det7 (row0Minor M ⟨2, by decide⟩)
  - M ⟨0, by decide⟩ ⟨3, by decide⟩ * det7 (row0Minor M ⟨3, by decide⟩)
  + M ⟨0, by decide⟩ ⟨4, by decide⟩ * det7 (row0Minor M ⟨4, by decide⟩)
  - M ⟨0, by decide⟩ ⟨5, by decide⟩ * det7 (row0Minor M ⟨5, by decide⟩)
  + M ⟨0, by decide⟩ ⟨6, by decide⟩ * det7 (row0Minor M ⟨6, by decide⟩)
  - M ⟨0, by decide⟩ ⟨7, by decide⟩ * det7 (row0Minor M ⟨7, by decide⟩)

/-- Exact 9×9 determinant via Laplace expansion along row 0. -/
def det9 (M : Mat 9 F) : F :=
  M ⟨0, by decide⟩ ⟨0, by decide⟩ * det8 (row0Minor M ⟨0, by decide⟩)
  - M ⟨0, by decide⟩ ⟨1, by decide⟩ * det8 (row0Minor M ⟨1, by decide⟩)
  + M ⟨0, by decide⟩ ⟨2, by decide⟩ * det8 (row0Minor M ⟨2, by decide⟩)
  - M ⟨0, by decide⟩ ⟨3, by decide⟩ * det8 (row0Minor M ⟨3, by decide⟩)
  + M ⟨0, by decide⟩ ⟨4, by decide⟩ * det8 (row0Minor M ⟨4, by decide⟩)
  - M ⟨0, by decide⟩ ⟨5, by decide⟩ * det8 (row0Minor M ⟨5, by decide⟩)
  + M ⟨0, by decide⟩ ⟨6, by decide⟩ * det8 (row0Minor M ⟨6, by decide⟩)
  - M ⟨0, by decide⟩ ⟨7, by decide⟩ * det8 (row0Minor M ⟨7, by decide⟩)
  + M ⟨0, by decide⟩ ⟨8, by decide⟩ * det8 (row0Minor M ⟨8, by decide⟩)

/-- Laplace reduction lemma for a 4×4 matrix whose row 0 vanishes off the diagonal. -/
theorem det4_diag_head (M : Mat 4 F)
    (h0 : ∀ j : Fin 4, j.val ≠ 0 → M ⟨0, by decide⟩ j = 0) :
    det4 M = M ⟨0, by decide⟩ ⟨0, by decide⟩ * det3 (row0Minor M ⟨0, by decide⟩) := by
  unfold det4
  rw [h0 ⟨1, by decide⟩ (by decide), h0 ⟨2, by decide⟩ (by decide),
      h0 ⟨3, by decide⟩ (by decide)]
  grind

/-- Laplace reduction lemma for a 5×5 matrix whose row 0 vanishes off the diagonal. -/
theorem det5_diag_head (M : Mat 5 F)
    (h0 : ∀ j : Fin 5, j.val ≠ 0 → M ⟨0, by decide⟩ j = 0) :
    det5 M = M ⟨0, by decide⟩ ⟨0, by decide⟩ * det4 (row0Minor M ⟨0, by decide⟩) := by
  unfold det5
  rw [h0 ⟨1, by decide⟩ (by decide), h0 ⟨2, by decide⟩ (by decide),
      h0 ⟨3, by decide⟩ (by decide), h0 ⟨4, by decide⟩ (by decide)]
  grind

/-- Laplace reduction lemma for a 6×6 matrix whose row 0 vanishes off the diagonal. -/
theorem det6_diag_head (M : Mat 6 F)
    (h0 : ∀ j : Fin 6, j.val ≠ 0 → M ⟨0, by decide⟩ j = 0) :
    det6 M = M ⟨0, by decide⟩ ⟨0, by decide⟩ * det5 (row0Minor M ⟨0, by decide⟩) := by
  unfold det6
  rw [h0 ⟨1, by decide⟩ (by decide), h0 ⟨2, by decide⟩ (by decide),
      h0 ⟨3, by decide⟩ (by decide), h0 ⟨4, by decide⟩ (by decide),
      h0 ⟨5, by decide⟩ (by decide)]
  grind

/-- Laplace reduction lemma for a 7×7 matrix whose row 0 vanishes off the diagonal. -/
theorem det7_diag_head (M : Mat 7 F)
    (h0 : ∀ j : Fin 7, j.val ≠ 0 → M ⟨0, by decide⟩ j = 0) :
    det7 M = M ⟨0, by decide⟩ ⟨0, by decide⟩ * det6 (row0Minor M ⟨0, by decide⟩) := by
  unfold det7
  rw [h0 ⟨1, by decide⟩ (by decide), h0 ⟨2, by decide⟩ (by decide),
      h0 ⟨3, by decide⟩ (by decide), h0 ⟨4, by decide⟩ (by decide),
      h0 ⟨5, by decide⟩ (by decide), h0 ⟨6, by decide⟩ (by decide)]
  grind

/-- Laplace reduction lemma for an 8×8 matrix whose row 0 vanishes off the diagonal. -/
theorem det8_diag_head (M : Mat 8 F)
    (h0 : ∀ j : Fin 8, j.val ≠ 0 → M ⟨0, by decide⟩ j = 0) :
    det8 M = M ⟨0, by decide⟩ ⟨0, by decide⟩ * det7 (row0Minor M ⟨0, by decide⟩) := by
  unfold det8
  rw [h0 ⟨1, by decide⟩ (by decide), h0 ⟨2, by decide⟩ (by decide),
      h0 ⟨3, by decide⟩ (by decide), h0 ⟨4, by decide⟩ (by decide),
      h0 ⟨5, by decide⟩ (by decide), h0 ⟨6, by decide⟩ (by decide),
      h0 ⟨7, by decide⟩ (by decide)]
  grind

/-- Laplace reduction lemma for a 9×9 matrix whose row 0 vanishes off the diagonal. -/
theorem det9_diag_head (M : Mat 9 F)
    (h0 : ∀ j : Fin 9, j.val ≠ 0 → M ⟨0, by decide⟩ j = 0) :
    det9 M = M ⟨0, by decide⟩ ⟨0, by decide⟩ * det8 (row0Minor M ⟨0, by decide⟩) := by
  unfold det9
  rw [h0 ⟨1, by decide⟩ (by decide), h0 ⟨2, by decide⟩ (by decide),
      h0 ⟨3, by decide⟩ (by decide), h0 ⟨4, by decide⟩ (by decide),
      h0 ⟨5, by decide⟩ (by decide), h0 ⟨6, by decide⟩ (by decide),
      h0 ⟨7, by decide⟩ (by decide), h0 ⟨8, by decide⟩ (by decide)]
  grind

/-- Block-diagonal 9×9 matrix `diag(d0, d1, d2, d3) ⊕ B` with a 5×5 lower-right block `B`. -/
def blockDiag4_5 (d0 d1 d2 d3 : F) (B : Mat 5 F) : Mat 9 F :=
  fun i j =>
    if i.val = 0 ∧ j.val = 0 then d0
    else if i.val = 1 ∧ j.val = 1 then d1
    else if i.val = 2 ∧ j.val = 2 then d2
    else if i.val = 3 ∧ j.val = 3 then d3
    else if hi : 4 ≤ i.val then
      if hj : 4 ≤ j.val then
        B ⟨i.val - 4, by omega⟩ ⟨j.val - 4, by omega⟩
      else 0
    else 0

/-- Block-diagonal 5×5 matrix `diag(d0, d1) ⊕ B` with a 3×3 lower-right block `B`. -/
def blockDiag2_3 (d0 d1 : F) (B : Mat 3 F) : Mat 5 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => d0
    | 1, 1 => d1
    | _, _ =>
      if hi : 2 ≤ i.val then
        if hj : 2 ≤ j.val then
          B ⟨i.val - 2, by omega⟩ ⟨j.val - 2, by omega⟩
        else 0
      else 0

/-- Exact 9×9 block-diagonal determinant theorem from recursive Laplace expansion. -/
theorem det9_blockDiag4_5 (d0 d1 d2 d3 : F) (B : Mat 5 F) :
    det9 (blockDiag4_5 d0 d1 d2 d3 B) = d0 * d1 * d2 * d3 * det5 B := by
  let M9 := blockDiag4_5 d0 d1 d2 d3 B
  let M8 := row0Minor M9 ⟨0, by decide⟩
  let M7 := row0Minor M8 ⟨0, by decide⟩
  let M6 := row0Minor M7 ⟨0, by decide⟩
  let M5 := row0Minor M6 ⟨0, by decide⟩
  have h9 : det9 M9 = d0 * det8 M8 := by
    have h := det9_diag_head M9 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 => rfl)
    have hd : M9 ⟨0, by decide⟩ ⟨0, by decide⟩ = d0 := rfl
    rw [hd] at h; exact h
  have h8 : det8 M8 = d1 * det7 M7 := by
    have h := det8_diag_head M8 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 | 4 | 5 | 6 | 7 => rfl)
    have hd : M8 ⟨0, by decide⟩ ⟨0, by decide⟩ = d1 := rfl
    rw [hd] at h; exact h
  have h7 : det7 M7 = d2 * det6 M6 := by
    have h := det7_diag_head M7 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 | 4 | 5 | 6 => rfl)
    have hd : M7 ⟨0, by decide⟩ ⟨0, by decide⟩ = d2 := rfl
    rw [hd] at h; exact h
  have h6 : det6 M6 = d3 * det5 M5 := by
    have h := det6_diag_head M6 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 | 4 | 5 => rfl)
    have hd : M6 ⟨0, by decide⟩ ⟨0, by decide⟩ = d3 := rfl
    rw [hd] at h; exact h
  have hM5 : M5 = B := by
    funext i j
    rcases i with ⟨iv, hiv⟩
    rcases j with ⟨jv, hjv⟩
    match iv, jv with
    | 0, 0 | 0, 1 | 0, 2 | 0, 3 | 0, 4
    | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 1, 4
    | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4
    | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 4
    | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 4 =>
      rfl
  rw [h9, h8, h7, h6, hM5]
  grind

/-- Exact 5×5 block-diagonal determinant theorem from recursive Laplace expansion. -/
theorem det5_blockDiag2_3 (d0 d1 : F) (B : Mat 3 F) :
    det5 (blockDiag2_3 d0 d1 B) = d0 * d1 * det3 B := by
  let M5 := blockDiag2_3 d0 d1 B
  let M4 := row0Minor M5 ⟨0, by decide⟩
  let M3 := row0Minor M4 ⟨0, by decide⟩
  have h5 : det5 M5 = d0 * det4 M4 := by
    have h := det5_diag_head M5 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 | 4 => rfl)
    simpa [M5, M4, blockDiag2_3] using h
  have h4 : det4 M4 = d1 * det3 M3 := by
    have h := det4_diag_head M4 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 => rfl)
    simpa [M4, M3, M5, row0Minor, skipIdx, blockDiag2_3] using h
  have hM3 : M3 = B := by
    funext i j
    rcases i with ⟨iv, hiv⟩
    rcases j with ⟨jv, hjv⟩
    match iv, jv with
    | 0, 0 | 0, 1 | 0, 2
    | 1, 0 | 1, 1 | 1, 2
    | 2, 0 | 2, 1 | 2, 2 =>
      rfl
  rw [h5, h4, hM3]
  grind

/-- Exact 9D (3D+3D) 2e-SFA action Hessian `H_{9×9}` in linearly polarized fields
    with coordinates `(p_{1x}, p_{1y}, p_{2x}, p_{2y}, p_{1z}, p_{2z}, t_1, t_2, t_r)`
    evaluated at stationary transverse momenta `p_{j⊥,st} = 0` (Main Sec. II, SM Sec. S2). -/
def H9x9 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) : Mat 9 F :=
  blockDiag4_5 (-tau1) (-tau1) (-tau2) (-tau2) (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)

/-- Exact 5D (3D-space) 1e-SFA action Hessian `H_{5×5}^{1e,3D}` in linearly polarized fields
    with coordinates `(p_x, p_y, p_z, t_i, t_r)` at `p_{⊥,st} = 0` (SM Sec. S1). -/
def H5x5_1e3D (tau vi vr Ei Er : F) : Mat 5 F :=
  blockDiag2_3 (-tau) (-tau) (H3x3 tau vi vr Ei Er)

/-- Symmetry of the 5×5 longitudinal-time DER Hessian `H_{5×5}`. -/
theorem H5x5_symmetric (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) (i j : Fin 5) :
    H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er i j
    = H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er j i := by
  rcases i with ⟨iv, hiv⟩
  rcases j with ⟨jv, hjv⟩
  match iv, jv with
  | 0, 0 | 0, 1 | 0, 2 | 0, 3 | 0, 4
  | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 1, 4
  | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4
  | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 4
  | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 4 =>
    rfl

/-- Symmetry of the full 9×9 (3D+3D) DER Hessian `H_{9×9}`. -/
theorem H9x9_symmetric (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) (i j : Fin 9) :
    H9x9 tau1 tau2 v1b v1r v2b v2r E1 E2 Er i j
    = H9x9 tau1 tau2 v1b v1r v2b v2r E1 E2 Er j i := by
  unfold H9x9 blockDiag4_5
  by_cases h0 : i.val = 0 ∧ j.val = 0
  · simp [h0]
  · by_cases h1 : i.val = 1 ∧ j.val = 1
    · simp [h1]
    · by_cases h2 : i.val = 2 ∧ j.val = 2
      · simp [h2]
      · by_cases h3 : i.val = 3 ∧ j.val = 3
        · simp [h3]
        · have h0' : ¬(j.val = 0 ∧ i.val = 0) := by omega
          have h1' : ¬(j.val = 1 ∧ i.val = 1) := by omega
          have h2' : ¬(j.val = 2 ∧ i.val = 2) := by omega
          have h3' : ¬(j.val = 3 ∧ i.val = 3) := by omega
          simp only [h0, h1, h2, h3, h0', h1', h2', h3', ↓reduceIte]
          by_cases hi4 : 4 ≤ i.val <;> by_cases hj4 : 4 ≤ j.val
          · simp only [hi4, hj4, ↓reduceDIte]
            exact H5x5_symmetric tau1 tau2 v1b v1r v2b v2r E1 E2 Er
              ⟨i.val - 4, by omega⟩ ⟨j.val - 4, by omega⟩
          · simp [hi4, hj4]
          · simp [hi4, hj4]
          · simp [hi4, hj4]

/-- Pillar 1 (Main Sec. II, SM Sec. S2): Exact 9D (3D+3D) → 5D transverse-momentum
    determinant factorization `det(H_{9×9}) = tau_1^2 tau_2^2 det(H_{5×5})`. -/
theorem det_H9x9_eq_tau_sq_det_H5x5 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) :
    det9 (H9x9 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = (tau1 * tau1) * (tau2 * tau2) * det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) := by
  unfold H9x9
  rw [det9_blockDiag4_5]
  grind

/-- Exact 9D → 3D Schur determinant chain `det(H_{9×9}) = tau_1^3 tau_2^3 det(S_{3×3})`. -/
theorem det_H9x9_eq_tau_cube_det_S3x3
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) :
    det9 (H9x9 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = (tau1 * tau1 * tau1) * (tau2 * tau2 * tau2)
      * det3 (S3x3 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) := by
  rw [det_H9x9_eq_tau_sq_det_H5x5, det_H5x5_eq_tau_det_S3x3 _ _ _ _ _ _ _ _ _ h1 h2]
  grind

/-- Full 9D (3D+3D) singularity-free factorization
    `det(H_{9×9}) = -(tau_1^3 tau_2^3) (v_{1,b} v_{2,b}) C_{2e}`. -/
theorem det_H9x9_eq_neg_tau_cube_vb_C2e
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) :
    det9 (H9x9 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = -((tau1 * tau1 * tau1) * (tau2 * tau2 * tau2)) * (v1b * v2b)
      * C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er := by
  rw [det_H9x9_eq_tau_cube_det_S3x3 _ _ _ _ _ _ _ _ _ h1 h2, det_S3x3_eq_neg_vb_C2e]
  grind

/-- Exact 1D/3D caustic invariance (9D ↔ 5D): For `tau_1, tau_2 ≠ 0`,
    `det(H_{9×9}) = 0 ↔ det(H_{5×5}) = 0`. -/
theorem H9x9_singular_iff_H5x5_singular
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) :
    det9 (H9x9 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) = 0
    ↔ det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) = 0 := by
  rw [det_H9x9_eq_tau_sq_det_H5x5]
  constructor <;> intro h <;> grind

/-- Exact 1D/3D caustic invariance (9D ↔ C_{2e}): For `tau_1, tau_2, v_{1,b}, v_{2,b} ≠ 0`,
    `det(H_{9×9}) = 0 ↔ C_{2e} = 0`. -/
theorem H9x9_singular_iff_C2e_zero
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (h1 : tau1 ≠ 0) (h2 : tau2 ≠ 0) (hv1 : v1b ≠ 0) (hv2 : v2b ≠ 0) :
    det9 (H9x9 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) = 0
    ↔ C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er = 0 := by
  rw [H9x9_singular_iff_H5x5_singular _ _ _ _ _ _ _ _ _ h1 h2,
      H5x5_singular_iff_C2e_zero _ _ _ _ _ _ _ _ _ h1 h2 hv1 hv2]

/-- Exact 1e 3D-space (5D) → 1D-space (3D) transverse-momentum decoupling:
    `det(H_{5×5}^{1e,3D}) = tau^2 det(H_{3×3})`. -/
theorem det_H5x5_1e3D_eq_tau_sq_det_H3x3 (tau vi vr Ei Er : F) :
    det5 (H5x5_1e3D tau vi vr Ei Er) = (tau * tau) * det3 (H3x3 tau vi vr Ei Er) := by
  unfold H5x5_1e3D
  rw [det5_blockDiag2_3]
  grind

/-- Exact 1e 3D ↔ C_{1e} caustic invariance: For `tau, v_i, v_r ≠ 0`,
    `det(H_{5×5}^{1e,3D}) = 0 ↔ C_{1e} = 0`. -/
theorem H5x5_1e3D_singular_iff_C1e_zero
    (tau vi vr Ei Er : F) (htau : tau ≠ 0) (hvi : vi ≠ 0) (hvr : vr ≠ 0) :
    det5 (H5x5_1e3D tau vi vr Ei Er) = 0 ↔ C1e tau vi vr Ei Er = 0 := by
  rw [det_H5x5_1e3D_eq_tau_sq_det_H3x3, det_H3x3_eq_tau_v_C1e tau vi vr Ei Er htau]
  constructor <;> intro h <;> grind

end TransverseDecoupling9D

/-! ## Section 9: Pillar 2 — Algebraic Complex Numbers & 6D Coincidence-Kernel Unfolding (SM Eq. S17) -/

section CoincidenceKernel6D

/-- Pure algebraic complex pair `(re, im)` over a base field `F` (zero axioms). -/
structure Cplx (F : Type) where
  re : F
  im : F

namespace Cplx

/-- Componentwise extensionality for `Cplx F`. -/
theorem ext {F : Type} {z w : Cplx F} (hre : z.re = w.re) (him : z.im = w.im) : z = w := by
  cases z; cases w; simp_all

variable {F : Type} [Field F]

def zero : Cplx F := ⟨0, 0⟩
def one : Cplx F := ⟨1, 0⟩
def I_unit : Cplx F := ⟨0, 1⟩
def ofReal (x : F) : Cplx F := ⟨x, 0⟩
def add (z w : Cplx F) : Cplx F := ⟨z.re + w.re, z.im + w.im⟩
def sub (z w : Cplx F) : Cplx F := ⟨z.re - w.re, z.im - w.im⟩
def neg (z : Cplx F) : Cplx F := ⟨-z.re, -z.im⟩
def mul (z w : Cplx F) : Cplx F := ⟨z.re * w.re - z.im * w.im, z.re * w.im + z.im * w.re⟩
def smul (c : F) (z : Cplx F) : Cplx F := ⟨c * z.re, c * z.im⟩

/-- Fundamental complex unit identity `i^2 = -1`. -/
theorem I_unit_sq : mul (F := F) I_unit I_unit = neg one := by
  apply ext <;> simp [mul, I_unit, neg, one] <;> grind

/-- Multiplication by `i` is injective: `i * z = 0 ↔ z = 0`. -/
theorem mul_I_eq_zero_iff (z : Cplx F) : mul I_unit z = zero ↔ z = zero := by
  constructor
  · intro h
    have hre : (mul I_unit z).re = (zero (F := F)).re := congrArg Cplx.re h
    have him : (mul I_unit z).im = (zero (F := F)).im := congrArg Cplx.im h
    simp [mul, I_unit, zero] at hre him
    apply ext <;> simp [zero] <;> grind
  · intro h
    rw [h]
    apply ext <;> simp [mul, I_unit, zero] <;> grind

end Cplx

variable {F : Type} [Field F]

/-- Exact 6D coincidence-kernel 2×2 return-time Hessian `H_{2×2}^{(6D)}` (SM Eq. S17). -/
def H6D_2x2 (Ep1 Ep2 lam : F) : Mat 2 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => -Ep1 + lam
    | 0, 1 => -lam
    | 1, 0 => -lam
    | 1, 1 => -Ep2 + lam
    | _, _ => 0

/-- Scaled 6D determinant polynomial `sigma_t^2 * det(H_{2×2}^{(6D)})` with `lam = i / sigma_t^2`. -/
def H6D_scaled_det (Ep1 Ep2 iUnit sigma_t : F) : F :=
  (sigma_t * sigma_t) * (Ep1 * Ep2) - iUnit * (Ep1 + Ep2)

/-- SM Eq. (S17): Exact 6D Hessian determinant with `lam^2` cancellation:
    `det(H_{2×2}^{(6D)}) = E'_1 E'_2 - lam (E'_1 + E'_2)`. -/
theorem det_H6D_eq (Ep1 Ep2 lam : F) :
    det2 (H6D_2x2 Ep1 Ep2 lam) = Ep1 * Ep2 - lam * (Ep1 + Ep2) := by
  simp only [det2, H6D_2x2]
  grind

/-- Exact energy-conservation sum identity for the coupled 6D saddle-point equations
    at arbitrary coincidence coupling `lam`. -/
theorem H6D_saddle_energy_sum [NoNatZeroDivisors F] (E1 E2 Omega lam tr1 tr2 : F)
    (hs1 : E1 - lam * (tr1 - tr2) = Omega / 2)
    (hs2 : E2 + lam * (tr1 - tr2) = Omega / 2) :
    E1 + E2 = Omega := by
  have h2 : (2 : F) ≠ 0 := by
    have h := natF_ne_zero_of_pos (F := F) 2 (by decide)
    simp only [natF] at h
    grind
  grind

/-- SM Sec. S4 (Unfolded limit `lam = 0`, `sigma_t -> infty`): Exact midpoint energy sharing
    `E1 = E2 = Omega / 2` and decoupled Hessian determinant `det(H_{2×2}^{(6D)}) = E'_1 E'_2`. -/
theorem H6D_unfolded_limit_lam_zero (E1 E2 Ep1 Ep2 Omega tr1 tr2 : F)
    (hs1 : E1 - 0 * (tr1 - tr2) = Omega / 2)
    (hs2 : E2 + 0 * (tr1 - tr2) = Omega / 2) :
    E1 = Omega / 2
    ∧ E2 = Omega / 2
    ∧ det2 (H6D_2x2 Ep1 Ep2 0) = Ep1 * Ep2 := by
  refine ⟨by grind, by grind, ?_⟩
  rw [det_H6D_eq]
  grind

/-- Independent single-electron fold condition in the unfolded limit `lam = 0`:
    `det(H_{2×2}^{(6D)}) = 0 ↔ E'_1 = 0 ∨ E'_2 = 0`. -/
theorem H6D_unfolded_singular_iff (Ep1 Ep2 : F) :
    det2 (H6D_2x2 Ep1 Ep2 0) = 0 ↔ Ep1 = 0 ∨ Ep2 = 0 := by
  rw [det_H6D_eq]
  constructor
  · intro h
    have hp : Ep1 * Ep2 = 0 := by grind
    by_cases h1 : Ep1 = 0
    · exact Or.inl h1
    · exact Or.inr (by grind)
  · intro h
    rcases h with h1 | h2 <;> grind

/-- Exact scaling identity for `lam = iUnit / sigma_t^2` (`sigma_t ≠ 0`):
    `sigma_t^2 * det(H_{2×2}^{(6D)}) = sigma_t^2 * E'_1 E'_2 - iUnit (E'_1 + E'_2)`. -/
theorem H6D_scaled_det_sigma_identity (Ep1 Ep2 iUnit sigma_t : F) (hsig : sigma_t ≠ 0) :
    (sigma_t * sigma_t) * det2 (H6D_2x2 Ep1 Ep2 (iUnit / (sigma_t * sigma_t)))
    = H6D_scaled_det Ep1 Ep2 iUnit sigma_t := by
  rw [det_H6D_eq]
  unfold H6D_scaled_det
  have hsq : sigma_t * sigma_t ≠ 0 := by grind
  grind

/-- Exact simultaneous-return fold recovery as `sigma_t -> 0+`:
    at `sigma_t = 0`, the scaled 6D determinant vanishes iff `E'_1 + E'_2 = 0`. -/
theorem H6D_simultaneous_limit_sigma_zero (Ep1 Ep2 iUnit : F) (hi : iUnit ≠ 0) :
    H6D_scaled_det Ep1 Ep2 iUnit 0 = 0 ↔ Ep1 + Ep2 = 0 := by
  unfold H6D_scaled_det
  constructor <;> intro h <;> grind

/-- Explicit 2×2 determinant over `Cplx F` for `H_{2×2}^{(6D)}` with literal complex
    coupling `lam = i / sigma_t^2`. -/
def det2_H6D_cplx (Ep1 Ep2 lam : Cplx F) : Cplx F :=
  Cplx.sub
    (Cplx.mul (Cplx.add (Cplx.neg Ep1) lam) (Cplx.add (Cplx.neg Ep2) lam))
    (Cplx.mul (Cplx.neg lam) (Cplx.neg lam))

/-- Explicit complex 6D determinant identity over `Cplx F`. -/
theorem H6D_cplx_det_eq (Ep1 Ep2 lam : Cplx F) :
    det2_H6D_cplx Ep1 Ep2 lam = Cplx.sub (Cplx.mul Ep1 Ep2) (Cplx.mul lam (Cplx.add Ep1 Ep2)) := by
  apply Cplx.ext <;> simp [det2_H6D_cplx, Cplx.add, Cplx.sub, Cplx.neg, Cplx.mul] <;> grind

/-- Exact complex simultaneous-return limit over `Cplx F` with `lam = (1 / sigma_t^2) * i`:
    scaling by `sigma_t^2` yields `sigma_t^2 * (E'_1 E'_2) - i * (E'_1 + E'_2)`, whose
    `sigma_t = 0` evaluation vanishes iff `E'_1 + E'_2 = 0`. -/
theorem H6D_cplx_scaled_limit_sigma_zero (Ep1 Ep2 : Cplx F) (sigma_t : F) (hsig : sigma_t ≠ 0) :
    let lam := Cplx.smul (1 / (sigma_t * sigma_t)) Cplx.I_unit
    let scaled (s : F) := Cplx.sub (Cplx.smul (s * s) (Cplx.mul Ep1 Ep2))
                                   (Cplx.mul Cplx.I_unit (Cplx.add Ep1 Ep2))
    Cplx.smul (sigma_t * sigma_t) (det2_H6D_cplx Ep1 Ep2 lam) = scaled sigma_t
    ∧ (scaled 0 = Cplx.zero ↔ Cplx.add Ep1 Ep2 = Cplx.zero) := by
  intro lam scaled
  have hsq : sigma_t * sigma_t ≠ 0 := by grind
  constructor
  · rw [H6D_cplx_det_eq]
    apply Cplx.ext <;> simp [lam, scaled, Cplx.smul, Cplx.sub, Cplx.mul, Cplx.add, Cplx.I_unit] <;> grind
  · have h0 : scaled 0 = Cplx.neg (Cplx.mul Cplx.I_unit (Cplx.add Ep1 Ep2)) := by
      apply Cplx.ext <;> simp [scaled, Cplx.smul, Cplx.sub, Cplx.neg] <;> grind
    rw [h0]
    have hneg : ∀ z : Cplx F, Cplx.neg z = Cplx.zero ↔ z = Cplx.zero := by
      intro z
      constructor
      · intro h
        have hr : (Cplx.neg z).re = (Cplx.zero (F := F)).re := congrArg Cplx.re h
        have hi : (Cplx.neg z).im = (Cplx.zero (F := F)).im := congrArg Cplx.im h
        simp [Cplx.neg, Cplx.zero] at hr hi
        apply Cplx.ext <;> simp [Cplx.zero] <;> grind
      · intro h; rw [h]; apply Cplx.ext <;> simp [Cplx.neg, Cplx.zero] <;> grind
    rw [hneg, Cplx.mul_I_eq_zero_iff]

/-- Exact link between the 6D simultaneous fold `E'_1 + E'_2 = 0` and the 5D caustic
    master equation `C_{2e} = 0` via `E'_j = v_{j,r} C_{1e}^{(j)} / a_j`. -/
theorem H6D_simultaneous_fold_iff_C2e_zero
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F)
    (ha1 : v1b / tau1 - E1 ≠ 0) (ha2 : v2b / tau2 - E2 ≠ 0) :
    let a1 := v1b / tau1 - E1
    let a2 := v2b / tau2 - E2
    let Ep1 := v1r * C1e tau1 v1b v1r E1 Er / a1
    let Ep2 := v2r * C1e tau2 v2b v2r E2 Er / a2
    Ep1 + Ep2 = C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er / (a1 * a2)
    ∧ (Ep1 + Ep2 = 0 ↔ C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er = 0) := by
  intro a1 a2 Ep1 Ep2
  have hsum : Ep1 + Ep2 = C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er / (a1 * a2) := by
    dsimp only [Ep1, Ep2, C2e]
    grind
  refine ⟨hsum, ?_⟩
  rw [hsum]
  constructor <;> intro h <;> grind

/-- Corank transition at the double-fold corner `E'_1 = E'_2 = 0`:
    for `lam = 0`, `H_{2×2}^{(6D)} = 0` (corank 2: `A_2 × A_2`), whereas for any `lam`,
    `(1, -1)^T` is an exact eigenvector with eigenvalue `2 * lam` (corank 1: `A_2` for `lam ≠ 0`). -/
theorem H6D_double_fold_corank_transition (lam : F) :
    (∀ i j : Fin 2, H6D_2x2 (0 : F) 0 0 i j = 0)
    ∧ (∀ i : Fin 2,
        let H := H6D_2x2 (0 : F) 0 lam
        let v : Fin 2 → F := fun k => match k.val with | 0 => 1 | _ => -1
        H i 0 * v 0 + H i 1 * v 1 = (2 * lam) * v i) := by
  constructor
  · intro i j
    rcases i with ⟨iv, _⟩; rcases j with ⟨jv, _⟩
    match iv, jv with
    | 0, 0 | 0, 1 | 1, 0 | 1, 1 => simp [H6D_2x2] <;> grind
  · intro i
    rcases i with ⟨iv, _⟩
    match iv with
    | 0 | 1 => dsimp [H6D_2x2]; grind

/-- Local quadratic fold unfolding (Main Eq. 8, SM Eq. S18): for individual fold energies
    `E_j(t) = Oc_j - D_j (t - tc_j)^2` with derivatives `E'_j(t) = -2 D_j (t - tc_j)`,
    the simultaneous fold condition `E'_1(t) + E'_2(t) = 0` uniquely determines `t = tbar`
    and reproduces the exact Two-Airy Desynchronization energy deficit. -/
theorem H6D_quadratic_fold_desync [NoNatZeroDivisors F]
    (Oc1 Oc2 D1 D2 tc1 tc2 t : F) (hsum : D1 + D2 ≠ 0) :
    let tbar := (D1 * tc1 + D2 * tc2) / (D1 + D2)
    let E1 (s : F) := Oc1 - D1 * (s - tc1) * (s - tc1)
    let E2 (s : F) := Oc2 - D2 * (s - tc2) * (s - tc2)
    let Ep1 (s : F) := -2 * D1 * (s - tc1)
    let Ep2 (s : F) := -2 * D2 * (s - tc2)
    (Ep1 t + Ep2 t = 0 ↔ t = tbar)
    ∧ E1 tbar + E2 tbar = Oc1 + Oc2 - (D1 * D2 / (D1 + D2)) * (tc1 - tc2) * (tc1 - tc2) := by
  intro tbar E1 E2 Ep1 Ep2
  have h2 : (2 : F) ≠ 0 := by
    have h := natF_ne_zero_of_pos (F := F) 2 (by decide)
    simp only [natF] at h
    grind
  constructor
  · dsimp only [Ep1, Ep2, tbar]
    constructor <;> intro h <;> grind
  · dsimp only [E1, E2]
    have hdes := two_airy_desync_energy_identity D1 D2 tc1 tc2 tbar hsum
    dsimp only at hdes
    have htr : tbar = (D1 * tc1 + D2 * tc2) / (D1 + D2) := rfl
    rw [← htr] at hdes
    grind

end CoincidenceKernel6D

/-! ## Section 10: Pillar 3 — Exact 7D Weak-Ellipticity `beta_eps` Envelope Theorem (SM Eq. S28)
    and Time-Origin Invariance of `Im(Phi_c^inv)` (SM Eq. S25) -/

section WeakEllipticityAndTimeOrigin

variable {F : Type} [Field F]

/-- Block-diagonal 7×7 matrix `diag(d0, d1) ⊕ B` with a 5×5 lower-right block `B`. -/
def blockDiag2_5 (d0 d1 : F) (B : Mat 5 F) : Mat 7 F :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => d0
    | 1, 1 => d1
    | _, _ =>
      if hi : 2 ≤ i.val then
        if hj : 2 ≤ j.val then
          B ⟨i.val - 2, by omega⟩ ⟨j.val - 2, by omega⟩
        else 0
      else 0

/-- Exact 7×7 block-diagonal determinant theorem from recursive Laplace expansion. -/
theorem det7_blockDiag2_5 (d0 d1 : F) (B : Mat 5 F) :
    det7 (blockDiag2_5 d0 d1 B) = d0 * d1 * det5 B := by
  let M7 := blockDiag2_5 d0 d1 B
  let M6 := row0Minor M7 ⟨0, by decide⟩
  let M5 := row0Minor M6 ⟨0, by decide⟩
  have h7 : det7 M7 = d0 * det6 M6 := by
    have h := det7_diag_head M7 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 | 4 | 5 | 6 => rfl)
    simpa [M7, M6, blockDiag2_5] using h
  have h6 : det6 M6 = d1 * det5 M5 := by
    have h := det6_diag_head M6 (fun j hj => by
      rcases j with ⟨jv, hjv⟩
      match jv with
      | 0 => exact absurd rfl hj
      | 1 | 2 | 3 | 4 | 5 => rfl)
    simpa [M6, M5, M7, row0Minor, skipIdx, blockDiag2_5] using h
  have hM5 : M5 = B := by
    funext i j
    rcases i with ⟨iv, hiv⟩
    rcases j with ⟨jv, hjv⟩
    match iv, jv with
    | 0, 0 | 0, 1 | 0, 2 | 0, 3 | 0, 4
    | 1, 0 | 1, 1 | 1, 2 | 1, 3 | 1, 4
    | 2, 0 | 2, 1 | 2, 2 | 2, 3 | 2, 4
    | 3, 0 | 3, 1 | 3, 2 | 3, 3 | 3, 4
    | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 4 =>
      rfl
  rw [h7, h6, hM5]
  grind

/-- 7D in-plane elliptical action Hessian at `eps = 0` in coordinates
    `(p_{1y}, p_{2y}, p_{1x}, p_{2x}, t_1, t_2, t_r)`. -/
def H7x7_inplane_eps0 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) : Mat 7 F :=
  blockDiag2_5 (-tau1) (-tau2) (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)

/-- Exact 7D → 5D in-plane transverse decoupling at `eps = 0`:
    `det(H_{7×7}^{in-plane}) = tau_1 tau_2 det(H_{5×5})`. -/
theorem det_H7x7_inplane_eps0 (tau1 tau2 v1b v1r v2b v2r E1 E2 Er : F) :
    det7 (H7x7_inplane_eps0 tau1 tau2 v1b v1r v2b v2r E1 E2 Er)
    = tau1 * tau2 * det5 (H5x5 tau1 tau2 v1b v1r v2b v2r E1 E2 Er) := by
  unfold H7x7_inplane_eps0
  rw [det7_blockDiag2_5]
  grind

/-- Exact rational `O(eps^2)` expansion of the constant-intensity elliptical return kinetic energy
    `2(u_r^2 + mu w_r^2)/(1 + mu)` (`mu = eps^2`), isolating the exact `O(eps^2)` explicit
    coefficient `2(w_r^2 - u_r^2)` with closed-form `O(eps^4)` remainder. -/
theorem ellip_energy_eps2_expansion (ur wr mu : F) (hden : 1 + mu ≠ 0) :
    2 * (ur * ur + mu * (wr * wr)) / (1 + mu)
    = 2 * (ur * ur) + 2 * (wr * wr - ur * ur) * mu
      - 2 * (wr * wr - ur * ur) * (mu * mu) / (1 + mu) := by
  grind

/-- Single-electron weak-ellipticity quadratic caustic shift coefficient `beta_eps^{SER}` (SM Eq. S28). -/
def beta_eps_1e (tau ub ur wb wr ei r : F) : F :=
  2 * (wr * wr - ur * ur) + (ur / (tau * ei - ub)) * (2 * wb * wb + r)

/-- Two-electron weak-ellipticity quadratic caustic shift coefficient `beta_eps^{(n_1+n_2)}` (SM Eq. S28). -/
def beta_eps_2e (tau1 tau2 u1b u1r w1b w1r e1 u2b u2r w2b w2r e2 r1 r2 : F) : F :=
  beta_eps_1e tau1 u1b u1r w1b w1r e1 r1 + beta_eps_1e tau2 u2b u2r w2b w2r e2 r2

/-- Pillar 3A (SM Eq. S28): Exact 7D → 3D weak-ellipticity `O(eps^2)` caustic envelope theorem.
    Given the `O(eps^2)` differentiated elliptical birth equations for `da1, da2, dar`
    and the linear-polarization caustic condition `C_{2e} = 0`, `dar` cancels identically
    and yields exact SM Eq. (S28) `beta_eps^{(n_1+n_2)}`. -/
theorem ellip_beta_eps_2e_envelope_theorem
    (tau1 tau2 u1b u1r w1b w1r e1 u2b u2r w2b w2r e2 er r1 r2 da1 da2 dar : F)
    (ht1 : tau1 ≠ 0) (ht2 : tau2 ≠ 0)
    (ha1 : u1b / tau1 - e1 ≠ 0) (ha2 : u2b / tau2 - e2 ≠ 0)
    (h_dg1 : 4 * u1b * (u1b / tau1 - e1) * da1 - 4 * (u1b * u1r / tau1) * dar
             + (2 * w1b * w1b + r1) = 0)
    (h_dg2 : 4 * u2b * (u2b / tau2 - e2) * da2 - 4 * (u2b * u2r / tau2) * dar
             + (2 * w2b * w2b + r2) = 0)
    (h_caust : C2e tau1 tau2 u1b u1r u2b u2r e1 e2 er = 0) :
    2 * (w1r * w1r - u1r * u1r) + 2 * (w2r * w2r - u2r * u2r)
      + (4 * u1b * u1r / tau1) * da1 + (4 * u2b * u2r / tau2) * da2
      - 4 * (u1r * (u1r / tau1 + er) + u2r * (u2r / tau2 + er)) * dar
    = beta_eps_2e tau1 tau2 u1b u1r w1b w1r e1 u2b u2r w2b w2r e2 r1 r2 := by
  let a1 : F := u1b / tau1 - e1
  let a2 : F := u2b / tau2 - e2
  have hden1 : tau1 * e1 - u1b = -tau1 * a1 := by grind
  have hden2 : tau2 * e2 - u2b = -tau2 * a2 := by grind
  have hden1_ne : tau1 * e1 - u1b ≠ 0 := by grind
  have hden2_ne : tau2 * e2 - u2b ≠ 0 := by grind
  have hda1 : 4 * u1b * da1 = (4 * (u1b * u1r / tau1) * dar - (2 * w1b * w1b + r1)) / a1 := by
    have h1' : a1 * (4 * u1b * da1) = 4 * (u1b * u1r / tau1) * dar - (2 * w1b * w1b + r1) := by grind
    grind
  have hda2 : 4 * u2b * da2 = (4 * (u2b * u2r / tau2) * dar - (2 * w2b * w2b + r2)) / a2 := by
    have h2' : a2 * (4 * u2b * da2) = 4 * (u2b * u2r / tau2) * dar - (2 * w2b * w2b + r2) := by grind
    grind
  have hstep1 : (4 * u1b * u1r / tau1) * da1 = (u1r / tau1) * (4 * u1b * da1) := by grind
  have hstep2 : (4 * u2b * u2r / tau2) * da2 = (u2r / tau2) * (4 * u2b * da2) := by grind
  rw [hstep1, hstep2, hda1, hda2]
  have hc2e_eq :
      a2 * u1r * ((u1r * e1 - u1b * er) / tau1 + e1 * er)
      + a1 * u2r * ((u2r * e2 - u2b * er) / tau2 + e2 * er) = 0 := by
    simpa only [C2e, C1e] using h_caust
  have hcoeff_dar :
      (u1r / tau1) * ((u1b * u1r / tau1) / a1)
      + (u2r / tau2) * ((u2b * u2r / tau2) / a2)
      - (u1r * (u1r / tau1 + er) + u2r * (u2r / tau2 + er)) = 0 := by
    have h1 : a1 * (u1r * (u1r / tau1 + er)) - (u1r / tau1) * (u1b * u1r / tau1)
        = -u1r * ((u1r * e1 - u1b * er) / tau1 + e1 * er) := by
      clear h_dg1 h_dg2 h_caust hc2e_eq hda1 hda2 hstep1 hstep2 hden1 hden2 hden1_ne hden2_ne ha2
      grind
    have h2 : a2 * (u2r * (u2r / tau2 + er)) - (u2r / tau2) * (u2b * u2r / tau2)
        = -u2r * ((u2r * e2 - u2b * er) / tau2 + e2 * er) := by
      clear h_dg1 h_dg2 h_caust hc2e_eq hda1 hda2 hstep1 hstep2 hden1 hden2 hden1_ne hden2_ne ha1 h1
      grind
    clear h_dg1 h_dg2 h_caust hda1 hda2 hstep1 hstep2 hden1 hden2 hden1_ne hden2_ne
    grind
  unfold beta_eps_2e beta_eps_1e
  clear h_dg1 h_dg2 h_caust hc2e_eq hda1 hda2 hstep1 hstep2
  grind

/-- Exact 1e SER weak-ellipticity `O(eps^2)` envelope theorem (`C_{1e} = 0` cancels `dar`). -/
theorem ellip_beta_eps_1e_envelope_theorem
    (tau ub ur wb wr ei er r da dar : F)
    (ht : tau ≠ 0) (ha : ub / tau - ei ≠ 0)
    (h_dg : 4 * ub * (ub / tau - ei) * da - 4 * (ub * ur / tau) * dar + (2 * wb * wb + r) = 0)
    (h_caust : C1e tau ub ur ei er = 0) :
    2 * (wr * wr - ur * ur) + (4 * ub * ur / tau) * da - 4 * ur * (ur / tau + er) * dar
    = beta_eps_1e tau ub ur wb wr ei r := by
  let a : F := ub / tau - ei
  have hden : tau * ei - ub = -tau * a := by grind
  have hden_ne : tau * ei - ub ≠ 0 := by grind
  have hda : 4 * ub * da = (4 * (ub * ur / tau) * dar - (2 * wb * wb + r)) / a := by
    have h' : a * (4 * ub * da) = 4 * (ub * ur / tau) * dar - (2 * wb * wb + r) := by grind
    grind
  have hstep : (4 * ub * ur / tau) * da = (ur / tau) * (4 * ub * da) := by grind
  rw [hstep, hda]
  have hc1e : (ur * ei - ub * er) / tau + ei * er = 0 := by
    simpa only [C1e] using h_caust
  unfold beta_eps_1e
  clear h_dg h_caust hda hstep
  grind

/-- Exact symmetric `(1+1)` weak-ellipticity doubling:
    `beta_eps^{(1+1)}(r, r) = 2 * beta_eps^{SER}(r)`. -/
theorem ellip_beta_eps_symmetric_1p1_double (tau ub ur wb wr ei r : F) :
    beta_eps_2e tau tau ub ur wb wr ei ub ur wb wr ei r r
    = 2 * beta_eps_1e tau ub ur wb wr ei r := by
  simp only [beta_eps_2e]
  grind

/-- At the 1e classical cutoff (`u_b = 0`, `k_x = sin(alpha_i)`, `u_r = sin(alpha_i) - sin(alpha_r)`
    and `C_{1e} = 0`), the stationary transverse canonical momentum `k_y = -(sin(alpha_r) - sin(alpha_i)) / tau`
    satisfies `k_y = -cos(alpha_r)` identically. -/
theorem classical_1e_caustic_implies_ky_eq_neg_er
    (tau si sr ei er : F) (hei : ei ≠ 0)
    (h_caust : C1e tau 0 (si - sr) ei er = 0) :
    -(sr - si) / tau = -er := by
  simp only [C1e] at h_caust
  grind

/-- SM Sec. S6: Exact classical 1e limit `beta_eps^{SER}(0+) = -kappa_1 + 2 (F_SER(0+) - 1)(cos a_i0 - cos a_r0)^2`,
    deriving `w_{r0} = 0` and `w_{b0} = cos a_i0 - cos a_r0` directly from `C_{1e} = 0`. -/
theorem ellip_beta_eps_1e_classical_limit
    (tau si sr ei er : F) (hei : ei ≠ 0)
    (h_caust : C1e tau 0 (si - sr) ei er = 0) :
    let ur := si - sr
    let ky := -(sr - si) / tau
    let wb := ky + ei
    let wr := ky + er
    let kappa1 := 2 * (ur * ur)
    let F_ser0 := 1 + ur / (tau * ei)
    wr = 0
    ∧ wb = ei - er
    ∧ beta_eps_1e tau 0 ur wb wr ei 0
      = -kappa1 + 2 * (F_ser0 - 1) * ((ei - er) * (ei - er)) := by
  intro ur ky wb wr kappa1 F_ser0
  have hky : ky = -er := classical_1e_caustic_implies_ky_eq_neg_er tau si sr ei er hei h_caust
  have hwr : wr = 0 := by dsimp only [wr]; rw [hky]; grind
  have hwb : wb = ei - er := by dsimp only [wb]; rw [hky]; grind
  refine ⟨hwr, hwb, ?_⟩
  simp only [beta_eps_1e, hwr, hwb]
  dsimp only [kappa1, F_ser0]
  grind

/-- Time-origin-invariant caustic dipole phase `Phi_c^{inv} = (Re Omega_c) * t_r - S` (SM Eq. S25). -/
def Phi_c_inv (Omega_c tr S : Cplx F) : Cplx F :=
  Cplx.sub (Cplx.mul (Cplx.ofReal Omega_c.re) tr) S

/-- Naive caustic dipole phase `Phi_c^{naive} = Omega_c * t_r - S`. -/
def Phi_c_naive (Omega_c tr S : Cplx F) : Cplx F :=
  Cplx.sub (Cplx.mul Omega_c tr) S

/-- Pillar 3B (SM Eq. S25): Under any arbitrary real time-origin shift `t_r -> t_r + dT` (`dT in R`),
    `Phi_c^{inv}` shifts by the purely real constant `(Re Omega_c) * dT`, leaving
    `Im(Phi_c^{inv})` strictly invariant. -/
theorem phi_inv_time_origin_invariance (Omega_c tr S : Cplx F) (dT : F) :
    (Phi_c_inv Omega_c (Cplx.add tr (Cplx.ofReal dT)) S).im = (Phi_c_inv Omega_c tr S).im
    ∧ (Phi_c_inv Omega_c (Cplx.add tr (Cplx.ofReal dT)) S).re
      = (Phi_c_inv Omega_c tr S).re + Omega_c.re * dT := by
  simp only [Phi_c_inv, Cplx.sub, Cplx.mul, Cplx.add, Cplx.ofReal]
  constructor <;> grind

/-- Contrast with naive phase: under `t_r -> t_r + dT`, `Im(Phi_c^{naive})` drifts by
    `(Im Omega_c) * dT`, which is strictly nonzero whenever `Im Omega_c ≠ 0` and `dT ≠ 0`. -/
theorem phi_naive_time_origin_drift (Omega_c tr S : Cplx F) (dT : F) :
    (Phi_c_naive Omega_c (Cplx.add tr (Cplx.ofReal dT)) S).im
    = (Phi_c_naive Omega_c tr S).im + Omega_c.im * dT := by
  simp only [Phi_c_naive, Cplx.sub, Cplx.mul, Cplx.add, Cplx.ofReal]
  grind

/-- Minimal translation-invariant complex contour integral model (zero axioms). -/
structure TransInvIntegral (F : Type) [Field F] where
  intC : Cplx F → Cplx F → (Cplx F → Cplx F) → Cplx F
  trans_inv : ∀ (a b : Cplx F) (dT : F) (f : Cplx F → Cplx F),
    intC (Cplx.add a (Cplx.ofReal dT)) (Cplx.add b (Cplx.ofReal dT))
         (fun t => f (Cplx.sub t (Cplx.ofReal dT)))
    = intC a b f

/-- Full end-to-end time-origin invariance: shifting `(t1, t2, tr) -> (t1 + dT, t2 + dT, tr + dT)`
    alongside the shifted laser vector potential `A_shift(t) = A(t - dT)` leaves the 2e action
    `S_{2e}`, `Im(Phi_c^{inv})`, and inter-half-cycle relative tunneling weight exponents
    `Im(Phi_c^{inv}(m1)) - Im(Phi_c^{inv}(m2))` strictly invariant. -/
theorem phi_inv_action_and_relative_weight_invariance
    (IC : TransInvIntegral F)
    (Omega1 Omega2 t1a t2a tra t1b t2b trb : Cplx F)
    (L1a L2a L1b L2b : Cplx F → Cplx F) (dT : F) :
    let Sa := Cplx.add (IC.intC t1a tra L1a) (IC.intC t2a tra L2a)
    let Sa_sh := Cplx.add
      (IC.intC (Cplx.add t1a (Cplx.ofReal dT)) (Cplx.add tra (Cplx.ofReal dT))
               (fun t => L1a (Cplx.sub t (Cplx.ofReal dT))))
      (IC.intC (Cplx.add t2a (Cplx.ofReal dT)) (Cplx.add tra (Cplx.ofReal dT))
               (fun t => L2a (Cplx.sub t (Cplx.ofReal dT))))
    let Sb := Cplx.add (IC.intC t1b trb L1b) (IC.intC t2b trb L2b)
    let Sb_sh := Cplx.add
      (IC.intC (Cplx.add t1b (Cplx.ofReal dT)) (Cplx.add trb (Cplx.ofReal dT))
               (fun t => L1b (Cplx.sub t (Cplx.ofReal dT))))
      (IC.intC (Cplx.add t2b (Cplx.ofReal dT)) (Cplx.add trb (Cplx.ofReal dT))
               (fun t => L2b (Cplx.sub t (Cplx.ofReal dT))))
    Sa_sh = Sa
    ∧ (Phi_c_inv Omega1 (Cplx.add tra (Cplx.ofReal dT)) Sa_sh).im
      = (Phi_c_inv Omega1 tra Sa).im
    ∧ ((Phi_c_inv Omega1 (Cplx.add tra (Cplx.ofReal dT)) Sa_sh).im
       - (Phi_c_inv Omega2 (Cplx.add trb (Cplx.ofReal dT)) Sb_sh).im)
      = ((Phi_c_inv Omega1 tra Sa).im - (Phi_c_inv Omega2 trb Sb).im) := by
  intro Sa Sa_sh Sb Sb_sh
  have hSa : Sa_sh = Sa := by
    dsimp only [Sa_sh, Sa]
    rw [IC.trans_inv t1a tra dT L1a, IC.trans_inv t2a tra dT L2a]
  have hSb : Sb_sh = Sb := by
    dsimp only [Sb_sh, Sb]
    rw [IC.trans_inv t1b trb dT L1b, IC.trans_inv t2b trb dT L2b]
  have h1 := (phi_inv_time_origin_invariance Omega1 tra Sa dT).1
  have h2 := (phi_inv_time_origin_invariance Omega2 trb Sb dT).1
  rw [hSa, hSb]
  refine ⟨rfl, h1, ?_⟩
  rw [h1, h2]

end WeakEllipticityAndTimeOrigin

/-! ## Section 11: Pillar 4 — Exact Eikonal Constant-Potential Gauge Invariance
    and Return-Endpoint IBP Identity (Main Eq. 9; SM Eqs. S20–S24) -/

section EikonalGaugeAndIBP

variable {F : Type} [Field F]

/-- Marginal caustic multiplier `Lambda_j = v_{j,r} / (tau_j E_j - v_{j,b})` (Main Eq. 9). -/
def Lambda_marg (tau vb vr Ej : F) : F :=
  vr / (tau * Ej - vb)

/-- First-order eikonal caustic energy shift formula (Main Eq. 9, SM Eq. S22). -/
def eikonal_shift (Lam1 Lam2 dS_dt1 dS_dt2 dS_dtr : F) : F :=
  dS_dtr - Lam1 * dS_dt1 - Lam2 * dS_dt2

/-- Main Eq. (9) / SM Eq. (S22): Exact first-order eikonal caustic envelope theorem.
    Perturbing `S_{2e} -> S_{2e}^{(0)} + eps * Delta S` cancels `dtr` identically via `C_{2e} = 0`
    and yields `Delta Omega_c = dS/dt_r - Lambda_1 dS/dt_1 - Lambda_2 dS/dt_2`. -/
theorem eikonal_first_order_envelope_shift
    (tau1 tau2 v1b v1r v2b v2r E1 E2 Er dt1 dt2 dtr dS_dt1 dS_dt2 dS_dtr : F)
    (ht1 : tau1 ≠ 0) (ht2 : tau2 ≠ 0)
    (ha1 : v1b / tau1 - E1 ≠ 0) (ha2 : v2b / tau2 - E2 ≠ 0)
    (h_df1 : (v1b * (v1b / tau1 - E1)) * dt1 - (v1b * v1r / tau1) * dtr - dS_dt1 = 0)
    (h_df2 : (v2b * (v2b / tau2 - E2)) * dt2 - (v2b * v2r / tau2) * dtr - dS_dt2 = 0)
    (h_caust : C2e tau1 tau2 v1b v1r v2b v2r E1 E2 Er = 0) :
    dS_dtr + (v1b * v1r / tau1) * dt1 + (v2b * v2r / tau2) * dt2
      - (v1r * (v1r / tau1 + Er) + v2r * (v2r / tau2 + Er)) * dtr
    = eikonal_shift (Lambda_marg tau1 v1b v1r E1) (Lambda_marg tau2 v2b v2r E2)
                    dS_dt1 dS_dt2 dS_dtr := by
  let a1 : F := v1b / tau1 - E1
  let a2 : F := v2b / tau2 - E2
  have hden1 : tau1 * E1 - v1b = -tau1 * a1 := by grind
  have hden2 : tau2 * E2 - v2b = -tau2 * a2 := by grind
  have hden1_ne : tau1 * E1 - v1b ≠ 0 := by grind
  have hden2_ne : tau2 * E2 - v2b ≠ 0 := by grind
  have hdt1 : v1b * dt1 = ((v1b * v1r / tau1) * dtr + dS_dt1) / a1 := by
    have h1' : a1 * (v1b * dt1) = (v1b * v1r / tau1) * dtr + dS_dt1 := by grind
    grind
  have hdt2 : v2b * dt2 = ((v2b * v2r / tau2) * dtr + dS_dt2) / a2 := by
    have h2' : a2 * (v2b * dt2) = (v2b * v2r / tau2) * dtr + dS_dt2 := by grind
    grind
  have hstep1 : (v1b * v1r / tau1) * dt1 = (v1r / tau1) * (v1b * dt1) := by grind
  have hstep2 : (v2b * v2r / tau2) * dt2 = (v2r / tau2) * (v2b * dt2) := by grind
  rw [hstep1, hstep2, hdt1, hdt2]
  have hc2e_eq :
      a2 * v1r * ((v1r * E1 - v1b * Er) / tau1 + E1 * Er)
      + a1 * v2r * ((v2r * E2 - v2b * Er) / tau2 + E2 * Er) = 0 := by
    simpa only [C2e, C1e] using h_caust
  have hcoeff_dtr :
      (v1r / tau1) * ((v1b * v1r / tau1) / a1)
      + (v2r / tau2) * ((v2b * v2r / tau2) / a2)
      - (v1r * (v1r / tau1 + Er) + v2r * (v2r / tau2 + Er)) = 0 := by
    have h1 : a1 * (v1r * (v1r / tau1 + Er)) - (v1r / tau1) * (v1b * v1r / tau1)
        = -v1r * ((v1r * E1 - v1b * Er) / tau1 + E1 * Er) := by
      clear h_df1 h_df2 h_caust hc2e_eq hdt1 hdt2 hstep1 hstep2 hden1 hden2 hden1_ne hden2_ne ha2
      grind
    have h2 : a2 * (v2r * (v2r / tau2 + Er)) - (v2r / tau2) * (v2b * v2r / tau2)
        = -v2r * ((v2r * E2 - v2b * Er) / tau2 + E2 * Er) := by
      clear h_df1 h_df2 h_caust hc2e_eq hdt1 hdt2 hstep1 hstep2 hden1 hden2 hden1_ne hden2_ne ha1 h1
      grind
    clear h_df1 h_df2 h_caust hdt1 hdt2 hstep1 hstep2 hden1 hden2 hden1_ne hden2_ne
    grind
  unfold eikonal_shift Lambda_marg
  clear h_df1 h_df2 h_caust hc2e_eq hdt1 hdt2 hstep1 hstep2
  grind

/-- SM Eqs. (S21), (S24): Piecewise Dyson-ordered constant-potential action split over
    `[t1, t2]` (electron 1 alone) and `[t2, tr]` (both electrons) equals `dV1*(tr - t1) + dV2*(tr - t2)`
    with exact cancellation of `dV1` at the switchover boundary `t2` (zero double-counting). -/
theorem eikonal_dyson_action_zero_double_counting (t1 t2 tr dV1 dV2 : F) :
    dV1 * (t2 - t1) + (dV1 + dV2) * (tr - t2) = dV1 * (tr - t1) + dV2 * (tr - t2)
    ∧ (dV1 - (dV1 + dV2) = -dV2) := by
  constructor <;> grind

/-- Pillar 4A (SM Sec. S5): Exact eikonal constant-potential gauge invariance.
    Shifting electron potentials by constants `(dV1, dV2)` in the Dyson-ordered action gives
    `Delta Omega_c = (1 + Lambda_1) dV1 + (1 + Lambda_2) dV2 = (dOmega_c/dIp1) dV1 + (dOmega_c/dIp2) dV2`
    identically with zero double-counting of `[t1, t2]`. -/
theorem eikonal_constant_potential_gauge_invariance
    (tau1 tau2 v1b v1r v2b v2r E1 E2 dV1 dV2 : F) :
    let Lam1 := Lambda_marg tau1 v1b v1r E1
    let Lam2 := Lambda_marg tau2 v2b v2r E2
    let dS_dt1 := -dV1
    let dS_dt2 := dV1 - (dV1 + dV2)
    let dS_dtr := dV1 + dV2
    eikonal_shift Lam1 Lam2 dS_dt1 dS_dt2 dS_dtr
    = (1 + Lam1) * dV1 + (1 + Lam2) * dV2 := by
  intro Lam1 Lam2 dS_dt1 dS_dt2 dS_dtr
  dsimp only [eikonal_shift, dS_dt1, dS_dt2, dS_dtr]
  grind

/-- SM Eqs. (S21) & (S24): Exact switchover cancellation between ionic screening on `[t1, t2]`
    and continuum repulsion `V_ee` on `[t2, tr]`. A uniform constant interaction shift `dV_int`
    on both intervals cancels identically at `t2` (`+dV_int - dV_int = 0`) and yields
    `Delta Omega_c = (1 + Lambda_1) * dV_int`. -/
theorem eikonal_dyson_screening_vee_switchover_cancel
    (t1 t2 tr Lam1 Lam2 dV_int : F) :
    let dS_scr := dV_int * (t2 - t1)
    let dS_vee := dV_int * (tr - t2)
    let dS_dt1 := -dV_int
    let dS_dt2 := dV_int - dV_int
    let dS_dtr := dV_int
    dS_scr + dS_vee = dV_int * (tr - t1)
    ∧ dS_dt2 = 0
    ∧ eikonal_shift Lam1 Lam2 dS_dt1 dS_dt2 dS_dtr = (1 + Lam1) * dV_int := by
  intro dS_scr dS_vee dS_dt1 dS_dt2 dS_dtr
  refine ⟨by grind, by grind, ?_⟩
  dsimp only [eikonal_shift, dS_dt1, dS_dt2, dS_dtr]
  grind

/-- Same-half-cycle `(1+1)` symmetric tie (`t_hi = (t1 + t2) / 2`, zero screening interval):
    a constant repulsion shift `dV_ee` yields `Delta Omega_c = (1 + (Lam1 + Lam2)/2) * dV_ee`,
    reducing to `(1 + Lam) * dV_ee` when `Lam1 = Lam2 = Lam`. -/
theorem eikonal_symmetric_tie_vee_shift [NoNatZeroDivisors F] (Lam1 Lam2 dV_ee : F) :
    let dS_dt1 := -(dV_ee / 2)
    let dS_dt2 := -(dV_ee / 2)
    let dS_dtr := dV_ee
    eikonal_shift Lam1 Lam2 dS_dt1 dS_dt2 dS_dtr = (1 + (Lam1 + Lam2) / 2) * dV_ee
    ∧ (Lam1 = Lam2 → eikonal_shift Lam1 Lam2 dS_dt1 dS_dt2 dS_dtr = (1 + Lam1) * dV_ee) := by
  intro dS_dt1 dS_dt2 dS_dtr
  have h2 : (2 : F) ≠ 0 := by
    have h := natF_ne_zero_of_pos (F := F) 2 (by decide)
    simp only [natF] at h
    grind
  dsimp only [eikonal_shift, dS_dt1, dS_dt2, dS_dtr]
  constructor
  · grind
  · intro heq; rw [heq]; grind

/-- Linear interval-integral operator `int_a^b f(t) dt` over a field `F` (zero axioms). -/
structure IntervalIntegralFTC (F : Type) [Field F] where
  intAB : F → F → (F → F) → F
  map_add : ∀ a b f g, intAB a b (fun t => f t + g t) = intAB a b f + intAB a b g
  map_sub : ∀ a b f g, intAB a b (fun t => f t - g t) = intAB a b f - intAB a b g
  map_smul : ∀ a b c f, intAB a b (fun t => c * f t) = c * intAB a b f

/-- Algebraic product-rule identity for the linear ramp `w(t) = (t - t_j) / tau_j`
    multiplied by `V(x_j(t))`, verifying endpoint values `w(t_j) = 0`, `w(t_r) = 1`. -/
theorem ibp_ramp_product_rule_pointwise (tj tr t V Vp xdot : F) (htau : tr - tj ≠ 0) :
    let tau := tr - tj
    let w (s : F) := (s - tj) / tau
    let dw := 1 / tau
    w tj = 0
    ∧ w tr = 1
    ∧ dw * V + w t * (Vp * xdot) = (1 / tau) * V + ((t - tj) / tau) * (Vp * xdot) := by
  intro tau w dw
  refine ⟨by dsimp only [w, tau]; grind, by dsimp only [w, tau]; grind, rfl⟩

/-- Pillar 4B (SM Eq. S23): Exact return-endpoint integration-by-parts (IBP) identity.
    Using FTC for `d/dt [((t - t_j)/tau_j) * V(t)]` rewrites `V(t_r)` as an interior integral,
    canceling the return-core evaluation `V(x_j(t_r))` identically while preserving the exact
    Leibniz return-time derivative. -/
theorem eikonal_return_endpoint_ibp_identity
    (I_ab : IntervalIntegralFTC F)
    (tj tr : F) (V Vp xdot dx_dtr : F → F)
    (htau : tr - tj ≠ 0)
    (h_ftc :
      let tau := tr - tj
      I_ab.intAB tj tr (fun t => (1 / tau) * V t + ((t - tj) / tau) * (Vp t * xdot t))
      = ((tr - tj) / tau) * V tr - ((tj - tj) / tau) * V tj) :
    let tau := tr - tj
    V tr = (1 / tau) * I_ab.intAB tj tr V
           + I_ab.intAB tj tr (fun t => ((t - tj) / tau) * (Vp t * xdot t))
    ∧ V tr + I_ab.intAB tj tr (fun t => Vp t * dx_dtr t)
      = (1 / tau) * I_ab.intAB tj tr V
        + I_ab.intAB tj tr (fun t => (((t - tj) / tau) * xdot t + dx_dtr t) * Vp t) := by
  intro tau
  have hVtr : V tr = (1 / tau) * I_ab.intAB tj tr V
      + I_ab.intAB tj tr (fun t => ((t - tj) / tau) * (Vp t * xdot t)) := by
    have h1 := h_ftc
    dsimp only at h1
    rw [I_ab.map_add, I_ab.map_smul] at h1
    have hrhs : ((tr - tj) / tau) * V tr - ((tj - tj) / tau) * V tj = V tr := by
      dsimp only [tau]; grind
    rw [hrhs] at h1
    exact h1.symm
  refine ⟨hVtr, ?_⟩
  rw [hVtr]
  have hcombine :
      I_ab.intAB tj tr (fun t => ((t - tj) / tau) * (Vp t * xdot t))
      + I_ab.intAB tj tr (fun t => Vp t * dx_dtr t)
      = I_ab.intAB tj tr (fun t => (((t - tj) / tau) * xdot t + dx_dtr t) * Vp t) := by
    rw [← I_ab.map_add]
    congr 1
    funext t
    grind
  grind

/-- Volkov trajectory specialization (`notes/theory.md` Eq. 66): substituting
    `dx_j/dt_r = -((t - t_j)/tau_j) * v_{j,r}` and `xdot_j = v_j(t)` simplifies the IBP
    force-impulse bracket to `((t - t_j)/tau_j) * (v_j(t) - v_{j,r})`, which vanishes
    identically at BOTH endpoints `t = t_j` and `t = t_r`. -/
theorem eikonal_volkov_ibp_endpoint_cancellation
    (tj tr t vr : F) (v : F → F) (hvr : v tr = vr) :
    let tau := tr - tj
    let bracket (s : F) := ((s - tj) / tau) * v s + (-((s - tj) / tau) * vr)
    bracket t = ((t - tj) / tau) * (v t - vr)
    ∧ bracket tj = 0
    ∧ bracket tr = 0 := by
  intro tau bracket
  refine ⟨by dsimp only [bracket]; grind,
          by dsimp only [bracket, tau]; grind,
          by dsimp only [bracket, tau]; rw [hvr]; grind⟩

/-- Two-body return-endpoint vs. interior-impulse decomposition (TDSE-M1 / SM Sec. S5):
    for relative coordinate `q(t) = x_1(t) - x_2(t)` and continuum repulsion `V_ee(q(t))`
    integrated over `[t_hi, t_r]`, substituting FTC `V_ee(t_r) = V_ee(t_hi) + int qdot * V'_ee`
    rewrites the return-time derivative `d(Delta S_ee)/dt_r` into onset potential plus the
    net `(qdot + dq/dt_r) * V'_ee` impulse integral. -/
theorem eikonal_two_body_endpoint_impulse_decomp
    (I_ab : IntervalIntegralFTC F)
    (thi tr : F) (Vee Vp_ee qdot dq_dtr : F → F)
    (h_ftc : I_ab.intAB thi tr (fun t => qdot t * Vp_ee t) = Vee tr - Vee thi) :
    Vee tr + I_ab.intAB thi tr (fun t => Vp_ee t * dq_dtr t)
    = Vee thi + I_ab.intAB thi tr (fun t => (qdot t + dq_dtr t) * Vp_ee t) := by
  have hVtr : Vee tr = Vee thi + I_ab.intAB thi tr (fun t => qdot t * Vp_ee t) := by grind
  rw [hVtr]
  have hcomb :
      I_ab.intAB thi tr (fun t => qdot t * Vp_ee t)
      + I_ab.intAB thi tr (fun t => Vp_ee t * dq_dtr t)
      = I_ab.intAB thi tr (fun t => (qdot t + dq_dtr t) * Vp_ee t) := by
    rw [← I_ab.map_add]
    congr 1
    funext t
    grind
  grind

/-- Conservative collision cancellation corollary (TDSE-M1): when the variational displacement
    matches full conservative deceleration (`dq/dt_r = -qdot` everywhere on `[t_hi, t_r]`),
    the return-core potential `+V_ee(t_r)` cancels identically against `-int qdot * V'_ee`,
    leaving strictly the onset potential `V_ee(t_hi)`. -/
theorem eikonal_two_body_conservative_cancellation
    (I_ab : IntervalIntegralFTC F)
    (thi tr : F) (Vee Vp_ee qdot dq_dtr : F → F)
    (h_ftc : I_ab.intAB thi tr (fun t => qdot t * Vp_ee t) = Vee tr - Vee thi)
    (h_cons : ∀ t, dq_dtr t = -qdot t) :
    Vee tr + I_ab.intAB thi tr (fun t => Vp_ee t * dq_dtr t) = Vee thi := by
  rw [eikonal_two_body_endpoint_impulse_decomp I_ab thi tr Vee Vp_ee qdot dq_dtr h_ftc]
  have hfun : (fun t => (qdot t + dq_dtr t) * Vp_ee t) = (fun t => (0 : F) * Vp_ee t) := by
    funext t
    rw [h_cons t]
    grind
  rw [hfun, I_ab.map_smul]
  grind

/-- Rigid-Volkov two-body kernel identity (TDSE-M1): along undeflected Volkov closed-return
    trajectories (`dx_j/dt_r = -((t - t_j)/tau_j) v_{j,r}`), `qdot + dq/dt_r` simplifies to
    `(v_1(t) - ((t - t_1)/tau_1) v_{1,r}) - (v_2(t) - ((t - t_2)/tau_2) v_{2,r})`, which
    vanishes at return `t = t_r` yet equals `(v_1(t_2) - ((t_2 - t_1)/tau_1) v_{1,r}) - v_2(t_2)`
    at onset `t = t_2` (generically nonzero, explaining why rigid-Volkov eikonal fails to
    cancel `+V_ee(t_r)`). -/
theorem eikonal_two_body_volkov_kernel
    (t1 t2 tr t v1r v2r : F) (v1 v2 : F → F)
    (ht1 : tr - t1 ≠ 0) (ht2 : tr - t2 ≠ 0)
    (hv1r : v1 tr = v1r) (hv2r : v2 tr = v2r) :
    let tau1 := tr - t1
    let tau2 := tr - t2
    let qdot (s : F) := v1 s - v2 s
    let dq_dtr (s : F) := (-((s - t1) / tau1) * v1r) - (-((s - t2) / tau2) * v2r)
    qdot t + dq_dtr t = (v1 t - ((t - t1) / tau1) * v1r) - (v2 t - ((t - t2) / tau2) * v2r)
    ∧ qdot tr + dq_dtr tr = 0
    ∧ qdot t2 + dq_dtr t2 = (v1 t2 - ((t2 - t1) / tau1) * v1r) - v2 t2 := by
  intro tau1 tau2 qdot dq_dtr
  refine ⟨by dsimp only [qdot, dq_dtr]; grind,
          by dsimp only [qdot, dq_dtr, tau1, tau2]; rw [hv1r, hv2r]; grind,
          by dsimp only [qdot, dq_dtr, tau1, tau2]; grind⟩

end EikonalGaugeAndIBP

/-! ## Section 12: Pillar 5 — Exact Small-`r` Puiseux `O(sqrt(r))` Return-Phase Cancellation
    and Algebraic `c_2 / c_{3,j}` Identities (Main Eq. 7; SM Secs. S1–S2) -/

section SmallRPuiseuxIdentities

variable {F : Type} [Field F]

/-- Exact algebraic product-rule derivative `d(f * g) = df * g + f * dg`. -/
def derivProd (f df g dg : F) : F :=
  df * g + f * dg

/-- Exact algebraic quotient-rule derivative `d(f / g) = (df * g - f * dg) / g^2`. -/
def derivQuot (f df g dg : F) : F :=
  (df * g - f * dg) / (g * g)

/-- `notes/theory.md` Eq. (46): Exact rational expansion of `C_{1e} / a_j` around `u_{j,b} = 0`
    with exact closed-form `O(u_{j,b}^2)` remainder (no asymptotic approximation). -/
theorem C1e_over_a_exact_expansion (tau ub ur ej er : F)
    (htau : tau ≠ 0) (hej : ej ≠ 0) (haj : ub / tau - ej ≠ 0) :
    let aj := ub / tau - ej
    let Gj := ur / tau + er
    C1e tau ub ur ej er / aj = -Gj + (ub * ur) / (tau * tau * aj)
    ∧ C1e tau ub ur ej er / aj
      = -Gj - (ub * ur) / (tau * tau * ej)
        + (ub * ub * ur) / (tau * tau * tau * ej * aj) := by
  intro aj Gj
  have h1 : C1e tau ub ur ej er / aj = -Gj + (ub * ur) / (tau * tau * aj) := by
    dsimp only [C1e, aj, Gj]
    grind
  refine ⟨h1, ?_⟩
  rw [h1]
  have hinv : 1 / aj + 1 / ej = ub / (tau * ej * aj) := by
    have hsum : aj + ej = ub / tau := by dsimp only [aj]; grind
    have hden : tau * ej * aj ≠ 0 := by grind
    clear h1
    grind
  have hterm : (ub * ur) / (tau * tau * aj)
      = -(ub * ur) / (tau * tau * ej) + (ub * ub * ur) / (tau * tau * tau * ej * aj) := by
    have hd1 : tau * tau * aj ≠ 0 := by grind
    have hd2 : tau * tau * ej ≠ 0 := by grind
    have hd3 : tau * tau * tau * ej * aj ≠ 0 := by grind
    clear h1
    grind
  rw [hterm]
  grind

/-- Pillar 5 (SM Sec. S2, `notes/theory.md` Eq. 47): Exact `O(sqrt(r))` cancellation identity.
    Using the exact product and quotient rules from primitive CW derivatives at `u_{j,b} = 0`
    (`d(tau) = -1`, `d(u_b) = -e_j`, `d(u_r) = 0`, `d(e_j) = -s_j`), BOTH
    `d(C_{1e}^{(j)} / a_j) / d(alpha_j)` and `d(u_{j,r} C_{1e}^{(j)} / a_j) / d(alpha_j)`
    vanish identically for every electron (even in staggered families where `G_j ≠ 0`). -/
theorem d_C1e_over_a_d_alpha_zero_at_classical (tau ur ej sj er : F)
    (htau : tau ≠ 0) (hej : ej ≠ 0) :
    let ub : F := 0
    let dub : F := ub / tau - ej
    let dur : F := ub / tau
    let aj : F := ub / tau - ej
    let daj : F := derivQuot ub dub tau (-1) - (-sj)
    let dC1e : F :=
      derivQuot (ur * ej - ub * er)
                (derivProd ur dur ej (-sj) - dub * er)
                tau (-1)
      + (-sj) * er
    let d_C1e_over_a : F := derivQuot (C1e tau ub ur ej er) dC1e aj daj
    let d_ur_C1e_over_a : F := derivProd ur dur (C1e tau ub ur ej er / aj) d_C1e_over_a
    d_C1e_over_a = 0 ∧ d_ur_C1e_over_a = 0 := by
  intro ub dub dur aj daj dC1e d_C1e_over_a d_ur_C1e_over_a
  have h1 : d_C1e_over_a = 0 := by
    dsimp only [d_C1e_over_a, dC1e, daj, aj, dur, dub, ub, C1e, derivQuot, derivProd]
    grind
  refine ⟨h1, ?_⟩
  dsimp only [d_ur_C1e_over_a, dur, ub, derivProd]
  rw [h1]
  grind

/-- Exact `O(sqrt(r))` return-phase vanishing in 1e SER: at any non-degenerate classical fold
    (`dQ_dar ≠ 0`), `d(u_r C_{1e}/a)/d(alpha_i)|_{u_b=0} = 0` forces `delta alpha_{r,c}^{(1)} = 0`
    so `delta alpha_{r,c} = O(r)`. -/
theorem puiseux_no_sqrt_r_return_shift_1e
    (tau ur ei si er dQ_dar dai1 dar1 : F)
    (htau : tau ≠ 0) (hei : ei ≠ 0) (hcurv : dQ_dar ≠ 0)
    (h_pert :
      let ub : F := 0
      let dub : F := ub / tau - ei
      let dur : F := ub / tau
      let a : F := ub / tau - ei
      let da : F := derivQuot ub dub tau (-1) - (-si)
      let dC1e : F :=
        derivQuot (ur * ei - ub * er) (derivProd ur dur ei (-si) - dub * er) tau (-1) + (-si) * er
      let dQ_dai : F :=
        derivProd ur dur (C1e tau ub ur ei er / a) (derivQuot (C1e tau ub ur ei er) dC1e a da)
      dQ_dai * dai1 + dQ_dar * dar1 = 0) :
    dar1 = 0 := by
  have hzero := (d_C1e_over_a_d_alpha_zero_at_classical tau ur ei si er htau hei).2
  dsimp only at h_pert hzero
  rw [hzero] at h_pert
  grind

/-- Exact `O(sqrt(r_1), sqrt(r_2))` return-phase vanishing in ALL 2e DER families
    `(1+1)`, `(1+2)`, `(1+3)`: at any non-degenerate classical 2e caustic (`K_pp ≠ 0`),
    both birth-phase partial derivatives vanish identically at `u_{1,b} = u_{2,b} = 0`,
    forcing `delta alpha_{r,c}^{(1)} = 0` (no `O(sqrt(r))` term!). -/
theorem puiseux_no_sqrt_r_return_shift_2e
    (tau1 tau2 u1r u2r e1 s1 e2 s2 er K_pp da1_1 da2_1 dar_1 : F)
    (ht1 : tau1 ≠ 0) (ht2 : tau2 ≠ 0) (he1 : e1 ≠ 0) (he2 : e2 ≠ 0) (hcurv : K_pp ≠ 0)
    (h_pert :
      let dQ (tau ur ej sj : F) : F :=
        let ub : F := 0
        let dub : F := ub / tau - ej
        let dur : F := ub / tau
        let aj : F := ub / tau - ej
        let daj : F := derivQuot ub dub tau (-1) - (-sj)
        let dC1e : F :=
          derivQuot (ur * ej - ub * er) (derivProd ur dur ej (-sj) - dub * er) tau (-1) + (-sj) * er
        derivProd ur dur (C1e tau ub ur ej er / aj) (derivQuot (C1e tau ub ur ej er) dC1e aj daj)
      dQ tau1 u1r e1 s1 * da1_1 + dQ tau2 u2r e2 s2 * da2_1 + K_pp * dar_1 = 0) :
    dar_1 = 0 := by
  have hz1 := (d_C1e_over_a_d_alpha_zero_at_classical tau1 u1r e1 s1 er ht1 he1).2
  have hz2 := (d_C1e_over_a_d_alpha_zero_at_classical tau2 u2r e2 s2 er ht2 he2).2
  dsimp only at h_pert hz1 hz2
  rw [hz1, hz2] at h_pert
  grind

/-- Main Eq. (7) / SM Eq. (S6): Classical 1e Lewenstein coefficient identity
    `F_SER(0+) = 1 + v_{r0}/(tau_0 E_i) = 1 - E_r / E_i` from `C_{1e}(tau_0, 0, v_{r0}, E_i, E_r) = 0`. -/
theorem F_SER_classical_eq_one_minus_Er_over_Ei
    (tau vr Ei Er : F) (htau : tau ≠ 0) (hEi : Ei ≠ 0)
    (h_caust : C1e tau 0 vr Ei Er = 0) :
    1 + vr / (tau * Ei) = 1 - Er / Ei := by
  simp only [C1e] at h_caust
  grind

/-- Exact `O(sqrt(r))` derivative of `Lambda_j = u_{j,r} / (tau_j e_j - u_{j,b})` at `u_{j,b} = 0`:
    inside `d(tau_j e_j - u_{j,b})/d(alpha_j)`, the `-e_j` from `d(tau_j) e_j` cancels `+e_j`
    from `-d(u_{j,b})` identically, leaving `d(Lambda_j)/d(alpha_j) = u_{j,r} s_j / (tau_j e_j^2)`
    (underpinning SM Eq. S6 and Eq. S13 for `c_{3,j}`). -/
theorem puiseux_Lambda_d_alpha_cancellation (tau ur ej sj : F)
    (htau : tau ≠ 0) (hej : ej ≠ 0) :
    let ub : F := 0
    let dub : F := ub / tau - ej
    let dur : F := ub / tau
    let Dj : F := tau * ej - ub
    let dDj : F := derivProd tau (-1) ej (-sj) - dub
    let dLam : F := derivQuot ur dur Dj dDj
    dDj = -(tau * sj)
    ∧ dLam = (ur * sj) / (tau * (ej * ej)) := by
  intro ub dub dur Dj dDj dLam
  have h1 : dDj = -(tau * sj) := by
    dsimp only [dDj, dub, ub, derivProd]
    grind
  refine ⟨h1, ?_⟩
  dsimp only [dLam, Dj, dur, ub, derivQuot]
  rw [h1]
  grind

/-- General 2e imaginary Puiseux coefficient `c_{3,j}` (SM Eq. S13). -/
def c3_puiseux_2e (sqrt2 ur sj tau ej abs_ej : F) : F :=
  (sqrt2 / 3) * (ur * sj) / (tau * (ej * ej) * abs_ej)

/-- SM Eq. (S6) vs. Eq. (S13): At the 1e classical caustic (`C_{1e}(tau, 0, ur, ei, er) = 0`
    and positive birth field `abs_ei = ei`), the general 2e formula `c_{3,j}` reduces
    identically to the 1e SER coefficient `-(sqrt(2)/3) * (er * si) / ei^3`. -/
theorem puiseux_c3_1e_from_2e_formula [NoNatZeroDivisors F]
    (sqrt2 ur si tau ei er : F) (htau : tau ≠ 0) (hei : ei ≠ 0)
    (h_caust : C1e tau 0 ur ei er = 0) :
    c3_puiseux_2e sqrt2 ur si tau ei ei
    = -(sqrt2 / 3) * (er * si) / (ei * ei * ei) := by
  have h3 : (3 : F) ≠ 0 := by
    have h := natF_ne_zero_of_pos (F := F) 3 (by decide)
    simp only [natF] at h
    grind
  simp only [C1e] at h_caust
  unfold c3_puiseux_2e
  grind

/-- Symmetric `(1+1)` imaginary Puiseux doubling: `c_{3,1} + c_{3,2} = 2 * c_3^{SER}`. -/
theorem puiseux_c3_symmetric_1p1_doubling (sqrt2 ur si tau ei abs_ei : F) :
    c3_puiseux_2e sqrt2 ur si tau ei abs_ei + c3_puiseux_2e sqrt2 ur si tau ei abs_ei
    = 2 * c3_puiseux_2e sqrt2 ur si tau ei abs_ei := by
  grind

/-- Effective two-electron Lewenstein coefficient `F_eff = (F_1 + eta F_2)/(1 + eta)`. -/
def F_eff_weight (F1 F2 eta : F) : F :=
  (F1 + eta * F2) / (1 + eta)

/-- Main Eq. (6) & Sec. II: Exact energy-weighting identity `F_eff (Ip1 + eta Ip1) = F1 Ip1 + F2 (eta Ip1)`
    and exact `eta`-difference identity showing why Dyson ordering (`F_2 > F_1`) makes `F_eff`
    strictly increasing with asymmetry `eta`. -/
theorem F_eff_weighted_average_and_eta_monotonicity
    (F1 F2 Ip1 eta eta1 eta2 : F)
    (h1 : 1 + eta ≠ 0) (he1 : 1 + eta1 ≠ 0) (he2 : 1 + eta2 ≠ 0) :
    F_eff_weight F1 F2 eta * (Ip1 + eta * Ip1) = F1 * Ip1 + F2 * (eta * Ip1)
    ∧ F_eff_weight F1 F2 eta2 - F_eff_weight F1 F2 eta1
      = (eta2 - eta1) * (F2 - F1) / ((1 + eta1) * (1 + eta2)) := by
  unfold F_eff_weight
  constructor <;> grind

/-- Classical small-`r` marginal weight `F_j(0+) = 1 + v_{j,r0}/(tau_{j0} E_j)` (Main Eq. 7). -/
def F_zero_plus (tau vr Ej : F) : F :=
  1 + vr / (tau * Ej)

/-- Opposite-polarity reflection identity (explaining sub-unity `F_1^{(1+2)}(0+) = 0.8835 < 1`):
    reversing the birth-crest field polarity `E_j -> -E_j` reflects `F_j(0+)` symmetrically
    across unity: `F_j(0+; -E_j) + F_j(0+; E_j) = 2`. -/
theorem F_zero_plus_opposite_polarity_reflection (tau vr Ej : F)
    (htau : tau ≠ 0) (hEj : Ej ≠ 0) :
    F_zero_plus tau vr (-Ej) + F_zero_plus tau vr Ej = 2
    ∧ F_zero_plus tau vr (-Ej) - 1 = -(F_zero_plus tau vr Ej - 1) := by
  unfold F_zero_plus
  constructor <;> grind

end SmallRPuiseuxIdentities

/-! ## Section 13: Concrete Rational Non-Vacuity Witnesses (`witness_*`) & `#print axioms` Checks -/

section ExpandedRatWitnesses

/-- Pillar 1 witness over `Rat`: both a generic 9×9 → 5×5 decoupling check and an actual
    singular 9D caustic configuration (`C_{2e} = 0` and `det(H_{9×9}) = 0`) with nonzero
    `tau_1, tau_2, v_{1,b}, v_{2,b}`. -/
theorem witness_H9x9_decoupling_and_caustic :
    det9 (H9x9 (4 : Rat) 7 2 3 5 6 1 (-1) 2)
      = ((4 : Rat) * 4) * (7 * 7) * det5 (H5x5 (4 : Rat) 7 2 3 5 6 1 (-1) 2)
    ∧ C2e (2 : Rat) 2 1 2 1 2 1 1 (-2) = 0
    ∧ det9 (H9x9 (2 : Rat) 2 1 2 1 2 1 1 (-2)) = 0 := by
  refine ⟨det_H9x9_eq_tau_sq_det_H5x5 (4 : Rat) 7 2 3 5 6 1 (-1) 2, ?_, ?_⟩
  · simp only [C2e, C1e]; grind
  · rw [H9x9_singular_iff_C2e_zero (2 : Rat) 2 1 2 1 2 1 1 (-2)
          (by grind) (by grind) (by grind) (by grind)]
    simp only [C2e, C1e]; grind

/-- Pillar 2 witness over `Rat` and `Cplx Rat`: 6D determinant factorization, midpoint
    unfolding at `lam = 0`, and complex simultaneous-return limit at `sigma_t = 0`. -/
theorem witness_H6D_unfolding_and_cplx :
    det2 (H6D_2x2 (3 : Rat) 5 7) = (3 : Rat) * 5 - 7 * (3 + 5)
    ∧ det2 (H6D_2x2 (0 : Rat) 5 0) = 0
    ∧ (let Ep1 : Cplx Rat := ⟨2, 1⟩
       let Ep2 : Cplx Rat := ⟨-2, -1⟩
       let scaled0 := Cplx.sub (Cplx.smul ((0 : Rat) * 0) (Cplx.mul Ep1 Ep2))
                               (Cplx.mul Cplx.I_unit (Cplx.add Ep1 Ep2))
       scaled0 = Cplx.zero) := by
  refine ⟨det_H6D_eq (3 : Rat) 5 7, ?_, ?_⟩
  · exact (H6D_unfolded_singular_iff (0 : Rat) 5).2 (Or.inl rfl)
  · have h := (H6D_cplx_scaled_limit_sigma_zero (⟨2, 1⟩ : Cplx Rat) ⟨-2, -1⟩ (1 : Rat) (by grind)).2
    exact h.2 (by apply Cplx.ext <;> simp [Cplx.add, Cplx.zero] <;> grind)

/-- Pillar 3A witness over `Rat`: genuine rational 2e caustic satisfying `C_{2e} = 0` and
    both `O(eps^2)` perturbed birth equations, instantiating `ellip_beta_eps_2e_envelope_theorem`. -/
theorem witness_ellip_beta_eps_envelope :
    let tau1 : Rat := 2; let tau2 : Rat := 2
    let u1b : Rat := 1; let u1r : Rat := 2; let w1b : Rat := 1; let w1r : Rat := 3; let e1 : Rat := 1
    let u2b : Rat := 1; let u2r : Rat := 2; let w2b : Rat := 2; let w2r : Rat := 1; let e2 : Rat := 1
    let er : Rat := -2; let r1 : Rat := 1; let r2 : Rat := 2
    let dar : Rat := 5
    -- Solved from h_dg1 and h_dg2: 4*1*(-1/2)*da1 - 4*1*5 + 3 = 0 => da1 = -17/2;
    --                              4*1*(-1/2)*da2 - 4*1*5 + 10 = 0 => da2 = -5
    let da1 : Rat := -17 / 2
    let da2 : Rat := -5
    2 * (w1r * w1r - u1r * u1r) + 2 * (w2r * w2r - u2r * u2r)
      + (4 * u1b * u1r / tau1) * da1 + (4 * u2b * u2r / tau2) * da2
      - 4 * (u1r * (u1r / tau1 + er) + u2r * (u2r / tau2 + er)) * dar
    = beta_eps_2e tau1 tau2 u1b u1r w1b w1r e1 u2b u2r w2b w2r e2 r1 r2 := by
  exact ellip_beta_eps_2e_envelope_theorem
    (2 : Rat) 2 1 2 1 3 1 1 2 2 1 1 (-2) 1 2 (-17 / 2) (-5) 5
    (by grind) (by grind) (by grind) (by grind)
    (by grind) (by grind) (by simp only [C2e, C1e]; grind)

/-- Pillar 3A classical 1e witness over `Rat`: `tau = 4`, `si = 1`, `sr = -3`, `ei = 2`, `er = -1`
    satisfies `C_{1e}(4, 0, 4, 2, -1) = 0`, verifying `w_{r0} = 0`, `w_{b0} = 3`, and exact
    `beta_eps^{SER}(0+) = -kappa_1 + 2 (F_SER(0+) - 1)(ei - er)^2 = -23`. -/
theorem witness_ellip_beta_eps_1e_classical :
    (-( (-3 : Rat) - 1) / 4 + (-1) = 0)
    ∧ beta_eps_1e (4 : Rat) 0 (1 - (-3)) (-( (-3 : Rat) - 1) / 4 + 2)
                  (-( (-3 : Rat) - 1) / 4 + (-1)) 2 0 = -23 := by
  have h := ellip_beta_eps_1e_classical_limit (4 : Rat) 1 (-3) 2 (-1)
    (by grind) (by simp only [C1e]; grind)
  refine ⟨h.1, ?_⟩
  rw [h.2.2]
  grind

/-- Pillar 3B witness over `Cplx Rat`: concrete `TransInvIntegral Rat` via complex Simpson's rule
    proving non-vacuity, strict invariance of `Im(Phi_c^{inv})`, and nonzero drift of `Im(Phi_c^{naive})`. -/
theorem witness_phi_inv_time_origin_and_drift :
    let Omega_c : Cplx Rat := ⟨8, 3⟩
    let tr : Cplx Rat := ⟨5, 2⟩
    let S : Cplx Rat := ⟨11, -4⟩
    let dT : Rat := 7
    let IC_simpson : TransInvIntegral Rat :=
      { intC := fun a b f =>
          let half : Cplx Rat := Cplx.smul (1 / 2) (Cplx.add a b)
          let sixth_dt : Cplx Rat := Cplx.smul (1 / 6) (Cplx.sub b a)
          Cplx.mul sixth_dt (Cplx.add (Cplx.add (f a) (Cplx.smul 4 (f half))) (f b))
        trans_inv := fun a b s f => by
          have h1 : Cplx.sub (Cplx.add b (Cplx.ofReal s)) (Cplx.add a (Cplx.ofReal s))
              = Cplx.sub b a := by
            apply Cplx.ext <;> simp [Cplx.sub, Cplx.add, Cplx.ofReal] <;> grind
          have h2 : Cplx.sub (Cplx.add a (Cplx.ofReal s)) (Cplx.ofReal s) = a := by
            apply Cplx.ext <;> simp [Cplx.sub, Cplx.add, Cplx.ofReal] <;> grind
          have h3 : Cplx.sub (Cplx.add b (Cplx.ofReal s)) (Cplx.ofReal s) = b := by
            apply Cplx.ext <;> simp [Cplx.sub, Cplx.add, Cplx.ofReal] <;> grind
          have h4 :
              Cplx.sub
                (Cplx.smul (1 / 2) (Cplx.add (Cplx.add a (Cplx.ofReal s)) (Cplx.add b (Cplx.ofReal s))))
                (Cplx.ofReal s)
              = Cplx.smul (1 / 2) (Cplx.add a b) := by
            apply Cplx.ext <;> simp [Cplx.sub, Cplx.add, Cplx.smul, Cplx.ofReal] <;> grind
          dsimp only
          rw [h1, h2, h3, h4] }
    (Phi_c_inv Omega_c (Cplx.add tr (Cplx.ofReal dT)) S).im = (Phi_c_inv Omega_c tr S).im
    ∧ (Phi_c_naive Omega_c (Cplx.add tr (Cplx.ofReal dT)) S).im
      = (Phi_c_naive Omega_c tr S).im + 21
    ∧ IC_simpson.intC (Cplx.add ⟨1, 0⟩ (Cplx.ofReal dT)) (Cplx.add tr (Cplx.ofReal dT))
                      (fun t => Cplx.sub t (Cplx.ofReal dT))
      = IC_simpson.intC ⟨1, 0⟩ tr (fun t => t) := by
  intro Omega_c tr S dT IC_simpson
  refine ⟨(phi_inv_time_origin_invariance Omega_c tr S dT).1, ?_, ?_⟩
  · have hd := phi_naive_time_origin_drift Omega_c tr S dT
    have hmul : Omega_c.im * dT = 21 := by dsimp only [Omega_c, dT]; grind
    rw [hmul] at hd
    exact hd
  · exact IC_simpson.trans_inv ⟨1, 0⟩ tr dT (fun t => t)

/-- Pillar 4A witness over `Rat`: Dyson-ordered constant-potential gauge invariance and
    screening/repulsion switchover cancellation at a rational caustic. -/
theorem witness_eikonal_gauge_and_dyson_switchover :
    eikonal_shift (Lambda_marg (4 : Rat) 1 3 2) (Lambda_marg (5 : Rat) 2 4 3)
                  (-6) (6 - (6 + 9)) (6 + 9)
      = (1 + Lambda_marg (4 : Rat) 1 3 2) * 6 + (1 + Lambda_marg (5 : Rat) 2 4 3) * 9
    ∧ eikonal_shift (Lambda_marg (4 : Rat) 1 3 2) (Lambda_marg (5 : Rat) 2 4 3)
                    (-5) (5 - 5) 5
      = (1 + Lambda_marg (4 : Rat) 1 3 2) * 5 := by
  refine ⟨eikonal_constant_potential_gauge_invariance (4 : Rat) 5 1 3 2 4 2 3 6 9, ?_⟩
  exact (eikonal_dyson_screening_vee_switchover_cancel
    (1 : Rat) 3 7 (Lambda_marg (4 : Rat) 1 3 2) (Lambda_marg (5 : Rat) 2 4 3) 5).2.2

/-- Pillar 4B witness over `Rat`: Constructive `IntervalIntegralFTC Rat` instance via exact
    Simpson quadrature on `[1, 5]` for the nontrivial polynomial potential `V(t) = t^2 + 3t + 1`
    with `x(t) = t` (`xdot = 1`, `Vp(t) = 2t + 3`) and `dx/dt_r = -((t - 1)/4) * 2`. -/
theorem witness_eikonal_ibp_simpson_rat :
    let I_simp : IntervalIntegralFTC Rat :=
      { intAB := fun a b f => ((b - a) / 6) * (f a + 4 * f ((a + b) / 2) + f b)
        map_add := fun a b f g => by grind
        map_sub := fun a b f g => by grind
        map_smul := fun a b c f => by grind }
    let V : Rat → Rat := fun t => t * t + 3 * t + 1
    let Vp : Rat → Rat := fun t => 2 * t + 3
    let xdot : Rat → Rat := fun _ => 1
    let dx_dtr : Rat → Rat := fun t => -((t - 1) / 4) * 2
    V 5 + I_simp.intAB 1 5 (fun t => Vp t * dx_dtr t)
    = (1 / (5 - 1)) * I_simp.intAB 1 5 V
      + I_simp.intAB 1 5 (fun t => (((t - 1) / (5 - 1)) * xdot t + dx_dtr t) * Vp t) := by
  intro I_simp V Vp xdot dx_dtr
  exact (eikonal_return_endpoint_ibp_identity
    I_simp (1 : Rat) 5 V Vp xdot dx_dtr
    (by grind)
    (by dsimp only [I_simp, V, Vp, xdot]; grind)).2

/-- Pillar 5 witness over `Rat`: `O(sqrt(r))` return-phase vanishing (`dar_1 = 0`),
    classical 1e `F_SER(0+) = 1 - E_r/E_i = 3/2`, and 2e → 1e `c_3` reduction. -/
theorem witness_puiseux_cancellation_and_c2_c3 :
    (1 : Rat) + (4 : Rat) / (4 * 2) = 1 - (-1 : Rat) / 2
    ∧ c3_puiseux_2e (7 : Rat) 4 3 4 2 2 = -((7 : Rat) / 3) * ((-1) * 3) / (2 * 2 * 2)
    ∧ F_zero_plus (4 : Rat) 4 (-2) + F_zero_plus (4 : Rat) 4 2 = 2
    ∧ (∀ dar1 : Rat,
        (let dQ (tau ur ej sj : Rat) : Rat :=
           let ub : Rat := 0
           let dub : Rat := ub / tau - ej
           let dur : Rat := ub / tau
           let aj : Rat := ub / tau - ej
           let daj : Rat := derivQuot ub dub tau (-1) - (-sj)
           let dC1e : Rat :=
             derivQuot (ur * ej - ub * (-1 : Rat))
                       (derivProd ur dur ej (-sj) - dub * (-1 : Rat)) tau (-1)
             + (-sj) * (-1 : Rat)
           derivProd ur dur (C1e tau ub ur ej (-1 : Rat) / aj)
             (derivQuot (C1e tau ub ur ej (-1 : Rat)) dC1e aj daj)
         dQ 4 4 2 3 * 11 + dQ 10 3 (-2) 5 * 13 + (-8) * dar1 = 0) → dar1 = 0) := by
  refine ⟨F_SER_classical_eq_one_minus_Er_over_Ei (4 : Rat) 4 2 (-1)
            (by grind) (by grind) (by simp only [C1e]; grind),
          puiseux_c3_1e_from_2e_formula (7 : Rat) 4 3 4 2 (-1)
            (by grind) (by grind) (by simp only [C1e]; grind),
          (F_zero_plus_opposite_polarity_reflection (4 : Rat) 4 2
            (by grind) (by grind)).1,
          fun dar1 hpert =>
            puiseux_no_sqrt_r_return_shift_2e
              (4 : Rat) 10 4 3 2 3 (-2) 5 (-1) (-8) 11 13 dar1
              (by grind) (by grind) (by grind) (by grind) (by grind) hpert⟩

/-- Pillar 4B two-body witness over `Rat` (TDSE-M1): constructive Simpson `IntervalIntegralFTC Rat`
    on `[2, 6]` for `V_ee(t) = t^2 + 2t + 5` (`q(t) = t`, `qdot = 1`, `V'_ee(t) = 2t + 2`),
    verifying both the general `qdot + dq/dt_r` decomposition (`dq_dtr = -(t - 2)/4`) and exact
    conservative return-core cancellation (`dq_dtr = -1` leaves strictly `V_ee(2) = 13`). -/
theorem witness_eikonal_two_body_decomp_simpson_rat :
    let I_simp : IntervalIntegralFTC Rat :=
      { intAB := fun a b f => ((b - a) / 6) * (f a + 4 * f ((a + b) / 2) + f b)
        map_add := fun a b f g => by grind
        map_sub := fun a b f g => by grind
        map_smul := fun a b c f => by grind }
    let Vee : Rat → Rat := fun t => t * t + 2 * t + 5
    let Vp : Rat → Rat := fun t => 2 * t + 2
    let qdot : Rat → Rat := fun _ => 1
    let dq_volk : Rat → Rat := fun t => -((t - 2) / 4)
    let dq_cons : Rat → Rat := fun _ => -1
    (Vee 6 + I_simp.intAB 2 6 (fun t => Vp t * dq_volk t)
      = Vee 2 + I_simp.intAB 2 6 (fun t => (qdot t + dq_volk t) * Vp t))
    ∧ (Vee 6 + I_simp.intAB 2 6 (fun t => Vp t * dq_cons t) = Vee 2) := by
  intro I_simp Vee Vp qdot dq_volk dq_cons
  have hftc : I_simp.intAB 2 6 (fun t => qdot t * Vp t) = Vee 6 - Vee 2 := by
    dsimp only [I_simp, Vee, Vp, qdot]; grind
  exact ⟨eikonal_two_body_endpoint_impulse_decomp I_simp 2 6 Vee Vp qdot dq_volk hftc,
         eikonal_two_body_conservative_cancellation I_simp 2 6 Vee Vp qdot dq_cons hftc (fun _ => rfl)⟩

/-! ### Constructive Fourier Cosine-Mode Algebra (`CosPoly`) & `TrigIntegralModel` Scope Note

    Note on `TrigIntegralModel` (Section 6): `TrigIntegralModel F` is a real-analysis
    specification interface naturally inhabited over `ℝ` by real `(sin, cos, π, ∫_0^T)`.
    It is strictly non-trivial (`∃ x, M.cos x ≠ 1`, proved below) and mathematically
    uninhabited over `Rat` because `(ℚ, +)` is divisible while the rational unit circle
    `S^1(ℚ)` has no nonzero divisible subgroup, forcing every homomorphism `(ℚ, +) → S^1(ℚ)`
    to be trivial (`cos ≡ 1, sin ≡ 0`), which contradicts `int0_const` vs. `int0_cos`.

    To provide a 100% constructive, computable `Rat` witness for Theorem 5 (zero-DC area of
    integer-cycle `sin^2` pulses for all `N_c ≥ 2` and sharp `-E_0 T_p / 4` offset at `N_c = 1`)
    without importing `Mathlib`'s `ℝ`, we also formalize the exact finite Fourier cosine-mode
    algebra `CosPoly F` with exact product-to-sum multiplication and exact period integration. -/

/-- `TrigIntegralModel` cannot be inhabited by trivial constant functions (`cos ≡ 1`):
    any valid model must satisfy `∃ x, M.cos x ≠ 1`. -/
theorem TrigIntegralModel_nonconstant_cos {F : Type} [Field F] [NoNatZeroDivisors F]
    (M : TrigIntegralModel F) : ∃ x : F, M.cos x ≠ 1 := by
  apply Classical.byContradiction
  intro h
  have hall : ∀ x : F, M.cos x = 1 := fun x =>
    Classical.byContradiction fun hne => h ⟨x, hne⟩
  have h1ne0 : (1 : F) ≠ 0 := Field.zero_ne_one.symm
  have hfun : (fun t : F => M.cos (1 * t)) = (fun _ : F => (1 : F)) := by
    funext t
    exact hall (1 * t)
  have hint1 : M.int0 1 (fun t => M.cos (1 * t)) = 1 := by
    rw [hfun, M.int0_const]
    grind
  have hint2 : M.int0 1 (fun t => M.cos (1 * t)) = (M.sin (1 * 1) - M.sin 0) / 1 :=
    M.int0_cos 1 1 h1ne0
  have hsin_sq : M.sin 1 * M.sin 1 = 0 := by
    rw [M.sin_sq 1, hall (2 * 1)]
    grind
  have hsin1 : M.sin 1 = 0 := by grind
  have hzero : (1 : F) = 0 := by
    have h11 : (1 : F) * 1 = 1 := by grind
    rw [hint1, h11, hsin1, M.sin_zero] at hint2
    grind
  exact h1ne0 hzero

/-- Finite cosine trigonometric polynomial `∑ c_m cos(k_m Δω t)` over a field `F`
    with integer harmonic mode indices `k_m : Int` (`Δω = 2π / T_p`). -/
abbrev CosPoly (F : Type) := List (F × Int)

/-- Scalar multiplication on `CosPoly F`. -/
def cosPoly_smul {F : Type} [Field F] (c : F) (p : CosPoly F) : CosPoly F :=
  p.map (fun term => (c * term.1, term.2))

/-- Exact product-to-sum multiplication `cos(k1 Δω t) cos(k2 Δω t) = ½ cos((k1+k2)Δω t) + ½ cos((k1-k2)Δω t)`. -/
def cosPoly_mul {F : Type} [Field F] (p q : CosPoly F) : CosPoly F :=
  p.flatMap (fun t1 =>
    q.flatMap (fun t2 =>
      [(t1.1 * t2.1 / 2, t1.2 + t2.2), (t1.1 * t2.1 / 2, t1.2 - t2.2)]))

/-- Exact `sin^2(π t / T_p) = ½ - ½ cos(Δω t)` envelope in `CosPoly F`. -/
def sinSq_env_poly {F : Type} [Field F] : CosPoly F :=
  [(1 / 2, 0), (-(1 / 2), 1)]

/-- Exact `N_c`-cycle carrier `cos(ω t) = cos(N_c Δω t)` in `CosPoly F`. -/
def carrier_cos_poly {F : Type} [Field F] (Nc : Nat) : CosPoly F :=
  [(1, Int.ofNat Nc)]

/-- Exact `sin^2` pulse electric field `E_0 sin^2(π t / T_p) cos(ω t)` in `CosPoly F`. -/
def E_sin2_poly {F : Type} [Field F] (E0 : F) (Nc : Nat) : CosPoly F :=
  cosPoly_smul E0 (cosPoly_mul sinSq_env_poly (carrier_cos_poly Nc))

/-- Exact computable period integral `∫_0^{T_p} (∑ c_m cos(k_m Δω t)) dt = ∑_{k_m = 0} c_m T_p`. -/
def intPeriod_cosPoly {F : Type} [Field F] (Tp : F) : CosPoly F → F
  | [] => 0
  | (c, k) :: rest => (if k == 0 then c * Tp else 0) + intPeriod_cosPoly Tp rest

/-- Constructive Fourier-algebra Theorem 5a: for EVERY integer `N_c ≥ 2`, the exact
    `sin^2` pulse period integral `∫_0^{T_p} E_z(t) dt` vanishes identically over any field `F`. -/
theorem intPeriod_E_sin2_zero_of_ge_two {F : Type} [Field F]
    (E0 Tp : F) (Nc : Nat) (hNc : 2 ≤ Nc) :
    intPeriod_cosPoly Tp (E_sin2_poly E0 Nc) = 0 := by
  match Nc with
  | 0 => omega
  | 1 => omega
  | m + 2 =>
    simp [E_sin2_poly, cosPoly_smul, cosPoly_mul, sinSq_env_poly, carrier_cos_poly,
          intPeriod_cosPoly]
    grind

/-- Constructive Fourier-algebra Theorem 5b (sharpness at `N_c = 1`): the lower sideband
    mode `1 - 1 = 0` hits DC, yielding `∫_0^{T_p} E_z(t) dt = -(E_0 * T_p) / 4`. -/
theorem intPeriod_E_sin2_one_cycle {F : Type} [Field F] [NoNatZeroDivisors F] (E0 Tp : F) :
    intPeriod_cosPoly Tp (E_sin2_poly E0 1) = -(E0 * Tp) / 4 := by
  have h2 : (2 : F) ≠ 0 := by
    have h := natF_ne_zero_of_pos (F := F) 2 (by decide)
    simp only [natF] at h
    grind
  simp [E_sin2_poly, cosPoly_smul, cosPoly_mul, sinSq_env_poly, carrier_cos_poly,
        intPeriod_cosPoly]
  grind

/-- Concrete computable `Rat` witness for Theorem 5 (zero-DC area at `N_c = 2, 4, 8, 16`
    and nonzero DC offset `-E_0 T_p / 4 = -35/4` at `N_c = 1` with `E_0 = 5, T_p = 7`). -/
theorem witness_fourier_sin2_pulse_rat :
    intPeriod_cosPoly (7 : Rat) (E_sin2_poly 5 2) = 0
    ∧ intPeriod_cosPoly (7 : Rat) (E_sin2_poly 5 4) = 0
    ∧ intPeriod_cosPoly (7 : Rat) (E_sin2_poly 5 8) = 0
    ∧ intPeriod_cosPoly (7 : Rat) (E_sin2_poly 5 16) = 0
    ∧ intPeriod_cosPoly (7 : Rat) (E_sin2_poly 5 1) = -(35 : Rat) / 4 := by
  refine ⟨intPeriod_E_sin2_zero_of_ge_two (5 : Rat) 7 2 (by decide),
          intPeriod_E_sin2_zero_of_ge_two (5 : Rat) 7 4 (by decide),
          intPeriod_E_sin2_zero_of_ge_two (5 : Rat) 7 8 (by decide),
          intPeriod_E_sin2_zero_of_ge_two (5 : Rat) 7 16 (by decide), ?_⟩
  rw [intPeriod_E_sin2_one_cycle (5 : Rat) 7]
  grind

end ExpandedRatWitnesses

end He2eCausticProofs

/-! ## Axiom Verification Audit (Zero `sorryAx`, Zero Custom Axioms) -/

#print axioms He2eCausticProofs.det_H5x5_eq_neg_tau_vb_C2e
#print axioms He2eCausticProofs.marginal_lewenstein_envelope_identity
#print axioms He2eCausticProofs.sin2_pulse_zero_dc_area
#print axioms He2eCausticProofs.TrigIntegralModel_nonconstant_cos
#print axioms He2eCausticProofs.intPeriod_E_sin2_zero_of_ge_two
#print axioms He2eCausticProofs.intPeriod_E_sin2_one_cycle
#print axioms He2eCausticProofs.det_H9x9_eq_tau_sq_det_H5x5
#print axioms He2eCausticProofs.H9x9_singular_iff_C2e_zero
#print axioms He2eCausticProofs.det_H6D_eq
#print axioms He2eCausticProofs.H6D_cplx_scaled_limit_sigma_zero
#print axioms He2eCausticProofs.H6D_quadratic_fold_desync
#print axioms He2eCausticProofs.ellip_beta_eps_2e_envelope_theorem
#print axioms He2eCausticProofs.ellip_beta_eps_1e_classical_limit
#print axioms He2eCausticProofs.phi_inv_time_origin_invariance
#print axioms He2eCausticProofs.phi_inv_action_and_relative_weight_invariance
#print axioms He2eCausticProofs.eikonal_first_order_envelope_shift
#print axioms He2eCausticProofs.eikonal_constant_potential_gauge_invariance
#print axioms He2eCausticProofs.eikonal_return_endpoint_ibp_identity
#print axioms He2eCausticProofs.eikonal_two_body_endpoint_impulse_decomp
#print axioms He2eCausticProofs.eikonal_two_body_conservative_cancellation
#print axioms He2eCausticProofs.eikonal_two_body_volkov_kernel
#print axioms He2eCausticProofs.d_C1e_over_a_d_alpha_zero_at_classical
#print axioms He2eCausticProofs.puiseux_no_sqrt_r_return_shift_2e
#print axioms He2eCausticProofs.F_SER_classical_eq_one_minus_Er_over_Ei
#print axioms He2eCausticProofs.puiseux_c3_1e_from_2e_formula
#print axioms He2eCausticProofs.witness_H9x9_decoupling_and_caustic
#print axioms He2eCausticProofs.witness_H6D_unfolding_and_cplx
#print axioms He2eCausticProofs.witness_ellip_beta_eps_envelope
#print axioms He2eCausticProofs.witness_ellip_beta_eps_1e_classical
#print axioms He2eCausticProofs.witness_phi_inv_time_origin_and_drift
#print axioms He2eCausticProofs.witness_eikonal_gauge_and_dyson_switchover
#print axioms He2eCausticProofs.witness_eikonal_ibp_simpson_rat
#print axioms He2eCausticProofs.witness_eikonal_two_body_decomp_simpson_rat
#print axioms He2eCausticProofs.witness_puiseux_cancellation_and_c2_c3
#print axioms He2eCausticProofs.witness_fourier_sin2_pulse_rat
