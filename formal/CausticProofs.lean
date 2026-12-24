/-
  CausticProofs.lean
  ==================
  Machine-verified Lean 4 (v4.35.0, pure core Init — zero `sorry`, zero `axiom`)
  formalization of the core algebraic and calculus identities for two-electron
  double-electron recombination (DER) quantum-orbit caustics (`notes/theory.md`).

  Verified theorems:
    1. 1e SER 3x3 <-> 2x2 Schur-complement determinant factorization & C_1e (Eqs. 8-12)
    2. 2e DER 5x5 <-> 3x3 Schur-complement determinant factorization, block Gauss-Schur
       matrix factorization, additive 1e decomposition & C_2e (Theorem 1, Eqs. 29-37, 39)
    3. Exact symmetric (1+1) = 2 * SER reduction & corank-1 antisymmetric eigenvector
       (Theorem 3, Eqs. 44-45; Sec. 4.1)
    4. Exact all-(r1, r2) marginal Lewenstein envelope identity d(Omega_c)/d(Ip_j)
       (Theorem 2, Eq. 42)
    5. Exact 5D envelope-theorem cancellation of saddle-point derivatives in dPhi/dI
       and exact kinetic-action reduction for dipole-phase slope alpha_I (Theorem 4, Eqs. 52-53)
    6. Exact zero-DC net area of integer-cycle sin^2 laser pulses for all N_c >= 2,
       plus sharpness counterexample at N_c = 1 (Theorem 5, Eq. 67)
    7. Concrete instantiation witnesses over `Rat` proving non-vacuity of all typeclasses.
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

end He2eCausticProofs
