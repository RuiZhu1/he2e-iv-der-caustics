# Semiclassical Quantum-Orbit Caustic Theory of Two-Electron Double-Electron Recombination (DER)

This document establishes the complete, self-contained semiclassical quantum-orbit caustic theory of strong-field double-electron recombination (DER), generalizing the single-electron Lewenstein cutoff law $\hbar\Omega_c^{\mathrm{SER}} \simeq 3.17\,U_p + 1.32\,I_p$ [Lewenstein *et al.*, Phys. Rev. A **49**, 2117 (1994)] to correlated two-electron recombination across all return-order families $(1+1)$, $(1+2)$, and $(1+3)$, arbitrary ionization-potential asymmetries $\eta = I_{p2}/I_{p1}$, finite laser pulse envelopes, Coulomb and mutual electron-electron ($V_{ee}$) perturbations, and weak driving ellipticity.

All conventions match the verified LineShine 3D+3D and 1D+1D time-dependent Schrödinger equation (TDSE) benchmarks in `legacy_code/`. Core algebraic and calculus identities are machine-verified with zero `sorry` and zero axioms in `formal/CausticProofs.lean`.

---

## 0. Atomic-Unit Conventions and Dimensionless Scaling

We work in Hartree atomic units ($\hbar = m_e = e = 4\pi\varepsilon_0 = 1$), with energy conversion $1\,\mathrm{Ha} = 27.211386245988\,\mathrm{eV}$ and atomic intensity unit $I_{\mathrm{a.u.}} = 3.5094452 \times 10^{16}\,\mathrm{W/cm}^2$, so peak linear-polarization intensity satisfies $I = E_0^2 I_{\mathrm{a.u.}}$. For reference helium at $\lambda = 400\,\mathrm{nm}$: $\omega = 0.11390838\,\mathrm{a.u.}$ ($\hbar\omega = 3.0996\,\mathrm{eV}$), optical period $T_0 = 2\pi/\omega = 55.1600\,\mathrm{a.u.}$, $I_{p1} = 24.5874\,\mathrm{eV}$ ($0.903570\,\mathrm{Ha}$), $I_{p2} = 54.4178\,\mathrm{eV}$ ($1.999817\,\mathrm{Ha}$; bare $\mathrm{He}^+$ nonrelativistic limit $2.000000\,\mathrm{Ha} = 54.4228\,\mathrm{eV}$), total double-ionization energy $I_0 = I_{p1} + I_{p2} = 79.0052\,\mathrm{eV}$, and asymmetry ratio $\eta_{\mathrm{He}} = I_{p2}/I_{p1} = 2.21324$.

For an arbitrary linearly polarized driving field $E_z(t)$ along $\hat{\mathbf{z}}$, the vector potential $A_z(t)$ and its time integral (displacement primitive) $\mathcal{X}(t)$ satisfy

$$
E_z(t) = -\dot{A}_z(t), \qquad A_z(t) = -\int^{t} E_z(t')\,dt', \qquad \mathcal{X}(t) = \int^{t} A_z(t')\,dt'. \tag{1}
$$

For a continuous-wave (CW) monochromatic field of amplitude $E_0$ and angular frequency $\omega$,

$$
E_z(t) = E_0 \cos(\omega t), \qquad A_z(t) = -A_0 \sin(\omega t), \qquad \mathcal{X}(t) = \frac{A_0}{\omega}\cos(\omega t), \qquad A_0 = \frac{E_0}{\omega}. \tag{2}
$$

The ponderomotive energy is $U_p = E_0^2/(4\omega^2) = A_0^2/4$, hence $A_0 = 2\sqrt{U_p}$. Because the electron charge is $q = -1$, Newton's equation in the field is $\ddot{z}(t) = -E_z(t) = \dot{A}_z(t)$, so the kinetic velocity of a Volkov electron with conserved canonical momentum $p$ is $v(t) = p + A_z(t)$.

Introducing dimensionless phases $\alpha = \omega t$, excursion phase $\tau = \alpha_r - \alpha_i = \omega(t_r - t_i)$, dimensionless canonical momentum $k = p/A_0 = p/(2\sqrt{U_p})$, and dimensionless ionization-potential ratios

$$
r = \frac{I_p}{U_p} = 2\gamma^2 \quad (1\mathrm{e}), \qquad r_1 = \frac{I_{p1}}{U_p}, \quad r_2 = \frac{I_{p2}}{U_p}, \quad \eta = \frac{I_{p2}}{I_{p1}} = \frac{r_2}{r_1}, \quad I_0 = I_{p1} + I_{p2}, \tag{3}
$$

(where $\gamma = \sqrt{I_p/(2U_p)}$ is the Keldysh parameter), the CW kinetic velocity and kinetic energy become

$$
v(t) = A_0 (k - \sin\alpha) \equiv A_0 u(\alpha), \qquad \frac{1}{2}v(t)^2 = 2 U_p (k - \sin\alpha)^2 = 2 U_p u(\alpha)^2. \tag{4}
$$

---

## 1. Exact Single-Electron (1e) SER Benchmark Derivation

### 1.1 Action, Saddle-Point Equations, and Sign of Tunneling Damping

In the single-electron strong-field approximation (Lewenstein SFA), the harmonic dipole amplitude at photon energy $\Omega$ ($\hbar = 1$) is the three-dimensional oscillatory integral

$$
D_{1\mathrm{e}}(\Omega) \propto \int dt_r \int_{-\infty}^{t_r} dt_i \int dp \, g_{1\mathrm{e}}(p, t_i, t_r) \, \exp\!\left[i \Phi_{1\mathrm{e}}(p, t_i, t_r; \Omega)\right], \tag{5}
$$

with slowly varying ionization/recombination prefactor $g_{1\mathrm{e}}$ and exact total phase (action)

$$
\Phi_{1\mathrm{e}}(p, t_i, t_r; \Omega) = \Omega t_r - S_{1\mathrm{e}}(p, t_i, t_r), \qquad S_{1\mathrm{e}}(p, t_i, t_r) = \int_{t_i}^{t_r} \left[\frac{1}{2}\big(p + A_z(t)\big)^2 + I_p\right] dt. \tag{6}
$$

**Physical sign check (sub-barrier damping):** Because the integrand carries $\exp(i\Phi_{1\mathrm{e}}) = \exp(i\operatorname{Re}\Phi_{1\mathrm{e}} - \operatorname{Im}\Phi_{1\mathrm{e}})$, physical exponential tunneling attenuation requires $\operatorname{Im}(\Phi_{1\mathrm{e}}) > 0$, i.e. $\operatorname{Im}(S_{1\mathrm{e}}) < 0$. Near a field crest $E_z(t_0) > 0$, integrating from complex birth time $t_i = t_0 + i\tau_{\mathrm{tun}}$ ($\tau_{\mathrm{tun}} = \sqrt{2I_p}/E_z(t_0) > 0$) down to $t_0$ along $t = t_0 + is$ ($s: \tau_{\mathrm{tun}} \to 0$) gives $\operatorname{Im}(S_{1\mathrm{e}}) = -\int_0^{\tau_{\mathrm{tun}}}(I_p - \frac{1}{2}E_z^2 s^2)\,ds = -(2I_p)^{3/2}/(3E_z) < 0$, so $|\exp(i\Phi_{1\mathrm{e}})|^2 = \exp[-2(2I_p)^{3/2}/(3E_z)]$. Thus physical tunneling saddle points lie strictly in the **upper half-plane** $\operatorname{Im}(t_i) > 0$.

Define the birth and return kinetic velocities $v_i = p + A_z(t_i)$, $v_r = p + A_z(t_r)$, excursion duration $\tau = t_r - t_i$, and instantaneous fields $E_i = E_z(t_i) = -\dot{A}_z(t_i)$, $E_r = E_z(t_r) = -\dot{A}_z(t_r)$. The exact 3D gradient $\nabla \Phi_{1\mathrm{e}} = (\partial_p \Phi_{1\mathrm{e}}, \partial_{t_i}\Phi_{1\mathrm{e}}, \partial_{t_r}\Phi_{1\mathrm{e}})^T = \mathbf{0}$ yields the Lewenstein saddle-point equations (valid for any pulse $E_z(t) = -\dot{A}_z(t)$):

$$
\frac{\partial \Phi_{1\mathrm{e}}}{\partial p} = -\int_{t_i}^{t_r} \big(p + A_z(t)\big)\,dt = 0 \implies p_{\mathrm{st}}(t_i, t_r) = -\frac{\mathcal{X}(t_r) - \mathcal{X}(t_i)}{t_r - t_i}, \tag{7a}
$$

$$
\frac{\partial \Phi_{1\mathrm{e}}}{\partial t_i} = \frac{1}{2} v_i^2 + I_p = 0, \tag{7b}
$$

$$
\frac{\partial \Phi_{1\mathrm{e}}}{\partial t_r} = \Omega - \left(\frac{1}{2} v_r^2 + I_p\right) = 0. \tag{7c}
$$

For a CW field, Eq. (7a) gives $k_{\mathrm{st}}(\alpha_i, \alpha_r) = -(\cos\alpha_r - \cos\alpha_i)/(\alpha_r - \alpha_i)$, Eq. (7b) reads $f_{1\mathrm{e}}(\alpha_i, \alpha_r) \equiv 2(k_{\mathrm{st}} - \sin\alpha_i)^2 + r = 0$, and Eq. (7c) reads $\Omega_{\mathrm{sp}}(\alpha_i, \alpha_r)/U_p \equiv 2(k_{\mathrm{st}} - \sin\alpha_r)^2 + r = \Omega/U_p$.

### 1.2 Exact $3 \times 3$ Hessian and $2 \times 2$ Schur-Complement Fold Condition

Differentiating Eqs. (7a)–(7c) with respect to $(p, t_i, t_r)$ yields the exact symmetric $3 \times 3$ action Hessian $H_{3\times 3} = \nabla^2 \Phi_{1\mathrm{e}}$:

$$
H_{3\times 3} = \begin{pmatrix}
-\tau & v_i & -v_r \\
v_i & -v_i E_i & 0 \\
-v_r & 0 & v_r E_r
\end{pmatrix}. \tag{8}
$$

For any nonzero excursion time $\tau = t_r - t_i \neq 0$, eliminating $p$ via the exact Schur complement of the $(1,1)$ pivot $A = (-\tau)$ yields the exact $2 \times 2$ reduced time-domain Hessian $S_{2\times 2} = \nabla^2_{(t_i, t_r)} \widetilde{\Phi}_{1\mathrm{e}}$ (where $\widetilde{\Phi}_{1\mathrm{e}}(t_i, t_r; \Omega) = \Phi_{1\mathrm{e}}(p_{\mathrm{st}}(t_i, t_r), t_i, t_r; \Omega)$):

$$
S_{2\times 2} = \begin{pmatrix}
v_i\left(\dfrac{v_i}{\tau} - E_i\right) & -\dfrac{v_i v_r}{\tau} \\[8pt]
-\dfrac{v_i v_r}{\tau} & v_r\left(\dfrac{v_r}{\tau} + E_r\right)
\end{pmatrix}, \qquad J_{2\times 2} \equiv \frac{\partial (f_{1\mathrm{e}}, \Omega_{\mathrm{sp}})}{\partial (t_i, t_r)} = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix} S_{2\times 2}, \tag{9}
$$

using the exact stationary-momentum derivatives $\partial_{t_i} p_{\mathrm{st}} = v_i/\tau$ and $\partial_{t_r} p_{\mathrm{st}} = -v_r/\tau$. By Schur's block-determinant identity,

$$
\det(H_{3\times 3}) = (-\tau)\,\det(S_{2\times 2}) = +\tau\,\det(J_{2\times 2}). \tag{10}
$$

Expanding $\det(S_{2\times 2})$ directly reveals an exact cancellation of the $v_i^2 v_r^2/\tau^2$ terms:

$$
\det(S_{2\times 2}) = v_i v_r \left[\left(\frac{v_i}{\tau} - E_i\right)\left(\frac{v_r}{\tau} + E_r\right) - \frac{v_i v_r}{\tau^2}\right] = -v_i v_r\,\mathcal{C}_{1\mathrm{e}}(t_i, t_r), \tag{11}
$$

where the **exact, singularity-free 1e fold caustic function** is

$$
\mathcal{C}_{1\mathrm{e}}(t_i, t_r) \equiv \frac{v_r E_i - v_i E_r}{\tau} + E_i E_r = 0. \tag{12}
$$

Hence $\det(H_{3\times 3}) = \tau\, v_i v_r\, \mathcal{C}_{1\mathrm{e}}(t_i, t_r)$. Factoring out $v_i v_r$ is crucial both analytically and numerically: whereas $\det(J_{2\times 2}) = v_i v_r \mathcal{C}_{1\mathrm{e}}$ vanishes trivially in the classical limit $I_p \to 0^+$ ($v_i = -i\sqrt{2I_p} \to 0$), the reduced condition $\mathcal{C}_{1\mathrm{e}}(t_i, t_r) = 0$ remains non-degenerate all the way to $I_p = 0$, where $v_i = 0$ immediately yields $E_i(v_r/\tau + E_r) = 0$, i.e. the exact classical CW cutoff equation

$$
\cos\alpha_{r0} = \frac{\sin\alpha_{r0} - \sin\alpha_{i0}}{\alpha_{r0} - \alpha_{i0}}, \qquad \cos\alpha_{r0} - \cos\alpha_{i0} + (\alpha_{r0} - \alpha_{i0})\sin\alpha_{i0} = 0. \tag{13}
$$

Solving Eq. (13) for the first return yields the exact classical SER benchmark:

$$
\alpha_{i0} = 0.3134075475\,\mathrm{rad}\;(17.957^\circ), \qquad \alpha_{r0} = 4.3989814329\,\mathrm{rad}\;(252.043^\circ), \qquad \tau_0 = 4.0855738855\,\mathrm{rad},
$$

$$
\kappa_1 \equiv \frac{\Omega_c^{\mathrm{SER}}(0)}{U_p} = 2(\sin\alpha_{r0} - \sin\alpha_{i0})^2 = 3.1731365667. \tag{14}
$$

### 1.3 Exact All-$r$ Envelope Theorem and Small-$r$ Perturbation Expansion of $F_{\mathrm{SER}}(r)$

For any $I_p > 0$, define the dimensionless Lewenstein cutoff coefficient

$$
\operatorname{Re}\!\big(\Omega_c^{\mathrm{SER}}(r)\big) = \kappa_1\,U_p + F_{\mathrm{SER}}(r)\,I_p \iff F_{\mathrm{SER}}(r) \equiv \frac{\operatorname{Re}\!\big(\Omega_c^{\mathrm{SER}}(r)\big)/U_p - \kappa_1}{r}. \tag{15}
$$

To derive an **exact closed-form expression** for $d\Omega_c^{\mathrm{SER}}/dI_p$ at arbitrary $r > 0$, differentiate $\Omega_c^{\mathrm{SER}} = \Omega_{\mathrm{sp}}(t_i^*(I_p), t_r^*(I_p); I_p)$ along the caustic curve $f_{1\mathrm{e}}(t_i^*, t_r^*; I_p) = 0$, $\mathcal{C}_{1\mathrm{e}}(t_i^*, t_r^*) = 0$. From $\partial_{t_i} f_{1\mathrm{e}}\,\frac{dt_i^*}{dI_p} + \partial_{t_r} f_{1\mathrm{e}}\,\frac{dt_r^*}{dI_p} + 1 = 0$, the coefficient multiplying $dt_r^*/dI_p$ in $d\Omega_c^{\mathrm{SER}}/dI_p$ is precisely $\frac{d\Omega_{\mathrm{sp}}}{dt_r} = \frac{v_r \mathcal{C}_{1\mathrm{e}}}{v_i/\tau - E_i} = 0$, leaving the exact all-$r$ envelope identity:

$$
\frac{d\Omega_c^{\mathrm{SER}}}{dI_p} = 1 - \frac{\partial_{t_i}\Omega_{\mathrm{sp}}}{\partial_{t_i} f_{1\mathrm{e}}} = 1 + \frac{v_r}{\tau E_i - v_i} = 1 + \frac{u_r}{\tau\cos\alpha_i - u_i}. \tag{16}
$$

Expanding Eqs. (7b), (12), and (16) around the classical cutoff $(\alpha_{i0}, \alpha_{r0})$ in the small parameter $s \equiv \sqrt{r/2} = \gamma$:
1. From $2 u_i^2 + r = 0$ with $\operatorname{Im}(\alpha_i) > 0$ and $\cos\alpha_{i0} > 0$, the leading birth shift is purely imaginary: $u_i = -i\sqrt{r/2}$, $\delta\alpha_i^{(1)} = +i\sqrt{r/2}/\cos\alpha_{i0}$ (the exact Keldysh tunneling time $\tau_{\mathrm{tun}} = \sqrt{2I_p}/E_z(t_{i0})$).
2. In the caustic condition $\mathcal{C}_{1\mathrm{e}} = 0$, the $O(\sqrt{r})$ terms proportional to $\delta\alpha_i^{(1)}$ cancel identically (see Sec. 3.3 for the general 2e proof), forcing $\delta\alpha_r^{(1)} \equiv 0$; thus $\alpha_{r,c} = \alpha_{r0} + O(r)$ has **no** $O(\sqrt{r})$ shift!
3. By Schwarz reflection symmetry under $i\sqrt{r} \mapsto -i\sqrt{r}$ (which maps $(\alpha_i, \alpha_r, \Omega_c) \mapsto (\alpha_i^*, \alpha_r^*, \Omega_c^*)$), the Puiseux expansion of $\Omega_c^{\mathrm{SER}}(r)/U_p$ has purely real integer powers of $r$ and purely imaginary half-integer powers of $r$:

$$
\frac{\Omega_c^{\mathrm{SER}}(r)}{U_p} = \kappa_1 + c_2\, r + i\,c_3\, r^{3/2} + c_4\, r^2 + O(r^{5/2}). \tag{17}
$$

Evaluating Eq. (16) at $r \to 0^+$ (where $u_i \to 0$ and $u_{r0}/\tau_0 = -\cos\alpha_{r0}$) gives the **exact analytical formula for the Lewenstein $1.32$ coefficient**:

$$
c_2 = F_{\mathrm{SER}}(0^+) = 1 + \frac{u_{r0}}{\tau_0 \cos\alpha_{i0}} = 1 - \frac{\cos\alpha_{r0}}{\cos\alpha_{i0}} = 1 - \frac{E_z(t_{r0})}{E_z(t_{i0})} = 1.3240888201. \tag{18}
$$

Expanding Eq. (16) to $O(\sqrt{r})$ (noting that inside $\tau\cos\alpha_i - u_i$, the $-i\sqrt{r/2}$ from $\delta\tau\cos\alpha_{i0}$ cancels $+i\sqrt{r/2}$ from $-u_i$ identically, leaving $-i\tau_0\sin\alpha_{i0}\sqrt{r/2}/\cos\alpha_{i0}$) and integrating from $0$ to $r$ gives the **exact leading imaginary caustic shift**:

$$
c_3 = \frac{\sqrt{2}}{3}\frac{u_{r0}\sin\alpha_{i0}}{\tau_0\cos^3\alpha_{i0}} = -\frac{\sqrt{2}}{3}\frac{\cos\alpha_{r0}\sin\alpha_{i0}}{\cos^3\alpha_{i0}} = +0.0520486629. \tag{19}
$$

The next real coefficient is $c_4 = \left.\frac{dF_{\mathrm{SER}}}{dr}\right|_{0^+} = -0.038557$, and the leading return-phase shift is $\left.\frac{d\alpha_{r,c}}{dr}\right|_{0^+} = -0.03242173\,\mathrm{rad}$. Physically, as $r$ increases into the multiphoton regime ($r \gtrsim 1$), $\operatorname{Im}(\alpha_i)$ grows and $|\cos\alpha_i| \sim \cosh(\operatorname{Im}\alpha_i)$ increases exponentially in the denominator of Eq. (16), driving $F_{\mathrm{SER}}(r)$ monotonically downward toward $1^+$:

| $r = I_p/U_p$ | $\operatorname{Re}(\Omega_c^{\mathrm{SER}})/U_p$ | $\operatorname{Im}(\Omega_c^{\mathrm{SER}})/U_p$ | $F_{\mathrm{SER}}(r)$ | $\alpha_{r,c}$ ($\mathrm{rad}$) |
| :---: | :---: | :---: | :---: | :---: |
| $0^+$ (exact) | $3.173137$ | $0$ | $1.324089$ | $4.39898 + 0.00000\,i$ |
| $10^{-4}$ | $3.173269$ | $5.205\times 10^{-8}$ | $1.324085$ | $4.39898 - 0.00000\,i$ |
| $10^{-2}$ | $3.186374$ | $5.196\times 10^{-5}$ | $1.323704$ | $4.39866 - 0.00002\,i$ |
| $0.1$ | $3.305168$ | $1.619\times 10^{-3}$ | $1.320314$ | $4.39584 - 0.00061\,i$ |
| $0.5$ | $3.826464$ | $1.702\times 10^{-2}$ | $1.306654$ | $4.38504 - 0.00599\,i$ |
| $1.0$ | $4.465311$ | $4.491\times 10^{-2}$ | $1.292174$ | $4.37456 - 0.01473\,i$ |
| $2.0$ | $5.711535$ | $1.128\times 10^{-1}$ | $1.269199$ | $4.35993 - 0.03294\,i$ |
| $5.0$ | $9.300180$ | $3.446\times 10^{-1}$ | $1.225409$ | $4.33865 - 0.07895\,i$ |

This explains why Lewenstein *et al.* (1994) empirically found $\approx 1.32\,I_p$ across typical near-infrared tunneling intensities ($r \in [0.05, 0.3]$ where $F_{\mathrm{SER}}(r) \in [1.313, 1.322]$), while at higher $r \sim 1\text{–}2$ (such as 400 nm He) $F_{\mathrm{SER}}(r)$ softens to $1.27\text{–}1.29$.

### 1.4 Uniform Airy Diffraction Amplitude and Cutoff Offset Relative to $\operatorname{Re}(\Omega_c)$

Eliminating $(p, t_i)$ leaves the 1D return-time integral $D_{1\mathrm{e}}(\Omega) \propto \int dt_r\, \widetilde{g}_{1\mathrm{e}}(t_r) \exp[i\Psi_{1\mathrm{e}}(t_r; \Omega)]$, where $\Psi_{1\mathrm{e}}(t_r; \Omega) = \Omega t_r - \widetilde{S}_{1\mathrm{e}}(t_r)$ satisfies $\Psi'_{1\mathrm{e}}(t_r) = \Omega - E_{1\mathrm{e}}(t_r)$, $\Psi''_{1\mathrm{e}}(t_r) = -E'_{1\mathrm{e}}(t_r)$, and $\Psi'''_{1\mathrm{e}}(t_r) = -E''_{1\mathrm{e}}(t_r)$. At the fold caustic $t_{r,c}$, $E'_{1\mathrm{e}}(t_{r,c}) = 0$ and $\operatorname{Re} E''_{1\mathrm{e}}(t_{r,c}) < 0$, so expanding $\Psi_{1\mathrm{e}}(t_r)$ locally around $t_{r,c}$ yields the canonical cubic fold phase

$$
\Psi_{1\mathrm{e}}(t_r; \Omega) = \Psi_{1\mathrm{e}}(t_{r,c}; \Omega) + (\Omega - \Omega_c^{\mathrm{SER}})(t_r - t_{r,c}) + \frac{1}{3}\,\Delta_{\mathrm{Ai}}^3\,(t_r - t_{r,c})^3 + O\big((t_r - t_{r,c})^4\big), \tag{20}
$$

with complex Airy diffraction energy scale

$$
\Delta_{\mathrm{Ai}}^{1\mathrm{e}}(r) = \left(-\frac{1}{2}\,E''_{1\mathrm{e}}(t_{r,c})\right)^{1/3} = \left(\frac{\omega^2 U_p}{2}\left|E''_{\mathrm{dim}}(\alpha_{r,c})\right|\right)^{1/3} e^{i\phi_{\mathrm{Ai}}}, \tag{21}
$$

where $E_{\mathrm{dim}}(\alpha_r) \equiv E_{1\mathrm{e}}(\alpha_r)/U_p$ has classical curvature $E''_{\mathrm{dim}}(\alpha_{r0}) = -4.28952$, giving $\Delta_{\mathrm{Ai}}^{1\mathrm{e}}(0^+) = 1.28961\,(\omega^2 U_p)^{1/3}$ (and $|E''_{\mathrm{dim}}| = 4.321$ at $r = 0.5$, $4.381$ at $r = 1.1$).

Globally across both the oscillatory plateau ($\Omega < \operatorname{Re}\Omega_c$) and the evanescent tail ($\Omega > \operatorname{Re}\Omega_c$), the exact **Chester–Friedman–Ursell (CFU) uniform Airy expansion** for the coalescing short ($S$, $\operatorname{Re} t_r < \operatorname{Re} t_{r,c}$) and long ($L$, $\operatorname{Re} t_r > \operatorname{Re} t_{r,c}$) saddle-point pair with actions $\Phi_S(\Omega), \Phi_L(\Omega)$ and reduced curvatures $\Psi''_S, \Psi''_L$ ($\operatorname{Re}\Psi''_S < 0$, $\operatorname{Re}\Psi''_L > 0$ below cutoff) is

$$
D_{\mathrm{CFU}}(\Omega) = \pi\sqrt{2}\,e^{i\bar{\Phi}(\Omega)} \left[ (A_S + A_L)\,(-\zeta)^{1/4}\,\operatorname{Ai}(\zeta) + i(A_S - A_L)\,(-\zeta)^{-1/4}\,\operatorname{Ai}'(\zeta) \right], \tag{22}
$$

where the mean phase, Airy mapping variable $\zeta(\Omega)$, and saddle-point weights are

$$
\bar{\Phi}(\Omega) = \frac{\Phi_S(\Omega) + \Phi_L(\Omega)}{2}, \qquad \frac{4}{3}\big(-\zeta(\Omega)\big)^{3/2} = \Phi_S(\Omega) - \Phi_L(\Omega), \tag{23a}
$$

$$
A_S = \frac{\widetilde{g}_{1\mathrm{e}}(t_{r,S})}{\sqrt{-\Psi''_{1\mathrm{e}}(t_{r,S})}}, \qquad A_L = \frac{\widetilde{g}_{1\mathrm{e}}(t_{r,L})}{\sqrt{+\Psi''_{1\mathrm{e}}(t_{r,L})}}, \tag{23b}
$$

with analytic continuation branch $(-\zeta)^{1/4} = e^{+i\pi/4}\zeta^{1/4}$ for $\operatorname{Re}(\zeta) > 0$ (above cutoff, where $\zeta = [\frac{3i}{4}(\Phi_S - \Phi_L)]^{2/3}$ and $\Phi_L$ is the exponentially decaying physical saddle with $\operatorname{Im}\Phi_L > 0$). Near the caustic, $\zeta(\Omega) \simeq (\Omega - \Omega_c^{\mathrm{SER}})/\Delta_{\mathrm{Ai}}^{1\mathrm{e}}$ and Eq. (22) smoothly connects the two-orbit interference sum ($\zeta \ll -1$) through the finite caustic peak ($\zeta \approx 0$) into the single-orbit evanescent decay ($\zeta \gg +1$) without any caustic divergence.

**Diffraction cutoff offset relative to $\operatorname{Re}(\Omega_c)$:** For the leading Airy spectral profile $P(\Omega) \propto |\operatorname{Ai}((\Omega - \Omega_c)/\Delta_{\mathrm{Ai}})|^2$ (neglecting slow prefactor slopes and small $\operatorname{Im}\Omega_c/\Delta_{\mathrm{Ai}}$):
- **Last diffraction maximum:** $\zeta_{\mathrm{peak}} = -1.01879 \implies \Omega_{\mathrm{peak}} = \operatorname{Re}(\Omega_c) - 1.0188\,\Delta_{\mathrm{Ai}}$.
- **Caustic point ($\zeta = 0$):** $|\operatorname{Ai}(0)|^2 / |\operatorname{Ai}(\zeta_{\mathrm{peak}})|^2 = 0.4393$ ($43.9\%$ of the last peak).
- **Half-maximum ($50\%$ of last peak):** $\zeta_{1/2} = -0.0919 \implies \Omega_{1/2} = \operatorname{Re}(\Omega_c) - 0.092\,\Delta_{\mathrm{Ai}}$.
- **One-decade ($10\%$) drop:** $\zeta_{10\%} = +0.8025 \implies \Omega_{10\%} = \operatorname{Re}(\Omega_c) + 0.803\,\Delta_{\mathrm{Ai}}$.
- **Two-line logarithmic knee** (matching the unified Gaussian-smoothed $\log_{10} P$ extractor in `legacy_code/p1_audit_layer2.py` with smoothing width $\sigma_\zeta \in [0.4, 1.0]$): $\zeta_{\mathrm{knee}} \in [+0.12, +0.26] \implies \Omega_{\mathrm{knee}} \simeq \operatorname{Re}(\Omega_c) + (0.12\text{--}0.26)\,\Delta_{\mathrm{Ai}}$, with an additional positive shift if measured in the dipole acceleration spectrum $\Omega^4 |\operatorname{Ai}(\zeta)|^2$.

---

## 2. Exact Two-Electron (2e) DER 5D Action, Hessian, and Schur-Complement Reduction

### 2.1 Five-Dimensional Action and Dyson Causal Time-Ordering

In correlated two-electron double-electron recombination (DER), both active electrons are liberated from the neutral two-electron ground state (energy $-I_0 = -(I_{p1} + I_{p2})$), propagate in the laser continuum with conserved canonical momenta $(p_1, p_2)$, and recombine simultaneously at time $t_r$ to emit a single photon of energy $\Omega$. The 2e-SFA dipole amplitude takes the 5D oscillatory integral form

$$
D_{2\mathrm{e}}(\Omega) \propto \int dt_r \iint_{\mathcal{D}_{\mathrm{causal}}} dt_1\,dt_2 \iint dp_1\,dp_2 \; g_{2\mathrm{e}}(p_1, p_2, t_1, t_2, t_r)\,\exp\!\left[i \Phi_{2\mathrm{e}}(p_1, p_2, t_1, t_2, t_r; \Omega)\right], \tag{24}
$$

with Dyson causal time-ordering domain

$$
\mathcal{D}_{\mathrm{causal}} = \left\{(t_1, t_2, t_r) : \operatorname{Re}(t_1) \le \operatorname{Re}(t_2) < \operatorname{Re}(t_r)\right\}. \tag{25}
$$

**Physical basis of Dyson causal assignment:** In the time-ordered Dyson expansion of the two-electron propagator:
1. Prior to $t_1$, the system resides in the neutral ground state of energy $-(I_{p1} + I_{p2})$.
2. Between $t_1$ and $t_2$, electron 1 propagates in the continuum with kinetic energy $\frac{1}{2}(p_1 + A_z(t))^2$ while electron 2 remains bound in the singly charged ionic ground state of energy $-I_{p2}$. The phase accumulated relative to the neutral reference is therefore $\int_{t_1}^{t_2} [\frac{1}{2}(p_1 + A_z(t))^2 + I_{p1}]\,dt$.
3. Between $t_2$ and $t_r$, both electrons propagate in the continuum above the bare doubly charged core (energy $0$), accumulating $\int_{t_2}^{t_r} [\frac{1}{2}(p_1 + A_z(t))^2 + \frac{1}{2}(p_2 + A_z(t))^2 + I_{p1} + I_{p2}]\,dt$.

Combining both intervals gives the **exact 5D DER action**:

$$
\Phi_{2\mathrm{e}}(p_1, p_2, t_1, t_2, t_r; \Omega) = \Omega t_r - S_{2\mathrm{e}}(p_1, p_2, t_1, t_2, t_r), \tag{26a}
$$

$$
S_{2\mathrm{e}}(p_1, p_2, t_1, t_2, t_r) = \int_{t_1}^{t_r} \left[\frac{1}{2}\big(p_1 + A_z(t)\big)^2 + I_{p1}\right] dt + \int_{t_2}^{t_r} \left[\frac{1}{2}\big(p_2 + A_z(t)\big)^2 + I_{p2}\right] dt. \tag{26b}
$$

**Important physical distinction between staggered and same-half-cycle families:**
- For the staggered families $(1+2)$ (born half a cycle apart, $\operatorname{Re}(\alpha_2 - \alpha_1) \approx \pi$) and $(1+3)$ (born one full cycle apart, $\operatorname{Re}(\alpha_2 - \alpha_1) \approx 2\pi$), the two birth times are macroscopically separated across distinct half-cycles; Dyson causal ordering $\operatorname{Re}(t_1) < \operatorname{Re}(t_2) < \operatorname{Re}(t_r)$ strictly assigns the first ionization potential $I_{p1}$ to the earlier-born electron 1 and the second ionization potential $I_{p2}$ to the later-born electron 2.
- For the same-half-cycle family $(1+1)$ when $\eta = I_{p2}/I_{p1} > 1$, both electrons tunnel within the **same** field crest with overlapping sub-barrier imaginary-time intervals ($\operatorname{Im}\alpha_1, \operatorname{Im}\alpha_2 \sim 0.5\text{--}0.8 \gg |\operatorname{Re}(\alpha_1 - \alpha_2)| \sim 0.01\text{--}0.05$). Because the larger binding energy $I_{p2}$ pulls the tunneling saddle slightly closer to the field maximum ($\alpha = 0$), the unconstrained complex saddle of Eq. (26) for $(1+1)$ exhibits $\operatorname{Re}(\alpha_2) \lesssim \operatorname{Re}(\alpha_1)$ by a tiny margin $|\operatorname{Re}(\alpha_1 - \alpha_2)| \ll \operatorname{Im}(\alpha_j)$ (e.g., $\alpha_1 = 0.309 + 0.510\,i$, $\alpha_2 = 0.300 + 0.725\,i$ at $r_1 = 0.5, r_2 = 1.1$). Physically, this corresponds to quasi-simultaneous nonsequential/correlated double tunneling within a single optical crest, where the two electrons are indistinguishable under $(1 \leftrightarrow 2, I_{p1} \leftrightarrow I_{p2})$ exchange of Eq. (26).

### 2.2 Exact Analytical 5D Gradient and $5 \times 5$ Hessian

Introduce the shorthand for $j \in \{1, 2\}$:

$$
\tau_j = t_r - t_j, \qquad v_{j,b} = p_j + A_z(t_j), \qquad v_{j,r} = p_j + A_z(t_r), \qquad E_j = E_z(t_j), \qquad E_r = E_z(t_r). \tag{27}
$$

The **exact analytical 5D gradient** $\nabla \Phi_{2\mathrm{e}} = (\partial_{p_1}\Phi_{2\mathrm{e}}, \partial_{p_2}\Phi_{2\mathrm{e}}, \partial_{t_1}\Phi_{2\mathrm{e}}, \partial_{t_2}\Phi_{2\mathrm{e}}, \partial_{t_r}\Phi_{2\mathrm{e}})^T = \mathbf{0}$ is

$$
\frac{\partial \Phi_{2\mathrm{e}}}{\partial p_1} = -\int_{t_1}^{t_r} \big(p_1 + A_z(t)\big)\,dt = 0 \implies p_{1,\mathrm{st}}(t_1, t_r) = -\frac{\mathcal{X}(t_r) - \mathcal{X}(t_1)}{\tau_1}, \tag{28a}
$$

$$
\frac{\partial \Phi_{2\mathrm{e}}}{\partial p_2} = -\int_{t_2}^{t_r} \big(p_2 + A_z(t)\big)\,dt = 0 \implies p_{2,\mathrm{st}}(t_2, t_r) = -\frac{\mathcal{X}(t_r) - \mathcal{X}(t_2)}{\tau_2}, \tag{28b}
$$

$$
\frac{\partial \Phi_{2\mathrm{e}}}{\partial t_1} = \frac{1}{2} v_{1,b}^2 + I_{p1} = 0, \tag{28c}
$$

$$
\frac{\partial \Phi_{2\mathrm{e}}}{\partial t_2} = \frac{1}{2} v_{2,b}^2 + I_{p2} = 0, \tag{28d}
$$

$$
\frac{\partial \Phi_{2\mathrm{e}}}{\partial t_r} = \Omega - \left(\frac{1}{2} v_{1,r}^2 + I_{p1} + \frac{1}{2} v_{2,r}^2 + I_{p2}\right) = 0. \tag{28e}
$$

Differentiating Eqs. (28a)–(28e) using $\dot{A}_z(t) = -E_z(t)$ yields the **exact analytical symmetric $5 \times 5$ Hessian** $H_{5\times 5} = \nabla^2 \Phi_{2\mathrm{e}}$ in coordinates $(p_1, p_2, t_1, t_2, t_r)$, partitioned into momentum block $A$ ($2\times 2$), mixed block $B$ ($2\times 3$), and time block $D$ ($3\times 3$):

$$
H_{5\times 5} = \begin{pmatrix} A & B \\ B^T & D \end{pmatrix} = \begin{pmatrix}
-\tau_1 & 0 & v_{1,b} & 0 & -v_{1,r} \\
0 & -\tau_2 & 0 & v_{2,b} & -v_{2,r} \\
v_{1,b} & 0 & -v_{1,b} E_1 & 0 & 0 \\
0 & v_{2,b} & 0 & -v_{2,b} E_2 & 0 \\
-v_{1,r} & -v_{2,r} & 0 & 0 & (v_{1,r} + v_{2,r}) E_r
\end{pmatrix}. \tag{29}
$$

### 2.3 Proof of Exact $5 \times 5 \iff 3 \times 3$ Schur-Complement Caustic Equivalence

**Theorem 1 (5D-to-3D Schur-Complement Caustic Equivalence; formally proved in `formal/CausticProofs.lean`):**
*For any complex or real configuration $(p_1, p_2, t_1, t_2, t_r)$ with nonzero excursion times $\tau_1 \neq 0$ and $\tau_2 \neq 0$, let $S_{3\times 3} = \nabla^2_{(t_1, t_2, t_r)} \widetilde{\Phi}_{2\mathrm{e}}$ be the exact Hessian of the momentum-reduced action $\widetilde{\Phi}_{2\mathrm{e}}(t_1, t_2, t_r; \Omega) = \Phi_{2\mathrm{e}}(p_{1,\mathrm{st}}, p_{2,\mathrm{st}}, t_1, t_2, t_r; \Omega)$, and let $J_{3\times 3}(t_1, t_2, t_r) = \partial(f_1, f_2, \Omega_{\mathrm{sp}})/\partial(t_1, t_2, t_r)$ be the Jacobian of the reduced saddle-point map*

$$
\mathbf{F}(t_1, t_2, t_r) = \begin{pmatrix} f_1(t_1, t_r) \\ f_2(t_2, t_r) \\ \Omega_{\mathrm{sp}}(t_1, t_2, t_r) - \Omega \end{pmatrix} = \begin{pmatrix} \frac{1}{2}v_{1,b}^2 + I_{p1} \\ \frac{1}{2}v_{2,b}^2 + I_{p2} \\ \frac{1}{2}v_{1,r}^2 + I_{p1} + \frac{1}{2}v_{2,r}^2 + I_{p2} - \Omega \end{pmatrix}. \tag{30}
$$

*Then $S_{3\times 3} = D - B^T A^{-1} B$, $J_{3\times 3} = \mathrm{diag}(1, 1, -1)\,S_{3\times 3}$, and the exact determinant factorization holds:*

$$
\det(H_{5\times 5}) = \tau_1 \tau_2 \det(S_{3\times 3}) = -\tau_1 \tau_2 \det(J_{3\times 3}). \tag{31}
$$

*Consequently, for $\tau_1, \tau_2 \neq 0$, the 5D caustic condition $\det(H_{5\times 5}) = 0$ holds if and only if $\det(J_{3\times 3}) = 0$.*

**Proof:** Since $A = \mathrm{diag}(-\tau_1, -\tau_2)$ is invertible with $\det(A) = (-\tau_1)(-\tau_2) = \tau_1\tau_2 \neq 0$ and $A^{-1} = \mathrm{diag}(-1/\tau_1, -1/\tau_2)$, the block Gauss–Schur factorization

$$
\begin{pmatrix} I_2 & 0 \\ -B^T A^{-1} & I_3 \end{pmatrix} \begin{pmatrix} A & B \\ B^T & D \end{pmatrix} = \begin{pmatrix} A & B \\ 0 & D - B^T A^{-1} B \end{pmatrix} \tag{32}
$$

gives $\det(H_{5\times 5}) = \det(A)\det(D - B^T A^{-1} B) = \tau_1 \tau_2 \det(S_{3\times 3})$. Explicitly computing $S_{3\times 3} = D - B^T A^{-1} B$ gives

$$
S_{3\times 3} = \begin{pmatrix}
v_{1,b} a_1 & 0 & -c_1 \\
0 & v_{2,b} a_2 & -c_2 \\
-c_1 & -c_2 & v_{1,r} b_1 + v_{2,r} b_2
\end{pmatrix}, \qquad
J_{3\times 3} = \begin{pmatrix}
v_{1,b} a_1 & 0 & -c_1 \\
0 & v_{2,b} a_2 & -c_2 \\
+c_1 & +c_2 & -(v_{1,r} b_1 + v_{2,r} b_2)
\end{pmatrix}, \tag{33}
$$

where we define for $j \in \{1, 2\}$:

$$
a_j \equiv \frac{v_{j,b}}{\tau_j} - E_j, \qquad b_j \equiv \frac{v_{j,r}}{\tau_j} + E_r, \qquad c_j \equiv \frac{v_{j,b} v_{j,r}}{\tau_j}. \tag{34}
$$

Direct differentiation of $\mathbf{F}(t_1, t_2, t_r)$ using $\partial_{t_j} p_{j,\mathrm{st}} = v_{j,b}/\tau_j$ and $\partial_{t_r} p_{j,\mathrm{st}} = -v_{j,r}/\tau_j$ reproduces Eq. (33) entry-by-entry, proving $J_{3\times 3} = \mathrm{diag}(1, 1, -1)\,S_{3\times 3}$ and $\det(J_{3\times 3}) = -\det(S_{3\times 3})$. $\square$

### 2.4 Exact Additive Factorization and Singularity-Free 2e Caustic Master Equation

Expanding $\det(S_{3\times 3})$ from Eq. (33) directly by cofactors yields a remarkable **additive factorization** in terms of the two single-electron 2$\times$2 Schur determinants $\det(S_{2\times 2}^{(j)}) = v_{j,b} a_j v_{j,r} b_j - c_j^2 = -v_{j,b} v_{j,r}\,\mathcal{C}_{1\mathrm{e}}^{(j)}$:

$$
\det(S_{3\times 3}) = v_{2,b} a_2 \det\!\big(S_{2\times 2}^{(1)}\big) + v_{1,b} a_1 \det\!\big(S_{2\times 2}^{(2)}\big) = -v_{1,b} v_{2,b}\,\mathcal{C}_{2\mathrm{e}}(t_1, t_2, t_r), \tag{35}
$$

where the **exact, singularity-free 2e DER caustic master function** (valid for arbitrary pulse shapes $E_z(t) = -\dot{A}_z(t)$ and arbitrary $I_{p1}, I_{p2} \ge 0$) is

$$
\mathcal{C}_{2\mathrm{e}}(t_1, t_2, t_r) \equiv a_2 v_{1,r}\,\mathcal{C}_{1\mathrm{e}}^{(1)} + a_1 v_{2,r}\,\mathcal{C}_{1\mathrm{e}}^{(2)} = 0, \qquad \mathcal{C}_{1\mathrm{e}}^{(j)} = \frac{v_{j,r} E_j - v_{j,b} E_r}{\tau_j} + E_j E_r. \tag{36}
$$

Combining Eqs. (31) and (35) yields the exact 5D determinant identity

$$
\det(H_{5\times 5}) = -\tau_1 \tau_2\, v_{1,b} v_{2,b}\,\mathcal{C}_{2\mathrm{e}}(t_1, t_2, t_r), \qquad \det(J_{3\times 3}) = +v_{1,b} v_{2,b}\,\mathcal{C}_{2\mathrm{e}}(t_1, t_2, t_r). \tag{37}
$$

**Physical meaning (exact total return-energy stationarity):** Eliminating $t_j = t_j(t_r)$ implicitly along each electron's birth saddle $f_j(t_j, t_r) = 0$ gives $dt_j/dt_r = v_{j,r}/(\tau_j a_j)$ and individual recombination energy $E_j(t_r) = \frac{1}{2}v_{j,r}^2 + I_{pj}$, whose total derivative with respect to the shared return time $t_r$ is

$$
\frac{d E_j}{d t_r} = \frac{v_{j,r}\,\mathcal{C}_{1\mathrm{e}}^{(j)}}{a_j} \implies \frac{d\Omega_{\mathrm{sp}}}{dt_r} = \frac{dE_1}{dt_r} + \frac{dE_2}{dt_r} = \frac{\mathcal{C}_{2\mathrm{e}}(t_1, t_2, t_r)}{a_1 a_2} = -\frac{\det(S_{3\times 3})}{(v_{1,b} a_1)(v_{2,b} a_2)}. \tag{38}
$$

Thus, $\mathcal{C}_{2\mathrm{e}} = 0$ is identically the condition that the combined complex recombination energy $E_1(t_r) + E_2(t_r)$ be stationary with respect to the shared return time $t_r$. In the classical limit $I_{p1}, I_{p2} \to 0^+$ ($v_{j,b} \to 0$, $a_j \to -E_j$, $\mathcal{C}_{1\mathrm{e}}^{(j)} \to E_j(v_{j,r}/\tau_j + E_r)$), Eq. (36) smoothly reduces (after dividing by $-E_1 E_2 \neq 0$) to the exact classical simultaneous-return maximization equation

$$
v_{1,r}\left(\frac{v_{1,r}}{\tau_1} + E_r\right) + v_{2,r}\left(\frac{v_{2,r}}{\tau_2} + E_r\right) = 0. \tag{39}
$$

**Implementation note for `src/der_caustics.py`:** Solve the 3-equation caustic system $(f_1, f_2, \mathcal{C}_{2\mathrm{e}}) = \mathbf{0}$ rather than $(f_1, f_2, \det J_{3\times 3}) = \mathbf{0}$ when continuing down to tiny $r_1, r_2 \to 0^+$, because $\mathcal{C}_{2\mathrm{e}}$ removes the trivial $v_{1,b} v_{2,b} \propto \sqrt{r_1 r_2}$ factor while remaining strictly equivalent for all $r_1, r_2 > 0$.

---

## 3. Generalized Two-Electron Lewenstein Law Across $(1+1)$, $(1+2)$, and $(1+3)$

### 3.1 Canonical Definition and Exact All-$(r_1, r_2)$ Envelope Theorem

For each return-order family $(n_1 + n_2) \in \{1+1, 1+2, 1+3\}$ (where electron 1 returns on its $n_2$-th/earlier-born $n_{\text{long}}$-th core crossing and electron 2 returns on its 1st crossing; specifically, in the CW phase conventions of `legacy_code`, $\operatorname{Re}\alpha_2 \in (0, \pi/2)$ is born in the final half-cycle while $\operatorname{Re}\alpha_1$ is shifted earlier by $0$ for $1+1$, $-\pi$ for $1+2$, and $-2\pi$ for $1+3$, returning together at $\operatorname{Re}\alpha_r \approx 4.4\text{--}4.5\,\mathrm{rad}$), we write the generalized two-electron Lewenstein cutoff law:

$$
\operatorname{Re}\!\big(\Omega_c^{(n_1+n_2)}(r_1, r_2)\big) = \kappa_{n_1+n_2}\,U_p + F_1^{(n_1+n_2)}(r_1, r_2)\,I_{p1} + F_2^{(n_1+n_2)}(r_1, r_2)\,I_{p2} = \kappa_{n_1+n_2}\,U_p + F_{\mathrm{eff}}^{(n_1+n_2)}(r_1, r_2)\,I_0, \tag{40}
$$

where $\kappa_{n_1+n_2} = \Omega_c^{(n_1+n_2)}(0, 0)/U_p$ is the exact classical simultaneous-return cutoff coefficient and

$$
F_{\mathrm{eff}}^{(n_1+n_2)}(r_1, r_2) \equiv \frac{\operatorname{Re}\!\big(\Omega_c^{(n_1+n_2)}(r_1, r_2)\big) - \kappa_{n_1+n_2}\,U_p}{I_{p1} + I_{p2}} = \frac{F_1^{(n_1+n_2)}(r_1, r_2) + \eta\,F_2^{(n_1+n_2)}(r_1, r_2)}{1 + \eta}. \tag{41}
$$

**Theorem 2 (Exact All-$(r_1, r_2)$ Two-Electron Lewenstein Envelope Theorem):**
*Along any non-degenerate fold caustic branch $(t_1^*, t_2^*, t_r^*)$ solving Eqs. (28c), (28d), and (36), the exact partial derivatives of the complex caustic energy $\Omega_c^{(n_1+n_2)}(I_{p1}, I_{p2})$ with respect to the individual ionization potentials are given in closed form by*

$$
\frac{\partial \Omega_c^{(n_1+n_2)}}{\partial I_{pj}} = 1 + \frac{v_{j,r}}{\tau_j E_j - v_{j,b}} = 1 + \frac{u_{j,r}}{\tau_j \cos\alpha_j - u_{j,b}} \qquad (j = 1, 2). \tag{42}
$$

**Proof:** Differentiating $f_1 = 0$ and $f_2 = 0$ with respect to $I_{p1}$ yields $\partial_{I_{p1}} t_1^* = -(\partial_{t_1} f_1)^{-1} - (\partial_{t_r} f_1 / \partial_{t_1} f_1)\,\partial_{I_{p1}} t_r^*$ and $\partial_{I_{p1}} t_2^* = -(\partial_{t_r} f_2 / \partial_{t_2} f_2)\,\partial_{I_{p1}} t_r^*$. Substituting into $\partial_{I_{p1}} \Omega_c = 1 + \partial_{t_1}\Omega_{\mathrm{sp}}\,\partial_{I_{p1}} t_1^* + \partial_{t_2}\Omega_{\mathrm{sp}}\,\partial_{I_{p1}} t_2^* + \partial_{t_r}\Omega_{\mathrm{sp}}\,\partial_{I_{p1}} t_r^*$, the coefficient multiplying $\partial_{I_{p1}} t_r^*$ is identically $d\Omega_{\mathrm{sp}}/dt_r = \mathcal{C}_{2\mathrm{e}}/(a_1 a_2) = 0$ at the caustic. The remaining term is $1 - (\partial_{t_1}\Omega_{\mathrm{sp}})/(\partial_{t_1} f_1) = 1 - (v_{1,r}v_{1,b}/\tau_1)/[v_{1,b}(v_{1,b}/\tau_1 - E_1)] = 1 + v_{1,r}/(\tau_1 E_1 - v_{1,b})$. Identical algebra gives $j = 2$. $\square$

**Canonical finite-$(r_1, r_2)$ decomposition into $(F_1, F_2)$:** Because Eq. (40) is a single scalar sum of $F_1 I_{p1} + F_2 I_{p2}$, there are two physically natural, exact decompositions that both satisfy Eq. (40) identically:
1. **Path-averaged marginal (thermodynamic) coefficients** (strictly matching $F_j(0^+, 0^+) = \partial\Omega_c/\partial I_{pj}|_0$ along every ray of fixed $\eta$):
   $$
   F_j^{(n_1+n_2)}(r_1, r_2) \equiv \int_0^1 \operatorname{Re}\!\left[\frac{\partial \Omega_c^{(n_1+n_2)}}{\partial I_{pj}}(s r_1, s r_2)\right] ds = \int_0^1 \operatorname{Re}\!\left[1 + \frac{u_{j,r}}{\tau_j \cos\alpha_j - u_{j,b}}\right]_{(s r_1, s r_2)} ds. \tag{43}
   $$
   By the Fundamental Theorem of Calculus along the ray $s \in [0, 1]$, $\kappa_{n_1+n_2} U_p + F_1 I_{p1} + F_2 I_{p2} = \operatorname{Re}\Omega_c^{(n_1+n_2)}$ holds identically for all $(r_1, r_2) > 0$.
2. **Instantaneous electron-partitioned return energies:** At the caustic $(t_1^*, t_2^*, t_r^*)$, each electron carries individual energy $E_j^* = \frac{1}{2}v_{j,r}^2 + I_{pj}$ with classical share $\kappa_j^{(n_1+n_2)} U_p = 2 u_{j,r0}^2 U_p$. For $(1+1)$ at small $(r_1, r_2)$, $\operatorname{Re}(E_j^* - \kappa_j U_p)/I_{pj}$ coincides with $F_j^{(1+1)}(0^+, 0^+)$, whereas for staggered $(1+2)$ and $(1+3)$, the asymmetry-induced return-time shift $\delta\alpha_r$ causes a zero-sum inter-electron kinetic-energy transfer $\pm (dE_{1,k}/d\alpha_r)_0\,\delta\alpha_r$ between $E_1^*$ and $E_2^*$ that cancels identically in their sum $\Omega_c = E_1^* + E_2^*$. Consequently, Eq. (43) is the unique decomposition free of zero-sum return-time redistribution artifacts.

### 3.2 Exact Symmetric $(1+1)$ Reduction Theorem

**Theorem 3 (Exact Symmetric $(1+1) = 2 \times \mathrm{SER}$ Theorem; formally proved in `formal/CausticProofs.lean`):**
*When $r_1 = r_2 = r$ (i.e., $I_{p1} = I_{p2} = I_p$, $\eta = 1$) and both electrons occupy the same return branch ($t_1 = t_2 = t_i$, $p_1 = p_2 = p$), every 1e SER fold caustic $(p^*, t_i^*, t_r^*)$ solving Eqs. (7a)–(7c) and (12) is an exact 2e $(1+1)$ DER fold caustic $(p^*, p^*, t_i^*, t_i^*, t_r^*)$ with*

$$
\det(S_{3\times 3}) = 2 v_i a\,\det(S_{2\times 2}) = 0, \qquad \mathcal{C}_{2\mathrm{e}}(t_i^*, t_i^*, t_r^*) = 2 a v_r\,\mathcal{C}_{1\mathrm{e}}(t_i^*, t_r^*) = 0, \tag{44}
$$

$$
\Omega_c^{(1+1)}(r, r) = 2\,\Omega_c^{\mathrm{SER}}(r), \qquad \kappa_{1+1} = 2\kappa_1 = 6.3462731334, \qquad F_{\mathrm{eff}}^{(1+1)}(r, r) = F_{\mathrm{SER}}(r). \tag{45}
$$

**Proof:** Setting $I_{p1} = I_{p2} = I_p$, $t_1 = t_2 = t_i$, $p_1 = p_2 = p$ makes $\tau_1 = \tau_2 = \tau$, $v_{1,b} = v_{2,b} = v_i$, $v_{1,r} = v_{2,r} = v_r$, $a_1 = a_2 = a$, and $\mathcal{C}_{1\mathrm{e}}^{(1)} = \mathcal{C}_{1\mathrm{e}}^{(2)} = \mathcal{C}_{1\mathrm{e}}$. Eqs. (28a)–(28d) reduce to two copies of Eqs. (7a)–(7b); Eq. (28e) gives $\Omega = 2(\frac{1}{2}v_r^2 + I_p) = 2\Omega_c^{\mathrm{SER}}(r)$; and Eq. (35)–(36) directly yield Eq. (44). $\square$

### 3.3 Exact Small-$(r_1, r_2)$ Perturbation Theory, Hierarchy $F_{\mathrm{eff}}^{(1+1)} > F_{\mathrm{eff}}^{(1+3)} > F_{\mathrm{eff}}^{(1+2)}$, and Return-Time Shift

**Proof that $\delta\alpha_{r,c}^{(1)} \equiv 0$ for all three families:** Expand $\mathcal{C}_{1\mathrm{e}}^{(j)}/a_j$ from Eq. (38) around the classical birth condition $u_{j,b} = 0$ ($G_j \equiv u_{j,r}/\tau_j + \cos\alpha_r$):

$$
\frac{\mathcal{C}_{1\mathrm{e}}^{(j)}}{a_j} = \frac{e_j G_j - u_{j,b} e_r/\tau_j}{u_{j,b}/\tau_j - e_j} = -G_j - \frac{u_{j,b} u_{j,r}}{\tau_j^2 e_j} + O(u_{j,b}^2). \tag{46}
$$

Taking the partial derivative with respect to $\alpha_j$ at $u_{j,b} = 0$ (where $\partial_{\alpha_j} u_{j,r} = u_{j,b}/\tau_j = 0$, $\partial_{\alpha_j} G_j = +u_{j,r0}/\tau_{j0}^2$, and $\partial_{\alpha_j} u_{j,b} = -e_{j0}$) yields

$$
\left.\frac{\partial}{\partial \alpha_j}\!\left(\frac{u_{j,r}\,\mathcal{C}_{1\mathrm{e}}^{(j)}}{a_j}\right)\right|_{u_{j,b}=0} = u_{j,r0}\left(-\frac{u_{j,r0}}{\tau_{j0}^2} - \frac{(-e_{j0}) u_{j,r0}}{\tau_{j0}^2 e_{j0}}\right) \equiv 0 \qquad (j = 1, 2). \tag{47}
$$

Hence the $O(\sqrt{r_1}, \sqrt{r_2})$ birth shifts $\delta\alpha_j^{(1)} = +i\sqrt{r_j/2}/|\cos\alpha_{j0}|$ decouple identically from the caustic equation $\sum_j u_{j,r}\mathcal{C}_{1\mathrm{e}}^{(j)}/a_j = 0$ at $O(\sqrt{r})$, leaving $K''(\alpha_{r0})\,\delta\alpha_r^{(1)} = 0$ with nonzero classical curvature $K''(\alpha_{r0}) < 0$. Therefore $\delta\alpha_r^{(1)} \equiv 0$ for **all** return families $(1+1)$, $(1+2)$, and $(1+3)$.

Evaluating Eq. (42) as $(r_1, r_2) \to (0^+, 0^+)$ and integrating the $O(\sqrt{r_j})$ imaginary correction gives the **exact two-electron small-$(r_1, r_2)$ asymptotic expansion**:

$$
\frac{\Omega_c^{(n_1+n_2)}(r_1, r_2)}{U_p} = \kappa_{n_1+n_2} + F_1^{(n_1+n_2)}(0^+)\,r_1 + F_2^{(n_1+n_2)}(0^+)\,r_2 + i\left(c_{3,1}^{(n_1+n_2)} r_1^{3/2} + c_{3,2}^{(n_1+n_2)} r_2^{3/2}\right) + O(r^2), \tag{48}
$$

with exact closed-form analytical coefficients

$$
F_j^{(n_1+n_2)}(0^+) = 1 + \frac{u_{j,r0}}{\tau_{j0}\cos\alpha_{j0}} = 1 + \frac{v_{j,r0}}{\tau_{j0}\,E_z(t_{j0})}, \qquad c_{3,j}^{(n_1+n_2)} = \frac{\sqrt{2}}{3}\frac{u_{j,r0}\sin\alpha_{j0}}{\tau_{j0}\cos^2\alpha_{j0}\,|\cos\alpha_{j0}|}. \tag{49}
$$

**Exact classical and small-$(r_1, r_2)$ universal constants across all three families (CW):**

| Family | $\alpha_{1,0}$ (rad) | $\alpha_{2,0}$ (rad) | $\alpha_{r0}$ (rad) | $\kappa_{n_1+n_2}$ | $F_1(0^+)$ | $F_2(0^+)$ | $F_{\mathrm{eff}}(0^+;\eta=1)$ | $F_{\mathrm{eff}}(0^+;\mathrm{He})$ | $c_{3,1}$ | $c_{3,2}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $1+1$ | $+0.313408$ | $+0.313408$ | $4.398981$ | $6.346273$ | $1.324089$ | $1.324089$ | $1.324089$ | $1.324089$ | $+0.052049$ | $+0.052049$ |
| $1+3$ | $-6.170527$ | $+0.280005$ | $4.504471$ | $5.529216$ | $1.102842$ | $1.309074$ | $1.205958$ | $1.244892$ | $+0.005520$ | $+0.043595$ |
| $1+2$ | $-3.038996$ | $+0.285594$ | $4.486465$ | $4.678019$ | $0.883491$ | $1.311686$ | $1.097589$ | $1.178426$ | $-0.005685$ | $+0.044963$ |

**Physical mechanism of the universal hierarchy $F_{\mathrm{eff}}^{(1+1)} > F_{\mathrm{eff}}^{(1+3)} > F_{\mathrm{eff}}^{(1+2)}$ (Tunnel-Exit Momentum-Boost Picture):**
Equation (49) admits a transparent three-line physical derivation. Under quasistatic tunneling at field $E_z(t_{j0})$, electron $j$ exits the barrier at position $z_{\mathrm{exit}, j} = -I_{pj}/E_z(t_{j0})$. To close its trajectory back to the origin $z = 0$ over excursion time $\tau_{j0} = t_{r0} - t_{j0}$, its canonical momentum must shift by $\Delta p_j = (0 - z_{\mathrm{exit}, j})/\tau_{j0} = +I_{pj}/(\tau_{j0} E_z(t_{j0}))$. Because the classical total kinetic energy $K(t_r)$ is stationary at $t_{r0}$ (envelope theorem), this shifts electron $j$'s return kinetic energy by $\Delta E_{k,j} = v_{j,r0}\Delta p_j = [v_{j,r0}/(\tau_{j0} E_z(t_{j0}))]\,I_{pj}$, yielding $\Delta\Omega_j = I_{pj} + \Delta E_{k,j} = F_j(0^+)\,I_{pj}$:
1. **Family $(1+1)$ (highest, $F_{\mathrm{eff}} = 1.3241$):** Both electrons tunnel on the same positive field crest ($E_1, E_2 > 0$), return with positive velocity ($v_{1,r0}, v_{2,r0} > 0$), and undergo short excursions ($\tau_{10} = \tau_{20} = 4.086\,\mathrm{rad}$). Both receive the full $+0.324$ tunnel-exit kinetic boost.
2. **Family $(1+3)$ (intermediate, $F_{\mathrm{eff}} = 1.2060$ at $\eta = 1$, $1.2449$ for He):** Electron 1 is born one **full** cycle earlier on a **same-polarity** crest ($\cos\alpha_{1,0} = +0.9937 > 0$, $v_{1,r0} > 0$), so its momentum shift $\Delta p_1 > 0$ still boosts its return energy, but its long excursion ($\tau_{10} = 10.675\,\mathrm{rad} \approx 2.53\,\tau_{20}$) attenuates the boost by $1/\tau_{10}$ down to $+0.103$ ($F_1^{(1+3)} = 1.1028$).
3. **Family $(1+2)$ (lowest, $F_{\mathrm{eff}} = 1.0976$ at $\eta = 1$, $1.1784$ for He — sub-unity $F_1 < 1$!):** Electron 1 is born one **half-cycle** earlier on an **opposite-polarity** crest ($\cos\alpha_{1,0} = -0.9947 < 0$), while returning with $v_{1,r0} = +0.8722 A_0 > 0$. Consequently, its tunnel exit $z_{\mathrm{exit},1} = -I_{p1}/E_z(t_{1,0}) > 0$ lies on the *same* side from which it approaches the core: the electron travels a shorter net distance back to the nucleus, $\Delta p_1 < 0$ **opposes** $v_{1,r0}$, and its return kinetic energy *decreases* by $-0.1165\,I_{p1}$, producing the remarkable **sub-unity Lewenstein coefficient** $F_1^{(1+2)}(0^+) = 0.8835 < 1$.

Notice further how Dyson causal ordering amplifies $\eta$-dependence: because $I_{p2} = \eta I_{p1}$ is assigned to the later-born electron 2 ($F_2 \approx 1.31$), increasing $\eta > 1$ shifts the weight $\eta/(1+\eta)$ onto $F_2$ and raises $F_{\mathrm{eff}}^{(1+2)}$ and $F_{\mathrm{eff}}^{(1+3)}$ monotonically toward $\approx 1.31$ (while preserving the strict ordering $F_{\mathrm{eff}}^{(1+1)} > F_{\mathrm{eff}}^{(1+3)} > F_{\mathrm{eff}}^{(1+2)}$ for all finite $\eta > 0$).

**How asymmetry $\eta = I_{p2}/I_{p1}$ shifts the shared return time $t_r$:**
Differentiating the caustic stationarity condition $\frac{d}{d\alpha_r}[E_1(\alpha_r; r_1) + E_2(\alpha_r; r_2)] = 0$ with respect to $r_j$ at $r_1 = r_2 = 0$, using $E_j(\alpha_r; r_j) = 2 u_{j,r0}(\alpha_r)^2 + [1 + u_{j,r0}(\alpha_r)/(\tau_j(\alpha_r)\cos\alpha_j(\alpha_r))]\,r_j + O(r_j^{3/2})$, yields the exact linear return-phase shift

$$
\delta\alpha_{r,c}^{(n_1+n_2)} = \chi_1^{(n_1+n_2)} r_1 + \chi_2^{(n_1+n_2)} r_2 + O(r^{3/2}), \qquad \chi_j^{(n_1+n_2)} \equiv -\frac{1}{K''(\alpha_{r0})}\left.\frac{d}{d\alpha_r}\!\left(\frac{u_{j,r0}(\alpha_r)}{\tau_j(\alpha_r)\cos\alpha_j(\alpha_r)}\right)\right|_{\alpha_{r0}}, \tag{50}
$$

where $K''(\alpha_{r0}) = \left.\frac{d^2}{d\alpha_r^2}[2u_{1,r0}^2 + 2u_{2,r0}^2]\right|_{\alpha_{r0}} < 0$. The exact numerical values are:
- **$(1+1)$:** $K'' = -8.57904$, $\chi_1 = \chi_2 = -0.0162109\,\mathrm{rad}$ ($\delta\alpha_{r,c} = -0.016211\,r_1(1 + \eta)$).
- **$(1+2)$:** $K'' = -7.67191$, $\chi_1 = -0.0002817\,\mathrm{rad}$, $\chi_2 = -0.0188306\,\mathrm{rad}$ ($|\chi_2/\chi_1| = 66.8$).
- **$(1+3)$:** $K'' = -8.53130$, $\chi_1 = -0.0002338\,\mathrm{rad}$, $\chi_2 = -0.0170624\,\mathrm{rad}$ ($|\chi_2/\chi_1| = 73.0$).

In all three families, finite $I_{pj}$ pulls the shared recombination time **earlier** ($\chi_j < 0$). In the staggered families $(1+2)$ and $(1+3)$, the return-time shift is $>98\%$ controlled by the later-born electron 2 (carrying $I_{p2} = \eta I_{p1}$), so at fixed total $r_0 = r_1 + r_2$, increasing asymmetry $\eta$ shifts the shared return phase $\alpha_{r,c}$ monotonically earlier toward electron 2's individual first-return caustic $\alpha_{r,c}^{(n=1)} \approx 4.38$.

### 3.4 Exact Envelope-Theorem Formula for the Dipole-Phase Intensity Slope $\alpha_I$

For macroscopic phase matching and quantum-orbit discrimination, the dipole-phase intensity slope at fixed harmonic energy $\Omega$ is defined as

$$
\alpha_I(\Omega; I) \equiv -\frac{d\operatorname{Re}\!\left[\Phi_{2\mathrm{e}}\big(p_1^*(I), p_2^*(I), t_1^*(I), t_2^*(I), t_r^*(I); \Omega, I\big)\right]}{dI}. \tag{51}
$$

**Theorem 4 (Exact Envelope-Theorem Cancellation for $\alpha_I$; formally proved in `formal/CausticProofs.lean`):**
*Along any smooth branch of 5D saddle points $\mathbf{q}^*(I) = (p_1^*, p_2^*, t_1^*, t_2^*, t_r^*)$ satisfying $\nabla_{\mathbf{q}}\Phi_{2\mathrm{e}}(\mathbf{q}^*(I); \Omega, I) = \mathbf{0}$, all five implicit parameter derivatives vanish identically:*

$$
\frac{d\Phi_{2\mathrm{e}}(\mathbf{q}^*(I); \Omega, I)}{dI} = \underbrace{\nabla_{\mathbf{q}}\Phi_{2\mathrm{e}}\big|_{\mathbf{q}^*}}_{=\,\mathbf{0}}\cdot\frac{d\mathbf{q}^*}{dI} + \left.\frac{\partial \Phi_{2\mathrm{e}}}{\partial I}\right|_{\mathbf{q}^*} = -\left.\frac{\partial S_{2\mathrm{e}}}{\partial I}\right|_{\mathbf{q}^*}. \tag{52}
$$

To evaluate $\partial S_{2\mathrm{e}}/\partial I$ explicitly while holding $(p_1, p_2, t_1, t_2, t_r)$ fixed, note that $A_z(t; I) = \sqrt{I/I_{\mathrm{a.u.}}}\,\hat{a}(t)$ scales as $I^{1/2}$ ($\partial A_z/\partial I = A_z/(2I)$), so

$$
\left.\frac{\partial S_{2\mathrm{e}}}{\partial I}\right|_{\mathbf{q}^*} = \frac{1}{2I}\sum_{j=1}^2 \int_{t_j^*}^{t_r^*} \big(p_j^* + A_z(t)\big)\,A_z(t)\,dt = \frac{1}{2I}\sum_{j=1}^2 \int_{t_j^*}^{t_r^*} \big(p_j^* + A_z(t)\big)^2\,dt, \tag{53}
$$

where the second equality uses the exact saddle-point return condition $p_j^*\int_{t_j^*}^{t_r^*}(p_j^* + A_z(t))\,dt = 0$! Equivalently, in terms of the dimensionless kinetic action integral $\mathcal{K}(\alpha_j, \alpha_r) \equiv \frac{\omega}{U_p}\int_{t_j}^{t_r}\frac{1}{2}(p_{j,\mathrm{st}} + A_z(t))^2\,dt$ (proportional to $U_p = I/(4\omega^2 I_{\mathrm{a.u.}})$),

$$
\alpha_I(\Omega; I) = \frac{1}{4\omega^3 I_{\mathrm{a.u.}}}\,\operatorname{Re}\!\left[\mathcal{K}(\alpha_1^*, \alpha_r^*) + \mathcal{K}(\alpha_2^*, \alpha_r^*)\right], \tag{54}
$$

where for a CW field, $\mathcal{K}(a, b)$ evaluates in closed form to (matching `legacy_code/p1_audit_swarm_numerics.py`, Suite 10):

$$
\mathcal{K}_{\mathrm{CW}}(a, b) = (2 k^2 + 1)(b - a) + 4 k (\cos b - \cos a) - \frac{1}{2}(\sin 2b - \sin 2a), \qquad k = -\frac{\cos b - \cos a}{b - a}. \tag{55}
$$

Equation (54) immediately explains why long-excursion staggered $(1+3)$ trajectories possess $\sim 3\times$ larger dipole-phase slopes ($\alpha_I \approx 0.44\text{--}0.56 \times 10^{-13}\,\mathrm{cm}^2/\mathrm{W}$ at $400\,\mathrm{nm}$, $I = 2.0\times 10^{15}\,\mathrm{W/cm}^2$) than short-excursion $(1+1)$ trajectories ($\alpha_I \approx 0.13\text{--}0.18 \times 10^{-13}\,\mathrm{cm}^2/\mathrm{W}$).

---

## 4. Four-Branch Catastrophe Unfolding and Uniform Diffraction Amplitude

A central theoretical question for two-electron DER is how the single-electron short/long pair $\{S_1, L_1\} \times \{S_2, L_2\}$—forming four product orbit combinations $(S_1 S_2,\, S_1 L_2,\, L_1 S_2,\, L_1 L_2)$—unfolds as the ionization-potential asymmetry $\eta = I_{p2}/I_{p1}$ moves from $\eta = 1$ to $\eta > 1$, and how this connects to the strict simultaneous-return 5D caustic.

### 4.1 Exact Corank Classification: Strict 5D Simultaneous Fold ($A_2$) vs 6D Product Double-Fold ($A_2 \times A_2$)

Consider first the **generalized 6D two-return-time DER amplitude** with finite electron-electron interaction / recollision temporal correlation kernel $K_{\mathrm{ee}}(t_{r1} - t_{r2}) = \frac{1}{\sqrt{2\pi}\sigma_t}\exp\!\left[-\frac{(t_{r1} - t_{r2})^2}{2\sigma_t^2}\right]$ of temporal width $\sigma_t > 0$ (whose $\sigma_t \to 0^+$ limit $K_{\mathrm{ee}} \to \delta(t_{r1} - t_{r2})$ recovers the exact 5D simultaneous-recombination integral Eq. (24) identically):

$$
D_{2\mathrm{e}}(\Omega; \sigma_t) = \iint dt_{r1}\,dt_{r2}\,K_{\mathrm{ee}}(t_{r1} - t_{r2})\,\exp\!\left[i\Omega\frac{t_{r1}+t_{r2}}{2}\right] d_1(t_{r1})\,d_2(t_{r2}) = \frac{1}{2\pi}\int d\Omega_1\,\widetilde{K}_{\mathrm{ee}}\!\left(\frac{\Omega_1 - \Omega_2}{2}\right) D_1(\Omega_1)\,D_2(\Omega - \Omega_1), \tag{56}
$$

where $\Omega_2 = \Omega - \Omega_1$, $\widetilde{K}_{\mathrm{ee}}(\delta\Omega) = \exp(-\frac{1}{2}\sigma_t^2\,\delta\Omega^2)$, and $d_j(t_{rj}) \propto \exp[-i\widetilde{S}_j(t_{rj})]$ is each electron's momentum- and birth-time-reduced continuum recombination amplitude. The effective 6D action in $(t_{r1}, t_{r2})$ is

$$
\Psi_{6\mathrm{D}}(t_{r1}, t_{r2}; \Omega, \sigma_t) = \frac{\Omega}{2}(t_{r1} + t_{r2}) - \widetilde{S}_1(t_{r1}) - \widetilde{S}_2(t_{r2}) + \frac{i}{2\sigma_t^2}(t_{r1} - t_{r2})^2. \tag{57}
$$

Denoting $\lambda \equiv i/\sigma_t^2$, the coupled 2D saddle-point equations $\nabla_{(t_{r1}, t_{r2})}\Psi_{6\mathrm{D}} = \mathbf{0}$ and exact $2 \times 2$ return-time Hessian are

$$
E_1(t_{r1}) - \lambda(t_{r1} - t_{r2}) = \frac{\Omega}{2}, \qquad E_2(t_{r2}) + \lambda(t_{r1} - t_{r2}) = \frac{\Omega}{2}, \tag{58}
$$

$$
H_{2\times 2}^{(6\mathrm{D})} = \begin{pmatrix} -E'_1(t_{r1}) + \lambda & -\lambda \\ -\lambda & -E'_2(t_{r2}) + \lambda \end{pmatrix}, \qquad \det H_{2\times 2}^{(6\mathrm{D})} = E'_1(t_{r1}) E'_2(t_{r2}) - \lambda\big[E'_1(t_{r1}) + E'_2(t_{r2})\big] = 0. \tag{59}
$$

Expanding each electron's return energy locally around its individual 1e fold caustic $(t_{r,c}^{(j)}, \Omega_c^{(j)})$ as $E_j(t_{rj}) \simeq \Omega_c^{(j)} - \Delta_j^3 (t_{rj} - t_{r,c}^{(j)})^2$ (where $\Delta_j^3 = -\frac{1}{2}E''_j(t_{r,c}^{(j)}) > 0$), Eq. (58) is a system of two coupled quadratics in $(t_{r1}, t_{r2})$, which by Bézout's theorem admits **at most $2 \times 2 = 4$ complex saddle-point branches**: $(S_1 S_2,\, S_1 L_2,\, L_1 S_2,\, L_1 L_2)$, classified by the signs of $\operatorname{Re}(t_{rj} - t_{r,c}^{(j)})$ ($< 0 \Rightarrow S_j$, $> 0 \Rightarrow L_j$).

Equation (59) completely classifies the catastrophe topology across **both** asymmetry $\eta$ and temporal locking $\sigma_t$:

1. **Degenerate double-fold corner ($\eta = 1$, $(1+1)$ family, $\sigma_t \to \infty$ / energy-partitioned plane):**
   In the $(\Omega_1, \Omega_2)$ plane (or $\lambda \to 0$), $\det H_{2\times 2}^{(6\mathrm{D})} \to E'_1(t_{r1}) E'_2(t_{r2}) = 0$ defines two orthogonal $A_2$ fold lines:
   - Fold $F_1$: $t_{r1} = t_{r,c}^{(1)}$ ($\Omega_1 = \Omega_c^{(1)}$, coalescing $S_1 S_2 \leftrightarrow L_1 S_2$ and $S_1 L_2 \leftrightarrow L_1 L_2$);
   - Fold $F_2$: $t_{r2} = t_{r,c}^{(2)}$ ($\Omega_2 = \Omega_c^{(2)}$, coalescing $S_1 S_2 \leftrightarrow S_1 L_2$ and $L_1 S_2 \leftrightarrow L_1 L_2$).
   They intersect at the **codimension-2 double-fold corner ($A_2 \times A_2$)** $(t_{r,c}^{(1)}, t_{r,c}^{(2)})$ where all four branches $(S_1 S_2, S_1 L_2, L_1 S_2, L_1 L_2)$ coalesce simultaneously at total energy $\Omega = \Omega_c^{(1)} + \Omega_c^{(2)}$. At $\eta = 1$ in $(1+1)$, $t_{r,c}^{(1)} = t_{r,c}^{(2)}$ and $\Omega_c^{(1)} = \Omega_c^{(2)}$, so this four-branch corner lies **directly on the equal-time diagonal** $t_{r1} = t_{r2}$ and equal-energy slice $\Omega_1 = \Omega_2 = \Omega/2$.

2. **Asymmetry unfolding ($\eta > 1$) in the finite-$\sigma_t$ / energy-partitioned regime:**
   As $\eta$ moves above $1$ ($r_2 > r_1$), $\Omega_c^{(2)}(r_2) > \Omega_c^{(1)}(r_1)$ and $\operatorname{Re}(t_{r,c}^{(2)}) < \operatorname{Re}(t_{r,c}^{(1)})$ separate cleanly:
   - Along the equal-energy slice $\Omega_1 = \Omega_2 = \Omega/2$ ($\sigma_t \gg \Delta_j^{-1}$), the single degenerate double-fold splits into two separated fold caustics: a **lower (primary) fold** at $\Omega = 2\Omega_c^{(1)}(r_1)$ ($S_1 \leftrightarrow L_1$ coalescence while electron 2 remains split into $S_2, L_2$) and an **upper (secondary) fold** at $\Omega = 2\Omega_c^{(2)}(r_2)$ ($S_2 \leftrightarrow L_2$ coalescence).
   - At intermediate temporal locking ($0 < \sigma_t < \infty$), Eq. (59) curves the intersecting fold lines into a smooth **primary simultaneous-like fold** (coalescing $S_1 S_2 \leftrightarrow L_1 L_2$ near $t_{r1} \approx t_{r2}$) plus **secondary mixed-branch fold/cusp ($A_3$) caustics** governing the mixed $(S_1 L_2, L_1 S_2)$ saddles, which carry large return-time mismatch $|\Delta t_r| = |t_{r1} - t_{r2}|$. As $\sigma_t$ shrinks below a critical locking scale $\sigma_{t,c} \sim (|\Omega_c - \Omega|^{-1/2} \Delta^{-3/2})^{1/2}$, the mixed branches are pushed off the physical contour with exponential suppression $\exp[-(\Delta t_r)^2/(2\sigma_t^2)]$ (leaving strictly 2 real-axis-adjacent synchronous roots as $\sigma_t \to 0$).

3. **Strict simultaneous-return 5D slice ($\sigma_t \to 0^+$, $t_{r1} = t_{r2} = t_r$):**
   Dividing Eq. (59) by $-\lambda$ as $|\lambda| \to \infty$ gives $E'_1(t_r) + E'_2(t_r) = 0$, identically our 5D caustic condition $\mathcal{C}_{2\mathrm{e}} = 0$! Crucially, in strict 5D simultaneous DER ($t_{r1} = t_{r2} = t_r$), the $3\times 3$ Hessian $S_{3\times 3}$ has **corank 1** ($\operatorname{rank} S_{3\times 3} = 2$) even at $\eta = 1$, because the antisymmetric birth-time eigenvector $(1, -1, 0)^T$ retains nonzero eigenvalue $v_i a \neq 0$. Thus, for any fixed return family $(n_1 + n_2)$, strict 5D simultaneous DER has **two** physical coalescing saddle points ($B_-$, early return $\operatorname{Re} t_r < \operatorname{Re} t_{r,c}$, and $B_+$, late return $\operatorname{Re} t_r > \operatorname{Re} t_{r,c}$) meeting at a single Whitney $A_2$ fold caustic.
   **Quadrant-traversal topology as $\eta$ moves from $1$ to $> 1$:** Slicing the 2D $(t_{r1}, t_{r2})$ quadrant map with the simultaneous diagonal $t_{r1} = t_{r2} = t_r$ reveals a striking topological transition:
   - At $\eta = 1$ in $(1+1)$ ($t_{r,c}^{(1)} = t_{r,c}^{(2)}$): the diagonal passes straight through the double-fold corner, so $B_-$ is purely $S_1 S_2$ and $B_+$ is purely $L_1 L_2$ all the way to coalescence.
   - For $\eta > 1$ in $(1+1)$ — and for **all** $\eta$ in staggered $(1+2)$ and $(1+3)$ — we have $\operatorname{Re} t_{r,c}^{(2)} < \operatorname{Re} t_{r,c}^{(n_1+n_2)} < \operatorname{Re} t_{r,c}^{(1)}$. The diagonal misses the corner and traverses **three** quadrants:
     $$
     S_1 S_2 \;\big(\operatorname{Re}t_r < \operatorname{Re}t_{r,c}^{(2)}\big) \;\xrightarrow{\;t_r = t_{r,c}^{(2)}\;}\; S_1 L_2 \;\big(\operatorname{Re}t_{r,c}^{(2)} < \operatorname{Re}t_r < \operatorname{Re}t_{r,c}^{(1)}\big) \;\xrightarrow{\;t_r = t_{r,c}^{(1)}\;}\; L_1 L_2 \;\big(\operatorname{Re}t_r > \operatorname{Re}t_{r,c}^{(1)}\big). \tag{60}
     $$
     Consequently, as $\Omega$ approaches $\Omega_c^{(n_1+n_2)}$ from below, $B_-$ transitions continuously from $S_1 S_2 \to S_1 L_2$ at $\Omega_{\mathrm{cross},2} = \Omega_{\mathrm{sp}}(t_{r,c}^{(2)})$, while $B_+$ transitions from $L_1 L_2 \to S_1 L_2$ at $\Omega_{\mathrm{cross},1} = \Omega_{\mathrm{sp}}(t_{r,c}^{(1)})$; the actual simultaneous 2e fold coalescence takes place **strictly inside the mixed $S_1 L_2$ sector** (electron 1 still short, electron 2 already long), while the opposite mixed quadrant $L_1 S_2$ is bypassed along the simultaneous diagonal (and appears only for $\eta < 1$ or finite delay $\Delta t_r > 0$).

### 4.2 Two-Airy Desynchronization Theorem and Uniform Multi-Branch Diffraction Amplitude

In the local cubic-fold approximation for each single-electron amplitude, $d_j(t_{rj}) \propto \exp[-i S_{j,c} - i\Omega_c^{(j)}(t_{rj} - t_{r,c}^{(j)}) - \frac{i}{3}\Delta_j^3(t_{rj} - t_{r,c}^{(j)})^3]$, multiplying $d_1(t_r) d_2(t_r)$ in the simultaneous limit ($\sigma_t \to 0$) and completing the cube yields the **Two-Airy Desynchronization Theorem**:

$$
\Omega_c^{(n_1+n_2)}(r_1, r_2) \simeq \Omega_c^{(n_1)}(r_1) + \Omega_c^{(n_2)}(r_2) - \Delta\Omega_{\mathrm{desync}}, \qquad \Delta\Omega_{\mathrm{desync}} = \frac{\Delta_1^3 \Delta_2^3}{\Delta_1^3 + \Delta_2^3}\left(t_{r,c}^{(n_1)} - t_{r,c}^{(n_2)}\right)^2, \tag{61a}
$$

$$
t_{r,c}^{(n_1+n_2)} \simeq \frac{\Delta_1^3\,t_{r,c}^{(n_1)} + \Delta_2^3\,t_{r,c}^{(n_2)}}{\Delta_1^3 + \Delta_2^3}, \qquad \Delta_{\mathrm{Ai}}^{(n_1+n_2)} = \left(\Delta_1^3 + \Delta_2^3\right)^{1/3}. \tag{61b}
$$

Equation (61) reproduces the exact 2e complex caustic energy to within $3\times 10^{-5}\,U_p$ across $(1+1)$, $(1+2)$, and $(1+3)$ (e.g., at $r_1 = 0.5, r_2 = 1.1$: exact vs predicted desynchronization deficits are $0.000046$ vs $0.000046\,U_p$ for $1+1$, $0.04848$ vs $0.04851\,U_p$ for $1+2$, and $0.06101$ vs $0.06097\,U_p$ for $1+3$), and for symmetric $(1+1)$ gives the exact Airy-convolution scaling $\Delta_{\mathrm{Ai}}^{(1+1)} = 2^{1/3}\Delta_{\mathrm{Ai}}^{1\mathrm{e}}$.

**Uniform diffraction amplitude across the 2e caustic:**
1. **Strict simultaneous 5D DER ($\sigma_t = 0$):** Because the 5D caustic is a corank-1 $A_2$ fold, the exact global uniform amplitude for each return family $(n_1 + n_2)$ is the **CFU Airy formula**, Eq. (22), evaluated on the two coalescing 5D saddle points $B_-$ (replacing $S$) and $B_+$ (replacing $L$) with 5D saddle-point weights including the momentum and birth-time Gaussian prefactors:
   $$
   A_{B_\pm} = \frac{g_{2\mathrm{e}}(p_1^\pm, p_2^\pm, t_1^\pm, t_2^\pm, t_r^\pm)}{\sqrt{\tau_1^\pm \tau_2^\pm\, (v_{1,b}^\pm a_1^\pm)(v_{2,b}^\pm a_2^\pm)}\,\sqrt{\pm\Psi''_{2\mathrm{e}}(t_r^\pm)}}, \qquad \Psi''_{2\mathrm{e}}(t_r) = -\frac{\mathcal{C}_{2\mathrm{e}}}{a_1 a_2} = \frac{\det(S_{3\times 3})}{(v_{1,b} a_1)(v_{2,b} a_2)}, \tag{62}
   $$
   where $(v_{1,b} a_1)(v_{2,b} a_2)$ stays strictly nonzero through the caustic, while $\Psi''_{2\mathrm{e}}(t_r^\pm)$ vanishes linearly in $(t_r^\pm - t_{r,c})$ and cancels the $(-\zeta)^{\pm 1/4}$ factors smoothly. The total simultaneous DER spectrum is the coherent sum over all three return families $D_{2\mathrm{e}}^{\mathrm{tot}}(\Omega) = D_{\mathrm{CFU}}^{(1+1)}(\Omega) + D_{\mathrm{CFU}}^{(1+2)}(\Omega) + D_{\mathrm{CFU}}^{(1+3)}(\Omega)$.
2. **Finite-$\sigma_t$ four-branch uniform diffraction amplitude:** Evaluating Eq. (56) directly with the two uniform 1e CFU Airy amplitudes gives the exact multi-branch integral (smooth across all primary folds, secondary folds, and the $\eta = 1$ double-fold corner):
   $$
   D_{2\mathrm{e}}(\Omega; \sigma_t) = \frac{1}{2\pi}\int_{-\infty}^{\infty} d\Omega_1\,\exp\!\left[-\frac{\sigma_t^2}{8}(2\Omega_1 - \Omega)^2\right] D_{\mathrm{CFU}}^{(1)}(\Omega_1)\,D_{\mathrm{CFU}}^{(2)}(\Omega - \Omega_1), \tag{63}
   $$
   which reduces analytically via $\int \operatorname{Ai}(x)\operatorname{Ai}(z - x)\,dx = 2^{-1/3}\operatorname{Ai}(2^{-1/3}z)$ to the exact 1D Airy profile $\operatorname{Ai}\!\big((\Omega - \Omega_c^{(n_1+n_2)})/\Delta_{\mathrm{Ai}}^{(n_1+n_2)}\big)$ in the $\sigma_t \to 0^+$ simultaneous limit and to the 4-branch product $\operatorname{Ai}_1(\Omega_1)\operatorname{Ai}_2(\Omega_2)$ in the large-$\sigma_t$ limit.

---

## 5. Beyond-Volkov Interactions, Finite Pulse Envelopes, and Weak Ellipticity

### 5.1 First-Order Eikonal Nuclear-Coulomb and Mutual $V_{ee}$ Action Correction

In the full interacting two-electron Hamiltonian $H_{2\mathrm{e}}(t) = \sum_{j=1}^2[\frac{1}{2}\mathbf{p}_j^2 + V_{\mathrm{nuc}}(\mathbf{r}_j) + \mathbf{r}_j\cdot\mathbf{E}(t)] + V_{ee}(\mathbf{r}_1 - \mathbf{r}_2)$ (with 1D+1D soft-core potentials $V_{\mathrm{nuc}}(z) = -Z/\sqrt{z^2 + a^2}$, $V_{ee}(z_1 - z_2) = \lambda_{ee}/\sqrt{(z_1 - z_2)^2 + b^2}$, $Z = 2$, $a^2 = 0.50$, $b^2 = 0.328$, or 3D regularized Coulomb potentials with core matching radius $a_{\mathrm{reg}}$ and transverse impact parameter $\rho_\perp$), the potential energy enters the Hamiltonian action $S = \int (T + V + I_p)\,dt$ with a **plus** sign ($S_{2\mathrm{e}} = S_{2\mathrm{e}}^{(0)} + \Delta S_{\mathrm{Coul}+ee}$, $\Phi_{2\mathrm{e}} = \Omega t_r - S_{2\mathrm{e}}$).

Along the unperturbed Volkov saddle-point trajectories $z_j(t) = \int_{t_j}^{t}(p_{j,\mathrm{st}} + A_z(t'))\,dt'$ (which satisfy $z_j(t_j) = z_j(t_r) = 0$), we adopt the standard two-segment Coulomb-SFA contour separating the sub-barrier tunneling segment (absorbed into the ionization potential $I_{pj}$ and PPT/ADK rate prefactor) from the real-time continuum segment $t \in [t_{j,\mathrm{Re}}, t_{r,\mathrm{Re}}]$ with regularized real continuum trajectories $x_j(t) \equiv \operatorname{Re}\,z_j(t)$ (strictly avoiding the complex branch points $z_j(t) = \pm i a$ of $\sqrt{z_j^2 + a^2}$ that occur near intermediate core zero-crossings in staggered $1+2$ and $1+3$ orbits).

Consistent with Dyson causal time-ordering ($t_{1,\mathrm{Re}} \le t_{2,\mathrm{Re}} < t_{r,\mathrm{Re}}$), electron 1 sees the screened ionic charge $Z_{\mathrm{eff},1} = Z - \lambda_{ee}$ while electron 2 remains bound during $[t_{1,\mathrm{Re}}, t_{2,\mathrm{Re}}]$, and both electrons experience the bare nuclear attraction $-Z$ plus mutual repulsion $V_{ee}$ during the joint continuum interval $[t_{\mathrm{hi}}, t_{r,\mathrm{Re}}]$ ($t_{\mathrm{hi}} = \max(t_{1,\mathrm{Re}}, t_{2,\mathrm{Re}})$):

$$
\Delta S_{\mathrm{Coul}} = \int_{t_{1,\mathrm{Re}}}^{t_{r,\mathrm{Re}}} \frac{-Z_1(t)}{\sqrt{x_1(t)^2 + a^2}}\,dt + \int_{t_{2,\mathrm{Re}}}^{t_{r,\mathrm{Re}}} \frac{-Z}{\sqrt{x_2(t)^2 + a^2}}\,dt, \qquad Z_1(t) = \begin{cases} Z - \lambda_{ee}, & t < t_{2,\mathrm{Re}}, \\ Z, & t \ge t_{2,\mathrm{Re}}, \end{cases} \tag{64a}
$$

$$
\Delta S_{ee} = \int_{t_{\mathrm{hi}}}^{t_{r,\mathrm{Re}}} \frac{\lambda_{ee}}{\sqrt{\big(x_1(t) - x_2(t)\big)^2 + b^2}}\,dt. \tag{64b}
$$

**Exact First-Order Eikonal Caustic Energy Shift:** Perturbing the saddle-point system by $\Delta S = \Delta S_{\mathrm{Coul}} + \Delta S_{ee}$ shifts $f_j \to f_j - \partial_{t_j}\Delta S = 0$ and $\Omega = \Omega_{\mathrm{sp}}^{(0)} + \partial_{t_r}\Delta S$. Applying the exact caustic envelope theorem ($d\Omega_{\mathrm{sp}}^{(0)}/dt_r = 0$, canceling $\delta t_r$) yields the **exact three-term eikonal caustic shift**:

$$
\Delta\Omega_c^{\mathrm{Coul}+ee} = \operatorname{Re}\!\left[\frac{\partial \Delta S}{\partial t_r} - \Lambda_1\,\frac{\partial \Delta S}{\partial t_1} - \Lambda_2\,\frac{\partial \Delta S}{\partial t_2}\right]_{\mathrm{caustic}}, \qquad \Lambda_j \equiv \frac{v_{j,r}}{\tau_j E_j - v_{j,b}}. \tag{65}
$$

**Exact Gauge & Singularity Cancellation Check:**
1. For a constant energy shift $V_1 \equiv \Delta V$, $\Delta S = \Delta V(t_r - t_1)$, so Eq. (65) gives $\Delta\Omega_c = (1 + \Lambda_1)\Delta V = (\partial\Omega_c/\partial I_{p1})\Delta V$ identically.
2. Differentiating $\int_{t_j}^{t_r} V(x_j(t))\,dt$ with respect to $t_r$ using $\partial_{t_r} x_j(t) = -\frac{t - t_j}{\tau_j} v_{j,r}$ yields $\partial_{t_r}\Delta S = V(0) - \frac{v_{j,r}}{\tau_j}\int_{t_j}^{t_r}(t - t_j)V'(x_j(t))\,dt = V(0) + v_{j,r}\delta v_{j,r}$ (exact total mechanical energy shift $\delta T_r + V(0)$ from Newton's force impulse $F = -V'$). Writing $V(0) = \int_{t_j}^{t_r}\frac{d}{dt}[\frac{t-t_j}{\tau_j}V(x_j)]\,dt$ cancels the core singularity $V(0)$ analytically:
   $$
   \frac{\partial}{\partial t_r}\int_{t_j}^{t_r} V(x_j(t))\,dt = \frac{1}{\tau_j}\int_{t_j}^{t_r} V(x_j(t))\,dt + \frac{1}{\tau_j}\int_{t_j}^{t_r} (t - t_j)\,\big(v_j(t) - v_{j,r}\big)\,V'(x_j(t))\,dt. \tag{66}
   $$
3. **Physical trends (converged with $N_{\mathrm{GL}} \ge 512$ Gauss–Legendre nodes to resolve intermediate core crossings):** For 1e SER ($Z_{\mathrm{eff}} = 1, a^2 = 0.50$, He 400 nm), Eq. (65) yields a modest Coulomb blueshift $\Delta\Omega_c^{\mathrm{Coul}} = +1.5\text{--}1.6\,\mathrm{eV}$. For 2e DER in 1D collinear soft-core geometry ($\lambda_{ee} = 1$), $\Delta\Omega_c^{ee} > 0$ scales linearly with $\lambda_{ee}$ at first order ($+5.4\text{--}5.8\,\mathrm{eV}$ for $1+2$ where opposite-side arrival partially cancels $V_{ee}(0)$, and $+13.4\text{--}18.8\,\mathrm{eV}$ for $1+1$ and $1+3$ where the electrons co-approach closely); in 3D geometry, finite transverse wavepacket separation $\rho_\perp$ replaces $b \to \sqrt{b^2 + \rho_\perp^2}$, softening the repulsive collinear peak while preserving the sign and $\lambda_{ee}$ scaling.

### 5.2 Finite-Pulse Envelope-Shape Caustic Equations ($\sin^2$, Trapezoidal, Gaussian)

Because the derivations of Eqs. (28)–(38) depend only on $E_z(t) = -\dot{A}_z(t)$ and $\dot{\mathcal{X}}(t) = A_z(t)$, the exact 5D saddle-point system $(f_1, f_2, \mathcal{C}_{2\mathrm{e}}) = \mathbf{0}$ applies verbatim to **any** finite pulse envelope $f(t)$ of duration $T_p = N_c T_0 = 2\pi N_c/\omega$ ($N_c \in \{4, 8, 16\}$) once $(E_z, A_z, \mathcal{X})$ are evaluated analytically or via converged Gauss–Legendre complex-contour quadrature along $t(s) = t_j + s(t_r - t_j)$ ($s \in [0, 1]$).

1. **Pure $\sin^2$ pulse** ($t \in [0, T_p]$, $\varphi_{\mathrm{CEP}} = 0$, $\Delta\omega = 2\pi/T_p = \omega/N_c$, $\omega_\pm = \omega \pm \Delta\omega$; exact convention of `legacy_code/p1_audit_layer2.py`):
   $$
   E_z(t) = E_0 \sin^2\!\left(\frac{\pi t}{T_p}\right)\cos(\omega t) = E_0\left[\frac{1}{2}\cos(\omega t) - \frac{1}{4}\cos(\omega_+ t) - \frac{1}{4}\cos(\omega_- t)\right], \tag{67a}
   $$
   $$
   A_z(t) = -E_0\left[\frac{\sin(\omega t)}{2\omega} - \frac{\sin(\omega_+ t)}{4\omega_+} - \frac{\sin(\omega_- t)}{4\omega_-}\right], \qquad \mathcal{X}(t) = E_0\left[\frac{\cos(\omega t) - 1}{2\omega^2} - \frac{\cos(\omega_+ t) - 1}{4\omega_+^2} - \frac{\cos(\omega_- t) - 1}{4\omega_-^2}\right]. \tag{67b}
   $$
   **Theorem 5 (Zero-DC Net Area of Integer-Cycle $\sin^2$ Pulses; formally proved in `formal/CausticProofs.lean`):** *For every integer $N_c \ge 2$, $\omega T_p = 2\pi N_c$, $\omega_+ T_p = 2\pi(N_c + 1)$, and $\omega_- T_p = 2\pi(N_c - 1)$ are nonzero integer multiples of $2\pi$, so $\sin(\omega T_p) = \sin(\omega_+ T_p) = \sin(\omega_- T_p) = 0$, implying $A_z(T_p) = A_z(0) = 0$ and $\int_0^{T_p} E_z(t)\,dt = 0$ identically.* (Note that $N_c = 1$ gives $\omega_- = 0$ and a nonzero DC offset $-E_0 T_p/4$; hence $N_c \ge 2$ is sharp.)

2. **Trapezoidal pulse with $\sin^2$ ramps** (exact convention of `legacy_code/p1_src/tdse2e_1d1d.cpp`, integer $N_c$ and ramp cycles $N_{\mathrm{ramp}} \ge 1$ with $2N_{\mathrm{ramp}} < N_c$, $T_{\mathrm{ramp}} = N_{\mathrm{ramp}} T_0$, $\Delta\omega_r = \pi/T_{\mathrm{ramp}} = \omega/(2 N_{\mathrm{ramp}})$):
   $$
   f_{\mathrm{trap}}(t) = \begin{cases}
   \sin^2\!\left(\dfrac{\pi t}{2 T_{\mathrm{ramp}}}\right), & 0 \le t < T_{\mathrm{ramp}}, \\[6pt]
   1, & T_{\mathrm{ramp}} \le t \le T_p - T_{\mathrm{ramp}}, \\[6pt]
   \sin^2\!\left(\dfrac{\pi(T_p - t)}{2 T_{\mathrm{ramp}}}\right), & T_p - T_{\mathrm{ramp}} < t \le T_p,
   \end{cases} \qquad E_z(t) = E_0 f_{\mathrm{trap}}(t)\cos(\omega t). \tag{68}
   $$
   $A_z(t)$ and $\mathcal{X}(t)$ are piecewise trigonometric and $C^2$-continuous at the real ramp junctions $k_n \in \{T_{\mathrm{ramp}}, T_p - T_{\mathrm{ramp}}\}$, with exact zero-DC net area $\int_0^{T_p} E_z(t)\,dt = 0$ for all integer $N_c \ge 2 N_{\mathrm{ramp}} \ge 2$. Piecewise analytic continuation of $\int_{t_j}^{t_r} A_z(t)\,dt$ across a ramp junction must route the complex contour through the **real** junction knot $k_n + 0i$ (where $A_z$ is $C^2$-matched, avoiding $O((z - k_n)^3)$ non-holomorphic jumps off the real axis). Orbits whose birth and return times remain inside the flat-top $[T_{\mathrm{ramp}}, T_p - T_{\mathrm{ramp}}]$ recover the CW caustic identically; in particular, for $N_c = 4, N_{\mathrm{ramp}} = 1$, the $2 T_0$ flat-top $[T_0, 3T_0]$ still accommodates the $\tau_1 \approx 1.70\,T_0$ $(1+3)$ $m = 4$ orbit at exact CW energy ($\Delta_{\mathrm{CW}} = 0$), whereas ramp depression occurs whenever the flat-top width $(N_c - 2 N_{\mathrm{ramp}})T_0 < \tau_1 \approx 1.70\,T_0$ or on ramp-straddling half-cycles.

3. **Zero-DC Gaussian pulse** (entire analytic function in $\mathbb{C}$, defined via the vector potential centered at $t_0 = T_p/2$ to guarantee $\int_{-\infty}^\infty E_z(t)\,dt = 0$ identically for all pulse widths $\sigma_p > 0$ and CEP $\varphi_{\mathrm{CEP}}$):
   $$
   A_z(t) = -A_0 \exp\!\left[-\frac{(t - t_0)^2}{2\sigma_p^2}\right]\sin\big(\omega(t - t_0) + \varphi_{\mathrm{CEP}}\big), \tag{69a}
   $$
   $$
   E_z(t) = -\dot{A}_z(t) = E_0 \exp\!\left[-\frac{(t - t_0)^2}{2\sigma_p^2}\right]\left[\cos\big(\omega(t - t_0) + \varphi_{\mathrm{CEP}}\big) - \frac{t - t_0}{\omega\sigma_p^2}\sin\big(\omega(t - t_0) + \varphi_{\mathrm{CEP}}\big)\right]. \tag{69b}
   $$
   Matching the intensity FWHM $\tau_{\mathrm{FWHM}}^{(I)} = 2\sqrt{\ln 2}\,\sigma_p$ to that of an $N_c$-cycle $\sin^2$ pulse ($\tau_{\mathrm{FWHM}}^{(I)} = \frac{2}{\pi}\arccos(2^{-1/4})\,N_c T_0 = 0.364057\,N_c T_0$) sets
   $$
   \sigma_p = \frac{\arccos(2^{-1/4})}{\pi\sqrt{\ln 2}}\,N_c T_0 = 0.218632\,N_c T_0. \tag{70}
   $$
   Because $A_z(t)$ is entire, the displacement integral $\mathcal{X}(t_r) - \mathcal{X}(t_j) = \int_{t_j}^{t_r} A_z(t)\,dt$ is path-independent in $\mathbb{C}$ and converges to machine precision ($<10^{-15}$) with 32–64 Gauss–Legendre points along the straight complex segment $t(s) = t_j + s(t_r - t_j)$ (or analytically via the complex error function). For every finite pulse, the physically observable caustic energy is the maximum over half-cycle crests $m$ weighted by the strictly time-origin-invariant tunneling exponent $\operatorname{Im}\Phi_c^{\mathrm{inv}} \equiv \operatorname{Im}[\operatorname{Re}(\Omega_c)\,t_r - S_{2\mathrm{e}}]$ (evaluated at the **real** emitted photon energy $\operatorname{Re}(\Omega_c)$ so that $\operatorname{Im}\Phi_c^{\mathrm{inv}}$ is invariant under $t \to t + t_{\mathrm{shift}}$, eliminating any spurious $+\operatorname{Im}(\Omega_c)\operatorname{Re}(t_r)$ origin-shift artifact; active half-cycles satisfy $\operatorname{Im}\Phi_c^{\mathrm{inv}} > 0$ and relative yield $\exp[-2(\operatorname{Im}\Phi_c^{\mathrm{inv}} - \min\operatorname{Im}\Phi_c^{\mathrm{inv}})] \ge 10^{-2}$).

### 5.3 Weak-Ellipticity ($\varepsilon \ll 1$) Two-Electron Caustic Shift (Supplemental Material Sec. S6)

Matching the constant-peak-intensity elliptical CW field convention of `legacy_code/p2_semiclassical_2e_ellip.py` (with $U_p = E_0^2/(4\omega^2)$ independent of ellipticity $\varepsilon$):

$$
E_x(t) = \frac{E_0}{\sqrt{1 + \varepsilon^2}}\cos(\omega t), \qquad E_y(t) = \frac{E_0\,\varepsilon}{\sqrt{1 + \varepsilon^2}}\sin(\omega t), \tag{71a}
$$

$$
A_x(t) = -\frac{A_0}{\sqrt{1 + \varepsilon^2}}\sin(\omega t), \qquad A_y(t) = +\frac{A_0\,\varepsilon}{\sqrt{1 + \varepsilon^2}}\cos(\omega t). \tag{71b}
$$

Eliminating both 2D canonical momentum components $\mathbf{p}_j = (p_{jx}, p_{jy})$ via $\int_{t_j}^{t_r}(\mathbf{p}_j + \mathbf{A}(t))\,dt = \mathbf{0}$ yields $k_{jx} = -(\cos\alpha_r - \cos\alpha_j)/\tau_j$ and $k_{jy} = -(\sin\alpha_r - \sin\alpha_j)/\tau_j$, with dimensionless longitudinal and transverse velocities

$$
u_{j,b} = k_{jx} - \sin\alpha_j, \qquad u_{j,r} = k_{jx} - \sin\alpha_r, \qquad w_{j,b} = k_{jy} + \cos\alpha_j, \qquad w_{j,r} = k_{jy} + \cos\alpha_r. \tag{72}
$$

The exact elliptical 2e saddle-point equations in $U_p$ units are

$$
\frac{2}{1 + \varepsilon^2}\left(u_{j,b}^2 + \varepsilon^2 w_{j,b}^2\right) + r_j = 0 \iff 2 u_{j,b}^2 + r_j + \varepsilon^2\left(2 w_{j,b}^2 + r_j\right) = 0 \qquad (j = 1, 2), \tag{73a}
$$

$$
\frac{\Omega}{U_p} = \frac{2}{1 + \varepsilon^2}\sum_{j=1}^2 \left(u_{j,r}^2 + \varepsilon^2 w_{j,r}^2\right) + r_1 + r_2. \tag{73b}
$$

Perturbing around the linear-polarization caustic ($\varepsilon = 0$) and applying the exact caustic envelope theorem ($d\Omega_{\mathrm{sp}}^{(0)}/d\alpha_r = 0$, canceling $\delta\alpha_r$) yields the **exact weak-ellipticity $O(\varepsilon^2)$ two-electron caustic shift**:

$$
\frac{\Omega_c^{(n_1+n_2)}(r_1, r_2; \varepsilon) - \Omega_c^{(n_1+n_2)}(r_1, r_2; 0)}{U_p} = \beta_\varepsilon^{(n_1+n_2)}(r_1, r_2)\,\varepsilon^2 + O(\varepsilon^4), \tag{74a}
$$

$$
\beta_\varepsilon^{(n_1+n_2)}(r_1, r_2) = \sum_{j=1}^2 \left[2\big(w_{j,r}^2 - u_{j,r}^2\big) + \frac{u_{j,r}}{\tau_j\cos\alpha_j - u_{j,b}}\big(2 w_{j,b}^2 + r_j\big)\right]_{\varepsilon=0}. \tag{74b}
$$

**Classical $r \to 0^+$ limit and physical interpretation:** At the 1e classical cutoff ($\cos\alpha_{r0} = (\sin\alpha_{r0} - \sin\alpha_{i0})/\tau_0$), the transverse return velocity vanishes identically ($w_{r0} = 0$) while $w_{b0} = \cos\alpha_{i0} - \cos\alpha_{r0}$, giving $\beta_\varepsilon^{\mathrm{SER}}(0^+) = -\kappa_1 + 2(F_{\mathrm{SER}}(0^+) - 1)(\cos\alpha_{i0} - \cos\alpha_{r0})^2 = -2.14476$ (smaller in magnitude than the naive $-\kappa_1 = -3.1731$ projection factor because compensating transverse birth velocity $v_{y0} \neq 0$ acts like an effective increase in $I_p$!). For He at $400\,\mathrm{nm}$, $I = 2.0\times 10^{15}\,\mathrm{W/cm}^2$ ($r_1 = 0.8229, r_2 = 1.8212$), Eq. (74b) gives $\operatorname{Re}\beta_\varepsilon^{(1+1)} = -4.2463$, $\operatorname{Re}\beta_\varepsilon^{(1+2)} = -3.8680$, and $\operatorname{Re}\beta_\varepsilon^{(1+3)} = -4.2246$: weak ellipticity produces a clean quadratic redshift of the DER caustic alongside the severe transverse-tunneling yield suppression $\propto \exp[-\sum_j \sqrt{2I_{pj}} v_{jy,b}^2/|\mathbf{E}(t_j)|]$.

---

## 6. Cross-Reference to Formal Lean 4 Proofs and Numerical Solver Interface

Every foundational algebraic and calculus identity underpinning Eqs. (10)–(12), (29)–(37), (42), (44)–(45), (52)–(53), and (67) is formally verified with zero `sorry` and zero axioms in `formal/CausticProofs.lean`:

| Theorem in `notes/theory.md` | Equation(s) | Formal Lean 4 Theorem in `formal/CausticProofs.lean` |
| :--- | :---: | :--- |
| 1e $3\times 3 \leftrightarrow 2\times 2$ Schur & singularity-free $\mathcal{C}_{1\mathrm{e}}$ | (8)–(12) | `det_H3x3_eq_tau_v_C1e`, `H3x3_singular_iff_J2x2_singular` |
| 2e $5\times 5 \leftrightarrow 3\times 3$ Schur factorization & $\mathcal{C}_{2\mathrm{e}}$ | (29)–(37) | `det_H5x5_eq_tau_det_S3x3`, `det_S3x3_eq_neg_vb_C2e`, `H5x5_singular_iff_J3x3_singular` |
| Exact symmetric $(1+1) = 2\times\mathrm{SER}$ reduction | (44)–(45) | `symmetric_1p1_S3x3_factorization`, `symmetric_1p1_caustic_reduction` |
| Exact marginal Lewenstein envelope identity $\partial\Omega_c/\partial I_{pj}$ | (16), (42) | `marginal_lewenstein_envelope_identity` |
| Exact dipole-phase $\alpha_I$ saddle-point cancellation & kinetic reduction | (52)–(53) | `envelope_theorem_5d_cancellation`, `alpha_I_kinetic_reduction`, `alpha_I_two_electron_formula` |
| Two-Airy desynchronization energy deficit & corank-1 symmetry mode | (61a)–(61b), Sec. 4.1 | `two_airy_desync_energy_identity`, `symmetric_1p1_corank1_eigenvector` |
| Zero-DC net area of integer-cycle $\sin^2$ pulses ($N_c \ge 2$) & $N_c=1$ sharpness | (67) | `sin2_pulse_zero_dc_area`, `sin2_pulse_one_cycle_dc_offset` |
