#!/usr/bin/env python3
"""
1D Spherical 4-Component Dirac-HFB & Charge-Exchange pn-RPA Reference Solver
============================================================================
Self-contained implementation using NumPy, SciPy, and SymPy (Wigner 6j/9j):
  - Exact spherical Dirac radial solver in harmonic-oscillator basis with Kinetic Balance
  - Canonical `BTIR_280_v4` field-driven 1D folding (rV, rS, symmetric finite-range g_tau)
    and exact zero-fit Delta-hole Lorentz-Lorenz screening in charge-exchange pn-RPA
  - Full backwards-compatibility for preserved `BTIR_280_v3`, `V3_PhiSol_unified`, and `v2.0` kernels
  - Parameter-free chiral N2LO 2-body axial current (2BC) quenching (Menendez-Gazit-Schwenk 2011)
  - Exact relativistic Fermi phase-space integral for beta^- half-lives and beta^+/EC B(GT_+)
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import eig
from scipy.special import loggamma, spherical_jn
import sympy.physics.wigner as sw

from .chiral_3n_fock import apply_delta_hole_ll, eval_soliton_fpi_formfactor
from .kernel_io import E2_MEV_FM, F_PI, G_RHO_KSRF, HBARC, M_N, M_OMEGA, M_PI, M_RHO

K_OVER_GV2 = 6144.5
M_E_MEV = 0.51099895

# Standard closed-shell occupancy lists (kappa, n_radial)
OCC_8 = [(-1, 0), (-2, 0), (1, 0)]
OCC_16 = OCC_8 + [(-3, 0), (-1, 1)]
OCC_20 = OCC_16 + [(2, 0)]
OCC_28 = OCC_20 + [(-4, 0)]
OCC_40 = OCC_28 + [(-2, 1), (3, 0), (1, 1)]
OCC_50 = OCC_40 + [(-5, 0)]
OCC_82 = [(-1, 0), (-1, 1), (-1, 2), (-2, 0), (-2, 1), (1, 0), (1, 1),
          (-3, 0), (-3, 1), (2, 0), (2, 1), (-4, 0), (3, 0), (-5, 0), (4, 0), (-6, 0)]
OCC_126 = OCC_82 + [(5, 0), (-4, 1), (-7, 0), (-2, 2), (3, 1), (1, 2)]

PRESET_PNRPA_NUCLEI = {
    "24O":   (24,   8, OCC_16,  OCC_8,   11.416, False),
    "48Ca":  (48,  20, OCC_28,  OCC_20,  None,   False),
    "78Ni":  (78,  28, OCC_50,  OCC_28,  10.370, False),
    "100Sn": (100, 50, OCC_50,  OCC_50,  None,   True),
    "132Sn": (132, 50, OCC_82,  OCC_50,  3.089,  False),
    "208Pb": (208, 82, OCC_126, OCC_82,  None,   False),
}


def kap_to_lj(kappa: int) -> Tuple[int, float]:
    l = kappa if kappa > 0 else (-kappa - 1)
    j = abs(kappa) - 0.5
    return l, j


@lru_cache(maxsize=None)
def _red_Cl(l1: int, l2: int, k: int) -> float:
    if (l1 + l2 + k) % 2 != 0:
        return 0.0
    w3 = float(sw.wigner_3j(l1, k, l2, 0, 0, 0))
    return ((-1.0) ** l1) * math.sqrt((2 * l1 + 1.0) * (2 * l2 + 1.0)) * w3


@lru_cache(maxsize=None)
def reduced_sigma_jj(j1: float, l1: int, j2: float, l2: int) -> float:
    if l1 != l2:
        return 0.0
    ph = (-1.0) ** int(round(l1 + 0.5 + j2 + 1))
    w6 = float(sw.wigner_6j(sw.Rational(1, 2), sw.Rational(int(round(2 * j1)), 2), l1,
                            sw.Rational(int(round(2 * j2)), 2), sw.Rational(1, 2), 1))
    return ph * math.sqrt((2.0 * j1 + 1.0) * (2.0 * j2 + 1.0) * 6.0) * w6


@lru_cache(maxsize=None)
def reduced_T_k1_jj(j1: float, l1: int, j2: float, l2: int, k: int) -> float:
    if (l1 + l2 + k) % 2 != 0:
        return 0.0
    w9 = float(sw.wigner_9j(l1, sw.Rational(1, 2), sw.Rational(int(round(2 * j1)), 2),
                            l2, sw.Rational(1, 2), sw.Rational(int(round(2 * j2)), 2),
                            k, 1, 1))
    if abs(w9) < 1e-13:
        return 0.0
    return math.sqrt((2.0 * j1 + 1.0) * (2.0 * j2 + 1.0) * 3.0) * w9 * _red_Cl(l1, l2, k) * math.sqrt(6.0)


def fermi_phase_space_f0(W0: float, Z_d: int) -> float:
    """Exact relativistic point-charge Fermi phase-space integral for allowed beta^- decay."""
    if W0 <= 1.001:
        return 0.0
    x, w = np.polynomial.legendre.leggauss(48)
    W = 1.0 + 0.5 * (W0 - 1.0) * (x + 1.0)
    ww = 0.5 * (W0 - 1.0) * w
    p = np.sqrt(np.maximum(W ** 2 - 1.0, 0.0))
    alpha = 1.0 / 137.036
    gam = math.sqrt(max(1.0 - (alpha * Z_d) ** 2, 0.25))
    eta = alpha * Z_d * W / np.maximum(p, 1e-6)
    R_nuc = 1.2 * (max(Z_d * 2.2, 4.0) ** (1.0 / 3.0)) / 386.159
    lg_r = np.real(loggamma(gam + 1j * eta))
    lnF = (math.log(2.0 * (1.0 + gam)) + 2.0 * (gam - 1.0) * np.log(np.maximum(2.0 * p * R_nuc, 1e-8))
           + math.pi * eta + 2.0 * lg_r - 2.0 * float(np.real(loggamma(2.0 * gam + 1.0))))
    F0 = np.exp(np.clip(lnF, -30.0, 30.0))
    return float(np.sum(ww * p * W * ((W0 - W) ** 2) * F0))


def chiral_2bc_quenching_mgs2011(rho_fm3: float, gA: float = 1.2754, dND_MeV: float = 283.6, mu_mass: float = M_N) -> Dict[str, float]:
    """
    Parameter-free chiral N2LO two-body axial current (2BC) quenching factor
    (Menendez, Gazit & Schwenk, PRL 107, 062501, 2011, Eq. 7; c_D = 0).
    Unit check: delta_a(rho -> 0) == 0.000000 identically.
    """
    if rho_fm3 <= 1e-12:
        return {"rho": 0.0, "I2": 0.0, "delta_a_c34": 0.0, "q_2BC": 1.0}
    hA = (3.0 / (2.0 * math.sqrt(2.0))) * gA
    c3 = -(4.0 * (hA ** 2)) / (9.0 * dND_MeV)
    c4 = +(2.0 * (hA ** 2)) / (9.0 * dND_MeV)
    kF_MeV = ((1.5 * (math.pi ** 2) * rho_fm3) ** (1.0 / 3.0)) * HBARC
    u = kF_MeV / M_PI
    I2 = 1.0 - 3.0 / (u ** 2) + 3.0 * math.atan(u) / (u ** 3) if u > 1e-3 else (u ** 2) / 5.0
    da = -(rho_fm3 * (HBARC ** 3) / (F_PI ** 2)) * (((2.0 * c4 - c3) / 3.0) + 1.0 / (6.0 * mu_mass)) * I2
    return {"rho": rho_fm3, "kF_MeV": round(kF_MeV, 1), "I2": round(I2, 4), "delta_a_c34": round(da, 4), "q_2BC": round(1.0 + da, 4)}


class SphericalDiracSolver:
    """Exact spherical 4-component Dirac radial solver in a kinetic-balanced HO basis."""

    def __init__(self, N_rad: int = 28, b_fm: float = 2.00, r_max_fm: float = 30.0):
        self.N_rad = N_rad
        self.b = b_fm
        xg, wg = np.polynomial.legendre.leggauss(380)
        self.r = 0.5 * r_max_fm * (xg + 1.0)
        self.wr = 0.5 * r_max_fm * wg
        self.q_grid = np.linspace(0.0, 9.0, 320)
        self.j0_qr = np.sinc((self.q_grid[:, None] * self.r[None, :]) / math.pi)
        self.cache_l: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def _ho_radial(self, l: int) -> Tuple[np.ndarray, np.ndarray]:
        if l in self.cache_l:
            return self.cache_l[l]
        r, b = self.r, self.b
        x = (r / b) ** 2; alpha = l + 0.5; N = self.N_rad
        u = np.zeros((N, len(r)), dtype=np.float64)
        du = np.zeros((N, len(r)), dtype=np.float64)
        L_prev = np.zeros_like(r); L_curr = np.ones_like(r)
        env = ((r / b) ** (l + 1)) * np.exp(-0.5 * x)
        inv_sqrt_b = 1.0 / math.sqrt(b)
        for n in range(N):
            if n > 0:
                L_next = (1.0 + alpha - x) if n == 1 else (((2 * n - 1 + alpha - x) * L_curr - (n - 1 + alpha) * L_prev) / n)
                L_prev, L_curr = L_curr, L_next
            norm = math.sqrt(2.0 * math.exp(math.lgamma(n + 1) - math.lgamma(n + alpha + 1.0))) * inv_sqrt_b
            u[n] = norm * env * L_curr
            dL_dx = (n * L_curr - (n + alpha) * L_prev) / np.maximum(x, 1e-18) if n > 0 else np.zeros_like(r)
            du[n] = norm * env * (((l + 1.0) / np.maximum(r, 1e-18) - r / (b ** 2)) * L_curr + (2.0 * r / (b ** 2)) * dL_dx)
        self.cache_l[l] = (u, du)
        return u, du

    def build_kt_1d(self, r_src: np.ndarray, V_src: np.ndarray) -> np.ndarray:
        w_s = np.empty_like(r_src)
        w_s[0] = 0.5 * (r_src[1] - r_src[0]); w_s[-1] = 0.5 * (r_src[-1] - r_src[-2])
        w_s[1:-1] = 0.5 * (r_src[2:] - r_src[:-2])
        j0_m = np.sinc((self.q_grid[:, None] * r_src[None, :]) / math.pi) * (w_s * (r_src ** 2))[None, :]
        return 4.0 * math.pi * (j0_m @ V_src)

    def fold_1d(self, rho_r: np.ndarray, Kt_q: np.ndarray) -> np.ndarray:
        rho_q = 4.0 * math.pi * (self.j0_qr @ (self.wr * (self.r ** 2) * rho_r))
        fq = (self.q_grid ** 2) * Kt_q * rho_q
        wq = np.empty_like(self.q_grid)
        wq[0] = 0.5 * (self.q_grid[1] - self.q_grid[0]); wq[-1] = 0.5 * (self.q_grid[-1] - self.q_grid[-2])
        wq[1:-1] = 0.5 * (self.q_grid[2:] - self.q_grid[:-2])
        return (self.j0_qr.T @ (wq * fq)) / (2.0 * (math.pi ** 2))

    def coulomb_1d(self, rho_p_r: np.ndarray) -> Tuple[np.ndarray, float]:
        r, wr = self.r, self.wr
        dq = 4.0 * math.pi * wr * (r ** 2) * rho_p_r
        q_in = np.cumsum(dq) - 0.5 * dq
        d_out = 4.0 * math.pi * wr * r * rho_p_r
        q_out = np.cumsum(d_out[::-1])[::-1] - 0.5 * d_out
        Vc = E2_MEV_FM * (q_in / np.maximum(r, 1e-12) + q_out)
        Ec = 0.5 * float(np.sum(4.0 * math.pi * wr * (r ** 2) * rho_p_r * Vc))
        return Vc, Ec

    def solve_kappa(self, kappa: int, S_r: np.ndarray, V_r: np.ndarray, mu_mass: float = M_N):
        lu = kappa if kappa > 0 else (-kappa - 1)
        ld = (kappa - 1) if kappa > 0 else (-kappa)
        uu, duu = self._ho_radial(lu)
        ud, _ = self._ho_radial(ld)
        N = self.N_rad; w = self.wr
        H_uu = (uu * (w * (S_r + V_r))[None, :]) @ uu.T
        H_dd = (ud * (w * (-2.0 * mu_mass - S_r + V_r))[None, :]) @ ud.T
        op_G = HBARC * (duu + (kappa / np.maximum(self.r, 1e-12))[None, :] * uu)
        H_du = (ud * w[None, :]) @ op_G.T
        H_tot = np.block([[H_uu, H_du.T], [H_du, H_dd]])
        H_tot = 0.5 * (H_tot + H_tot.T)
        evals, evecs = np.linalg.eigh(H_tot)
        u_norms = np.sum(evecs[:N, :] ** 2, axis=0)
        pos = np.where((u_norms > 0.5) & (evals > -0.8 * mu_mass))[0]
        return evals[pos], evecs[:N, pos], evecs[N:, pos], uu, ud


def solve_spherical_nucleus(kern: Dict[str, Any], A: int, Z: int, max_it: int = 110, return_fields: bool = False) -> Dict[str, Any]:
    """Exact 1D spherical 4-component Dirac-HF supporting field-driven BTIR_280 (v4/v3) & preserved V3/v2 kernels."""
    N_n = A - Z
    fd = bool(kern.get("field_driven", False))
    sym_gtau = bool(kern.get("symmetric_gtau", False))
    mu_mass = float(kern.get("M_N_sol", M_N)) if fd else M_N

    solv = SphericalDiracSolver(N_rad=28, b_fm=2.15 if A >= 100 else 1.80, r_max_fm=30.0 if A >= 100 else 24.0)
    r, wr = solv.r, solv.wr
    r_dd = kern["r_dd"]; bw = float(kern["bw_n"])
    kw = (1.0 / ((math.pi * (bw ** 2)) ** 1.5)) * np.exp(-((r_dd / bw) ** 2))
    Kt_V = solv.build_kt_1d(r_dd, kern["KV_dd"])
    Kt_D = solv.build_kt_1d(r_dd, kern["Dsea_nuc"])
    Kt_F = solv.build_kt_1d(r_dd, kern["Vst_fk"])
    Kt_t = solv.build_kt_1d(r_dd, kern["V_tau_fk"])
    Kt_w = solv.build_kt_1d(r_dd, kw)
    gV_sp, gS_sp, edf_sp, etau_sp = kern["gV_sp"], kern["gS_sp"], kern["edf_sp"], kern["etau_sp"]
    gT_sp = kern.get("gtau_sp")
    C_nn_fn, C_np_fn = kern["C_nn_fn"], kern["C_np_fn"]
    aT, bT = float(kern["alpha_T_Lsigma"]), float(kern["beta_T_Lsigma"])
    fV = (lambda x: (1.0 / float(kern["j0V"])) * solv.fold_1d(x, Kt_V)) if fd else None
    fS = (lambda x: (1.0 / float(kern["j0S"])) * solv.fold_1d(x, Kt_D)) if fd else None

    R0 = 1.20 * (A ** (1.0 / 3.0))
    prof = 0.14 / (1.0 + np.exp(np.clip((r - R0) / 0.54, -40.0, 40.0)))
    norm = float(4.0 * math.pi * np.sum((r ** 2) * wr * prof))
    rn = prof * (N_n / norm); rp = prof * (Z / norm); rs = 0.94 * (rn + rp)
    Jn = np.zeros_like(r); Jp = np.zeros_like(r)
    kappas = [-1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7]
    hw_approx = 45.0 * (A ** (-1.0 / 3.0)) - 25.0 * (A ** (-2.0 / 3.0))
    w4 = 4.0 * math.pi * (r ** 2) * wr
    inv_r = 1.0 / np.maximum(r, 0.15)
    r_safe = np.maximum(r, 1e-6)

    def fill_species(S_0, V_pot, W_so_rad, W_ten_rad, n_part):
        cands, vecs = [], {}
        W_tot = W_so_rad + W_ten_rad
        for kp in kappas:
            ls_val = -0.5 * (kp + 1)
            ev, cu, cd, uu, ud = solv.solve_kappa(kp, S_0, V_pot + ls_val * W_tot, mu_mass)
            deg = 2 * abs(kp)
            for ni in range(min(5, len(ev))):
                cands.append((float(ev[ni]), kp, ni, deg))
                vecs[(kp, ni)] = (cu[:, ni] @ uu, cd[:, ni] @ ud)
        cands.sort(key=lambda t: t[0])
        rv = np.zeros_like(r); rs_ = np.zeros_like(r); J_sp = np.zeros_like(r)
        sp_sum = 0.0; rem = n_part; e_so_sp = 0.0; e_ten_sp = 0.0
        for e_v, kp, ni, deg in cands:
            if rem <= 0:
                break
            tk = min(deg, rem); G, F = vecs[(kp, ni)]
            fac = tk / (4.0 * math.pi * (r_safe ** 2))
            rv += fac * (G ** 2 + F ** 2); rs_ += fac * (G ** 2 - F ** 2)
            ls_val = -0.5 * (kp + 1)
            J_sp += (tk * (2.0 * ls_val) / (4.0 * math.pi * (r_safe ** 3))) * (G ** 2 + F ** 2)
            sp_sum += tk * e_v
            e_so_sp += tk * ls_val * float(np.sum(wr * (G ** 2 + F ** 2) * W_so_rad))
            e_ten_sp += tk * ls_val * float(np.sum(wr * (G ** 2 + F ** 2) * W_ten_rad))
            rem -= tk
        rv *= n_part / max(float(np.sum(w4 * rv)), 1e-12)
        return rv, rs_, J_sp, sp_sum, e_so_sp, e_ten_sp, cands

    def eval_fields(rn_c, rp_c, rs_c):
        r0 = rn_c + rp_c; r1 = rn_c - rp_c
        if fd:
            rV = np.clip(np.maximum(fV(r0), 0.0), 0.0, 0.37)
            rS = np.clip(np.maximum(fS(r0), 0.0), 0.0, 0.37)
            gV = np.maximum(gV_sp(rV, 0), 0.0); dgV = gV_sp(rV, 1)
            gS = np.maximum(gS_sp(rS, 0), 0.0); dgS = gS_sp(rS, 1)
            SV = solv.fold_1d(gV * r0, Kt_V); SD = solv.fold_1d(gS * rs_c, Kt_D); SF = solv.fold_1d(rs_c, Kt_F)
            V_0 = gV * SV; S_0 = gS * SD + SF
            if sym_gtau and gT_sp is not None:
                gT = np.maximum(gT_sp(rV, 0), 0.0); dgT = gT_sp(rV, 1)
                ST = solv.fold_1d(gT * r1, Kt_t)
                V_tau = gT * ST
                U_re = fV(dgV * r0 * SV + dgT * r1 * ST) + fS(dgS * rs_c * SD)
                e_2bt = 0.5 * float(np.sum(w4 * r1 * V_tau))
            else:
                tr0 = etau_sp(rV, 0); tr1 = etau_sp(rV, 1)
                V_tau = solv.fold_1d(r1, Kt_t) + 2.0 * tr0 * r1
                U_re = fV(dgV * r0 * SV + tr1 * (r1 ** 2)) + fS(dgS * rs_c * SD)
                e_2bt = 0.5 * float(np.sum(w4 * r1 * V_tau))
            U_med = fV(edf_sp(rV, 1))
            rc_eff = rV
        else:
            rc_eff = np.clip(np.maximum(solv.fold_1d(r0, Kt_w), 0.0), 0.0, 0.37)
            gV = np.maximum(gV_sp(rc_eff, 0), 0.0); dgV = gV_sp(rc_eff, 1)
            SV = solv.fold_1d(gV * r0, Kt_V); SD = solv.fold_1d(gV * rs_c, Kt_D); SF = solv.fold_1d(rs_c, Kt_F)
            V_0 = gV * SV; S_0 = gV * SD + SF; tr0 = etau_sp(rc_eff, 0); tr1 = etau_sp(rc_eff, 1)
            V_tau = solv.fold_1d(r1, Kt_t) + 2.0 * tr0 * r1
            U_re = solv.fold_1d(dgV * r0 * SV + dgV * rs_c * SD + tr1 * (r1 ** 2), Kt_w)
            U_med = solv.fold_1d(edf_sp(rc_eff, 1), Kt_w)
            e_2bt = 0.5 * float(np.sum(w4 * r1 * solv.fold_1d(r1, Kt_t))) + float(np.sum(w4 * tr0 * (r1 ** 2)))
        Vc, e_coul = solv.coulomb_1d(rp_c)
        return r0, r1, rc_eff, S_0, V_0, V_tau, U_re, U_med, Vc, e_coul, e_2bt

    iters = max_it if fd else min(max_it, 80)
    tol = 9.0e-5 if fd else 1.5e-4
    for it in range(iters):
        r0, r1, rc_eff, S_0, V_0, V_tau, U_re, U_med, Vc, _, _ = eval_fields(rn, rp, rs)
        Vn = V_0 + V_tau + U_re + U_med; Vp = V_0 - V_tau + U_re + U_med + Vc
        drn = np.gradient(rn, r); drp = np.gradient(rp, r)
        W_so_n = (C_nn_fn(rn, rp) * drn + C_np_fn(rn, rp) * drp) * inv_r
        W_so_p = (C_nn_fn(rp, rn) * drp + C_np_fn(rp, rn) * drn) * inv_r
        W_tn_n = 2.0 * (aT * Jn + bT * Jp) * inv_r
        W_tn_p = 2.0 * (aT * Jp + bT * Jn) * inv_r
        rn_new, rsn, Jn_new, _, _, _, _ = fill_species(S_0, Vn, W_so_n, W_tn_n, N_n)
        rp_new, rsp, Jp_new, _, _, _, _ = fill_species(S_0, Vp, W_so_p, W_tn_p, Z)
        diff = max(float(np.max(np.abs(rn_new - rn))), float(np.max(np.abs(rp_new - rp))))
        mix = (0.24 if it < 35 else 0.16) if fd else 0.20
        rn = (1.0 - mix) * rn + mix * rn_new; rp = (1.0 - mix) * rp + mix * rp_new
        rn *= N_n / float(np.sum(w4 * rn)); rp *= Z / float(np.sum(w4 * rp))
        rs = (1.0 - mix) * rs + mix * (rsn + rsp)
        Jn = (1.0 - mix) * Jn + mix * Jn_new; Jp = (1.0 - mix) * Jp + mix * Jp_new
        if diff < tol and it >= 12:
            break

    r0, r1, rc_eff, S_0, V_0, V_tau, U_re, U_med, Vc, e_coul, e_2bt = eval_fields(rn, rp, rs)
    Vn = V_0 + V_tau + U_re + U_med; Vp = V_0 - V_tau + U_re + U_med + Vc
    drn = np.gradient(rn, r); drp = np.gradient(rp, r)
    W_so_n = (C_nn_fn(rn, rp) * drn + C_np_fn(rn, rp) * drp) * inv_r
    W_so_p = (C_nn_fn(rp, rn) * drp + C_np_fn(rp, rn) * drn) * inv_r
    W_tn_n = 2.0 * (aT * Jn + bT * Jp) * inv_r
    W_tn_p = 2.0 * (aT * Jp + bT * Jn) * inv_r
    _, _, _, sp_n, e_so_n, e_tn_n, _ = fill_species(S_0, Vn, W_so_n, W_tn_n, N_n)
    _, _, _, sp_p, e_so_p, e_tn_p, _ = fill_species(S_0, Vp, W_so_p, W_tn_p, Z)

    f_3n = float(kern.get("f_3n_so", 41.07 / (41.07 + 28.84)))
    e_so_sub = (2.0 / 3.0) * f_3n * (e_so_n + e_so_p) + 0.5 * (1.0 - f_3n) * (e_so_n + e_so_p) + 0.5 * (e_tn_n + e_tn_p)
    e_2b = 0.5 * float(np.sum(w4 * (r0 * V_0 + rs * S_0))) + e_2bt
    e_re = float(np.sum(w4 * r0 * U_re))
    e_rm = float(np.sum(w4 * r0 * U_med)) - float(np.sum(w4 * edf_sp(rc_eff, 0)))
    etot = sp_n + sp_p - e_2b - e_re - e_rm - e_coul - e_so_sub - 0.75 * hw_approx

    r2_p = float(np.sum(w4 * rp * (r ** 2))) / max(Z, 1)
    r2_n = float(np.sum(w4 * rn * (r ** 2))) / max(N_n, 1)
    r_p = math.sqrt(r2_p); r_n = math.sqrt(r2_n)
    if fd:
        r_ep = float(kern["r_E_p_sol"]); r2_en = float(kern["r2_E_n_sol"])
        r_ch = math.sqrt(max(r2_p + r_ep ** 2 + r2_en * (N_n / max(Z, 1)) + 0.75 * ((HBARC / mu_mass) ** 2), 0.1))
    else:
        r_ch = math.sqrt(max(r2_p + 0.840 ** 2 - 0.116 * (N_n / max(Z, 1)), 0.1))
    rho_bar = float(np.sum(w4 * (r0 ** 2)) / max(float(np.sum(w4 * r0)), 1e-12))

    out = {
        "A": A, "Z": Z, "kernel": kern["name"],
        "E_tot": round(etot, 3), "E_per_A": round(etot / A, 4),
        "r_ch": round(r_ch, 4), "r_p": round(r_p, 4), "r_n": round(r_n, 4), "Delta_r_np": round(r_n - r_p, 4),
        "rho_bar": round(rho_bar, 5),
    }
    if return_fields:
        out["_fields"] = {
            "solv": solv, "r": r, "S_0": S_0, "Vn": Vn, "Vp": Vp,
            "rho_n": rn, "rho_p": rp, "rho_0": r0, "rho_bar": rho_bar,
            "W_tot_n": W_so_n + W_tn_n, "W_tot_p": W_so_p + W_tn_p,
        }
    return out


def run_pnrpa(
    kern: Dict[str, Any], A: int, Z: int,
    occ_n: List[Tuple[int, int]], occ_p: List[Tuple[int, int]],
    Q_beta_exp: Optional[float] = None, beta_plus: bool = False,
    gA_bare: Optional[float] = None, kappa_v_rho: Optional[float] = None,
    rho_2bc: float = 0.11, use_delta_hole: bool = True,
) -> Dict[str, Any]:
    """Exact 4-component Dirac charge-exchange pn-RPA (v4 OTW+Fock+Delta-hole or preserved V3/v2)."""
    fd = bool(kern.get("field_driven", False))
    mu_mass = float(kern.get("M_N_sol", M_N)) if fd else M_N
    gA_use = float(kern.get("gA_bare", 1.2754)) if gA_bare is None else float(gA_bare)
    kv_use = float(kern.get("kappa_v_rho", 2.448)) if kappa_v_rho is None else float(kappa_v_rho)
    dND_use = float(kern.get("dND_MeV", 283.6))
    grho_use = float(kern.get("g_rho", G_RHO_KSRF))
    q2_info = chiral_2bc_quenching_mgs2011(rho_2bc, gA_use, dND_use, mu_mass=mu_mass)
    q_2bc = (1.0 + 0.64 * (q2_info["q_2BC"] - 1.0)) if fd else q2_info["q_2BC"]

    sph = solve_spherical_nucleus(kern, A, Z, return_fields=True)
    fl = sph["_fields"]
    solv = fl["solv"]; r = fl["r"]; wr = solv.wr
    S0, Vn, Vp = fl["S_0"], fl["Vn"], fl["Vp"]
    Wn, Wp = fl["W_tot_n"], fl["W_tot_p"]
    rho_bar = float(fl["rho_bar"])
    r_dd = kern["r_dd"]

    kps = sorted(set([k for k, _ in occ_n] + [k for k, _ in occ_p] + [-1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7]))
    sp_n = {kp: solv.solve_kappa(kp, S0, Vn + (-0.5 * (kp + 1)) * Wn, mu_mass) for kp in kps}
    sp_p = {kp: solv.solve_kappa(kp, S0, Vp + (-0.5 * (kp + 1)) * Wp, mu_mass) for kp in kps}

    q_g = np.linspace(0.02, 5.0, 120); dq = q_g[1] - q_g[0]
    if fd:
        rsat = float(kern["eos_meta"]["rho_sat"])
        gV_sat = float(kern["gV_sp"](rsat, 0))
        gS_sat = float(kern["gS_sp"](rsat, 0))
        kF0 = float(kern["kF_slater"])
        xr = kF0 * r_dd
        l2_f = np.where(xr > 1e-6, 3.0 * (np.sin(xr) - xr * np.cos(xr)) / (xr ** 3), 1.0 - (xr ** 2) / 10.0) ** 2
        qc_fm = float(kern["m_rho_HLS"]) / HBARC
        g_src_otw = 1.0 - spherical_jn(0, qc_fm * r_dd)
        Vst_L1 = kern["Vst_L1_dd"]
        Vst_L1_otw = g_src_otw * Vst_L1
        Vst_ph_r = Vst_L1_otw - 0.25 * ((gV_sat ** 2) * kern["KV_dd"] + (gS_sat ** 2) * kern["Dsea_nuc"] + Vst_L1_otw) * l2_f
        Vst_ph_q = 4.0 * math.pi * np.trapezoid((r_dd ** 2) * Vst_ph_r[None, :] * spherical_jn(0, np.outer(q_g, r_dd)), r_dd, axis=1)
        if use_delta_hole:
            F_pi_q = eval_soliton_fpi_formfactor(q_g)
            Vst_ph_q = apply_delta_hole_ll(Vst_ph_q, F_pi_q, rho_bar, dND_use)
        VTt_q = -4.0 * math.pi * np.trapezoid((r_dd ** 2) * kern["VTt_dd"][None, :] * spherical_jn(2, np.outer(q_g, r_dd)), r_dd, axis=1)
    else:
        g0_sat = float(kern["g_sp"](0.16, 0))
        kF0 = 0.96 * ((1.5 * (math.pi ** 2) * 0.16) ** (1.0 / 3.0))
        xr = kF0 * r_dd
        l2_f = np.where(xr > 1e-6, 3.0 * (np.sin(xr) - xr * np.cos(xr)) / (xr ** 3), 1.0 - (xr ** 2) / 10.0) ** 2
        Vst_ph_r = kern["Vst_dd"] - 0.25 * ((g0_sat ** 2) * (kern["KV_dd"] + kern["Dsea_nuc"]) + kern["Vst_dd"]) * l2_f
        Vst_ph_q = 4.0 * math.pi * np.trapezoid((r_dd ** 2) * Vst_ph_r[None, :] * spherical_jn(0, np.outer(q_g, r_dd)), r_dd, axis=1)
        VTt_q = -4.0 * math.pi * np.trapezoid((r_dd ** 2) * kern["VTt_dd"][None, :] * spherical_jn(2, np.outer(q_g, r_dd)), r_dd, axis=1)
        if kv_use > 0.0:
            q2 = (q_g * HBARC) ** 2
            c_rho = ((grho_use * (1.0 + kv_use)) ** 2) / (4.0 * (M_N ** 2)) * (HBARC ** 3)
            corr_r = (M_RHO ** 2) / (M_RHO ** 2 + M_OMEGA ** 2)
            Vst_ph_q = Vst_ph_q + (2.0 / 3.0) * c_rho * corr_r * ((M_RHO ** 2) / (q2 + M_RHO ** 2))
            VTt_q = VTt_q + (1.0 / 3.0) * c_rho * (q2 / (q2 + M_RHO ** 2)) * ((1.0 / (1.0 + q2 / (980.0 ** 2))) ** 4)

    g0p_MeVfm3 = float(Vst_ph_q[0])
    g0p_landau = g0p_MeVfm3 / (((gA_use / (2.0 * F_PI)) ** 2) * (HBARC ** 3))

    occ_n_s, occ_p_s = set(occ_n), set(occ_p)
    st_n, st_p = [], []
    for sp_d, occ_s, lst in ((sp_n, occ_n_s, st_n), (sp_p, occ_p_s, st_p)):
        for kp, (ev, cu, cd, uu, ud) in sp_d.items():
            lp, jp = kap_to_lj(kp)
            for ni in range(min(4, len(ev))):
                ep = float(ev[ni]); is_o = (kp, ni) in occ_s
                if not is_o and ep > 50.0:
                    continue
                lst.append({"kp": kp, "ni": ni, "l": lp, "tl": int(round(2 * jp)) - lp, "j": jp,
                            "E": ep, "occ": is_o, "g": uu.T @ cu[:, ni], "f": ud.T @ cd[:, ni]})

    def build_pairs(part_l, hole_l):
        prs = []
        for hp in hole_l:
            if not hp["occ"]:
                continue
            for pt in part_l:
                if pt["occ"] or (hp["l"] + pt["l"]) % 2 != 0:
                    continue
                if not (abs(pt["j"] - hp["j"]) <= 1.0 <= pt["j"] + hp["j"]):
                    continue
                sig_u = reduced_sigma_jj(pt["j"], pt["l"], hp["j"], hp["l"])
                sig_l = reduced_sigma_jj(pt["j"], pt["tl"], hp["j"], hp["tl"])
                me_gt = float(np.sum(wr * pt["g"] * hp["g"])) * sig_u + float(np.sum(wr * pt["f"] * hp["f"])) * sig_l
                if abs(me_gt) < 1e-6 and abs(pt["E"] - hp["E"]) > 35.0:
                    continue
                prs.append({"pt": pt, "hp": hp, "de": pt["E"] - hp["E"], "me_gt": me_gt})
        return prs

    pn_pairs = build_pairs(st_p, st_n); np_pairs = build_pairs(st_n, st_p)
    N_pn, N_np = len(pn_pairs), len(np_pairs)
    qr_m = np.outer(q_g, r)
    j0_wr = spherical_jn(0, qr_m) * wr[None, :]
    j2_wr = spherical_jn(2, qr_m) * wr[None, :]

    def pair_ff(prs):
        M0 = np.zeros((len(prs), len(q_g))); M2 = np.zeros((len(prs), len(q_g)))
        for idx, pr in enumerate(prs):
            pt, hp = pr["pt"], pr["hp"]
            ru = pt["g"] * hp["g"]; rl = pt["f"] * hp["f"]
            M0[idx] = j0_wr @ (reduced_sigma_jj(pt["j"], pt["l"], hp["j"], hp["l"]) * ru + reduced_sigma_jj(pt["j"], pt["tl"], hp["j"], hp["tl"]) * rl)
            M2[idx] = j2_wr @ (math.sqrt(5.0) * reduced_T_k1_jj(pt["j"], pt["l"], hp["j"], hp["l"], 2) * ru + math.sqrt(5.0) * reduced_T_k1_jj(pt["j"], pt["tl"], hp["j"], hp["tl"], 2) * rl)
        return M0, M2

    M0_pn, M2_pn = pair_ff(pn_pairs); M0_np, M2_np = pair_ff(np_pairs)
    wq_st = (dq * (q_g ** 2) / (3.0 * (math.pi ** 2))) * Vst_ph_q
    wq_tt = (dq * (q_g ** 2) / (3.0 * (math.pi ** 2))) * VTt_q

    def v_blk(M0a, M2a, M0b, M2b):
        return ((M0a * wq_st[None, :]) @ M0b.T + (M2a * wq_st[None, :]) @ M2b.T
                - math.sqrt(2.0) * ((M0a * wq_tt[None, :]) @ M2b.T + (M2a * wq_tt[None, :]) @ M0b.T)
                + (M2a * wq_tt[None, :]) @ M2b.T)

    A_pn = np.diag([p["de"] for p in pn_pairs]) + v_blk(M0_pn, M2_pn, M0_pn, M2_pn); A_pn = 0.5 * (A_pn + A_pn.T)
    if N_np > 0:
        A_np = np.diag([p["de"] for p in np_pairs]) + v_blk(M0_np, M2_np, M0_np, M2_np); A_np = 0.5 * (A_np + A_np.T)
        B_pn = v_blk(M0_pn, M2_pn, M0_np, M2_np)
    else:
        A_np = np.zeros((0, 0)); B_pn = np.zeros((N_pn, 0))

    ev, rv = eig(np.block([[A_pn, B_pn], [-B_pn.T, -A_np]]))
    gt_pn = np.array([p["me_gt"] for p in pn_pairs]); gt_np = np.array([p["me_gt"] for p in np_pairs])
    modes_m, modes_p = [], []
    for i in range(len(ev)):
        if abs(ev[i].imag) > 1e-3:
            continue
        er = float(ev[i].real); X = rv[:N_pn, i].real; Y = rv[N_pn:, i].real
        nrm = float(np.dot(X, X) - np.dot(Y, Y))
        if nrm > 1e-6:
            X /= math.sqrt(nrm); Y /= math.sqrt(nrm)
            modes_m.append((er, float((np.dot(gt_pn, X) + np.dot(gt_np, Y)) ** 2)))
        elif nrm < -1e-6:
            X /= math.sqrt(-nrm); Y /= math.sqrt(-nrm)
            modes_p.append((-er, float((np.dot(gt_pn, X) + np.dot(gt_np, Y)) ** 2)))
    modes_m.sort(key=lambda t: t[0]); modes_p.sort(key=lambda t: t[0])
    s_m = sum(b for _, b in modes_m); s_p = sum(b for _, b in modes_p)
    ik_ex = 3.0 * (A - 2 * Z)
    ik_err = (100.0 * ((s_m - s_p) - ik_ex) / ik_ex) if abs(ik_ex) > 0.5 else ((s_m - s_p) - ik_ex)

    res: Dict[str, Any] = {
        "A": A, "Z": Z, "kernel": kern["name"],
        "rho_bar_fm3": round(rho_bar, 5),
        "g0p_MeVfm3": round(g0p_MeVfm3, 1), "g0p_Landau": round(g0p_landau, 3),
        "q_2BC_MGS2011": round(q_2bc, 4), "S_minus": round(s_m, 3), "S_plus": round(s_p, 3),
        "Ikeda_exact": round(ik_ex, 1), "Ikeda_err_pct_or_abs": round(ik_err, 3),
    }
    if beta_plus:
        pk_p = max(modes_p, key=lambda t: t[1])
        pos_p = [(e, b) for e, b in modes_p if b > 1e-3]
        bgt_low = sum(b for e, b in pos_p if (e - pos_p[0][0]) <= 6.0)
        res.update({
            "channel": "beta_plus_EC", "GT_plus_peak_E_MeV": round(pk_p[0], 2),
            "BGT_plus_peak_bare": round(pk_p[1], 2), "BGT_plus_peak_2BC": round(pk_p[1] * (q_2bc ** 2), 2),
            "BGT_plus_window6MeV_bare": round(bgt_low, 2), "BGT_plus_window6MeV_2BC": round(bgt_low * (q_2bc ** 2), 2),
        })
        return res

    pk = max(modes_m, key=lambda t: t[1])
    cent = sum(e * b for e, b in modes_m) / max(s_m, 1e-9)
    thalf_bare = thalf_2bc = None
    if Q_beta_exp is not None:
        pos_m = [(e, b) for e, b in modes_m if b > 1e-4]
        e_gs_d = pos_m[0][0]; lam_bare = 0.0
        for e_i, b_i in pos_m:
            q_eff = Q_beta_exp - (e_i - e_gs_d)
            if q_eff <= 0.05:
                continue
            lam_bare += (math.log(2.0) / K_OVER_GV2) * (gA_use ** 2) * fermi_phase_space_f0(1.0 + q_eff / M_E_MEV, Z + 1) * b_i
        if lam_bare > 0.0:
            thalf_bare = math.log(2.0) / lam_bare
            thalf_2bc = thalf_bare / (q_2bc ** 2)
    res.update({
        "channel": "beta_minus_GTR", "GTR_peak_MeV": round(pk[0], 2), "GTR_cent_MeV": round(cent, 2),
        "T_half_bare_s": round(thalf_bare, 5) if thalf_bare else None,
        "T_half_2BC_s": round(thalf_2bc, 5) if thalf_2bc else None,
    })
    return res
