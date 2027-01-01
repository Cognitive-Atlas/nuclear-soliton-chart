#!/usr/bin/env python3
"""
Exact 2D Axial Deformed 4-Component Dirac-HFB Reference Solver (Zero Nuclear Fits)
==================================================================================
Self-contained implementation using only NumPy & SciPy:
  - Kinetic-balanced 4-component Dirac harmonic-oscillator basis in (Omega, pi) blocks
  - Exact 2D axial finite-range multipole convolution (lambda = 0, 2, 4, 6) via Hankel-Bessel
  - Canonical `BTIR_280_v4` field-driven symmetric finite-range (g_V, g_S, g_tau) closure:
      * Exact isospin-resolved nonlocal chiral 3N_{2pi} Fock (B_{3N}^q tau_q, asymmetric SO, tensor)
      * Bouyssy spatial-vector sigma-Fock SO (embedded in locked kernel tables)
      * Self-consistent Nambu-Gor'kov / Eliashberg surface-phonon pairing (6-core RPA law)
      * Exact 2-body center-of-mass subtraction <T_CM> and 4-component Inglis-Belyaev I_IB / E_rot^{IB}
  - Full backwards-compatibility for preserved `BTIR_280_v3`, `V3_PhiSol_unified`, and `v2.0` kernels
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import eval_genlaguerre, eval_legendre, lpmv, spherical_jn

from .chiral_3n_fock import (
    Chiral3N2DFields,
    GMB_FAC,
    eval_eliash_params,
    load_v4_eliashberg_law,
    solve_eliashberg_kramers,
)
from .kernel_io import E2_MEV_FM, HBARC, M_N

LAMS = (0, 2, 4, 6)
F_SO_3N = 41.07 / (41.07 + 28.84)
F_SO_RT = 1.0 - F_SO_3N


class Exact2DDiracHFBSolver:
    """Self-contained 2D axial 4-component Dirac-HFB solver with exact 2D gradient + tensor spin-orbit."""

    def __init__(self, N_max: int = 12, b_HO: float = 2.0, R_box: float = 18.0, Nr_q: int = 54, Nth_q: int = 14):
        self.N_max = N_max
        self.b = b_HO
        self.R_box = R_box

        # Quadrature: r in [0.02, R_box], mu = cos(theta) in [0, 1] (z <-> -z parity exact)
        xr, wr = np.polynomial.legendre.leggauss(Nr_q)
        self.r = 0.5 * (R_box - 0.02) * (xr + 1.0) + 0.02
        self.wr = 0.5 * (R_box - 0.02) * wr
        xm, wm = np.polynomial.legendre.leggauss(Nth_q)
        self.mu = 0.5 * (xm + 1.0)
        self.wmu = 0.5 * wm
        self.th = np.arccos(self.mu)
        self.sin_th = np.sqrt(np.maximum(1.0 - self.mu ** 2, 1e-16))

        self.nr = len(self.r)
        self.nt = len(self.mu)
        self.N_pts = self.nr * self.nt
        self.w2d = (4.0 * math.pi * (self.r ** 2) * self.wr)[:, None] * self.wmu[None, :]
        self.w_flat = self.w2d.ravel()
        self.P_lam = {lam: eval_legendre(lam, self.mu) for lam in LAMS}
        self._blocks: List[Dict[str, Any]] = []
        self._mu_cached: Optional[float] = None
        self._tcm_ready = False
        self._blk_map: Dict[Tuple[float, int], Dict[str, Any]] = {}
        self._tcm_blk_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._jp_mats: Dict[Tuple[float, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._jptr_mats: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._Pz_mats: Dict[Tuple[int, int], np.ndarray] = {}
        self._Pp_mats: Dict[Tuple[int, int], np.ndarray] = {}
        self._Ppt_mats: Dict[int, np.ndarray] = {}

        # Eliashberg separated-LDA pairing state (used by BTIR_280 v4/v3)
        self.el_Z = 1.0
        self.el_alpha = 0.0
        self.el_W = 12.0
        self.el_unscreen = True
        self._pair_slot = 0
        self._rho_buf: List[Optional[np.ndarray]] = [None, None]
        self._cur_A = 0

        # Precompute radial HO basis functions R_{n_r, l}(r) and derivatives
        self.rad_funcs: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        u = self.r / self.b
        u2 = u ** 2
        exp_half = np.exp(-0.5 * u2)
        for l in range(0, N_max + 1):
            for n_r in range(0, (N_max - l) // 2 + 1):
                norm = math.exp(0.5 * (math.log(2.0) + math.lgamma(n_r + 1) - 3.0 * math.log(self.b) - math.lgamma(n_r + l + 1.5)))
                L_cur = eval_genlaguerre(n_r, l + 0.5, u2)
                R_val = norm * (u ** l) * exp_half * L_cur
                dL_dx = -eval_genlaguerre(n_r - 1, l + 1.5, u2) if n_r >= 1 else np.zeros_like(u2)
                dR_dr = ((l / self.r) - self.r / (self.b ** 2)) * R_val + norm * (u ** l) * exp_half * (2.0 * self.r / (self.b ** 2)) * dL_dx
                self.rad_funcs[(n_r, l)] = (R_val, dR_dr)

        # Precompute spherical harmonics Y_{lm}(theta, 0) & dY_{lm}/dtheta (Condon-Shortley)
        self.Y_th: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
        for l in range(0, N_max + 1):
            for m in range(-l, l + 1):
                ma = abs(m)
                pref = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.exp(math.lgamma(l - ma + 1) - math.lgamma(l + ma + 1)))
                P_lm = lpmv(ma, l, self.mu)
                sign_neg = ((-1.0) ** ma) if m < 0 else 1.0
                Y_val = sign_neg * pref * P_lm
                P_prev = lpmv(ma, l - 1, self.mu) if (l - 1) >= ma else np.zeros_like(self.mu)
                dY_dth = sign_neg * pref * (l * self.mu * P_lm - (l + ma) * P_prev) / self.sin_th
                self.Y_th[(l, m)] = (Y_val, dY_dth)

        # Hankel-Bessel grid for exact 2D finite-range multipole folding
        xk, wk = np.polynomial.legendre.leggauss(96)
        self.k_f = 5.0 * (xk + 1.0)
        self.wk_f = 5.0 * wk
        kr = np.outer(self.k_f, self.r)
        self.jlam_kr = {lam: spherical_jn(lam, kr) for lam in LAMS}
        self.r2wr = (self.r ** 2) * self.wr

        # Exact 2D multipole Coulomb radial matrices
        self.coul_mats = {}
        r_min = np.minimum(self.r[:, None], self.r[None, :])
        r_max = np.maximum(self.r[:, None], self.r[None, :])
        for lam in LAMS:
            self.coul_mats[lam] = E2_MEV_FM * 4.0 * math.pi * ((r_min ** lam) / (r_max ** (lam + 1))) * self.r2wr[None, :]

    def reset_pair_buf(self, A_val: int) -> None:
        self._pair_slot = 0
        self._rho_buf = [None, None]
        self._cur_A = int(A_val)

    def build_multipole_kernels(self, r_grid: np.ndarray, K_r: np.ndarray) -> Dict[int, np.ndarray]:
        kR = np.outer(self.k_f, r_grid)
        K_tilde = 4.0 * math.pi * np.trapezoid((r_grid ** 2) * K_r[None, :] * spherical_jn(0, kR), r_grid, axis=1)
        wk_k2 = (2.0 / math.pi) * self.wk_f * (self.k_f ** 2) * K_tilde
        return {lam: ((self.jlam_kr[lam] * wk_k2[:, None]).T @ self.jlam_kr[lam]) * self.r2wr[None, :] for lam in LAMS}

    def fold_2d(self, f_2d: np.ndarray, K_mats: Dict[int, np.ndarray]) -> np.ndarray:
        res = np.zeros_like(f_2d)
        for lam in LAMS:
            Pl = self.P_lam[lam]
            f_lam = (f_2d * (self.wmu * Pl)[None, :]).sum(axis=1)
            res += ((2 * lam + 1) * (K_mats[lam] @ f_lam))[:, None] * Pl[None, :]
        return res

    def coulomb_2d(self, rho_p: np.ndarray, Z: int) -> Tuple[np.ndarray, float]:
        corr = ((Z - 1.0) / max(Z, 1)) if Z > 0 else 0.0
        Vc = np.zeros_like(rho_p)
        e_raw = 0.0
        for lam in LAMS:
            Pl = self.P_lam[lam]
            rp_l = (rho_p * (self.wmu * Pl)[None, :]).sum(axis=1)
            V_l = self.coul_mats[lam] @ rp_l
            Vc += V_l[:, None] * Pl[None, :]
            e_raw += 0.5 * 4.0 * math.pi * float(np.sum(self.r2wr * rp_l * V_l))
        return corr * Vc, corr * e_raw

    def grad_2d_cyl(self, f_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Exact 2D cylindrical gradient (df/drho, df/dz) using smooth even-Legendre angular differentiation."""
        df_dr = np.gradient(f_2d, self.r, axis=0)
        df_dmu = np.zeros_like(f_2d)
        max_l = min(8, 2 * (self.nt - 1))
        for lam in range(2, max_l + 1, 2):
            Pl = eval_legendre(lam, self.mu)
            fl = (f_2d * (self.wmu * Pl)[None, :]).sum(axis=1)
            dPl = (lam / (self.mu ** 2 - 1.0)) * (self.mu * Pl - eval_legendre(lam - 1, self.mu))
            df_dmu += ((2 * lam + 1) * fl)[:, None] * dPl[None, :]
        sin_t = self.sin_th[None, :]
        cos_t = self.mu[None, :]
        inv_r = (1.0 / np.maximum(self.r, 1e-4))[:, None]
        df_drho = sin_t * df_dr - (cos_t * sin_t * inv_r) * df_dmu
        df_dz = cos_t * df_dr + ((sin_t ** 2) * inv_r) * df_dmu
        return df_drho, df_dz

    def _ensure_basis_cache(self, mu_mass: float = M_N) -> None:
        if self._mu_cached is not None and abs(self._mu_cached - mu_mass) < 1e-9:
            return
        self._blocks = []
        self._tcm_ready = False
        hw_eff = (HBARC ** 2) / (mu_mass * (self.b ** 2))
        inv_2M = HBARC / (2.0 * mu_mass)
        sin_t = self.sin_th[None, :]
        cos_t = self.mu[None, :]
        inv_r = (1.0 / self.r)[:, None]
        for two_om in range(1, 2 * self.N_max + 2, 2):
            Om = 0.5 * two_om
            for par in (+1, -1):
                states = []
                for l in range(0, self.N_max + 1):
                    if ((-1) ** l) != par:
                        continue
                    for j in ([0.5] if l == 0 else [l - 0.5, l + 0.5]):
                        if j < Om - 1e-6:
                            continue
                        for n_r in range(0, (self.N_max - l) // 2 + 1):
                            states.append((n_r, l, j))
                M = len(states)
                if M == 0:
                    continue
                m_u = int(round(Om - 0.5))
                m_d = int(round(Om + 0.5))
                Gu = np.zeros((M, self.nr, self.nt)); Gd = np.zeros((M, self.nr, self.nt))
                Fu = np.zeros((M, self.nr, self.nt)); Fd = np.zeros((M, self.nr, self.nt))
                dxGu = np.zeros((M, self.nr, self.nt)); dzGu = np.zeros((M, self.nr, self.nt)); myGu = np.zeros((M, self.nr, self.nt))
                dxGd = np.zeros((M, self.nr, self.nt)); dzGd = np.zeros((M, self.nr, self.nt)); myGd = np.zeros((M, self.nr, self.nt))
                T_kin = np.zeros((M, M))
                st_idx = {st: i for i, st in enumerate(states)}
                for idx, (nr, l, j) in enumerate(states):
                    T_kin[idx, idx] = 0.5 * hw_eff * (2 * nr + l + 1.5)
                    if (nr - 1, l, j) in st_idx:
                        j2 = st_idx[(nr - 1, l, j)]
                        T_kin[idx, j2] = T_kin[j2, idx] = 0.5 * hw_eff * math.sqrt(nr * (nr + l + 0.5))
                    Rv, dR = self.rad_funcs[(nr, l)]
                    R2, dR2 = Rv[:, None], dR[:, None]
                    if abs(j - (l + 0.5)) < 1e-6:
                        cu = math.sqrt((l + Om + 0.5) / (2 * l + 1)) if abs(m_u) <= l else 0.0
                        cd = math.sqrt((l - Om + 0.5) / (2 * l + 1)) if abs(m_d) <= l else 0.0
                    else:
                        cu = -math.sqrt((l - Om + 0.5) / (2 * l + 1)) if abs(m_u) <= l else 0.0
                        cd = +math.sqrt((l + Om + 0.5) / (2 * l + 1)) if abs(m_d) <= l else 0.0
                    if cu != 0.0:
                        Yu, dYu = self.Y_th[(l, m_u)]
                        pu = cu * R2 * Yu[None, :]
                        dru = cu * dR2 * Yu[None, :]
                        dtu = cu * R2 * (inv_r * dYu[None, :])
                        Gu[idx] = pu
                        dxGu[idx] = sin_t * dru + cos_t * dtu
                        dzGu[idx] = cos_t * dru - sin_t * dtu
                        myGu[idx] = (m_u * inv_r / sin_t) * pu
                    if cd != 0.0:
                        Yd, dYd = self.Y_th[(l, m_d)]
                        pd = cd * R2 * Yd[None, :]
                        drd = cd * dR2 * Yd[None, :]
                        dtd = cd * R2 * (inv_r * dYd[None, :])
                        Gd[idx] = pd
                        dxGd[idx] = sin_t * drd + cos_t * dtd
                        dzGd[idx] = cos_t * drd - sin_t * dtd
                        myGd[idx] = (m_d * inv_r / sin_t) * pd
                    Fu[idx] = -inv_2M * (dxGd[idx] + myGd[idx] + dzGu[idx])
                    Fd[idx] = -inv_2M * (dxGu[idx] - myGu[idx] - dzGd[idx])

                G_u = Gu.reshape(M, self.N_pts); G_d = Gd.reshape(M, self.N_pts)
                F_u = Fu.reshape(M, self.N_pts); F_d = Fd.reshape(M, self.N_pts)
                S_uu = (G_u * self.w_flat[None, :]) @ G_u.T + (G_d * self.w_flat[None, :]) @ G_d.T
                S_ll = (F_u * self.w_flat[None, :]) @ F_u.T + (F_d * self.w_flat[None, :]) @ F_d.T
                S_uu = 0.5 * (S_uu + S_uu.T)
                S_ll = 0.5 * (S_ll + S_ll.T)
                S4 = np.zeros((2 * M, 2 * M))
                S4[:M, :M] = S_uu
                S4[M:, M:] = S_ll
                sv, svec = eigh(S4)
                keep = sv > 1e-6
                Sih = (svec[:, keep] * (1.0 / np.sqrt(sv[keep]))[None, :]) @ svec[:, keep].T
                dxGu_f = dxGu.reshape(M, self.N_pts); dzGu_f = dzGu.reshape(M, self.N_pts); myGu_f = myGu.reshape(M, self.N_pts)
                dxGd_f = dxGd.reshape(M, self.N_pts); dzGd_f = dzGd.reshape(M, self.N_pts); myGd_f = myGd.reshape(M, self.N_pts)
                self._blocks.append({
                    "Om": Om, "par": par, "M": M, "states": states, "st_idx": st_idx,
                    "ls_vec": np.array([0.5 * (j * (j + 1.0) - l * (l + 1.0) - 0.75) for (_, l, j) in states], dtype=np.float64),
                    "G_u": G_u, "G_d": G_d, "F_u": F_u, "F_d": F_d, "T_kin": T_kin, "Sih": Sih,
                    "S_uu": S_uu, "S_ll": S_ll,
                    "dxGu": dxGu_f, "dzGu": dzGu_f, "myGu": myGu_f,
                    "dxGd": dxGd_f, "dzGd": dzGd_f, "myGd": myGd_f,
                    "Ar_u": myGu_f + dzGd_f, "Ar_d": -myGd_f - dzGu_f,
                    "Az_u": -dxGd_f - myGd_f, "Az_d": dxGu_f - myGu_f,
                })

        # Precompute exact 4-component Dirac J_+ cross-block matrices (for I_IB & <J_perp^2>)
        self._blk_map = {(blk["Om"], blk["par"]): blk for blk in self._blocks}
        self._jp_mats = {}
        self._jptr_mats = {}
        for (Om_b, par), blk_b in self._blk_map.items():
            key_a = (Om_b + 1.0, par)
            if key_a in self._blk_map:
                blk_a = self._blk_map[key_a]
                M_jp = np.zeros((blk_a["M"], blk_b["M"]), dtype=np.float64)
                for ib, st_b in enumerate(blk_b["states"]):
                    if st_b in blk_a["st_idx"]:
                        ia = blk_a["st_idx"][st_b]
                        j = st_b[2]
                        M_jp[ia, ib] = math.sqrt(max((j - Om_b) * (j + Om_b + 1.0), 0.0))
                self._jp_mats[(Om_b, par)] = (blk_a["S_uu"] @ M_jp, blk_a["S_ll"] @ M_jp)
            if abs(Om_b - 0.5) < 1e-6:
                m_tr = np.array([((-1) ** int(round(j - 0.5))) * (j + 0.5) for (_, _, j) in blk_b["states"]], dtype=np.float64)
                self._jptr_mats[par] = (blk_b["S_uu"] * m_tr[None, :], blk_b["S_ll"] * m_tr[None, :])
        self._mu_cached = mu_mass

    def _ensure_tcm_cache(self, mu_mass: float = M_N) -> None:
        self._ensure_basis_cache(mu_mass)
        if self._tcm_ready:
            return
        w = self.w_flat
        self._tcm_blk_map = {}
        for blk in self._blocks:
            two_om = int(round(2.0 * blk["Om"]))
            par = int(blk["par"])
            self._tcm_blk_map[(two_om, par)] = blk
            dxu, dzu, myu = blk["dxGu"], blk["dzGu"], blk["myGu"]
            dxd, dzd, myd = blk["dxGd"], blk["dzGd"], blk["myGd"]
            p2 = (HBARC ** 2) * (
                (dxu * w[None, :]) @ dxu.T + (dzu * w[None, :]) @ dzu.T + (myu * w[None, :]) @ myu.T
                + (dxd * w[None, :]) @ dxd.T + (dzd * w[None, :]) @ dzd.T + (myd * w[None, :]) @ myd.T
            )
            blk["P2_mat"] = 0.5 * (p2 + p2.T)

        self._Pz_mats = {}
        self._Pp_mats = {}
        self._Ppt_mats = {}
        for (two_om, par), ba in self._tcm_blk_map.items():
            bb_z = self._tcm_blk_map.get((two_om, -par))
            if bb_z is not None:
                self._Pz_mats[(two_om, par)] = (ba["G_u"] * w[None, :]) @ bb_z["dzGu"].T + (ba["G_d"] * w[None, :]) @ bb_z["dzGd"].T
            bb_p = self._tcm_blk_map.get((two_om - 2, -par))
            if bb_p is not None:
                dp_u = bb_p["dxGu"] - bb_p["myGu"]
                dp_d = bb_p["dxGd"] - bb_p["myGd"]
                self._Pp_mats[(two_om, par)] = (ba["G_u"] * w[None, :]) @ dp_u.T + (ba["G_d"] * w[None, :]) @ dp_d.T
            if two_om == 1:
                bb_t = self._tcm_blk_map.get((1, -par))
                if bb_t is not None:
                    dpt_u = -(bb_t["dxGd"] + bb_t["myGd"])
                    dpt_d = +(bb_t["dxGu"] - bb_t["myGu"])
                    self._Ppt_mats[par] = (ba["G_u"] * w[None, :]) @ dpt_u.T + (ba["G_d"] * w[None, :]) @ dpt_d.T
        self._tcm_ready = True

    def eval_tcm_from_levels(self, occ_lv: List[Tuple[float, Dict[str, Any]]], mu_mass: float = M_N) -> Tuple[float, float]:
        """Return exact (p2_1b, p_ex) [MeV^2] for microscopic 2-body center-of-mass kinetic subtraction."""
        self._ensure_tcm_cache(mu_mass)
        p2_1b = 0.0
        norm_lv = []
        for v2, lv in occ_lv:
            c = lv["cu"]
            nrm = math.sqrt(max(float(np.dot(c, c)), 1e-12))
            cn = c / nrm
            p2_1b += 2.0 * v2 * float(cn @ lv["blk"]["P2_mat"] @ cn)
            norm_lv.append((v2, math.sqrt(max(v2 * (1.0 - v2), 0.0)), int(round(2.0 * lv["Om"])), int(lv["par"]), cn))

        p_ex = 0.0
        hc2 = HBARC ** 2
        for v2a, uva, toa, pa, ca in norm_lv:
            for v2b, uvb, tob, pb, cb in norm_lv:
                if pa == pb:
                    continue
                w_ab = v2a * v2b + uva * uvb
                if toa == tob:
                    mz = self._Pz_mats.get((toa, pa))
                    if mz is not None:
                        val = float(ca @ mz @ cb)
                        p_ex += 2.0 * w_ab * hc2 * (val * val)
                if toa == tob + 2:
                    mp = self._Pp_mats.get((toa, pa))
                    if mp is not None:
                        val = float(ca @ mp @ cb)
                        p_ex += 2.0 * w_ab * hc2 * (val * val)
                if toa == 1 and tob == 1:
                    mt = self._Ppt_mats.get(pa)
                    if mt is not None:
                        val = float(ca @ mt @ cb)
                        p_ex += 1.0 * w_ab * hc2 * (val * val)
        return p2_1b, p_ex

    def compute_exact_jperp2_and_ib(self, levels: List[Dict[str, Any]]) -> Dict[str, float]:
        """Exact 4-component Dirac HFB/Eliashberg <J_perp^2> and Inglis-Belyaev moment of inertia I_IB [MeV^-1]."""
        u = np.array([lv["u"] for lv in levels], dtype=np.float64)
        v = np.array([lv["v"] for lv in levels], dtype=np.float64)
        eq = np.array([lv["eq"] for lv in levels], dtype=np.float64)
        groups: Dict[Tuple[float, int], List[int]] = {}
        for i, lv in enumerate(levels):
            groups.setdefault((lv["Om"], lv["par"]), []).append(i)

        jperp2 = 0.0
        I_ib = 0.0
        for (Om_b, par), idx_b in groups.items():
            ib = np.array(idx_b)
            Cu_b = np.array([levels[i]["cu"] for i in ib])
            Cl_b = np.array([levels[i]["cl"] for i in ib])
            key_a = (Om_b + 1.0, par)
            if key_a in groups and (Om_b, par) in self._jp_mats:
                ia = np.array(groups[key_a])
                Cu_a = np.array([levels[i]["cu"] for i in ia])
                Cl_a = np.array([levels[i]["cl"] for i in ia])
                Juu, Jll = self._jp_mats[(Om_b, par)]
                M_me = (Cu_a @ Juu) @ Cu_b.T + (Cl_a @ Jll) @ Cl_b.T
                uv2 = (u[ia, None] * v[None, ib] - v[ia, None] * u[None, ib]) ** 2
                esum = np.maximum(eq[ia, None] + eq[None, ib], 1e-4)
                w_mat = (M_me ** 2) * uv2
                jperp2 += float(np.sum(w_mat))
                I_ib += float(np.sum(w_mat / esum))
            if abs(Om_b - 0.5) < 1e-6 and par in self._jptr_mats:
                Juu, Jll = self._jptr_mats[par]
                M_tr = (Cu_b @ Juu) @ Cu_b.T + (Cl_b @ Jll) @ Cl_b.T
                uv2 = (u[ib, None] * v[None, ib] - v[ib, None] * u[None, ib]) ** 2
                esum = np.maximum(eq[ib, None] + eq[None, ib], 1e-4)
                w_mat = (M_tr ** 2) * uv2
                jperp2 += 0.5 * float(np.sum(w_mat))
                I_ib += 0.5 * float(np.sum(w_mat / esum))
        return {"jperp2": jperp2, "I_IB": I_ib}

    def verify_unit_U0_spherical_so_identity(self) -> float:
        """Verify exact 2D vector spin-orbit operator matches spherical (L.S) to < 1e-11."""
        self._ensure_basis_cache(M_N)
        rho_g = (self.r[:, None] * self.sin_th[None, :]).ravel()
        z_g = (self.r[:, None] * self.mu[None, :]).ravel()
        r_g = (self.r[:, None] * np.ones_like(self.mu)[None, :]).ravel()
        f_test = np.exp(-0.2 * (r_g ** 2))
        w_rho_f = self.w_flat * f_test * (rho_g / r_g)
        w_z_f = self.w_flat * f_test * (z_g / r_g)
        wf_r = self.w_flat * (f_test / r_g)
        max_rel = 0.0
        for blk in self._blocks[:6]:
            Gu, Gd = blk["G_u"], blk["G_d"]
            M_raw = (Gu * w_rho_f[None, :]) @ blk["Ar_u"].T + (Gd * w_rho_f[None, :]) @ blk["Ar_d"].T \
                  + (Gu * w_z_f[None, :]) @ blk["Az_u"].T + (Gd * w_z_f[None, :]) @ blk["Az_d"].T
            M_2d = 0.25 * (M_raw + M_raw.T)
            W_sph = (Gu * wf_r[None, :]) @ Gu.T + (Gd * wf_r[None, :]) @ Gd.T
            ls = blk["ls_vec"]
            M_sph = 0.5 * (ls[:, None] * W_sph + W_sph * ls[None, :])
            err = float(np.max(np.abs(M_2d - M_sph))) / max(float(np.max(np.abs(M_sph))), 1e-12)
            max_rel = max(max_rel, err)
        assert max_rel < 1e-11, f"U0 spherical spin-orbit identity failed: max_rel={max_rel}"
        return max_rel

    def verify_unit_U_v4_gtau_var(self, kern: Dict[str, Any], kmats: Optional[Dict[str, Any]] = None) -> float:
        """Verify exact variational derivative dE_tau / d(rho_n, rho_p) of symmetric finite-range g_tau to < 1e-8."""
        if kmats is None:
            kmats = make_multipole_kernel_mats(self, kern)
        j0V = float(kern["j0V"])
        fV = lambda x: (1.0 / j0V) * self.fold_2d(x, kmats["V"])
        r, mu, w2d = self.r, self.mu, self.w2d
        rn = 0.08 * np.exp(-((r[:, None] / 5.0) ** 2)) * (1.0 + 0.1 * mu[None, :] ** 2)
        rp = 0.05 * np.exp(-((r[:, None] / 4.8) ** 2)) * (1.0 - 0.1 * mu[None, :] ** 2)
        dn = 0.01 * np.exp(-((r[:, None] / 4.2) ** 2)) * (0.5 + mu[None, :] ** 2)
        dp = -0.008 * np.exp(-((r[:, None] / 4.5) ** 2)) * (1.0 - 0.3 * mu[None, :] ** 2)

        def E_tau(a, b):
            r0 = a + b
            r1 = a - b
            rV = np.clip(np.maximum(fV(r0), 0.0), 0.0, 0.37)
            gT = kern["gtau_sp"](rV, 0)
            return 0.5 * float(np.sum(w2d * (gT * r1) * self.fold_2d(gT * r1, kmats["tau"])))

        eps = 1e-6
        dE_fd = (E_tau(rn + eps * dn, rp + eps * dp) - E_tau(rn - eps * dn, rp - eps * dp)) / (2.0 * eps)
        r0 = rn + rp
        r1 = rn - rp
        rV = np.clip(np.maximum(fV(r0), 0.0), 0.0, 0.37)
        gT = kern["gtau_sp"](rV, 0)
        dgT = kern["gtau_sp"](rV, 1)
        ST = self.fold_2d(gT * r1, kmats["tau"])
        Vt = gT * ST
        Ure_t = fV(dgT * r1 * ST)
        dE_an = float(np.sum(w2d * ((Vt + Ure_t) * dn + (-Vt + Ure_t) * dp)))
        rel_err = abs(dE_fd - dE_an) / max(abs(dE_fd), 1e-12)
        assert rel_err < 1e-8, f"U_V4_GTAU_VAR failed: rel_err={rel_err}"
        return rel_err

    def solve_bcs_species(
        self, S_2d: np.ndarray, V_2d: np.ndarray,
        W_rho_2d: np.ndarray, W_z_2d: np.ndarray,
        W_rho_3n_2d: np.ndarray, W_z_3n_2d: np.ndarray,
        W_rho_rt_2d: np.ndarray, W_z_rt_2d: np.ndarray,
        rho_q_prev: np.ndarray, n_part: int, gmb_kF: np.ndarray, gmb_gap: np.ndarray,
        use_bcs: bool = True, e_cut: float = 50.0,
    ) -> Dict[str, Any]:
        self._ensure_basis_cache(M_N)
        wup = self.w_flat * (M_N + S_2d.ravel() + V_2d.ravel())
        wdn = self.w_flat * (-M_N - S_2d.ravel() + V_2d.ravel())
        wr_f = self.w_flat * W_rho_2d.ravel()
        wz_f = self.w_flat * W_z_2d.ravel()

        levels = []
        for blk in self._blocks:
            M = blk["M"]; Gu, Gd, Fu, Fd = blk["G_u"], blk["G_d"], blk["F_u"], blk["F_d"]
            Aru, Ard, Azu, Azd = blk["Ar_u"], blk["Ar_d"], blk["Az_u"], blk["Az_d"]
            H_uu = (Gu * wup[None, :]) @ Gu.T + (Gd * wup[None, :]) @ Gd.T
            M_so = (Gu * wr_f[None, :]) @ Aru.T + (Gd * wr_f[None, :]) @ Ard.T \
                 + (Gu * wz_f[None, :]) @ Azu.T + (Gd * wz_f[None, :]) @ Azd.T
            H_uu += 0.25 * (M_so + M_so.T)
            H_ll = (Fu * wdn[None, :]) @ Fu.T + (Fd * wdn[None, :]) @ Fd.T
            H4 = np.zeros((2 * M, 2 * M))
            H4[:M, :M] = 0.5 * (H_uu + H_uu.T); H4[M:, M:] = 0.5 * (H_ll + H_ll.T)
            H4[:M, M:] = blk["T_kin"]; H4[M:, :M] = blk["T_kin"].T
            Sih = blk["Sih"]
            Ho = Sih @ H4 @ Sih; Ho = 0.5 * (Ho + Ho.T)
            evals, uvecs = eigh(Ho)
            pos = np.where(evals > 0.0)[0]
            evecs = Sih @ uvecs[:, pos]
            for idx_p, kp in enumerate(pos):
                eb = float(evals[kp] - M_N)
                if eb > e_cut and len(levels) * 2 >= n_part + 28:
                    break
                cu = evecs[:M, idx_p]; cl = evecs[M:, idx_p]
                gu = cu @ Gu; gd = cu @ Gd; fu = cl @ Fu; fd = cl @ Fd
                rv_f = (gu ** 2 + gd ** 2) + (fu ** 2 + fd ** 2)
                rs_f = (gu ** 2 + gd ** 2) - (fu ** 2 + fd ** 2)
                jr_i = gu * (cu @ Aru) + gd * (cu @ Ard)
                jz_i = gu * (cu @ Azu) + gd * (cu @ Azd)
                levels.append({"E": eb, "Om": blk["Om"], "par": blk["par"], "rv": rv_f, "rs": rs_f, "jr": jr_i, "jz": jz_i, "cu": cu, "blk": blk})

        levels.sort(key=lambda x: x["E"])
        ev_arr = np.array([x["E"] for x in levels])
        occ = np.zeros(len(levels)); delta_avg = 0.0; e_pair = 0.0
        lf = float(ev_arr[min(n_part // 2, len(ev_arr) - 1)])
        if use_bcs and n_part >= 4:
            W_win = 6.0
            rq_f = np.maximum(rho_q_prev.ravel(), 0.0)
            kFq = (3.0 * (math.pi ** 2) * rq_f) ** (1.0 / 3.0)
            d_loc = np.interp(kFq, gmb_kF, gmb_gap, left=0.0, right=0.0)
            M_loc = np.maximum(M_N + S_2d.ravel(), 0.35 * M_N)
            EF_loc = np.sqrt((HBARC * kFq) ** 2 + M_loc ** 2)
            g_loc = (kFq * EF_loc) / (2.0 * (math.pi ** 2) * (HBARC ** 2))
            v0_loc = np.where(d_loc > 0.05, 1.0 / np.maximum(g_loc * np.arcsinh(W_win / np.maximum(d_loc, 0.05)), 1e-8), 0.0)
            e_est = float(ev_arr[min(n_part // 2, len(ev_arr) - 1)])
            win = (np.abs(ev_arr - e_est) <= W_win) & (ev_arr <= -0.02)
            w_idx = np.where(win)[0]
            if len(w_idx) >= 2:
                R_mat = np.array([levels[i]["rv"] for i in w_idx])
                wt_v = self.w_flat * v0_loc
                G_raw = (R_mat * wt_v[None, :]) @ R_mat.T
                G_mat = 0.5 * (G_raw + G_raw.T)
                ew = ev_arr[w_idx]; Dv = np.full(len(w_idx), 0.5)
                lf = e_est
                for _ in range(55):
                    def n_err(lam):
                        eq_ = np.sqrt((ew - lam) ** 2 + Dv ** 2)
                        return float(np.sum(1.0 - (ew - lam) / np.maximum(eq_, 1e-12))) + 2.0 * float(np.sum((~win) & (ev_arr < lam))) - n_part
                    lf = brentq(n_err, float(np.min(ev_arr) - 15.0), float(np.max(ev_arr) + 15.0), xtol=1e-7)
                    eq_ = np.maximum(np.sqrt((ew - lf) ** 2 + Dv ** 2), 1e-8)
                    Dnx = 0.5 * Dv + 0.25 * (G_mat @ (Dv / eq_))
                    if float(np.max(np.abs(Dnx - Dv))) < 1e-4:
                        Dv = Dnx; break
                    Dv = Dnx
                delta_avg = float(np.mean(Dv))
                if delta_avg > 0.02:
                    eq_ = np.maximum(np.sqrt((ew - lf) ** 2 + Dv ** 2), 1e-12)
                    occ[~win] = 2.0 * (ev_arr[~win] < lf)
                    occ[w_idx] = 1.0 - (ew - lf) / eq_
                    e_pair = -0.5 * float(np.sum(Dv * (Dv / eq_)))
                else:
                    delta_avg = 0.0
        if delta_avg == 0.0:
            rem = float(n_part)
            for i in range(len(levels)):
                take = min(2.0, rem); occ[i] = take; rem -= take
                if rem <= 1e-9:
                    break

        rv_tot = np.zeros(self.N_pts); rs_tot = np.zeros(self.N_pts)
        Jr_tot = np.zeros(self.N_pts); Jz_tot = np.zeros(self.N_pts)
        sp_sum = 0.0
        for i, lv in enumerate(levels):
            if occ[i] > 1e-10:
                rv_tot += occ[i] * lv["rv"]; rs_tot += occ[i] * lv["rs"]
                Jr_tot += occ[i] * lv["jr"]; Jz_tot += occ[i] * lv["jz"]
                sp_sum += occ[i] * lv["E"]

        e_so_3n = 0.5 * float(np.sum(self.w_flat * (W_rho_3n_2d.ravel() * Jr_tot + W_z_3n_2d.ravel() * Jz_tot)))
        e_so_2b = 0.5 * float(np.sum(self.w_flat * (W_rho_rt_2d.ravel() * Jr_tot + W_z_rt_2d.ravel() * Jz_tot)))

        # Exact <J_perp^2> for Ring-Schuck rotational subtraction
        occ_lv = [(occ[i] * 0.5, levels[i]) for i in range(len(levels)) if occ[i] > 1e-4]
        j2_1b = 0.0; lv_dicts = []
        for v2, lv in occ_lv:
            c = lv["cu"]; st = lv["blk"]["states"]; Om = lv["Om"]; par = lv["par"]
            nrm = math.sqrt(max(float(np.dot(c, c)), 1e-12)); cn = c / nrm
            d_c = {st[k]: float(cn[k]) for k in range(len(st)) if abs(cn[k]) > 1e-6}
            j2_1b += 2.0 * v2 * sum((val ** 2) * (j * (j + 1.0) - Om ** 2) for (_, _, j), val in d_c.items())
            lv_dicts.append((v2, Om, par, d_c))
        j2_ex = 0.0
        for _, (v2a, Oma, pa, da) in enumerate(lv_dicts):
            uva = math.sqrt(max(v2a * (1.0 - v2a), 0.0))
            for _, (v2b, Omb, pb, db) in enumerate(lv_dicts):
                if pa != pb:
                    continue
                uvb = math.sqrt(max(v2b * (1.0 - v2b), 0.0))
                w_ab = v2a * v2b + uva * uvb
                if abs(Oma - (Omb + 1.0)) < 1e-6:
                    me = sum(da[k] * db[k] * math.sqrt(max((k[2] - Omb) * (k[2] + Omb + 1.0), 0.0)) for k in da if k in db)
                    j2_ex += 2.0 * w_ab * (me ** 2)
                if abs(Oma - 0.5) < 1e-6 and abs(Omb - 0.5) < 1e-6:
                    me = sum(da[k] * db[k] * ((-1) ** int(round(k[2] - 0.5))) * (k[2] + 0.5) for k in da if k in db)
                    j2_ex += 1.0 * w_ab * (me ** 2)
        jperp2 = max(j2_1b - j2_ex, 0.0)
        idx_last = min(max(n_part // 2 - 1, 0), len(ev_arr) - 1)
        gap_sh = float(ev_arr[idx_last + 1] - ev_arr[idx_last]) if (idx_last + 1) < len(ev_arr) else 0.0
        return {
            "rv": rv_tot.reshape(self.nr, self.nt), "rs": rs_tot.reshape(self.nr, self.nt),
            "Jr": Jr_tot.reshape(self.nr, self.nt), "Jz": Jz_tot.reshape(self.nr, self.nt),
            "sp_sum": sp_sum, "e_so_3n": e_so_3n, "e_so_2b": e_so_2b,
            "e_pair": e_pair, "delta_avg": delta_avg, "jperp2": jperp2,
            "lam_f": lf, "gap_sh": gap_sh,
        }

    def _run_2d_eliashberg_pairing(
        self, levels: List[Dict[str, Any]], ev_arr: np.ndarray, S_2d: np.ndarray,
        rho_q_prev: np.ndarray, n_part: int, gmb_kF: np.ndarray, gmb_gap: np.ndarray,
        mu_mass: float, use_bcs: bool,
    ):
        """Separated-LDA Nambu-Gor'kov / Eliashberg pairing (species g_loc + total-density ^1S_0 dome)."""
        slot = self._pair_slot & 1
        self._pair_slot += 1
        self._rho_buf[slot] = rho_q_prev.copy()
        n_lv = len(levels)
        W_win = self.el_W
        Z_eff = self.el_Z
        alpha_ind = self.el_alpha

        if use_bcs and n_part >= 4:
            e_est = float(ev_arr[min(n_part // 2, n_lv - 1)])
            e_cap = 3.0 if W_win >= 10.0 else -0.02
            win = (np.abs(ev_arr - e_est) <= W_win) & (ev_arr <= e_cap)
            w_idx = np.where(win)[0]
            if len(w_idx) >= 2:
                R_mat = np.array([levels[i]["rv"] for i in w_idx])
                rq_f = np.maximum(rho_q_prev.ravel(), 0.0)
                kFq = (3.0 * (math.pi ** 2) * rq_f) ** (1.0 / 3.0)
                if self._rho_buf[0] is not None and self._rho_buf[1] is not None:
                    rho_tot = np.maximum((self._rho_buf[0] + self._rho_buf[1]).ravel(), 0.0)
                else:
                    scale_A = (float(self._cur_A) / max(float(n_part), 1.0)) if self._cur_A > 0 else 2.0
                    rho_tot = scale_A * rq_f
                kF_med = (1.5 * (math.pi ** 2) * rho_tot) ** (1.0 / 3.0)
                M_loc = np.maximum(mu_mass + S_2d.ravel(), 0.35 * mu_mass)
                EF_loc = np.sqrt((HBARC * kFq) ** 2 + M_loc ** 2)
                g_loc = (kFq * EF_loc) / (2.0 * (math.pi ** 2) * (HBARC ** 2))
                d_gmb = np.interp(kF_med, gmb_kF, gmb_gap, left=0.0, right=0.0)
                v0_gmb = np.where((d_gmb > 0.05) & (g_loc > 1e-8),
                                  1.0 / np.maximum(g_loc * np.arcsinh(W_win / np.maximum(d_gmb, 0.05)), 1e-8), 0.0)
                G_gmb = (R_mat * (self.w_flat * v0_gmb)[None, :]) @ R_mat.T
                G_gmb = 0.5 * (G_gmb + G_gmb.T)
                if self.el_unscreen:
                    d_1s0 = d_gmb / GMB_FAC
                    v0_1s0 = np.where((d_1s0 > 0.05) & (g_loc > 1e-8),
                                      1.0 / np.maximum(g_loc * np.arcsinh(W_win / np.maximum(d_1s0, 0.05)), 1e-8), 0.0)
                    G_bare = (R_mat * (self.w_flat * v0_1s0)[None, :]) @ R_mat.T
                    G_bare = 0.5 * (G_bare + G_bare.T)
                else:
                    G_bare = G_gmb
                G_ind = (alpha_ind * G_gmb) if alpha_ind > 0.0 else np.zeros_like(G_bare)
                return solve_eliashberg_kramers(ev_arr, G_bare, w_idx, win, n_part, Z_eff=Z_eff, G_ind=G_ind)

        occ = np.zeros(n_lv, dtype=np.float64)
        rem = float(n_part)
        for i in range(n_lv):
            take = min(2.0, rem)
            occ[i] = take
            rem -= take
            if rem <= 1e-9:
                break
        v_arr = np.sqrt(np.clip(0.5 * occ, 0.0, 1.0))
        u_arr = np.sqrt(np.clip(1.0 - 0.5 * occ, 0.0, 1.0))
        i_h = max(n_part // 2 - 1, 0)
        i_p = min(n_part // 2, n_lv - 1)
        lf = 0.5 * (ev_arr[i_h] + ev_arr[i_p]) if n_part > 0 else 0.0
        eq_arr = np.abs(Z_eff * (ev_arr - lf))
        return occ, u_arr, v_arr, eq_arr, np.zeros(0), 0.0, 0.0, lf

    def solve_bcs_species_v4(
        self, S_2d: np.ndarray, V_2d: np.ndarray,
        W_rho_2d: np.ndarray, W_z_2d: np.ndarray,
        W_rho_3n_2d: np.ndarray, W_z_3n_2d: np.ndarray,
        W_rho_2b_2d: np.ndarray, W_z_2b_2d: np.ndarray,
        rho_q_prev: np.ndarray, n_part: int, gmb_kF: np.ndarray, gmb_gap: np.ndarray,
        mu_mass: float, B3n_2d: Optional[np.ndarray] = None,
        use_bcs: bool = True, e_cut: float = 16.0, compute_tcm: bool = False,
    ) -> Dict[str, Any]:
        """Batched 2D Dirac-HFB species solver with nonlocal 3N Fock kinetic field B_{3N}^q and Eliashberg pairing."""
        self._ensure_basis_cache(mu_mass)
        if compute_tcm:
            self._ensure_tcm_cache(mu_mass)
        hb2_2m = (HBARC ** 2) / (2.0 * mu_mass)
        wup = self.w_flat * (mu_mass + S_2d.ravel() + V_2d.ravel())
        wdn = self.w_flat * (-mu_mass - S_2d.ravel() + V_2d.ravel())
        wr_f = self.w_flat * W_rho_2d.ravel()
        wz_f = self.w_flat * W_z_2d.ravel()
        wB = (self.w_flat * hb2_2m * B3n_2d.ravel()) if B3n_2d is not None else None

        raw_lv = []
        for b_id, blk in enumerate(self._blocks):
            M = blk["M"]
            Gu, Gd, Fu, Fd = blk["G_u"], blk["G_d"], blk["F_u"], blk["F_d"]
            Aru, Ard, Azu, Azd = blk["Ar_u"], blk["Ar_d"], blk["Az_u"], blk["Az_d"]
            H_uu = (Gu * wup[None, :]) @ Gu.T + (Gd * wup[None, :]) @ Gd.T
            if wB is not None:
                dxu, dzu, myu = blk["dxGu"], blk["dzGu"], blk["myGu"]
                dxd, dzd, myd = blk["dxGd"], blk["dzGd"], blk["myGd"]
                H_uu += (dxu * wB[None, :]) @ dxu.T + (dzu * wB[None, :]) @ dzu.T + (myu * wB[None, :]) @ myu.T \
                      + (dxd * wB[None, :]) @ dxd.T + (dzd * wB[None, :]) @ dzd.T + (myd * wB[None, :]) @ myd.T
            M_so = (Gu * wr_f[None, :]) @ Aru.T + (Gd * wr_f[None, :]) @ Ard.T \
                 + (Gu * wz_f[None, :]) @ Azu.T + (Gd * wz_f[None, :]) @ Azd.T
            H_uu += 0.25 * (M_so + M_so.T)
            H_ll = (Fu * wdn[None, :]) @ Fu.T + (Fd * wdn[None, :]) @ Fd.T
            H4 = np.zeros((2 * M, 2 * M))
            H4[:M, :M] = 0.5 * (H_uu + H_uu.T); H4[M:, M:] = 0.5 * (H_ll + H_ll.T)
            H4[:M, M:] = blk["T_kin"]; H4[M:, :M] = blk["T_kin"].T
            Sih = blk["Sih"]
            Ho = Sih @ H4 @ Sih; Ho = 0.5 * (Ho + Ho.T)
            evals, uvecs = eigh(Ho)
            pos = np.where(evals > 0.0)[0]
            ebs = evals[pos] - mu_mass
            n_keep = int(np.searchsorted(ebs, e_cut))
            n_keep = max(n_keep, min(len(pos), 14))
            if n_keep == 0:
                continue
            sel_pos = pos[:n_keep]
            evecs = Sih @ uvecs[:, sel_pos]
            Cu = evecs[:M, :]; Cl = evecs[M:, :]
            gu_m = Cu.T @ Gu; gd_m = Cu.T @ Gd
            fu_m = Cl.T @ Fu; fd_m = Cl.T @ Fd
            up2_m = gu_m * gu_m + gd_m * gd_m
            lo2_m = fu_m * fu_m + fd_m * fd_m
            rv_m = up2_m + lo2_m
            rs_m = up2_m - lo2_m
            for k in range(n_keep):
                raw_lv.append({
                    "E": float(ebs[k]), "Om": blk["Om"], "par": blk["par"], "b_id": b_id,
                    "rv": rv_m[k], "rs": rs_m[k], "gu": gu_m[k], "gd": gd_m[k],
                    "cu": Cu[:, k], "cl": Cl[:, k], "blk": blk,
                })

        raw_lv.sort(key=lambda x: x["E"])
        ev_arr = np.array([x["E"] for x in raw_lv])
        occ, u_arr, v_arr, eq_arr, _, delta_avg, e_pair, lf = self._run_2d_eliashberg_pairing(
            raw_lv, ev_arr, S_2d, rho_q_prev, n_part, gmb_kF, gmb_gap, mu_mass, use_bcs
        )

        rv_tot = np.zeros(self.N_pts); rs_tot = np.zeros(self.N_pts); tau_tot = np.zeros(self.N_pts)
        Jr_tot = np.zeros(self.N_pts); Jz_tot = np.zeros(self.N_pts)
        sp_sum = 0.0
        by_blk: Dict[int, List[Tuple[float, Dict[str, Any]]]] = {}
        for i, lv in enumerate(raw_lv):
            oi = float(occ[i])
            if oi > 1e-10:
                rv_tot += oi * lv["rv"]; rs_tot += oi * lv["rs"]
                sp_sum += oi * lv["E"]
                by_blk.setdefault(lv["b_id"], []).append((oi, lv))

        for b_id, items in by_blk.items():
            blk = self._blocks[b_id]
            w_o = np.array([it_[0] for it_ in items])
            Cu_o = np.column_stack([it_[1]["cu"] for it_ in items])
            Gu_o = np.vstack([it_[1]["gu"] for it_ in items])
            Gd_o = np.vstack([it_[1]["gd"] for it_ in items])
            Aru_o = Cu_o.T @ blk["Ar_u"]; Ard_o = Cu_o.T @ blk["Ar_d"]
            Azu_o = Cu_o.T @ blk["Az_u"]; Azd_o = Cu_o.T @ blk["Az_d"]
            Jr_tot += w_o @ (Gu_o * Aru_o + Gd_o * Ard_o)
            Jz_tot += w_o @ (Gu_o * Azu_o + Gd_o * Azd_o)
            tau_b = (Cu_o.T @ blk["dxGu"]) ** 2 + (Cu_o.T @ blk["dzGu"]) ** 2 + (Cu_o.T @ blk["myGu"]) ** 2 \
                  + (Cu_o.T @ blk["dxGd"]) ** 2 + (Cu_o.T @ blk["dzGd"]) ** 2 + (Cu_o.T @ blk["myGd"]) ** 2
            tau_tot += w_o @ tau_b

        e_so_3n = 0.5 * float(np.sum(self.w_flat * (W_rho_3n_2d.ravel() * Jr_tot + W_z_3n_2d.ravel() * Jz_tot)))
        e_so_2b = 0.5 * float(np.sum(self.w_flat * (W_rho_2b_2d.ravel() * Jr_tot + W_z_2b_2d.ravel() * Jz_tot)))

        if compute_tcm:
            occ_lv = [(occ[i] * 0.5, raw_lv[i]) for i in range(len(raw_lv)) if occ[i] > 1e-4]
            p2_1b, p_ex = self.eval_tcm_from_levels(occ_lv, mu_mass)
        else:
            p2_1b, p_ex = 0.0, 0.0
        for i, lv in enumerate(raw_lv):
            lv["u"] = float(u_arr[i]); lv["v"] = float(v_arr[i]); lv["eq"] = float(eq_arr[i]); lv["occ"] = float(occ[i])

        return {
            "rv": rv_tot.reshape(self.nr, self.nt), "rs": rs_tot.reshape(self.nr, self.nt),
            "tau": tau_tot.reshape(self.nr, self.nt),
            "Jr": Jr_tot.reshape(self.nr, self.nt), "Jz": Jz_tot.reshape(self.nr, self.nt),
            "sp_sum": sp_sum, "e_so_3n": e_so_3n, "e_so_2b": e_so_2b,
            "e_pair": e_pair, "delta_avg": delta_avg, "p2_1b": p2_1b, "p_ex": p_ex,
            "lam_f": lf, "levels": raw_lv,
        }


def make_multipole_kernel_mats(solv: Exact2DDiracHFBSolver, kern: Dict[str, Any]) -> Dict[str, Dict[int, np.ndarray]]:
    r_dd = kern["r_dd"]; bw = float(kern["bw_n"])
    kw = (1.0 / ((math.pi * (bw ** 2)) ** 1.5)) * np.exp(-((r_dd / bw) ** 2))
    return {
        "V": solv.build_multipole_kernels(r_dd, kern["KV_dd"]),
        "D": solv.build_multipole_kernels(r_dd, kern["Dsea_nuc"]),
        "F": solv.build_multipole_kernels(r_dd, kern["Vst_fk"]),
        "tau": solv.build_multipole_kernels(r_dd, kern["V_tau_fk"]),
        "w": solv.build_multipole_kernels(r_dd, kw),
    }


def _solve_nucleus_2d_btir(
    solv: Exact2DDiracHFBSolver, kmats: Dict[str, Any], kern: Dict[str, Any],
    A: int, Z: int, b2_seed: float = 0.0, tensor_fac: float = 2.0,
    use_bcs: bool = True, max_it: int = 180, return_fields: bool = False,
    f3n: Optional[Chiral3N2DFields] = None, law: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Exact 2D axial Dirac-HFB-Fock solver for field-driven BTIR_280 (v4 symmetric g_tau & preserved v3)."""
    if f3n is None:
        f3n = Chiral3N2DFields()
    if law is None:
        law = load_v4_eliashberg_law()

    mu_mass = float(kern["M_N_sol"])
    hb2_2m = (HBARC ** 2) / (2.0 * mu_mass)
    r_ep = float(kern["r_E_p_sol"])
    r2_en = float(kern["r2_E_n_sol"])
    sym_gtau = bool(kern.get("symmetric_gtau", False))

    Z_el, al_el = eval_eliash_params(law, A)
    solv.el_Z = Z_el
    solv.el_alpha = al_el
    solv.el_W = 12.0
    solv.el_unscreen = True
    solv.reset_pair_buf(A)
    use_bcs_eff = bool(use_bcs and (A > 4))

    N_n = A - Z; r, mu, w2d = solv.r, solv.mu, solv.w2d
    R0 = 1.25 * (A ** (1.0 / 3.0))
    P2 = 0.5 * (3.0 * mu ** 2 - 1.0)
    P4 = eval_legendre(4, mu)
    R_th = R0 * (1.0 + b2_seed * math.sqrt(5.0 / (4.0 * math.pi)) * P2)
    prof = 0.13 / (1.0 + np.exp(np.clip((r[:, None] - R_th[None, :]) / 0.55, -40.0, 40.0)))
    rho_n = prof * (N_n / float(np.sum(w2d * prof)))
    rho_p = prof * (Z / float(np.sum(w2d * prof)))
    rs_n = 0.94 * rho_n; rs_p = 0.94 * rho_p; rho_s = rs_n + rs_p
    Jr_n = np.zeros_like(rho_n); Jz_n = np.zeros_like(rho_n)
    Jr_p = np.zeros_like(rho_p); Jz_p = np.zeros_like(rho_p)
    c_tf = 0.6 * ((3.0 * math.pi ** 2) ** (2.0 / 3.0))
    tau_n = 0.97 * c_tf * (rho_n ** (5.0 / 3.0))
    tau_p = 0.97 * c_tf * (rho_p ** (5.0 / 3.0))

    gV_sp, gS_sp, edf_sp = kern["gV_sp"], kern["gS_sp"], kern["edf_sp"]
    gT_sp = kern.get("gtau_sp")
    etau_sp = kern["etau_sp"]
    rhos_so = kern["rhos_so"]
    rho_so_nn_tab = kern["cnn_tot"] - kern["cnn_3n"]
    rho_so_np_tab = kern["cnp_tot"] - kern["cnp_3n"]
    aT_2b = tensor_fac * float(kern["alpha_T_Lsigma"])
    bT_2b = tensor_fac * float(kern["beta_T_Lsigma"])
    j0V = float(kern["j0V"]); j0S = float(kern["j0S"])
    fV = lambda x: (1.0 / j0V) * solv.fold_2d(x, kmats["V"])
    fS = lambda x: (1.0 / j0S) * solv.fold_2d(x, kmats["D"])
    hw_old = 45.0 * (A ** (-1.0 / 3.0)) - 25.0 * (A ** (-2.0 / 3.0))

    dr = 1.0; it_done = 0
    for it in range(max_it):
        it_done = it + 1
        r0 = rho_n + rho_p; r1 = rho_n - rho_p
        rV = np.clip(np.maximum(fV(r0), 0.0), 0.0, 0.37)
        rS = np.clip(np.maximum(fS(r0), 0.0), 0.0, 0.37)
        gV = np.maximum(gV_sp(rV, 0), 0.0); dgV = gV_sp(rV, 1)
        gS = np.maximum(gS_sp(rS, 0), 0.0); dgS = gS_sp(rS, 1)
        SV = solv.fold_2d(gV * r0, kmats["V"])
        SD = solv.fold_2d(gS * rho_s, kmats["D"])
        SF = solv.fold_2d(rho_s, kmats["F"])
        V_0 = gV * SV
        S_0 = gS * SD + SF
        if sym_gtau and gT_sp is not None:
            gT = np.maximum(gT_sp(rV, 0), 0.0); dgT = gT_sp(rV, 1)
            ST = solv.fold_2d(gT * r1, kmats["tau"])
            V_tau = gT * ST
            U_re = fV(dgV * r0 * SV + dgT * r1 * ST) + fS(dgS * rho_s * SD)
        else:
            tr0 = etau_sp(rV, 0); tr1 = etau_sp(rV, 1)
            V_tau = solv.fold_2d(r1, kmats["tau"]) + 2.0 * tr0 * r1
            U_re = fV(dgV * r0 * SV + tr1 * (r1 ** 2)) + fS(dgS * rho_s * SD)
        U_m = fV(edf_sp(rV, 1))
        Vc, e_coul = solv.coulomb_2d(rho_p, Z)

        gr_n, gz_n = solv.grad_2d_cyl(rho_n); gr_p, gz_p = solv.grad_2d_cyl(rho_p)
        r_clip = np.clip(r0, 0.0, 0.16)
        c2b_nn = np.interp(r_clip, rhos_so, rho_so_nn_tab)
        c2b_np = np.interp(r_clip, rhos_so, rho_so_np_tab)

        c3_nn, c3_np, c3_pp, c3_pn = f3n.eval_SO_3N(rho_n, rho_p)
        a3_nn, a3_pp, b3_np = f3n.eval_tensor_3N(rho_n, rho_p)
        a3_nn = 2.0 * a3_nn; a3_pp = 2.0 * a3_pp; b3_np = 2.0 * b3_np
        Bn, Bp, dBn_n, dBn_p, dBp_n, dBp_p = f3n.eval_B3N(rho_n, rho_p)
        fup_n = np.clip(0.5 * (1.0 + rs_n / np.maximum(rho_n, 1e-12)), 0.85, 1.0)
        fup_p = np.clip(0.5 * (1.0 + rs_p / np.maximum(rho_p, 1e-12)), 0.85, 1.0)
        ttf_n = fup_n * c_tf * (np.maximum(rho_n, 0.0) ** (5.0 / 3.0))
        ttf_p = fup_p * c_tf * (np.maximum(rho_p, 0.0) ** (5.0 / 3.0))
        dtn = tau_n - ttf_n; dtp = tau_p - ttf_p
        kfn2 = fup_n * ((3.0 * math.pi ** 2 * np.maximum(rho_n, 0.0)) ** (2.0 / 3.0))
        kfp2 = fup_p * ((3.0 * math.pi ** 2 * np.maximum(rho_p, 0.0)) ** (2.0 / 3.0))
        U_b3n_n = hb2_2m * (dBn_n * dtn + dBp_n * dtp - Bn * kfn2)
        U_b3n_p = hb2_2m * (dBn_p * dtn + dBp_p * dtp - Bp * kfp2)
        e_b3n_d = hb2_2m * (Bn * dtn + Bp * dtp)
        e_nq_d, U_nq_n, U_nq_p = f3n.eval_Enq(rho_n, rho_p)

        Wr_n3 = c3_nn * gr_n + c3_np * gr_p + a3_nn * Jr_n + b3_np * Jr_p
        Wz_n3 = c3_nn * gz_n + c3_np * gz_p + a3_nn * Jz_n + b3_np * Jz_p
        Wr_p3 = c3_pp * gr_p + c3_pn * gr_n + a3_pp * Jr_p + b3_np * Jr_n
        Wz_p3 = c3_pp * gz_p + c3_pn * gz_n + a3_pp * Jz_p + b3_np * Jz_n
        Wr_n2 = c2b_nn * gr_n + c2b_np * gr_p + aT_2b * Jr_n + bT_2b * Jr_p
        Wz_n2 = c2b_nn * gz_n + c2b_np * gz_p + aT_2b * Jz_n + bT_2b * Jz_p
        Wr_p2 = c2b_nn * gr_p + c2b_np * gr_n + aT_2b * Jr_p + bT_2b * Jr_n
        Wz_p2 = c2b_nn * gz_p + c2b_np * gz_n + aT_2b * Jz_p + bT_2b * Jz_n

        sn = solv.solve_bcs_species_v4(
            S_0, V_0 + V_tau + U_re + U_m + U_b3n_n + U_nq_n,
            Wr_n3 + Wr_n2, Wz_n3 + Wz_n2, Wr_n3, Wz_n3, Wr_n2, Wz_n2,
            rho_n, N_n, kern["gmb_kF"], kern["gmb_gap"], mu_mass, B3n_2d=Bn,
            use_bcs=use_bcs_eff, compute_tcm=False,
        )
        sp = solv.solve_bcs_species_v4(
            S_0, V_0 - V_tau + U_re + U_m + Vc + U_b3n_p + U_nq_p,
            Wr_p3 + Wr_p2, Wz_p3 + Wz_p2, Wr_p3, Wz_p3, Wr_p2, Wz_p2,
            rho_p, Z, kern["gmb_kF"], kern["gmb_gap"], mu_mass, B3n_2d=Bp,
            use_bcs=use_bcs_eff, compute_tcm=False,
        )
        sc_n = N_n / max(float(np.sum(w2d * sn["rv"])), 1e-12)
        sc_p = Z / max(float(np.sum(w2d * sp["rv"])), 1e-12)
        rnn = sn["rv"] * sc_n; rpp = sp["rv"] * sc_p
        dr = float(max(np.max(np.abs(rnn - rho_n)), np.max(np.abs(rpp - rho_p))))
        mix = 0.28 if it < 35 else (0.18 if it < 85 else 0.09)
        rho_n = (1.0 - mix) * rho_n + mix * rnn; rho_p = (1.0 - mix) * rho_p + mix * rpp
        rs_n = (1.0 - mix) * rs_n + mix * (sn["rs"] * sc_n); rs_p = (1.0 - mix) * rs_p + mix * (sp["rs"] * sc_p)
        rho_s = rs_n + rs_p
        tau_n = (1.0 - mix) * tau_n + mix * (sn["tau"] * sc_n); tau_p = (1.0 - mix) * tau_p + mix * (sp["tau"] * sc_p)
        Jr_n = (1.0 - mix) * Jr_n + mix * sn["Jr"]; Jz_n = (1.0 - mix) * Jz_n + mix * sn["Jz"]
        Jr_p = (1.0 - mix) * Jr_p + mix * sp["Jr"]; Jz_p = (1.0 - mix) * Jz_p + mix * sp["Jz"]
        if dr < 9.5e-5 and it >= 12:
            break

    solv._ensure_tcm_cache(mu_mass)
    p2n, pexn = solv.eval_tcm_from_levels([(lv["occ"] * 0.5, lv) for lv in sn["levels"] if lv["occ"] > 1e-4], mu_mass)
    p2p, pexp = solv.eval_tcm_from_levels([(lv["occ"] * 0.5, lv) for lv in sp["levels"] if lv["occ"] > 1e-4], mu_mass)
    e_2bv = 0.5 * float(np.sum(w2d * (rho_n + rho_p) * V_0))
    e_2bs = 0.5 * float(np.sum(w2d * rho_s * S_0))
    e_2bt = 0.5 * float(np.sum(w2d * (rho_n - rho_p) * V_tau))
    e_re = float(np.sum(w2d * (rho_n + rho_p) * U_re))
    e_md = float(np.sum(w2d * edf_sp(rV, 0)))
    e_rm = float(np.sum(w2d * (rho_n + rho_p) * U_m)) - e_md
    e_so_sub = (2.0 / 3.0) * (sn["e_so_3n"] + sp["e_so_3n"]) + 0.5 * (sn["e_so_2b"] + sp["e_so_2b"])
    e_b3n_sp = float(np.sum(w2d * (hb2_2m * (Bn * sn["tau"] + Bp * sp["tau"]) + rho_n * U_b3n_n + rho_p * U_b3n_p)))
    e_b3n_sub = (e_b3n_sp - float(np.sum(w2d * e_b3n_d))) + float(np.sum(w2d * (rho_n * U_nq_n + rho_p * U_nq_p - e_nq_d)))
    tcm_exact = ((p2n - pexn) + (p2p - pexp)) / (2.0 * A * mu_mass)
    etot = sn["sp_sum"] + sp["sp_sum"] - (e_2bv + e_2bs + e_2bt) - e_re - e_rm - e_coul - e_so_sub - e_b3n_sub - tcm_exact + sn["e_pair"] + sp["e_pair"]

    rn_rot = solv.compute_exact_jperp2_and_ib(sn["levels"])
    rp_rot = solv.compute_exact_jperp2_and_ib(sp["levels"])
    j2_tot = rn_rot["jperp2"] + rp_rot["jperp2"]
    I_ib = rn_rot["I_IB"] + rp_rot["I_IB"]

    r0_f = rho_n + rho_p
    r2_p = float(np.sum(w2d * rho_p * (r[:, None] ** 2))) / max(Z, 1)
    r2_n = float(np.sum(w2d * rho_n * (r[:, None] ** 2))) / max(N_n, 1)
    r2_m = float(np.sum(w2d * r0_f * (r[:, None] ** 2))) / A
    r_p = math.sqrt(max(r2_p, 0.01)); r_n = math.sqrt(max(r2_n, 0.01))
    r_ch = math.sqrt(max(r2_p + r_ep ** 2 + r2_en * (N_n / max(Z, 1)) + 0.75 * ((HBARC / mu_mass) ** 2), 0.1))
    q20 = float(np.sum(w2d * r0_f * (r[:, None] ** 2) * (2.0 * P2[None, :])))
    q20_p = float(np.sum(w2d * rho_p * (r[:, None] ** 2) * (2.0 * P2[None, :])))
    beta2 = math.sqrt(5.0 * math.pi) / (3.0 * A * ((5.0 / 3.0) * max(r2_m, 0.1))) * q20
    R_eq = math.sqrt((5.0 / 3.0) * max(r2_m, 0.1))
    q40 = float(np.sum(w2d * r0_f * (r[:, None] ** 4) * P4[None, :]))
    beta4 = (4.0 * math.pi / (3.0 * A * (R_eq ** 4))) * q40
    I_rig = (mu_mass / (HBARC ** 2)) * float(np.sum(w2d * r0_f * (r[:, None] ** 2) * (1.0 - 0.5 * (1.0 - mu[None, :] ** 2))))
    damp = 1.0 - math.exp(-j2_tot / 6.0)
    E_rot_IB = -(j2_tot / (2.0 * max(I_ib, 1e-6))) * damp if (j2_tot > 1e-4 and I_ib > 1e-4) else 0.0

    _, wm = np.polynomial.legendre.leggauss(len(mu)); wmu_n = wm / float(np.sum(wm))
    rp_1d = (rho_p * wmu_n[None, :]).sum(axis=1)
    r0_1d = (r0_f * wmu_n[None, :]).sum(axis=1)
    bubble_ratio = float(rp_1d[0]) / max(float(np.max(rp_1d)), 1e-9)

    qs = np.linspace(0.05, 3.2, 320)
    w_r = 4.0 * math.pi * (r ** 2) * solv.wr
    q2_dip_sol = 12.0 / (r_ep ** 2)
    F_ch = ((spherical_jn(0, np.outer(qs, r)) @ (w_r * rp_1d)) / max(Z, 1)) / ((1.0 + (qs ** 2) / q2_dip_sol) ** 2)
    z_idx = np.where(F_ch[:-1] * F_ch[1:] <= 0.0)[0]
    f_zeros = [round(float(qs[zi] + (qs[zi + 1] - qs[zi]) * abs(F_ch[zi]) / max(abs(F_ch[zi]) + abs(F_ch[zi + 1]), 1e-12)), 3) for zi in z_idx[:4]]

    res = {
        "A": A, "Z": Z, "N": N_n, "kernel": kern["name"], "seed_beta2": b2_seed,
        "E_tot": round(etot, 3), "E_rot_IB": round(E_rot_IB, 3), "E_rot_rig": round(E_rot_IB, 3),
        "E_tot_rot": round(etot + E_rot_IB, 3),
        "E_per_A": round(etot / A, 4), "E_per_A_rot": round((etot + E_rot_IB) / A, 4),
        "Tcm_exact": round(tcm_exact, 3), "Tcm_old": round(0.75 * hw_old, 3),
        "r_ch": round(r_ch, 4), "r_p": round(r_p, 4), "r_n": round(r_n, 4), "Delta_r_np": round(r_n - r_p, 4),
        "rho0_center": round(float(r0_1d[0]), 4), "rho_p_bubble_ratio": round(bubble_ratio, 3),
        "max_rp": round(float(rho_p.max()), 4), "max_r0": round(float(r0_f.max()), 4),
        "beta2": round(beta2, 3), "beta4": round(beta4, 3), "Q20": round(q20, 1), "Q20_p": round(q20_p, 1),
        "Dn": round(sn["delta_avg"], 3), "Dp": round(sp["delta_avg"], 3), "e_pair": round(sn["e_pair"] + sp["e_pair"], 3),
        "jperp2": round(j2_tot, 2), "I_IB_MeVinv": round(I_ib, 3), "I_rig_MeVinv": round(I_rig, 3),
        "Fch_zeros_fm_inv": f_zeros, "iters": it_done, "drho": round(dr, 6),
    }
    if return_fields:
        res["_fields"] = {"r": r, "mu": mu, "rho_n": rho_n, "rho_p": rho_p, "rho_s": rho_s}
    return res


def solve_nucleus_2d(
    solv: Exact2DDiracHFBSolver, kmats: Dict[str, Any], kern: Dict[str, Any],
    A: int, Z: int, b2_seed: float = 0.0, tensor_fac: float = 2.0,
    use_bcs: bool = True, max_it: int = 58, return_fields: bool = False,
) -> Dict[str, Any]:
    """Solve any even-even nucleus (A, Z) in exact 2D axial deformed Dirac-HFB."""
    if kern.get("field_driven"):
        return _solve_nucleus_2d_btir(
            solv, kmats, kern, A, Z, b2_seed=b2_seed, tensor_fac=tensor_fac,
            use_bcs=use_bcs, max_it=max(max_it, 180), return_fields=return_fields,
        )

    N_n = A - Z; r, mu, w2d = solv.r, solv.mu, solv.w2d
    R0 = 1.25 * (A ** (1.0 / 3.0))
    P2 = 0.5 * (3.0 * mu ** 2 - 1.0)
    P4 = eval_legendre(4, mu)
    R_th = R0 * (1.0 + b2_seed * math.sqrt(5.0 / (4.0 * math.pi)) * P2)
    prof = 0.13 / (1.0 + np.exp(np.clip((r[:, None] - R_th[None, :]) / 0.55, -40.0, 40.0)))
    rho_n = prof * (N_n / float(np.sum(w2d * prof)))
    rho_p = prof * (Z / float(np.sum(w2d * prof)))
    rho_s = 0.94 * (rho_n + rho_p)
    Jr_n = np.zeros_like(rho_n); Jz_n = np.zeros_like(rho_n)
    Jr_p = np.zeros_like(rho_p); Jz_p = np.zeros_like(rho_p)

    g_sp, edf_sp, etau_sp = kern["g_sp"], kern["edf_sp"], kern["etau_sp"]
    C_nn_fn, C_np_fn = kern["C_nn_fn"], kern["C_np_fn"]
    aT = tensor_fac * float(kern["alpha_T_Lsigma"])
    bT = tensor_fac * float(kern["beta_T_Lsigma"])
    f_so_3n = float(kern.get("f_3n_so", F_SO_3N))
    f_so_rt = 1.0 - f_so_3n
    hw_approx = 45.0 * (A ** (-1.0 / 3.0)) - 25.0 * (A ** (-2.0 / 3.0))
    dr = 1.0; it_done = 0
    for it in range(max_it):
        it_done = it + 1
        r0 = rho_n + rho_p; r1 = rho_n - rho_p
        rc = np.clip(np.maximum(solv.fold_2d(r0, kmats["w"]), 0.0), 0.0, 0.37)
        gV = np.maximum(g_sp(rc, 0), 0.0); dgV = g_sp(rc, 1)
        SV = solv.fold_2d(gV * r0, kmats["V"]); SD = solv.fold_2d(gV * rho_s, kmats["D"]); SF = solv.fold_2d(rho_s, kmats["F"])
        V_0 = gV * SV; S_0 = gV * SD + SF; tr0 = etau_sp(rc, 0); tr1 = etau_sp(rc, 1)
        V_tau = solv.fold_2d(r1, kmats["tau"]) + solv.fold_2d(2.0 * tr0 * r1, kmats["w"])
        U_re = solv.fold_2d(dgV * r0 * SV + dgV * rho_s * SD + tr1 * (r1 ** 2), kmats["w"])
        U_m = solv.fold_2d(edf_sp(rc, 1), kmats["w"]); Vc, e_coul = solv.coulomb_2d(rho_p, Z)
        gr_n, gz_n = solv.grad_2d_cyl(rho_n); gr_p, gz_p = solv.grad_2d_cyl(rho_p)
        Cnn = C_nn_fn(rho_n, rho_p); Cnp = C_np_fn(rho_n, rho_p)
        Cpp = C_nn_fn(rho_p, rho_n); Cpn = C_np_fn(rho_p, rho_n)
        Wr_n_g = Cnn * gr_n + Cnp * gr_p; Wz_n_g = Cnn * gz_n + Cnp * gz_p
        Wr_p_g = Cpp * gr_p + Cpn * gr_n; Wz_p_g = Cpp * gz_p + Cpn * gz_n
        Wr_n_t = aT * Jr_n + bT * Jr_p;   Wz_n_t = aT * Jz_n + bT * Jz_p
        Wr_p_t = aT * Jr_p + bT * Jr_n;   Wz_p_t = aT * Jz_p + bT * Jz_n
        sn = solv.solve_bcs_species(S_0, V_0 + V_tau + U_re + U_m, Wr_n_g + Wr_n_t, Wz_n_g + Wz_n_t,
                                    f_so_3n * Wr_n_g, f_so_3n * Wz_n_g, f_so_rt * Wr_n_g + Wr_n_t, f_so_rt * Wz_n_g + Wz_n_t,
                                    rho_n, N_n, kern["gmb_kF"], kern["gmb_gap"], use_bcs=use_bcs)
        sp = solv.solve_bcs_species(S_0, V_0 - V_tau + U_re + U_m + Vc, Wr_p_g + Wr_p_t, Wz_p_g + Wz_p_t,
                                    f_so_3n * Wr_p_g, f_so_3n * Wz_p_g, f_so_rt * Wr_p_g + Wr_p_t, f_so_rt * Wz_p_g + Wz_p_t,
                                    rho_p, Z, kern["gmb_kF"], kern["gmb_gap"], use_bcs=use_bcs)
        rnn = sn["rv"] * (N_n / max(float(np.sum(w2d * sn["rv"])), 1e-12))
        rpp = sp["rv"] * (Z / max(float(np.sum(w2d * sp["rv"])), 1e-12))
        dr = float(max(np.max(np.abs(rnn - rho_n)), np.max(np.abs(rpp - rho_p))))
        mix = 0.30
        rho_n = (1.0 - mix) * rho_n + mix * rnn; rho_p = (1.0 - mix) * rho_p + mix * rpp
        rho_s = (1.0 - mix) * rho_s + mix * (sn["rs"] + sp["rs"])
        Jr_n = (1.0 - mix) * Jr_n + mix * sn["Jr"]; Jz_n = (1.0 - mix) * Jz_n + mix * sn["Jz"]
        Jr_p = (1.0 - mix) * Jr_p + mix * sp["Jr"]; Jz_p = (1.0 - mix) * Jz_p + mix * sp["Jz"]
        if dr < 1.8e-4 and it >= 10:
            break

    e_2bv = 0.5 * float(np.sum(w2d * (rho_n + rho_p) * V_0)); e_2bs = 0.5 * float(np.sum(w2d * rho_s * S_0))
    e_2bt = 0.5 * float(np.sum(w2d * (rho_n - rho_p) * V_tau)); e_re = float(np.sum(w2d * (rho_n + rho_p) * U_re))
    e_md = float(np.sum(w2d * edf_sp(rc, 0))); e_rm = float(np.sum(w2d * (rho_n + rho_p) * U_m)) - e_md
    e_so_sub = (2.0 / 3.0) * (sn["e_so_3n"] + sp["e_so_3n"]) + 0.5 * (sn["e_so_2b"] + sp["e_so_2b"])
    etot = sn["sp_sum"] + sp["sp_sum"] - (e_2bv + e_2bs + e_2bt) - e_re - e_rm - e_coul - e_so_sub - 0.75 * hw_approx + sn["e_pair"] + sp["e_pair"]

    r0_f = rho_n + rho_p
    r2_p = float(np.sum(w2d * rho_p * (r[:, None] ** 2))) / max(Z, 1)
    r2_n = float(np.sum(w2d * rho_n * (r[:, None] ** 2))) / max(N_n, 1)
    r2_m = float(np.sum(w2d * r0_f * (r[:, None] ** 2))) / A
    r_p = math.sqrt(max(r2_p, 0.01)); r_n = math.sqrt(max(r2_n, 0.01))
    r_ch = math.sqrt(max(r2_p + 0.840 ** 2 - 0.116 * (N_n / max(Z, 1)), 0.1))
    q20 = float(np.sum(w2d * r0_f * (r[:, None] ** 2) * (2.0 * P2[None, :])))
    beta2 = math.sqrt(5.0 * math.pi) / (3.0 * A * ((5.0 / 3.0) * max(r2_m, 0.1))) * q20
    R_eq = math.sqrt((5.0 / 3.0) * max(r2_m, 0.1))
    q40 = float(np.sum(w2d * r0_f * (r[:, None] ** 4) * P4[None, :]))
    beta4 = (4.0 * math.pi / (3.0 * A * (R_eq ** 4))) * q40
    jperp2 = sn["jperp2"] + sp["jperp2"]
    I_rig = (M_N / (HBARC ** 2)) * float(np.sum(w2d * r0_f * (r[:, None] ** 2) * (1.0 - 0.5 * (1.0 - mu[None, :] ** 2))))
    E_rot = -jperp2 / (2.0 * max(I_rig, 1e-6)) if abs(beta2) > 0.05 else 0.0

    _, wm = np.polynomial.legendre.leggauss(len(mu)); wmu_n = wm / float(np.sum(wm))
    rp_1d = (rho_p * wmu_n[None, :]).sum(axis=1)
    r0_1d = (r0_f * wmu_n[None, :]).sum(axis=1)
    bubble_ratio = float(rp_1d[0]) / max(float(np.max(rp_1d)), 1e-9)

    qs = np.linspace(0.05, 3.2, 320)
    w_r = 4.0 * math.pi * (r ** 2) * solv.wr
    F_ch = ((spherical_jn(0, np.outer(qs, r)) @ (w_r * rp_1d)) / max(Z, 1)) / ((1.0 + (qs ** 2) / 18.235) ** 2)
    z_idx = np.where(F_ch[:-1] * F_ch[1:] <= 0.0)[0]
    f_zeros = [round(float(qs[zi] + (qs[zi + 1] - qs[zi]) * abs(F_ch[zi]) / max(abs(F_ch[zi]) + abs(F_ch[zi + 1]), 1e-12)), 3) for zi in z_idx[:4]]

    res = {
        "A": A, "Z": Z, "N": N_n, "kernel": kern["name"], "seed_beta2": b2_seed,
        "E_tot": round(etot, 3), "E_rot_rig": round(E_rot, 3), "E_tot_rot": round(etot + E_rot, 3),
        "E_per_A": round(etot / A, 4), "E_per_A_rot": round((etot + E_rot) / A, 4),
        "r_ch": round(r_ch, 4), "r_p": round(r_p, 4), "r_n": round(r_n, 4), "Delta_r_np": round(r_n - r_p, 4),
        "rho0_center": round(float(r0_1d[0]), 4), "rho_p_bubble_ratio": round(bubble_ratio, 3),
        "beta2": round(beta2, 3), "beta4": round(beta4, 3), "Q20": round(q20, 1),
        "Dn": round(sn["delta_avg"], 3), "Dp": round(sp["delta_avg"], 3), "e_pair": round(sn["e_pair"] + sp["e_pair"], 3),
        "Fch_zeros_fm_inv": f_zeros, "iters": it_done, "drho": round(dr, 6),
    }
    if return_fields:
        res["_fields"] = {"r": r, "mu": mu, "rho_n": rho_n, "rho_p": rho_p, "rho_s": rho_s}
    return res


def solve_fission_2d(
    solv: Exact2DDiracHFBSolver, kmats: Dict[str, Any], kern: Dict[str, Any],
    A: int, Z: int, q2_targets: List[float], tensor_fac: float = 2.0, max_it: int = 44,
) -> List[Dict[str, Any]]:
    """Compute a 2D axial constrained quadrupole fission curve Q_20 -> E(Q_20)."""
    N_n = A - Z; r, mu, w2d = solv.r, solv.mu, solv.w2d
    P2 = 0.5 * (3.0 * mu ** 2 - 1.0)
    q_op = 2.0 * (r[:, None] ** 2) * P2[None, :]
    fd = bool(kern.get("field_driven", False))
    sym_gtau = bool(kern.get("symmetric_gtau", False))
    gV_sp, gS_sp = kern["gV_sp"], kern["gS_sp"]
    edf_sp, etau_sp = kern["edf_sp"], kern["etau_sp"]
    gT_sp = kern.get("gtau_sp")
    C_nn_fn, C_np_fn = kern["C_nn_fn"], kern["C_np_fn"]
    aT = tensor_fac * float(kern["alpha_T_Lsigma"]); bT = tensor_fac * float(kern["beta_T_Lsigma"])
    f_so_3n = float(kern.get("f_3n_so", F_SO_3N)); f_so_rt = 1.0 - f_so_3n
    hw_approx = 45.0 * (A ** (-1.0 / 3.0)) - 25.0 * (A ** (-2.0 / 3.0))
    R0 = 1.25 * (A ** (1.0 / 3.0))
    fV = (lambda x: (1.0 / float(kern["j0V"])) * solv.fold_2d(x, kmats["V"])) if fd else None
    fS = (lambda x: (1.0 / float(kern["j0S"])) * solv.fold_2d(x, kmats["D"])) if fd else None
    rows = []
    rho_n = rho_p = rho_s = Jr_n = Jz_n = Jr_p = Jz_p = None
    for q_tgt in q2_targets:
        b2_guess = max(-0.20, min(0.85, (q_tgt / (2.0 * A * 0.6 * R0 ** 2)) * (math.sqrt(5.0 * math.pi) / 3.0)))
        if rho_n is None:
            R_th = R0 * (1.0 + b2_guess * math.sqrt(5.0 / (4.0 * math.pi)) * P2)
            prof = 0.13 / (1.0 + np.exp(np.clip((r[:, None] - R_th[None, :]) / 0.55, -40.0, 40.0)))
            rho_n = prof * (N_n / float(np.sum(w2d * prof)))
            rho_p = prof * (Z / float(np.sum(w2d * prof)))
            rho_s = 0.94 * (rho_n + rho_p)
            Jr_n = np.zeros_like(rho_n); Jz_n = np.zeros_like(rho_n)
            Jr_p = np.zeros_like(rho_p); Jz_p = np.zeros_like(rho_p)
        lam_q = 0.0; c_q = 0.09 / (A * (R0 ** 2)); dr = 1.0
        for it in range(max_it):
            r0 = rho_n + rho_p; r1 = rho_n - rho_p
            q_cur = float(np.sum(w2d * q_op * r0))
            lam_q = 0.5 * lam_q + 0.5 * (lam_q + c_q * (q_cur - q_tgt))
            V_con = lam_q * q_op
            if fd:
                rV = np.clip(np.maximum(fV(r0), 0.0), 0.0, 0.37)
                rS = np.clip(np.maximum(fS(r0), 0.0), 0.0, 0.37)
                gV = np.maximum(gV_sp(rV, 0), 0.0); dgV = gV_sp(rV, 1)
                gS = np.maximum(gS_sp(rS, 0), 0.0); dgS = gS_sp(rS, 1)
                SV = solv.fold_2d(gV * r0, kmats["V"]); SD = solv.fold_2d(gS * rho_s, kmats["D"]); SF = solv.fold_2d(rho_s, kmats["F"])
                V_0 = gV * SV; S_0 = gS * SD + SF
                if sym_gtau and gT_sp is not None:
                    gT = np.maximum(gT_sp(rV, 0), 0.0); dgT = gT_sp(rV, 1)
                    ST = solv.fold_2d(gT * r1, kmats["tau"])
                    V_tau = gT * ST
                    U_re = fV(dgV * r0 * SV + dgT * r1 * ST) + fS(dgS * rho_s * SD)
                else:
                    tr0 = etau_sp(rV, 0); tr1 = etau_sp(rV, 1)
                    V_tau = solv.fold_2d(r1, kmats["tau"]) + 2.0 * tr0 * r1
                    U_re = fV(dgV * r0 * SV + tr1 * (r1 ** 2)) + fS(dgS * rho_s * SD)
                U_m = fV(edf_sp(rV, 1))
                rc = rV
            else:
                rc = np.clip(np.maximum(solv.fold_2d(r0, kmats["w"]), 0.0), 0.0, 0.37)
                gV = np.maximum(gV_sp(rc, 0), 0.0); dgV = gV_sp(rc, 1)
                SV = solv.fold_2d(gV * r0, kmats["V"]); SD = solv.fold_2d(gV * rho_s, kmats["D"]); SF = solv.fold_2d(rho_s, kmats["F"])
                V_0 = gV * SV; S_0 = gV * SD + SF; tr0 = etau_sp(rc, 0); tr1 = etau_sp(rc, 1)
                V_tau = solv.fold_2d(r1, kmats["tau"]) + solv.fold_2d(2.0 * tr0 * r1, kmats["w"])
                U_re = solv.fold_2d(dgV * r0 * SV + dgV * rho_s * SD + tr1 * (r1 ** 2), kmats["w"])
                U_m = solv.fold_2d(edf_sp(rc, 1), kmats["w"])
            Vc, e_coul = solv.coulomb_2d(rho_p, Z)
            gr_n, gz_n = solv.grad_2d_cyl(rho_n); gr_p, gz_p = solv.grad_2d_cyl(rho_p)
            Cnn = C_nn_fn(rho_n, rho_p); Cnp = C_np_fn(rho_n, rho_p)
            Cpp = C_nn_fn(rho_p, rho_n); Cpn = C_np_fn(rho_p, rho_n)
            Wr_n_g = Cnn * gr_n + Cnp * gr_p; Wz_n_g = Cnn * gz_n + Cnp * gz_p
            Wr_p_g = Cpp * gr_p + Cpn * gr_n; Wz_p_g = Cpp * gz_p + Cpn * gz_n
            Wr_n_t = aT * Jr_n + bT * Jr_p;   Wz_n_t = aT * Jz_n + bT * Jz_p
            Wr_p_t = aT * Jr_p + bT * Jr_n;   Wz_p_t = aT * Jz_p + bT * Jz_n
            sn = solv.solve_bcs_species(S_0, V_0 + V_tau + U_re + U_m + V_con, Wr_n_g + Wr_n_t, Wz_n_g + Wz_n_t,
                                        f_so_3n * Wr_n_g, f_so_3n * Wz_n_g, f_so_rt * Wr_n_g + Wr_n_t, f_so_rt * Wz_n_g + Wz_n_t,
                                        rho_n, N_n, kern["gmb_kF"], kern["gmb_gap"], use_bcs=True)
            sp = solv.solve_bcs_species(S_0, V_0 - V_tau + U_re + U_m + Vc + V_con, Wr_p_g + Wr_p_t, Wz_p_g + Wz_p_t,
                                        f_so_3n * Wr_p_g, f_so_3n * Wz_p_g, f_so_rt * Wr_p_g + Wr_p_t, f_so_rt * Wz_p_g + Wz_p_t,
                                        rho_p, Z, kern["gmb_kF"], kern["gmb_gap"], use_bcs=True)
            rnn = sn["rv"] * (N_n / max(float(np.sum(w2d * sn["rv"])), 1e-12))
            rpp = sp["rv"] * (Z / max(float(np.sum(w2d * sp["rv"])), 1e-12))
            dr = float(max(np.max(np.abs(rnn - rho_n)), np.max(np.abs(rpp - rho_p))))
            mix = 0.28
            rho_n = (1.0 - mix) * rho_n + mix * rnn; rho_p = (1.0 - mix) * rho_p + mix * rpp
            rho_s = (1.0 - mix) * rho_s + mix * (sn["rs"] + sp["rs"])
            Jr_n = (1.0 - mix) * Jr_n + mix * sn["Jr"]; Jz_n = (1.0 - mix) * Jz_n + mix * sn["Jz"]
            Jr_p = (1.0 - mix) * Jr_p + mix * sp["Jr"]; Jz_p = (1.0 - mix) * Jz_p + mix * sp["Jz"]
            if dr < 4e-4 and it >= 12:
                break
        r0_f = rho_n + rho_p; q_fin = float(np.sum(w2d * q_op * r0_f))
        e_2bv = 0.5 * float(np.sum(w2d * r0_f * V_0)); e_2bs = 0.5 * float(np.sum(w2d * rho_s * S_0))
        e_2bt = 0.5 * float(np.sum(w2d * (rho_n - rho_p) * V_tau)); e_re = float(np.sum(w2d * r0_f * U_re))
        e_md = float(np.sum(w2d * edf_sp(rc, 0))); e_rm = float(np.sum(w2d * r0_f * U_m)) - e_md
        e_so_sub = (2.0 / 3.0) * (sn["e_so_3n"] + sp["e_so_3n"]) + 0.5 * (sn["e_so_2b"] + sp["e_so_2b"])
        etot = sn["sp_sum"] + sp["sp_sum"] - (e_2bv + e_2bs + e_2bt) - e_re - e_rm - e_coul - e_so_sub - lam_q * q_fin - 0.75 * hw_approx + sn["e_pair"] + sp["e_pair"]
        r2_m = float(np.sum(w2d * r0_f * (r[:, None] ** 2))) / A
        b2_fin = math.sqrt(5.0 * math.pi) / (3.0 * A * ((5.0 / 3.0) * max(r2_m, 0.1))) * q_fin
        rows.append({"Q20_target": q_tgt, "Q20": round(q_fin, 1), "beta2": round(b2_fin, 3), "E_tot": round(etot, 3), "drho": round(dr, 5)})
    e_min = min(r_["E_tot"] for r_ in rows)
    for r_ in rows:
        r_["dE_MeV"] = round(r_["E_tot"] - e_min, 3)
    return rows
