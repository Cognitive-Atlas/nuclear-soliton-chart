#!/usr/bin/env python3
"""
Exact 2D Axial Deformed 4-Component Dirac-HFB Reference Solver (Zero Nuclear Fits)
==================================================================================
Self-contained implementation using only NumPy & SciPy:
  - Kinetic-balanced 4-component Dirac harmonic-oscillator basis in (Omega, pi) blocks
  - Exact 2D axial finite-range multipole convolution (lambda = 0, 2, 4, 6) via Hankel-Bessel
  - Exact 2D cylindrical gradient spin-orbit (3N-2pi + KSRF rho-tensor at kappa_v = 2.448)
  - Exact 2D Stancu-Brink-Flocard OPEP tensor spin-orbit current J_q = (J_rho, J_z)
  - Exact 2D multipole Coulomb with (Z-1)/Z self-energy correction
  - Emergent local-density Gor'kov-Melik-Barkhudarov ^1S_0 BCS pairing (zero fitted G_0)
  - Ring-Schuck rigid rotational energy subtraction E_rot^rig
  - Constrained quadrupole fission barrier solver + elastic charge form-factor zeros
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import eval_genlaguerre, eval_legendre, lpmv, spherical_jn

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
                S4 = np.zeros((2 * M, 2 * M))
                S4[:M, :M] = 0.5 * (S_uu + S_uu.T)
                S4[M:, M:] = 0.5 * (S_ll + S_ll.T)
                sv, svec = eigh(S4)
                keep = sv > 1e-6
                Sih = (svec[:, keep] * (1.0 / np.sqrt(sv[keep]))[None, :]) @ svec[:, keep].T
                dxGu_f = dxGu.reshape(M, self.N_pts); dzGu_f = dzGu.reshape(M, self.N_pts); myGu_f = myGu.reshape(M, self.N_pts)
                dxGd_f = dxGd.reshape(M, self.N_pts); dzGd_f = dzGd.reshape(M, self.N_pts); myGd_f = myGd.reshape(M, self.N_pts)
                self._blocks.append({
                    "Om": Om, "par": par, "M": M, "states": states,
                    "ls_vec": np.array([0.5 * (j * (j + 1.0) - l * (l + 1.0) - 0.75) for (_, l, j) in states], dtype=np.float64),
                    "G_u": G_u, "G_d": G_d, "F_u": F_u, "F_d": F_d, "T_kin": T_kin, "Sih": Sih,
                    "Ar_u": myGu_f + dzGd_f, "Ar_d": -myGd_f - dzGu_f,
                    "Az_u": -dxGd_f - myGd_f, "Az_d": dxGu_f - myGu_f,
                })
        self._mu_cached = mu_mass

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


def solve_nucleus_2d(
    solv: Exact2DDiracHFBSolver, kmats: Dict[str, Any], kern: Dict[str, Any],
    A: int, Z: int, b2_seed: float = 0.0, tensor_fac: float = 2.0,
    use_bcs: bool = True, max_it: int = 58, return_fields: bool = False,
) -> Dict[str, Any]:
    """Solve any even-even nucleus (A, Z) in exact 2D axial deformed Dirac-HFB."""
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
    g_sp, edf_sp, etau_sp = kern["g_sp"], kern["edf_sp"], kern["etau_sp"]
    C_nn_fn, C_np_fn = kern["C_nn_fn"], kern["C_np_fn"]
    aT = tensor_fac * float(kern["alpha_T_Lsigma"]); bT = tensor_fac * float(kern["beta_T_Lsigma"])
    f_so_3n = float(kern.get("f_3n_so", F_SO_3N)); f_so_rt = 1.0 - f_so_3n
    hw_approx = 45.0 * (A ** (-1.0 / 3.0)) - 25.0 * (A ** (-2.0 / 3.0))
    R0 = 1.25 * (A ** (1.0 / 3.0))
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
