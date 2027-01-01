#!/usr/bin/env python3
"""
Clean-Room Chiral 3N_{2pi} Fock Fields, Nambu-Gor'kov / Eliashberg Surface-Phonon Pairing,
and Soliton Delta-Hole Lorentz-Lorenz Screening (MIT License).

Zero nuclear fit parameters — operates solely on the self-contained microscopic tables
archived under `data/fock_so/`, `data/pairing_soler/`, and `data/kernels/`.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from .kernel_io import HBARC, REPO_ROOT

MN_SOL_DEFAULT = 940.98
HB2_2M_SOL = (HBARC ** 2) / (2.0 * MN_SOL_DEFAULT)
GMB_FAC = (4.0 * math.e) ** (-1.0 / 3.0)  # Exact infinite-matter GMB screening factor (0.451002)

DEFAULT_3N_TABLES = REPO_ROOT / "data" / "fock_so" / "chiral_3n_isospin_tables_BTIR280.json"
DEFAULT_RPA_V4_JSON = REPO_ROOT / "data" / "pairing_soler" / "rpa_delta_hole_and_Sv1_BTIR280_v4.json"
DEFAULT_FPI_JSON = REPO_ROOT / "data" / "kernels" / "soliton_fpi_formfactor_BTIR280.json"


class Chiral3N2DFields:
    """Charge-symmetric 2D (rho_n, rho_p) interpolators for chiral 3N_{2pi} Fock B_{3N}^q, C_LS^{qq'}, tensor, and non-quadratic E3."""

    def __init__(self, tab_path: pathlib.Path = DEFAULT_3N_TABLES):
        d = json.loads(pathlib.Path(tab_path).read_text(encoding="utf-8"))
        # 1) Fock grid (rho_f, delta_f)
        rf = [0.0] + [float(x) for x in d["meta"]["rho_grid_fock"]]
        df = [float(x) for x in d["meta"]["del_grid_fock"]]
        n_rf, n_df = len(rf), len(df)
        B_n = np.zeros((n_rf, n_df))
        B_p = np.zeros((n_rf, n_df))
        E_nq = np.zeros((n_rf, n_df))

        by_rd = {(round(r["rho"], 4), round(r["delta"], 4)): r for r in d["fock_table"]}
        for ir, rv in enumerate(rf[1:], start=1):
            e_s = by_rd[(round(rv, 4), 0.0)]["E3_MeV"]
            e_p = by_rd[(round(rv, 4), 1.0)]["E3_MeV"]
            for id_, dv in enumerate(df):
                rec = by_rd[(round(rv, 4), round(dv, 4))]
                B_n[ir, id_] = rec["B3N_n"]
                B_p[ir, id_] = rec["B3N_p"]
                e_quad = e_s + (e_p - e_s) * (dv ** 2)
                E_nq[ir, id_] = rv * (rec["E3_MeV"] - e_quad)

        self.rf_max = rf[-1]
        self.ip_Bn = RegularGridInterpolator((rf, df), B_n, bounds_error=False, fill_value=None)
        self.ip_Bp = RegularGridInterpolator((rf, df), B_p, bounds_error=False, fill_value=None)
        self.ip_Enq = RegularGridInterpolator((rf, df), E_nq, bounds_error=False, fill_value=None)

        # 2) Spin-orbit & tensor grid (rho_s, delta_s)
        rs = [0.0] + [float(x) for x in d["meta"]["rho_grid_soten"]]
        ds = [float(x) for x in d["meta"]["del_grid_soten"]]
        n_rs, n_ds = len(rs), len(ds)
        C_nn = np.zeros((n_rs, n_ds))
        C_pp = np.zeros((n_rs, n_ds))
        C_np = np.zeros((n_rs, n_ds))
        C_pn = np.zeros((n_rs, n_ds))
        aT_nn = np.zeros((n_rs, n_ds))
        aT_pp = np.zeros((n_rs, n_ds))
        bT_np = np.zeros((n_rs, n_ds))
        by_st = {(round(r["rho"], 4), round(r["delta"], 4)): r for r in d["so_ten_table"]}
        for ir, rv in enumerate(rs[1:], start=1):
            for id_, dv in enumerate(ds):
                rec = by_st[(round(rv, 4), round(dv, 4))]
                C_nn[ir, id_] = rec["C_LS_nn"]
                C_pp[ir, id_] = rec["C_LS_pp"]
                C_np[ir, id_] = rec["C_LS_np"]
                C_pn[ir, id_] = rec["C_LS_pn"]
                aT_nn[ir, id_] = rec["alpha_T_nn"]
                aT_pp[ir, id_] = rec["alpha_T_pp"]
                bT_np[ir, id_] = rec["beta_T_np"]

        self.rs_max = rs[-1]
        self.ip_Cnn = RegularGridInterpolator((rs, ds), C_nn, bounds_error=False, fill_value=None)
        self.ip_Cpp = RegularGridInterpolator((rs, ds), C_pp, bounds_error=False, fill_value=None)
        self.ip_Cnp = RegularGridInterpolator((rs, ds), C_np, bounds_error=False, fill_value=None)
        self.ip_Cpn = RegularGridInterpolator((rs, ds), C_pn, bounds_error=False, fill_value=None)
        self.ip_aTnn = RegularGridInterpolator((rs, ds), aT_nn, bounds_error=False, fill_value=None)
        self.ip_aTpp = RegularGridInterpolator((rs, ds), aT_pp, bounds_error=False, fill_value=None)
        self.ip_bTnp = RegularGridInterpolator((rs, ds), bT_np, bounds_error=False, fill_value=None)

    def _pts(self, rn, rp, rmax: float):
        rn_a = np.maximum(np.asarray(rn, dtype=np.float64), 0.0)
        rp_a = np.maximum(np.asarray(rp, dtype=np.float64), 0.0)
        r0 = rn_a + rp_a
        delta = np.where(r0 > 1e-12, (rn_a - rp_a) / np.maximum(r0, 1e-12), 0.0)
        r_cl = np.clip(r0, 0.0, rmax)
        ad = np.clip(np.abs(delta), 0.0, 1.0)
        pts = np.stack([r_cl.ravel(), ad.ravel()], axis=-1)
        return pts, (delta >= 0.0).ravel(), rn_a.shape

    def eval_B3N(self, rn, rp):
        """Return (B_n, B_p, dBn_drn, dBn_drp, dBp_drn, dBp_drp) using exact charge symmetry."""
        pts, pos, shp = self._pts(rn, rp, self.rf_max)
        bn_p = self.ip_Bn(pts)
        bp_p = self.ip_Bp(pts)
        Bn = np.where(pos, bn_p, bp_p).reshape(shp)
        Bp = np.where(pos, bp_p, bn_p).reshape(shp)
        eps = 1e-4
        rn_a = np.maximum(np.asarray(rn, dtype=np.float64), 0.0)
        rp_a = np.maximum(np.asarray(rp, dtype=np.float64), 0.0)

        def raw_B(a, b):
            p_, ps_, sh_ = self._pts(a, b, self.rf_max)
            x1 = self.ip_Bn(p_)
            x2 = self.ip_Bp(p_)
            return np.where(ps_, x1, x2).reshape(sh_), np.where(ps_, x2, x1).reshape(sh_)

        Bnp_n, Bpp_n = raw_B(rn_a + eps, rp_a)
        Bnm_n, Bpm_n = raw_B(np.maximum(rn_a - eps, 0.0), rp_a)
        dn = np.maximum((rn_a + eps) - np.maximum(rn_a - eps, 0.0), 1e-8)
        dBn_drn = (Bnp_n - Bnm_n) / dn
        dBp_drn = (Bpp_n - Bpm_n) / dn

        Bnp_p, Bpp_p = raw_B(rn_a, rp_a + eps)
        Bnm_p, Bpm_p = raw_B(rn_a, np.maximum(rp_a - eps, 0.0))
        dp = np.maximum((rp_a + eps) - np.maximum(rp_a - eps, 0.0), 1e-8)
        dBn_drp = (Bnp_p - Bnm_p) / dp
        dBp_drp = (Bpp_p - Bpm_p) / dp
        return Bn, Bp, dBn_drn, dBn_drp, dBp_drn, dBp_drp

    def eval_Enq(self, rn, rp):
        """Return (E_nq_dens, U_nq_n, U_nq_p) [MeV/fm^3, MeV, MeV]."""
        pts, _, shp = self._pts(rn, rp, self.rf_max)
        e0 = self.ip_Enq(pts).reshape(shp)
        eps = 1e-4
        rn_a = np.maximum(np.asarray(rn, dtype=np.float64), 0.0)
        rp_a = np.maximum(np.asarray(rp, dtype=np.float64), 0.0)
        ep_n = self.ip_Enq(self._pts(rn_a + eps, rp_a, self.rf_max)[0]).reshape(shp)
        em_n = self.ip_Enq(self._pts(np.maximum(rn_a - eps, 0.0), rp_a, self.rf_max)[0]).reshape(shp)
        Un = (ep_n - em_n) / np.maximum((rn_a + eps) - np.maximum(rn_a - eps, 0.0), 1e-8)
        ep_p = self.ip_Enq(self._pts(rn_a, rp_a + eps, self.rf_max)[0]).reshape(shp)
        em_p = self.ip_Enq(self._pts(rn_a, np.maximum(rp_a - eps, 0.0), self.rf_max)[0]).reshape(shp)
        Up = (ep_p - em_p) / np.maximum((rp_a + eps) - np.maximum(rp_a - eps, 0.0), 1e-8)
        return e0, Un, Up

    def eval_SO_3N(self, rn, rp):
        """Return (C_nn, C_np, C_pp, C_pn) [MeV fm^5] with exact charge symmetry."""
        pts, pos, shp = self._pts(rn, rp, self.rs_max)
        cn = self.ip_Cnn(pts)
        cp = self.ip_Cpp(pts)
        cnp = self.ip_Cnp(pts)
        cpn = self.ip_Cpn(pts)
        return (
            np.where(pos, cn, cp).reshape(shp),
            np.where(pos, cnp, cpn).reshape(shp),
            np.where(pos, cp, cn).reshape(shp),
            np.where(pos, cpn, cnp).reshape(shp),
        )

    def eval_tensor_3N(self, rn, rp):
        """Return (alpha_T_nn, alpha_T_pp, beta_T_np) [MeV fm^5]."""
        pts, pos, shp = self._pts(rn, rp, self.rs_max)
        an = self.ip_aTnn(pts)
        ap = self.ip_aTpp(pts)
        b = self.ip_bTnp(pts)
        return (
            np.where(pos, an, ap).reshape(shp),
            np.where(pos, ap, an).reshape(shp),
            b.reshape(shp),
        )

    def verify_charge_symmetry(self) -> float:
        """Verify exact neutron-proton charge symmetry to < 1e-12."""
        rn_t = np.array([0.09, 0.03, 0.12])
        rp_t = np.array([0.05, 0.08, 0.02])
        c_nn1, c_np1, c_pp1, c_pn1 = self.eval_SO_3N(rn_t, rp_t)
        c_nn2, c_np2, c_pp2, c_pn2 = self.eval_SO_3N(rp_t, rn_t)
        err = max(float(np.max(np.abs(c_nn1 - c_pp2))), float(np.max(np.abs(c_np1 - c_pn2))))
        Bn1, Bp1, *_ = self.eval_B3N(rn_t, rp_t)
        Bn2, Bp2, *_ = self.eval_B3N(rp_t, rn_t)
        err = max(err, float(np.max(np.abs(Bn1 - Bp2))))
        assert err < 1e-12, f"U_CHARGE_SYM_3N failed: {err}"
        return err


def load_v4_eliashberg_law(rpa_json: pathlib.Path = DEFAULT_RPA_V4_JSON) -> Dict[str, Any]:
    """Load the zero-fit 6-core RPA+Eliashberg surface-phonon pairing law (40Ca, 48Ca, 90Zr, 132Sn, 208Pb, 298Fl)."""
    d = json.loads(pathlib.Path(rpa_json).read_text(encoding="utf-8"))
    anchors_7 = d["sv1_calibration"]["anchors_bh_7"]
    anchors_6 = [a for a in anchors_7 if a["core"] != "56Ni"]
    return {"variant_key": "v4_Eliash_BH_6core", "anchors": anchors_6}


def eval_eliash_params(law: Dict[str, Any], A: int) -> Tuple[float, float]:
    """Piecewise-linear interpolation of (Z_eff(A), alpha_ind(A)) in A^{1/3}, clamped at endpoint anchors."""
    pts = law["anchors"]
    xs = np.array([p["A13"] for p in pts], dtype=np.float64)
    zs = np.array([p["Z_med"] for p in pts], dtype=np.float64)
    as_ = np.array([p["alpha_med"] for p in pts], dtype=np.float64)
    a13 = float(A ** (1.0 / 3.0))
    return float(np.interp(a13, xs, zs)), float(np.interp(a13, xs, as_))


def solve_eliashberg_kramers(
    ev_arr: np.ndarray,
    G_bare: np.ndarray,
    w_idx: np.ndarray,
    win_mask: np.ndarray,
    n_part: int,
    Z_eff: float = 1.0,
    G_ind: Optional[np.ndarray] = None,
    n_iter: int = 85,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """
    Exact variational Nambu-Gor'kov Eliashberg solver for Kramers pairs:
      tilde_xi_k = Z_eff * (e_k - lam)
      E_k        = sqrt(tilde_xi_k^2 + Delta_k^2)
      Delta_k    = Z_eff^2 * sum_l (G_bare_kl + G_ind_kl) * Delta_l / (2 E_l)
      E_pair^var = -(0.5 / Z_eff) * sum_k Delta_k^2 / E_k
    """
    n_lv = len(ev_arr)
    occ = np.zeros(n_lv, dtype=np.float64)
    u_arr = np.ones(n_lv, dtype=np.float64)
    v_arr = np.zeros(n_lv, dtype=np.float64)
    eq_arr = np.zeros(n_lv, dtype=np.float64)

    ew = ev_arr[w_idx]
    G_sum = G_bare if G_ind is None else (G_bare + G_ind)
    G_eff = (Z_eff * Z_eff) * G_sum
    Dv = np.full(len(w_idx), 0.75, dtype=np.float64)
    lf = float(ev_arr[min(n_part // 2, n_lv - 1)])

    lo_b = float(np.min(ev_arr) - 18.0)
    hi_b = float(np.max(ev_arr) + 18.0)
    for it in range(n_iter):
        def n_err(lam):
            xi = Z_eff * (ew - lam)
            eq_ = np.sqrt(xi ** 2 + Dv ** 2)
            return float(np.sum(1.0 - xi / np.maximum(eq_, 1e-12))) + 2.0 * float(np.sum((~win_mask) & (ev_arr < lam))) - n_part

        lf = brentq(n_err, lo_b, hi_b, xtol=1e-8)
        xi = Z_eff * (ew - lf)
        eq_ = np.maximum(np.sqrt(xi ** 2 + Dv ** 2), 1e-10)
        D_tgt = 0.5 * (G_eff @ (Dv / eq_))
        diff = float(np.max(np.abs(D_tgt - Dv)))
        Dv = 0.50 * Dv + 0.50 * D_tgt
        if diff < 1e-7 and it >= 8:
            break

    xi = Z_eff * (ew - lf)
    eq_ = np.maximum(np.sqrt(xi ** 2 + Dv ** 2), 1e-10)
    uv = Dv / (2.0 * eq_)
    d_uv = float(np.sum(uv * Dv) / max(float(np.sum(uv)), 1e-12)) if float(np.max(Dv)) > 0.02 else 0.0

    if d_uv > 0.02:
        occ[~win_mask] = 2.0 * (ev_arr[~win_mask] < lf)
        occ[w_idx] = 1.0 - xi / eq_
        v_arr = np.sqrt(np.clip(0.5 * occ, 0.0, 1.0))
        u_arr = np.sqrt(np.clip(1.0 - 0.5 * occ, 0.0, 1.0))
        eq_arr = np.abs(Z_eff * (ev_arr - lf))
        eq_arr[w_idx] = eq_
        e_pair = -(0.5 / Z_eff) * float(np.sum(Dv * (Dv / eq_)))
        return occ, u_arr, v_arr, eq_arr, Dv, d_uv, e_pair, lf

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
    return occ, u_arr, v_arr, eq_arr, np.zeros_like(Dv), 0.0, 0.0, lf


def eval_soliton_fpi_formfactor(q_fm: np.ndarray, fpi_path: pathlib.Path = DEFAULT_FPI_JSON) -> np.ndarray:
    """Evaluate exact hedgehog chiral-soliton piNN form factor F_piNN(q) at momentum grid q_fm [fm^-1]."""
    d = json.loads(pathlib.Path(fpi_path).read_text(encoding="utf-8"))
    q_tab = np.asarray(d["q_fm_inv"], dtype=np.float64)
    f_tab = np.asarray(d["F_piNN"], dtype=np.float64)
    return np.interp(np.asarray(q_fm, dtype=np.float64), q_tab, f_tab, left=1.0, right=float(f_tab[-1]))


def apply_delta_hole_ll(
    Vst_q: np.ndarray,
    F_pi_q: np.ndarray,
    rho_bar_fm3: float,
    dND_MeV: float,
) -> np.ndarray:
    """
    Exact zero-fit Delta-hole Lorentz-Lorenz spin-isospin screening in momentum space:
      U_Delta(q) = (8/9) * (72/25) * (rho_bar / Delta_ND) * F_pi(q)^2
      Vst_eff(q) = Vst_NN(q) / (1 + U_Delta(q) * Vst_NN(q))   (for Vst_NN(q) > 0).
    """
    if dND_MeV > 1e12 or rho_bar_fm3 <= 0.0:
        return Vst_q.copy()
    U_del = (8.0 / 9.0) * (72.0 / 25.0) * (rho_bar_fm3 / dND_MeV) * (F_pi_q ** 2)
    denom = 1.0 + U_del * Vst_q
    return np.where(Vst_q > 0.0, Vst_q / np.maximum(denom, 1.0), Vst_q)
