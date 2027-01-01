#!/usr/bin/env python3
"""
Self-contained kernel loader and physical constants for zero-nuclear-fit
chiral-soliton finite-nucleus calculations (Release v4.2.0).

Supports:
  - Canonical `BTIR_280_v4` (symmetric finite-range g_V, g_S, g_tau, d_QMC = 0, zero PDG imports)
  - Exact-Sigma_S companion `BTIR_280_v4b`
  - Preserved `BTIR_280_v3` (v4.0), `V3_PhiSol_unified` (v3.0/v3.1), and archival `v2.0` kernels
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Dict, List

import numpy as np
from scipy.interpolate import PchipInterpolator

# Fundamental constants (natural nuclear units: MeV, fm)
HBARC = 197.3269804
M_N = 938.9
M_N_SOL = 940.98
E2_MEV_FM = 1.4399644
F_PI = 93.008
M_PI = 139.57
M_RHO = 775.3
M_OMEGA = 782.6
G_RHO_KSRF = M_RHO / (2.0 * math.sqrt(2.0) * F_PI)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNEL_DIR = REPO_ROOT / "data" / "kernels"

KERNEL_FILES = {
    "BTIR_280_v4": "BTIR_280_v4_locked_kernel.npz",
    "BTIR_280_v4b": "BTIR_280_v4b_exactSigS_kernel.npz",
    "BTIR_280_v3": "BTIR_280_locked_kernel.npz",
    "V3_PhiSol_unified": "V3_PhiSol_unified_kernel.npz",
    "E4_DBHF": "E4_DBHF_kernel.npz",
    "SC1_v5": "SC1_v5_kernel.npz",
    "M3_YM_Proca": "M3_YM_Proca_kernel.npz",
}


class PchipDeriv:
    """Monotone PCHIP interpolator exposing zeroth, first, and second derivatives."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)
        self.sp = PchipInterpolator(self.x, self.y, extrapolate=True)
        self.d1 = self.sp.derivative(1)
        self.d2 = self.sp.derivative(2)

    def __call__(self, x, deriv: int = 0):
        xa = np.asarray(x, dtype=np.float64)
        if deriv == 0:
            return self.sp(xa)
        if deriv == 1:
            return self.d1(xa)
        return self.d2(xa)


class ExactZeroVacEdf:
    """
    Exact dilute-limit-consistent medium-correlation EDF wrapper:
        E_med(rho)   = rho * e_med(rho),    with e_med(0) = 0 identically
        U_med(rho)   = dE_med/drho = e_med(rho) + rho * e_med'(rho)  => U_med(0) = 0
        U_med'(rho)  = 2 * e_med'(rho) + rho * e_med''(rho)
    Guarantees exact zero-potential vacuum asymptotics (r -> infinity).
    """

    def __init__(self, r_ext: np.ndarray, em_ext: np.ndarray):
        em_c = np.array(em_ext, dtype=np.float64)
        em_c[0] = 0.0
        self.sp = PchipInterpolator(np.asarray(r_ext, dtype=np.float64), em_c, extrapolate=True)
        self.d1 = self.sp.derivative(1)
        self.d2 = self.sp.derivative(2)

    def __call__(self, x, deriv: int = 0):
        xa = np.asarray(x, dtype=np.float64)
        if deriv == 0:
            return xa * self.sp(xa)
        if deriv == 1:
            return self.sp(xa) + xa * self.d1(xa)
        return 2.0 * self.d1(xa) + xa * self.d2(xa)


def attach_gtau_to_kernel(kern: Dict[str, Any]) -> Dict[str, Any]:
    """Attach exact symmetric finite-range g_tau(rho) spline (0 fit, exact q=0 DBHF S_sym identity)."""
    r_dd = kern["r_dd"]
    dr_dd = np.gradient(r_dd)
    w_dd = 4.0 * math.pi * (r_dd ** 2) * dr_dd
    J_tau = float(np.sum(w_dd * kern["Vtau_P4b_dd"]))
    gtau_sq = 1.0 + 2.0 * kern["tr_ext"] / J_tau
    assert np.all(gtau_sq > 0.05), f"g_tau^2 non-positive: {gtau_sq}"
    gtau_ext = np.sqrt(gtau_sq)
    max_eos_err = float(np.max(np.abs(J_tau * (gtau_ext ** 2) - (J_tau + 2.0 * kern["tr_ext"]))))
    assert max_eos_err < 1e-11, f"U_V4_GTAU_EOS failed: {max_eos_err}"
    kern["J_tau_fin"] = J_tau
    kern["gtau_ext"] = gtau_ext
    kern["gtau_sp"] = PchipDeriv(kern["r_ext"], gtau_ext)
    kern["U_V4_GTAU_EOS_err"] = max_eos_err
    return kern


def available_kernels() -> List[str]:
    """Return names of available locked zero-nuclear-fit kernels."""
    return [k for k, fn in KERNEL_FILES.items() if (KERNEL_DIR / fn).exists()]


def load_kernel(name: str = "BTIR_280_v4") -> Dict[str, Any]:
    """Load a self-contained locked zero-nuclear-fit kernel (`BTIR_280_v4` canonical, or preserved/archival baselines)."""
    if name not in KERNEL_FILES:
        raise ValueError(f"Unknown kernel '{name}'. Choose from: {list(KERNEL_FILES.keys())}")
    path = KERNEL_DIR / KERNEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Kernel file not found: {path}")
    z = np.load(path, allow_pickle=False)
    r_ext = z["r_ext"]
    em_ext = z["em_ext"]
    tr_ext = z["tr_ext"]
    rhos_so = z["rhos_so"]
    cnn_tot = z["cnn_tot"]
    cnp_tot = z["cnp_tot"]
    edf_sp = ExactZeroVacEdf(r_ext, em_ext)
    etau_sp = PchipDeriv(r_ext, tr_ext)

    # Modern field-driven BTIR_280 schema (v3 / v4 / v4b)
    if "gV_ext" in z and "gS_ext" in z:
        gV_ext = z["gV_ext"]
        gS_ext = z["gS_ext"]
        rs_rat_ext = z["rs_over_rv_ext"]
        gV_sp = PchipDeriv(r_ext, gV_ext)
        gS_sp = PchipDeriv(r_ext, gS_ext)
        rs_rat_sp = PchipDeriv(r_ext, rs_rat_ext)
        meta = json.loads(str(z["meta_json"][0]))
        eos_raw = json.loads(str(z["eos_meta_json"][0]))
        eos_meta = {
            "rho_sat": float(eos_raw["rho_sat"]),
            "E_sat": float(eos_raw["E_sat"]),
            "K_inf": float(eos_raw["K_inf"]),
            "S_016": float(eos_raw.get("S_016", eos_raw.get("S_sat"))),
            "L_016": float(eos_raw.get("L_016", eos_raw.get("L_sat"))),
            "M_star_16": float(eos_raw.get("M_star_16", meta.get("M_star_sat", 0.75))),
        }
        r_dd = z["r_dd"]
        j0V = float(4.0 * math.pi * np.trapezoid((r_dd ** 2) * z["KV_dd"], r_dd))
        j0S = float(4.0 * math.pi * np.trapezoid((r_dd ** 2) * z["Dsea_nuc"], r_dd))
        is_v4 = name in ("BTIR_280_v4", "BTIR_280_v4b")
        kern: Dict[str, Any] = {
            "name": name,
            "description": str(meta.get("winner_name", name)),
            "field_driven": True,
            "symmetric_gtau": is_v4,
            "r_dd": r_dd,
            "KV_dd": z["KV_dd"],
            "Dsea_nuc": z["Dsea_nuc"],
            "Dsea_base": z["Dsea_base"],
            "Vst_dd": z["Vst_dd"],
            "Vst_L1_dd": z["Vst_L1_dd"],
            "VTt_dd": z["VTt_dd"],
            "VLS_dd": z["VLS_dd"],
            "Vtau_P4b_dd": z["Vtau_P4b_dd"],
            "Vst_fk": z["Vst_fk"],
            "V_tau_fk": z["V_tau_fk"],
            "bw_n": float(z["bw_n"][0]),
            "j0V": j0V,
            "j0S": j0S,
            "M_N_sol": float(z["M_N_sol"][0]),
            "r_E_p_sol": float(z["r_E_p_sol"][0]),
            "r2_E_n_sol": float(z["r2_E_n_sol"][0]),
            "kF_slater": float(z["kF_slater"][0]),
            "r_ext": r_ext,
            "em_ext": em_ext,
            "g_ext": gS_ext,
            "gV_ext": gV_ext,
            "gS_ext": gS_ext,
            "tr_ext": tr_ext,
            "rs_over_rv_ext": rs_rat_ext,
            "edf_sp": edf_sp,
            "g_sp": gS_sp,
            "gV_sp": gV_sp,
            "gS_sp": gS_sp,
            "etau_sp": etau_sp,
            "rs_rat_sp": rs_rat_sp,
            "gmb_kF": z["gmb_kF"],
            "gmb_gap": z["gmb_gap"],
            "rhos_so": rhos_so,
            "cnn_3n": z["cnn_3n"],
            "cnp_3n": z["cnp_3n"],
            "cnn_tot": cnn_tot,
            "cnp_tot": cnp_tot,
            "C_nn_fn": lambda rq, rqp, rs=rhos_so, cn=cnn_tot: np.interp(np.clip(rq + rqp, 0.0, 0.16), rs, cn),
            "C_np_fn": lambda rq, rqp, rs=rhos_so, cp=cnp_tot: np.interp(np.clip(rq + rqp, 0.0, 0.16), rs, cp),
            "alpha_T_Lsigma": float(z["alpha_T_Lsigma"][0]),
            "beta_T_Lsigma": float(z["beta_T_Lsigma"][0]),
            "f_3n_so": float(z["f_3n_so"][0]),
            "gA_bare": float(meta.get("gA", 1.220)),
            "dND_MeV": float(meta.get("Delta_ND", 209.4)),
            "g_rho": float(meta.get("gV_HLS", 5.912)) / 2.0,
            "m_rho_HLS": float(meta.get("m_rho_HLS", 777.62)),
            "kappa_v_rho": 0.0,
            "meta": meta,
            "eos_meta": eos_meta,
            "eos_raw": eos_raw,
        }
        if is_v4:
            attach_gtau_to_kernel(kern)
        return kern

    # Preserved v3.0/v3.1 (V3_PhiSol_unified) & archival v2.0 schema
    g_ext = z["g_ext"]
    g_sp = PchipDeriv(r_ext, g_ext)
    return {
        "name": str(z["kernel_name"][0]),
        "description": str(z["description"][0]),
        "field_driven": False,
        "symmetric_gtau": False,
        "M_N_sol": M_N,
        "r_E_p_sol": 0.840,
        "r2_E_n_sol": -0.116,
        "r_dd": z["r_dd"],
        "KV_dd": z["KV_dd"],
        "Dsea_nuc": z["Dsea_nuc"],
        "Dsea_base": z["Dsea_base"],
        "Vst_dd": z["Vst_dd"],
        "VTt_dd": z["VTt_dd"],
        "VLS_dd": z["VLS_dd"],
        "Vtau_P4b_dd": z["Vtau_P4b_dd"],
        "Vst_fk": z["Vst_fk"],
        "V_tau_fk": z["V_tau_fk"],
        "opep_st": z["opep_st"],
        "opep_Tt": z["opep_Tt"],
        "bw_n": float(z["bw_n"][0]),
        "r_ext": r_ext,
        "em_ext": em_ext,
        "g_ext": g_ext,
        "tr_ext": tr_ext,
        "edf_sp": edf_sp,
        "g_sp": g_sp,
        "gV_sp": g_sp,
        "gS_sp": g_sp,
        "etau_sp": etau_sp,
        "gmb_kF": z["gmb_kF"],
        "gmb_gap": z["gmb_gap"],
        "rhos_so": rhos_so,
        "cnn_tot": cnn_tot,
        "cnp_tot": cnp_tot,
        "C_nn_fn": lambda rq, rqp, rs=rhos_so, cn=cnn_tot: np.interp(np.clip(rq + rqp, 0.0, 0.16), rs, cn),
        "C_np_fn": lambda rq, rqp, rs=rhos_so, cp=cnp_tot: np.interp(np.clip(rq + rqp, 0.0, 0.16), rs, cp),
        "alpha_T_Lsigma": float(z["alpha_T_Lsigma"][0]),
        "beta_T_Lsigma": float(z["beta_T_Lsigma"][0]),
        "f_3n_so": float(z["f_3n_so"][0]) if "f_3n_so" in z else (41.07 / (41.07 + 28.84)),
        "gA_bare": float(z["gA_bare"][0]) if "gA_bare" in z else 1.2754,
        "dND_MeV": float(z["dND_MeV"][0]) if "dND_MeV" in z else 283.6,
        "g_rho": float(z["g_rho"][0]) if "g_rho" in z else G_RHO_KSRF,
        "kappa_v_rho": float(z["kappa_v_rho"][0]) if "kappa_v_rho" in z else 2.448,
        "eos_meta": {
            "rho_sat": float(z["rho_sat"][0]),
            "E_sat": float(z["E_sat"][0]),
            "K_inf": float(z["K_inf"][0]),
            "S_016": float(z["S_016"][0]),
            "L_016": float(z["L_016"][0]),
        },
    }
