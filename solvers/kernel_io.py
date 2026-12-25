#!/usr/bin/env python3
"""
Self-contained kernel loader and physical constants for zero-nuclear-fit
chiral-soliton finite-nucleus calculations.
"""
from __future__ import annotations

import math
import pathlib
from typing import Any, Dict, List

import numpy as np
from scipy.interpolate import PchipInterpolator

# Fundamental constants (natural nuclear units: MeV, fm)
HBARC = 197.3269804
M_N = 938.9
E2_MEV_FM = 1.4399644
F_PI = 93.008
M_PI = 139.57
M_RHO = 775.3
M_OMEGA = 782.6
G_RHO_KSRF = M_RHO / (2.0 * math.sqrt(2.0) * F_PI)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
KERNEL_DIR = REPO_ROOT / "data" / "kernels"

KERNEL_FILES = {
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


def available_kernels() -> List[str]:
    """Return names of available locked zero-nuclear-fit kernels."""
    return [k for k, fn in KERNEL_FILES.items() if (KERNEL_DIR / fn).exists()]


def load_kernel(name: str = "V3_PhiSol_unified") -> Dict[str, Any]:
    """Load a self-contained locked zero-nuclear-fit kernel (`V3_PhiSol_unified` canonical v3.0, or archival `E4_DBHF`, `SC1_v5`, `M3_YM_Proca`)."""
    if name not in KERNEL_FILES:
        raise ValueError(f"Unknown kernel '{name}'. Choose from: {list(KERNEL_FILES.keys())}")
    path = KERNEL_DIR / KERNEL_FILES[name]
    if not path.exists():
        raise FileNotFoundError(f"Kernel file not found: {path}")
    z = np.load(path, allow_pickle=False)
    r_ext = z["r_ext"]
    em_ext = z["em_ext"]
    g_ext = z["g_ext"]
    tr_ext = z["tr_ext"]
    rhos_so = z["rhos_so"]
    cnn_tot = z["cnn_tot"]
    cnp_tot = z["cnp_tot"]

    edf_sp = ExactZeroVacEdf(r_ext, em_ext)
    g_sp = PchipDeriv(r_ext, g_ext)
    etau_sp = PchipDeriv(r_ext, tr_ext)

    return {
        "name": str(z["kernel_name"][0]),
        "description": str(z["description"][0]),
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
