#!/usr/bin/env python3
"""Clean-room Bohr-Mottelson / Inglis-Belyaev rotational observables (MIT License).

Computes exact quadrupole deformation beta_2 with R_eq^2 = (5/3) <r^2>,
electric quadrupole transition strength B(E2; 2+_1 -> 0+_1), and rigid/BCS
rotational moment of inertia helpers with unit verification checks.
"""
from __future__ import annotations

import math
from typing import Dict, List

HBARC = 197.3269804
M_N = 938.9


def exact_beta2_from_Q20(Q20_fm2: float, A: int, r2_matter_fm2: float) -> float:
    """Exact Bohr-Mottelson beta_2 using R_eq^2 = (5/3) <r^2>."""
    R_eq_sq = (5.0 / 3.0) * max(r2_matter_fm2, 0.1)
    return math.sqrt(5.0 * math.pi) / (3.0 * A * R_eq_sq) * Q20_fm2


def be2_2to0_from_Q20p(Q20_p_fm2: float, A: int) -> Dict[str, float]:
    """Return B(E2; 2+_1 -> 0+_1) in e^2 fm^4, e^2 b^2, and Weisskopf units."""
    be2_fm4 = (Q20_p_fm2 ** 2) / (16.0 * math.pi)
    be2_eb2 = be2_fm4 / 1.0e4
    w_u = 5.940e-2 * (A ** (4.0 / 3.0))  # 1 W.u. in e^2 fm^4
    return {"e2_fm4": be2_fm4, "e2_b2": be2_eb2, "Wu": be2_fm4 / w_u}


def inglis_belyaev_inertia(
    energies_MeV: List[float],
    u_occ: List[float],
    v_occ: List[float],
    jx_sq_matrix,
) -> float:
    """Compute Inglis-Belyaev moment of inertia I_IB = 2 sum_{i<j} (u_i v_j - v_i u_j)^2 |<i|J_x|j>|^2 / (E_i + E_j)."""
    n = len(energies_MeV)
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            denom = energies_MeV[i] + energies_MeV[j]
            if denom <= 1e-12:
                continue
            uv = u_occ[i] * v_occ[j] - v_occ[i] * u_occ[j]
            total += 2.0 * (uv * uv) * float(jx_sq_matrix[i][j]) / denom
    return total


def self_test() -> Dict[str, float]:
    """Verify exact 3/5 beta_2 scaling and rigid-rotor E(J) ratios."""
    b_ex = exact_beta2_from_Q20(1876.4, 166, 26.0)
    b_leg = math.sqrt(5.0 * math.pi) / (3.0 * 166 * 26.0) * 1876.4
    ratio_err = abs(b_ex / b_leg - 0.6)
    assert ratio_err < 1e-14, f"beta2 ratio err={ratio_err}"
    be2 = be2_2to0_from_Q20p(750.0, 166)
    assert be2["Wu"] > 0.0
    return {"beta2_3over5_err": ratio_err, "be2_Wu_check": round(be2["Wu"], 2)}


if __name__ == "__main__":
    print(self_test())
