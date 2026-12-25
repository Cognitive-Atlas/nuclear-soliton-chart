#!/usr/bin/env python3
"""Clean-room covariant Thouless-Valatin Dyson solver (MIT License).

Implements the zero-nuclear-fit time-odd vector-field self-consistency relation:
    I_TV = I_crank / (1 - lambda_mag * I_crank),
where lambda_mag = <V_0 / M*>_fold / I_rig is evaluated from the converged
relativistic Dirac mean fields without fitted nuclear parameters.
"""
from __future__ import annotations

from typing import Callable, Dict


def dyson_thouless_valatin(I_crank: float, lambda_mag: float) -> float:
    """Closed-form RPA / Dyson Thouless-Valatin moment of inertia."""
    denom = 1.0 - lambda_mag * I_crank
    if denom <= 0.0:
        raise ValueError(f"Unstable time-odd denominator: 1 - lam*I_crank = {denom}")
    return I_crank / denom


def solve_timeodd_selfconsistent(
    j_response: Callable[[float], float],
    omega_ext: float,
    lambda_mag: float,
    tol: float = 1e-14,
    max_iter: int = 120,
) -> Dict[str, float]:
    """Iterate w_mag = lambda_mag * <J_x>(omega_ext + w_mag) until convergence."""
    w_mag = 0.0
    jt = j_response(omega_ext)
    for _ in range(max_iter):
        jt = j_response(omega_ext + w_mag)
        w_new = lambda_mag * jt
        if abs(w_new - w_mag) < tol:
            w_mag = w_new
            break
        w_mag = 0.5 * w_mag + 0.5 * w_new
    I_crank = j_response(omega_ext) / omega_ext
    I_tv = jt / omega_ext
    I_dyson = dyson_thouless_valatin(I_crank, lambda_mag)
    return {
        "I_crank": I_crank,
        "I_TV": I_tv,
        "I_TV_dyson": I_dyson,
        "dyson_rel_err": abs(I_tv - I_dyson) / max(abs(I_dyson), 1e-15),
        "boost_pct": 100.0 * (I_tv / max(I_crank, 1e-15) - 1.0),
    }


def self_test() -> Dict[str, float]:
    """Verify U_MAG_ZERO (lambda=0 -> I_TV=I_crank) and exact Dyson identity."""
    I0 = 31.68
    lam = 0.002167
    r0 = solve_timeodd_selfconsistent(lambda w: I0 * w, 0.005, 0.0)
    assert abs(r0["I_TV"] - I0) < 1e-12
    r1 = solve_timeodd_selfconsistent(lambda w: I0 * w, 0.005, lam)
    assert r1["dyson_rel_err"] < 1e-9
    return {"U_MAG_ZERO": abs(r0["I_TV"] - I0), "dyson_rel_err": r1["dyson_rel_err"]}


if __name__ == "__main__":
    print(self_test())
