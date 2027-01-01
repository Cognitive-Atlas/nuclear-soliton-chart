#!/usr/bin/env python3
"""
CLI: Inspect and cross-verify infinite-matter EOS, Coester saturation benchmarks,
and 1D spherical 208Pb across all locked zero-nuclear-fit kernels
(canonical `BTIR_280_v4` + `BTIR_280_v4b` + preserved `BTIR_280_v3` / `V3_PhiSol_unified` / `v2.0`).

Example:
    python solvers/run_eos_benchmark.py
"""
from __future__ import annotations

import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from solvers import available_kernels, load_kernel, solve_spherical_nucleus


def main() -> None:
    t0 = time.time()
    print("=" * 104)
    print("ZERO-NUCLEAR-FIT KERNEL COMPARISON: INFINITE-MATTER EOS & 1D SPHERICAL 208Pb BENCHMARK")
    print("=" * 104)
    print(f"{'Kernel':<18} {'rho_sat':>8} {'E_sat':>8} {'K_inf':>7} {'S_sat':>8} {'L_sat':>6} | {'208Pb E/A':>10} {'r_ch (fm)':>10} {'dr_np':>8}")
    print("-" * 104)
    for kname in available_kernels():
        k = load_kernel(kname)
        m = k["eos_meta"]
        pb = solve_spherical_nucleus(k, 208, 82)
        print(
            f"{kname:<18} {m['rho_sat']:8.4f} {m['E_sat']:+8.2f} {m['K_inf']:7.1f} "
            f"{m['S_016']:8.2f} {m['L_016']:6.1f} | {pb['E_per_A']:+10.4f} {pb['r_ch']:10.4f} {pb['Delta_r_np']:+8.4f}"
        )
    print("=" * 104)
    print(f"Empirical ref:       0.1580   -16.00   230.0    31.70   58.0 |    -7.8675     5.5012   +0.200")
    print(f"[DONE in {time.time() - t0:.1f} s]")


if __name__ == "__main__":
    main()
