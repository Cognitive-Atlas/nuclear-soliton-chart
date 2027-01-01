#!/usr/bin/env python3
"""
CLI: Compute ANY even-even nucleus (Z, N) with exact 2D axial deformed Dirac-HFB
(zero nuclear fits: canonical `BTIR_280_v4` symmetric finite-range g_V/g_S/g_tau + chiral 3N Fock
+ Nambu-Gor'kov/Eliashberg surface-phonon pairing + exact 2-body <T_CM>, or preserved V3/v2 kernels).

Examples:
    python solvers/run_nucleus_2d.py --Z 8  --N 8   --kernel BTIR_280_v4 --seeds 0.0
    python solvers/run_nucleus_2d.py --Z 82 --N 126 --kernel BTIR_280_v4 --seeds 0.0
    python solvers/run_nucleus_2d.py --Z 70 --N 102 --kernel BTIR_280_v4 --seeds 0.0,0.30,-0.30
    python solvers/run_nucleus_2d.py --Z 82 --N 126 --kernel V3_PhiSol_unified --seeds 0.0
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from solvers import Exact2DDiracHFBSolver, available_kernels, load_kernel, make_multipole_kernel_mats, solve_nucleus_2d


def main() -> None:
    p = argparse.ArgumentParser(description="Compute any even-even nucleus (Z, N) in exact 2D axial Dirac-HFB.")
    p.add_argument("--Z", type=int, required=True, help="Proton number Z (even)")
    p.add_argument("--N", type=int, required=True, help="Neutron number N (even)")
    p.add_argument("--kernel", type=str, default="BTIR_280_v4", choices=available_kernels(), help="Locked zero-fit kernel")
    p.add_argument("--seeds", type=str, default="0.0,0.30,-0.30", help="Comma-separated initial beta_2 seeds")
    p.add_argument("--N-sh", type=int, default=None, help="HO major-shell cutoff (default: 12 for A<90, 14 for A>=90)")
    p.add_argument("--no-bcs", action="store_true", help="Disable pairing")
    p.add_argument("--save-npz", type=str, default=None, help="Optional path to save winning 2D density grid (.npz)")
    p.add_argument("--json-out", type=str, default=None, help="Optional path to save JSON summary")
    args = p.parse_args()

    A = args.Z + args.N
    t0 = time.time()
    kern = load_kernel(args.kernel)
    if kern.get("field_driven"):
        n_sh = args.N_sh if args.N_sh is not None else (12 if A < 90 else 14)
        b_ho = 2.05 if n_sh <= 12 else 2.35
        r_box = 19.0 if n_sh <= 12 else 23.0
        nr_q = 52 if n_sh <= 12 else 60
        nth_q = 12 if n_sh <= 12 else 14
    else:
        n_sh = args.N_sh if args.N_sh is not None else (12 if A <= 78 else 14)
        b_ho = 1.95 if n_sh <= 12 else 2.35
        r_box = 18.0 if n_sh <= 12 else 22.0
        nr_q = 54 if n_sh <= 12 else 60
        nth_q = 14
    seeds = [float(s.strip()) for s in args.seeds.split(",") if s.strip()]

    solv = Exact2DDiracHFBSolver(N_max=n_sh, b_HO=b_ho, R_box=r_box, Nr_q=nr_q, Nth_q=nth_q)
    u0 = solv.verify_unit_U0_spherical_so_identity()
    kmats = make_multipole_kernel_mats(solv, kern)

    print(f"=== 2D Exact Dirac-HFB: Z={args.Z}, N={args.N} (A={A}) | Kernel={args.kernel} | N_sh={n_sh} | U0={u0:.2e} ===")
    runs = []
    for sd in seeds:
        r = solve_nucleus_2d(solv, kmats, kern, A, args.Z, b2_seed=sd, use_bcs=(not args.no_bcs), return_fields=bool(args.save_npz))
        runs.append(r)
        print(
            f"  [seed {sd:+.2f}] E_tot={r['E_tot']:+8.2f} (E+rot={r['E_tot_rot']:+8.2f}) MeV | "
            f"E/A={r['E_per_A']:+7.4f} (rot={r['E_per_A_rot']:+7.4f}) | r_ch={r['r_ch']:.4f} fm | dr_np={r['Delta_r_np']:+.3f} | "
            f"beta2={r['beta2']:+.3f} beta4={r['beta4']:+.3f} | Dn/Dp={r['Dn']:.2f}/{r['Dp']:.2f} | bubble={r['rho_p_bubble_ratio']:.3f}"
        )

    best = min(runs, key=lambda x: x["E_tot_rot"])
    if args.save_npz:
        fl = best["_fields"]
        np.savez_compressed(args.save_npz, r=fl["r"], mu=fl["mu"], rho_n=fl["rho_n"], rho_p=fl["rho_p"], rho_s=fl["rho_s"])
        print(f"  [SAVED 2D DENSITIES] {args.save_npz}")
    for r in runs:
        r.pop("_fields", None)

    summary = {"A": A, "Z": args.Z, "N": args.N, "kernel": args.kernel, "N_sh": n_sh, "U0_err": u0,
               "ground_state": best, "all_seeds": runs, "runtime_s": round(time.time() - t0, 2)}
    print(f"--> Ground state: beta2={best['beta2']:+.3f}, E/A={best['E_per_A']:+.4f} (rot={best['E_per_A_rot']:+.4f}) MeV, r_ch={best['r_ch']:.4f} fm ({summary['runtime_s']} s)")
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  [SAVED JSON] {args.json_out}")


if __name__ == "__main__":
    main()
