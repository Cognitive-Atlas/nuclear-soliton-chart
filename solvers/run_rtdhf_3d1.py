#!/usr/bin/env python3
"""
CLI: Run real-time (3+1)D unitary relativistic TDHF for isoscalar giant resonances (IS0 GMR, IS2 GQR).

Examples:
    python solvers/run_rtdhf_3d1.py --nucleus 40Ca --mode IS2 --kernel BTIR_280_v4
    python solvers/run_rtdhf_3d1.py --A 16 --Z 8 --mode IS0,IS2 --kernel BTIR_280_v4
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from solvers import available_kernels, load_kernel, run_rtdhf_3d1

PRESETS = {"12C": (12, 6, 8.0, 1.80), "16O": (16, 8, 8.0, 1.80), "40Ca": (40, 20, 9.2, 1.95)}


def main() -> None:
    p = argparse.ArgumentParser(description="Real-time (3+1)D unitary relativistic TDHF solver.")
    p.add_argument("--nucleus", type=str, default=None, choices=list(PRESETS.keys()))
    p.add_argument("--A", type=int, default=None)
    p.add_argument("--Z", type=int, default=None)
    p.add_argument("--mode", type=str, default="IS0,IS2", help="Comma-separated modes: IS0, IS2")
    p.add_argument("--kernel", type=str, default="BTIR_280_v4", choices=available_kernels())
    p.add_argument("--n-steps", type=int, default=320, help="Number of RK2 time steps (dt=0.65 fm/c)")
    p.add_argument("--json-out", type=str, default=None)
    args = p.parse_args()

    if args.nucleus:
        A, Z, L_half, b_ho = PRESETS[args.nucleus]
    elif args.A is not None and args.Z is not None:
        A, Z, L_half, b_ho = args.A, args.Z, None, None
    else:
        raise SystemExit("Provide either --nucleus {12C,16O,40Ca} or both --A and --Z.")

    modes = tuple(m.strip().upper() for m in args.mode.split(",") if m.strip())
    kern = load_kernel(args.kernel)
    print(f"=== (3+1)D Unitary RTDHF: A={A}, Z={Z} | Kernel={args.kernel} | modes={modes} | steps={args.n_steps} ===")
    res = run_rtdhf_3d1(kern, A, Z, modes=modes, L_half=L_half, b_ho=b_ho, n_steps=args.n_steps)
    print(f"  Static SCF: r_rms={res['r_rms_fm']:.4f} fm, r_ch={res['r_ch_fm']:.4f} fm (scf_diff={res['scf_rel_diff']:.2e})")
    for mk, mv in res["modes"].items():
        print(f"  [{mk}] E_1p1h={mv['E_1p1h_MeV']:.2f} -> peak={mv['E_peak_MeV']:.2f} MeV, centroid={mv['E_centroid_MeV']:.2f} MeV | unitarity={mv['max_orth_err']:.1e}")
    print(f"[DONE in {res['runtime_s']} s]")
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
