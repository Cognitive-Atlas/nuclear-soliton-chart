#!/usr/bin/env python3
"""
CLI: Run zero-fit charge-exchange pn-RPA (Gamow-Teller Resonances & beta-decay half-lives)
on canonical `BTIR_280_v4` (OTW + Fock + exact Delta-hole Lorentz-Lorenz screening + chiral 2BC)
or preserved `V3_PhiSol_unified` / archival `v2.0` kernels.

Examples:
    python solvers/run_pnrpa.py --nucleus 208Pb --kernel BTIR_280_v4
    python solvers/run_pnrpa.py --nucleus 100Sn --kernel BTIR_280_v4
    python solvers/run_pnrpa.py --nucleus all   --kernel BTIR_280_v4
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from solvers import available_kernels, load_kernel, run_pnrpa
from solvers.dirac_sph_pnrpa import PRESET_PNRPA_NUCLEI, chiral_2bc_quenching_mgs2011


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-fit charge-exchange pn-RPA (GTR & beta decay).")
    p.add_argument("--nucleus", type=str, default="208Pb", choices=list(PRESET_PNRPA_NUCLEI.keys()) + ["all"])
    p.add_argument("--kernel", type=str, default="BTIR_280_v4", choices=available_kernels())
    p.add_argument("--rho-2bc", type=float, default=0.11, help="Reference nuclear density [fm^-3] for MGS(2011) 2BC quenching")
    p.add_argument("--no-delta-hole", action="store_true", help="Disable Delta-hole Lorentz-Lorenz screening (BTIR_280 kernels)")
    p.add_argument("--json-out", type=str, default=None)
    args = p.parse_args()

    t0 = time.time()
    kern = load_kernel(args.kernel)
    u2 = chiral_2bc_quenching_mgs2011(0.0)["delta_a_c34"]
    assert abs(u2) < 1e-12, f"MGS(2011) zero-density limit failed: {u2}"
    targets = list(PRESET_PNRPA_NUCLEI.keys()) if args.nucleus == "all" else [args.nucleus]
    print(f"=== Charge-Exchange pn-RPA | Kernel={args.kernel} | rho_2BC={args.rho_2bc} fm^-3 (U2 delta_a(0)={u2:.1e}) ===")
    out = {}
    for nm in targets:
        A, Z, on, op, q_b, b_plus = PRESET_PNRPA_NUCLEI[nm]
        r = run_pnrpa(kern, A, Z, on, op, Q_beta_exp=q_b, beta_plus=b_plus, rho_2bc=args.rho_2bc, use_delta_hole=(not args.no_delta_hole))
        out[nm] = r
        if b_plus:
            print(f"  [{nm:5s} beta+/EC] g0'={r['g0p_Landau']:.3f} | B(GT+) peak bare={r['BGT_plus_peak_bare']:.2f} -> 2BC={r['BGT_plus_peak_2BC']:.2f} | Ikeda={r['Ikeda_err_pct_or_abs']:+.2f}")
        else:
            th_s = f"T1/2(2BC)={r['T_half_2BC_s']} s" if r["T_half_2BC_s"] is not None else "stable"
            print(f"  [{nm:5s} GTR/beta-] g0'={r['g0p_Landau']:.3f} | peak={r['GTR_peak_MeV']:.2f}, cent={r['GTR_cent_MeV']:.2f} MeV | {th_s} | Ikeda={r['Ikeda_err_pct_or_abs']:+.2f}%")
    print(f"[DONE in {time.time() - t0:.1f}s]")
    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
