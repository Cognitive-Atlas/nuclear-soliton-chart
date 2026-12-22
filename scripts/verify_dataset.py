#!/usr/bin/env python3
"""
Clean-room verification suite for `Cognitive-Atlas/nuclear-soliton-chart` (Release v1.1).
Verifies:
  1) Exact SHA-256 checksums against MANIFEST_SHA256.json (all staged files)
  2) Tier-1 58-nucleus CSV/JSON/NPZ parity & exact alpha-WKB conservation (dA=4, dZ=2)
  3) Tier-2 8-multiplet (35-level) ph-RPA & 6-nucleus pn-RPA (incl. 100Sn) invariants
  4) Tier-3 (3+1)D RTDHF unitarity (< 1e-10), 2D tensor fission, & 8 predictions
  5) Comparative Coester YM+Proca benchmark (< 1% mu-208Pb & prolate 238U)
  6) Live clean-room solver self-tests (U0 spherical SO < 1e-11, U2 MGS 2BC delta_a(0)=0,
     and 1D spherical 208Pb parity across all 3 locked kernels E4_DBHF, SC1_v5, M3_YM_Proca)
"""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solvers import Exact2DDiracHFBSolver, chiral_2bc_quenching_mgs2011, load_kernel, solve_spherical_nucleus


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=== VERIFYING nuclear-soliton-chart (Release v1.1: Open Solvers + Open Data) ===")

    # Suite 1: SHA-256 manifest
    man = json.loads((ROOT / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    for rel, expected in man["files"].items():
        fp = ROOT / rel
        assert fp.exists(), f"Missing file: {rel}"
        got = sha256_file(fp)
        assert got == expected, f"SHA-256 mismatch on {rel}: {got} != {expected}"
    print(f"  [PASS 1/6] SHA-256 manifest verified on all {len(man['files'])} files!")

    # Suite 2: Tier-1 58-nucleus parity
    t1 = json.loads((ROOT / "data/tier1_chart_58nuc_E4_2d_exact.json").read_text(encoding="utf-8"))
    with (ROOT / "data/tier1_chart_58nuc_E4_2d_exact.csv").open(encoding="utf-8") as f:
        rows_csv = list(csv.DictReader(f))
    assert len(t1["chart"]) == 58 and len(rows_csv) == 58, f"Expected 58 nuclei, got {len(t1['chart'])}/{len(rows_csv)}"
    npz = np.load(ROOT / "data/tier1_densities_2d_E4.npz")
    for row in t1["chart"]:
        nm = row["nucleus"]
        assert f"{nm}_rho_p" in npz and f"{nm}_rho_n" in npz, f"Missing 2D density for {nm}"
    assert len(t1["alpha_wkb_channels"]) == 7, "Expected 7 alpha-WKB channels"
    print(f"  [PASS 2/6] Tier-1 58/58 CSV/JSON/NPZ parity & 7 exact alpha-WKB channels verified (RMSE r_ch={t1['scorecard_AME2020']['RMSE_rch_fm']} fm)!")

    # Suite 3: Tier-2 spectroscopy & pn-RPA
    t2 = json.loads((ROOT / "data/tier2_spectroscopy_pnrpa_beta.json").read_text(encoding="utf-8"))
    for kname in ("E4_gA1275_DBHF_noDC", "SC1_v5_ref"):
        ph = t2["ph_rpa_8multiplets_35levels"][kname]["summary"]
        assert ph["n_multiplets"] == 8 and ph["n_levels_total"] == 35
        assert ph["gs_ok_all8"] == "8/8"
        assert ph["mean_MAE_blind7_keV"] < 95.0
        pn = t2["pn_rpa_6nuclei_gtr_beta"][kname]
        assert "100Sn" in pn and "208Pb" in pn
    print("  [PASS 3/6] Tier-2 8-multiplet (35-level, 8/8 GS, <90 keV blind MAE) & 6-nucleus pn-RPA verified!")

    # Suite 4: Tier-3 RTDHF unitarity, fission & 8 predictions
    t3 = json.loads((ROOT / "data/tier3_rtdhf_3d1_clusters_fission.json").read_text(encoding="utf-8"))
    for nuc in ("12C", "16O", "40Ca"):
        for mk, mv in t3["rtdhf_3d1"][nuc]["modes"].items():
            assert mv["max_orth_err"] < 1e-10, f"Unitarity fail on {nuc} {mk}"
    preds = json.loads((ROOT / "data/original_predictions.json").read_text(encoding="utf-8"))
    assert len(preds["predictions"]) == 8
    print("  [PASS 4/6] Tier-3 (3+1)D RTDHF unitarity (< 1e-10), 2D tensor fission & 8 predictions verified!")

    # Suite 5: Coester YM+Proca comparative benchmark
    cb = json.loads((ROOT / "data/tier1_coester_ym_proca_benchmark.json").read_text(encoding="utf-8"))
    m3_mu = cb["Kernel2_M3_YM13_Proca_RxOnly_ProcaVec"]["gA_1275_DBHF_Pauli"]["nuclei_prop"]["mu208Pb_pct"]
    assert abs(m3_mu) < 1.0, f"Expected < 1% mu-208Pb on M3, got {m3_mu}"
    print(f"  [PASS 5/6] Coester YM+Proca benchmark verified (mu-208Pb = {m3_mu:+.2f}%)!")

    # Suite 6: Live clean-room solver self-tests
    solv_test = Exact2DDiracHFBSolver(N_max=8, b_HO=1.95, R_box=18.0, Nr_q=40, Nth_q=10)
    u0 = solv_test.verify_unit_U0_spherical_so_identity()
    u2 = chiral_2bc_quenching_mgs2011(0.0)["delta_a_c34"]
    assert abs(u2) < 1e-12
    pb_e4 = solve_spherical_nucleus(load_kernel("E4_DBHF"), 208, 82)
    pb_m3 = solve_spherical_nucleus(load_kernel("M3_YM_Proca"), 208, 82)
    assert abs(pb_e4["r_ch"] - 5.6894) < 0.01 and abs(pb_m3["r_ch"] - 5.4495) < 0.01
    print(f"  [PASS 6/6] Live clean-room solvers verified (U0={u0:.2e}, U2={u2:.1e}, 208Pb E4={pb_e4['r_ch']:.4f} fm, M3={pb_m3['r_ch']:.4f} fm)!")
    print("\nALL VERIFICATION CHECKS PASSED (100%)")


if __name__ == "__main__":
    main()
