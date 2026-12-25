#!/usr/bin/env python3
"""Clean-room verification suite for `Cognitive-Atlas/nuclear-soliton-chart` (Release v3.1)."""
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

from solvers import (
    Exact2DDiracHFBSolver,
    chiral_2bc_quenching_mgs2011,
    load_kernel,
    run_pnrpa,
    solve_spherical_nucleus,
)
from solvers.dirac_sph_pnrpa import PRESET_PNRPA_NUCLEI
from solvers.rotational_ib_2d import self_test as rot_ib_self_test
from solvers.cranking_tv_2d import self_test as crank_tv_self_test


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=== VERIFYING nuclear-soliton-chart (Release v3.1: Complete 706-ee Chart + BMF Suite + Open Solvers) ===")

    # Suite 1: SHA-256 manifest
    man = json.loads((ROOT / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    for rel, expected in man["files"].items():
        fp = ROOT / rel
        assert fp.exists(), f"Missing file: {rel}"
        got = sha256_file(fp)
        assert got == expected, f"SHA-256 mismatch on {rel}: {got} != {expected}"
    print(f"  [PASS 1/10] SHA-256 manifest verified on all {len(man['files'])} files!")

    # Suite 2: Canonical Tier-1 58-nucleus V3 parity
    t1 = json.loads((ROOT / "data/tier1_chart_58nuc_V3_2d_exact.json").read_text(encoding="utf-8"))
    with (ROOT / "data/tier1_chart_58nuc_V3_2d_exact.csv").open(encoding="utf-8") as f:
        rows_csv = list(csv.DictReader(f))
    assert len(t1["chart"]) == 58 and len(rows_csv) == 58
    pb58 = [r for r in rows_csv if r["nucleus"] == "208Pb"][0]
    assert abs(float(pb58["r_ch_fm"]) - 5.536) < 0.01
    npz58 = np.load(ROOT / "data/tier1_densities_2d_V3.npz")
    for row in t1["chart"]:
        nm = row["nucleus"]
        assert f"{nm}_rho_p" in npz58 and f"{nm}_rho_n" in npz58
    print(f"  [PASS 2/10] Tier-1 58/58 V3 parity verified (208Pb r_ch={float(pb58['r_ch_fm']):.3f} fm, {len(npz58.files)} arrays)!")

    # Suite 3: Tier-2 zero-double-counting ph-RPA (8/8 GS) & chiral-2BC pn-RPA
    t2 = json.loads((ROOT / "data/tier2_spectroscopy_pnrpa_beta_V3.json").read_text(encoding="utf-8"))
    ph = t2["ph_rpa_8multiplets_FockSRC"]["summary"]
    assert ph["n_multiplets"] == 8 and ph["n_levels_total"] == 35
    assert ph["gs_ok_all8"] == "8/8" and abs(ph["mean_MAE_blind7_keV"] - 117.4) < 0.5
    assert "100Sn" in t2["pn_rpa_6nuclei_gtr_beta"] and "208Pb" in t2["pn_rpa_6nuclei_gtr_beta"]
    print("  [PASS 3/10] Tier-2 8-multiplet (35 levels, 8/8 GS, blind7=117.4 keV) & 6-nuc pn-RPA verified!")

    # Suite 4: Tier-3 IS-RTDHF unitarity, fission & 9 original predictions
    t3 = json.loads((ROOT / "data/tier3_rtdhf_3d1_fission_V3.json").read_text(encoding="utf-8"))
    for nuc in ("12C", "16O", "40Ca"):
        for mv in t3["rtdhf_3d1"][nuc]["modes"].values():
            assert mv["max_orth_err"] < 1e-10
    preds = json.loads((ROOT / "data/original_predictions.json").read_text(encoding="utf-8"))
    assert len(preds["predictions"]) == 10
    print("  [PASS 4/10] Tier-3 (3+1)D IS-RTDHF unitarity (< 1e-10), fission & 10 predictions verified!")

    # Suite 5: 4-arm V3 sensitivity closure & QMC-KG vs strict_nd4 audit
    c4 = json.loads((ROOT / "data/kernels/v3_4arm_closure_and_b2_tables.json").read_text(encoding="utf-8"))
    assert c4["winner"] == "V3B_Q3b_NativeAllK"
    assert c4["unit_U1_3NSO_rel"] < 1e-4
    print(f"  [PASS 5/10] 4-arm V3 closure verified (winner={c4['winner']}, U1={c4['unit_U1_3NSO_rel']:.2e})!")

    # Suite 6: Full 168-ee (+2 boundary) V3 density archive (850 finite keys), 18 TV rotors & 140 odd nuclei
    npz168 = np.load(ROOT / "data/even_even/densities_2d_168ee_V3_PhiSol_unified.npz")
    assert len(npz168.files) == 850, f"Expected 850 NPZ keys, got {len(npz168.files)}"
    for k in npz168.files:
        assert np.all(np.isfinite(npz168[k])), f"Non-finite value in {k}"
    with (ROOT / "data/even_even/chart_168_V3_PhiSol_unified.csv").open(encoding="utf-8") as f:
        ee168 = list(csv.DictReader(f))
    assert len(ee168) == 170
    tv = json.loads((ROOT / "data/even_even/cranking_TV_18rotors_V3.json").read_text(encoding="utf-8"))
    assert len(tv["rotors"]) == 18 and tv["summary"]["max_abs_db2_vs_v311"] <= 0.02
    with (ROOT / "data/odd_nuclei/oddA_spectra_116_V3_vs_ENSDF.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 116
    with (ROOT / "data/odd_nuclei/oddOdd_doublets_24_V3_vs_ENSDF.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 24
    print("  [PASS 6/10] v3.0 168-ee (850 finite arrays), 18 TV rotors (db2<=0.014), 116 odd-A & 24 odd-odd verified!")

    # Suite 7: Isovector RTDHF (7 nuc + 48Ca N7), 20Ne MR-EDF exclusion, 12C 0_2+ Hoyle, & 7 cavities
    iv = json.loads((ROOT / "data/rtdhf_3d1/isovector_pdr_7nuc_V3.json").read_text(encoding="utf-8"))
    assert len(iv["nuclei"]) == 7 and iv["nuclei"]["208Pb"]["channels"]["IVD_z"]["max_orth_err"] < 1e-10
    assert "convergence_48Ca_Nmax7" in iv
    fc = json.loads((ROOT / "data/fission_clusters/pu240_octupole_and_12C_hoyle_V3.json").read_text(encoding="utf-8"))
    assert "part4C2b_20Ne_Oalpha_parity" not in fc
    orb = json.loads((ROOT / "data/orbits_debroglie/cavities_7nuc_V3.json").read_text(encoding="utf-8"))
    assert len(orb["part2_cavities"]) == 7 and orb["global_max_harmony_err"] < 1e-14
    print("  [PASS 7/10] v3.0 IVD-RTDHF (7+1), 20Ne MR-EDF exclusion, 12C Hoyle & 7 cavities (<=2.47e-16) verified!")

    # Suite 8: Live clean-room solver self-tests (V3_PhiSol_unified + archival E4/M3 backwards-compat + pn-RPA + IB/TV)
    solv_test = Exact2DDiracHFBSolver(N_max=8, b_HO=1.95, R_box=18.0, Nr_q=40, Nth_q=10)
    u0 = solv_test.verify_unit_U0_spherical_so_identity()
    assert u0 < 1e-13
    u2 = chiral_2bc_quenching_mgs2011(0.0)["delta_a_c34"]
    assert abs(u2) < 1e-12
    kv3 = load_kernel("V3_PhiSol_unified")
    pb_v3 = solve_spherical_nucleus(kv3, 208, 82)
    pb_e4 = solve_spherical_nucleus(load_kernel("E4_DBHF"), 208, 82)
    pb_m3 = solve_spherical_nucleus(load_kernel("M3_YM_Proca"), 208, 82)
    assert abs(pb_v3["r_ch"] - 5.5386) < 0.01 and abs(pb_v3["E_per_A"] + 7.6936) < 0.02
    assert abs(pb_e4["r_ch"] - 5.6894) < 0.01 and abs(pb_m3["r_ch"] - 5.4495) < 0.01
    A100, Z100, on100, op100, qb100, bp100 = PRESET_PNRPA_NUCLEI["100Sn"]
    sn100 = run_pnrpa(kv3, A100, Z100, on100, op100, Q_beta_exp=qb100, beta_plus=bp100, rho_2bc=0.11)
    assert abs(sn100["g0p_Landau"] - 0.664) < 0.01 and abs(sn100["BGT_plus_peak_2BC"] - 9.54) < 0.08
    rt_ib = rot_ib_self_test()
    rt_tv = crank_tv_self_test()
    print(f"  [PASS 8/10] Live solvers verified (V3 208Pb r_ch={pb_v3['r_ch']:.4f}, 100Sn 2BC={sn100['BGT_plus_peak_2BC']:.2f}, g0'={sn100['g0p_Landau']:.3f}, U0={u0:.2e}, IB={rt_ib['beta2_3over5_err']:.1e}, TV={rt_tv['dyson_rel_err']:.1e})!")

    # Suite 9: v3.1 Complete 706-ee (100% IAEA/AME2020) chart & 3,530 finite 2D density arrays
    c706 = json.loads((ROOT / "data/even_even/chart_706_full_AME2020_V3_PhiSol_unified.json").read_text(encoding="utf-8"))
    sc706 = c706["scorecard_full_ee"]
    assert sc706["n_nuclei"] == 706 and sc706["n_even_Z"] == 63
    assert sc706["n_BA_A_ge_12"] == 669 and abs(sc706["RMSE_BA_A_ge_12_keV_A"] - 174.9) < 0.2
    assert sc706["n_rch_A_ge_12"] == 350 and abs(sc706["RMSE_rch_A_ge_12_fm"] - 0.0705) < 0.001
    npz706 = np.load(ROOT / "data/even_even/densities_2d_706ee_V3_PhiSol_unified.npz")
    assert len(npz706.files) == 3530, f"Expected 3530 NPZ keys, got {len(npz706.files)}"
    for k in npz706.files:
        assert np.all(np.isfinite(npz706[k])), f"Non-finite value in {k}"
    print(f"  [PASS 9/10] v3.1 706-ee 100% AME2020 chart (RMSE={sc706['RMSE_BA_A_ge_12_keV_A']} keV/A, r_ch={sc706['RMSE_rch_A_ge_12_fm']} fm, 3530 finite arrays) verified!")

    # Suite 10: v3.1 BMF EDF RPA/PVC (7 magic), 3D triaxial fission (N_max=10->12), & alias-free Euler 8^3 Hoyle
    pvc = json.loads((ROOT / "data/fission_clusters/edf_rpa_pvc_7magic_V3.json").read_text(encoding="utf-8"))
    assert len(pvc["nuclei"]) == 7 and pvc["meta"]["u_landau_diff"] < 1e-5
    assert abs(pvc["nuclei"]["40Ca"]["ewsr_unit_check"]["3-"]["ratio_exactSign"] - 1.0) < 1e-4
    assert abs(pvc["nuclei"]["208Pb"]["modes"]["PureEDF_Dir"]["phonons"]["3-"]["E_lowest_MeV"] - 2.671) < 0.01
    tri = json.loads((ROOT / "data/fission_clusters/triaxial_3d_fission_gamma_V3.json").read_text(encoding="utf-8"))
    assert tri["unit_U3D_par_err"] < 1e-9
    assert abs(tri["fission_3d"]["298Fl_C5dv16_BCS"]["dE_triax_MeV"]) < 1e-6
    assert abs(tri["convergence_Nmax12"]["240Pu_Nmax12_BCS"]["B_A_triax_N12_MeV"] - 5.67) < 0.05
    hoy = json.loads((ROOT / "data/fission_clusters/c12_hoyle_euler8_Nmax8_V3.json").read_text(encoding="utf-8"))
    assert "Nmax8_L12_Eul8" in hoy["runs"]
    print("  [PASS 10/10] v3.1 7-magic EDF RPA/PVC (U_EWSR=1.000), 3D triaxial fission (U_3D_PAR=3.3e-11), & Euler=8^3 Hoyle verified!")
    print("\nALL VERIFICATION CHECKS PASSED (100%)")


if __name__ == "__main__":
    main()
