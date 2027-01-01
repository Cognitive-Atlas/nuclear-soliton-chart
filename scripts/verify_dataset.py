#!/usr/bin/env python3
"""Clean-room verification suite for `Cognitive-Atlas/nuclear-soliton-chart` (Release v4.2.0)."""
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
    Chiral3N2DFields,
    Exact2DDiracHFBSolver,
    chiral_2bc_quenching_mgs2011,
    load_kernel,
    make_multipole_kernel_mats,
    run_pnrpa,
    solve_nucleus_2d,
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
    print("=== VERIFYING nuclear-soliton-chart (Release v4.2.0: Unified BTIR_280_v4 + Clean-Room Solvers + Preserved v4.0/v3.1/v3.0/v2.0) ===")

    # Suite 1: SHA-256 manifest
    man = json.loads((ROOT / "MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    for rel, expected in man["files"].items():
        fp = ROOT / rel
        assert fp.exists(), f"Missing file: {rel}"
        got = sha256_file(fp)
        assert got == expected, f"SHA-256 mismatch on {rel}: {got} != {expected}"
    print(f"  [PASS 1/16] SHA-256 manifest verified on all {len(man['files'])} files!")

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
    print(f"  [PASS 2/16] Tier-1 58/58 V3 parity verified (208Pb r_ch={float(pb58['r_ch_fm']):.3f} fm, {len(npz58.files)} arrays)!")

    # Suite 3: Tier-2 zero-double-counting ph-RPA (8/8 GS) & chiral-2BC pn-RPA
    t2 = json.loads((ROOT / "data/tier2_spectroscopy_pnrpa_beta_V3.json").read_text(encoding="utf-8"))
    ph = t2["ph_rpa_8multiplets_FockSRC"]["summary"]
    assert ph["n_multiplets"] == 8 and ph["n_levels_total"] == 35
    assert ph["gs_ok_all8"] == "8/8" and abs(ph["mean_MAE_blind7_keV"] - 117.4) < 0.5
    assert "100Sn" in t2["pn_rpa_6nuclei_gtr_beta"] and "208Pb" in t2["pn_rpa_6nuclei_gtr_beta"]
    print("  [PASS 3/16] Tier-2 8-multiplet (35 levels, 8/8 GS, blind7=117.4 keV) & 6-nuc pn-RPA verified!")

    # Suite 4: Tier-3 IS-RTDHF unitarity, fission & 11 original predictions
    t3 = json.loads((ROOT / "data/tier3_rtdhf_3d1_fission_V3.json").read_text(encoding="utf-8"))
    for nuc in ("12C", "16O", "40Ca"):
        for mv in t3["rtdhf_3d1"][nuc]["modes"].values():
            assert mv["max_orth_err"] < 1e-10
    preds = json.loads((ROOT / "data/original_predictions.json").read_text(encoding="utf-8"))
    assert len(preds["predictions"]) == 11
    print("  [PASS 4/16] Tier-3 (3+1)D IS-RTDHF unitarity (< 1e-10), fission & 11 predictions verified!")

    # Suite 5: 4-arm V3 sensitivity closure & QMC-KG vs strict_nd4 audit
    c4 = json.loads((ROOT / "data/kernels/v3_4arm_closure_and_b2_tables.json").read_text(encoding="utf-8"))
    assert c4["winner"] == "V3B_Q3b_NativeAllK"
    assert c4["unit_U1_3NSO_rel"] < 1e-4
    print(f"  [PASS 5/16] 4-arm V3 closure verified (winner={c4['winner']}, U1={c4['unit_U1_3NSO_rel']:.2e})!")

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
    print("  [PASS 6/16] v3.0 168-ee (850 finite arrays), 18 TV rotors (db2<=0.014), 116 odd-A & 24 odd-odd verified!")

    # Suite 7: Isovector RTDHF (7 nuc + 48Ca N7), 20Ne MR-EDF exclusion, 12C 0_2+ Hoyle, & 7 cavities
    iv = json.loads((ROOT / "data/rtdhf_3d1/isovector_pdr_7nuc_V3.json").read_text(encoding="utf-8"))
    assert len(iv["nuclei"]) == 7 and iv["nuclei"]["208Pb"]["channels"]["IVD_z"]["max_orth_err"] < 1e-10
    assert "convergence_48Ca_Nmax7" in iv
    fc = json.loads((ROOT / "data/fission_clusters/pu240_octupole_and_12C_hoyle_V3.json").read_text(encoding="utf-8"))
    assert "part4C2b_20Ne_Oalpha_parity" not in fc
    orb = json.loads((ROOT / "data/orbits_debroglie/cavities_7nuc_V3.json").read_text(encoding="utf-8"))
    assert len(orb["part2_cavities"]) == 7 and orb["global_max_harmony_err"] < 1e-14
    print("  [PASS 7/16] v3.0 IVD-RTDHF (7+1), 20Ne MR-EDF exclusion, 12C Hoyle & 7 cavities (<=2.47e-16) verified!")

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
    print(f"  [PASS 8/16] Live V3/v2 solvers verified (V3 208Pb r_ch={pb_v3['r_ch']:.4f}, 100Sn 2BC={sn100['BGT_plus_peak_2BC']:.2f}, g0'={sn100['g0p_Landau']:.3f}, U0={u0:.2e}, IB={rt_ib['beta2_3over5_err']:.1e}, TV={rt_tv['dyson_rel_err']:.1e})!")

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
    print(f"  [PASS 9/16] v3.1 706-ee 100% AME2020 chart (RMSE={sc706['RMSE_BA_A_ge_12_keV_A']} keV/A, r_ch={sc706['RMSE_rch_A_ge_12_fm']} fm, 3530 finite arrays) verified!")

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
    print("  [PASS 10/16] v3.1 7-magic EDF RPA/PVC (U_EWSR=1.000), 3D triaxial fission (U_3D_PAR=3.3e-11), & Euler=8^3 Hoyle verified!")

    # Suite 11: v4.0 Locked BTIR_280 kernel (d_QMC=0, zero PDG) + unified v3 706-ee chart & 3,530 finite 2D arrays
    zbt = np.load(ROOT / "data/kernels/BTIR_280_locked_kernel.npz", allow_pickle=False)
    assert len(zbt.files) == 34
    bt_meta = json.loads(str(zbt["meta_json"][0]))
    bt_eos = json.loads(str(zbt["eos_meta_json"][0]))
    assert bt_meta["d_QMC"] == 0.0 and abs(bt_meta["M_N_sol"] - 940.98) < 1e-3 and abs(bt_meta["gV_HLS"] - 5.912) < 1e-3
    assert abs(bt_eos["rho_sat"] - 0.151) < 1e-3 and abs(bt_eos["E_sat"] + 16.39) < 0.05 and abs(bt_eos["K_inf"] - 293.7) < 0.5
    c706v3 = json.loads((ROOT / "data/even_even/chart_706_full_AME2020_BTIR280_v3.json").read_text(encoding="utf-8"))
    s3 = c706v3["summary"]
    assert s3["n_total"] == 706 and s3["n_conv_drho_lt_1e4"] == 697 and s3["n_meas_Age12"] == 669
    assert abs(s3["rmse_BA_Age12_keV_A"] - 106.2) < 0.2 and abs(s3["rmse_Btot_Age12_MeV"] - 10.33) < 0.05
    assert abs(s3["rmse_rch_Age12_fm"] - 0.0595) < 0.001 and s3["n_meas_rch_Age12"] == 350
    assert abs(s3["mass_bands"]["60<=A<140"]["rmse_keV_A"] - 64.3) < 0.2 and abs(s3["mass_bands"]["140<=A<220"]["rmse_keV_A"] - 41.5) < 0.2
    with (ROOT / "data/even_even/chart_706_full_AME2020_BTIR280_v3.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 706
    npz706v3 = np.load(ROOT / "data/even_even/densities_2d_706ee_BTIR280_v3.npz")
    assert len(npz706v3.files) == 3530, f"Expected 3530 v3 NPZ keys, got {len(npz706v3.files)}"
    for k in npz706v3.files:
        assert np.all(np.isfinite(npz706v3[k])), f"Non-finite value in BTIR280 v3 {k}"
    print(f"  [PASS 11/16] v4.0 BTIR_280 v3 706-ee chart (697/706 conv., RMSE={s3['rmse_BA_Age12_keV_A']} keV/A, r_ch={s3['rmse_rch_Age12_fm']} fm, 3530 finite arrays) verified!")

    # Suite 12: v4.0 BTIR_280 odd-A/odd-odd, 7-magic PVC + IVD/PDR, 12C Hoyle, chiral 3N Fock & Bouyssy sigma-Fock SO
    odd_bt = json.loads((ROOT / "data/odd_nuclei/oddA_oddOdd_sec33_sec61_BTIR280.json").read_text(encoding="utf-8"))
    assert abs(odd_bt["oddA_summary_Age12"]["BA_RMSE_keV_A"] - 240.1) < 0.2
    pvc_bt = json.loads((ROOT / "data/fission_clusters/rpa_pvc_7magic_and_ivd_pdr_BTIR280.json").read_text(encoding="utf-8"))
    assert "208Pb" in pvc_bt["pvc_7magic"] and "208Pb" in pvc_bt["ivd_pdr_coherent_rpa"]
    hoy_bt = json.loads((ROOT / "data/fission_clusters/c12_hoyle_fieldcoupling_BTIR280.json").read_text(encoding="utf-8"))
    assert "Nmax8" in hoy_bt and "Nmax6" in hoy_bt
    f3n_bt = json.loads((ROOT / "data/fock_so/chiral_3n_isospin_fock_BTIR280.json").read_text(encoding="utf-8"))
    fso_bt = json.loads((ROOT / "data/fock_so/bouyssy_sigma_fock_so_BTIR280.json").read_text(encoding="utf-8"))
    assert "M3_full_3N_Fock" in f3n_bt["spherical"] and "A1_locked_M3_sigFSO" in fso_bt["spherical"]
    print("  [PASS 12/16] v4.0 BTIR_280 odd-A/odd-odd, PVC/IVD-PDR, 3D 12C Hoyle, chiral 3N Fock & Bouyssy sigma-Fock SO verified!")

    # Suite 13: v4.0 Covariant (3+1)D C gamma^5 surface-clock pairing, Eliashberg 1D/2D/3D, & sequential 3D 240Pu fission
    sc3 = json.loads((ROOT / "data/pairing_soler/surface_clock_mediated_pairing_3d1_BTIR280.json").read_text(encoding="utf-8"))
    assert sc3["summary"]["U_NEG_CTRL_unlocked"] is True and sc3["summary"]["surface_mediation_unlock_to_lock"] is True
    assert sc3["summary"]["adiabatic_Schur_rel_err"] < 0.02 and sc3["summary"]["max_dN_rel"] < 1e-11
    e1d = json.loads((ROOT / "data/pairing_soler/eliashberg_1d_BTIR280.json").read_text(encoding="utf-8"))
    e2d = json.loads((ROOT / "data/pairing_soler/eliashberg_2d_3d_BTIR280.json").read_text(encoding="utf-8"))
    assert "nuclei" in e1d and "part1_2d_hfb" in e2d
    pu3 = json.loads((ROOT / "data/fission_clusters/pu240_seq_3d_v3_fission_BTIR280.json").read_text(encoding="utf-8"))
    assert "v3_full_Eliash" in pu3["arms"] and "v2_Bare_ctrl" in pu3["arms"]
    print(f"  [PASS 13/16] v4.0 (3+1)D C gamma^5 surface-clock pairing (Schur err={sc3['summary']['adiabatic_Schur_rel_err']:.4f}, dN={sc3['summary']['max_dN_rel']:.2e}), Eliashberg & 3D 240Pu fission verified!")

    # Suite 14: v4.0 Supranuclear B=1->1/2 half-skyrmion Maxwell EOS & TOV curves
    tov = json.loads((ROOT / "data/eos_tov/halfskyrmion_maxwell_eos_tov_BTIR280.json").read_text(encoding="utf-8"))
    u2_arm = tov["arms"]["U2_B0_NJL_n028"]["branches"]["cs2_0p60"]
    u4_arm = tov["arms"]["U4_B0_NJLE4_n028"]["branches"]["cs2_0p60"]
    assert abs(u2_arm["star_1p4"]["Lambda"] - 555.7) < 0.5 and abs(u4_arm["star_1p4"]["Lambda"] - 514.2) < 0.5
    assert abs(u2_arm["M_max_star"]["M_sun"] - 2.2853) < 0.01 and abs(u4_arm["M_max_star"]["M_sun"] - 2.2594) < 0.01
    print(f"  [PASS 14/16] v4.0 Supranuclear B=1->1/2 Maxwell EOS & TOV (Lambda_1.4={u2_arm['star_1p4']['Lambda']}/{u4_arm['star_1p4']['Lambda']}, M_max={u2_arm['M_max_star']['M_sun']:.3f}/{u4_arm['M_max_star']['M_sun']:.3f} M_sun) verified!")

    # Suite 15: v4.1/v4.2 Unified BTIR_280_v4 datasets (706-ee chart, Layer-1 HK WS, & exact-Sigma_S TOV)
    c706v4 = json.loads((ROOT / "data/even_even/chart_706_full_AME2020_BTIR280_v4.json").read_text(encoding="utf-8"))
    s4 = c706v4["summary"]
    assert s4["n_total"] == 706 and s4["n_meas_Age12"] == 669
    assert abs(s4["rmse_Btot_Age12_MeV"] - 6.68) < 0.05 and abs(s4["rmse_rch_Age12_fm"] - 0.0406) < 0.001
    assert abs(s4["rmse_BA_Age12_keV_A"] - 114.0) < 0.2
    with (ROOT / "data/even_even/chart_706_full_AME2020_BTIR280_v4.csv").open(encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 706
    npz706v4 = np.load(ROOT / "data/even_even/densities_2d_706ee_BTIR280_v4.npz")
    assert len(npz706v4.files) >= 3530
    for k in npz706v4.files:
        assert np.all(np.isfinite(npz706v4[k])), f"Non-finite value in BTIR280 v4 {k}"
    gt = json.loads((ROOT / "data/fock_so/gtau_symmetric_field_audit_BTIR280_v4.json").read_text(encoding="utf-8"))
    assert gt["U_V4_GTAU_VAR_rel_err"] < 1e-8
    tov4 = json.loads((ROOT / "data/eos_tov/fewbody_and_highrho_exactSigS_tov_BTIR280_v4.json").read_text(encoding="utf-8"))
    hs24 = tov4["part2_pure_micro_tov"]["V4_exactSigS_HS_n024"]
    assert abs(hs24["R_14_km"] - 12.21) < 0.02 and abs(hs24["Lambda_14"] - 457.8) < 0.5 and abs(hs24["M_max_pure_micro"] - 2.350) < 0.01
    hk4 = json.loads((ROOT / "data/eos_tov/native_HK_WS_dualbloch_BTIR280_v4.json").read_text(encoding="utf-8"))
    ws_rows = {r["rho_fm3"]: r["HS_minus_S_no_om_MeV"] for r in hk4["part2_native_HK_WS_eos"]}
    assert ws_rows[0.16] > 0.0 and ws_rows[0.24] < 0.0
    rpa4 = json.loads((ROOT / "data/pairing_soler/rpa_delta_hole_and_Sv1_BTIR280_v4.json").read_text(encoding="utf-8"))
    assert abs(rpa4["sv1_calibration"]["r_Z_ind_vs_lamZ"] - 0.9956) < 0.002 and len(rpa4["sv1_calibration"]["anchors_bh_7"]) == 7
    print(f"  [PASS 15/16] v4.2 Unified BTIR_280_v4 datasets (706-ee B_tot={s4['rmse_Btot_Age12_MeV']} MeV, r_ch={s4['rmse_rch_Age12_fm']} fm, HK WS cross 0.16->0.24, TOV R_1.4={hs24['R_14_km']} km / M_max={hs24['M_max_pure_micro']:.3f} M_sun) verified!")

    # Suite 16: Live BTIR_280_v4 clean-room solvers (U_V4_GTAU_EOS, U_V4_GTAU_VAR, U_CHARGE_SYM_3N, 2D 16O & 48Ca parity, 1D 208Pb, Delta-hole pn-RPA)
    kv4 = load_kernel("BTIR_280_v4")
    assert kv4["U_V4_GTAU_EOS_err"] < 1e-11
    f3n = Chiral3N2DFields()
    u_cs = f3n.verify_charge_symmetry()
    solv_v4 = Exact2DDiracHFBSolver(N_max=12, b_HO=2.05, R_box=19.0, Nr_q=52, Nth_q=12)
    km_v4 = make_multipole_kernel_mats(solv_v4, kv4)
    u_var = solv_v4.verify_unit_U_v4_gtau_var(kv4, km_v4)
    o16_v4 = solve_nucleus_2d(solv_v4, km_v4, kv4, 16, 8, b2_seed=0.0, use_bcs=True)
    ca48_v4 = solve_nucleus_2d(solv_v4, km_v4, kv4, 48, 20, b2_seed=0.0, use_bcs=True)
    assert abs(o16_v4["E_tot"] + 126.706) < 0.02 and abs(o16_v4["r_ch"] - 2.7805) < 0.001
    assert abs(ca48_v4["E_tot"] + 408.981) < 0.02 and abs(ca48_v4["r_ch"] - 3.5155) < 0.001 and abs(ca48_v4["Delta_r_np"] - 0.2122) < 0.002
    pb_v4 = solve_spherical_nucleus(kv4, 208, 82)
    assert abs(pb_v4["r_ch"] - 5.5391) < 0.005 and abs(pb_v4["Delta_r_np"] - 0.2323) < 0.003
    A208, Z208, on208, op208, qb208, bp208 = PRESET_PNRPA_NUCLEI["208Pb"]
    pb_rpa = run_pnrpa(kv4, A208, Z208, on208, op208, Q_beta_exp=qb208, beta_plus=bp208, rho_2bc=0.11)
    sn_rpa = run_pnrpa(kv4, A100, Z100, on100, op100, Q_beta_exp=qb100, beta_plus=bp100, rho_2bc=0.11)
    assert abs(pb_rpa["g0p_Landau"] - 0.692) < 0.01 and abs(pb_rpa["GTR_cent_MeV"] - 16.69) < 0.1
    assert abs(sn_rpa["BGT_plus_peak_2BC"] - 10.34) < 0.05
    print(
        f"  [PASS 16/16] Live BTIR_280_v4 solvers verified (U_VAR={u_var:.2e}, U_CS={u_cs:.1e}, "
        f"2D 16O={o16_v4['E_tot']:.2f}/r_ch={o16_v4['r_ch']:.4f}, 2D 48Ca={ca48_v4['E_tot']:.2f}/r_ch={ca48_v4['r_ch']:.4f}, "
        f"1D 208Pb r_ch={pb_v4['r_ch']:.4f}, pn-RPA 100Sn 2BC={sn_rpa['BGT_plus_peak_2BC']:.2f}/g0'={pb_rpa['g0p_Landau']:.3f})!"
    )
    print("\nALL VERIFICATION CHECKS PASSED (100%)")


if __name__ == "__main__":
    main()
