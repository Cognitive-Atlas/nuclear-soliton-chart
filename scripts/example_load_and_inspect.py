#!/usr/bin/env python3
"""Minimal example showing how to load and inspect `nuclear-soliton-chart` (Release v4.2.0, BTIR_280_v4)."""
from __future__ import annotations

import csv
import json
import pathlib
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

with (DATA / "even_even" / "chart_706_full_AME2020_BTIR280_v4.csv").open("r", encoding="utf-8") as f:
    chart = {r["nucleus"]: r for r in csv.DictReader(f)}

print(f"Loaded {len(chart)} nuclei from canonical BTIR_280_v4 even-even chart (100% IAEA/AME2020).")
for nm in ("12C", "16O", "48Ca", "60Ca", "120Sn", "132Sn", "172Yb", "208Pb", "298Fl"):
    r = chart[nm]
    print(
        f"  {nm:6s}: E/A={float(r['E_per_A_MeV']):7.4f} MeV  r_ch={float(r['r_ch_fm']):6.4f} fm  "
        f"dr_np={float(r['Delta_r_np_fm']):+6.3f} fm  b2={float(r['beta2']):+6.3f}  "
        f"Dn/Dp={float(r['Delta_n_MeV']):4.2f}/{float(r['Delta_p_MeV']):4.2f} MeV"
    )

npz = np.load(DATA / "even_even" / "densities_2d_706ee_BTIR280_v4.npz")
print(f"2D density archive (BTIR_280_v4): {len(npz.files)} arrays; 298Fl rp={npz['298Fl_rp'].shape}, peak={npz['298Fl_rp'].max():.4f} fm^-3")

tov = json.loads((DATA / "eos_tov" / "fewbody_and_highrho_exactSigS_tov_BTIR280_v4.json").read_text(encoding="utf-8"))
hs = tov["part2_pure_micro_tov"]["V4_exactSigS_HS_n024"]
print(
    f"Pure-micro causal exact-Sigma_S Maxwell TOV (n_1/2=0.24 fm^-3): "
    f"R_1.4={hs['R_14_km']:.2f} km, Lambda_1.4={hs['Lambda_14']:.1f}, "
    f"R_2.08={hs['R_208_km']:.2f} km, M_max={hs['M_max_pure_micro']:.3f} M_sun"
)

rpa = json.loads((DATA / "pairing_soler" / "rpa_delta_hole_and_Sv1_BTIR280_v4.json").read_text(encoding="utf-8"))
cal = rpa["sv1_calibration"]
rows6 = [r for r in rpa["sv1_rows_7"] if r["core"] != "56Ni"]
sv = np.array([r["S_v1"] for r in rows6], dtype=float)
al = np.array([r["exact_BH"]["alpha_med"] for r in rows6], dtype=float)
c_sv1 = float(np.dot(sv, al) / np.dot(sv, sv))
r_sv1 = float(np.corrcoef(sv, al)[0, 1])
mae_sv1 = 100.0 * float(np.mean(np.abs(c_sv1 * sv - al) / al))
print(
    f"Double-solution surface-clock S_v1 law (6 non-singular cores): "
    f"Pearson r={r_sv1:.4f}, MAE={mae_sv1:.2f}%, r(Z_ind, lam_Z)={cal['r_Z_ind_vs_lamZ']:.4f}"
)
