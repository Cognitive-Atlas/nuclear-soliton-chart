#!/usr/bin/env python3
"""Minimal example showing how to load and inspect `nuclear-soliton-chart` (Release v3.0)."""
from __future__ import annotations

import csv, json, pathlib
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

with (DATA / "even_even" / "chart_168_V3_PhiSol_unified.csv").open("r", encoding="utf-8") as f:
    chart = {r["nucleus"]: r for r in csv.DictReader(f)}

print(f"Loaded {len(chart)} nuclei from canonical V3_PhiSol_unified even-even chart.")
for nm in ("12C", "20Ne", "28Si", "48Ca", "60Ca", "132Sn", "172Yb", "208Pb", "298Fl"):
    r = chart[nm]
    print(f"  {nm:6s}: E/A={float(r['E_per_A_MeV']):7.3f} MeV  r_ch={float(r['r_ch_fm']):5.3f} fm  "
          f"dr_np={float(r['Delta_r_np_fm']):+6.3f} fm  b2={float(r['beta2']):+6.3f}  bub={float(r['rho_p_bubble_ratio']):4.2f}")

npz = np.load(DATA / "even_even" / "densities_2d_168ee_V3_PhiSol_unified.npz")
print(f"2D density archive: {len(npz.files)} arrays; 298Fl rp={npz['298Fl_rp'].shape}, peak={npz['298Fl_rp'].max():.4f} fm^-3")

t3 = json.loads((DATA / "tier3_rtdhf_3d1_fission_V3.json").read_text(encoding="utf-8"))
for nm in ("12C", "16O", "40Ca"):
    gmr = t3["rtdhf_3d1"][nm]["modes"]["GMR_IS0"]["E_centroid_MeV"]
    gqr = t3["rtdhf_3d1"][nm]["modes"]["GQR_IS2"]["E_centroid_MeV"]
    print(f"(3+1)D IS-RTDHF {nm:4s}: ISGMR centroid = {gmr:.2f} MeV | ISGQR centroid = {gqr:.2f} MeV")

iv = json.loads((DATA / "rtdhf_3d1" / "isovector_pdr_7nuc_V3.json").read_text(encoding="utf-8"))
pb_iv = iv["nuclei"]["208Pb"]["channels"]["IVD_z"]
print(f"(3+1)D IVD-RTDHF 208Pb: G={pb_iv['E_peak_G_MeV']:.2f} MeV, cent={pb_iv['E_centroid_GDR_MeV']:.2f} MeV, "
      f"alpha_D={pb_iv['alpha_D_fm3']:.3f} fm^3, PDR={pb_iv['PDR_le10p5_m1_pct']:.2f}%")
