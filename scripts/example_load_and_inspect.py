#!/usr/bin/env python3
"""Minimal example showing how experimentalists can load and inspect `nuclear-soliton-chart`."""
from __future__ import annotations

import csv, json, pathlib
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

with (DATA / "tier1_chart_58nuc_E4_2d_exact.csv").open("r", encoding="utf-8") as f:
    chart = {r["nucleus"]: r for r in csv.DictReader(f)}

print(f"Loaded {len(chart)} nuclei from Tier-1 2D exact chart.")
for nm in ("12C", "20Ne", "28Si", "48Ca", "132Sn", "166Er", "208Pb", "240Pu", "298Fl"):
    r = chart[nm]
    print(f"  {nm:6s}: E/A={float(r['E_per_A_MeV']):7.3f} MeV  r_ch={float(r['r_ch_fm']):5.3f} fm  "
          f"dr_np={float(r['Delta_r_np_fm']):+6.3f} fm  b2={float(r['beta2']):+6.3f}  bub={float(r['rho_p_bubble_ratio']):4.2f}")

npz = np.load(DATA / "tier1_densities_2d_E4.npz")
print(f"2D density grid shape for 298Fl: rho_p={npz['298Fl_rho_p'].shape}, peak={npz['298Fl_rho_p'].max():.4f} fm^-3")

t3 = json.loads((DATA / "tier3_rtdhf_3d1_clusters_fission.json").read_text(encoding="utf-8"))
for nm in ("12C", "16O", "40Ca"):
    gmr = t3["rtdhf_3d1"][nm]["modes"]["GMR_IS0"]["E_centroid_MeV"]
    gqr = t3["rtdhf_3d1"][nm]["modes"]["GQR_IS2"]["E_centroid_MeV"]
    print(f"(3+1)D RTDHF {nm:4s}: ISGMR centroid = {gmr:.2f} MeV | ISGQR centroid = {gqr:.2f} MeV")
