# Dataset Card — `nuclear-soliton-chart` (Release v3.0 — Unified `V3_PhiSol_unified`)

- **Generated**: 2026-12-25
- **Author**: Fabien Déchery (Cognitive Atlas, ORCID `0009-0004-3609-4683`)
- **License**: **CC BY 4.0** (`data/`) · **MIT** (`solvers/`, `scripts/`)
- **Nuclear Fit Parameters**: **0** (single strong scale $\Lambda_{\mathrm{QCD}}$, native $K_{\max}=14$ $\Phi_{\mathrm{sol}}(362)$ at $g_A = 1.1633$, HLS $g_{\mathrm{BWZ}} = 5.4482$, QMC $d_{\mathrm{QMC}} = 0.118\;\mathrm{fm}$, zero external KSRF/$\chi$EFT imports)
- **Experimental Reference Snapshot**: IAEA LiveChart REST API (ENSDF/AME2020 evaluated databases)
- **Quadrupole Convention**: Exact Bohr--Mottelson normalization $\beta_2 = \frac{\sqrt{5\pi}}{3 A R_{\mathrm{eq}}^2} Q_{20}$ with $R_{\mathrm{eq}}^2 = \frac{5}{3}\langle r^2\rangle$ across all tables and solvers.
- **Associated Preprints**: `hal-05900993` (E2-X), `hal-05900994` (E2-XI), `hal-05897175` (E2-XII)

## Canonical v3.0 Datasets (`V3_PhiSol_unified`)

1. **`data/kernels/V3_PhiSol_unified_kernel.npz`** & **`v3_4arm_closure_and_b2_tables.json`** — Single unified locked kernel (`39` keys, `U3 = 0.00` exact vacuum reload, $f_{3N}^{\mathrm{so}} = 0.5481$, $\kappa_v^\rho = 0$ zero-double-counting flag) plus 4-arm (`V3A..V3D`) and `QMC-KG` vs. `strict_nd4` sensitivity audit.
2. **`data/even_even/chart_168_V3_PhiSol_unified.{csv,json}`** & **`densities_2d_168ee_V3_PhiSol_unified.npz`** — Full 168 even--even (+2 boundary) nuclear chart (`137` $A \ge 12$ AME2020 anchors: `RMSE(B/A)=282.1 keV/A`, `RMSE(B_tot)=14.3 MeV`, `RMSE(r_ch)=0.0720 fm`, exact $^{60}\mathrm{Ca}$ drip line, 14 $\alpha$-WKB channels) and **850 finite 2D axial density arrays** (zero NaN/Inf).
3. **`data/even_even/rotational_spectra_168_V3_vs_ENSDF.csv`** & **`cranking_TV_18rotors_V3.json`** — Inglis--Belyaev rotational bands ($B(E2)$ median `0.948`, $n=33$) and 18 warm-started covariant Thouless--Valatin rotors (`max|db2|=0.014`, median boost `+9.51%`).
4. **`data/odd_nuclei/oddA_spectra_116_V3_vs_ENSDF.{csv,json}`**, **`oddOdd_doublets_24_V3_vs_ENSDF.{csv,json}`**, **`oddA_multiorb_arimahorie_clusters_V3.json`** — 116 odd-$A$ (`RMSE(B/A)=210.1 keV/A`, $^{17}\mathrm{O}$ $5/2^+$ healed) + 24 odd--odd ENSDF comparisons, 9 multi-orbital SCF checks, Arima--Horie spin polarization ($g_0'=199.5$, clean $n=5$: `0.667 -> 0.640 mu_N`), and 3D $^{9}\mathrm{Be}/^{13}\mathrm{C}$ molecular orbitals.
5. **`data/tier1_chart_58nuc_V3_2d_exact.{csv,json}`** & **`tier1_densities_2d_V3.npz`** — 58-nucleus Tier-1 subset (`RMSE(B/A)=312.6 keV/A`, `RMSE(r_ch)=0.0566 fm`, `232` finite 2D arrays).
6. **`data/tier2_spectroscopy_pnrpa_beta_V3.json`** — Zero-double-counting blind 8-multiplet (35-level) `ph-RPA` (`8/8` GS, blind-7 `117.4 keV`, $g_0'=0.664$) and 6-nucleus native-MGS 2BC `pn-RPA` ($^{100}\mathrm{Sn}$ $12.73 \to 9.55$).
7. **`data/tier3_rtdhf_3d1_fission_V3.json`** & **`data/rtdhf_3d1/isovector_pdr_7nuc_V3.json`** — Unitary `(3+1)D` IS-RTDHF ($^{40}\mathrm{Ca}$ ISGQR `17.88` / cent. `17.81 MeV`), 7-nucleus IVD/PDR RTDHF ($^{20}\mathrm{Ne}$ `7.15 MeV` splitting, $^{48}\mathrm{Ca}$ $\alpha_D = 2.397\;\mathrm{fm}^3$ [$N_{\max}=7$: `2.421`, `1.00%`], $^{208}\mathrm{Pb}$ $G=12.99$ / cent. `$13.33\;\mathrm{MeV}$`, PDR `$9.2%$`, unitarity $\le 1.03\times 10^{-11}$), and exact 2D tensor fission ($^{240}\mathrm{Pu}$ `8.72 MeV`, $^{298}\mathrm{Fl}$ `+2.14 MeV`).
8. **`data/fission_clusters/pu240_octupole_and_12C_hoyle_V3.json`** — Reflection-asymmetric octupole fission ($^{240}\mathrm{Pu}$ `-10.41..-13.76 MeV`) and 10-cfg $^{12}\mathrm{C}$ `3D AMP-GCM` promoting the dilated bent-$3\alpha$ Hoyle state directly to `$0_2^+$` ($r_{\mathrm{ch}}=3.265\;\mathrm{fm}$, $M(E0)=5.21\;\mathrm{fm}^2$). **Explicit exclusion**: $^{20}\mathrm{Ne}$ MR-EDF projection is excluded due to a confirmed spurious non-analytic EDF pole.
9. **`data/orbits_debroglie/cavities_7nuc_V3.json`** — $\Phi_{\mathrm{sol}}(362)$ rest clocks ($940.98 \to 723.34\;\mathrm{MeV}$), Lorentz lock ($\le 3.73\times 10^{-16}$), and 7 deformed 2D Dirac cavities (`22` orbits $p=2,3$, phase harmony $\le 2.47\times 10^{-16}$).
10. **`data/original_predictions.json`** — 9 falsifiable experimental predictions (`P1`--`P9`).

## Archival `v2.0` Pre-Unification Datasets (`data/archival_v2/`)
All 21 `v2.0` (`E4_DBHF` / `SC1_v5` / `M3_YM_Proca`) pre-unification files remain intact under `data/archival_v2/` alongside `data/kernels/{E4_DBHF,SC1_v5,M3_YM_Proca}_kernel.npz` for exact historical comparison.
