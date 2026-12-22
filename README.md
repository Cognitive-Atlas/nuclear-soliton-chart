# Nuclear Soliton Chart (`nuclear-soliton-chart`)

[![Verify Solvers & Dataset](https://github.com/Cognitive-Atlas/nuclear-soliton-chart/actions/workflows/verify.yml/badge.svg)](https://github.com/Cognitive-Atlas/nuclear-soliton-chart/actions/workflows/verify.yml)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](LICENSE)

Open, zero-nuclear-fit **reference solvers + numerical dataset + verification suite** for emergent finite-nucleus structure, 2D/3D density profiles, odd–odd spectroscopy, Gamow–Teller / $\beta$-decay rates, fission barriers, and real-time `(3+1)D` unitary relativistic TDHF dynamics derived from topological chiral solitons anchored solely to $\Lambda_{\mathrm{QCD}}$.

> **Companion open-solver & open-data repository** for the Emergence Programme nuclear series (Emergence Papers X–XII: [`hal-05900993`](https://hal.science/hal-05900993), [`hal-05900994`](https://hal.science/hal-05900994), [`hal-05897175`](https://hal.science/hal-05897175)).
> **Release v1.1 (Open Solvers + Open Data)** — Ships both (i) the complete **3-tier benchmark dataset across 58 strategic nuclei ($A = 4$–$310$, $Z = 2$–$126$)** and (ii) **self-contained, clean-room Python reference solvers** (`solvers/`, pure NumPy/SciPy/SymPy) enabling any external researcher to reproduce every benchmark and run **new nuclei, charge-exchange responses, or `(3+1)D` giant resonances** on their own machine in seconds.

---

## Quick Start — Run Your Own Calculations in Seconds

Requirements: Python 3.10+ with `numpy`, `scipy`, and `sympy`.

```bash
# 1. Verify full SHA-256 dataset integrity + live solver unit checks (U0, U2, 3-kernel 208Pb)
python scripts/verify_dataset.py

# 2. Compare infinite-matter EOS, Coester saturation, and 1D 208Pb across all 3 zero-fit kernels (~3 s)
python solvers/run_eos_benchmark.py

# 3. Compute ANY even-even nucleus (Z, N) in exact 2D axial deformed Dirac-HFB (~5 s/seed)
python solvers/run_nucleus_2d.py --Z 82 --N 126 --kernel E4_DBHF --seeds 0.0
python solvers/run_nucleus_2d.py --Z 68 --N 98  --kernel E4_DBHF --seeds 0.0,0.30,-0.32
python solvers/run_nucleus_2d.py --Z 92 --N 146 --kernel M3_YM_Proca --seeds 0.0,0.28,-0.32

# 4. Run charge-exchange pn-RPA (GTR centroids, beta^- half-lives & 100Sn B(GT_+), ~1 s/nucleus)
python solvers/run_pnrpa.py --nucleus 208Pb --kernel E4_DBHF
python solvers/run_pnrpa.py --nucleus 100Sn --kernel E4_DBHF

# 5. Run real-time (3+1)D unitary relativistic TDHF (exact RK2, unitarity < 1e-10)
python solvers/run_rtdhf_3d1.py --nucleus 40Ca --mode IS2 --kernel E4_DBHF

# 6. Inspect the archived 58-nucleus 3-tier benchmark dataset
python scripts/example_load_and_inspect.py
```

---

## Physics Architecture (Zero Nuclear Fit Parameters)

All solvers and datasets use **zero adjusted nuclear force parameters** (no fitted Skyrme $t_i/x_i$, no fitted RMF $g_\sigma/g_\omega$, no empirical $V_{\mathrm{eff}}$ pairing strength, no empirical Gamow–Teller quenching factor):

- **Primary Production Kernel (`Kernel 1`: `E4_DBHF`, 100% self-consistent DBHF, zero external `DP-PV` table)**:
  - Nuclear matter: $\rho_{\mathrm{sat}} = 0.1357\;\mathrm{fm}^{-3}$, $E_{\mathrm{sat}}/A = -17.07\;\mathrm{MeV}$, $K_\infty = 302.4\;\mathrm{MeV}$, $S(0.16) = 34.16\;\mathrm{MeV}$, $L = 78.8\;\mathrm{MeV}$, $a_S = 17.29\;\mathrm{MeV}$.
  - Exact 2D axial deformed 4-component Dirac–HFB (`N_sh = 12` for $A \le 78$, `N_sh = 14` for $A \ge 90$) with exact 2D $\nabla\rho$ spin–orbit ($3N_{2\pi}$ + KSRF $\rho$-tensor at soliton-derived $\kappa_v = 2.448$), exact 2D Stancu–Brink–Flocard OPEP tensor current $\mathbf{J}_q$, and emergent Gor'kov–Melik-Barkhudarov $^1S_0$ BCS pairing.
- **Reference Swelling Kernel (`SC1_v5`)**:
  - Covariant Pauli–Villars in-medium swelling ($\rho_{\mathrm{sat}} = 0.1276$, $E_{\mathrm{sat}} = -16.39$, $K_\infty = 278.3$, $S = 31.63$, $L = 63.3\;\mathrm{MeV}$), retained for exact cross-verification across Papers X–XII.
- **Comparative Coester-Breaking Kernel (`Kernel 2`: `M3_YM_Proca`)**:
  - Incorporates 3D Yang–Mills color-string confinement ($\sigma_{\mathrm{YM}} = (440\;\mathrm{MeV})^2$) and KSRF Proca $\omega_0$ repulsion under full 3D variational chiral relaxation.
  - Breaks the unconfined chiral Coester line strictly from QCD inputs: $\rho_{\mathrm{sat}} = 0.1681\;\mathrm{fm}^{-3}$, $E_{\mathrm{sat}}/A = -15.42\;\mathrm{MeV}$, $L = 51.5\;\mathrm{MeV}$, $^{208}\mathrm{Pb}$ $r_{\mathrm{ch}} = 5.445\;\mathrm{fm}$ (`-1.02%` in 2D; `5.449 fm` `-0.95%` in 1D), exact 4-component Dirac + Uehling muonic $^{208}\mathrm{Pb}$ $2p_{1/2}\to 1s_{1/2}$ **`+0.99%`** (`5835.41 keV` at $g_A = 1.2754$; `-1.14%` at recoil $g_A = 1.220$, vs. `-2.92%` on `E4_DBHF`), and spontaneous prolate $^{238}\mathrm{U}$ ground state ($\beta_2 = +0.412$).

---

## Repository Layout

| Directory / File | Contents & Role |
|:---|:---|
| `solvers/kernel_io.py` | Loads self-contained locked kernels (`E4_DBHF`, `SC1_v5`, `M3_YM_Proca`) with exact $U_{\mathrm{med}}(0)=0$ vacuum asymptotics |
| `solvers/dirac_hfb_2d.py` | Clean-room exact 2D axial deformed Dirac–HFB + exact 2D $\nabla\rho$/tensor $\mathbf{J}_q$ + GMB-BCS + constrained fission |
| `solvers/dirac_sph_pnrpa.py` | Clean-room 1D spherical Dirac–HFB + charge-exchange `pn-RPA` (KSRF $\rho$ + MGS 2011 chiral 2BC + Fermi phase space) |
| `solvers/rtdhf_3d1.py` | Clean-room `(3+1)D` unitary relativistic TDHF (Cartesian KB-HO basis + padded 3D FFT Coulomb + RK2 propagator) |
| `solvers/run_*.py` | Ready-to-run CLIs (`run_eos_benchmark.py`, `run_nucleus_2d.py`, `run_pnrpa.py`, `run_rtdhf_3d1.py`) |
| `data/kernels/*.npz` & `b2_microscopic_tables.json` | Self-contained locked kernel archives (`E4_DBHF`, `SC1_v5`, `M3_YM_Proca`) + raw microscopic $B=1,2$ & EOS tables for re-implementation in any language |
| `data/tier1_chart_58nuc_E4_2d_exact.{csv,json}` | **58 nuclei ($^4\mathrm{He}$–$^{310}126$)**: $B/A$, $E_{\mathrm{rot}}^{\mathrm{rig}}$, $r_{\mathrm{ch}}$, $\Delta r_{np}$, $(\beta_2, \beta_4)$, central bubble ratio, $F_{\mathrm{ch}}(q)$ zeros, $S_{2n}$ chains, 7 exact $\alpha$-WKB channels ($\mathrm{RMSE}(r_{\mathrm{ch}}) = 0.1128\;\mathrm{fm}$) |
| `data/tier1_densities_2d_E4.npz` | Full 2D axial density grids $\rho_n(r,\cos\theta), \rho_p(r,\cos\theta)$ for all 58 nuclei |
| `data/tier1_coester_ym_proca_benchmark.json` | Side-by-side Kernel 1 vs. Kernel 2 (`M3`/`M4` YM+Proca) EOS, 1D/2D nuclei, $\mu\text{-}^{208}\mathrm{Pb}$ (`+0.90%` 1D / `+0.99%` exact 4-comp. Dirac), and 2D $^{238}\mathrm{U}$/$^{240}\mathrm{Pu}$ |
| `data/tier2_spectroscopy_pnrpa_beta.json` | **8 odd–odd multiplets (35 levels, $A=16$–$208$)** via antisymmetrized `ph-RPA` (`8/8` GS, 7-blind MAE **`85.8–89.7` keV**, $^{132}\mathrm{Sb}$ **`25.0–27.5` keV**) + 6-nucleus `pn-RPA` (incl. $^{100}\mathrm{Sn}$) |
| `data/tier3_rtdhf_3d1_clusters_fission.json` | `(3+1)D` unitary RTDHF time series $\Delta Q(t)$ & spectra $S(E)$ ($^{12}\mathrm{C}, ^{16}\mathrm{O}, ^{40}\mathrm{Ca}$ GQR `17.88/17.97` vs `17.84 MeV`), 2D exact-tensor fission ($^{240}\mathrm{Pu}, ^{298}\mathrm{Fl}$), 3D `AMP-GCM` Hoyle |
| `data/original_predictions.json` | 8 quantitative, falsifiable experimental predictions tagged by facility (FRIB, RIKEN-RIBF, SCRIT, JLab/MREX, Dubna, ISOLDE, S-DALINAC, TAMU/RCNP) |

## Epistemic Transparency & Open Frontiers

Every solver and dataset entry explicitly records both achieved precision and open physical boundaries:
- **Kernel 1 (`E4_DBHF`)** yields globally consistent deformations, radii ($\mathrm{RMSE}(r_{\mathrm{ch}}) = 0.1128\;\mathrm{fm}$), pairing, and sub-100 keV blind spectroscopy, while its unconfined chiral Coester offset ($\rho_{\mathrm{sat}} = 0.1357\;\mathrm{fm}^{-3}$, $E_{\mathrm{sat}} = -17.07\;\mathrm{MeV}$) slightly inflates radii ($+2$–$5\%$), gives a bulk volume offset ($\mathrm{RMSE}(B/A) = 693.5\;\mathrm{keV}/A$), and overbinds $^{26}\mathrm{O}$ (pointing to orbital-selective $T=3/2$ 3N repulsion).
- **Kernel 2 (`M3_YM_Proca`)** breaks the Coester bottleneck and brings $^{208}\mathrm{Pb}$ ($-0.95\%$), exact Dirac $\mu\text{-}^{208}\mathrm{Pb}$ (`+0.99%` / `-1.14%`), and prolate $^{238}\mathrm{U}$ into empirical agreement with zero nuclear fits, while its static adiabatic core remains stiff ($K_\infty \approx 395\;\mathrm{MeV}$), isolating the velocity-dependent Manton metric $M_{\mathrm{eff}}(R)$ and in-medium string tension $\sigma_{\mathrm{YM}}^*(\rho)$ as the explicit next development step.

## License

- **Datasets (`data/`)**: Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Solvers & verification scripts (`solvers/`, `scripts/`)**: **MIT License**.
