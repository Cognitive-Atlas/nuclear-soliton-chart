# Nuclear Soliton Chart (`nuclear-soliton-chart`)

[![Verify Solvers & Dataset](https://github.com/Cognitive-Atlas/nuclear-soliton-chart/actions/workflows/verify.yml/badge.svg)](https://github.com/Cognitive-Atlas/nuclear-soliton-chart/actions/workflows/verify.yml)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](LICENSE)

Open, **zero-nuclear-fit** reference solvers, numerical datasets, and SHA-256 verification suite for emergent finite-nucleus structure ($A = 2$--$310$), 2D/3D density profiles, odd--odd & odd-$A$ spectroscopy, Gamow--Teller / $\beta$-decay rates, 2D/3D triaxial fission barriers, 3D `AMP-GCM` clustering, deformed periodic orbits, unitary `(3+1)D` relativistic TDHF dynamics, and supranuclear neutron-star EOS derived from **one single unified field-driven microscopic soliton kernel (`BTIR_280_v4`, $d_{\mathrm{QMC}} = 0$, symmetric finite-range $(g_V, g_S, g_\tau)$, zero PDG imports; preserving prior `BTIR_280_v3`, `V3_PhiSol_unified`, & `v2.0` baselines)** anchored solely to $\Lambda_{\mathrm{QCD}}$.

> **Companion open-solver & open-data repository** for the Emergence Programme nuclear series (Emergence Papers X--XII: [`hal-05900993`](https://hal.science/hal-05900993), [`hal-05900994`](https://hal.science/hal-05900994), [`hal-05897175`](https://hal.science/hal-05897175)).
>
> **Release v4.2.0 (Unified `BTIR_280_v4` + Full Clean-Room `v4` Solvers — Two-Layer Architecture, Symmetric Finite-Range $(g_V, g_S, g_\tau)$, Layer-1 HK Wigner--Seitz $n_{1/2}^{\mathrm{HK}} = 0.239\;\mathrm{fm}^{-3}$, Pure-Micro Causal Exact-$\Sigma_S$ TOV & Full 706-Nucleus Chart)** —
> - **Live clean-room `BTIR_280_v4` solvers (`solvers/`)**: All reference CLIs (`run_eos_benchmark.py`, `run_nucleus_2d.py`, `run_pnrpa.py`, `run_rtdhf_3d1.py`) now default directly to **`BTIR_280_v4`**, implementing symmetric finite-range $(g_V, g_S, g_\tau)$ field couplings (`U_V4_GTAU_VAR = 1.87e-10`), exact isospin-resolved nonlocal chiral $3N_{2\pi}$ Fock (`solvers/chiral_3n_fock.py`), separated-LDA 6-core Nambu--Gor'kov/Eliashberg surface-phonon pairing, exact 2-body $\langle\hat{T}_{\mathrm{CM}}\rangle$, 4-component Inglis--Belyaev $\mathcal{I}_{\mathrm{IB}}$ / $E_{\mathrm{rot}}^{\mathrm{IB}}$, and exact $\Delta$-hole Lorentz--Lorenz `pn-RPA` screening — reproducing the archived 706-nucleus `v4` chart bit-for-bit (`16O`, `48Ca`, etc.) while keeping all preserved `BTIR_280_v3`, `V3_PhiSol_unified`, and `v2.0` kernels selectable and verified (`16/16` suites in `python scripts/verify_dataset.py`).
> - **Complete 706 even--even chart (`652/706 < 10^{-4}`, `706/706 < 5.75e-4`, $\max\rho_p = 0.0983\;\mathrm{fm}^{-3}$, `3,530` finite 2D arrays)**: **$\mathrm{RMSE}(B_{\mathrm{tot}}) = 6.68\;\mathrm{MeV}$** (**$6.23\;\mathrm{MeV}$** w/ $E_{\mathrm{rot}}^{\mathrm{IB}}$), $\mathrm{RMSE}(B/A) = 114.0\;\mathrm{keV}/A$ ($96.1$ rot; **$140 \le A < 220$: $36.8\;\mathrm{keV}/A$ [bias $-2.2$], $r_{\mathrm{ch}} = 0.0221\;\mathrm{fm}$**; **$A \ge 220$: $22.5\;\mathrm{keV}/A$ [bias $-1.7$]**), **$\mathrm{RMSE}(r_{\mathrm{ch}}) = 0.0406\;\mathrm{fm}$** ($0.0244\;\mathrm{fm}$ on $A \ge 140$), $S_{2n} = 1.988\;\mathrm{MeV}$, $91.1\%/74.9\%$ open-shell pairing ($S_{v1}$ Pearson $r = +0.9815, \mathrm{MAE} = 7.96\%$), $^{208}\mathrm{Pb}$ $\mu$-atom **$-0.54\%$ ($5746.83\;\mathrm{keV}$)** & $\Delta r_{np} = +0.2558\;\mathrm{fm}$ ($0.38\sigma$ PREX-2), exact Dirac $r_{\mathrm{ch}}^{\mathrm{rSO}}$ ($^{48}\mathrm{Ca}-^{40}\mathrm{Ca} = +0.0056\;\mathrm{fm}$).
> - **Spectroscopy, 3D Fission & Pure-Micro Causal TOV**: 116 odd-$A$ ($153.6\;\mathrm{keV}/A$), 24 odd--odd ($193.6\;\mathrm{keV}/A$), blind $\Delta$-hole `ph-RPA` **$8/8$ exact GS** ($g_0' = 0.689$), `pn-RPA` $^{208}\mathrm{Pb}$ GTR $18.89\;\mathrm{MeV}$, 7-magic PVC/IVD ($^{48}\mathrm{Ca}$ $\alpha_D = 2.04\;\mathrm{fm}^3$, $^{100}\mathrm{Sn}$ $B(\mathrm{GT}^+) = 6.93/6.20$), 3D $^{12}\mathrm{C}$ $0_2^+ = +7.29\;\mathrm{MeV}$, 3D $^{240}\mathrm{Pu}$ fission $10.59 \to +7.56\;\mathrm{MeV}$ ($-3.03\;\mathrm{MeV}$ at $\gamma = 11.9^\circ$), Layer-1 HK WS $n_{1/2}^{\mathrm{HK}} = 0.239\;\mathrm{fm}^{-3}$ (Dual-Bloch $47.5 \to 507.8\;\mathrm{MeV}$), and pure-micro exact-$\Sigma_S$ Maxwell TOV ($R_{1.4} = 12.21\;\mathrm{km}, \Lambda_{1.4} = 457.8, R_{2.08} = 12.10\;\mathrm{km}, M_{\max} = 2.350\,M_\odot$ at $\rho_{\mathrm{caus}} = 0.831\;\mathrm{fm}^{-3}$).
>
> **Preserved Historical Baselines (`v4.0` `BTIR_280_v3`, `v3.1`/`v3.0` `V3_PhiSol_unified`, `v2.0` `data/archival_v2/`)**: Every prior release dataset, 2D density archive, locked kernel, and solver path remains intact and verified by `python scripts/verify_dataset.py` (`16/16` suites).

---

## Quick Start — Run Your Own Calculations in Seconds

Requirements: Python 3.10+ with `numpy`, `scipy`, and `sympy`.

```bash
# 1. Verify full SHA-256 manifest + v4.2/v4.0/v3.1/v3.0 datasets + live BTIR_280_v4 & V3 solvers (~30 s)
python scripts/verify_dataset.py

# 2. Compare infinite-matter EOS and 1D spherical 208Pb across all 7 locked zero-fit kernels
python solvers/run_eos_benchmark.py

# 3. Compute ANY even-even nucleus (Z, N) in exact 2D axial deformed Dirac-HFB (canonical BTIR_280_v4 default)
python solvers/run_nucleus_2d.py --Z 8  --N 8   --kernel BTIR_280_v4 --seeds 0.0
python solvers/run_nucleus_2d.py --Z 20 --N 28  --kernel BTIR_280_v4 --seeds 0.0
python solvers/run_nucleus_2d.py --Z 70 --N 102 --kernel BTIR_280_v4 --seeds 0.0,0.30,-0.30

# 4. Run zero-fit charge-exchange pn-RPA (v4 OTW+Fock+Delta-hole screening + chiral 2BC)
python solvers/run_pnrpa.py --nucleus all --kernel BTIR_280_v4

# 5. Run real-time (3+1)D unitary relativistic TDHF (exact RK2, unitarity < 1e-10)
python solvers/run_rtdhf_3d1.py --nucleus 40Ca --mode IS2 --kernel BTIR_280_v4

# 6. Load and inspect the canonical BTIR_280_v4 nuclear chart, 2D densities, RPA & TOV highlights
python scripts/example_load_and_inspect.py
```

---

## Canonical Physics Architecture (`BTIR_280_v4`, Zero Nuclear Fits)

All primary `v4.2.0` solvers and datasets run strictly on **`BTIR_280_v4`** with **zero adjusted nuclear parameters** and **zero PDG/NO2B imports**, anchored exclusively to $\Lambda_{\mathrm{QCD}}$ (plus explicit $m_\pi$):

- **Single-Lagrangian Soliton Closure ($B = 1$--$4$ & Nuclear Matter)**:
  - Self-consistent purely fermionic soliton at $\mu_{\mathrm{IR}} = 280\;\mathrm{MeV}$: $M_N^{\mathrm{sol}} = 940.98\;\mathrm{MeV}$, $g_A = 1.220$, chiral Ward scalar coupling $g_S^{\mathrm{Ward}} = 9.7446$, $m_\sigma = 732.24\;\mathrm{MeV}$, running 4D HLS vector coupling $g_V^{\mathrm{HLS}} = 5.912$, $m_\rho^{\mathrm{HLS}} = 777.62\;\mathrm{MeV}$, $e_{\mathrm{Sk}} = 8.3608$, $\kappa_v^{(D_2)} = 4.131$, $\Delta_{N\Delta} = 209.4\;\mathrm{MeV}$, $\sigma_{\pi N} = 34.65\;\mathrm{MeV}$, **$d_{\mathrm{QMC}} = 0$** (enforced by sea concavity), exact $1/\pi$ $c_1$ $2\pi$ exchange, melted $E_4^*$, 3-soliton OTW repulsion, and Jastrow-correlated Fock exchange.
  - Infinite-matter saturation (`BTIR_280_v4` / exact-$\Sigma_S$ `BTIR_280_v4b`): $\rho_{\mathrm{sat}} = 0.1544 / 0.1518\;\mathrm{fm}^{-3}$, $E_{\mathrm{sat}}/A = -16.52 / -16.17\;\mathrm{MeV}$, $K_\infty = 283.6 / 275.9\;\mathrm{MeV}$, $S_{\mathrm{sat}} = 32.57 / 32.66\;\mathrm{MeV}$, $L_{\mathrm{sat}} = 56.8 / 59.3\;\mathrm{MeV}$.
  - Few-body ($B = 2$--$4$): 9-channel $NN$ phase-shift MAE $3.50^\circ / 4.78^\circ$, $N_q = 20$ $^3\mathrm{H}$ ($-5.297\;\mathrm{MeV}$ bare / $-8.900\;\mathrm{MeV}$ SRG $2.5$), $^4\mathrm{He}$ ($-35.744\;\mathrm{MeV}$).
- **Symmetric Finite-Range Field Couplings & Exact 2D/3D Finite-Nucleus Chart ($A = 4$--$310$)**:
  - Field-driven densities $\rho_V = [K_V * \rho_0]/J_0^V$, $\rho_S = [K_S * \rho_0]/J_0^S$ and symmetric finite-range isovector coupling $V_\tau = g_\tau(\rho_V)[g_\tau(\rho_V)\rho_1 * V_\tau^{\mathrm{fin}}]$ guaranteeing unconditional UV Landau stability $1 + F'_0(q) \ge 1$ (`U_V4_GTAU_EOS < 1e-11`, `U_V4_GTAU_VAR = 1.87e-10`), exact isospin-resolved nonlocal chiral $3N_{2\pi}$ Fock ($B_{3N}^q(\tau_q - \tau_q^{\mathrm{TF}})$, asymmetric SO, tensor), Bouyssy $\sigma$-Fock SO, exact 2-body $\langle\hat{T}_{\mathrm{CM}}\rangle$, and separated-LDA 6-core Nambu--Gor'kov/Eliashberg surface-phonon pairing.
  - **Complete 706 even--even nuclei** (`63/63` even-$Z$, `100%` of all `663` measured IAEA/AME2020 nuclei + `15` evaluated SHE + `28` drip-line/$N=184$ predictions; `3,530` finite 2D density arrays): **$\mathrm{RMSE}(B_{\mathrm{tot}}) = 6.68\;\mathrm{MeV}$** (`6.23 MeV` w/ $E_{\mathrm{rot}}^{\mathrm{IB}}$), $\mathrm{RMSE}(B/A) = 114.0\;\mathrm{keV}/A$ (`96.1` rot; **$36.8\;\mathrm{keV}/A$** on $140 \le A < 220$ and **$22.5\;\mathrm{keV}/A$** on $A \ge 220$), **$\mathrm{RMSE}(r_{\mathrm{ch}}) = 0.0406\;\mathrm{fm}$** (`0.0244 fm` on $A \ge 140$), $\mathrm{RMSE}(S_{2n}) = 1.988\;\mathrm{MeV}$, sharp $^{60}\mathrm{Ca}$ drip, $^{208}\mathrm{Pb}$ $\mu$-atom **$-0.54\%$ ($5746.83\;\mathrm{keV}$)** & $\Delta r_{np} = +0.2558\;\mathrm{fm}$.
  - **Spectroscopy, BMF & Supranuclear EOS**: `116` odd-$A$ (`153.6 keV/A` on $A \ge 12$), `24` odd--odd (`193.6 keV/A`), blind $\Delta$-hole `ph-RPA` (`8/8` GS, $g'_0 = 0.689$), `pn-RPA` ($^{208}\mathrm{Pb}$ GTR $18.89\;\mathrm{MeV}$), 7-magic PVC/IVD ($^{48}\mathrm{Ca}$ $\alpha_D = 2.04\;\mathrm{fm}^3$), 3D $^{12}\mathrm{C}$ $0_2^+ = +7.29\;\mathrm{MeV}$, 3D triaxial $^{240}\mathrm{Pu}$ fission ($10.59 \to +7.56\;\mathrm{MeV}$ at $\gamma = 11.9^\circ$), Layer-1 HK Wigner--Seitz skyrmion-to-half-skyrmion transition at $n_{1/2}^{\mathrm{HK}} = 0.239\;\mathrm{fm}^{-3}$, and pure-microscopic causal exact-$\Sigma_S$ Maxwell TOV ($R_{1.4} = 12.21\;\mathrm{km}$, $\Lambda_{1.4} = 457.8$, $R_{2.08} = 12.10\;\mathrm{km}$, $M_{\max} = 2.350\,M_\odot$ at $\rho_{\mathrm{caus}} = 0.831\;\mathrm{fm}^{-3}$).

---

## Repository Layout

| Directory / File | Contents & Role |
|:---|:---|
| `data/kernels/BTIR_280_v4_locked_kernel.npz` & `BTIR_280_v4b_exactSigS_kernel.npz` | **v4.2 Canonical locked kernels (`34` arrays each)**: Ward $g_S = 9.7446$, running HLS $g_V^{\mathrm{HLS}} = 5.912$, $\kappa_v^{(D_2)} = 4.131$, $d_{\mathrm{QMC}} = 0$, symmetric finite-range $(g_V, g_S, g_\tau)$ + exact-$\Sigma_S$ companion |
| `data/kernels/soliton_fpi_formfactor_BTIR280.json` & `b2_9ch_phases_BTIR280_v4.json` | Exact hedgehog soliton $F_{\pi NN}^{\mathrm{sol}}(q)$ form factor (for $\Delta$-hole screening) & 9-channel $NN$ scattering phases |
| `data/even_even/chart_706_full_AME2020_BTIR280_v4.{csv,json}` & `densities_2d_706ee_BTIR280_v4.npz` | **v4.2 Complete 706-ee unified `v4` chart (`3,530` finite 2D arrays)**: `RMSE(B_tot)=6.68 MeV` (`6.23` rot), `RMSE(B/A)=114.0/96.1 keV/A` (`22.5` for $A\ge 220$), `r_ch=0.0406 fm` |
| `data/odd_nuclei/oddA_oddOdd_pvc_ivd_rSO_BTIR280_v4.json`, `oddA_116nuc_BTIR280_v4.csv`, `oddOdd_24nuc_BTIR280_v4.csv` | **v4.2 Odd nuclei, $\mu$-atom, PVC/IVD & exact Dirac $r_{\mathrm{ch}}^{\mathrm{rSO}}$**: `116` odd-$A$ (`153.6 keV/A`), `24` odd--odd (`193.6 keV/A`), $\mu$-$^{208}\mathrm{Pb}$ `5746.83 keV` (`-0.54%`) |
| `data/pairing_soler/rpa_delta_hole_and_Sv1_BTIR280_v4.json` | **v4.2 RPA, $\Delta$-hole & $S_{v1}$ suite**: 7-core RPA+Eliashberg ($S_{v1}$ $r=+0.9815$, `MAE=7.96%`), blind `8/8` `ph-RPA` ($g'_0=0.689$), `pn-RPA` |
| `data/fission_clusters/c12_hoyle_and_3d_fission_BTIR280_v4.json` | **v4.2 3D BMF suite**: $^{12}\mathrm{C}$ `3D AMP-GCM` ($0_2^+=+7.29\;\mathrm{MeV}$) & 3D triaxial fission ($^{240}\mathrm{Pu}$ `+7.56 MeV` at $\gamma=11.9^\circ$) |
| `data/fock_so/{chiral_3n_isospin_tables_BTIR280,gtau_symmetric_field_audit_BTIR280_v4,exactSigS_dbhf_band_BTIR280_v4}.json` | **v4.2 Fock, $g_\tau$ & $\Sigma_S$ suite**: self-contained chiral $3N_{2\pi}$ Pauli tables, `U_V4_GTAU_VAR=1.87e-10` audit, & exact-$\Sigma_S$ DBHF band |
| `data/eos_tov/{fewbody_and_highrho_exactSigS_tov,native_HK_WS_dualbloch}_BTIR280_v4.json` | **v4.2 Few-body, Layer-1 HK WS & TOV**: $^3\mathrm{H}/^4\mathrm{He}$, Layer-1 HK $n_{1/2}^{\mathrm{HK}}=0.239\;\mathrm{fm}^{-3}$, & causal Maxwell TOV ($R_{1.4}=12.21\;\mathrm{km}$, $\Lambda_{1.4}=457.8$, $M_{\max}=2.350\,M_\odot$) |
| `solvers/{kernel_io,chiral_3n_fock,dirac_hfb_2d,dirac_sph_pnrpa,rtdhf_3d1,rotational_ib_2d,cranking_tv_2d}.py` | Clean-room Python solvers (`MIT`, pure NumPy/SciPy/SymPy) defaulting to **`BTIR_280_v4`** with full backwards-compatibility across all 7 kernels |
| `solvers/run_*.py` | CLI entrypoints (`run_eos_benchmark.py`, `run_nucleus_2d.py`, `run_pnrpa.py`, `run_rtdhf_3d1.py`) |
| `scripts/{verify_dataset,example_load_and_inspect}.py` | 16-suite SHA-256 + live `BTIR_280_v4`/`V3`/`v2` solver verifier & quick inspection script |
| `data/original_predictions.json` | **11 quantitative falsifiable predictions (`P1`--`P11`)** spanning canonical `BTIR_280_v4` and preserved `v4.0`/`v3.1` baselines |
| `data/kernels/BTIR_280_locked_kernel.npz` & `data/*/*_BTIR280*.{csv,json,npz}` | Preserved `v4.0` (`BTIR_280_v3`) unified baseline (`15` files, `3,530` 2D arrays, `RMSE(B/A)=106.2 keV/A`) |
| `data/kernels/V3_PhiSol_unified_kernel.npz` & `data/*/*_V3*.{csv,json,npz}` | Preserved `v3.1`/`v3.0` (`V3_PhiSol_unified`) baseline (`3,530` + `850` + `232` 2D arrays, RTDHF, cavities, BMF) |
| `data/archival_v2/` & `data/kernels/{E4_DBHF,SC1_v5,M3_YM_Proca}_kernel.npz` | Preserved `v2.0` pre-unification archives (`24` files) |

---

## Epistemic Transparency & Open Frontiers

Every dataset and solver explicitly distinguishes **Layer-1 pure-emergence derivations** (heat-kernel Wigner--Seitz skyrmion crystal, exact soliton form factors, covariant Dirac--Soler surface-clock pairing) from **Layer-2 tractable finite-nucleus chart solvers** (2D/3D relativistic Hartree--Fock--Bogoliubov with zero nuclear fit parameters), and discloses remaining open frontiers:

- **Resolved in `BTIR_280_v4`**: Actinide volume overbinding of `v3` ($-94.3\;\mathrm{keV}/A$) is eliminated ($A \ge 220$: $22.5\;\mathrm{keV}/A$, bias $-1.7\;\mathrm{keV}/A$); the zero-range isovector UV instability is eliminated by symmetric finite-range $g_\tau$ ($1 + F'_0(q) \ge 1$ everywhere); and the supranuclear half-skyrmion transition density is derived directly in Layer-1 ($n_{1/2}^{\mathrm{HK}} = 0.239\;\mathrm{fm}^{-3}$) with causal exact-$\Sigma_S$ TOV ($R_{1.4} = 12.21\;\mathrm{km}$, $M_{\max} = 2.350\,M_\odot$).
- **Open frontiers explicitly disclosed**:
  1. **Light-nucleus mean-field limit ($12 \le A < 60$)**: residual overbinding/spread in light nuclei where axial mean-field misses $4\alpha$/cluster correlations and beyond-mean-field configuration mixing.
  2. **2D shape competition & transitional nuclei**: oblate/prolate energy differences of $\sim 0.5$--$1.5\;\mathrm{MeV}$ in soft transitional rotors remain sensitive to triaxial $\gamma$-degree of freedom and full 3D GCM projection.
  3. **Drip-line & shell-closure fine structure**: neutron-rich $^{26}\mathrm{O}$ binding and $^{56,78}\mathrm{Ni}$ single-particle ordering sensitivity to orbital-selective $T = 3/2$ $3N$ repulsion and continuum coupling.
  4. **Direct nucleus-by-nucleus RPA+Eliashberg vs. 6-core propagation**: the 706-nucleus chart propagates the exact 6-core `v4` RPA+Eliashberg law ($S_{v1}$ validated to $r = +0.9815, \mathrm{MAE} = 7.96\%$); progressive nucleus-by-nucleus direct local `v4` RPA+Eliashberg and full-3D high-$Q$ fission runs beyond fixed $N_{\max} = 10$ are hosted here as ongoing open benchmarks.
  5. **1D spherical `pn-RPA` core comparison**: the archived `rpa_delta_hole_and_Sv1_BTIR280_v4.json` `pn-RPA` table (`208Pb` GTR `18.42 / 18.89 MeV`) used the pre-$g_\tau$ 1D spherical core, whereas the live `BTIR_280_v4` CLI uses the full symmetric-$g_\tau$ 1D spherical core (`208Pb` $g'_0 = 0.692$, GTR `16.45 / 16.69 MeV`; $^{100}\mathrm{Sn}$ $B(\mathrm{GT}^+) = 12.58 \to 10.34$ identical to $0.01$).

## License

- **Datasets (`data/`)**: Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Solvers & verification scripts (`solvers/`, `scripts/`)**: **MIT License**.
