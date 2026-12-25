# Nuclear Soliton Chart (`nuclear-soliton-chart`)

[![Verify Solvers & Dataset](https://github.com/Cognitive-Atlas/nuclear-soliton-chart/actions/workflows/verify.yml/badge.svg)](https://github.com/Cognitive-Atlas/nuclear-soliton-chart/actions/workflows/verify.yml)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-lightgrey.svg)](LICENSE)

Open, **zero-nuclear-fit** reference solvers, numerical datasets, and SHA-256 verification suite for emergent finite-nucleus structure ($A = 2$--$310$), 2D/3D density profiles, odd--odd & odd-$A$ spectroscopy, Gamow--Teller / $\beta$-decay rates, 2D/octupole fission barriers, 3D `AMP-GCM` clustering, deformed periodic orbits, and unitary `(3+1)D` relativistic TDHF dynamics derived from **one single unified microscopic soliton kernel (`V3_PhiSol_unified`)** anchored solely to $\Lambda_{\mathrm{QCD}}$.

> **Companion open-solver & open-data repository** for the Emergence Programme nuclear series (Emergence Papers X--XII: [`hal-05900993`](https://hal.science/hal-05900993), [`hal-05900994`](https://hal.science/hal-05900994), [`hal-05897175`](https://hal.science/hal-05897175)).
> **Release v3.1 (Complete 706-Nucleus 100% IAEA/AME2020 Chart + Beyond-Mean-Field EDF RPA/PVC, 3D Triaxial Fission & Alias-Free Hoyle on Locked `V3_PhiSol_unified`)** — Builds strictly on the unchanged `v3.0` locked zero-fit kernel (zero parameter changes!) by extending the exact-2D chart to **100% of all 663 experimentally measured IAEA/AME2020 even--even nuclei (`706` nuclei, `63/63` even-$Z$ elements, `3,530` finite 2D arrays)** and adding 7-magic EDF-consistent RPA/PVC, 3D parity-blocked triaxial fission ($N_{\max}=10\to 12$), and alias-free `Euler` $=8^3$ $N_{\max}=8$ Hoyle convergence. Originally Replaces the archival 3-point `v2.0` Pareto split (`E4_DBHF` / `SC1_v5` / `M3_YM_Proca`, preserved in `data/archival_v2/` for reproducibility) with **one single zero-fit microscopic closure** built directly from the native $K_{\max}=14$ purely fermionic soliton $\Phi_{\mathrm{sol}}(362)$ ($g_A = 1.1633$, HLS vector coupling $g_{\mathrm{BWZ}} = e(4\pi^2)/\sqrt{2} = 5.4482$, Guichon QMC polarizability $d_{\mathrm{QMC}} = 0.118\;\mathrm{fm}$, Bouyssy Dirac--Fierz Fock exchange $\eta_V = 0.654$, and internally derived $3N_{2\pi}$ LECs, with **zero external KSRF/$\chi$EFT imports** and **zero nuclear fits**).

---

## Quick Start — Run Your Own Calculations in Seconds

Requirements: Python 3.10+ with `numpy`, `scipy`, and `sympy`.

```bash
# 1. Verify full SHA-256 manifest + v3.0 datasets + live solver self-tests (~20 s)
python scripts/verify_dataset.py

# 2. Compare infinite-matter EOS and 1D 208Pb across canonical V3_PhiSol_unified + archival v2.0 kernels
python solvers/run_eos_benchmark.py

# 3. Compute ANY even-even nucleus (Z, N) in exact 2D axial deformed Dirac-HFB (canonical V3_PhiSol_unified default)
python solvers/run_nucleus_2d.py --Z 82 --N 126 --kernel V3_PhiSol_unified --seeds 0.0
python solvers/run_nucleus_2d.py --Z 70 --N 102 --kernel V3_PhiSol_unified --seeds 0.0,0.30,-0.30

# 4. Run zero-double-counting charge-exchange pn-RPA (emergent g'_0 = 0.664 + native MGS 2BC)
python solvers/run_pnrpa.py --nucleus all --kernel V3_PhiSol_unified

# 5. Run real-time (3+1)D unitary relativistic TDHF (exact RK2, unitarity < 1e-10)
python solvers/run_rtdhf_3d1.py --nucleus 40Ca --mode IS2 --kernel V3_PhiSol_unified

# 6. Load and inspect the v3.0 nuclear chart and RTDHF highlights
python scripts/example_load_and_inspect.py
```

---

## Canonical Physics Architecture (`V3_PhiSol_unified`, Zero Nuclear Fits)

All primary `v3.0` solvers and datasets run strictly on **`V3_PhiSol_unified`** (`V3B_Q3b_NativeAllK`) with **zero adjusted nuclear parameters** and **zero external KSRF or $\chi$EFT imports**:

- **Few-body & nuclear matter ($B = 1$--$3$, SNM)**:
  - $E_d = -2.752\;\mathrm{MeV}$, $a_s = -17.72\;\mathrm{fm}$ ($^1S_0$ $1$--$200\;\mathrm{MeV}$ PWA93 MAE $2.21^\circ$, $^3P_2 = 0.39^\circ$, $^1D_2 = 0.83^\circ$), exact $S_3$-antisymmetric coupled $^3\mathrm{H}(2B) = -8.285\;\mathrm{MeV}$ ($-0.197\;\mathrm{MeV}$ vs. exp.).
  - Nuclear saturation inside the empirical box: $\rho_{\mathrm{sat}} = 0.1500\;\mathrm{fm}^{-3}$, $E_{\mathrm{sat}}/A = -15.56\;\mathrm{MeV}$, $K_\infty = 228.1\;\mathrm{MeV}$, $S(0.16) = 34.41\;\mathrm{MeV}$, $L(0.16) = 73.8\;\mathrm{MeV}$, $M^*_{\mathrm{SNM}}/M_N = 0.7704$, self-derived GMB $^1S_0$ dome $\Delta_{\max} = 1.276\;\mathrm{MeV}$.
- **Full finite-nucleus chart ($A = 4$--$310$, exact 2D cylindrical $\nabla\rho + \mathbf{J}_q$, $\mathrm{U0} = 1.92\times 10^{-15}$)**:
  - **Complete 706 even--even nuclei** (`63/63` even-$Z$, `100%` of all `663` measured IAEA/AME2020 nuclei + `15` evaluated SHE up to $^{294}\mathrm{Og}$ + `28` drip-line/$N=184$ predictions; `3,530` 2D arrays): **$\mathrm{RMSE}(B/A) = 174.9\;\mathrm{keV}/A$** (`n=669` $A\ge 12$, tightening to **$74.3$--$82.3\;\mathrm{keV}/A$** across $60\le A<220$; $\mathrm{RMSE}(B_{\mathrm{tot}}) = 14.3\;\mathrm{MeV}$, $14.0\;\mathrm{MeV}$ strictly measured), **$\mathrm{RMSE}(r_{\mathrm{ch}}) = 0.0705\;\mathrm{fm}$** across all `350` $A\ge 12$ measured charge radii (**$0.0389\;\mathrm{fm}$** on $60\le A<140$), $\mathrm{RMSE}(S_{2n}/S_{2p})=2.188/2.460\;\mathrm{MeV}$ (canonical `168`-nucleus subset retained identically at `282.1 keV/A`, `0.0720 fm`), $^{208}\mathrm{Pb}$ $r_{\mathrm{ch}} = 5.536\;\mathrm{fm}$ ($+0.63\%$, $\Delta r_{np} = +0.198\;\mathrm{fm}$, $\Delta_{2n} = 4.848\;\mathrm{MeV}$ vs. $4.98$, $\mu\text{-}^{208}\mathrm{Pb} = 5738.53\;\mathrm{keV}$ [$-0.68\%$]), exact $^{60}\mathrm{Ca}$ neutron drip line ($S_{2n}: +8.544 \to -3.022\;\mathrm{MeV}$), $B(E2)$ median ratio $0.948$ ($n=33$).
  - **116 odd-$A$** ($\mathrm{RMSE}(B/A) = 210.1\;\mathrm{keV}/A$, $^{17}\mathrm{O}$ $5/2^+$ healed) & **24 odd--odd** nuclei; **18 covariant TV rotors** (median boost $+9.51\%$); **alias-free `Euler` $=8^3$ $N_{\max}=8$ dilated $^{12}\mathrm{C}$ Hoyle at $0_2^+$** ($+10.26$--$10.83\;\mathrm{MeV}$, $r_{\mathrm{ch}} = 3.31$--$3.33\;\mathrm{fm}$, $M(E0) = 5.43$--$5.67\;\mathrm{fm}^2$ vs. $5.4 \pm 0.2$); **7-magic EDF RPA/PVC (`U_EWSR`=1.0000)**: $^{208}\mathrm{Pb}(3_1^-)=2.671\;\mathrm{MeV}$ ($+2.1\%$), $\nu 1j_{15/2}$ $Z=0.482$, $^{100}\mathrm{Sn}$ $B(\mathrm{GT}^+)\xrightarrow{+\text{PVC}} 8.38/6.93$; **3D parity-blocked triaxial fission** ($^{240}\mathrm{Pu}$ $N_{\max}=12$: $+6.25\to +5.67\;\mathrm{MeV}$; axially rigid $^{298}\mathrm{Fl}$ $+2\pi$-box); **$8/8$ blind `ph-RPA` GS** ($g_0' = 0.664$, blind-7 MAE $117.4\;\mathrm{keV}$); chiral-2BC `pn-RPA` ($^{100}\mathrm{Sn}$ $12.73 \to 9.55$); unitary `(3+1)D` IS/IVD RTDHF ($^{40}\mathrm{Ca}$ ISGQR $17.88$/$17.81\;\mathrm{MeV}$, $^{208}\mathrm{Pb}$ IVGDR $G = 12.99$ / cent. $13.33\;\mathrm{MeV}$, PDR $9.2\%$); **7 deformed cavities** (22 orbits, phase harmony $\le 2.47\times 10^{-16}$).

---

## Repository Layout

| Directory / File | Contents & Role |
|:---|:---|
| `data/kernels/V3_PhiSol_unified_kernel.npz` | Canonical v3.0 locked kernel (`39` arrays: QMC+Fierz splines, self-derived GMB dome, $f_{3N}^{\mathrm{so}}=0.5481$, $\kappa_v^\rho=0$ zero-double-counting flag) |
| `data/kernels/v3_4arm_closure_and_b2_tables.json` | 4-arm zero-fit sensitivity closure (`V3A..V3D`), `QMC-KG` vs. `strict_nd4` audit, and `U1/U3` unit checks |
| `data/kernels/{E4_DBHF,SC1_v5,M3_YM_Proca}_kernel.npz` | Archival `v2.0` locked kernels retained for full backwards-compatibility |
| `solvers/{kernel_io,dirac_hfb_2d,dirac_sph_pnrpa,rtdhf_3d1,rotational_ib_2d,cranking_tv_2d}.py` | Clean-room Python solvers (`MIT`, pure NumPy/SciPy/SymPy) defaulting to `V3_PhiSol_unified` |
| `solvers/run_*.py` | CLI entrypoints (`run_eos_benchmark.py`, `run_nucleus_2d.py`, `run_pnrpa.py`, `run_rtdhf_3d1.py`) |
| `data/even_even/chart_706_full_AME2020_V3_PhiSol_unified.{csv,json}` & `densities_2d_706ee_V3_PhiSol_unified.npz` | **v3.1 Complete 706-ee chart (`100%` AME2020, `63/63` even-$Z$, `3,530` finite 2D arrays)**: `RMSE(B/A)=174.9 keV/A` (`74`--`82` mid-heavy), `r_ch=0.0705 fm` (`n=350`), `S_2n/S_2p=2.19/2.46 MeV` |
| `data/even_even/chart_168_V3_PhiSol_unified.{csv,json}` | Canonical `v3.0` 168-ee (+2 boundary) subset (`RMSE(B/A)=282.1 keV/A`, `r_ch=0.0720 fm`, 14 $\alpha$-WKB channels) |
| `data/even_even/densities_2d_168ee_V3_PhiSol_unified.npz` | Complete 2D axial density archive (`850` finite arrays, zero NaN/Inf) |
| `data/even_even/rotational_spectra_168_V3_vs_ENSDF.csv` & `cranking_TV_18rotors_V3.json` | Full rotational spectra ($B(E2)$ median `0.948`) & 18 covariant Thouless--Valatin rotors ($+9.51\%$) |
| `data/odd_nuclei/` | **116 odd-$A$** (`210.1 keV/A`), **24 odd--odd** ENSDF benchmarks, multi-orbital SCF, Arima--Horie ($g_0'=0.664$), and 3D $^{9}\mathrm{Be}/^{13}\mathrm{C}$ orbitals |
| `data/tier1_chart_58nuc_V3_2d_exact.{csv,json}` & `tier1_densities_2d_V3.npz` | Tier-1 58-nucleus subset (`RMSE(B/A)=312.6 keV/A`, `RMSE(r_ch)=0.0566 fm`, `232` 2D arrays) |
| `data/tier2_spectroscopy_pnrpa_beta_V3.json` | 8 blind odd--odd `ph-RPA` multiplets (`8/8` GS, `117.4 keV` blind-7) & 6-nucleus chiral-2BC `pn-RPA` |
| `data/tier3_rtdhf_3d1_fission_V3.json` & `data/rtdhf_3d1/isovector_pdr_7nuc_V3.json` | Unitary `(3+1)D` IS-RTDHF ($^{12}\mathrm{C},^{16}\mathrm{O},^{40}\mathrm{Ca}$), IVD/PDR RTDHF (`7` nuclei + $^{48}\mathrm{Ca}$ $N_{\max}=7$), & exact 2D fission |
| `data/fission_clusters/{edf_rpa_pvc_7magic,triaxial_3d_fission_gamma,c12_hoyle_euler8_Nmax8}_V3.json` | **v3.1 BMF suite**: 7-magic EDF RPA/PVC (`U_EWSR`=1.0000), 3D triaxial fission ($N_{\max}=10\to 12$, $^{298}\mathrm{Fl}$ $+2\pi$ stiff, $^{166}\mathrm{Er}/^{192}\mathrm{Os}$ $\gamma$-paths), alias-free $8^3$ $N_{\max}=8$ Hoyle |
| `data/fission_clusters/pu240_octupole_and_12C_hoyle_V3.json` | $^{240}\mathrm{Pu}/^{298}\mathrm{Fl}$ octupole fission & `v3.0` $^{12}\mathrm{C}$ Hoyle (`M(E0)=5.21 fm^2`; $^{20}\mathrm{Ne}$ MR-EDF pole explicitly excluded) |
| `data/orbits_debroglie/cavities_7nuc_V3.json` | 7 self-consistent 2D Dirac cavities (`22` orbits $p=2,3$) & de Broglie phase harmony ($\le 2.47\times 10^{-16}$) on $\Phi_{\mathrm{sol}}(362)$ |
| `data/original_predictions.json` | **10 quantitative falsifiable predictions (`P1`--`P10`)** on canonical `V3_PhiSol_unified` (Release v3.1) |
| `data/archival_v2/` | Preserved `v2.0` (`E4_DBHF` / `SC1_v5` / `M3_YM_Proca`) pre-unification archives (`21` files) |

## Epistemic Transparency & Open Frontiers

Every dataset and solver explicitly discloses both achieved precision and remaining physical boundaries:
- **Propagator prescription & surface-tension anatomy (`QMC-KG` vs. $+2\pi$-box & `strict_nd4`)**: Canonical finite-nucleus closure uses the local Klein--Gordon QMC propagator (`QMC-KG`, $b_w = 0.524\;\mathrm{fm}$, true liquid-drop $a_S^{\mathrm{LDM}} = 14.71\;\mathrm{MeV}$ [$9.47\;\mathrm{MeV}$ in the 3-nucleus CM-shifted proxy], clearing $4/5$ thresholds). Promoting the ab initio $N\Delta$ $2\pi$-box (`dv16`, $C_{2\pi} = +64.7\;\mathrm{MeV\cdot fm}^5$) to finite range raises $a_S^{\mathrm{LDM}}$ to $18.38\;\mathrm{MeV}$ and restores a double-humped $^{298}\mathrm{Fl}$ fission barrier ($+4.4/+10.6\;\mathrm{MeV}$), while `strict_nd4` ($b_w = 1.087\;\mathrm{fm}$) reaches $a_S^{\mathrm{LDM}} = 22.41\;\mathrm{MeV}$ ($16.10\;\mathrm{MeV}$ proxy, $3/5$ thresholds). Independently, exact finite-$q^2$ 4D Bethe--Salpeter matching confirms $g_V^{\mathrm{BS},NN} = 5.4136$ ($-0.64\%$ vs. $g_{\mathrm{BWZ}} = 5.4482$, strictly independent of $G_V$ conventions).
- **Proven zero-fit ceiling & open frontiers**: Relativistic Hugenholtz--Van Hove / Coester spin--orbit ceiling at $M^*(0.16) = 0.770$ ($V_0 - S_0 \approx 370$ vs. $588\;\mathrm{MeV}$ at $M^* = 0.65$) and 4-field $B=1$ binding threshold ($M_q \gtrsim 430\;\mathrm{MeV}$); orbital-selective $T = 3/2$ $3N$ repulsion for $^{26}\mathrm{O}$ ($+5.21\;\mathrm{MeV}$); beyond-mean-field continuum/$2p$--$2h$ correlations ($^{12}\mathrm{C}(0_2^+)$ $+11.65 \to 7.65\;\mathrm{MeV}$, $^{100}\mathrm{Sn}$ GT); isospin-resolved `pp` CI; and triaxial $\gamma$.

## License

- **Datasets (`data/`)**: Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Solvers & verification scripts (`solvers/`, `scripts/`)**: **MIT License**.
