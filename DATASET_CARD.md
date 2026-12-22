# Dataset Card — `nuclear-soliton-chart` (v1.1 — Open Solvers + Open Data)

- **Generated**: 2026-12-22T08:57:20Z
- **Author**: Fabien Déchery (Cognitive Atlas, ORCID `0009-0004-3609-4683`)
- **Nuclear Fit Parameters**: **0** (single strong scale $\Lambda_{\mathrm{QCD}}$ + PDG $g_A = 1.2754, m_\pi = 139.57\;\mathrm{MeV}$)
- **Associated Preprints**: `hal-05900993` (E2-X), `hal-05900994` (E2-XI), `hal-05897175` (E2-XII)

## File Schemas

### 1. `data/tier1_chart_58nuc_E4_2d_exact.csv`
Columns (units):
- `nucleus`, `A`, `Z`, `N`, `N_sh` (2D HO shell truncation: 12 for $A \le 78$, 14 for $A \ge 90$)
- `E_tot_MeV`, `E_rot_MeV`, `E_tot_rot_MeV`, `E_per_A_MeV` (negative = bound)
- `r_ch_fm`, `Delta_r_np_fm` (neutron skin $r_n - r_p$), `rho0_center_fm3`, `rho_p_bubble_ratio` ($\rho_p(r=0) / \max_r \rho_p(r)$)
- `beta2`, `beta4`, `Q20_fm2` (axial quadrupole & hexadecapole deformations from unconstrained 3-seed search)
- `Delta_n_MeV`, `Delta_p_MeV`, `E_pair_MeV`, `lam_n_MeV`, `lam_p_MeV`, `gap_n_MeV`, `gap_p_MeV`
- `dE_obl_minus_pro_MeV` (shape coexistence splitting $> 0 \implies$ prolate ground state)
- `Fch_zero1_fm_inv` (first diffraction zero of $|F_{\mathrm{ch}}(q)|$; full zero list in JSON `Fch_zeros_fm_inv`)
- `exp_BA_MeV`, `exp_rch_fm`, `exp_abs_beta2` (AME2020 / Angeli–Marinova 2013 / NNDC anchors; blank = unmeasured prediction)

### 2. `data/tier1_densities_2d_E4.npz`
Per-nucleus NumPy float32 arrays (`<nuc>_r`, `<nuc>_mu`, `<nuc>_rho_n`, `<nuc>_rho_p`) for all 58 nuclei.
All densities are normalized so $\int d^3r\,\rho_n = N$ and $\int d^3r\,\rho_p = Z$.

### 3. `data/tier2_spectroscopy_pnrpa_beta.json`
- `ph_rpa_8multiplets_35levels`: Full level-by-level tree + RPA energies ($\mathrm{MeV}$), ground-state spin check, and MAE ($\mathrm{keV}$) across 8 odd–odd multiplets (`16N_23`, `16N_01_new`, `40K_ref`, `48Sc_blind`, `90Nb_blind`, `132Sb_new`, `208Bi_54`, `208Bi_hf`) for both `E4_gA1275_DBHF_noDC` and `SC1_v5_ref`.
- `pn_rpa_6nuclei_gtr_beta`: Exact 4-component Dirac `pn-RPA` with Oset–Toki–Weise KSRF $\rho$ ($\kappa_v = 2.448$) and MGS(2011) chiral 2BC quenching for `24O`, `48Ca`, `78Ni`, `100Sn` ($\beta^+$/EC $B(\mathrm{GT}_+)$), `132Sn`, and `208Pb`, including explicit Ikeda sum-rule diagnostics.

### 4. `data/tier3_rtdhf_3d1_clusters_fission.json`
- `rtdhf_3d1`: Real-time `(3+1)D` unitary RK2 midpoint evolution (`max_orth_err < 1e-10`) on `12C`, `16O`, `40Ca` for `GMR_IS0` and `GQR_IS2`, including subsampled time series `t_fm_c_sub`, `dQ_t_sub` and normalized FFT spectra `E_MeV_spec`, `S_E_norm`.
- `fission_2d_exact_tensor`: Constrained quadrupole potential energy curves $E(\beta_2)$ (`N_sh = 14`, exact 2D $\nabla\rho$ + 2x OPEP tensor $\mathbf{J}_q$) for `240Pu` and `298Fl`.
- `clusters_3d_amp_gcm`: 10-configuration 3D `AMP-GCM` $^{12}\mathrm{C} = 3\alpha$ Hoyle ($M(E0) = 6.12\;\mathrm{fm}^2$, exact 2-body $\langle\hat{T}_{\mathrm{CM}}\rangle$) and $^{16}\mathrm{O} = 4\alpha$.

### 5. `data/kernels/` (Locked Zero-Nuclear-Fit Kernel Archives)
- `E4_DBHF_kernel.npz`, `SC1_v5_kernel.npz`, `M3_YM_Proca_kernel.npz`: Self-contained spline tables ($K_V, D_{\mathrm{sea}}, V_{\sigma\tau}^{\mathrm{Fk}}, V_\tau^{\mathrm{Fk}}, g(\rho), e_\tau(\rho), \mathcal{E}_{\mathrm{med}}(\rho), \Delta_{\mathrm{GMB}}(k_F)$) with exact vacuum asymptotics $U_{\mathrm{med}}(\rho \to 0) = 0$.
- `b2_microscopic_tables.json`: Raw microscopic $B = 1, 2$ soliton potentials, cranking $V_\tau^{(1/N_c)}(R)$, Mathieu ZPE, and nuclear-matter EOS tables enabling full re-implementation in any language.
