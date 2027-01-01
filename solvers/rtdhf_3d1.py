#!/usr/bin/env python3
"""
Real-Time (3+1)D Unitary Relativistic TDHF Reference Solver (Zero Nuclear Fits)
===============================================================================
Self-contained implementation using only NumPy & SciPy:
  - 3D Cartesian kinetic-balanced 4-component Dirac harmonic-oscillator basis
  - Exact 3D FFT finite-range convolution (no Yukawa proxy) + isolated padded 3D Coulomb
  - Supports both canonical field-driven `BTIR_280` (`v4`/`v4b`/`v3`) and preserved `V3_PhiSol_unified` / `v2.0` kernels
  - Exact nonlinear Thouless time evolution via 2nd-order unitary RK2 midpoint propagator
    preserving orbital orthonormality ||Z^dag Z - I|| < 1e-10 over T > 200 fm/c
  - Instantaneous isoscalar monopole (IS0, GMR) and quadrupole (IS2, GQR) excitations
  - FFT strength function S(E), peak, and centroid extraction
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.special import spherical_jn

from .kernel_io import E2_MEV_FM, HBARC, M_N


def make_grid_3d(N: int, L_half_fm: float) -> Dict[str, Any]:
    dx = (2.0 * L_half_fm) / N
    xs = -L_half_fm + (np.arange(N) + 0.5) * dx
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    freqs = 2.0 * math.pi * np.fft.fftfreq(N, d=dx / HBARC)
    KX, KY, KZ = np.meshgrid(freqs, freqs, freqs, indexing="ij")
    return {
        "N": N, "L_half_fm": L_half_fm, "dx": dx, "xs": xs,
        "X": X, "Y": Y, "Z": Z, "R": np.sqrt(X ** 2 + Y ** 2 + Z ** 2),
        "K2": KX ** 2 + KY ** 2 + KZ ** 2, "dV_fm3": dx ** 3,
    }


def build_3d_fft_kernels(g_d: Dict[str, Any], kern: Dict[str, Any]) -> Dict[str, np.ndarray]:
    r_dd = kern["r_dd"]; bw = float(kern["bw_n"])
    kw = (1.0 / ((math.pi * (bw ** 2)) ** 1.5)) * np.exp(-((r_dd / bw) ** 2))
    k_mag = np.sqrt(g_d["K2"]) / HBARC
    k_1d = np.linspace(0.0, float(np.max(k_mag)) * 1.01, 240)
    j0_kR = spherical_jn(0, np.outer(k_1d, r_dd))
    r2 = r_dd ** 2
    out = {}
    for key, K_r in [("V", kern["KV_dd"]), ("D", kern["Dsea_nuc"]), ("F", kern["Vst_fk"]), ("tau", kern["V_tau_fk"]), ("w", kw)]:
        kt_1d = 4.0 * math.pi * np.trapezoid(r2[None, :] * K_r[None, :] * j0_kR, r_dd, axis=1)
        out[key] = np.interp(k_mag, k_1d, kt_1d, right=0.0)
    return out


class Dirac3DCartesianKB:
    """3D Cartesian 4-component Dirac harmonic-oscillator basis with exact Kinetic Balance."""

    def __init__(self, grid: Dict[str, Any], N_max: int = 6, b_HO_fm: float = 1.80):
        self.grid = grid
        self.N_max = N_max
        self.b = b_HO_fm
        self.dV = grid["dV_fm3"]
        xs = grid["xs"]; n_1d = len(xs)
        phi_x = np.zeros((N_max + 2, n_1d), dtype=np.float64)
        u = xs / b_HO_fm
        phi_x[0] = (math.pi ** -0.25) / math.sqrt(b_HO_fm) * np.exp(-0.5 * (u ** 2))
        if N_max + 1 >= 1:
            phi_x[1] = math.sqrt(2.0) * u * phi_x[0]
        for n in range(1, N_max + 1):
            phi_x[n + 1] = math.sqrt(2.0 / (n + 1)) * u * phi_x[n] - math.sqrt(n / (n + 1)) * phi_x[n - 1]
        dphi_x = np.zeros((N_max + 1, n_1d), dtype=np.float64)
        dphi_x[0] = -math.sqrt(0.5) / b_HO_fm * phi_x[1]
        for n in range(1, N_max + 1):
            dphi_x[n] = (math.sqrt(n * 0.5) * phi_x[n - 1] - math.sqrt((n + 1) * 0.5) * phi_x[n + 1]) / b_HO_fm

        self.orbs = [(nx, ny, nz) for nx in range(N_max + 1) for ny in range(N_max + 1 - nx) for nz in range(N_max + 1 - nx - ny)]
        self.M_orb = len(self.orbs)
        n_pts = n_1d ** 3
        self.Phi = np.empty((self.M_orb, n_pts), dtype=np.float64)
        self.Gx = np.empty((self.M_orb, n_pts), dtype=np.float64)
        self.Gy = np.empty((self.M_orb, n_pts), dtype=np.float64)
        self.Gz = np.empty((self.M_orb, n_pts), dtype=np.float64)
        for idx, (nx, ny, nz) in enumerate(self.orbs):
            px, py, pz = phi_x[nx], phi_x[ny], phi_x[nz]
            dx_, dy_, dz_ = dphi_x[nx], dphi_x[ny], dphi_x[nz]
            self.Phi[idx] = (px[:, None, None] * py[None, :, None] * pz[None, None, :]).ravel()
            self.Gx[idx] = (dx_[:, None, None] * py[None, :, None] * pz[None, None, :]).ravel()
            self.Gy[idx] = (px[:, None, None] * dy_[None, :, None] * pz[None, None, :]).ravel()
            self.Gz[idx] = (px[:, None, None] * py[None, :, None] * dz_[None, None, :]).ravel()
        self.Grad3 = np.vstack([self.Gx, self.Gy, self.Gz])
        self.T_lap_fm2 = np.zeros((self.M_orb, self.M_orb), dtype=np.float64)
        orb_idx = {o: i for i, o in enumerate(self.orbs)}
        inv_b2 = 1.0 / (b_HO_fm ** 2)
        for i, (nx, ny, nz) in enumerate(self.orbs):
            self.T_lap_fm2[i, i] = (nx + ny + nz + 1.5) * inv_b2
            for axis, nn in ((0, nx), (1, ny), (2, nz)):
                if nn >= 2:
                    t = [nx, ny, nz]; t[axis] -= 2; j = orb_idx[tuple(t)]
                    val = -0.5 * math.sqrt(nn * (nn - 1)) * inv_b2
                    self.T_lap_fm2[i, j] += val; self.T_lap_fm2[j, i] += val

    def build_matrices(self, S_3d: np.ndarray, V_3d: np.ndarray, mu_mass: float = M_N) -> Tuple[np.ndarray, np.ndarray]:
        M = self.M_orb; dV = self.dV
        inv_2M = HBARC / (2.0 * mu_mass); inv_2M2 = inv_2M ** 2
        S_f = S_3d.ravel(); V_f = V_3d.ravel()
        W_up = dV * (mu_mass + S_f + V_f)
        W_dn = dV * (-mu_mass - S_f + V_f)

        S_uu = dV * (self.Phi @ self.Phi.T); S_uu = 0.5 * (S_uu + S_uu.T)
        D_s = (dV * inv_2M2) * (self.Grad3 @ self.Grad3.T)

        def _assemble(D):
            out = np.zeros((2 * M, 2 * M), dtype=np.complex128)
            out[:M, :M] = (D[2*M:3*M, 2*M:3*M] + D[0:M, 0:M] + D[M:2*M, M:2*M]) + 1j * (D[0:M, M:2*M] - D[M:2*M, 0:M])
            out[M:, M:] = (D[2*M:3*M, 2*M:3*M] + D[0:M, 0:M] + D[M:2*M, M:2*M]) - 1j * (D[0:M, M:2*M] - D[M:2*M, 0:M])
            out[:M, M:] = (D[2*M:3*M, 0:M] - D[0:M, 2*M:3*M]) + 1j * (-D[2*M:3*M, M:2*M] + D[M:2*M, 2*M:3*M])
            out[M:, :M] = np.conj(out[:M, M:].T)
            return 0.5 * (out + np.conj(out.T))

        S_ll = _assemble(D_s)
        T_orb = ((HBARC ** 2) / (2.0 * mu_mass)) * self.T_lap_fm2
        T_2M = np.zeros((2 * M, 2 * M), dtype=np.complex128)
        T_2M[:M, :M] = T_orb; T_2M[M:, M:] = T_orb
        H_uu = (self.Phi * W_up[None, :]) @ self.Phi.T; H_uu = 0.5 * (H_uu + H_uu.T)
        H_ll = _assemble((inv_2M2 * (self.Grad3 * W_dn[None, :])) @ self.Grad3.T)

        H_4 = np.zeros((4 * M, 4 * M), dtype=np.complex128)
        S_4 = np.zeros((4 * M, 4 * M), dtype=np.complex128)
        H_4[:M, :M] = H_uu; H_4[M:2*M, M:2*M] = H_uu; H_4[2*M:, 2*M:] = H_ll
        H_4[:2*M, 2*M:] = T_2M; H_4[2*M:, :2*M] = T_2M
        S_4[:M, :M] = S_uu; S_4[M:2*M, M:2*M] = S_uu; S_4[2*M:, 2*M:] = S_ll
        return H_4, S_4


def run_rtdhf_3d1(
    kern: Dict[str, Any], A: int, Z: int, modes: Tuple[str, ...] = ("IS0", "IS2"),
    L_half: Optional[float] = None, b_ho: Optional[float] = None,
    N_grid: int = 26, N_max: int = 6, dt: float = 0.65, n_steps: int = 320, eta: float = 0.010,
) -> Dict[str, Any]:
    """Run exact (3+1)D unitary relativistic TDHF on any closed N=Z nucleus (A = 2Z)."""
    if A != 2 * Z:
        raise ValueError("Current 3D RTDHF module assumes spin-isospin-symmetric N=Z nuclei (A == 2*Z).")
    t0 = time.time()
    if L_half is None:
        L_half = 9.2 if A >= 36 else 8.0
    if b_ho is None:
        b_ho = 1.95 if A >= 36 else 1.80

    fd = bool(kern.get("field_driven", False))
    mu_mass = float(kern.get("M_N_sol", M_N)) if fd else M_N
    n_occ = Z
    g_d = make_grid_3d(N_grid, L_half)
    d3 = Dirac3DCartesianKB(g_d, N_max=N_max, b_HO_fm=b_ho)
    k3d = build_3d_fft_kernels(g_d, kern)
    R = g_d["R"]; dV = g_d["dV_fm3"]; M = d3.M_orb; inv_2M = HBARC / (2.0 * mu_mass)
    gV_sp, gS_sp, edf_sp = kern["gV_sp"], kern["gS_sp"], kern["edf_sp"]
    inv_j0V = (1.0 / float(kern["j0V"])) if fd else 0.0
    inv_j0S = (1.0 / float(kern["j0S"])) if fd else 0.0

    Nc = g_d["N"]; Mc = 2 * Nc; dx_c = g_d["dx"]
    idx_c = np.fft.fftfreq(Mc, d=1.0 / Mc)
    IX, IY, IZ = np.meshgrid(idx_c, idx_c, idx_c, indexing="ij")
    R_pad = dx_c * np.sqrt(IX ** 2 + IY ** 2 + IZ ** 2)
    r_eq = ((3.0 / (4.0 * math.pi)) ** (1.0 / 3.0)) * dx_c
    G_coul_rfft = np.fft.rfftn(np.where(R_pad < 0.25 * dx_c, 1.5 / r_eq, 1.0 / np.maximum(R_pad, 1e-12)))
    coul_pref = E2_MEV_FM * (dx_c ** 3) * (5.0 / 6.0) * ((Z - 1.0) / max(Z, 1))

    def fields(rv, rs):
        if fd:
            rV = np.clip(np.maximum(inv_j0V * np.fft.ifftn(np.fft.fftn(rv) * k3d["V"]).real, 0.0), 0.0, 0.37)
            rS = np.clip(np.maximum(inv_j0S * np.fft.ifftn(np.fft.fftn(rv) * k3d["D"]).real, 0.0), 0.0, 0.37)
            gV = np.maximum(gV_sp(rV, 0), 0.0); dgV = gV_sp(rV, 1)
            gS = np.maximum(gS_sp(rS, 0), 0.0); dgS = gS_sp(rS, 1)
            SV = np.fft.ifftn(np.fft.fftn(gV * rv) * k3d["V"]).real
            SD = np.fft.ifftn(np.fft.fftn(gS * rs) * k3d["D"]).real
            SF = np.fft.ifftn(np.fft.fftn(rs) * k3d["F"]).real
            V_0 = gV * SV; S_0 = gS * SD + SF
            U_rearr = inv_j0V * np.fft.ifftn(np.fft.fftn(dgV * rv * SV) * k3d["V"]).real + inv_j0S * np.fft.ifftn(np.fft.fftn(dgS * rs * SD) * k3d["D"]).real
            U_med = inv_j0V * np.fft.ifftn(np.fft.fftn(edf_sp(rV, 1)) * k3d["V"]).real
        else:
            rbar = np.maximum(np.fft.ifftn(np.fft.fftn(rv) * k3d["w"]).real, 0.0)
            rc = np.clip(rbar, 0.0, 0.37)
            gV = np.maximum(gV_sp(rc, 0), 0.0); dgV = gV_sp(rc, 1)
            SV = np.fft.ifftn(np.fft.fftn(gV * rv) * k3d["V"]).real
            SD = np.fft.ifftn(np.fft.fftn(gV * rs) * k3d["D"]).real
            SF = np.fft.ifftn(np.fft.fftn(rs) * k3d["F"]).real
            V_0 = gV * SV; S_0 = gV * SD + SF
            U_rearr = np.fft.ifftn(np.fft.fftn(dgV * rv * SV + dgV * rs * SD) * k3d["w"]).real
            U_med = np.fft.ifftn(np.fft.fftn(edf_sp(rc, 1)) * k3d["w"]).real
        pad = np.zeros((Mc, Mc, Mc)); pad[:Nc, :Nc, :Nc] = 0.5 * rv
        Vc = 0.5 * coul_pref * np.fft.irfftn(np.fft.rfftn(pad) * G_coul_rfft, s=(Mc, Mc, Mc), axes=(0, 1, 2))[:Nc, :Nc, :Nc]
        return S_0, V_0 + U_rearr + U_med + Vc

    def solve_static(S_f, V_f):
        H4, S4 = d3.build_matrices(S_f, V_f, mu_mass)
        sv, svec = eigh(S4)
        Sih = (svec * (1.0 / np.sqrt(sv))[None, :]) @ np.conj(svec.T)
        Ho = 0.5 * (Sih @ H4 @ Sih + np.conj((Sih @ H4 @ Sih).T))
        Ef, Uf = eigh(Ho)
        ip = np.where(Ef > 0.0)[0]
        return Ef[ip] - mu_mass, Sih @ Uf[:, ip]

    R0_init = 1.18 * (A ** (1.0 / 3.0))
    rv = float(A) / (1.0 + np.exp(np.clip((R - R0_init) / 0.55, -40.0, 40.0)))
    rv *= float(A) / float(np.sum(rv) * dV); rs = 0.94 * rv
    scf_d = 1.0
    for it in range(24):
        S0, V0 = fields(rv, rs)
        Ep, Cp = solve_static(S0, V0)
        Gu_i = Cp[:M, :n_occ].T @ d3.Phi; Gd_i = Cp[M:2*M, :n_occ].T @ d3.Phi
        Fu_i = -inv_2M * (Cp[2*M:3*M, :n_occ].T @ d3.Gz + Cp[3*M:4*M, :n_occ].T @ (d3.Gx - 1j * d3.Gy))
        Fd_i = -inv_2M * (Cp[2*M:3*M, :n_occ].T @ (d3.Gx + 1j * d3.Gy) - Cp[3*M:4*M, :n_occ].T @ d3.Gz)
        up2 = np.sum(np.abs(Gu_i) ** 2 + np.abs(Gd_i) ** 2, axis=0)
        lo2 = np.sum(np.abs(Fu_i) ** 2 + np.abs(Fd_i) ** 2, axis=0)
        rv_n = (2.0 * (up2 + lo2)).reshape(R.shape); rs_n = (2.0 * (up2 - lo2)).reshape(R.shape)
        scf_d = float(np.sqrt(np.sum((rv_n - rv) ** 2) / np.sum(rv ** 2)))
        rv = 0.62 * rv + 0.38 * rv_n; rs = 0.62 * rs + 0.38 * rs_n
        if scf_d < 5e-5 and it >= 8:
            break

    S0, V0 = fields(rv, rs)
    Ep, Cp = solve_static(S0, V0)
    N_pos = len(Ep)
    Gu = Cp[:M, :].T @ d3.Phi; Gd = Cp[M:2*M, :].T @ d3.Phi
    Fu = -inv_2M * (Cp[2*M:3*M, :].T @ d3.Gz + Cp[3*M:4*M, :].T @ (d3.Gx - 1j * d3.Gy))
    Fd = -inv_2M * (Cp[2*M:3*M, :].T @ (d3.Gx + 1j * d3.Gy) - Cp[3*M:4*M, :].T @ d3.Gz)

    def mat_sv(S3d, V3d):
        Wup = dV * (S3d + V3d).ravel(); Wdn = dV * (-S3d + V3d).ravel()
        Wu = (d3.Phi * Wup[None, :]) @ d3.Phi.T
        Dw = ((inv_2M ** 2) * (d3.Grad3 * Wdn[None, :])) @ d3.Grad3.T
        W4 = np.zeros((4 * M, 4 * M), dtype=np.complex128)
        W4[:M, :M] = Wu; W4[M:2*M, M:2*M] = Wu
        W4[2*M:3*M, 2*M:3*M] = (Dw[2*M:3*M, 2*M:3*M] + Dw[0:M, 0:M] + Dw[M:2*M, M:2*M]) + 1j * (Dw[0:M, M:2*M] - Dw[M:2*M, 0:M])
        W4[3*M:4*M, 3*M:4*M] = (Dw[2*M:3*M, 2*M:3*M] + Dw[0:M, 0:M] + Dw[M:2*M, M:2*M]) - 1j * (Dw[0:M, M:2*M] - Dw[M:2*M, 0:M])
        W4[2*M:3*M, 3*M:4*M] = (Dw[2*M:3*M, 0:M] - Dw[0:M, 2*M:3*M]) + 1j * (-Dw[2*M:3*M, M:2*M] + Dw[M:2*M, 2*M:3*M])
        W4[3*M:4*M, 2*M:3*M] = np.conj(W4[2*M:3*M, 3*M:4*M].T)
        Mp = np.conj(Cp.T) @ W4 @ Cp
        return 0.5 * (Mp + np.conj(Mp.T))

    def dens(Z_o):
        up2 = np.sum(np.abs(Z_o.T @ Gu) ** 2 + np.abs(Z_o.T @ Gd) ** 2, axis=0)
        lo2 = np.sum(np.abs(Z_o.T @ Fu) ** 2 + np.abs(Z_o.T @ Fd) ** 2, axis=0)
        return (2.0 * (up2 + lo2)).reshape(R.shape), (2.0 * (up2 - lo2)).reshape(R.shape)

    Z0 = np.eye(N_pos, n_occ, dtype=np.complex128)
    rv0, _ = dens(Z0)
    rrms = math.sqrt(float(np.sum(rv0 * (R ** 2)) * dV) / float(A))
    Hd0 = np.diag(Ep + mu_mass).astype(np.complex128)
    zeros = np.zeros_like(R)
    mode_ops = {
        "IS0": ("GMR_IS0", mat_sv(zeros, R ** 2)),
        "IS2": ("GQR_IS2", mat_sv(zeros, 2.0 * (g_d["Z"] ** 2) - (g_d["X"] ** 2) - (g_d["Y"] ** 2))),
    }

    if fd:
        r_ep = float(kern["r_E_p_sol"]); r2_en = float(kern["r2_E_n_sol"])
        r_ch_val = math.sqrt(max(rrms ** 2 + r_ep ** 2 + r2_en + 0.75 * ((HBARC / mu_mass) ** 2), 0.1))
    else:
        r_ch_val = math.sqrt(rrms ** 2 + 0.840 ** 2 - 0.116)

    out: Dict[str, Any] = {
        "A": A, "Z": Z, "kernel": kern["name"],
        "grid": f"{N_grid}^3, L={L_half} fm, N_max={N_max}, b_HO={b_ho} fm",
        "dt_fm_c": dt, "n_steps": n_steps, "T_total_fm_c": round(dt * n_steps, 1),
        "scf_rel_diff": round(scf_d, 6), "r_rms_fm": round(rrms, 4),
        "r_ch_fm": round(r_ch_val, 4),
        "modes": {},
    }
    for m_in in modes:
        m_key, Q_m = mode_ops[m_in.upper()]
        ws = bws = 0.0
        for h in range(n_occ):
            for p in range(n_occ, N_pos):
                de = float(Ep[p] - Ep[h])
                if 3.0 < de < 55.0:
                    me2 = float(np.abs(Q_m[p, h]) ** 2); ws += me2; bws += me2 * de
        p1h = bws / max(ws, 1e-12)
        qv, qvec = eigh(Q_m)
        Z_st = ((qvec * np.exp(1j * eta * qv)[None, :]) @ np.conj(qvec.T)) @ Z0
        qt = np.zeros(n_steps); max_orth = 0.0
        for st in range(n_steps):
            qt[st] = 2.0 * float(np.real(np.sum(np.conj(Z_st) * (Q_m @ Z_st))))
            rvt, rst = dens(Z_st)
            St, Vt = fields(rvt, rst)
            ev1, vc1 = eigh(Hd0 + mat_sv(St - S0, Vt - V0))
            Zm = ((vc1 * np.exp(-1j * (0.5 * dt / HBARC) * ev1)[None, :]) @ np.conj(vc1.T)) @ Z_st
            rvm, rsm = dens(Zm)
            Sm, Vm = fields(rvm, rsm)
            ev2, vc2 = eigh(Hd0 + mat_sv(Sm - S0, Vm - V0))
            Z_st = ((vc2 * np.exp(-1j * (dt / HBARC) * ev2)[None, :]) @ np.conj(vc2.T)) @ Z_st
            if st % 80 == 0 or st == n_steps - 1:
                max_orth = max(max_orth, float(np.max(np.abs(np.conj(Z_st.T) @ Z_st - np.eye(n_occ)))))
        assert max_orth < 1e-10, f"RTDHF unitarity failed: {max_orth}"
        dq = qt - np.mean(qt)
        sp = np.abs(np.fft.rfft(dq * np.hanning(n_steps), n=n_steps * 8))
        fe = 2.0 * math.pi * HBARC * np.fft.rfftfreq(n_steps * 8, d=dt)
        bd = (fe >= 5.0) & (fe <= 45.0); fb, sb = fe[bd], sp[bd]
        pk = float(fb[int(np.argmax(sb))])
        cent = float(np.sum(fb * (sb ** 2)) / max(np.sum(sb ** 2), 1e-12))
        out["modes"][m_key] = {
            "E_1p1h_MeV": round(p1h, 2), "E_peak_MeV": round(pk, 2),
            "E_centroid_MeV": round(cent, 2), "max_orth_err": float(f"{max_orth:.2e}"),
        }
    out["runtime_s"] = round(time.time() - t0, 1)
    return out
