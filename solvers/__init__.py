"""
Clean-room, zero-nuclear-fit reference solvers for the Nuclear Soliton Chart (Release v4.2.0).

All modules depend solely on standard scientific Python (NumPy, SciPy, SymPy)
and operate directly on the self-contained microscopic kernels in `data/kernels/`.
"""
from .kernel_io import load_kernel, available_kernels, attach_gtau_to_kernel, HBARC, M_N, M_N_SOL, E2_MEV_FM
from .chiral_3n_fock import Chiral3N2DFields, load_v4_eliashberg_law, eval_eliash_params, solve_eliashberg_kramers, apply_delta_hole_ll
from .dirac_hfb_2d import Exact2DDiracHFBSolver, make_multipole_kernel_mats, solve_nucleus_2d, solve_fission_2d
from .dirac_sph_pnrpa import SphericalDiracSolver, solve_spherical_nucleus, chiral_2bc_quenching_mgs2011, run_pnrpa
from .rtdhf_3d1 import run_rtdhf_3d1
from .rotational_ib_2d import exact_beta2_from_Q20, be2_2to0_from_Q20p, inglis_belyaev_inertia
from .cranking_tv_2d import dyson_thouless_valatin, solve_timeodd_selfconsistent

__all__ = [
    "load_kernel", "available_kernels", "attach_gtau_to_kernel", "HBARC", "M_N", "M_N_SOL", "E2_MEV_FM",
    "Chiral3N2DFields", "load_v4_eliashberg_law", "eval_eliash_params", "solve_eliashberg_kramers", "apply_delta_hole_ll",
    "Exact2DDiracHFBSolver", "make_multipole_kernel_mats", "solve_nucleus_2d", "solve_fission_2d",
    "SphericalDiracSolver", "solve_spherical_nucleus", "chiral_2bc_quenching_mgs2011", "run_pnrpa",
    "run_rtdhf_3d1",
    "exact_beta2_from_Q20", "be2_2to0_from_Q20p", "inglis_belyaev_inertia",
    "dyson_thouless_valatin", "solve_timeodd_selfconsistent",
]
