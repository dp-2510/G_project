"""jump_condition_test_vgeneral_phi_v2.py -- the Green's equation test: the discretized jump
condition of the radial off-coincident Green's function G_n(r, r', s2) of one partial wave n.
Integrated over a thin shell around r = r', the radial Green's equation gives
    -r'^3 [dG_n/dr(r' + eps, r') - dG_n/dr(r' - eps, r')]_ij = delta_ij   for eps -> 0.
On the radial grid r_k = r_0 + k h one-sided 3-point stencils take the place of the two slopes at
the source radius r' = r_L,
    [J(r_L)]_ij = -r_L^3 ([d_plus]_ij - [d_minus]_ij),
    d_plus      = (-3 G_n(r_L, r_L) + 4 G_n(r_{L+1}, r_L) - G_n(r_{L+2}, r_L))/(2h),
    d_minus     = ( 3 G_n(r_L, r_L) - 4 G_n(r_{L-1}, r_L) + G_n(r_{L-2}, r_L))/(2h).
The deviation of J from delta_ij is the error of the stencils, which falls like h^2: with twice as
many radii (--n-r of greensfct_off_coincident_radial_v2) it is about four times smaller.

RUN     python add_on_greensfct/greensfct_off_coincident_radial_v2.py --n 3 --s2 0.5
        python test/greensequation_test/jump_condition_test_vgeneral_phi_v2.py --n 3 --s2 0.5
READS   greensfct_off_coincident_radial_n_<n>_s2_<s2>_<tag>.npz
WRITES  jump_condition_test_n_<n>_s2_<s2>_<tag>.npz: the source radii r_prime and the deviation
        J - delta at them, deviation_matrix [r', i, j]
"""
import os
import sys

import numpy as np

PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PIPELINE_FOLDER, 'add_on_greensfct'))
from greensfct_toolbox_v2 import greensfct_parser
from pipeline_helpers_vgeneral_phi_v2 import load_result, parse_options, save_result


def discretized_jump_matrix(r_grid, G, L):
    """[J(r_L)]_ij at the grid point L, [i, j]; G is the radial Green's function [r, r', i, j]."""
    h = r_grid[1] - r_grid[0]
    d_plus = (-3.0 * G[L, L] + 4.0 * G[L + 1, L] - G[L + 2, L]) / (2.0 * h)
    d_minus = (3.0 * G[L, L] - 4.0 * G[L - 1, L] + G[L - 2, L]) / (2.0 * h)
    return -r_grid[L]**3 * (d_plus - d_minus)


def main():
    args = parse_options(greensfct_parser("the jump condition of the radial Green's function",
                                          n=True))
    radial = load_result(args.data_dir,
                         f'greensfct_off_coincident_radial_n_{args.n}_s2_{args.s2:g}', args.tag)
    r_grid, G_n_matrix = radial['r_grid'], radial['G_n_matrix']
    N = G_n_matrix.shape[-1]

    # the source radii r' = r_L from 0.02 r_max on; a stencil needs two more points on its side
    L = np.arange(max(2, np.searchsorted(r_grid, 0.02 * r_grid[-1])), len(r_grid) - 2)
    r_prime = r_grid[L]
    deviation_matrix = np.array([discretized_jump_matrix(r_grid, G_n_matrix, k)
                                 for k in L]) - np.eye(N)                          # [r', i, j]
    largest = np.abs(deviation_matrix).max(axis=(1, 2))
    print(f"largest |[J(r')]_ij - delta_ij| = {largest.max():.3e} at r' = "
          f"{r_prime[largest.argmax()]:.4g}")
    save_result(args.data_dir, f'jump_condition_test_n_{args.n}_s2_{args.s2:g}', args.tag,
                r_prime=r_prime, deviation_matrix=deviation_matrix)


if __name__ == '__main__':
    main()
