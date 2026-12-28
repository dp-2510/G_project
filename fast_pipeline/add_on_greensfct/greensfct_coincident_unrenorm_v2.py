"""greensfct_coincident_unrenorm_v2.py -- the unrenormalized coincident Green's function in position
space at one s2,
    [G(x, x, s2)]_ij   = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G_n(r, r, s2)]_ij,
    [G_n(r, r, s2)]_ij = B^+_i(r) B^-_j(r) [G_matrix(r)]_ij,
with the free modefunctions B^pm_i of greensfct_toolbox_v2.
The sum diverges with n_max; the same sum up to n_half = n_max/2 shows it.  The divergence comes
from the first two terms of the Dyson series of G_n, the two subtractionwaves.  Without them the sum
    [G_dyson_geq2(r, s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^(k>=2)_n(r, r, s2)]_ij
converges, and the renormalized Green's function is built from it.  Its part above n_max, which is
left out, falls like 1/n_max^2: a second run with a larger --n-max shows its size.

READS   bounce_data_<tag>.npz, G_partial_traces_<tag>.npz (n_max, if --n-max is not given)
WRITES  greensfct_coincident_unrenorm_s2_<s2>_<tag>.npz: r_grid; G_unren_matrix,
        G_unren_matrix_half (up to n_half) and G_dyson_geq2_matrix, each [radius, i, j]; n_max,
        n_half
"""
import numpy as np

from greensfct_toolbox_v2 import (angular_momentum_cutoff, background_and_engine, check_s2,
                                  greensfct_parser, log_free_modefunctions, solve_waves)
from pipeline_helpers_vgeneral_phi_v2 import parse_options, save_result


def main():
    args = parse_options(greensfct_parser("the unrenormalized coincident Green's function",
                                          n_max=True, n_r=True))
    background, engine = background_and_engine(args.data_dir, args.tag)
    n_max = angular_momentum_cutoff(args)
    check_s2(args.s2, background, solved_waves=range(n_max + 1))
    r_grid = np.linspace(engine.r_start, engine.r_max, args.n_r)

    n_half = n_max // 2
    G_unren_matrix = np.zeros((args.n_r, engine.N, engine.N))
    G_dyson_geq2_matrix = np.zeros((args.n_r, engine.N, engine.N))
    for n, wave in enumerate(solve_waves(engine, range(n_max + 1), args.s2, r_grid)):
        log_B_minus, log_B_plus = log_free_modefunctions(wave['nu'], wave['kappa_i'], r_grid)
        G_matrix_geq2 = wave['G_matrix_dyson_order_2'] + wave['G_matrix_geq3']
        for i in range(engine.N):
            for j in range(engine.N):
                # (n+1)^2/(2 pi^2) B^+_i(r) B^-_j(r)
                weight = (n + 1)**2 / (2.0 * np.pi**2) * np.exp(log_B_plus[i] + log_B_minus[j])
                G_unren_matrix[:, i, j] += weight * wave['G_matrix'][:, i, j]
                G_dyson_geq2_matrix[:, i, j] += weight * G_matrix_geq2[:, i, j]
        if n == n_half:
            G_unren_matrix_half = G_unren_matrix.copy()

    save_result(args.data_dir, f'greensfct_coincident_unrenorm_s2_{args.s2:g}', args.tag,
                r_grid=r_grid, G_unren_matrix=G_unren_matrix,
                G_unren_matrix_half=G_unren_matrix_half, G_dyson_geq2_matrix=G_dyson_geq2_matrix,
                n_max=n_max, n_half=n_half)


if __name__ == '__main__':
    main()
