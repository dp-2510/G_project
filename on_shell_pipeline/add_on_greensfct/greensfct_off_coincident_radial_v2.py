"""greensfct_off_coincident_radial_v2.py -- the radial off-coincident Green's function of one
partial wave n at one s2,
    r > r':  [G_n(r, r', s2)]_ij = sum_ab phi^+_{ia}(r) [C^-1]_ba phi^-_{jb}(r'),
    r < r':  [G_n(r, r', s2)]_ij = sum_ab phi^-_{ia}(r) [C^-1]_ab phi^+_{jb}(r'),
from the two fundamental matrices phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)], with the
free modefunctions B^pm_i of greensfct_toolbox_v2, and their constant Wronskian C_ab.

READS   bounce_data_<tag>.npz
WRITES  greensfct_off_coincident_radial_n_<n>_s2_<s2>_<tag>.npz: r_grid; G_n_matrix [r, r', i, j];
        h_minus_matrix, h_plus_matrix [r, i, a]
"""
import numpy as np

from greensfct_toolbox_v2 import (background_and_engine, check_s2, greensfct_parser,
                                  log_free_modefunctions, solve_waves)
from pipeline_helpers_vgeneral_phi_v2 import parse_options, save_result


def build_G_n(engine, wave, r_grid, minus_free=False):
    """[G_n(r, r', s2)]_ij for r and r' on r_grid, [r, r', i, j], from one partial wave of
    solve_waves; with minus_free the difference G_n - G^v_n, without the free Green's function."""
    log_B_minus, log_B_plus = log_free_modefunctions(wave['nu'], wave['kappa_i'], r_grid)
    G_n_matrix = np.zeros((len(r_grid), len(r_grid), engine.N, engine.N))
    for i in range(engine.N):
        for j in range(engine.N):
            # B^+_i(r) B^-_j(r'), a table with the row r and the column r'; np.tril keeps its part
            # r >= r'
            B_B = np.exp(np.tril(np.add.outer(log_B_plus[i], log_B_minus[j])))
            sum_ab = (wave['one_plus_h_plus_matrix'][:, i] @ wave['C_inv_matrix'].T
                      @ wave['one_plus_h_minus_matrix'][:, j].T)
            if minus_free and i == j:
                sum_ab = sum_ab - 1.0                              # G^v_n: h = 0 and C = 1
            G_n_ij = np.tril(B_B * sum_ab)
            G_n_matrix[:, :, i, j] += G_n_ij
            # r < r': the value at (r', r) with i and j exchanged
            G_n_matrix[:, :, j, i] += np.tril(G_n_ij, -1).T
    return G_n_matrix


def main():
    args = parse_options(greensfct_parser("the radial off-coincident Green's function",
                                          n=True, n_r=True))
    background, engine = background_and_engine(args.data_dir, args.tag)
    check_s2(args.s2, background, solved_waves=[args.n])
    r_grid = np.linspace(engine.r_start, engine.r_max, args.n_r)

    wave = solve_waves(engine, [args.n], args.s2, r_grid)[0]
    G_n_matrix = build_G_n(engine, wave, r_grid)

    save_result(args.data_dir, f'greensfct_off_coincident_radial_n_{args.n}_s2_{args.s2:g}',
                args.tag, r_grid=r_grid, G_n_matrix=G_n_matrix,
                h_minus_matrix=wave['one_plus_h_minus_matrix'] - np.eye(engine.N),
                h_plus_matrix=wave['one_plus_h_plus_matrix'] - np.eye(engine.N))


if __name__ == '__main__':
    main()
