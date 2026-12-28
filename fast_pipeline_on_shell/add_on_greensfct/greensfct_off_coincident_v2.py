"""greensfct_off_coincident_v2.py -- the off-coincident Green's function in position space at one s2
and one angle theta between x and x', r = |x| and r' = |x'| on the radial grid,
    [G(x, x', s2)]_ij = [G^v(x, x', s2)]_ij
        + 1/(2 pi^2) sum_{n=0}^{n_max} (n+1) U_n(cos theta) [G_n(r, r', s2) - G^v_n(r, r', s2)]_ij.
The free Green's function G^v is known in closed form.  The sum of G_n alone would need many more
partial waves next to r = r'.

READS   bounce_data_<tag>.npz, G_partial_traces_<tag>.npz (n_max, if --n-max is not given)
WRITES  greensfct_off_coincident_s2_<s2>_<tag>.npz: r_grid; G_matrix_off_coincident [r, r', i, j],
        nan at x = x', where it is infinite; theta, n_max
"""
import numpy as np

from greensfct_toolbox_v2 import (G_fv, angular_momentum_cutoff, angular_weight,
                                  background_and_engine, check_s2, distance, greensfct_parser,
                                  solve_waves)
from greensfct_off_coincident_radial_v2 import build_G_n
from pipeline_helpers_vgeneral_phi_v2 import parse_options, save_result


def main():
    args = parse_options(greensfct_parser("the off-coincident Green's function in position space",
                                          n_max=True, n_r=True, theta=True))
    background, engine = background_and_engine(args.data_dir, args.tag)
    n_max = angular_momentum_cutoff(args)
    check_s2(args.s2, background, solved_waves=range(n_max + 1))
    r_grid = np.linspace(engine.r_start, engine.r_max, args.n_r)

    d = distance(r_grid[:, None], r_grid, args.theta)                                   # [r, r']
    G_matrix = G_fv(d, engine.kappa(args.s2))[..., None] * np.eye(engine.N)       # [r, r', i, j]
    for n, wave in enumerate(solve_waves(engine, range(n_max + 1), args.s2, r_grid)):
        G_matrix += angular_weight(n, args.theta) * build_G_n(engine, wave, r_grid, minus_free=True)

    save_result(args.data_dir, f'greensfct_off_coincident_s2_{args.s2:g}', args.tag, r_grid=r_grid,
                G_matrix_off_coincident=G_matrix, theta=args.theta, n_max=n_max)


if __name__ == '__main__':
    main()
