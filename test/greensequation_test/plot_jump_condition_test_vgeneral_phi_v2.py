"""plot_jump_condition_test_vgeneral_phi_v2.py -- the Green's equation test: the discretized jump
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
The figure shows J - delta against r', left the diagonal entries, right the off-diagonal ones.

RUN     python add_on_greensfct/greensfct_off_coincident_radial_v2.py --n 3 --s2 0.5
        python test/greensequation_test/plot_jump_condition_test_vgeneral_phi_v2.py --n 3 --s2 0.5
READS   bounce_data_<tag>.npz, greensfct_off_coincident_radial_n_<n>_s2_<s2>_<tag>.npz
WRITES  plot_jump_condition_test_vgeneral_phi_v2_<bounce>_n_<n>_s2_<s2>.png
"""
import os
import sys

import numpy as np

PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for folder in ('plot_computation', 'add_on_greensfct'):
    sys.path.insert(0, os.path.join(PIPELINE_FOLDER, folder))
from plot_common_vgeneral_phi_v2 import DOTTED_LINE_WIDTH, legend_outside, save
import matplotlib.pyplot as plt
from greensfct_toolbox_v2 import greensfct_parser
from pipeline_helpers_vgeneral_phi_v2 import load_background, load_result, parse_options


def discretized_jump_matrix(r_grid, G, L):
    """[J(r_L)]_ij at the grid point L, [i, j]; G is the radial Green's function [r, r', i, j]."""
    h = r_grid[1] - r_grid[0]
    d_plus = (-3.0 * G[L, L] + 4.0 * G[L + 1, L] - G[L + 2, L]) / (2.0 * h)
    d_minus = (3.0 * G[L, L] - 4.0 * G[L - 1, L] + G[L - 2, L]) / (2.0 * h)
    return -r_grid[L]**3 * (d_plus - d_minus)


def main():
    args = parse_options(greensfct_parser("the jump condition of the radial Green's function",
                                          n=True))
    background = load_background(args.data_dir, args.tag)
    radial = load_result(args.data_dir,
                         f'greensfct_off_coincident_radial_n_{args.n}_s2_{args.s2:g}', args.tag)
    r_grid, N = radial['r_grid'], len(background['m2'])

    # the source radii r' = r_L from 0.02 r_max on; a stencil needs two more points on its side
    L = np.arange(max(2, np.searchsorted(r_grid, 0.02 * r_grid[-1])), len(r_grid) - 2)
    r_prime = r_grid[L]
    deviation_matrix = np.array([discretized_jump_matrix(r_grid, radial['G_n_matrix'], k)
                                 for k in L]) - np.eye(N)                          # [r', i, j]
    largest = np.abs(deviation_matrix).max(axis=(1, 2))
    print(f"largest |[J(r')]_ij - delta_ij| = {largest.max():.3e} at r' = "
          f"{r_prime[largest.argmax()]:.4g}")

    # one color per entry (i, j), named C0, C1, ... by matplotlib
    fig, axes = plt.subplots(1, min(N, 2), figsize=(7.94 if N > 1 else 4.4, 3.6), squeeze=False,
                             gridspec_kw={'wspace': 0.66})
    for i in range(N):
        for j in range(N):
            if i == j:
                ax, label = axes[0, 0], rf'$[\mathcal{{J}}]_{{{i + 1}{j + 1}}} - 1$'
                ax.set_ylabel(r"$[\mathcal{J}(r')]_{ii} - 1$")
            else:
                ax, label = axes[0, 1], rf'$[\mathcal{{J}}]_{{{i + 1}{j + 1}}}$'
                ax.set_ylabel(r"$[\mathcal{J}(r')]_{ij},\ i \neq j$")
            ax.plot(r_prime, deviation_matrix[:, i, j], color=f'C{i * N + j}',
                    ls='--' if i > j else '-', label=label)
    # the left panel shows 98 % of its values: at the smallest r' the error grows
    lowest, highest = np.percentile(np.einsum('Lii->Li', deviation_matrix), [1, 99])
    lowest, highest = min(lowest, 0.0), max(highest, 0.0)
    margin = 0.1 * (highest - lowest)
    axes[0, 0].set_ylim(lowest - margin, highest + margin)
    for ax in axes[0]:
        ax.axhline(0.0, color='k', ls=':', lw=DOTTED_LINE_WIDTH)
        ax.set_xlabel(r"$r'$")
        ax.grid(True)
        legend_outside(ax, 'below', below=-0.24, ncol=2)
    fig.suptitle("Discretized jump condition of the radial Green's function at "
                 rf'$n={args.n}$, $s^2={args.s2:g}$', y=1.005)
    save(fig, background, 'plot_jump_condition_test', 'greensequation_test',
         f'_n_{args.n}_s2_{args.s2:g}')


if __name__ == '__main__':
    main()
