"""plot_jump_condition_test_vgeneral_phi_v2.py -- the figure of the Green's equation test: the
deviation [J(r')]_ij - delta_ij of the discretized jump condition of one partial wave n against the
source radius r', left the diagonal entries, right the off-diagonal ones.

RUN     python test/greensequation_test/plot_jump_condition_test_vgeneral_phi_v2.py --n 3 --s2 0.5
READS   bounce_data_<tag>.npz, jump_condition_test_n_<n>_s2_<s2>_<tag>.npz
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
from pipeline_helpers_vgeneral_phi_v2 import load_result, parse_options


def main():
    args = parse_options(greensfct_parser("the figure of the Green's equation test", n=True))
    bounce = load_result(args.data_dir, 'bounce_data', args.tag)
    test = load_result(args.data_dir, f'jump_condition_test_n_{args.n}_s2_{args.s2:g}', args.tag)
    r_prime, deviation_matrix = test['r_prime'], test['deviation_matrix']
    N = deviation_matrix.shape[-1]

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
    save(fig, bounce, 'plot_jump_condition_test', 'greensequation_test',
         f'_n_{args.n}_s2_{args.s2:g}')


if __name__ == '__main__':
    main()
