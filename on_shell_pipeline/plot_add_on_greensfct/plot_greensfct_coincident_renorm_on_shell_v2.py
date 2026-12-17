#!/usr/bin/env python3
"""plot_greensfct_coincident_renorm_on_shell_v2.py -- the renormalized G(x, x, s2),
on-shell scheme.

Every entry of the renormalized coincident Green's function in position space
against r, with its two terms drawn separately:

    [G_{dim-reg,on-shell}(x, x, s2)]_ij
        = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^(k>=2)_n(r, r, s2)]_ij
          + [G^(1)_{dim-reg,on-shell}(r, s2)]_ij,

the stored G_ren_on_shell_matrix (black) = G_dyson_geq2_matrix (blue) +
G1_ren_on_shell_addback_matrix (orange): the partial wave sum without the two
subtractionwaves (the Dyson orders k >= 2 in U_int) and the finite addback term, the
on-shell renormalized first Dyson term.  The on-shell renormalized zeroth Dyson term is
zero and has no curve.

    python3 plot_greensfct_coincident_renorm_on_shell_v2.py --s2 0.5

READS   greensfct_coincident_renorm_on_shell_v2_<tag>_s2<v>.npz, written by
        add_on_greensfct/greensfct_coincident_renorm_on_shell_v2.py: r_grid,
        G_ren_on_shell_matrix, G1_ren_on_shell_addback_matrix, G_dyson_geq2_matrix, n_max, s2
WRITES  plot_greensfct_coincident_renorm_on_shell_v2_<bounce>_s2<v>.png into the run's
        folder pictures/pictures_<potential>_<bounce>/add_on_greensfct/ (or --out-dir)
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from plot_toolbox_v2 import (add_plot_cli, load_npz,
                             savefig, s2_filetag, trim_edge, resolve_tag,
                             bounce_label)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_plot_cli(ap)
    args = ap.parse_args()
    resolve_tag(args)
    coincident_renorm_npz = load_npz(args.data_dir,
                                     f'greensfct_coincident_renorm_on_shell_v2_{args.tag}'
                                     f'_s2{s2_filetag(args.s2)}.npz')
    r_grid = coincident_renorm_npz['r_grid']
    G_ren_on_shell_matrix = coincident_renorm_npz['G_ren_on_shell_matrix']
    G1_ren_on_shell_addback_matrix = coincident_renorm_npz['G1_ren_on_shell_addback_matrix']
    G_dyson_geq2_matrix = coincident_renorm_npz['G_dyson_geq2_matrix']
    # drop the first ~4% of the grid, as in every figure here (the same r
    # axis); G_ren_on_shell and its two terms stay finite as r -> 0
    k = trim_edge(r_grid)
    r_grid, G_ren_on_shell_matrix, G1_ren_on_shell_addback_matrix, G_dyson_geq2_matrix = (
        r_grid[k:], G_ren_on_shell_matrix[k:], G1_ren_on_shell_addback_matrix[k:],
        G_dyson_geq2_matrix[k:])
    N = G_ren_on_shell_matrix.shape[-1]

    # the scheme subscript of the formula, dim-reg over on-shell (mathtext has
    # no \substack; \underset keeps dim-reg at the height of a subscript)
    scheme = r'\underset{\text{on-shell}}{\text{dim-reg}}'
    n_max = int(coincident_renorm_npz['n_max'])

    # the rows a bit further apart than the default: the two-line scheme
    # subscript of the panel titles would touch the r label above them;
    # a picture <= 8 in wide at N = 2
    fig, axes = plt.subplots(N, N, figsize=(3.7 * N, 2.9 * N), sharex=True,
                             gridspec_kw={'hspace': 0.38})
    axes = np.atleast_2d(axes)
    for i in range(N):
        for j in range(N):
            ax = axes[i, j]
            ax.plot(r_grid, G_ren_on_shell_matrix[:, i, j], color='k',
                    label=rf'$[G_{{{scheme}}}(x,x)]_{{ij}}$')
            ax.plot(r_grid, G_dyson_geq2_matrix[:, i, j],
                    color='tab:blue',
                    label=rf'$\frac{{1}}{{2\pi^2}}\sum_{{n=0}}^{{{n_max}}}'
                          rf'(n+1)^2\,[G^{{(k\geq 2)}}_n(r,r)]_{{ij}}$')
            ax.plot(r_grid, G1_ren_on_shell_addback_matrix[:, i, j],
                    color='tab:orange',
                    label=rf'$[G^{{(1)}}_{{{scheme}}}(r)]_{{ij}}$')
            # the field components counted from 1 (phi'_1 is index 0); the
            # title aligned at its bottom, so the on-shell under dim-reg stays
            # above the frame
            ax.set_title(rf'$[G_{{{scheme}}}(x,x)]_{{{i + 1}{j + 1}}}$',
                         va='bottom')
            ax.set_xlabel(r'$r$'); ax.grid(True)
    fig.suptitle(r"Renormalized coincident $x$-space Green's function at "
                 rf'$s^2={float(coincident_renorm_npz["s2"]):g}$', y=1.0372)
    # one legend for all panels, right below the panel grid (every panel draws
    # the same three curves)
    hh, ll = axes[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=3)
    savefig(fig, args, f'plot_greensfct_coincident_renorm_on_shell_v2_{bounce_label(args)}'
                 f'_s2{s2_filetag(args.s2)}.png')


if __name__ == '__main__':
    main()
