"""plot_greensfct_coincident_unrenorm_v2.py -- the entries of the unrenormalized coincident Green's
function in position space at one s2,
    [G(x, x, s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G_n(r, r, s2)]_ij,
against r, with the sum cut at n_max (solid) and at n_max/2 (dashed): the distance between the two
curves shows the UV divergence of the sum.

READS   bounce_data_<tag>.npz, greensfct_coincident_unrenorm_s2_<s2>_<tag>.npz
WRITES  plot_greensfct_coincident_unrenorm_v2_<bounce>_s2_<s2>.png
"""
from plot_toolbox_v2 import save, trim_edge
import matplotlib.pyplot as plt
from greensfct_toolbox_v2 import greensfct_parser
from pipeline_helpers_vgeneral_phi_v2 import load_background, load_result, parse_options


def main():
    args = parse_options(greensfct_parser("the unrenormalized coincident Green's function"))
    background = load_background(args.data_dir, args.tag)
    unrenorm = load_result(args.data_dir, f'greensfct_coincident_unrenorm_s2_{args.s2:g}', args.tag)
    k = trim_edge(unrenorm['r_grid'])
    r, N = unrenorm['r_grid'][k:], len(background['m2'])

    fig, axes = plt.subplots(N, N, figsize=(3.7 * N, 2.9 * N), sharex=True, squeeze=False,
                             gridspec_kw={'hspace': 0.38})
    for i in range(N):
        for j in range(N):
            ax = axes[i, j]
            ax.plot(r, unrenorm['G_unren_matrix'][k:, i, j],
                    label=rf"$G_{{\rm unren}}$: waves $n=0$ to ${unrenorm['n_max']}$")
            ax.plot(r, unrenorm['G_unren_matrix_half'][k:, i, j], ls='--',
                    label=rf"$G_{{\rm unren}}$: waves $n=0$ to ${unrenorm['n_half']}$")
            ax.set_title(rf'$[G(x,x)]_{{{i + 1}{j + 1}}}$')
            ax.set_xlabel(r'$r$')
            ax.grid(True)
    # the title above the panels and one legend for all of them below
    fig.suptitle(r"Unrenormalized coincident $x$-space Green's function at "
                 rf'$s^2={args.s2:g}$', y=0.88 + 0.2524 / N)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(0.5, 0.11 - 0.18 / N), ncol=2)
    save(fig, background, 'plot_greensfct_coincident_unrenorm_v2', f's2_{args.s2:g}')


if __name__ == '__main__':
    main()
