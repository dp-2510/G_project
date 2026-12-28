"""plot_greensfct_coincident_renorm_on_shell_v2.py -- the entries of the renormalized coincident
Green's function in position space at one s2 against r (black), with its two terms,
    [G_ren_on_shell(x, x, s2)]_ij
        = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^(k>=2)_n(r, r, s2)]_ij   (blue)
          + [G^(1)_on_shell(r, s2)]_ij                                     (orange):
the sum over the partial waves without the two subtractionwaves, and the first Dyson term in the
on-shell scheme.

READS   bounce_data_<tag>.npz, greensfct_coincident_renorm_on_shell_s2_<s2>_<tag>.npz
WRITES  plot_greensfct_coincident_renorm_on_shell_v2_<bounce>_s2_<s2>.png
"""
from plot_toolbox_v2 import save, trim_edge
import matplotlib.pyplot as plt
from greensfct_toolbox_v2 import greensfct_parser
from pipeline_helpers_vgeneral_phi_v2 import load_background, load_result, parse_options

# the subscript of a renormalized quantity: dim-reg with on-shell below it
SCHEME = r'\underset{\text{on-shell}}{\text{dim-reg}}'


def main():
    args = parse_options(greensfct_parser("the renormalized coincident Green's function"))
    background = load_background(args.data_dir, args.tag)
    renorm = load_result(args.data_dir, f'greensfct_coincident_renorm_on_shell_s2_{args.s2:g}',
                         args.tag)
    k = trim_edge(renorm['r_grid'])
    r, N = renorm['r_grid'][k:], len(background['m2'])

    fig, axes = plt.subplots(N, N, figsize=(3.7 * N, 2.9 * N), sharex=True, squeeze=False,
                             gridspec_kw={'hspace': 0.38})
    for i in range(N):
        for j in range(N):
            ax = axes[i, j]
            ax.plot(r, renorm['G_ren_on_shell_matrix'][k:, i, j], color='k',
                    label=rf'$[G_{{{SCHEME}}}(x,x)]_{{ij}}$')
            ax.plot(r, renorm['G_dyson_geq2_matrix'][k:, i, j], color='tab:blue',
                    label=rf"$\frac{{1}}{{2\pi^2}}\sum_{{n=0}}^{{{renorm['n_max']}}}"
                          r'(n+1)^2\,[G^{(k\geq 2)}_n(r,r)]_{ij}$')
            ax.plot(r, renorm['G1_ren_on_shell_addback_matrix'][k:, i, j], color='tab:orange',
                    label=rf'$[G^{{(1)}}_{{{SCHEME}}}(r)]_{{ij}}$')
            ax.set_title(rf'$[G_{{{SCHEME}}}(x,x)]_{{{i + 1}{j + 1}}}$', va='bottom')
            ax.set_xlabel(r'$r$')
            ax.grid(True)
    # the title above the panels and one legend for all of them below
    fig.suptitle(r"Renormalized coincident $x$-space Green's function at "
                 rf'$s^2={args.s2:g}$', y=0.88 + 0.3144 / N)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center',
               bbox_to_anchor=(0.5, 0.11 - 0.18 / N), ncol=3)
    save(fig, background, 'plot_greensfct_coincident_renorm_on_shell_v2', f's2_{args.s2:g}')


if __name__ == '__main__':
    main()
