"""plot_h_functions_v2.py -- the h-basisfunctions of one partial wave n at one s2, the deviation of
the two fundamental matrices on the bounce from the free modefunctions,
    phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
    B^-_i(r) = I_nu(kappa_i r)/r,   B^+_i(r) = K_nu(kappa_i r)/r.
Left the - branch, right the + branch.  The label h^{pm,alpha}_{n,i} is the field component i of the
h-basisfunction alpha, the entry h^pm_{ia} with a = alpha.

READS   bounce_data_<tag>.npz, greensfct_off_coincident_radial_n_<n>_s2_<s2>_<tag>.npz
WRITES  plot_h_functions_v2_<bounce>_n<n>_s2_<s2>.png
"""
import numpy as np

from plot_toolbox_v2 import save, trim_edge
import matplotlib.pyplot as plt
from greensfct_toolbox_v2 import greensfct_parser
from pipeline_helpers_vgeneral_phi_v2 import load_background, load_result, parse_options


def main():
    args = parse_options(greensfct_parser('the h-basisfunctions of one partial wave', n=True))
    background = load_background(args.data_dir, args.tag)
    radial = load_result(args.data_dir,
                         f'greensfct_off_coincident_radial_n_{args.n}_s2_{args.s2:g}', args.tag)
    k = trim_edge(radial['r_grid'])
    r, N = radial['r_grid'][k:], len(background['m2'])
    # the h-ODE engine has the constants kappa_i^-nu in B^-_i and kappa_i^nu in B^+_i.  Without them
    # h^-_{ia} has the factor (kappa_a/kappa_i)^nu, and h^+_{ia} its inverse
    kappa_i = np.sqrt(background['m2'] + args.s2)
    factor = (kappa_i / kappa_i[:, None])**(args.n + 1)                                 # [i, a]

    # one color per entry (i, alpha), named C0, C1, ... by matplotlib
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharex=True, gridspec_kw={'wspace': 0.55})
    for ax, branch, h_matrix, line_style in (
            (axes[0], '-', radial['h_minus_matrix'][k:] * factor, '-'),
            (axes[1], '+', radial['h_plus_matrix'][k:] / factor, '--')):
        for i in range(N):
            for alpha in range(N):
                ax.plot(r, h_matrix[:, i, alpha], color=f'C{i * N + alpha}', ls=line_style,
                        label=rf'$h^{{{branch},{alpha + 1}}}_{{{args.n},{i + 1}}}(r)$')
        ax.set_xlabel(r'$r$')
        ax.set_ylabel(rf'$h^{{{branch}}}(r)$-basisfunctions')
        ax.grid(True)
    fig.suptitle(r'$h^{\pm,\alpha}_{n,i}(r)$-basisfunctions at '
                 rf'$n={args.n}$, $s^2={args.s2:g}$', y=1.005)
    # one legend below both panels, h^- in its upper row and h^+ in its lower one
    curves = [curve for pair in zip(axes[0].lines, axes[1].lines) for curve in pair]
    fig.legend(handles=curves, loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=N * N)
    save(fig, background, 'plot_h_functions_v2', f'n{args.n}_s2_{args.s2:g}')


if __name__ == '__main__':
    main()
