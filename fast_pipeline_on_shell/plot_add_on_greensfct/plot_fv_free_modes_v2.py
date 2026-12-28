"""plot_fv_free_modes_v2.py -- the free modefunctions of one partial wave n at one s2, one pair for
every field component i,
    B^-_{n+1}(r) = I_nu(kappa_i r)/r   (regular at r = 0),
    B^+_{n+1}(r) = K_nu(kappa_i r)/r   (decaying at r -> inf),
    nu = n + 1,   kappa_i = sqrt(m_i^2 + s2).
The figure shows ln B^pm against r.

READS   bounce_data_<tag>.npz
WRITES  plot_fv_free_modes_v2_<bounce>_n<n>_s2_<s2>.png
"""
import numpy as np

from plot_toolbox_v2 import save, trim_edge
import matplotlib.pyplot as plt
from greensfct_toolbox_v2 import check_s2, greensfct_parser
from fv_analytic_toolbox_vgeneral_phi_v2 import dlogI_and_logI, dlogK_and_logK
from pipeline_helpers_vgeneral_phi_v2 import load_background, parse_options
from plot_common_vgeneral_phi_v2 import legend_outside


def main():
    args = parse_options(greensfct_parser('the free modefunctions of one partial wave', n=True))
    background = load_background(args.data_dir, args.tag)
    check_s2(args.s2, background, solved_waves=())
    r = background['R'][trim_edge(background['R']):]
    nu, kappa_i = args.n + 1, np.sqrt(background['m2'] + args.s2)

    # one color per field component i, named C0, C1, ... by matplotlib
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for i, kappa in enumerate(kappa_i):
        print(f'kappa_{i + 1} = {kappa:.6f}')
        ax.plot(r, dlogI_and_logI(nu, kappa * r)[1] - np.log(r), color=f'C{i}',
                label=rf'$B^-_{{{nu}}}(r) = I_{{{nu}}}(\kappa_{{{i + 1}}} r)/r$')
        ax.plot(r, dlogK_and_logK(nu, kappa * r)[1] - np.log(r), color=f'C{i}', ls='--',
                label=rf'$B^+_{{{nu}}}(r) = K_{{{nu}}}(\kappa_{{{i + 1}}} r)/r$')
    ax.set_xlabel(r'$r$')
    ax.set_ylabel(r'$\ln(B^{\pm}(r))$')
    ax.grid(True)
    ax.set_title(rf'Free modefunctions at $n={args.n}$, $s^2={args.s2:g}$')
    legend_outside(ax)
    save(fig, background, 'plot_fv_free_modes_v2', f'n{args.n}_s2_{args.s2:g}')


if __name__ == '__main__':
    main()
