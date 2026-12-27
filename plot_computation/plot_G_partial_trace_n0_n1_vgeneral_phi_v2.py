"""plot_G_partial_trace_n0_n1_vgeneral_phi_v2.py -- the contributions of the negative mode (n = 0)
and of the zero modes (n = 1): for each of the two partial waves a figure with three curves
against s2,
    Gbar_n(s2)     the partial trace of the Green's function,
    Pbar_n(s2)     = (n+1)^2/(omega2_n0 + s2), the contribution of the dangerous mode, with a pole
                   at s2_z = -omega2_n0,
    Gbar'_n(s2)    = Gbar_n(s2) - Pbar_n(s2), which is smooth at the pole.

READS   bounce_data_<tag>.npz, G_partial_traces_<tag>.npz
WRITES  plot_G_partial_trace_n0_vgeneral_phi_v2_<bounce>.png and
        plot_G_partial_trace_n1_vgeneral_phi_v2_<bounce>.png
"""
import numpy as np
from scipy.integrate import simpson

from plot_common_vgeneral_phi_v2 import POINT_SIZE, legend_outside, save
import matplotlib.pyplot as plt
from fv_analytic_toolbox_vgeneral_phi_v2 import IK_prod_fv
from pipeline_helpers_vgeneral_phi_v2 import (load_background, load_result, parse_options,
                                              standard_parser)

COLOR_G, COLOR_P, COLOR_G_PRIME, COLOR_POLE = '#2a78d6', '#eb6834', '#1baf7a', '#52514e'
THICK_LINE_WIDTH = 2.2                    # of the two curves without data points


def free_partial_trace(n, s2, background):
    """Gbar^v_n(s2) = (n+1)^2 sum_i Int_0^{r_max} dr r I_nu(kappa_i r) K_nu(kappa_i r) at every
    s2, the partial trace of the free Green's function; nu = n + 1, kappa_i = sqrt(m_i^2 + s2)."""
    R, kappa_i = background['R'], np.sqrt(background['m2'] + s2[:, None])               # [s2, i]
    return (n + 1)**2 * simpson(R * IK_prod_fv(n + 1.0, kappa_i[:, :, None] * R).sum(axis=1), x=R)


def gap_at_pole(s2, y, s2_z):
    """s2 and y with a nan at the pole s2_z, so that no line joins its two sides."""
    k = np.searchsorted(s2, s2_z)
    return np.insert(s2, k, s2_z), np.insert(y, k, np.nan)


def main():
    args = parse_options(standard_parser('the partial traces of n = 0 and n = 1 against s2, with '
                                         'and without the negative mode and the zero modes'))
    background = load_background(args.data_dir, args.tag)
    traces = load_result(args.data_dir, 'G_partial_traces', args.tag)
    s2 = traces['s2']
    s2_fine = np.geomspace(s2[0], s2[-1], 2000)

    for n, mode in ((0, 'negative mode'), (1, 'zero mode')):
        omega2 = background[f'omega2_{n}r'][0]
        G = traces['G_partial_trace_n_minus_fv'][n] + free_partial_trace(n, s2, background)
        G_prime = G - (n + 1)**2 / (omega2 + s2)
        P = (n + 1)**2 / (omega2 + s2_fine)

        G_label, P_label = rf'\overline{{G}}_{{n={n}}}(s^2)', rf'\overline{{P}}_{{n={n}}}(s^2)'
        omega2_label = rf'\omega^2_{{{n},0}}'
        fig, ax = plt.subplots(figsize=(7.0, 4.4))
        ax.plot(*gap_at_pole(s2, G, -omega2), color=COLOR_G, marker='o', ms=POINT_SIZE, mew=0,
                zorder=4, label=f'${G_label}$')
        ax.plot(*gap_at_pole(s2_fine, P, -omega2), color=COLOR_P, lw=THICK_LINE_WIDTH, zorder=3,
                label=f'${P_label} = {(n + 1)**2}/({omega2_label} + s^2)$')
        ax.plot(s2, G_prime, color=COLOR_G_PRIME, lw=THICK_LINE_WIDTH, zorder=3,
                label=rf'$\overline{{G}}^{{\prime}}_{{n={n}}}(s^2) = {G_label} - {P_label}$')
        if n == 0:                        # for n = 1 the pole, s2 = 0, lies left of the picture
            ax.axvline(-omega2, color=COLOR_POLE, ls='-.', zorder=2,
                       label=f'{mode} pole at $s^2_z = -{omega2_label}$')
        # the curves with the pole leave the picture at four times the largest |Gbar'_n|
        y_max = 4.0 * np.abs(G_prime).max()
        ax.set_ylim(-y_max if min(G.min(), P.min(), G_prime.min()) < 0.0 else -0.05 * y_max, y_max)
        ax.set_xscale('log')
        ax.grid(True, which='both')
        ax.set_xlabel(r'$s^2$')
        ax.set_title(f'{mode.capitalize()} contribution')
        legend_outside(ax, 'below')
        save(fig, background, f'plot_G_partial_trace_n{n}')


if __name__ == '__main__':
    main()
