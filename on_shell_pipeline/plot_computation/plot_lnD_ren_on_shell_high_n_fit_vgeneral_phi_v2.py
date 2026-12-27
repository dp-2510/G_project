"""plot_lnD_ren_on_shell_high_n_fit_vgeneral_phi_v2.py -- the fit behind the high-n tail Zcal:
(n+1)^3 I_n(inf) of the computed partial waves against n (points), and the fit function
    I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7,
times (n+1)^3 (line), on its fit window n_max/2 <= n <= n_max and beyond n_max, where Zcal sums
it.  For n -> inf it goes to the fit coefficient a; the analytical value of this limit is
A3 = (1/16) Int dr r^5 tr[U_int^3].

READS   bounce_data_<tag>.npz, lnD_ren_on_shell_<tag>.npz
WRITES  plot_lnD_ren_on_shell_high_n_fit_vgeneral_phi_v2_<bounce>.png
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import (DOTTED_LINE_WIDTH, POINT_SIZE, legend_outside, save,
                                         tex_number)
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import (load_background, load_result, parse_options,
                                              standard_parser)

COLOR_DATA, COLOR_FIT, COLOR_A3 = 'tab:blue', 'tab:orange', 'tab:green'


def signed_term(x, power):
    """' + |x|/(n+1)^power' or ' - |x|/(n+1)^power' for the label of the fit."""
    sign = '+' if x >= 0.0 else '-'
    return rf' {sign} {tex_number(abs(x))}/(n+1)^{power}'


def main():
    args = parse_options(standard_parser('the fit behind the high-n tail: (n+1)^3 I_n(inf) '
                                         'against n'))
    result = load_result(args.data_dir, 'lnD_ren_on_shell', args.tag)
    n, n_max = result['n'], int(result['n_max'])
    n_start = int(np.ceil(n_max / 2))                          # the first wave of the fit window
    a, b, c, A3 = (float(result[key]) for key in ('fit_a', 'fit_b', 'fit_c', 'A3'))
    n_fit = np.arange(n_start, 3 * n_max + 1)
    fit = a + b / (n_fit + 1.0)**2 + c / (n_fit + 1.0)**4

    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.plot(n, (n + 1.0)**3 * result['I_n_inf'], 'o', color=COLOR_DATA, ms=POINT_SIZE, mew=0,
            zorder=4, label=r'$(n+1)^3\, I_n(s^2 = \infty)$')
    ax.plot(n_fit, fit, '-', color=COLOR_FIT, zorder=3,
            label=rf'fit: ${tex_number(a)}' + signed_term(b, 2) + signed_term(c, 4) + '$')
    ax.axvline(n_start, color='0.35', ls=':', lw=DOTTED_LINE_WIDTH,
               label=rf'fit window starts at: $n_{{start}} = {n_start}$')
    ax.axvline(n_max, color='0.35', ls='--', lw=DOTTED_LINE_WIDTH,
               label=rf'fit window ends at: $n_{{max}} = {n_max}$')
    ax.axhline(a, color=COLOR_FIT, ls=':', lw=DOTTED_LINE_WIDTH, zorder=2,
               label=rf'$n \to \infty$ limit of the fit function: $a = {tex_number(a)}$')
    ax.axhline(A3, color=COLOR_A3, ls='--', zorder=2,
               label=(r'$n \to \infty$ limit, the analytical coefficient: '
                      rf'$A_3 = {tex_number(A3)}$'))
    ax.set_xlim(0, n_fit[-1])
    # the y axis shows the fit window and the two limits; the lowest partial waves lie outside
    ax.set_ylim(sorted([1.015 * max(a, A3, key=abs), 0.97 * fit[0]]))
    ax.set_xlabel(r'$n$')
    ax.set_ylabel(r'$(n+1)^3\, I_n(s^2 = \infty)$')
    ax.set_title(r'High-$n$ fit function')
    ax.grid(True, which='both')
    legend_outside(ax, 'below', below=-0.25)
    save(fig, load_background(args.data_dir, args.tag), 'plot_lnD_ren_on_shell_high_n_fit')


if __name__ == '__main__':
    main()
