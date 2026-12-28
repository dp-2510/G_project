"""plot_det_C_vgeneral_phi_v2.py -- the search for the dangerous mode eigenvalues: |det C| of the
constant Wronskian C(n, s2) against s2, for n = 0 (top) and n = 1 (bottom), with the zero crossings
s2_z = -omega2 (dashed): the negative mode eigenvalue omega2_00 and the zero mode eigenvalue
omega2_10.

READS   bounce_data_<tag>.npz
WRITES  plot_det_C_vgeneral_phi_v2_<bounce>.png
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import POINT_SIZE, legend_outside, save, tex_number
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import load_background, parse_options, standard_parser


def panel(ax, n, background, s2_window):
    """|det C(n, s2)| at the nodes of the coarse s2 grid, and its zero crossings."""
    det_C_label = rf'$|\det[C^{{(n={n})}}_{{\alpha\beta}}(s^2)]|$'
    ax.plot(background[f's2_n{n}'], np.abs(background[f'det_C_n{n}']), color='#2a78d6',
            marker='o', ms=POINT_SIZE, mew=0, label=det_C_label)
    for r, omega2 in enumerate(background[f'omega2_{n}r']):           # the legend names the first
        label = rf'zero-crossing location at $s^2_z=-\omega^2_{{{n},0}}={tex_number(-omega2)}$'
        ax.axvline(-omega2, color='#eb6834', ls='--', label=label if r == 0 else None)
    ax.set_xlim(*s2_window)
    ax.set_yscale('log')
    ax.set_xlabel(r'$s^2$')
    ax.set_ylabel(det_C_label)
    ax.set_title(('Negative' if n == 0 else 'Zero') + ' mode eigenvalue search')
    ax.grid(True, which='both')
    legend_outside(ax, 'below', below=-0.25)


def main():
    args = parse_options(standard_parser('the search for the dangerous mode eigenvalues: |det C| '
                                         'against s2 for n = 0 and n = 1'))
    background = load_background(args.data_dir, args.tag)
    # both panels show s2 from -hi/9 to hi, hi = the end of the n = 0 grid, rounded up
    s2_high = background['s2_n0'][-1]
    step = 0.5 * 10.0**np.floor(np.log10(s2_high))
    hi = step * np.ceil(s2_high / step)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 8.4), gridspec_kw={'hspace': 0.75})
    for n in (0, 1):
        panel(axes[n], n, background, (-hi / 9.0, hi))
    save(fig, background, 'plot_det_C')


if __name__ == '__main__':
    main()
