"""plot_thin_wall_test_vgeneral_phi_v2.py -- the figure of the thin-wall test: the radial
off-coincident Green's function G_n(r, r', s2) for a source at the bubble wall, r' = R, against r:
the analytical one of the thin-wall approximation, G(u, u', m)/R^3, as lines, and the numerical one
of the pipeline as points.

RUN     python test/thin_wall_test/plot_thin_wall_test_vgeneral_phi_v2.py
READS   results/thin_wall_test_vgeneral_phi_v2.npz
WRITES  plot_thin_wall_test_vgeneral_phi_v2_FV_TV.png
"""
import os
import sys

import numpy as np

PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PIPELINE_FOLDER, 'plot_computation'))
from plot_common_vgeneral_phi_v2 import POINT_SIZE, legend_outside, save
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import RESULTS_FOLDER, load_result
from thin_wall_test_vgeneral_phi_v2 import R_wall, analytical_G_n


def main():
    test = load_result(RESULTS_FOLDER, 'thin_wall_test', 'vgeneral_phi_v2')
    r, s2_values = test['r'], test['s2']
    r_line = np.linspace(r[0], r[-1], 2001)

    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    for s2, color in zip(s2_values, ('C3', 'C2')):
        ax.plot(r_line, analytical_G_n(r_line, R_wall, s2), color=color,
                label=rf"analytic $G(u,u',m)/R^3$, $s^2={s2:g}$")
    for s2, G_n, color in zip(s2_values, test['G_n'], ('C0', 'C1')):
        ax.plot(r, G_n, 'o', color=color, ms=POINT_SIZE, mew=0,
                label=rf"numerical $G_n(r,r')$, $s^2={s2:g}$")
    ax.set_xlim(r[0], r[-1])
    ax.set_xlabel(r'$r$')
    ax.set_ylabel(r"$G_n(r, r')$ at $r' = R$")
    ax.grid(True)
    ax.set_title(rf"Radial off-coincident Green's function at $n={test['n']}$, "
                 rf"$s^2={s2_values[0]:g}$ and $s^2={s2_values[1]:g}$, $r'=R={R_wall:g}$")
    legend_outside(ax, 'below', ncol=2, below=-0.22)
    save(fig, test, 'plot_thin_wall_test', 'thin_wall_test')


if __name__ == '__main__':
    main()
