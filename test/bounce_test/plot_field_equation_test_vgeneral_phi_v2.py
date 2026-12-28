"""plot_field_equation_test_vgeneral_phi_v2.py -- the figure of the field equation test: rho_i, the
error of the bounce equation of motion, in percent of the largest term of the same equation against
r, for the CT-bounce with the default settings of CosmoTransitions and for the polished bounce.  One
panel for every field component, and one point for every radius; so that single points are visible,
only some of the radii are drawn, among them those with the largest violation.

RUN     python test/bounce_test/plot_field_equation_test_vgeneral_phi_v2.py
READS   bounce_data_<tag>.npz, field_equation_test_<tag>.npz
WRITES  plot_field_equation_test_vgeneral_phi_v2_<bounce>.png
"""
import os
import sys

import numpy as np

PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PIPELINE_FOLDER, 'plot_computation'))
from plot_common_vgeneral_phi_v2 import legend_outside, save
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import load_result, parse_options, standard_parser

DRAWN_RADII = 120                         # of each bounce; more points merge into a line


def main():
    args = parse_options(standard_parser('the figure of the field equation test'))
    bounce = load_result(args.data_dir, 'bounce_data', args.tag)
    test = load_result(args.data_dir, 'field_equation_test', args.tag)
    N = len(bounce['m2'])

    fig, axes = plt.subplots(N, 1, figsize=(8.4, 0.6 + 2.4 * N), sharex=True, squeeze=False)
    for name, color, r, violation in (
            ('CT-bounce, default settings', 'C3', test['r_ct'], test['violation_ct']),
            ('polished bounce', 'C0', test['r'], test['violation'])):
        k = np.union1d(np.searchsorted(r, np.linspace(r[0], r[-1], DRAWN_RADII)),
                       np.abs(violation).argmax(axis=0))
        for i, ax in enumerate(axes[:, 0]):
            ax.plot(r[k], violation[k, i], 'o', ms=2.8, mew=0, color=color, label=name)
    for i, ax in enumerate(axes[:, 0]):
        ax.set_ylabel(f'component {i + 1}, in %')
        ax.grid(True)
    ax.set_xlabel(r'$r$')
    legend_outside(ax, 'below', ncol=2, below=-0.26)
    fig.suptitle(r'$\rho_i$ in percent of the largest term of its own equation', y=0.95)
    save(fig, bounce, 'plot_field_equation_test', 'bounce_test')


if __name__ == '__main__':
    main()
