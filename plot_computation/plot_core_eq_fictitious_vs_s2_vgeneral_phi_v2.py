"""plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2.py -- the unrenormalized projected core equation
against the cutoff Lambda^2 of its s2 integral, with the partial waves n = 0..n_max:
    Jbar''(Lambda^2) - Jbar''(0) + 5 ln(m_f^2 + Lambda^2)
        = Int_0^{Lambda^2} ds2 [Gbar(s2) - Gbar^v(s2) - 1/(omega2_00 + s2)
                                - 4/(omega2_10 + s2) + 5/(m_f^2 + s2)] + 5 ln(m_f^2),
with five fictitious modes of the eigenvalue m_f^2 = min_i m_i^2.  Jbar''(s2) is the unrenormalized
ln D for the squared masses m_i^2 + s2, without the negative mode and the zero modes.  The curve
diverges when both cutoffs, Lambda^2 and n_max, grow: this is the UV divergence, which the
renormalization removes.

READS   bounce_data_<tag>.npz, G_partial_traces_<tag>.npz
WRITES  plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2_<bounce>.png
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import POINT_SIZE, legend_outside, save
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import (load_background, load_result, parse_options,
                                              standard_parser)
from s2_integral_and_tails_vgeneral_phi_v2 import s2_integral


def main():
    args = parse_options(standard_parser('the unrenormalized projected core equation against the '
                                         'cutoff Lambda^2'))
    background = load_background(args.data_dir, args.tag)
    traces = load_result(args.data_dir, 'G_partial_traces', args.tag)
    s2, m2_f = traces['s2'], background['m_min2']
    omega2_00, omega2_10 = background['omega2_0r'][0], background['omega2_1r'][0]
    integrand = (traces['G_partial_trace_n_minus_fv'].sum(axis=0) - 1.0 / (omega2_00 + s2)
                 - 4.0 / (omega2_10 + s2) + 5.0 / (m2_f + s2))
    # one point at every node Lambda^2 from the third on
    core_eq = [s2_integral(s2[:k + 1], integrand[:k + 1]) + 5.0 * np.log(m2_f)
               for k in range(2, len(s2))]

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(s2[2:], core_eq, '-', color='tab:blue', marker='o', ms=POINT_SIZE, mew=0,
            label=(r'$\int_0^{\Lambda^2} ds^2 \left( \overline{G}(s^2) - \overline{G}^{\,v}(s^2) '
                   r'- \frac{1}{\omega^2_{0,0}+s^2} - \frac{4}{\omega^2_{1,0}+s^2} '
                   r'+ \frac{5}{m_f^2+s^2} \right) + 5\,\ln(m_f^2)$'))
    ax.set_xscale('log')
    ax.grid(True, which='both')
    ax.set_xlabel(r'$\Lambda^2$')
    ax.set_ylabel(r"$\overline{J}''(\Lambda^2) - \overline{J}''(0) + 5\,\ln(m_f^2+\Lambda^2)$")
    ax.set_title(rf"Unrenormalized projected core equation with cutoffs: "
                 rf"$n_{{max}} = {traces['n_max']}$, $s^2_{{max}} = {traces['s2_max']:.10g}$")
    legend_outside(ax, 'below')
    save(fig, background, 'plot_core_eq_fictitious_vs_s2')


if __name__ == '__main__':
    main()
