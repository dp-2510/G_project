"""plot_lnD_ren_on_shell_parts_vgeneral_phi_v2.py -- the six figures of
    lnD_ren_on_shell = Sigma_dang + sum_{n=2}^{n_max} [I_n(s2_max) + T_n(s2_max)] + Zcal
                       + ln D|_{k=2},    ln D|_{k=2} = -A2_on_shell/2:
its numerical part, its analytical part and the sum of both, each against the two cutoffs Lambda^2,
the upper limit of the s2 integrals, and n_c, the upper limit of the sums over the partial waves.
    numerical part    (blue) what is computed below the cutoffs,
                          -Int_0^{Lambda^2} ds2 sigma_dang - 5 ln(m_f^2) + ln|omega2_00|
                          + sum_{n=2}^{n_max} I_n(Lambda^2) + ln D|_{k=2}
    analytical part   what lies above the cutoffs: -Int_{s2_max}^{Lambda^2} ds2 sigma_dang (violet),
                      the high-s2 tail between s2_max and Lambda^2 (green), and the high-n tail Zcal
                      (orange), against n_c summed up to n_c with the fit function
    sum of both       (black), which runs onto lnD_ren_on_shell (red)
sigma_dang(s2) is the integrand of Sigma_dang: the partial traces of n = 0, 1 up to s2_max, with
five fictitious modes of the eigenvalue m_f^2 = min_i m_i^2 in place of the negative mode and the
four zero modes.

READS   bounce_data_<tag>.npz, G_partial_traces_<tag>.npz, lnD_ren_on_shell_<tag>.npz
WRITES  plot_lnD_ren_on_shell_{numerical,analytical,numerical_plus_analytical}_part_vs_{s2,n}_
        vgeneral_phi_v2_<bounce>.png
"""
import numpy as np
from scipy.integrate import simpson

from plot_common_vgeneral_phi_v2 import DOTTED_LINE_WIDTH, POINT_SIZE, save
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import (load_background, load_result, parse_options,
                                              standard_parser)
from s2_integral_and_tails_vgeneral_phi_v2 import one_over_q_max, s2_integral

BIG_POINT_SIZE = 8.0              # of a value that is reached at a cutoff

# the symbols of the labels
D_SUB = r'D_{\underset{\text{on-shell}}{\text{dim-reg}}}'
LN_D_PRIME = r'\ln\left(D^{\prime}_{\underset{\text{on-shell}}{\text{dim-reg}}}\right)'
ADDBACK = rf'\left.\ln\left({D_SUB}\right)\right|_{{k=2}}'
DANG_ABOVE = r'-\int_{s^2_{max}}^{\infty} ds^2\, \sigma_{dang}(s^2)'
NUMERICAL_PART_LABEL = (
    r'$-\int_0^{s^2_{max}} ds^2\, \sigma_{dang}(s^2) - 5\ln(m_f^2) + \ln(|\omega^2_{0,0}|)$' '\n'
    rf'$+ \sum_{{n=2}}^{{n_{{max}}}} I_n(s^2_{{max}}) + {ADDBACK}$')


# --------------------------------------------------------------------------- #
#  The curves, each as a pair (x, y)                                          #
# --------------------------------------------------------------------------- #
def curves_vs_s2(background, traces, result):
    """The curves against Lambda^2, up to 10^4 s2_max.  Zcal does not depend on it."""
    s2, s2_max, m2_f = traces['s2'], result['s2_max'], background['m_min2']
    omega2_00, omega2_10 = result['omega2_00'], result['omega2_10']
    # up to s2_max: the numerical part, at the nodes of the s2 grid from the third on
    integrand = traces['G_partial_trace_n_geq3'].copy()
    integrand[0] -= 1.0 / (omega2_00 + s2)
    integrand[1] -= 4.0 / (omega2_10 + s2)
    Lambda2 = s2[2:]
    numerical = ([-s2_integral(s2[:k + 1], integrand[:, :k + 1]).sum() for k in range(2, len(s2))]
                 - 5.0 * np.log(m2_f + Lambda2) + np.log(abs(omega2_00))
                 - result['A2_on_shell'] / 2.0)
    # above s2_max: the violet piece in analytical form, and the high-s2 tail between s2_max and
    # Lambda^2: T_n is proportional to Int dr tr[U_int^3] q_max^-5 (high_s2_tail)
    Lambda2_tail = np.geomspace(s2_max, 1e4 * s2_max, 70)
    dang = (np.log((omega2_00 + Lambda2_tail) / (omega2_00 + s2_max))
            + 4.0 * np.log((omega2_10 + Lambda2_tail) / (omega2_10 + s2_max))
            - 5.0 * np.log((m2_f + Lambda2_tail) / (m2_f + s2_max)))
    R, U_int3_trace = background['R'], background['U_int3_trace']
    integral_5 = np.array([
        simpson(U_int3_trace * one_over_q_max(result['n'], L2, background)**5, x=R)
        for L2 in Lambda2_tail])
    T = np.sum(result['T_n_s2_max'] * (1.0 - integral_5 / integral_5[0]), axis=1)
    total = np.append(numerical, numerical[-1] + (T + dang)[1:]) + result['Zcal']
    return dict(numerical=(Lambda2, numerical), dang=(Lambda2_tail, dang), T=(Lambda2_tail, T),
                total=(np.append(Lambda2, Lambda2_tail[1:]), total),
                cutoff=r'\Lambda^2', scale='log', window=(Lambda2[0] / 1.5, 1.5e4 * s2_max),
                cut=s2_max, cut_name='s^2_{max}', total_window=(s2_max / 10.0, 1e4 * s2_max),
                dang_label=DANG_ABOVE.replace(r'\infty', r'\Lambda^2'),
                numerical_style='o-', style='-', reached={}, m2_f=m2_f)


def curves_vs_n(background, result):
    """The curves against n_c, up to 5 n_max: points at the partial waves n_c = 0, 1, 2, ..."""
    n_max, s2_max, m2_f = result['n_max'], result['s2_max'], background['m_min2']
    omega2_00, omega2_10 = result['omega2_00'], result['omega2_10']
    # of the five fictitious modes the partial wave n = 0 has one and n = 1 has four
    numerical = -result['A2_on_shell'] / 2.0 + np.cumsum(
        [result['Delta_0'] - np.log(m2_f + s2_max) + np.log(abs(omega2_00)),
         result['Delta_1'] - 4.0 * np.log(m2_f + s2_max), *result['I_n_s2_max']])
    dang = np.cumsum([np.log((m2_f + s2_max) / (omega2_00 + s2_max)),
                      4.0 * np.log((m2_f + s2_max) / (omega2_10 + s2_max))])
    T = np.cumsum(result['T_n_s2_max'])
    n_tail = np.arange(n_max + 1, 5 * n_max + 1)
    Z = np.cumsum(result['fit_a'] / (n_tail + 1.0)**3 + result['fit_b'] / (n_tail + 1.0)**5
                  + result['fit_c'] / (n_tail + 1.0)**7)
    total = np.concatenate([numerical[:2] + dang, numerical[2:] + dang[1] + T,
                            numerical[-1] + dang[1] + T[-1] + Z])
    return dict(numerical=(np.arange(n_max + 1), numerical), dang=([0, 1], dang),
                T=(result['n'], T), Z=(n_tail, Z), total=(np.arange(5 * n_max + 1), total),
                cutoff=r'\mathrm{n}_\mathrm{c}', scale='linear', window=(-0.05 * n_max, 5 * n_max),
                cut=n_max, cut_name='n_{max}', total_window=(0.5 * n_max, 5 * n_max),
                dang_label=DANG_ABOVE, numerical_style='o', style='o',
                reached={'dang': 1, 'T': n_max}, m2_f=m2_f)


# --------------------------------------------------------------------------- #
#  The drawing of the three parts                                             #
# --------------------------------------------------------------------------- #
def draw_cutoff(ax, curves):
    """The cutoff (dotted) with its value."""
    ax.axvline(curves['cut'], color='0.35', ls=':', lw=DOTTED_LINE_WIDTH, zorder=3,
               label=rf'${curves["cut_name"]} = {curves["cut"]:g}$')


def draw_numerical(ax, curves, result):
    """The blue curve up to the cutoff, and its value there (big point)."""
    x, y = curves['numerical']
    ax.plot(x, y, curves['numerical_style'], ms=POINT_SIZE, mew=0, color='tab:blue', zorder=4,
            label=NUMERICAL_PART_LABEL)
    draw_cutoff(ax, curves)
    ax.plot(x[-1], y[-1], 'o', color='tab:blue', ms=BIG_POINT_SIZE, zorder=5,
            label=rf'blue curve at ${curves["cut_name"]}$: ${y[-1]:.6f}$')
    ax.set_xlim(*curves['window'])
    pad = min(8.0, 0.1 * np.ptp(y))
    ax.set_ylim(y.min() - pad, y.max() + pad)


def draw_analytical(ax, curves, result):
    """The three pieces, each followed by its complete value: a big point where the curve reaches
    it, or else a dotted line."""
    m2_f, s2_max = curves['m2_f'], result['s2_max']
    dang_complete = (5.0 * np.log(m2_f + s2_max) - np.log(result['omega2_00'] + s2_max)
                     - 4.0 * np.log(result['omega2_10'] + s2_max))
    T_complete, Zcal = result['T_n_s2_max'].sum(), result['Zcal']
    for piece, color, label, name, complete in (
            ('dang', 'tab:purple', rf'${curves["dang_label"]}$', DANG_ABOVE, dang_complete),
            ('T', 'tab:green', r'the high-$s^2$ tail', r'\sum_{n=2}^{n_{max}} T_n(s^2_{max})',
             T_complete),
            ('Z', 'tab:orange', r'$\mathcal{Z}$: the high-$n$ tail', r'\mathcal{Z}', Zcal)):
        if piece in curves:
            ax.plot(*curves[piece], curves['style'], ms=POINT_SIZE, mew=0, color=color, zorder=4,
                    label=label)
            label = rf'Complete value of: ${name} = {complete:+.4f}$'
        if piece in curves['reached']:
            ax.plot(curves['reached'][piece], complete, 'o', color=color, ms=BIG_POINT_SIZE,
                    zorder=5, label=label)
        else:
            ax.axhline(complete, color=color, ls=':', lw=DOTTED_LINE_WIDTH, zorder=2, label=label)
    draw_cutoff(ax, curves)
    ax.axhline(0.0, color='0.3')
    ax.set_xlim(*curves['window'])
    lowest = min(0.0, dang_complete, T_complete, Zcal)
    highest = max(0.0, dang_complete, T_complete, Zcal)
    ax.set_ylim(min(1.18 * lowest, -0.12 * highest), max(-0.12 * lowest, 1.5 * highest))


def draw_total(ax, curves, result):
    """The blue curve, and the sum of all parts (black), which runs onto lnD_ren_on_shell (red)."""
    lnD_ren_on_shell = result['lnD_ren_on_shell']
    inside = [lnD_ren_on_shell]                                # the y values inside the picture
    for part, style, color, zorder, label in (
            ('numerical', curves['numerical_style'], 'tab:blue', 4, NUMERICAL_PART_LABEL),
            ('total', curves['style'], 'black', 5,
             rf'Numerical part $+ \sum_{{n=2}}^{{n_{{max}}}} T_n(s^2_{{max}}) {DANG_ABOVE}'
             r' + \mathcal{Z}$')):
        x, y = curves[part]
        ax.plot(x, y, style, ms=POINT_SIZE, mew=0, color=color, zorder=zorder, label=label)
        inside = np.append(inside, y[x >= curves['total_window'][0]])
    draw_cutoff(ax, curves)
    ax.axhline(lnD_ren_on_shell, color='tab:red', ls='--', zorder=3,
               label=rf'${LN_D_PRIME} = {lnD_ren_on_shell:.6f}$')
    ax.set_xlim(*curves['total_window'])
    ax.set_ylim(inside.min() - 0.15 * np.ptp(inside), inside.max() + 0.08 * np.ptp(inside))


def main():
    args = parse_options(standard_parser('the numerical part, the analytical part and the sum of '
                                         'both of lnD_ren_on_shell against the cutoffs Lambda^2 '
                                         'and n_c'))
    background = load_background(args.data_dir, args.tag)
    traces = load_result(args.data_dir, 'G_partial_traces', args.tag)
    result = load_result(args.data_dir, 'lnD_ren_on_shell', args.tag)
    for cutoff, curves in (('s2', curves_vs_s2(background, traces, result)),
                           ('n', curves_vs_n(background, result))):
        for draw, part, title, contribution, legend_columns in (
                (draw_numerical, 'numerical', 'Numerical part', 'Numerical', 1),
                (draw_analytical, 'analytical', 'Analytical part', 'Analytical', 1),
                (draw_total, 'numerical_plus_analytical', 'Numerical + analytical part', 'Total',
                 2)):
            fig, ax = plt.subplots(figsize=(7.4, 3.8))
            ax.set_xscale(curves['scale'])
            draw(ax, curves, result)
            ax.grid(True, which='both')
            ax.set_title(f'{title} vs. cutoff ${curves["cutoff"]}$')
            ax.set_xlabel(f'${curves["cutoff"]}$')
            ax.set_ylabel(rf'{contribution} contribution to ${LN_D_PRIME}$')
            ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.0), borderaxespad=3.3,
                      ncol=legend_columns, handlelength=1.8, columnspacing=1.2)
            save(fig, background, f'plot_lnD_ren_on_shell_{part}_part_vs_{cutoff}')


if __name__ == '__main__':
    main()
