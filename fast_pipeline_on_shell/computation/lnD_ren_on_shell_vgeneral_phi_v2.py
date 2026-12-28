"""lnD_ren_on_shell_vgeneral_phi_v2.py -- stage 2: the logarithm of the renormalized fluctuation
determinant of the bounce, without its zero modes (on-shell scheme),
    lnD_ren_on_shell = Sigma_dang + sum_{n=2}^{n_max} [I_n(s2_max) + T_n(s2_max)] + Zcal
                       - A2_on_shell/2,
and the decay rate per unit volume,
    gamma = (S_E/(2 pi))^2 exp(-S_E - lnD_ren_on_shell/2).
    Sigma_dang     the dangerous partial waves n = 0, 1.  Their partial traces have the poles of
                   the negative mode, at s2 = -omega2_00, and of the four zero modes, at
                   s2 = -omega2_10.  The poles are subtracted before the s2 integral,
                       Delta_n = -Int_0^{s2_max} ds2 [Gbar^(k>=3)_n(s2) - (n+1)^2/(omega2_n0 + s2)],
                   and integrated in analytical form,
                       Sigma_dang = Delta_0 + Delta_1 - ln(omega2_00 + s2_max)
                                    - 4 ln(omega2_10 + s2_max) + ln|omega2_00|,
                   without the term 4 ln|omega2_10| of the zero modes.  Above s2_max the two
                   partial traces have decayed: nothing is added for them
    I_n, T_n       n >= 2: the s2 integral up to s2_max and the high-s2 tail above it
    Zcal           the high-n tail, the partial waves above n_max
    -A2_on_shell/2 the fish addback, the term of Born order 2 in U_int.  The term of Born order 1,
                   the tadpole, is cancelled completely by its on-shell counterterm (minus
                   the loop at zero momentum), because this loop does not depend on the external
                   momentum
Units: hbar = c = 1, powers of the mass unit of the couplings.

READS   bounce_data_<tag>.npz, G_partial_traces_<tag>.npz
WRITES  lnD_ren_on_shell_<tag>.npz: lnD_ren_on_shell with every one of its terms, ln_gamma, the two
        cutoffs, and for the figures the fit behind Zcal: n, I_n_inf = I_n(inf), fit_a, fit_b,
        fit_c, A3
"""
import numpy as np

from addback_fish_on_shell_vgeneral_phi_v2 import fish_A2_on_shell
from pipeline_helpers_vgeneral_phi_v2 import (load_background, load_result, parse_options,
                                              save_result, standard_parser)
from s2_integral_and_tails_vgeneral_phi_v2 import (A3_coefficient, check_s2_integrals, high_n_tail,
                                                   high_s2_tail, s2_integral)


def main():
    args = parse_options(standard_parser('stage 2: lnD_ren_on_shell and the decay rate'))
    background = load_background(args.data_dir, args.tag)
    traces = load_result(args.data_dir, 'G_partial_traces', args.tag)
    s2, s2_max, n_max = traces['s2'], traces['s2_max'], traces['n_max']
    G_partial_trace_n_geq3 = traces['G_partial_trace_n_geq3']                    # [n, node of s2]
    omega2_00, omega2_10 = background['omega2_0r'][0], background['omega2_1r'][0]

    # ---- the s2 integrals up to s2_max: Delta_0 and Delta_1, without the poles, and I_n
    integrand = G_partial_trace_n_geq3.copy()
    integrand[0] -= 1.0 / (omega2_00 + s2)
    integrand[1] -= 4.0 / (omega2_10 + s2)
    integrals = s2_integral(s2, integrand)                                       # one for every n
    check_s2_integrals(s2, integrand, integrals, (omega2_00, omega2_10))
    Delta_0, Delta_1, I_n_s2_max = -integrals[0], -integrals[1], -integrals[2:]
    Sigma_dang = (Delta_0 + Delta_1 - np.log(omega2_00 + s2_max) - 4.0 * np.log(omega2_10 + s2_max)
                  + np.log(abs(omega2_00)))

    # ---- the high-s2 tail and the high-n tail
    n = np.arange(2, n_max + 1)
    T_n_s2_max = high_s2_tail(n, s2_max, G_partial_trace_n_geq3[2:, -1], background)
    I_n_inf = I_n_s2_max + T_n_s2_max
    fit_a, fit_b, fit_c, Zcal = high_n_tail(n, I_n_inf)
    A3 = A3_coefficient(background)

    # ---- the addback of Born order 2 in U_int
    A2_on_shell = fish_A2_on_shell(background)

    lnD_ren_on_shell = Sigma_dang + I_n_s2_max.sum() + T_n_s2_max.sum() + Zcal - A2_on_shell / 2.0
    S_E = background['S_E']
    ln_gamma = 2.0 * np.log(S_E / (2.0 * np.pi)) - S_E - lnD_ren_on_shell / 2.0

    print(f'Sigma_dang        {Sigma_dang:16.6f}    n = 0, 1:  Delta_0 = {Delta_0:.6f}, '
          f'Delta_1 = {Delta_1:.6f}\n'
          f'sum I_n(s2_max)   {I_n_s2_max.sum():16.6f}    n = 2..{n_max}, s2_max = {s2_max:.10g}\n'
          f'sum T_n(s2_max)   {T_n_s2_max.sum():16.6f}\n'
          f'Zcal              {Zcal:16.6f}    a = {fit_a:.6g} (A3 = {A3:.6g})\n'
          f'-A2_on_shell/2    {-A2_on_shell / 2.0:16.6f}\n'
          f'lnD_ren_on_shell  {lnD_ren_on_shell:16.6f}\n'
          f'S_E               {S_E:16.6f}\n'
          f'ln gamma          {ln_gamma:16.6f}    gamma = 10^({ln_gamma / np.log(10.0):.4f})')
    save_result(args.data_dir, 'lnD_ren_on_shell', args.tag, lnD_ren_on_shell=lnD_ren_on_shell,
                ln_gamma=ln_gamma, Sigma_dang=Sigma_dang, Delta_0=Delta_0, Delta_1=Delta_1,
                omega2_00=omega2_00, omega2_10=omega2_10, n=n, I_n_s2_max=I_n_s2_max,
                T_n_s2_max=T_n_s2_max, I_n_inf=I_n_inf, Zcal=Zcal, fit_a=fit_a, fit_b=fit_b,
                fit_c=fit_c, A3=A3, A2_on_shell=A2_on_shell, n_max=n_max, s2_max=s2_max)


if __name__ == '__main__':
    main()
