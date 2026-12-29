"""G_partial_traces_vgeneral_phi_v2.py -- stage 1: the partial traces of the Green's function on
the bounce, of its part of Dyson order >= 3 in U_int,
    G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2),
for the partial waves n = 0, ..., n_max at the nodes s2_min, ..., s2_max of one s2 grid.

The s2 grid, on which two steps multiply s2 by about 1.5, starts at
    s2_min = (1/10) min(m^2, 1/r_w^2),    m^2 = min_i m_i^2,
far below every eigenvalue that is left after the subtraction of the poles: below it the partial
traces are almost constant (s2_integral).  The first cutoffs are
    s2_max = 20 max |[U_int]_ij|,    n_max = r_w sqrt(s2_max + m^2),
both rounded up to a whole number, s2_max after it has been raised to the next node of the grid.
The tails above the cutoffs hold where the Dyson series converges fast: every further order is
smaller by about U_int/q^2, with q^2 = (n+1)^2/r^2 + m_i^2 + s2.  At s2_max this is at most 1/20;
at n_max the term (n+1)^2/r^2 is as large as s2_max + m^2 at the bubble wall.
The factor 20 is a choice and only the start: as long as the error of a cutoff in ln D
(cutoff_errors) is above its limit (error_max), s2_max is raised by the factor 1.5, n_max by 1.25,
and rounded up again.

READS   bounce_data_<tag>.npz
WRITES  G_partial_traces_<tag>.npz: s2, n_max, s2_max, and the two partial traces
        G_partial_trace_n_geq3 and, for the figures, G_partial_trace_n_minus_fv, [n, node of s2]
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import simpson
from scipy.special import zeta

from dangerous_mode_eigenvalues_vgeneral_phi_v2 import assert_one_negative_mode
from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import (load_background, parse_options, save_result,
                                              standard_parser)
from s2_integral_and_tails_vgeneral_phi_v2 import (A3_coefficient, error_max, high_n_tail,
                                                   high_s2_tail, high_s2_tail_k3, one_over_q_max,
                                                   s2_integral)


def cutoff_errors(s2, G_partial_trace_n_geq3, background):
    """The errors that the two cutoffs leave in ln D, and the limit of both (error_max).
    For the high-s2 tails T_n = A_n T^(k=3)_n:
        error_s2 = sum_{n=2}^{n_max} |A_n - 1| |T^(k=3)_n| = sum_{n=2}^{n_max} |T_n - T^(k=3)_n|,
    because T_n keeps A_n constant above s2_max, while the exact ratio
    Gbar^(k>=3)_n(s2) / Gbar^(k=3)_n(s2) goes to 1.  Where A_n = 1 is set, this term is 0, although
    T_n leaves out the tail of the Dyson orders k >= 4.  Such a partial wave adds in its place
        (2/5) q_max^2(r_w) |Gbar^(k>=3)_n(s2_max) - Gbar^(k=3)_n(s2_max)|
    to error_s2, with (2/5) q_max^2 = Int_{s2_max}^inf ds2 (q_max/q)^7 and q_max at the bubble wall.
    This term needs to be investigated further: there may be a simpler condition.
    For the high-n tail Zcal:
        error_n = |a - A3| zeta(3, n_max+2),
    with the coefficient a of its fit and the exact value A3 of a."""
    n = np.arange(2, len(G_partial_trace_n_geq3))
    G, s2_max = G_partial_trace_n_geq3[2:], s2[-1]
    T_n = high_s2_tail(n, s2_max, G[:, -1], background)
    T_n_k3 = high_s2_tail_k3(n, s2_max, background)
    G_partial_trace_n_k3 = -5.0 / 32.0 * (n + 1)**2 * simpson(
        background['U_int3_trace'] * one_over_q_max(n, s2_max, background)**7, x=background['R'])
    q2_max_wall = (n + 1)**2 / background['r_w']**2 + background['m_min2'] + s2_max
    error_A_n_1 = 2.0 / 5.0 * q2_max_wall * np.abs(G[:, -1] - G_partial_trace_n_k3)
    # T_n = T^(k=3)_n: the partial waves in which A_n = 1 is set
    error_s2 = np.sum(np.where(T_n == T_n_k3, error_A_n_1, np.abs(T_n - T_n_k3)))
    I_n_inf = T_n - s2_integral(s2, G)                                       # I_n(s2_max) + T_n
    fit_a = high_n_tail(n, I_n_inf)[0]
    error_n = np.abs(fit_a - A3_coefficient(background)) * zeta(3, n[-1] + 2.0)
    return error_s2, error_n, error_max(np.sum(I_n_inf))


def rounded_up(s2_max):
    """s2_max rounded up to a whole number.  A value below 1 (the masses are small numbers in the
    chosen unit) stays as it is: the next whole number, 1, could be far too large."""
    return np.ceil(s2_max) if s2_max > 1.0 else s2_max


def main():
    parser = standard_parser('stage 1: the partial traces of the Green\'s function and the '
                             'two cutoffs n_max, s2_max')
    parser.add_argument('--jobs', type=int, default=2,
                        help='number of processes; each computes one s2 node at a time '
                             '(default: 2)')
    args = parse_options(parser)
    background = load_background(args.data_dir, args.tag)
    assert_one_negative_mode(background)
    m2, m_min2, U_int_matrix = background['m2'], background['m_min2'], background['U_int_matrix']
    r_w = background['r_w']
    engine = GreensFunction(background['R'], U_int_matrix, m2)

    # ---- the first cutoffs and the s2 grid; its number of steps is even, for Simpson's rule
    s2_min = 0.1 * min(m_min2, 1.0 / r_w**2)
    s2_max = 20.0 * np.abs(U_int_matrix).max()
    n_max = int(np.ceil(r_w * np.sqrt(s2_max + m_min2)))
    n_steps = 2 * int(np.ceil(np.log(s2_max / s2_min) / np.log(1.5)))
    s2_max = rounded_up(s2_min * 1.5**(n_steps / 2))
    s2 = np.geomspace(s2_min, s2_max, n_steps + 1)                  # equal steps in ln s2
    # the two partial traces, [partial trace, n, node of s2]; nan: not computed yet
    table = np.full((2, n_max + 1, len(s2)), np.nan)

    with ProcessPoolExecutor(args.jobs) as processes:
        while True:
            # ---- the missing entries of the table, args.jobs nodes of the s2 grid at the same time
            print(f'n = 0..{n_max}, s2 = {s2_min:.4g}..{s2_max:.10g}', flush=True)
            missing = np.isnan(table[0])
            nodes = np.flatnonzero(missing.any(axis=0))
            waves = [np.flatnonzero(missing[:, k]) for k in nodes]
            results = processes.map(engine.G_partial_traces, waves, s2[nodes])
            for k, n, partial_traces in zip(nodes, waves, results):
                table[:, n, k] = partial_traces
                print(f'  s2 = {s2[k]:9.4g}   n = {n[0]}..{n[-1]}', flush=True)

            # ---- an error above the limit raises its cutoff
            error_s2, error_n, limit = cutoff_errors(s2, table[0], background)
            print(f'  error_s2 = {error_s2:.2e}, error_n = {error_n:.2e} (both must be below '
                  f'{limit:.2g})', flush=True)
            if error_s2 <= limit and error_n <= limit:
                break
            if error_s2 > limit:            # s2_max by the factor 1.5, that is two nodes more
                s2_max = rounded_up(1.5 * s2_max)
                s2 = np.append(s2, [np.sqrt(s2[-1] * s2_max), s2_max])
                table = np.pad(table, ((0, 0), (0, 0), (0, 2)), constant_values=np.nan)
            if error_n > limit:             # n_max by the factor 1.25
                more_waves = int(np.ceil(0.25 * n_max))
                n_max += more_waves
                table = np.pad(table, ((0, 0), (0, more_waves), (0, 0)), constant_values=np.nan)

    save_result(args.data_dir, 'G_partial_traces', args.tag, s2=s2, n_max=n_max, s2_max=s2_max,
                G_partial_trace_n_geq3=table[0], G_partial_trace_n_minus_fv=table[1])


if __name__ == '__main__':
    main()
