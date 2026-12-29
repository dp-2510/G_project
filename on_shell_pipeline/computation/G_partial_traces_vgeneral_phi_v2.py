"""G_partial_traces_vgeneral_phi_v2.py -- stage 1: the partial traces of the Green's function on
the bounce, of its part of Dyson order >= 3 in U_int,
    G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2),
for the partial waves n = 0, ..., n_max at the nodes s2_min, ..., s2_max of one s2 grid.

The s2 grid, on which two steps multiply s2 by at most 1.5, starts at
    s2_min = (1/10) min(m^2, 1/r_w^2),    m^2 = min_i m_i^2,
far below every eigenvalue that is left after the subtraction of the poles: below it the partial
traces are almost constant (s2_integral).  It ends at the cutoff s2_max.  The first cutoffs are
    s2_max = 20 max |[U_int]_ij|,    n_max = r_w sqrt(20 (max |[U_int]_ij| + m_max^2)),
with m_max^2 = max_i m_i^2.  The tails above the cutoffs come from series: the high-s2 tail from
one in U_int/q^2, with q^2 = (n+1)^2/r^2 + m^2 + s2, the high-n tail from one in
(U_int + m_i^2) r^2/(n+1)^2.  With the factor 20, which is a choice, the first is at most 1/20 at
s2_max, and the second at n_max at the bubble wall r = r_w.  s2_max is never smaller than this,
because the partial waves n = 0, 1 have no high-s2 tail.
The error of the tails in ln D must be below its limit (error_max).  So s2_max is raised to the
value at which the error of the high-s2 tails is equal to this limit, a formula that needs only the
bounce (high_s2_cutoff).  And as long as the error of the high-n tail (high_n_error) is above the
limit, n_max is raised by the factor 1.25.  Both cutoffs are rounded up to a whole number.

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
                                                   high_s2_tail, s2_integral)


def high_s2_cutoff(background):
    """The s2_max at which the error of the high-s2 tails in ln D is equal to its limit.  This limit
    is error_max(0.0), because the sum over n is not known yet.
    The error is estimated from what the tails with A_n = 1 leave out: the Dyson order k = 4, and
    the larger masses of the other fields (the tails contain the smallest mass m for all fields).
    These are its two terms, both as upper limits and summed over all partial waves:
        error_s2 = 1/48 Int dr r^3 {(tr[U_int^2])^2/4 + (m_max^2 - m^2) (tr[U_int^2])^(3/2)}
                   / (m^2 + s2_max)^2.
    The Dyson orders k >= 5 and the slope of U_int(r) are not in this estimate."""
    R, m2, m_min2 = background['R'], background['m2'], background['m_min2']
    U_int2_trace = np.sum(background['U_int_matrix']**2, axis=(1, 2))        # sum_ij [U_int]_ij^2
    integral = simpson(R**3 * (U_int2_trace**2 / 4.0
                               + (m2.max() - m_min2) * U_int2_trace**1.5), x=R)
    return np.sqrt(integral / (48.0 * error_max(0.0))) - m_min2


def high_n_error(s2, G_partial_trace_n_geq3, background):
    """The error that the cutoff n_max leaves in ln D, and its limit (error_max).  For the high-n
    tail Zcal:
        error_n(n_max) = |a - A3| zeta(3, n_max+2),
    with the coefficient a of its fit and the exact value A3 of a.  a = A3 can also be an accident.
    So the same is done for the cutoff 0.8 n_max.  The error falls like 1/n_max^8, so there it is
    about 6 times as large.  The larger one of error_n(n_max) and error_n(0.8 n_max)/6 counts."""
    n = np.arange(2, len(G_partial_trace_n_geq3))
    G, s2_max = G_partial_trace_n_geq3[2:], s2[-1]
    T_n = high_s2_tail(n, s2_max, G[:, -1], background)
    I_n_inf = T_n - s2_integral(s2, G)                                       # I_n(s2_max) + T_n

    def error(n_max):
        fit_a = high_n_tail(n[n <= n_max], I_n_inf[n <= n_max])[0]
        return np.abs(fit_a - A3_coefficient(background)) * zeta(3, n_max + 2.0)

    error_n = max(error(n[-1]), error(int(0.8 * n[-1])) / 6.0)
    return error_n, error_max(np.sum(I_n_inf))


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

    # ---- the first cutoffs; s2_max is raised to the value that its error needs
    U_int_max = np.abs(U_int_matrix).max()
    s2_max = rounded_up(max(20.0 * U_int_max, high_s2_cutoff(background)))
    n_max = int(np.ceil(r_w * np.sqrt(20.0 * (U_int_max + m2.max()))))
    # ---- the s2 grid; its number of steps is even, for Simpson's rule
    s2_min = 0.1 * min(m_min2, 1.0 / r_w**2)
    n_steps = 2 * int(np.ceil(np.log(s2_max / s2_min) / np.log(1.5)))
    s2 = np.geomspace(s2_min, s2_max, n_steps + 1)                  # equal steps in ln s2
    # the two partial traces, [partial trace, n, node of s2]; no partial wave is computed yet
    table = np.empty((2, 0, len(s2)))

    with ProcessPoolExecutor(args.jobs) as processes:
        while True:
            # ---- the missing partial waves, args.jobs nodes of the s2 grid at the same time
            n = np.arange(table.shape[1], n_max + 1)
            print(f'n = {n[0]}..{n_max}, s2 = {s2_min:.4g}..{s2_max:.10g}', flush=True)
            new_waves = np.empty((2, len(n), len(s2)))
            results = processes.map(engine.G_partial_traces, [n] * len(s2), s2)
            for k, partial_traces in enumerate(results):
                new_waves[:, :, k] = partial_traces
                print(f'  s2 = {s2[k]:9.4g}', flush=True)
            table = np.append(table, new_waves, axis=1)

            # ---- an error above the limit raises n_max by the factor 1.25
            error_n, limit = high_n_error(s2, table[0], background)
            print(f'  error_n = {error_n:.2e} (must be below {limit:.2g})', flush=True)
            if error_n <= limit:
                break
            n_max += int(np.ceil(0.25 * n_max))

    save_result(args.data_dir, 'G_partial_traces', args.tag, s2=s2, n_max=n_max, s2_max=s2_max,
                G_partial_trace_n_geq3=table[0], G_partial_trace_n_minus_fv=table[1])


if __name__ == '__main__':
    main()
