"""G_partial_traces_vgeneral_phi_v2.py -- stage 1: the partial traces of the Green's function on
the bounce, of its part of Born order >= 3 in U_int,
    G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2),
for the partial waves n = 0, ..., n_max at the nodes s2_min, ..., s2_max of one s2 grid.

The s2 grid, on which two steps multiply s2 by 1.5, is
    s2_k = s2_min 1.5^(k/2),    s2_min = (1/10) min(m^2, 1/r_w^2),    m^2 = min_i m_i^2.
s2_min lies far below every eigenvalue that is left after the subtraction of the poles: below it the
partial traces are almost constant (s2_integral).  The first cutoffs, rounded up, are
    s2_max = 20 max |[U_int]_ij|,    n_max = r_w sqrt(s2_max + m^2).
The tails above the cutoffs hold where the Born series converges fast: every further order is
smaller by about U_int/q^2, with q^2 = (n+1)^2/r^2 + m_i^2 + s2.  At s2_max this is at most 1/20;
at n_max the term (n+1)^2/r^2 is as large as s2_max + m^2 at the bubble wall.
The factor 20 is a choice and only the start: as long as the error of a cutoff in ln D
(cutoff_errors) is above its limit (error_max), s2_max is raised by the factor 1.5, n_max by 1.25.

READS   bounce_data_<tag>.npz
WRITES  G_partial_traces_<tag>.npz: s2, n_max, s2_max, and the two partial traces
        G_partial_trace_n_geq3 and, for the figures, G_partial_trace_n_minus_fv, [n, node of s2]
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import zeta

from dangerous_mode_eigenvalues_vgeneral_phi_v2 import assert_one_negative_mode
from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import (load_background, parse_options, save_result,
                                              standard_parser)
from s2_integral_and_tails_vgeneral_phi_v2 import (A3_coefficient, error_max, high_n_tail,
                                                   high_s2_tail, s2_integral)


def cutoff_errors(s2, G_partial_trace_n_geq3, background):
    """The errors that the two cutoffs leave in ln D, and the limit of both (error_max):
    error_s2   the change of sum_{n>=2} [I_n(s2_max) + T_n(s2_max)] over the last four steps, in
               which s2_max grows by the factor 2.25: usually larger than the change that is
               left up to infinity;
    error_n    the change of the high-n tail Zcal when the coefficient a of its fit is replaced
               by the analytical coefficient A3."""
    n = np.arange(2, len(G_partial_trace_n_geq3))
    G = G_partial_trace_n_geq3[2:]
    # I_n + T_n of every partial wave, with the fifth node from the end and the last one as s2_max
    I_n_inf_lower, I_n_inf = [high_s2_tail(n, s2[k], G[:, k], background)
                              - s2_integral(s2[:k + 1], G[:, :k + 1])
                              for k in (len(s2) - 5, len(s2) - 1)]
    fit_a = high_n_tail(n, I_n_inf)[0]
    return (abs(np.sum(I_n_inf - I_n_inf_lower)),
            abs(fit_a - A3_coefficient(background)) * zeta(3, n[-1] + 2.0),
            error_max(np.sum(I_n_inf)))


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

    # ---- the first cutoffs; the number of steps of the s2 grid is even, for Simpson's rule
    s2_min = 0.1 * min(m_min2, 1.0 / r_w**2)
    s2_max = 20.0 * np.abs(U_int_matrix).max()
    n_max = int(np.ceil(r_w * np.sqrt(s2_max + m_min2)))
    n_steps = 2 * int(np.ceil(np.log(s2_max / s2_min) / np.log(1.5)))
    # the two partial traces, [partial trace, n, node of s2]; nan: not computed yet
    table = np.full((2, n_max + 1, n_steps + 1), np.nan)

    with ProcessPoolExecutor(args.jobs) as processes:
        while True:
            # ---- the missing entries of the table, args.jobs nodes of the s2 grid at the same time
            s2 = s2_min * 1.5**(np.arange(n_steps + 1) / 2.0)
            print(f'n = 0..{n_max}, s2 = {s2[0]:.4g}..{s2[-1]:.4g}', flush=True)
            missing = np.isnan(table[0])
            nodes = np.flatnonzero(missing.any(axis=0))
            waves = [np.flatnonzero(missing[:, k]) for k in nodes]
            results = processes.map(engine.G_partial_traces, waves, s2[nodes])
            for k, n, partial_traces in zip(nodes, waves, results):
                table[:, n, k] = partial_traces
                print(f'  s2 = {s2[k]:9.4g}   n = {n[0]}..{n[-1]}', flush=True)

            # ---- an error above the limit raises its cutoff: s2_max by the factor 1.5, that is two
            #      nodes, n_max by the factor 1.25
            error_s2, error_n, limit = cutoff_errors(s2, table[0], background)
            print(f'  error_s2 = {error_s2:.1e}, error_n = {error_n:.1e} (both must be below '
                  f'{limit:.2g})', flush=True)
            if error_s2 <= limit and error_n <= limit:
                break
            more_steps = 0 if error_s2 <= limit else 2
            more_waves = 0 if error_n <= limit else int(np.ceil(0.25 * n_max))
            n_steps, n_max = n_steps + more_steps, n_max + more_waves
            table = np.pad(table, ((0, 0), (0, more_waves), (0, more_steps)),
                           constant_values=np.nan)

    save_result(args.data_dir, 'G_partial_traces', args.tag, s2=s2, n_max=n_max, s2_max=s2[-1],
                G_partial_trace_n_geq3=table[0], G_partial_trace_n_minus_fv=table[1])


if __name__ == '__main__':
    main()
