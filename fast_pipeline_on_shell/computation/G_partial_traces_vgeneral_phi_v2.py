"""G_partial_traces_vgeneral_phi_v2.py -- stage 1: the two cutoffs s2_max and n_max, and the partial
traces of the Green's function on the bounce, of its part of Dyson order >= 3 in U_int,
    G_partial_trace_n_geq3 = Gbar^(k>=3)_n(s2),    n = 0, ..., n_max,    s2 = s2_min, ..., s2_max.
What is left out above the two cutoffs is replaced by two tails: the high-s2 tail T_n(s2_max) of
every partial wave n >= 2, and the high-n tail Zcal.  Each of the two cutoffs may leave an error of
error_max() = 0.01 in ln D:
    s2_max    from a formula that needs only the bounce (s2_max_cutoff);
    n_max     the first value is
                  n_max = r_w sqrt(20 (max |[U_int]_ij| + m_max^2)),
              with the wall radius r_w and the largest squared mass m_max^2.  At this n, U_int and
              the masses are at most 1/20 of (n+1)^2/r^2 at the bubble wall; the 20 is a choice.
              Then n_max is raised by the factor 1.25 until the error is small enough
              (n_max_is_high_enough).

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


def s2_max_cutoff(background):
    """The cutoff s2_max, from the error that all high-s2 tails together leave in ln D,
        error_s2 = 1/48 1/(m^2 + s2_max)^2
                   Int dr r^3 {(tr[U_int^2])^2/4 + (m_max^2 - m^2) (tr[U_int^2])^(3/2)}.
    The two terms are upper limits of what the tails with A_n = 1 leave out, summed over all n: the
    Dyson order k = 4, and the masses of the other fields, because the tails contain only m^2, the
    smallest m_i^2.  error_s2 = 0.01 is solved for s2_max.
    s2_max is at least 20 max |[U_int]_ij|, because the partial waves n = 0, 1 have no tail."""
    R, U_int_matrix = background['R'], background['U_int_matrix']
    m_min2 = background['m_min2']                       # m^2, the smallest of the m_i^2
    m_max2 = background['m2'].max()                     # m_max^2, the largest of the m_i^2
    U_int2_trace = np.sum(U_int_matrix**2, axis=(1, 2))  # tr[U_int(r)^2] = sum_ij [U_int(r)]_ij^2
    integral = simpson(R**3 * (U_int2_trace**2 / 4.0     # the integral over r in error_s2
                               + (m_max2 - m_min2) * U_int2_trace**1.5), x=R)
    s2_max = max(np.sqrt(integral / (48.0 * error_max())) - m_min2,
                 20.0 * np.abs(U_int_matrix).max())
    return np.ceil(s2_max) if s2_max > 1.0 else s2_max  # rounded up, unless it is a number below 1


def n_max_is_high_enough(s2, G_partial_trace_n_geq3, background):
    """True if the error that the high-n tail Zcal leaves in ln D is small enough,
        error_n(n_max) = |a - A3| zeta(3, n_max+2) <= 0.01.
    The fit function of Zcal begins with a/(n+1)^3, the exact I_n(inf) with A3/(n+1)^3: this is the
    difference, summed over all n > n_max.  But a = A3 can also be an accident.  So the same is
    done with the smaller cutoff 0.8 n_max.  error_n falls like 1/n_max^8, so there it may be
    (1/0.8)^8 = 6 times larger."""
    n = np.arange(2, len(G_partial_trace_n_geq3))
    T_n = high_s2_tail(n, s2[-1], G_partial_trace_n_geq3[2:, -1], background)
    I_n_inf = T_n - s2_integral(s2, G_partial_trace_n_geq3[2:])      # I_n(inf) = I_n(s2_max) + T_n
    limit = error_max(I_n_inf.sum())                                 # the largest error allowed
    # the two cutoffs, each with the factor by which its error may be larger than the limit
    for n_max, factor in ((n[-1], 1.0), (int(0.8 * n[-1]), 6.0)):
        fit_a = high_n_tail(n[n <= n_max], I_n_inf[n <= n_max])[0]   # a of the fit function
        error_n = abs(fit_a - A3_coefficient(background)) * zeta(3, n_max + 2.0)
        print(f'  error_n({n_max}) = {error_n:.2e} (at most {factor * limit:.2g})', flush=True)
        if error_n > factor * limit:
            return False
    return True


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

    # ---- the cutoff s2_max and the first cutoff n_max
    s2_max = s2_max_cutoff(background)
    n_max = int(np.ceil(r_w * np.sqrt(20.0 * (np.abs(U_int_matrix).max() + m2.max()))))
    # ---- the s2 grid, with equal steps in ln s2; two steps multiply s2 by at most 1.5
    s2_min = 0.1 * min(m_min2, 1.0 / r_w**2)    # below it the partial traces are almost constant
    n_steps = 2 * int(np.ceil(np.log(s2_max / s2_min) / np.log(1.5)))       # even, for Simpson
    s2 = np.geomspace(s2_min, s2_max, n_steps + 1)

    # ---- the partial traces
    engine = GreensFunction(background['R'], U_int_matrix, m2)     # solves the h-ODE, takes traces
    traces = np.empty((2, 0, len(s2)))                  # [partial trace, n, node of s2]: no n yet
    with ProcessPoolExecutor(args.jobs) as processes:
        while True:
            # the partial waves that are still missing, args.jobs nodes of s2 at the same time
            new_n = np.arange(traces.shape[1], n_max + 1)
            print(f'n = {new_n[0]}..{n_max}, s2 = {s2_min:.4g}..{s2_max:.10g}', flush=True)
            new_traces = np.empty((2, len(new_n), len(s2)))         # as traces, only the new n
            results = processes.map(engine.G_partial_traces, [new_n] * len(s2), s2)
            for node, result in enumerate(results):  # result: the two partial traces at s2[node]
                new_traces[:, :, node] = result
                print(f'  s2 = {s2[node]:9.4g}', flush=True)
            traces = np.append(traces, new_traces, axis=1)
            if n_max_is_high_enough(s2, traces[0], background):
                break
            n_max += int(np.ceil(0.25 * n_max))

    save_result(args.data_dir, 'G_partial_traces', args.tag, s2=s2, n_max=n_max, s2_max=s2_max,
                G_partial_trace_n_geq3=traces[0], G_partial_trace_n_minus_fv=traces[1])


if __name__ == '__main__':
    main()
