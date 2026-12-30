"""s2_integral_and_tails_vgeneral_phi_v2.py -- the s2 integrals of the partial traces
G_partial_trace_n_geq3 = Gbar^(k>=3)_n(s2), and the two analytical tails:
    I_n(s2_max) = -Int_0^{s2_max} ds2 Gbar^(k>=3)_n(s2)        (-s2_integral),
    T_n(s2_max) = -Int_{s2_max}^inf ds2 Gbar^(k>=3)_n(s2)      (high_s2_tail),
    I_n(inf)    = I_n(s2_max) + T_n(s2_max),
    Zcal        = sum_{n > n_max} I_n(inf)                     (high_n_tail).
"""
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.special import zeta


def error_max(sum_over_n=0.0):
    """The largest error that each of the two cutoffs may leave in ln D: 0.01.  The numerical errors
    grow with sum_over_n, the sum of I_n over the partial waves.  Where 3e-6 of it is larger than
    0.01, this is the limit."""
    return max(0.01, 3e-6 * abs(sum_over_n))


def s2_integral(s2, G_partial_trace_n):
    """Int ds2 G_partial_trace_n(s2) from 0 to the highest node, G_partial_trace_n[..., node of s2].
    Between the nodes: Simpson's rule in ln s2, in which the two steps of a parabola are equal,
    Int ds2 G = Int d(ln s2) s2 G.  Below the lowest node s2_0, where G is almost constant: the
    straight line through the two lowest nodes, s2_0 (G_0 - slope s2_0/2)."""
    G = G_partial_trace_n
    slope = (G[..., 1] - G[..., 0]) / (s2[1] - s2[0])
    below_lowest_node = s2[0] * (G[..., 0] - 0.5 * slope * s2[0])
    return below_lowest_node + simpson(s2 * G, x=np.log(s2), axis=-1)


def check_s2_integrals(s2, integrand, integrals, omega2_n0):
    """Two guards of the s2 integrals, integrals [n] of integrand [n, node of s2]:
    POLE-SUBTRACTION  are the poles at s2 = -omega2_n0 of n = 0, 1 taken out completely?  Then
                      the integral stays the same without the two nodes next to the pole;
    S2-GRID           do the nodes lie close enough together?  Then the sum of the integrals stays
                      the same with a cubic spline in place of the parabolas of Simpson's rule."""
    for n in (0, 1):
        # the nodes k - 1 and k beside the pole (the two lowest nodes for a pole below them)
        k = max(np.searchsorted(s2, -omega2_n0[n]), 1)
        change = abs(s2_integral(np.delete(s2, [k - 1, k]), np.delete(integrand[n], [k - 1, k]))
                     - integrals[n])
        # even with the right pole, the two missing nodes change Delta_n by a small part of itself
        limit = max(0.005, 0.001 * abs(integrals[n]))                   # Delta_n = -integrals[n]
        print(f'  n = {n} without the two nodes at the pole: Delta_{n} changes by {change:.1e} '
              f'(at most {limit:.2g})')
        if not change <= limit:
            raise SystemExit(
                f'[ABORT POLE-SUBTRACTION] The run stopped because: Delta_{n} changes by more than '
                f'{limit:.2g}, so omega2_{n}0 = {omega2_n0[n]:.8g} is not the pole of the partial '
                f'trace.')
    # with x = ln s2 and y = s2 G, G the sum over all partial waves: Int ds2 G = Int dx y
    x, y = np.log(s2), s2 * integrand.sum(axis=0)
    change = abs(CubicSpline(x, y).integrate(x[0], x[-1]) - simpson(y, x=x))
    limit = error_max(integrals.sum())
    print(f'  all n with a cubic spline: the sum of the s2 integrals changes by {change:.1e}')
    if not change <= limit:
        raise SystemExit(f'[ABORT S2-GRID] The run stopped because: the sum changes by more than '
                         f'{limit:.2g}, so the nodes of the s2 grid lie too far apart for this '
                         f'bounce.')


def one_over_q_max(n, s2_max, background):
    """1/q_max(r) of the partial waves n (an array), [n, radius], with
    q_max(r) = sqrt((n+1)^2/r^2 + m^2 + s2_max),  m^2 = min_i m_i^2."""
    R = background['R']
    return R / np.sqrt((n[:, None] + 1)**2 + (background['m_min2'] + s2_max) * R**2)


def high_s2_tail(n, s2_max, G_partial_trace_n_geq3_s2_max, background):
    """T_n(s2_max) of the partial waves n (an array).  Above s2_max the partial trace is replaced
    by its term of Dyson order k = 3, times the constant A_n that makes the two equal at s2_max:
        T_n = -A_n Int_{s2_max}^inf ds2 Gbar^(k=3)_n(s2)
            = A_n (n+1)^2/16 Int dr tr[U_int^3] q_max^-5,
        A_n = Gbar^(k>=3)_n(s2_max) / Gbar^(k=3)_n(s2_max),
        Gbar^(k=3)_n(s2_max) = -(5/32) (n+1)^2 Int dr tr[U_int^3] q_max^-7.
    A_n goes to 1 for s2_max -> inf.  It is set to 1 where Gbar^(k=3)_n(s2_max) is almost 0,
    because tr[U_int^3] changes its sign along r: at most 5 % of the integral over |tr[U_int^3]| are
    left."""
    R, U_int3_trace = background['R'], background['U_int3_trace']     # r and tr[U_int(r)^3]
    one_over_q = one_over_q_max(n, s2_max, background)                # 1/q_max(r)
    integral_q5 = simpson(U_int3_trace * one_over_q**5, x=R)          # Int dr tr[U_int^3] q_max^-5
    integral_q7 = simpson(U_int3_trace * one_over_q**7, x=R)          # Int dr tr[U_int^3] q_max^-7
    G_partial_trace_n_k3_s2_max = -5.0 / 32.0 * (n + 1)**2 * integral_q7
    almost_0 = np.abs(integral_q7) <= 0.05 * simpson(np.abs(U_int3_trace) * one_over_q**7, x=R)
    A_n = np.where(almost_0, 1.0, G_partial_trace_n_geq3_s2_max / G_partial_trace_n_k3_s2_max)
    return A_n * (n + 1)**2 / 16.0 * integral_q5


def A3_coefficient(background):
    """A3 = (1/16) Int dr r^5 tr[U_int^3], the analytical coefficient of the large n limit
    I_n(inf) -> A3/(n+1)^3."""
    R = background['R']
    return simpson(R**5 * background['U_int3_trace'], x=R) / 16.0


def high_n_tail(n, I_n_inf):
    """Zcal, the sum of I_n(inf) over the partial waves above n_max = n[-1].  The fit function
        I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7
    is fitted to I_n_inf in the fit window n_max/2 <= n <= n_max; its sum over n > n_max is
        Zcal = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2)
    with the Hurwitz zeta function.  Returns (a, b, c, Zcal)."""
    n_max = n[-1]
    nu = n[n >= n_max / 2] + 1.0           # n + 1 of the partial waves in the fit window
    # (n+1)^3 I_n(inf) = a + b x + c x^2 is a parabola in x = 1/(n+1)^2
    c, b, a = np.polyfit(1.0 / nu**2, nu**3 * I_n_inf[n >= n_max / 2], 2)
    Zcal = a * zeta(3, n_max + 2.0) + b * zeta(5, n_max + 2.0) + c * zeta(7, n_max + 2.0)
    return a, b, c, Zcal
