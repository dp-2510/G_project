"""addback_fish_on_shell_vgeneral_phi_v2.py -- the fish addback -A2_on_shell/2, the term of ln D of
Born order 2 in U_int, renormalized in the on-shell scheme:
    A2_on_shell            = 1/(8 pi^2) Int_0^inf dq q^3
                             sum_ij [Utilde(q)]_ij^2 Pi_on_shell_fv_ij(q^2),
    [Utilde(q)]_ij         = 4 pi^2 Int_0^inf dr r^3 J_1(q r)/(q r) [U_int(r)]_ij,
    Pi_on_shell_fv_ij(q^2) = -1/(16 pi^2) Int_0^1 dxi ln[Delta_ij(q^2)/Delta_ij(0)],
    Delta_ij(q^2)          = xi (1 - xi) q^2 + (1 - xi) m_i^2 + xi m_j^2.
Utilde is the Fourier transform of the interaction Hessian, Pi_on_shell_fv the loop of two free
Green's functions plus its on-shell counterterm (minus the loop at q = 0), and xi the Feynman
parameter.
"""
import numpy as np
from scipy.integrate import quad_vec, simpson
from scipy.special import j1                        # the Bessel function J_1


def Utilde(background):
    """The momenta q and [Utilde(q)]_ij, [q, i, j].  U_int(r) does not change over lengths much
    shorter than 1/M, M^2 = max(m_i^2, |[U_int]_ij|): Utilde(q) falls exponentially above q = M,
    and q ends at 10 M."""
    R, U_int_matrix = background['R'], background['U_int_matrix']
    q_max = 10.0 * np.sqrt(max(background['m2'].max(), np.abs(U_int_matrix).max()))
    # J_1(q r) oscillates in q, with the period 2 pi/r_max or longer: 48 nodes per period
    q = np.linspace(0.0, q_max, 48 * int(np.ceil(q_max * R[-1] / (2.0 * np.pi))) + 1)
    r3_U_int_matrix = R[:, None, None]**3 * U_int_matrix
    Utilde_matrix = np.empty((len(q),) + U_int_matrix.shape[1:])
    for k in range(len(q)):
        qr = np.maximum(q[k] * R, 1e-30)                       # not 0: J_1(x)/x -> 1/2 for x -> 0
        Utilde_matrix[k] = 4.0 * np.pi**2 * simpson(
            (j1(qr) / qr)[:, None, None] * r3_U_int_matrix, x=R, axis=0)
    return q, Utilde_matrix


def Pi_on_shell_fv(q, m2_i, m2_j):
    """Pi_on_shell_fv_ij(q^2) at the momenta q; quad_vec integrates over the Feynman parameter."""
    integral, _ = quad_vec(lambda xi: np.log1p(xi * (1.0 - xi) * q**2    # log1p(x) = ln(1 + x)
                                               / ((1.0 - xi) * m2_i + xi * m2_j)), 0.0, 1.0)
    return -integral / (16.0 * np.pi**2)


def fish_A2_on_shell(background):
    """A2_on_shell; the trapezoid rule integrates over q."""
    m2 = background['m2']
    N = len(m2)
    q, Utilde_matrix = Utilde(background)
    integrand = q**3 / (8.0 * np.pi**2) * sum(
        Utilde_matrix[:, i, j]**2 * Pi_on_shell_fv(q, m2[i], m2[j])
        for i in range(N) for j in range(N))
    return np.trapezoid(integrand, q)
