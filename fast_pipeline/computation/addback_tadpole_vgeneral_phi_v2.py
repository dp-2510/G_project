"""addback_tadpole_vgeneral_phi_v2.py -- the tadpole addback, the term of ln D of Born order 1 in
U_int, renormalized in the MSbar scheme at the renormalization scale mu:
    A1_fin = (1/8) sum_i m_i^2 [ln(m_i^2/mu^2) - 1] Int_0^inf dr r^3 [U_int(r)]_ii.
"""
import numpy as np
from scipy.integrate import simpson
from scipy.special import kve                       # kve(nu, z) = e^z K_nu(z)

from potential_vgeneral_phi_v2 import Potential


def tadpole_A1_fin(background):
    """The tadpole addback A1_fin.  Its radial integral goes up to r_max with Simpson's rule.
    Beyond r_max, in the radial tail of the tadpole, the bounce decays as
        phi^b_j(r) = phi^b_j(r_max) (r_max/r) K_1(m_j r)/K_1(m_j r_max),
        x_j = Int_{r_max}^inf dr r^3 phi^b_j(r)
            = phi^b_j(r_max) r_max^3 K_2(m_j r_max)/(m_j K_1(m_j r_max)),
    and only the terms of [U_int]_ii linear in phi^b count: the tail is the linear term of
    [H'(x)]_ii.  H' is a polynomial of degree 2, so this term is [H'(x) - H'(-x)]_ii/2."""
    R, r_max, L_matrix = background['R'], background['R'][-1], background['L_matrix']
    m2, m_i, mu = background['m2'], np.sqrt(background['m2']), background['mu']
    U_int_ii = np.einsum('rii->ri', background['U_int_matrix'])        # [radius, i]
    up_to_r_max = simpson(R[:, None]**3 * U_int_ii, x=R, axis=0)

    x = background['phi_b'][-1] * r_max**3 * kve(2, m_i * r_max) / (m_i * kve(1, m_i * r_max))
    potential = Potential(background['fields'], background['params'])
    phi_fv, phi = background['false_vac'], L_matrix @ x                # original field space frame
    linear_term = (potential.H_matrix(phi_fv + phi) - potential.H_matrix(phi_fv - phi)) / 2.0
    beyond_r_max = np.diag(L_matrix.T @ linear_term @ L_matrix)
    return np.sum(m2 * (np.log(m2 / mu**2) - 1.0) * (up_to_r_max + beyond_r_max)) / 8.0
