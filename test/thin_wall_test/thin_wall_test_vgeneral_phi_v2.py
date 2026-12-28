"""thin_wall_test_vgeneral_phi_v2.py -- the thin-wall test: the numerical radial off-coincident
Green's function G_n(r, r', s2) of the pipeline against an analytical one, for one scalar field
with the potential
    U(Phi) = -(mu^2/2) Phi^2 + (g/3!) Phi^3 + (lambda/4!) Phi^4 = -Phi^2 + Phi^3/6 + Phi^4/2.
The analytical one uses the thin-wall approximation.  Without the friction term and the cubic term
of the potential the bounce is the kink
    phi^b(r) = v tanh[gamma (r - R)],
    v = sqrt(6 mu^2/lambda) = 1,   gamma = mu/sqrt(2) = 1,   R = 12 gamma/(g v) = 12,
with the bubble wall radius R.  With the centrifugal term n(n+2)/R^2 and the source
delta(r - r')/R^3 the Green's function is, for u > u',
    G_n(r, r', s2) = 1/(2 gamma m_s R^3) [(1 - u)/(1 + u)]^(m_s/2) [(1 + u')/(1 - u')]^(m_s/2)
                     [1 - 3 (1 - u) (1 + m_s + u)/((1 + m_s) (2 + m_s))]
                     [1 - 3 (1 - u') (1 - m_s + u')/((1 - m_s) (2 - m_s))],
    u = tanh[gamma (r - R)],   u' = tanh[gamma (r' - R)],
    m_s = 2 [1 + (n(n+2)/R^2 + s2)/(4 gamma^2)]^(1/2),
and for u < u' the same with u and u' exchanged.  The numerical one belongs to the polished bounce
and has none of these approximations.  Both are compared for a source at the wall, r' = R.

RUN     python test/thin_wall_test/thin_wall_test_vgeneral_phi_v2.py
READS   nothing: the test computes the bounce of its potential itself
WRITES  results/thin_wall_test_vgeneral_phi_v2.npz: the potential (fields, params, pair_name), n,
        s2, the radii r around the wall and the numerical G_n(r, r' = R, s2) at them, [s2, r]
"""
import os
import sys

import numpy as np

PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for folder in ('computation', 'add_on_greensfct'):
    sys.path.insert(0, os.path.join(PIPELINE_FOLDER, folder))
from bounce_polish_vgeneral_phi_v2 import polished_bounce
from bounce_vgeneral_phi_v2 import ct_bounce, read_potential
from greens_function_vgeneral_phi_v2 import GreensFunction
from greensfct_off_coincident_radial_v2 import build_G_n
from greensfct_toolbox_v2 import solve_waves
from pipeline_helpers_vgeneral_phi_v2 import RESULTS_FOLDER, save_result
from potential_vgeneral_phi_v2 import PrimedPotential, find_vacua

# the potential, the partial wave n and the values of s2
mu2, g, lam = 2.0, 1.0, 12.0
n, s2_values = 3, (0.5, 5.0)

# the thin-wall approximation
gamma = np.sqrt(mu2 / 2)
v = np.sqrt(6 * mu2 / lam)
R_wall = 12 * gamma / (g * v)


def analytical_G_n(r, r_prime, s2):
    """The analytical G_n(r, r', s2) of the thin-wall approximation."""
    u, u_prime = np.tanh(gamma * (r - R_wall)), np.tanh(gamma * (r_prime - R_wall))
    u, u_prime = np.maximum(u, u_prime), np.minimum(u, u_prime)       # exchanged where u < u'
    m_s = 2 * np.sqrt(1 + (n * (n + 2) / R_wall**2 + s2) / (4 * gamma**2))
    return (((1 - u) / (1 + u))**(m_s / 2) * ((1 + u_prime) / (1 - u_prime))**(m_s / 2)
            * (1 - 3 * (1 - u) * (1 + m_s + u) / ((1 + m_s) * (2 + m_s)))
            * (1 - 3 * (1 - u_prime) * (1 - m_s + u_prime) / ((1 - m_s) * (2 - m_s)))
            / (2 * gamma * m_s * R_wall**3))


def main():
    # the polished bounce of the potential U and its interaction Hessian
    potential = read_potential('x', f'x2={-mu2 / 2},x3={g / 6},x4={lam / 24}')
    _, vacua, _ = find_vacua(potential)            # the true vacuum first, the false vacuum last
    pot_prime = PrimedPotential(potential, vacua[-1])
    R, phi_b, _ = polished_bounce(*ct_bounce(pot_prime, vacua[0]), pot_prime)
    engine = GreensFunction(R, pot_prime.H_matrix(phi_b) - np.diag(pot_prime.m2), pot_prime.m2)

    # the radii around the wall, the middle one is r' = R; the grid also needs its two end points
    r = R_wall + np.linspace(-5, 5, 61) / gamma
    r_grid = np.concatenate([[engine.r_start], r, [engine.r_max]])
    source = 30
    G_n = []
    for s2 in s2_values:
        wave = solve_waves(engine, [n], s2, r_grid)[0]
        G_n.append(build_G_n(engine, wave, r_grid)[1:-1, 1 + source, 0, 0])
        ratio = G_n[-1] / analytical_G_n(r, R_wall, s2)
        print(f"thin-wall test at n = {n}, s2 = {s2:g}: numerical/analytical G_n = "
              f"{ratio[source]:.4f} at r = r' = R = {R_wall:g}")

    os.makedirs(RESULTS_FOLDER, exist_ok=True)
    save_result(RESULTS_FOLDER, 'thin_wall_test', 'vgeneral_phi_v2', fields=potential.fields,
                params=potential.params, pair_name='FV_TV', n=n, s2=s2_values, r=r, G_n=G_n)


if __name__ == '__main__':
    main()
