"""bounce_polish_vgeneral_phi_v2.py -- the polished bounce phi_b(r), the solution of the radial
equation of motion in the primed field space frame,
    d^2phi^b_i/dr^2 + (3/r) dphi^b_i/dr = dV'/dphi'_i,        i = 1, ..., N,
    dphi^b_i/dr (r = 0) = 0,
    dphi^b_i/dr (r_max) + beta_i phi^b_i(r_max) = 0,    beta_i = m_i K_2(m_i r_max)/K_1(m_i r_max).
The condition at r_max is the Robin boundary condition: far outside the bubble wall the bounce
decays like K_1(m_i r)/r.  scipy's solve_bvp solves the equation; the CT-bounce is its first guess.
"""
import numpy as np
from scipy.integrate import simpson, solve_bvp
from scipy.special import kve                       # kve(nu, z) = e^z K_nu(z)

POLISH_TOL = 1e-10                     # solve_bvp's relative tolerance
POLISH_MAX_NODES = 200000              # the largest number of radii solve_bvp may use
# r_max, the radial grid endpoint of the polished bounce, lies this many decay lengths 1/m_i of the
# lightest field beyond the bubble wall
DECAY_LENGTHS_PAST_WALL = 10.0


def wall_radius(R, phi_b):
    """The wall radius r_w: the radius at which |dphi_b/dr| is largest."""
    dphi_b = np.gradient(phi_b, R, axis=0)
    return R[np.argmax(np.sum(dphi_b**2, axis=1))]


def polished_bounce(R_ct, phi_ct, pot_prime):
    """The polished bounce from the CT-bounce phi_ct on the radii R_ct.  Returns its radial grid R
    from 0 to r_max, the bounce phi_b on it, (radii, N), and its action
        S_E = 2 pi^2 Int dr r^3 [(dphi_b/dr)^2/2 + V'(phi_b)]."""
    N, m_i = pot_prime.N, np.sqrt(pot_prime.m2)
    r_max = wall_radius(R_ct, phi_ct) + DECAY_LENGTHS_PAST_WALL / m_i.min()
    beta_i = m_i * kve(2, m_i * r_max) / kve(1, m_i * r_max)

    # The equation is solved for the dimensionless variables u = phi_b/phi_size and x = r/r_size, so
    # that POLISH_TOL has the same meaning in all units:
    #     d^2u/dx^2 + (3/x) du/dx = dV'/dphi' r_size^2/phi_size
    # r_size, the length on which the bounce changes: 1/r_size^2 = max |[U_int]_ij| of the CT-bounce
    phi_size = np.abs(phi_ct).max()
    r_size = 1.0 / np.sqrt(np.abs(pot_prime.H_matrix(phi_ct) - np.diag(pot_prime.m2)).max())

    def equation(x, y):
        """dy/dx of y = [u, du/dx] without the term -(3/x) du/dx; every column of y is one x."""
        u, du = y[:N], y[N:]
        return np.vstack([du, pot_prime.dV(phi_size * u.T).T * r_size**2 / phi_size])

    S_matrix = np.diag(N * [0.0] + N * [-3.0])                 # S y/x is the term -(3/x) du/dx

    def boundary_conditions(y_0, y_max):
        """du/dx at x = 0, and the Robin boundary condition: both must be 0."""
        return np.concatenate([y_0[N:], y_max[N:] + beta_i * r_size * y_max[:N]])

    # 2000 radii, or more for a very light field, whose r_max is large: the fish addback integrates
    # J_1(q r) up to q_max = 10 M, M = max(m_i, 1/r_size), with 4 radii per oscillation 2 pi/q_max
    q_max = 10.0 * max(m_i.max(), 1.0 / r_size)
    x = np.linspace(0.0, r_max / r_size, max(2000, int(4.0 * q_max * r_max / (2.0 * np.pi))))
    # the first guess: the CT-bounce, and the false vacuum phi' = 0 beyond its last radius
    u = np.array([np.interp(x, R_ct / r_size, phi_i / phi_size, right=0.0) for phi_i in phi_ct.T])
    solution = solve_bvp(equation, boundary_conditions, x,
                         np.vstack([u, np.gradient(u, x, axis=1)]), S=S_matrix, tol=POLISH_TOL,
                         max_nodes=POLISH_MAX_NODES)

    R, phi_b = r_size * solution.x, phi_size * solution.y[:N].T                # back to r and phi_b
    dphi_b = phi_size / r_size * solution.y[N:].T
    # phi_b = 0 solves the equation, too.  A bounce starts far away from it and decays to it
    if not (solution.success
            and np.abs(phi_b[0]).max() > 1e-3 * phi_size > np.abs(phi_b[-1]).max()):
        raise SystemExit(f'[ABORT BOUNCE-SOLVE] The run stopped because: solve_bvp found no bounce '
                         f'from the CT-bounce.  It failed, or it ended at another solution, such '
                         f'as phi_b = 0.  It says: {solution.message}  Possible causes: a very '
                         f'thin wall, a very light field.')
    S_E = 2.0 * np.pi**2 * simpson(
        R**3 * (0.5 * np.sum(dphi_b**2, axis=1) + pot_prime.V(phi_b)), x=R)
    return R, phi_b, S_E
