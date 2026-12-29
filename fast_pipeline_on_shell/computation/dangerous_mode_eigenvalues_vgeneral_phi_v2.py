"""dangerous_mode_eigenvalues_vgeneral_phi_v2.py -- the search for the dangerous mode eigenvalues
of the bounce: the negative mode eigenvalue omega2_00 of the partial wave n = 0 and the zero mode
eigenvalue omega2_10 of n = 1.

At s2_z = -omega2, omega2 an eigenvalue of the fluctuation operator, det C(n, s2_z) = 0: one of
the N eigenvalues lambda_k(s2) of the constant Wronskian C crosses zero.  Three steps find the
zero crossings s2_z:
    1. coarse grid    the lambda_k at the nodes of a coarse s2 grid;
    2. refined grid   the same on a linear grid of N_f nodes in every interval of the coarse grid
                      in which a lambda_k changes sign;
    3. brentq         scipy's root finder in every interval of a refined grid in which lambda_k
                      changes sign.
"""
import numpy as np
from scipy.optimize import brentq

N_S = 129                    # N_s, the number of nodes of the coarse s2 grid (n = 0: one more)
N_F = 33                     # N_f, the number of nodes of a refined s2 grid
EPSILON = 0.1                # s2_high = (1 + epsilon) |min_r lambda_Hessian(r)|
F_0 = 1e-9                   # n = 0: s2_low = f_0 s2_high
C_THRESHOLD = 0.9            # n = 1: s2_low = -min(s2_high, c min_i m_i^2)
# The exact zero mode eigenvalue is 0.  The omega2_10 that is found instead shows how accurate the
# bounce and C are: |omega2_10| must stay below this fraction of |omega2_00|
ZERO_MODE_FRACTION = 1e-5


def zero_crossings(engine, n, s2_grid):
    """The three steps for the partial wave n on the coarse grid s2_grid.  Returns the zero
    crossings s2_z and det C at the nodes of s2_grid."""
    def eigenvalues(s2):
        """The N eigenvalues lambda_k of C(n, s2), sorted by their real parts."""
        return np.sort(np.linalg.eigvals(engine.constant_wronskian_matrix(n, s2)))

    def sign_changes(lambda_k):
        """[j, k]: True where lambda_k, [node, k], changes sign between the nodes j and j + 1.  An
        exact 0 at a node belongs to the interval on its left, so that it counts only once."""
        left, right = lambda_k[:-1].real, lambda_k[1:].real
        return (left * right < 0.0) | (right == 0.0)

    crossings = []
    coarse = np.array([eigenvalues(s2) for s2 in s2_grid])                          # step 1
    for j in np.flatnonzero(sign_changes(coarse).any(axis=1)):
        refined_grid = np.linspace(s2_grid[j], s2_grid[j + 1], N_F)                 # step 2
        refined = np.array([eigenvalues(s2) for s2 in refined_grid])
        marked = np.argwhere(sign_changes(refined))
        # GUARD MODE-SEARCH: on a refined grid a lambda_k crosses zero once or twice; more sign
        # changes than that are round-off
        if len(marked) > 2 * engine.N:
            raise SystemExit(f"""\
[ABORT MODE-SEARCH] The run stopped because: the masses of the fields are too different for this
bubble.  Too few digits are left to find the negative mode and the zero mode: the eigenvalues of
C(n = {n}, s2) change sign {len(marked)} times near s2 = {s2_grid[j]:.3g}, which is only round-off.
Change the couplings so that the masses printed above are closer to each other.  It is enough if
the integral printed above is below about 15.""")
        for m, k in marked:
            s2_z = brentq(lambda s2: eigenvalues(s2)[k].real, refined_grid[m], refined_grid[m + 1],
                          xtol=1e-15 * s2_grid[-1])                                 # step 3
            # two eigenvalues of C can form a complex pair: only a real lambda_k crosses zero
            if abs(eigenvalues(s2_z)[k].imag) < 1e-6 * np.abs(refined[m:m + 2, k]).max():
                crossings.append(s2_z)
    return np.array(crossings), np.prod(coarse, axis=1).real             # det C = prod_k lambda_k


def dangerous_mode_eigenvalues(engine, H_b_matrix):
    """The eigenvalues omega2_{n,r} <= 0 of the partial waves n = 0 and n = 1: the poles of the
    Green's function on the path of the s2 integral, at s2 = -omega2_{n,r}.  engine: the h-ODE
    engine of the bounce; H_b_matrix: the Hessian along the bounce, (radii, N, N).
    Returns a dict:
        omega2_0r, omega2_1r    the eigenvalues of n = 0 and n = 1, ascending
        zero_mode_tol           |omega2| <= zero_mode_tol counts as zero
        s2_n0, det_C_n0, s2_n1, det_C_n1    the two coarse grids and det C on them"""
    lambda_Hessian_min = np.linalg.eigvalsh(H_b_matrix).min()        # no omega2 lies below it
    s2_high = (1.0 + EPSILON) * abs(lambda_Hessian_min)
    s2_low = -min(s2_high, C_THRESHOLD * engine.m2.min())            # of the grid of n = 1
    # n = 0: a geometric grid, with one node below zero that finds an eigenvalue omega2 = 0
    s2_n0 = np.append(1e-3 * s2_low, np.geomspace(F_0 * s2_high, s2_high, N_S))
    # n = 1: a linear grid around s2 = 0
    s2_n1 = np.linspace(s2_low, s2_high, N_S)
    s2_z_n0, det_C_n0 = zero_crossings(engine, 0, s2_n0)
    s2_z_n1, det_C_n1 = zero_crossings(engine, 1, s2_n1)
    zero_mode_tol = ZERO_MODE_FRACTION * np.abs(s2_z_n0).max(initial=0.0)
    s2_z_n1 = s2_z_n1[s2_z_n1 >= -zero_mode_tol]                     # without omega2 > 0
    return dict(omega2_0r=np.sort(-s2_z_n0), omega2_1r=np.sort(-s2_z_n1),
                zero_mode_tol=zero_mode_tol, s2_n0=s2_n0, det_C_n0=det_C_n0, s2_n1=s2_n1,
                det_C_n1=det_C_n1)


def assert_one_negative_mode(modes):
    """Stops the run unless the bounce has exactly one negative mode, in n = 0, and only the zero
    mode in n = 1.  Every other eigenvalue omega2 <= 0 is one more pole that Sigma_dang does not
    subtract, and a bounce with several negative modes describes no tunneling."""
    omega2_0r, omega2_1r = modes['omega2_0r'], modes['omega2_1r']
    if not np.any(np.abs(omega2_1r) <= modes['zero_mode_tol']):
        reason = """the zero mode was not found.  Every bounce has it,
so too few digits are left.  Most likely the masses of the fields are too different for this bubble.
Change the couplings so that the masses printed in stage 0 are closer to each other."""
    elif not (len(omega2_0r) == len(omega2_1r) == 1 and omega2_0r[0] < 0.0):
        reason = """the bounce does not have exactly one negative mode,
so it does not describe the decay of the false vacuum.
Choose another pair of vacua."""
    else:
        return
    raise SystemExit(f"""\
[ABORT NEGATIVE-MODES] The run stopped because: {reason}
  eigenvalues found in n = 0: {omega2_0r}
  eigenvalues found in n = 1: {omega2_1r}   (zero: |omega2| <= {modes['zero_mode_tol']:.1e})""")
