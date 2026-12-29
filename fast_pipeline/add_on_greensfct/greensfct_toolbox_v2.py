"""greensfct_toolbox_v2.py -- what the codes of the add-on share.  The add-on computes the Green's
function of the bounce at one spectral parameter s2 in position space,
    [G(x, x', s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1) U_n(cos theta) [G_n(r, r', s2)]_ij,
r = |x|, r' = |x'|, theta the angle between x and x'.  The radial Green's function G_n of the
partial wave n is built from the two fundamental matrices and their constant Wronskian C_ab,
    phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
    B^-_i(r) = kappa_i^-nu I_nu(kappa_i r)/r,   B^+_i(r) = kappa_i^nu K_nu(kappa_i r)/r,
    nu = n + 1,   kappa_i = sqrt(m_i^2 + s2),
which the h-ODE engine of computation/ solves for (the class GreensFunction).
"""
import os
import sys

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.special import eval_chebyu, kv              # the Chebyshev polynomials U_n, and K_nu

# a code that imports this file can import the codes of computation/, too
PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PIPELINE_FOLDER, 'computation'))
from fv_analytic_toolbox_vgeneral_phi_v2 import dlogI_and_logI, dlogK_and_logK
from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import load_background, load_result, standard_parser


# --------------------------------------------------------------------------- #
#  The options, the bounce and the allowed values of s2                       #
# --------------------------------------------------------------------------- #
def greensfct_parser(description, n=False, n_max=False, n_r=False, theta=False):
    """The options of a code of the add-on: --data-dir, --tag and --s2, and --n, --n-max, --n-r
    and --theta for the codes that need them."""
    parser = standard_parser(description)
    parser.add_argument('--s2', type=float, required=True, help='spectral parameter s2')
    if n:
        parser.add_argument('--n', type=int, required=True, help='partial wave n = 0, 1, 2, ...')
    if n_max:
        parser.add_argument('--n-max', type=int, help='last partial wave of the sum over n '
                            '(default: the n_max of the run)')
    if n_r:
        parser.add_argument('--n-r', type=int, default=300, help='number of radii (default 300)')
    if theta:
        parser.add_argument('--theta', type=float, default=0.0,
                            help="angle between x and x' in radians (default 0)")
    return parser


def angular_momentum_cutoff(args):
    """n_max, the last partial wave of the sum over n: --n-max, or else the n_max of the run."""
    if args.n_max is not None:
        return args.n_max
    return int(load_result(args.data_dir, 'G_partial_traces', args.tag)['n_max'])


def background_and_engine(data_dir, tag):
    """The bounce file as a dict, and the h-ODE engine on this bounce."""
    background = load_background(data_dir, tag)
    return background, GreensFunction(background['R'], background['U_int_matrix'], background['m2'])


def check_s2(s2, background, solved_waves):
    """Stops the code at an s2 without a Green's function: every kappa_i = sqrt(m_i^2 + s2) must be
    real, and G_n has a pole at s2 = -omega2 of a dangerous mode of one of the partial waves
    solved_waves."""
    if s2 <= -background['m_min2']:
        raise SystemExit(f'[ABORT S2] The run stopped because: s2 = {s2:g} is not larger than '
                         f'-min_i m_i^2 = {-background["m_min2"]:g}.')
    for n in (0, 1):
        for omega2 in background[f'omega2_{n}r']:
            if n in solved_waves and abs(s2 + omega2) < 1e-6 * background['m_min2']:
                raise SystemExit(f'[ABORT S2] The run stopped because: G_n has a pole at '
                                 f's2 = {-omega2:g} for n = {n}.  Choose another s2.')


# --------------------------------------------------------------------------- #
#  The partial waves                                                          #
# --------------------------------------------------------------------------- #
def solve_waves(engine, n_values, s2, r_grid):
    """The partial waves n_values at s2 on r_grid: a list with one dict per partial wave, the
    matrices of GreensFunction.partial_wave_matrices.  A spline of degree 7 takes the
    h-basisfunctions from the radial grid of the engine to r_grid."""
    states_minus, states_plus = [
        make_interp_spline(engine.r_grid, engine.solve_h_ode(branch, n_values, s2), k=7, axis=3)(
            r_grid) for branch in ('-', '+')]
    return [engine.partial_wave_matrices(n, s2, state_minus, state_plus)
            for n, state_minus, state_plus in zip(n_values, states_minus, states_plus)]


def log_free_modefunctions(nu, kappa_i, r_grid):
    """ln B^-_i(r) and ln B^+_i(r), each [field component i, radius]: at small r B^-_i and B^+_i
    leave the range of the computer's numbers, their products do not."""
    z, log_kappa_power = np.outer(kappa_i, r_grid), nu * np.log(kappa_i)[:, None]
    return (dlogI_and_logI(nu, z)[1] - log_kappa_power - np.log(r_grid),
            dlogK_and_logK(nu, z)[1] + log_kappa_power - np.log(r_grid))


def angular_weight(n, theta):
    """(n+1) U_n(cos theta)/(2 pi^2), the weight of G_n in G(x, x', s2)."""
    return (n + 1) * eval_chebyu(n, np.cos(theta)) / (2.0 * np.pi**2)


# --------------------------------------------------------------------------- #
#  The free Green's function of the false vacuum                              #
# --------------------------------------------------------------------------- #
def distance(r, r_prime, theta):
    """d = |x - x'|, d^2 = r^2 + r'^2 - 2 r r' cos theta; nan at x = x', where G is infinite."""
    d = np.sqrt(r**2 + r_prime**2 - 2.0 * r * r_prime * np.cos(theta))
    return np.where(d > 0.0, d, np.nan)


def G_fv(d, kappa_i):
    """[G^v(x, x', s2)]_ii = kappa_i K_1(kappa_i d)/(4 pi^2 d), [indices of d, i]."""
    d = np.asarray(d)[..., None]
    return kappa_i * kv(1, kappa_i * d) / (4.0 * np.pi**2 * d)


# --------------------------------------------------------------------------- #
#  The MSbar scheme                                                           #
# --------------------------------------------------------------------------- #
def tau_fin_fv(kappa2, mu):
    """kappa^2/(16 pi^2) [ln(kappa^2/mu^2) - 1], what dimensional regularization and the MSbar
    scheme leave of the coincident free Green's function Int d^4p/(2 pi)^4 1/(p^2 + kappa^2)."""
    return kappa2 / (16.0 * np.pi**2) * (np.log(kappa2 / mu**2) - 1.0)
