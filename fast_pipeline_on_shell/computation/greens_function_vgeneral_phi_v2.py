"""greens_function_vgeneral_phi_v2.py -- the radial Green's function of a partial wave n at a
spectral parameter s2 on the bounce, for N coupled fields: the class GreensFunction, the h-ODE
engine.  Four steps, with nu = n + 1 and kappa_i = sqrt(m_i^2 + s2):
1. The h-ODE (solve_h_ode).  The two fundamental matrices are
       phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
       B^-_i(r) = kappa_i^-nu I_nu(kappa_i r)/r,   B^+_i(r) = kappa_i^nu K_nu(kappa_i r)/r.
   The constants kappa_i^-nu and kappa_i^nu cancel in G_n.  Without them h^pm_{ia} would contain
   the factor (kappa_i/kappa_a)^(+-nu), which can exceed the largest number of the computer.
   The h-ODE is linear: on a short interval of the radius it is a system of linear equations, which
   numpy solves for all partial waves at once.  For h^- this goes from r = 0 outwards, for h^+ from
   r_max inwards, split into its orders in the interaction Hessian U_int, h = h1 + h2 + h_geq3.
2. The constant Wronskian C = 1 + h^-(inf) (constant_wronskian_matrix).
3. The coincident Green's function (partial_wave_matrices),
       [G_n(r, r, s2)]_ij = B^+_i(r) B^-_j(r) [G_matrix(r)]_ij,
   and the part G_matrix_geq3 of G_matrix, of Dyson order >= 3 in U_int.
4. The partial traces (G_partial_traces): the trace over the field components, the radius and the
   (n+1)^2 copies of the partial wave n.
jump_condition_error tests steps 1 to 3 with the jump condition of the Green's function.
The indices i, j count the field components, a, b the basisfunctions.  In the code x[:, None] * M
multiplies row i of M by x_i, A @ B is the matrix product and X.mT the transposed matrix.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss, legint, legval, legvander
from scipy.interpolate import CubicSpline

from fv_analytic_toolbox_vgeneral_phi_v2 import IK_prod_fv, dlogI_and_logI, dlogK_and_logK

# the radial grid: the length of its intervals, in units of the shortest length on which U_int(r)
# changes, and the number of radii (nodes) in each of them.  They set the accuracy of the solver:
# with intervals half as long the results must stay the same
INTERVAL_LENGTH = 2.0
N_NODES = 16


class GreensFunction:
    """The h-ODE engine of one bounce.  R: its radial grid, (radii,); U_int_matrix: the
    interaction Hessian on it, (radii, N, N); m2: the squared masses m_i^2, (N,)."""

    def __init__(self, R, U_int_matrix, m2):
        # the first radius above r = 0, where the radial grids of add_on_greensfct/ begin, and r_max
        self.r_start, self.r_max = R[1], R[-1]
        self.m2, self.N = m2, len(m2)
        # intervals of equal length from r = 0 to r_max.  U_int(r) does not change over lengths much
        # shorter than 1/M, M^2 = max(m_i^2, |[U_int]_ij|)
        M = np.sqrt(max(m2.max(), np.abs(U_int_matrix).max()))
        self.n_intervals = int(np.ceil(self.r_max * M / INTERVAL_LENGTH))
        length = self.r_max / self.n_intervals
        # the nodes r_l of Gauss-Legendre integration in every interval, and their weights:
        #     Int dr f(r) over the interval = sum_l weights_l f(r_l)
        x, weights = leggauss(N_NODES)                                       # for -1 < x < 1
        nodes = length * (np.arange(self.n_intervals)[:, None] + (1.0 + x) / 2.0)
        weights = length / 2.0 * weights
        # the integration matrix S:
        #     Int dr f(r) from the left end of the interval to its node r_k = sum_l S_kl f(r_l).
        # It integrates the polynomial through the values f(r_l), which is sum_l f(r_l) p_l(r) with
        # p_l = 1 at the node l and 0 at the other nodes
        p = np.linalg.inv(legvander(x, N_NODES - 1))              # the Legendre coefficients of p_l
        S = length / 2.0 * legval(x, legint(p, lbnd=-1)).T
        # in the h-ODE one index counts the nodes and, at every node, the field components i.  For
        # such vectors: S, and W, the integral over the whole interval
        self.S = np.kron(S, np.eye(self.N))
        self.W = np.kron(np.tile(weights, (N_NODES, 1)), np.eye(self.N))
        # the radial grid: all nodes, and r_max
        self.r_grid, self.weights = np.append(nodes, self.r_max), np.tile(weights, self.n_intervals)
        # U_int at the nodes.  Entries that are only round-off are set to 0, because the ratio
        # B_j/B_i in the h-ODE can make them large
        round_off = np.abs(U_int_matrix) < 1e-12 * np.abs(U_int_matrix).max()
        self.U_int_matrix = CubicSpline(R, np.where(round_off, 0.0, U_int_matrix))(self.r_grid[:-1])

    def kappa(self, s2):
        """kappa_i = sqrt(m_i^2 + s2)."""
        return np.sqrt(self.m2 + s2)

    # -- step 1: the h-ODE ----------------------------------------------------
    def solve_h_ode(self, branch, n, s2):
        """The h-basisfunctions of the branch '-' or '+' of the partial waves n (an array) at one s2
        on the radial grid r_grid.  The h-ODE,
            d^2h_{ia}/dr^2 + P_i dh_{ia}/dr = sum_j K_ij [delta_ja + h_{ja}],
            P_i = 3/r + 2 d(ln B_i)/dr,   K_ij = [U_int(r)]_ij B_j(r)/B_i(r),
        is solved as three equations, one for each of the orders 1, 2 and >= 3 of h in U_int:
            d^2h1/dr^2     + P dh1/dr     = K,
            d^2h2/dr^2     + P dh2/dr     = K h1,
            d^2h_geq3/dr^2 + P dh_geq3/dr = K (h2 + h_geq3).
        On an interval that begins at r_0 with h = h_0 and dh/dr = dh_0, the unknowns are the second
        derivatives X = d^2h/dr^2 at the nodes.  With the integration matrix S,
            dh/dr = dh_0 + S X,    h = h_0 + S dh/dr,
        the three equations become linear equations for X:
            (1 + P S)         X1     = K      - P dh_0,
            (1 + P S)         X2     = K h1   - P dh_0,
            (1 + P S - K S S) X_geq3 = K (h2 + h_0 + (r - r_0) dh_0) - P dh_0.
        Returns the array [wave, order in U_int, value or slope, radius, i, a]."""
        N, nu, kappa_i, r = self.N, np.array(n) + 1.0, self.kappa(s2), self.r_grid[:-1, None]
        # P_i, [wave, radius, i], and K_ij, [wave, radius, i, j], at the nodes.  B_i(r) is
        # Bessel(kappa_i r)/(kappa_i^nu r), with -nu in place of nu for the branch '+'
        dlog_and_log_bessel = dlogI_and_logI if branch == '-' else dlogK_and_logK
        dlog_bessel, log_bessel = dlog_and_log_bessel(nu[:, None, None], kappa_i * r)
        P_i = 1.0 / r + 2.0 * kappa_i * dlog_bessel
        log_kappa_power = np.outer(nu if branch == '-' else -nu, np.log(kappa_i))
        log_B = log_bessel - log_kappa_power[:, None, :]      # ln(r B_i(r)): r cancels in B_j/B_i
        # B_j(r)/B_i(r), at most e^300, because the product of two of them must stay below the
        # largest number of the computer, e^709
        ratio_matrix = np.exp(np.minimum(log_B[:, :, None, :] - log_B[:, :, :, None], 300.0))
        K_ij = self.U_int_matrix * ratio_matrix

        # '-' goes outwards from r = 0, '+' inwards from r_max, both from h = dh/dr = 0
        S, W, intervals = self.S, self.W, range(self.n_intervals)
        if branch == '+':
            S, W, intervals = S - W, -W, intervals[::-1]
        size = len(S)                                                             # N_NODES * N
        r_minus_r_0 = S.sum(axis=1)[:, None]
        h_0, dh_0 = np.zeros((2, len(n), 3, size, N))
        state = np.zeros((len(n), 3, 2, len(self.r_grid), N, N))
        for k in intervals:
            nodes = slice(k * N_NODES, (k + 1) * N_NODES)
            # P and K of the linear equations: K has the matrices K_ij of the nodes on its diagonal
            P = P_i[:, nodes].reshape(-1, size, 1)
            K = np.einsum('wlij,lk->wlikj', K_ij[:, nodes], np.eye(N_NODES)).reshape(-1, size, size)
            matrix = np.eye(size) + P * S
            g = np.tile(np.eye(N), (N_NODES, 1))                    # order 1 in U_int:  K g = K
            for order in range(3):                                  # orders 1, 2 and >= 3 in U_int
                if order == 2:
                    matrix = matrix - K @ S @ S
                    g = g + h_0[:, 2] + r_minus_r_0 * dh_0[:, 2]
                X = np.linalg.solve(matrix, K @ g - P * dh_0[:, order])
                dh = dh_0[:, order] + S @ X
                h = h_0[:, order] + S @ dh
                state[:, order, 0, nodes] = h.reshape(-1, N_NODES, N, N)
                state[:, order, 1, nodes] = dh.reshape(-1, N_NODES, N, N)
                # the values at the end of the interval, where the next one begins
                h_0[:, order] += W @ dh
                dh_0[:, order] += W @ X
                g = h                                               # it drives the next order
        if branch == '-':
            state[:, :, 0, -1], state[:, :, 1, -1] = h_0[:, :, :N], dh_0[:, :, :N]       # at r_max
        if not np.isfinite(state).all():
            raise SystemExit(
                f'[ABORT H-ODE-SOLVE] no finite solution of the h-ODE of the partial waves '
                f'n = {n[0]}..{n[-1]} at s2 = {s2:g}, branch {branch}.  A possible cause: field '
                f'components of very different masses on a large bubble.')
        return state

    # -- step 2: the constant Wronskian ---------------------------------------
    def _h_minus_matrix_inf(self, n, s2, h_minus_matrix_r_max, dh_minus_matrix_r_max):
        """h^-(inf) from the value and the slope of h^- at r_max, for U_int = 0 beyond r_max:
            h^-_{ia}(inf) = h^-_{ia}(r_max)
                            + r_max I_nu(kappa_i r_max) K_nu(kappa_i r_max) dh^-_{ia}/dr (r_max).
        It holds for each order in U_int separately."""
        w_fv_r_max = self.r_max * IK_prod_fv(n + 1.0, self.kappa(s2) * self.r_max)
        return h_minus_matrix_r_max + w_fv_r_max[:, None] * dh_minus_matrix_r_max

    def constant_wronskian_matrix(self, n, s2):
        """C_ab(n, s2) = delta_ab + h^-_{ab}(inf) of one partial wave n."""
        state = self.solve_h_ode('-', [n], s2)[0]
        h_minus_matrix, dh_minus_matrix = state.sum(axis=0)[:, -1]     # all orders, at r_max
        return np.eye(self.N) + self._h_minus_matrix_inf(n, s2, h_minus_matrix, dh_minus_matrix)

    # -- step 3: the matrix G_matrix of the coincident Green's function -------
    def partial_wave_matrices(self, n, s2, state_minus, state_plus):
        """G_matrix of one partial wave n at s2 from its two branches state_minus and state_plus,
        [order in U_int, value or slope, radius, i, a], as solve_h_ode returns them.  Returns a
        dict, with matrices of the shape (radii, N, N) except C_inv_matrix, (N, N):
            G_matrix                                            all Dyson orders
            G_matrix_dyson_order_2, G_matrix_geq3               its parts of Dyson order 2 and >= 3
            one_plus_h_minus_matrix, one_plus_h_plus_matrix     1 + h^-, 1 + h^+
            C_inv_matrix                                        the inverse of C = 1 + h^-(inf)
            kappa_i, nu"""
        one = np.eye(self.N)
        h1_minus_matrix, h2_minus_matrix, h_geq3_minus_matrix = state_minus[:, 0]
        h1_plus_matrix, h2_plus_matrix, h_geq3_plus_matrix = state_plus[:, 0]
        h_minus_matrix = h1_minus_matrix + h2_minus_matrix + h_geq3_minus_matrix
        h_plus_matrix = h1_plus_matrix + h2_plus_matrix + h_geq3_plus_matrix
        h1_minus_matrix_inf, h2_minus_matrix_inf, h_geq3_minus_matrix_inf = (
            self._h_minus_matrix_inf(n, s2, state_minus[:, 0, -1], state_minus[:, 1, -1]))
        C_matrix = one + h1_minus_matrix_inf + h2_minus_matrix_inf + h_geq3_minus_matrix_inf
        C_inv_matrix = np.linalg.inv(C_matrix)
        # the redefined - branch 1 + h~^- = (1 + h^-) C^-1, whose constant Wronskian is 1, and its
        # orders in U_int, which follow from (1 + h~^-) C = 1 + h^- order by order
        h_tilde_minus_matrix = (one + h_minus_matrix) @ C_inv_matrix - one
        h1_tilde_minus_matrix = h1_minus_matrix - h1_minus_matrix_inf
        h2_tilde_minus_matrix = (h2_minus_matrix - h2_minus_matrix_inf
                                 - h1_tilde_minus_matrix @ h1_minus_matrix_inf)
        h_geq3_tilde_minus_matrix = (h_tilde_minus_matrix - h1_tilde_minus_matrix
                                     - h2_tilde_minus_matrix)
        # [G_matrix]_ij = sum_b [delta_ib + h^+_{ib}] [delta_jb + h~^-_{jb}], and its parts of Dyson
        # order 2 and >= 3
        G_matrix = (one + h_plus_matrix) @ (one + h_tilde_minus_matrix).mT
        G_matrix_dyson_order_2 = (h2_plus_matrix + h2_tilde_minus_matrix.mT
                                  + h1_plus_matrix @ h1_tilde_minus_matrix.mT)
        G_matrix_geq3 = (h_geq3_plus_matrix + h_geq3_tilde_minus_matrix.mT
                         + h_plus_matrix @ h_tilde_minus_matrix.mT
                         - h1_plus_matrix @ h1_tilde_minus_matrix.mT)
        return dict(one_plus_h_minus_matrix=one + h_minus_matrix,
                    one_plus_h_plus_matrix=one + h_plus_matrix, C_inv_matrix=C_inv_matrix,
                    kappa_i=self.kappa(s2), nu=n + 1.0, G_matrix=G_matrix,
                    G_matrix_dyson_order_2=G_matrix_dyson_order_2, G_matrix_geq3=G_matrix_geq3)

    # -- the jump condition: a test of steps 1 to 3 ---------------------------
    def jump_condition_error(self, n, s2):
        """The largest error of the jump condition of the Green's function of one partial wave n at
        s2, in the trace over the N field components: at r = r' the slope of [G_n(r, r', s2)]_ii
        jumps by -1/r'^3, so
            tr[J(r')] = -r'^3 sum_i {[dG_n/dr(r' + eps, r')]_ii - [dG_n/dr(r' - eps, r')]_ii} = N,
        eps -> 0, at every radius r'.  From the h-basisfunctions, with 1 + h~^- = (1 + h^-) C^-1:
            tr[J(r)] = sum_i {[G_matrix(r)]_ii + r I_nu(kappa_i r) K_nu(kappa_i r)
                              sum_b ([1 + h^+]_ib d[h~^-]_ib/dr - d[h^+]_ib/dr [1 + h~^-]_ib)}.
        Its first term comes from the slopes of B^pm_i: r^3 (B^+_i dB^-_i/dr - dB^+_i/dr B^-_i) = 1.
        Returns the largest |tr[J(r)] - N|.  It is large if the solution of the h-ODE has too few
        digits."""
        r = self.r_grid
        # h^- and h^+ with their slopes, [order in U_int, value or slope, radius, i, a]
        state_minus = self.solve_h_ode('-', [n], s2)[0]
        state_plus = self.solve_h_ode('+', [n], s2)[0]
        matrices = self.partial_wave_matrices(n, s2, state_minus, state_plus)
        C_inv_matrix = matrices['C_inv_matrix']
        one_plus_h_plus_matrix = matrices['one_plus_h_plus_matrix']
        one_plus_h_tilde_minus_matrix = matrices['one_plus_h_minus_matrix'] @ C_inv_matrix
        # the slopes dh^+/dr and dh~^-/dr, all orders in U_int added
        dh_plus_matrix = state_plus[:, 1].sum(axis=0)
        dh_tilde_minus_matrix = state_minus[:, 1].sum(axis=0) @ C_inv_matrix
        # sum_b (...), [radius, i, i']: only the diagonal entries i = i' count in the trace
        slopes_matrix = (one_plus_h_plus_matrix @ dh_tilde_minus_matrix.mT
                         - dh_plus_matrix @ one_plus_h_tilde_minus_matrix.mT)
        weight = r * IK_prod_fv(n + 1.0, self.kappa(s2)[:, None] * r)     # r I_nu K_nu, [i, radius]
        J_trace = (np.einsum('rii->r', matrices['G_matrix'])
                   + np.einsum('ir,rii->r', weight, slopes_matrix))       # tr[J(r)]
        return np.abs(J_trace - self.N).max()

    # -- step 4: the partial traces -------------------------------------------
    def G_partial_traces(self, n, s2):
        """Two partial traces of the partial waves n (an array) at one s2,
            (n+1)^2 sum_i Int_0^{r_max} dr r I_nu(kappa_i r) K_nu(kappa_i r) [X(r)]_ii,
        each an array with one entry per partial wave:
            X = G_matrix_geq3    Gbar^(k>=3)_n(s2), the integrand of the s2 integral
            X = G_matrix - 1     Gbar_n(s2) - Gbar^v_n(s2), for the figures"""
        r = self.r_grid[:-1]                                                          # the nodes
        states_minus, states_plus = self.solve_h_ode('-', n, s2), self.solve_h_ode('+', n, s2)
        G_partial_trace_n_geq3, G_partial_trace_n_minus_fv = np.empty(len(n)), np.empty(len(n))
        for p in range(len(n)):                              # one partial wave after the other
            matrices = self.partial_wave_matrices(n[p], s2, states_minus[p], states_plus[p])
            X_matrices = np.array([matrices['G_matrix_geq3'],
                                   matrices['G_matrix'] - np.eye(self.N)])[:, :-1]
            # (n+1)^2 r I_nu(kappa_i r) K_nu(kappa_i r), [i, radius]
            weight = (n[p] + 1.0)**2 * r * IK_prod_fv(n[p] + 1.0, self.kappa(s2)[:, None] * r)
            G_partial_trace_n_geq3[p], G_partial_trace_n_minus_fv[p] = np.einsum(
                'r,ir,xrii->x', self.weights, weight, X_matrices)
        return G_partial_trace_n_geq3, G_partial_trace_n_minus_fv
