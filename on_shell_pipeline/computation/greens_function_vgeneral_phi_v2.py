"""greens_function_vgeneral_phi_v2.py -- the radial Green's function of a partial wave n at a
spectral parameter s2 on the bounce, for N coupled fields: the class GreensFunction, the h-ODE
engine.  Four steps, with nu = n + 1 and kappa_i = sqrt(m_i^2 + s2):
1. The h-ODE (solve_h_ode).  The two fundamental matrices are
       phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
       B^-_i(r) = kappa_i^-nu I_nu(kappa_i r)/r,   B^+_i(r) = kappa_i^nu K_nu(kappa_i r)/r.
   The constants kappa_i^-nu and kappa_i^nu cancel in G_n.  Without them h^pm_{ia} would contain
   the factor (kappa_i/kappa_a)^(+-nu), which can exceed the largest number of the computer.
   LSODA solves the h-ODE for h^- from just above r = 0 outwards and for h^+ from r_max inwards,
   split into its orders in the interaction Hessian U_int, h = h1 + h2 + h_geq3.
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
from functools import lru_cache

import numpy as np
from scipy.integrate import simpson, solve_ivp
from scipy.interpolate import CubicSpline

from fv_analytic_toolbox_vgeneral_phi_v2 import IK_prod_fv, dlogI_and_logI, dlogK_and_logK

# the relative and the absolute tolerance of LSODA for the h-ODE
LSODA_RTOL = 1e-11
LSODA_ATOL = 1e-13
# LSODA's largest step, in units of the decay length 1/m_max of the heaviest field component: a
# larger step could jump over the bubble wall
LSODA_MAX_STEP_PER_FV_LENGTH = 0.5
# the radial grid of the partial traces: this many points per length 1/m_max
RADIAL_POINTS_PER_FV_LENGTH = 20


class GreensFunction:
    """The h-ODE engine of one bounce.  R: its radial grid, (radii,); U_int_matrix: the
    interaction Hessian on it, (radii, N, N); m2: the squared masses m_i^2, (N,)."""

    def __init__(self, R, U_int_matrix, m2):
        self.r_start, self.r_max = R[1], R[-1]      # the first radius above r = 0, and the last one
        self.m2, self.N = m2, len(m2)
        m_max = np.sqrt(m2.max())
        self.max_step = LSODA_MAX_STEP_PER_FV_LENGTH / m_max
        # the radial grid of the partial traces, with equal steps
        self.r_grid = np.linspace(self.r_start, self.r_max,
                                  int(RADIAL_POINTS_PER_FV_LENGTH * m_max * self.r_max))
        # U_int(r) as a cubic spline.  Entries that are only round-off are set to 0, on the
        # diagonal to 1e-100, because LSODA fails where all slopes dh/dr fall to 0
        round_off = np.abs(U_int_matrix) < 1e-12 * np.abs(U_int_matrix).max()
        self.U_int_matrix_at = CubicSpline(
            R, np.where(round_off, 1e-100 * np.eye(self.N), U_int_matrix))

    def kappa(self, s2):
        """kappa_i = sqrt(m_i^2 + s2)."""
        return np.sqrt(self.m2 + s2)

    # -- step 1: the h-ODE ----------------------------------------------------
    def solve_h_ode(self, branch, n, s2, r_grid):
        """The h-basisfunctions of the branch '-' or '+' of the partial waves n (an array) at one s2
        on the radii r_grid, which begin at r_start and end at r_max.  The h-ODE,
            d^2h_{ia}/dr^2 + P_i dh_{ia}/dr = sum_j K_ij [delta_ja + h_{ja}],
            P_i = 3/r + 2 d(ln B_i)/dr,   K_ij = [U_int(r)]_ij B_j(r)/B_i(r),
        is solved as three equations, one for each of the orders 1, 2 and >= 3 of h in U_int:
            d^2h1/dr^2     + P dh1/dr     = K,
            d^2h2/dr^2     + P dh2/dr     = K h1,
            d^2h_geq3/dr^2 + P dh_geq3/dr = K (h2 + h_geq3).
        Returns the array [wave, order in U_int, value or slope, radius, i, a]."""
        N, nu, kappa_i = self.N, np.array(n) + 1.0, self.kappa(s2)
        dlog_and_log_bessel = dlogI_and_logI if branch == '-' else dlogK_and_logK
        # B_i(r) = Bessel(kappa_i r)/(kappa_i^nu r), with -nu in place of nu for the branch '+'
        log_kappa_power = (nu if branch == '-' else -nu)[:, None] * np.log(kappa_i)
        shape = (len(n), 3, 2, N, N)                # [wave, order, value or slope, i, a]

        @lru_cache(maxsize=1)  # keeps the last result: LSODA calls f several times at one radius
        def P_and_K(r):
            """P_i(r) and K_ij(r) of every partial wave."""
            dlog_bessel, log_bessel = dlog_and_log_bessel(nu[:, None], kappa_i * r)
            P = 1.0 / r + 2.0 * kappa_i * dlog_bessel
            log_B = log_bessel - log_kappa_power          # ln(r B_i(r)): r cancels in B_j/B_i
            # B_j(r)/B_i(r), at most e^300, because LSODA squares its numbers, and the largest
            # number of the computer is e^709
            ratio_matrix = np.exp(np.minimum(log_B[:, None, :] - log_B[:, :, None], 300.0))
            return P[:, None, :, None], self.U_int_matrix_at(r) * ratio_matrix

        def f(r, y):
            """dy/dr of the state y, which holds h and dh/dr of all three orders."""
            P, K_matrix = P_and_K(r)
            Y = y.reshape(shape)
            h, dh = Y[:, :, 0], Y[:, :, 1]                            # [wave, order, i, a]
            d2h = -P * dh
            d2h[:, 0] += K_matrix                                     # order 1
            d2h[:, 1] += K_matrix @ h[:, 0]                           # order 2
            d2h[:, 2] += K_matrix @ (h[:, 1] + h[:, 2])               # orders >= 3
            return np.stack([dh, d2h], axis=2).ravel()

        # both branches start from h = dh/dr = 0.  lband and uband tell LSODA how far apart in y
        # the unknowns of one equation lie
        r_out = r_grid if branch == '-' else r_grid[::-1]
        solution = solve_ivp(f, (r_out[0], r_out[-1]), np.zeros(np.prod(shape)), method='LSODA',
                             t_eval=r_out, rtol=LSODA_RTOL, atol=LSODA_ATOL,
                             max_step=self.max_step, lband=4 * N**2 - N, uband=N**2)
        if not solution.success or not np.isfinite(solution.y).all():
            raise SystemExit(
                f'[ABORT H-ODE-SOLVE] The run stopped because: LSODA found no solution of the '
                f'h-ODE (n = {n[0]}..{n[-1]}, s2 = {s2:g}, branch {branch}).  Most likely the '
                f'masses of the fields are too different for this bubble.')
        state = np.moveaxis(solution.y.reshape(shape + (len(r_out),)), -1, 3)
        return state if branch == '-' else state[:, :, :, ::-1]                # r increasing again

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
        state = self.solve_h_ode('-', [n], s2, np.array([self.r_start, self.r_max]))[0]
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
        state_minus = self.solve_h_ode('-', [n], s2, r)[0]
        state_plus = self.solve_h_ode('+', [n], s2, r)[0]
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
            (n+1)^2 sum_i Int_{r_start}^{r_max} dr r I_nu(kappa_i r) K_nu(kappa_i r) [X(r)]_ii,
        each an array with one entry per partial wave:
            X = G_matrix_geq3    Gbar^(k>=3)_n(s2), the integrand of the s2 integral
            X = G_matrix - 1     Gbar_n(s2) - Gbar^v_n(s2), for the figures"""
        r = self.r_grid
        states_minus = self.solve_h_ode('-', n, s2, r)
        states_plus = self.solve_h_ode('+', n, s2, r)
        G_partial_trace_n_geq3, G_partial_trace_n_minus_fv = np.empty(len(n)), np.empty(len(n))
        for p in range(len(n)):                              # one partial wave after the other
            matrices = self.partial_wave_matrices(n[p], s2, states_minus[p], states_plus[p])
            X_matrices = np.array([matrices['G_matrix_geq3'],
                                   matrices['G_matrix'] - np.eye(self.N)])
            # (n+1)^2 r I_nu(kappa_i r) K_nu(kappa_i r), [i, radius]
            weight = (n[p] + 1.0)**2 * r * IK_prod_fv(n[p] + 1.0, self.kappa(s2)[:, None] * r)
            G_partial_trace_n_geq3[p], G_partial_trace_n_minus_fv[p] = simpson(
                np.einsum('ir,xrii->xr', weight, X_matrices), x=r)
        return G_partial_trace_n_geq3, G_partial_trace_n_minus_fv
