#!/usr/bin/env python3
"""greensfct_coincident_renorm_on_shell_v2.py -- renormalized coincident Green's function,
on-shell scheme.

The end product of the add-on (run by hand) at one s2: [G_ren_on_shell(x, x, s2)]_ij, in
dimensional regularization and the on-shell scheme of the determinant,

    [G_ren_on_shell]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^(k>=2)_n(r, r, s2)]_ij
                                                          (G_dyson_geq2_matrix)
                        + [G^(1)_{dim-reg,on-shell}(r, s2)]_ij
                                                          (G1_ren_on_shell_addback_matrix),
    [G^(k>=2)_n(r, r, s2)]_ij = K_nu(kappa_i r) I_nu(kappa_j r)/r^2
                                    [G_matrix_born_order_2 + G_matrix_geq3]_ij(r),
    kappa_i = sqrt(m_i^2 + s2),  nu = n + 1.

1. The wave sum.  Every wave G_n(r, r) loses its two subtractionwaves, its zeroth and its
   first Dyson term (the delta_ij and the G_matrix_born_order_1 of G_matrix), whose sums
   over n diverge.  The rest, the Dyson orders k >= 2, is formed directly from the Born
   orders 2 and >= 3 in U_int of G_matrix (coincident_wave), not as a difference.
   Weighted with (n+1)^2 it falls like (n+1)^-3: n_max cuts a convergent sum.
2. The two subtracted Dyson terms return once in x-space, each with its on-shell
   counterterm, its loop integral at zero momentum:
     * zeroth Dyson term: the loop Int d^4p/(2 pi)^4 1/(p^2 + kappa_i^2).  No momentum
       flows through it, so its counterterm cancels it completely: nothing is added.
     * first Dyson term: the loop Pi_ij(q^2) of two free Green's functions at the
       momentum q of U_int.  Its counterterm is Pi_ij(0) U_int(r), so of the loop
       Pi_ij(q^2) - Pi_ij(0) is left; the first Dyson term with this difference in
       place of the loop is the addback G1_ren_on_shell_addback_matrix
       (G1_ren_on_shell_matrix below).
   These are the counterterms of lnD_ren_on_shell at the masses kappa_i^2 (at s2 = 0 its
   tadpole and its fish counterterm).  G_ren_on_shell holds no renormalization scale.
   It vanishes in the false vacuum, where U_int = 0 at every radius, and it goes to
   zero far outside the bounce.

Not projected: the partial waves n = 0 and n = 1 keep the negative mode and the zero mode
contributions phi^f_i(r) phi^f_j(r)/(omega^2_{n,0} + s2), which
greensfct_dangerous_modes_v2.py computes.

Two limits at the first radii next to r = 0:
  * n_max.  Its default, the n_max of the determinant, is not checked for this sum:
    compare a run with a larger --n-max.  For fields of different masses the weight
    K_nu(kappa_i r) I_nu(kappa_j r)/r^2 of an entry with kappa_j > kappa_i grows with n
    like (kappa_j/kappa_i)^nu and amplifies the round-off of G_matrix there (the entries
    ij and ji then differ): compare the two runs away from r = 0.
  * r_max.  U_int is cut off at r_max, which makes the addback ring, most at the
    first radii (G1_ren_on_shell_matrix).

    python3 greensfct_coincident_renorm_on_shell_v2.py --s2 <s2> [--n-max <n_max>]

The output file name holds only the tag and s2: a second run with another --n-max
overwrites it, unless it writes into another --data-dir (with --bounce-npz and --n-max).

READS   bounce_data_<tag>.npz (R, U_int, m_i^2); n_max from band_cutoffs_<tag>.npz
        unless --n-max is given; Utilde_matrix and Pi_on_shell_fv_q of the fish addback
        (addback_fish_on_shell_vgeneral_phi_v2).
WRITES  greensfct_coincident_renorm_on_shell_v2_<tag>_s2<v>.npz: r_grid,
        G_ren_on_shell_matrix, G_dyson_geq2_matrix and G1_ren_on_shell_addback_matrix
        (nr, N, N), n_max, s2.
"""
import argparse

import numpy as np
from scipy.special import j1
from scipy.integrate import trapezoid

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine, radial_grid,
                                  resolve_bounce, save_greensfct_npz,
                                  check_cli, solve_waves, coincident_wave,
                                  read_n_max)
# the toolbox import above is what puts computation/ on sys.path
from pipeline_helpers_vgeneral_phi_v2 import s2_filetag
from addback_fish_on_shell_vgeneral_phi_v2 import Utilde_matrix, Pi_on_shell_fv_q

# the q integral of G1_ren_on_shell_matrix: the trapezoid rule on a uniform grid
# q = 0 .. q_cutoff
Q_CUTOFF_IN_M_HESSIAN = 12.0  # q_cutoff in units of m_hessian_max (see G1_ren_on_shell_matrix)
NODES_PER_PERIOD = 16         # nodes per period of the Bessel kernels: in q, of
                              # J_1(q r) at r = r_max; in r (Utilde_matrix), of
                              # J_1(q r)/(q r) at q = q_cutoff


def G1_ren_on_shell_matrix(r_grid, R, U_int_matrix, m2, kappa_i):
    """The finite addback term on r_grid, shape (nr, N, N): the on-shell renormalized
    first Dyson term at coincidence,
        [G1_ren_on_shell_matrix(r)]_ij
            = 1/(64 pi^4 r) Int_0^inf dq q^2 J_1(q r) [Utilde(q)]_ij
                            Int_0^1 dxi ln(Delta_ij(xi, q^2)/Delta_ij(xi, 0)),
        Delta_ij(xi, q^2) = (1 - xi) kappa_i^2 + xi kappa_j^2 + xi (1 - xi) q^2,
        [Utilde(q)]_ij    = 4 pi^2 Int_0^{r_max} dr r^3 J_1(q r)/(q r) [U_int(r)]_ij,
    Utilde the Fourier transform of the interaction Hessian (Utilde_matrix), and
    Int_0^1 dxi ln(Delta_ij(xi, q^2)/Delta_ij(xi, 0)) = -16 pi^2 Pi_on_shell_fv_ij(q^2)
    (Pi_on_shell_fv_q of the fish addback, at the masses kappa_i^2, kappa_j^2): the loop
    integral of two free Green's functions at the momentum q minus the same loop integral
    at zero momentum, its on-shell counterterm.  It vanishes at q = 0, so a constant U_int
    adds nothing.  U_int is cut off at r_max, where the tail of the bounce is small but
    not zero.  The cut gives Utilde a tail that falls slowly in q, and
    G1_ren_on_shell_matrix rings near the two ends of r_grid, most at the first radii
    next to r = 0, by an amount set by U_int(r_max); a larger q_cutoff does not reduce
    it.  A check of the q integral: its integral over the four-dimensional space is its
    Fourier transform at q = 0 and vanishes,
    2 pi^2 Int dr r^3 [G1_ren_on_shell_matrix(r)]_ij = 0."""
    N = len(kappa_i)
    # q_cutoff, the end of the q integral: m_hessian_max^2 is the largest |eigenvalue|
    # of the Hessian diag(m_i^2) + U_int(r) along the bounce; U_int varies on lengths of
    # at least about 1/m_hessian_max, so Utilde(q) has decayed long before q_cutoff, up
    # to the slowly falling tail of the cut at r_max (s2 does not enter)
    m_hessian_max = float(np.sqrt(np.max(np.abs(
        np.linalg.eigvalsh(U_int_matrix + np.diag(m2))))))
    q_cutoff = Q_CUTOFF_IN_M_HESSIAN * m_hessian_max
    # J_1(q r) oscillates in q with the period 2 pi/r, fastest at the largest radius; at
    # the node q = 0 Utilde_matrix takes the limit of its kernel, and q^2 vanishes there
    n_q = int(np.ceil(NODES_PER_PERIOD * q_cutoff * float(r_grid[-1])
                      / (2.0 * np.pi))) + 1
    q_grid = np.linspace(0.0, q_cutoff, n_q)
    Utilde_matrix_q = Utilde_matrix(q_grid, R, U_int_matrix, NODES_PER_PERIOD)     # (nq, N, N)
    # -Pi_on_shell_fv_ij = +1/(16 pi^2) Int_0^1 dxi ln(Delta_ij(xi, q^2)/Delta_ij(xi, 0)),
    # one q curve per unordered pair i <= j: Pi_on_shell_fv_ij = Pi_on_shell_fv_ji
    # (xi -> 1 - xi)
    minus_Pi_on_shell_fv_matrix = np.empty((len(q_grid), N, N))
    for i in range(N):
        for j in range(i, N):
            minus_Pi_on_shell_fv_ij = -Pi_on_shell_fv_q(q_grid, kappa_i[i]**2, kappa_i[j]**2)
            minus_Pi_on_shell_fv_matrix[:, i, j] = minus_Pi_on_shell_fv_ij
            minus_Pi_on_shell_fv_matrix[:, j, i] = minus_Pi_on_shell_fv_ij
    # (nq, N, N)
    integrand_matrix = q_grid[:, None, None]**2 * Utilde_matrix_q * minus_Pi_on_shell_fv_matrix
    G1_ren_on_shell_addback_matrix = np.empty((len(r_grid), N, N))
    # the q integral at every radius; 1/(4 pi^2 r) times the 1/(16 pi^2) in
    # -Pi_on_shell_fv is the 1/(64 pi^4 r) of the equation
    for k, r in enumerate(r_grid):
        G1_ren_on_shell_addback_matrix[k] = trapezoid(
            j1(q_grid * r)[:, None, None] * integrand_matrix, q_grid, axis=0) / (4.0 * np.pi**2 * r)
    return G1_ren_on_shell_addback_matrix


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_greensfct_cli(ap)
    ap.add_argument('--n-max', type=int, default=None,
                    help='wave cutoff n_max of the sum (default: the n_max '
                         'of the run, from band_cutoffs_<tag>.npz)')
    args = ap.parse_args()

    bounce_npz = resolve_bounce(args)
    background, engine = background_and_engine(bounce_npz)
    check_cli(args, background)
    n_max = (args.n_max if args.n_max is not None
             else read_n_max(args.data_dir, args.tag, bounce_npz))
    r_grid = radial_grid(engine, args.n_r)
    nr, N = len(r_grid), engine.N
    kappa_i = engine.kappa(args.s2)       # kappa_i = sqrt(m_i^2 + s2)

    print(f'[GF-ADDON] renormalized (on-shell) coincident G(x, x, s2):  s2={args.s2:g}  '
          f'n_max={n_max}  N={N}')

    # the sum over the partial waves of G^(k>=2)_n(r, r, s2): every wave without its two
    # subtractionwaves (dyson_geq2: the Dyson orders k >= 2 in U_int); the waves
    # n = 0..n_max are solved together (solve_waves: entry n is the wave n)
    G_dyson_geq2_matrix = np.zeros((nr, N, N))
    for n, branch_objects in enumerate(solve_waves(engine, range(n_max + 1), args.s2, r_grid)):
        deg_weight = (n + 1)**2 / (2.0 * np.pi**2)
        _, G_n_matrix_coinc_dyson_geq2 = coincident_wave(engine, branch_objects, r_grid)
        G_dyson_geq2_matrix += deg_weight * G_n_matrix_coinc_dyson_geq2

    # the finite addback term, once in x-space: the on-shell renormalized first Dyson
    # term.  The on-shell renormalized zeroth Dyson term is zero: nothing is added for it
    print('[GF-ADDON] computing the finite addback term G1_ren_on_shell_addback_matrix '
          '(q integral) ...')
    G1_ren_on_shell_addback_matrix = G1_ren_on_shell_matrix(
        r_grid, background['R'], background['U_int_matrix'], background['m2'], kappa_i)

    G_ren_on_shell_matrix = G1_ren_on_shell_addback_matrix + G_dyson_geq2_matrix

    out = (f'greensfct_coincident_renorm_on_shell_v2_{args.tag}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                r_grid=r_grid, G_ren_on_shell_matrix=G_ren_on_shell_matrix,
                G1_ren_on_shell_addback_matrix=G1_ren_on_shell_addback_matrix,
                G_dyson_geq2_matrix=G_dyson_geq2_matrix,
                n_max=n_max, s2=args.s2)


if __name__ == '__main__':
    main()
