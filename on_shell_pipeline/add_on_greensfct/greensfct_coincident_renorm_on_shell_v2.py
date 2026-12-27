"""greensfct_coincident_renorm_on_shell_v2.py -- the renormalized coincident Green's function in
position space at one s2, in dimensional regularization and the on-shell scheme,
    [G_ren_on_shell(x, x, s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^(k>=2)_n(r, r, s2)]_ij
                                    + [G^(1)_on_shell(r, s2)]_ij.
The sum over the partial waves without the two subtractionwaves is the result of
greensfct_coincident_unrenorm_v2.  The subtractionwaves return as the first two Dyson terms, each
minus its on-shell counterterm, the same loop at zero momentum.  Nothing is left of the zeroth
Dyson term, the free coincident Green's function, because its loop does not depend on the external
momentum.  The first Dyson term, the tadpole, becomes
    [G^(1)_on_shell]_ij = 1/(64 pi^4 r) Int_0^inf dq q^2 J_1(q r) [Utilde(q)]_ij
                                        Int_0^1 dxi ln[Delta_ij(q^2)/Delta_ij(0)],
    Delta_ij(q^2)       = xi (1 - xi) q^2 + (1 - xi) kappa_i^2 + xi kappa_j^2,
    kappa_i^2 = m_i^2 + s2,
with Utilde, the Fourier transform of the interaction Hessian, as in the fish addback.  At the first
radii next to r = 0, which the figure leaves out, the result is not accurate.

READS   bounce_data_<tag>.npz, greensfct_coincident_unrenorm_s2_<s2>_<tag>.npz
WRITES  greensfct_coincident_renorm_on_shell_s2_<s2>_<tag>.npz: r_grid; G_ren_on_shell_matrix and
        its two terms G_dyson_geq2_matrix, G1_ren_on_shell_addback_matrix, each [radius, i, j];
        n_max
"""
import numpy as np
from scipy.special import j1                        # the Bessel function J_1

from greensfct_toolbox_v2 import greensfct_parser
from addback_fish_on_shell_vgeneral_phi_v2 import Pi_on_shell_fv, Utilde
from pipeline_helpers_vgeneral_phi_v2 import (load_background, load_result, parse_options,
                                              save_result)


def G1_ren_on_shell_addback(r_grid, background, kappa2):
    """[G^(1)_on_shell]_ij on r_grid, [radius, i, j]; the integral over the Feynman parameter xi is
    -16 pi^2 Pi_on_shell_fv_ij(q^2) of the fish addback."""
    N = len(kappa2)
    q, Utilde_matrix = Utilde(background)                                            # [q, i, j]
    J1_qr = j1(np.outer(r_grid, q))                                                  # [radius, q]
    G1_ren_on_shell_addback_matrix = np.empty((len(r_grid), N, N))
    for i in range(N):
        for j in range(N):
            xi_integral = -16.0 * np.pi**2 * Pi_on_shell_fv(q, kappa2[i], kappa2[j])
            G1_ren_on_shell_addback_matrix[:, i, j] = np.trapezoid(
                q**2 * J1_qr * Utilde_matrix[:, i, j] * xi_integral, q) / (64.0 * np.pi**4 * r_grid)
    return G1_ren_on_shell_addback_matrix


def main():
    args = parse_options(greensfct_parser("the renormalized coincident Green's function"))
    background = load_background(args.data_dir, args.tag)
    unrenorm = load_result(args.data_dir, f'greensfct_coincident_unrenorm_s2_{args.s2:g}', args.tag)
    r_grid, kappa2 = unrenorm['r_grid'], background['m2'] + args.s2                  # kappa_i^2

    G_dyson_geq2_matrix = unrenorm['G_dyson_geq2_matrix']
    G1_ren_on_shell_addback_matrix = G1_ren_on_shell_addback(r_grid, background, kappa2)
    G_ren_on_shell_matrix = G_dyson_geq2_matrix + G1_ren_on_shell_addback_matrix

    save_result(args.data_dir, f'greensfct_coincident_renorm_on_shell_s2_{args.s2:g}', args.tag,
                r_grid=r_grid, G_ren_on_shell_matrix=G_ren_on_shell_matrix,
                G_dyson_geq2_matrix=G_dyson_geq2_matrix,
                G1_ren_on_shell_addback_matrix=G1_ren_on_shell_addback_matrix,
                n_max=unrenorm['n_max'])


if __name__ == '__main__':
    main()
