"""greensfct_coincident_renorm_v2.py -- the renormalized coincident Green's function in position
space at one s2, in dimensional regularization and the MSbar scheme,
    [G_ren(x, x, s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^(k>=2)_n(r, r, s2)]_ij
                           + [G^(0)_ren(s2, mu)]_ij + [G^(1)_ren(r, s2, mu)]_ij.
The sum over the partial waves without the two subtractionwaves is the result of
greensfct_coincident_unrenorm_v2.  The subtractionwaves return as the MSbar values of the first two
Dyson terms, the free coincident Green's function and the tadpole:
    [G^(0)_ren]_ij = delta_ij kappa_i^2/(16 pi^2) [ln(kappa_i^2/mu^2) - 1],
    [G^(1)_ren]_ij = 1/(64 pi^4 r) Int_0^inf dq q^2 J_1(q r) [Utilde(q)]_ij
                                   Int_0^1 dxi ln(Delta_ij/mu^2),
    Delta_ij = xi (1 - xi) q^2 + (1 - xi) kappa_i^2 + xi kappa_j^2,
    kappa_i^2 = m_i^2 + s2,   mu = sum_i m_i,
with Utilde, the Fourier transform of the interaction Hessian, as in the fish addback.  At the first
radii next to r = 0, which the figure leaves out, the result is not accurate.

READS   bounce_data_<tag>.npz, greensfct_coincident_unrenorm_s2_<s2>_<tag>.npz
WRITES  greensfct_coincident_renorm_s2_<s2>_<tag>.npz: r_grid; G_ren_matrix and its three terms
        G_dyson_geq2_matrix, G1_ren_addback_matrix, each [radius, i, j], and
        G0_fv_ren_addback_matrix [i, j]; n_max, mu
"""
import numpy as np
from scipy.special import j1                        # the Bessel function J_1

from greensfct_toolbox_v2 import greensfct_parser, tau_fin_fv
from addback_fish_vgeneral_phi_v2 import Pi_fin_fv, Utilde
from pipeline_helpers_vgeneral_phi_v2 import (load_background, load_result, parse_options,
                                              save_result)


def G1_ren_addback(r_grid, background, kappa2):
    """[G^(1)_ren]_ij on r_grid, [radius, i, j]; the integral over the Feynman parameter xi is
    -16 pi^2 Pi_fin_fv_ij(q^2) of the fish addback."""
    N, mu = len(kappa2), background['mu']
    q, Utilde_matrix = Utilde(background)                                            # [q, i, j]
    J1_qr = j1(np.outer(r_grid, q))                                                  # [radius, q]
    G1_ren_addback_matrix = np.empty((len(r_grid), N, N))
    for i in range(N):
        for j in range(N):
            xi_integral = -16.0 * np.pi**2 * Pi_fin_fv(q, kappa2[i], kappa2[j], mu)
            G1_ren_addback_matrix[:, i, j] = np.trapezoid(
                q**2 * J1_qr * Utilde_matrix[:, i, j] * xi_integral, q) / (64.0 * np.pi**4 * r_grid)
    return G1_ren_addback_matrix


def main():
    args = parse_options(greensfct_parser("the renormalized coincident Green's function"))
    background = load_background(args.data_dir, args.tag)
    unrenorm = load_result(args.data_dir, f'greensfct_coincident_unrenorm_s2_{args.s2:g}', args.tag)
    r_grid, mu = unrenorm['r_grid'], background['mu']
    kappa2 = background['m2'] + args.s2                                              # kappa_i^2

    G_dyson_geq2_matrix = unrenorm['G_dyson_geq2_matrix']
    G0_fv_ren_addback_matrix = np.diag(tau_fin_fv(kappa2, mu))
    G1_ren_addback_matrix = G1_ren_addback(r_grid, background, kappa2)
    G_ren_matrix = G_dyson_geq2_matrix + G0_fv_ren_addback_matrix + G1_ren_addback_matrix

    save_result(args.data_dir, f'greensfct_coincident_renorm_s2_{args.s2:g}', args.tag,
                r_grid=r_grid, G_ren_matrix=G_ren_matrix, G_dyson_geq2_matrix=G_dyson_geq2_matrix,
                G0_fv_ren_addback_matrix=G0_fv_ren_addback_matrix,
                G1_ren_addback_matrix=G1_ren_addback_matrix, n_max=unrenorm['n_max'], mu=mu)


if __name__ == '__main__':
    main()
