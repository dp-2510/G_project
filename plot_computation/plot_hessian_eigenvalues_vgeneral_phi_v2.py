"""plot_hessian_eigenvalues_vgeneral_phi_v2.py -- the eigenvalues lambda'^(alpha)(r) of the Hessian
in the primed field space frame along the bounce,
    [H'(phi_b(r))]_ij = m_i^2 delta_ij + [U_int(r)]_ij,
against r, alpha = 1 the largest one.  Horizontal lines: the squared masses m_i^2, the eigenvalues
at the false vacuum.  Vertical line: the wall radius r_w.
Printed: the largest gap between the largest and the smallest eigenvalue.

READS   bounce_data_<tag>.npz
WRITES  plot_hessian_eigenvalues_vgeneral_phi_v2_<bounce>.png
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import DOTTED_LINE_WIDTH, legend_outside, save
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import load_background, parse_options, standard_parser

# the line style and the line width of every squared mass
FV_LINES = (('--', 1.5), (':', DOTTED_LINE_WIDTH), ('-.', 1.5), ((0, (3, 1, 1, 1)), 1.5))


def main():
    args = parse_options(standard_parser('the eigenvalues of the Hessian along the bounce'))
    background = load_background(args.data_dir, args.tag)
    R, m2, r_w = background['R'], background['m2'], background['r_w']
    N = len(m2)
    H_b_matrix = np.diag(m2) + background['U_int_matrix']
    eigenvalues = np.linalg.eigvalsh(H_b_matrix)[:, ::-1]            # [r, alpha], the largest first
    if N > 1:
        gap = eigenvalues[:, 0] - eigenvalues[:, -1]
        k = np.argmax(gap)
        print(f"largest gap: lambda'^(1) - lambda'^({N}) = {gap[k]:.6f} at r = {R[k]:.4f}")

    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for alpha in range(N):
        ax.plot(R, eigenvalues[:, alpha], label=rf"$\lambda'_{{{alpha + 1}}}(r)$")
    for i in range(N):
        style, width = FV_LINES[i % len(FV_LINES)]
        ax.axhline(m2[i], color='k', ls=style, lw=width,
                   label=rf"$m_{{{i + 1}}}'^{{\,2}} = {m2[i]:.4f}$")
    ax.axvline(r_w, color='crimson', ls='--', label=rf'$r_w = {r_w:.2f}$')
    ax.set_xlabel('$r$')
    ax.set_ylabel(r"Eigenvalues of $[H'(\overline{\phi}^{\,b}(r))]_{ij}$")
    ax.grid(True)
    legend_outside(ax)
    save(fig, background, 'plot_hessian_eigenvalues')


if __name__ == '__main__':
    main()
