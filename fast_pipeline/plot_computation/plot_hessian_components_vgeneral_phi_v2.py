"""plot_hessian_components_vgeneral_phi_v2.py -- the entries of the Hessian in the primed field
space frame along the bounce,
    [H'(phi_b(r))]_ij = m_i^2 delta_ij + [U_int(r)]_ij,    i <= j,
against r, for one or two fields in one panel, for more fields in one panel per entry.  Dotted: the
Hessian at the false vacuum, m_i^2 delta_ij.  Dashed: the radius of the steepest slope of every
bounce profile phi^b_i(r).
Printed: these radii, and the radius at which the cross-coupling [H']_ij, i < j, is strongest.

READS   bounce_data_<tag>.npz
WRITES  plot_hessian_components_vgeneral_phi_v2_<bounce>.png
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import DOTTED_LINE_WIDTH, legend_outside, save
import matplotlib.pyplot as plt
from bounce_polish_vgeneral_phi_v2 import wall_radius
from pipeline_helpers_vgeneral_phi_v2 import load_background, parse_options, standard_parser

WALL_COLORS = ('crimson', 'darkgreen', 'purple', 'saddlebrown', 'teal')    # one per bounce profile


def draw_entry(ax, R, entry, fv_value, label=None):
    """One entry of the Hessian against r and, dotted, its value at the false vacuum."""
    line, = ax.plot(R, entry, label=label)
    ax.axhline(fv_value, color=line.get_color(), ls=':', lw=DOTTED_LINE_WIDTH)
    ax.set_xlabel('$r$')
    ax.grid(True)


def draw_steepest_slopes(ax, r_steepest):
    """The radius of the steepest slope of every bounce profile, dashed."""
    for i, r in r_steepest.items():
        ax.axvline(r, color=WALL_COLORS[i % len(WALL_COLORS)], ls='--',
                   label=rf"steepest slope of $\phi^b_{{{i + 1}}}$")


def label_dotted_lines(ax):
    """The legend entry of the dotted lines: an empty curve with their name."""
    ax.plot([], [], color='0.4', ls=':', lw=DOTTED_LINE_WIDTH,
            label=r"$[H'(\phi^v)]_{ij} = \delta_{ij}\, m_i^2$")


def main():
    args = parse_options(standard_parser('the entries of the Hessian along the bounce'))
    background = load_background(args.data_dir, args.tag)
    R, phi_b, m2 = background['R'], background['phi_b'], background['m2']
    N = len(m2)
    H_fv_matrix = np.diag(m2)
    H_b_matrix = H_fv_matrix + background['U_int_matrix']

    # ---- the radius of the steepest slope of every bounce profile phi^b_i that is not zero
    height = np.abs(phi_b).max(axis=0)
    r_steepest = {i: wall_radius(R, phi_b[:, [i]]) for i in range(N)
                  if height[i] > 1e-8 * height.max()}
    for i, r in r_steepest.items():
        print(f'steepest slope of phi^b_{i + 1} at r = {r:.4f}')
    print(f"steepest slope of the whole bounce at r_w = {background['r_w']:.4f}")

    # ---- the entries i <= j, each with its label, and the strongest cross-coupling
    phi_b_label = ', '.join(rf'\phi^b_{{{i + 1}}}(r)' for i in range(N))
    entries = {(i, j): rf"$[H'({phi_b_label})]_{{{i + 1}{j + 1}}}$"
               for i in range(N) for j in range(i, N)}
    for i, j in entries:
        if i < j:
            k = np.argmax(np.abs(H_b_matrix[:, i, j]))
            print(f"strongest cross-coupling: [H']_{i + 1}{j + 1} = {H_b_matrix[k, i, j]:.6f} "
                  f"at r = {R[k]:.4f}")

    # ---- the figure
    if N <= 2:
        fig, ax = plt.subplots(figsize=(4.8, 3.8))
        for (i, j), label in entries.items():
            draw_entry(ax, R, H_b_matrix[:, i, j], H_fv_matrix[i, j], label)
        label_dotted_lines(ax)
        draw_steepest_slopes(ax, r_steepest)
        ax.set_ylabel(r"Entries of the Hessian $[H'(\overline{\phi}^{\,b}(r))]_{ij}$")
        legend_outside(ax)
    else:
        # the panel of the entry (i, j) stands in row i and column j
        fig, axes = plt.subplots(N, N, figsize=(3.8 * N, 2.8 * N))
        for (i, j), label in entries.items():
            draw_entry(axes[i, j], R, H_b_matrix[:, i, j], H_fv_matrix[i, j])
            draw_steepest_slopes(axes[i, j], r_steepest)
            axes[i, j].set_title(label)
            if i == j:
                axes[i, i].set_ylabel(r"Entry of the Hessian "
                                      r"$[H'(\overline{\phi}^{\,b}(r))]_{ij}$")
            else:
                axes[j, i].set_visible(False)
        label_dotted_lines(axes[0, 0])
        fig.suptitle('The Hessian is symmetric: the empty lower triangle repeats the upper one')
        fig.tight_layout()
        # one legend for all panels, beside them
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper left',
                   bbox_to_anchor=(1.0, 0.98), borderaxespad=0.0)
    save(fig, background, 'plot_hessian_components')


if __name__ == '__main__':
    main()
