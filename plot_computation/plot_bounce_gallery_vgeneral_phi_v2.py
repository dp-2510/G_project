"""plot_bounce_gallery_vgeneral_phi_v2.py -- the two pictures of the bounce of a run.
Profiles: the bounce phi'_i(r) in the primed field space frame, where the false vacuum is phi' = 0
and phi'_1 is the heaviest field component.
Potential, for two or three fields, in the original frame (phi_1, phi_2, ... are the fields in the
order of --fields, V is drawn without its constant term): for two fields the surface V with the
path of the bounce (red), and the same path in the landscape -V; for three fields the path,
colored by V.
A bounce without exactly one eigenvalue omega2 <= 0 in n = 0 and one in n = 1 is drawn dashed:
stage 1 stops for it.

READS   bounce_data_<tag>.npz
WRITES  plot_bounce_gallery_vgeneral_phi_v2_<bounce>_profiles.png and, for two or three fields,
        plot_bounce_gallery_vgeneral_phi_v2_<bounce>_potential.png
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import DOTTED_LINE_WIDTH, save
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import load_background, parse_options, standard_parser
from potential_vgeneral_phi_v2 import Potential

VACUUM_DOT_AREA = 60.0                    # of every vacuum in the picture for two fields


def main():
    args = parse_options(standard_parser('the pictures of the bounce: its profiles and, for two or '
                                         'three fields, its path in field space'))
    bounce = load_background(args.data_dir, args.tag)
    N = len(bounce['fields'])
    V = Potential(bounce['fields'], bounce['params']).V
    R, phi_b, phi_b_orig = bounce['R'], bounce['phi_b'], bounce['phi_b_orig']
    vacuum_labels, vacuum_positions = bounce['vacuum_labels'], bounce['vacuum_positions']
    false_label, true_label = str(bounce['pair_name']).split('_')
    one_negative_mode = len(bounce['omega2_0r']) == len(bounce['omega2_1r']) == 1
    line_style = '-' if one_negative_mode else '--'
    phi_labels = [rf'\phi_{{{i + 1}}}' for i in range(N)]
    V_label = rf"V({', '.join(phi_labels)})"

    # ---- the profiles, in the primed field space frame
    fig, ax1 = plt.subplots(figsize=(5.6, 4.2))
    for i in range(N):
        ax1.plot(R, phi_b[:, i], line_style, label=rf"${phi_labels[i]}'(r)$")
    ax1.axhline(0.0, color='gray', ls=':', lw=DOTTED_LINE_WIDTH)
    if N == 1:
        # the two vacua as dotted lines, the true one at phi' = L^T (phi_tv - phi_fv)
        true_vac_prime = ((bounce['true_vac'] - bounce['false_vac']) @ bounce['L_matrix'])[0]
        ax1.axhline(true_vac_prime, color='gray', ls=':', lw=DOTTED_LINE_WIDTH)
        for height, label in ((0.0, false_label), (true_vac_prime, true_label)):
            ax1.annotate(label, (R[-1], height), ha='right', va='bottom', color='gray')
    ax1.set_xlabel(r'$r$')
    ax1.set_ylabel(r"Bounce profiles $\overline{\phi}'(r)$")
    ax1.grid(True)
    fig.tight_layout()                    # before the legend, which stands outside the axes
    ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
               title=rf'$S_E$ = {float(bounce["S_E"]):.4f}',
               alignment='left', frameon=True, edgecolor='gray')
    save(fig, bounce, 'plot_bounce_gallery', group='bounce_gallery', picture='_profiles', dpi=140)

    # ---- the potential, in the original field space frame
    if N == 2:
        # V on a box that holds the path and all vacua, with a margin of a quarter of its size
        path_and_vacua = np.vstack([phi_b_orig, vacuum_positions])
        box_lo, box_hi = path_and_vacua.min(axis=0), path_and_vacua.max(axis=0)
        margin = 0.25 * np.max(box_hi - box_lo)
        phi_1, phi_2 = np.meshgrid(
            np.linspace(box_lo[0] - margin, box_hi[0] + margin, 160),
            np.linspace(box_lo[1] - margin, box_hi[1] + margin, 160))
        V_grid = V(np.stack([phi_1, phi_2], axis=-1))
        fig = plt.figure(figsize=(8.0, 3.9))
        # left: the surface V; the path is drawn under it, the vacua on top
        ax2 = fig.add_subplot(1, 2, 1, projection='3d')
        ax2.computed_zorder = False
        ax2.plot_surface(phi_1, phi_2, V_grid, cmap='viridis', alpha=0.55,
                         linewidth=0, antialiased=True, zorder=2)
        ax2.plot(phi_b_orig[:, 0], phi_b_orig[:, 1], V(phi_b_orig), 'r' + line_style, zorder=1)
        for label, position, height in zip(vacuum_labels, vacuum_positions, V(vacuum_positions)):
            ax2.scatter(*position, height, c='blue', s=VACUUM_DOT_AREA, zorder=3)
            ax2.text(*position, height, f'  {label}', color='blue')
        ax2.set_xlabel(f'${phi_labels[0]}$')
        ax2.set_ylabel(f'${phi_labels[1]}$')
        ax2.set_zlabel(f'${V_label}$')
        # right: the landscape -V, in which every vacuum is a hilltop
        ax3 = fig.add_subplot(1, 2, 2)
        filled = ax3.contourf(phi_1, phi_2, -V_grid, levels=30, cmap='viridis', alpha=0.75)
        ax3.contour(phi_1, phi_2, -V_grid, levels=30, colors='k', linewidths=0.3, alpha=0.35)
        fig.colorbar(filled, ax=ax3, label=f'$-{V_label}$')
        ax3.plot(phi_b_orig[:, 0], phi_b_orig[:, 1], 'r' + line_style)
        for label, position in zip(vacuum_labels, vacuum_positions):
            ax3.scatter(*position, c='blue', s=VACUUM_DOT_AREA, zorder=5)
            ax3.annotate(label, position, textcoords='offset points', xytext=(6, 6), color='blue')
        ax3.set_xlabel(f'${phi_labels[0]}$')
        ax3.set_ylabel(f'${phi_labels[1]}$')
        fig.tight_layout()
        fig.subplots_adjust(wspace=0.58)                         # room for the label of V
    elif N == 3:
        fig = plt.figure(figsize=(6.8, 5.2))
        ax2 = fig.add_subplot(1, 1, 1, projection='3d')
        path_dots = ax2.scatter(phi_b_orig[:, 0], phi_b_orig[:, 1],
                                phi_b_orig[:, 2], c=V(phi_b_orig), cmap='viridis', s=6)
        ax2.plot(phi_b_orig[:, 0], phi_b_orig[:, 1], phi_b_orig[:, 2], line_style,
                 color='gray', lw=0.8, alpha=0.7)
        fig.colorbar(path_dots, ax=ax2, shrink=0.7, pad=0.12,
                     label=f'Heatmap of ${V_label}$ along the path')
        for label, position in zip(vacuum_labels, vacuum_positions):
            ax2.scatter(*position, c='blue',                     # large: the vacua of the bounce
                        marker='o' if label in (false_label, true_label) else '.')
            ax2.text(*position, f'  {label}', color='blue')
        ax2.set_xlabel(f'${phi_labels[0]}$')
        ax2.set_ylabel(f'${phi_labels[1]}$')
        ax2.set_zlabel(f'${phi_labels[2]}$')
        fig.tight_layout()
    if N in (2, 3):
        save(fig, bounce, 'plot_bounce_gallery', group='bounce_gallery', picture='_potential',
             dpi=140)


if __name__ == '__main__':
    main()
