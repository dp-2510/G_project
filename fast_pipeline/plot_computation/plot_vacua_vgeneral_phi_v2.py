"""plot_vacua_vgeneral_phi_v2.py -- the vacua of the potential in the landscape, the inverted
potential -V, each with its label and its height -V: for one field the curve -V, for two fields a
contour map of -V, for three fields the positions of the vacua, colored by their height.  phi_1,
phi_2, ... are the fields in the order of --fields; V is drawn without its constant term.

READS   vacua_vgeneral_phi_v2.npz (stage 0 without --pair)
WRITES  plot_vacua_vgeneral_phi_v2.png into the data folder
"""
import os

import numpy as np

from plot_common_vgeneral_phi_v2 import save_picture
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import load_result, standard_parser
from potential_vgeneral_phi_v2 import Potential


def main():
    args = standard_parser('the vacua of the potential in the inverted potential -V').parse_args()
    vacua = load_result(args.data_dir, 'vacua', 'vgeneral_phi_v2')
    vacuum_labels, vacuum_positions = vacua['vacuum_labels'], vacua['vacuum_positions']
    V = Potential(vacua['fields'], vacua['params']).V
    N = len(vacua['fields'])
    if N > 3:
        print('no picture of the vacua for more than three fields')
        return

    heights = -V(vacuum_positions)
    vacuum_texts = [f'{label}: {height:.5g}' for label, height in zip(vacuum_labels, heights)]
    phi_labels = [rf'\phi_{{{i + 1}}}' for i in range(N)]
    minus_V_label = rf"-V({', '.join(phi_labels)})"
    # the box that holds all vacua, with a margin of a quarter of its size
    box_lo, box_hi = vacuum_positions.min(axis=0), vacuum_positions.max(axis=0)
    margin = 0.25 * np.max(box_hi - box_lo)
    phi_axes = [np.linspace(box_lo[i] - margin, box_hi[i] + margin, 200) for i in range(N)]

    if N == 1:
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        ax.plot(phi_axes[0], -V(phi_axes[0][:, None]))
        ax.plot(vacuum_positions[:, 0], heights, 'o', color='blue')
        for text, position, height in zip(vacuum_texts, vacuum_positions, heights):
            ax.annotate(text, (position[0], height), textcoords='offset points', xytext=(0, 7),
                        ha='center', color='blue')
        ax.margins(y=0.15)                # room for the label above the highest vacuum
        ax.set_ylabel(f'${minus_V_label}$')
        ax.grid(True)
    elif N == 2:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        phi_1, phi_2 = np.meshgrid(phi_axes[0], phi_axes[1])
        minus_V_grid = -V(np.stack([phi_1, phi_2], axis=-1))
        filled = ax.contourf(phi_1, phi_2, minus_V_grid, levels=30, cmap='viridis', alpha=0.75)
        ax.contour(phi_1, phi_2, minus_V_grid, levels=30, colors='k', linewidths=0.3, alpha=0.35)
        fig.colorbar(filled, ax=ax, label=f'${minus_V_label}$')
        ax.scatter(vacuum_positions[:, 0], vacuum_positions[:, 1], c='blue', s=60.0, zorder=5)
        for text, position in zip(vacuum_texts, vacuum_positions):
            # the label stands on the side of its dot that has more room
            right_half = position[0] > 0.5 * (box_lo[0] + box_hi[0])
            ax.annotate(text, position, textcoords='offset points',
                        xytext=(-6, 6) if right_half else (6, 6),
                        ha='right' if right_half else 'left', color='blue')
        ax.set_ylabel(f'${phi_labels[1]}$')
    else:
        fig = plt.figure(figsize=(6.8, 5.2))
        ax = fig.add_subplot(1, 1, 1, projection='3d')
        dots = ax.scatter(vacuum_positions[:, 0], vacuum_positions[:, 1], vacuum_positions[:, 2],
                          c=heights, cmap='viridis', s=60.0, depthshade=False)
        fig.colorbar(dots, ax=ax, shrink=0.7, pad=0.12,
                     label=f'height ${minus_V_label}$ of the vacuum')
        for text, position in zip(vacuum_texts, vacuum_positions):
            ax.text(*position, f'  {text}', color='blue')
        ax.set_ylabel(f'${phi_labels[1]}$')
        ax.set_zlabel(f'${phi_labels[2]}$')
    ax.set_xlabel(f'${phi_labels[0]}$')
    ax.set_title(f'The vacua: label and height ${minus_V_label}$')
    fig.tight_layout()
    save_picture(fig, os.path.join(args.data_dir, 'plot_vacua_vgeneral_phi_v2.png'))


if __name__ == '__main__':
    main()
