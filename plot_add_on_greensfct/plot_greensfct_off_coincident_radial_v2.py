"""plot_greensfct_off_coincident_radial_v2.py -- the entries [G_n(r, r', s2)]_ij of the radial
off-coincident Green's function of one partial wave n at one s2, each as a surface over the two
radii r and r'.  All entries share one scale.  The diagonal entries grow like 1/r^2 along r = r'
towards r = 0: the scale covers at least 99 % of their values, and the rest is cut flat.

READS   bounce_data_<tag>.npz, greensfct_off_coincident_radial_n_<n>_s2_<s2>_<tag>.npz
WRITES  plot_greensfct_off_coincident_radial_v2_<bounce>_n<n>_s2_<s2>_3d_surface.png
"""
import numpy as np

from plot_toolbox_v2 import save, trim_edge
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from greensfct_toolbox_v2 import greensfct_parser
from pipeline_helpers_vgeneral_phi_v2 import load_background, load_result, parse_options


def main():
    args = parse_options(greensfct_parser("the radial off-coincident Green's function", n=True))
    background = load_background(args.data_dir, args.tag)
    radial = load_result(args.data_dir,
                         f'greensfct_off_coincident_radial_n_{args.n}_s2_{args.s2:g}', args.tag)
    k = trim_edge(radial['r_grid'])
    r, G_n_matrix = radial['r_grid'][k:], radial['G_n_matrix'][k:, k:]
    N = len(background['m2'])

    # ---- the common scale: red above 0, blue below 0
    highest = max(np.percentile(np.abs(G_n_matrix[:, :, i, j]), 99 if i == j else 100)
                  for i in range(N) for j in range(N))
    lowest = -highest if G_n_matrix.min() < 0 else 0.0
    color_map, color_scale = plt.get_cmap('RdBu_r'), Normalize(-highest, highest)

    # ---- one surface for every entry; the positions are fractions of the figure
    fig = plt.figure(figsize=(3.725 * N, 3.525 * N))
    r_points, r_prime_points = np.meshgrid(r, r, indexing='ij')
    for i in range(N):
        for j in range(N):
            ax = fig.add_axes([j * 0.92 / N, (N - 1 - i) / N, 0.94 / N, 0.88 / N],
                              projection='3d')
            height = np.clip(G_n_matrix[:, :, i, j], lowest, highest)
            ax.plot_surface(r_points, r_prime_points, height,
                            facecolors=color_map(color_scale(height)), rstride=1, cstride=1,
                            linewidth=0, antialiased=False, shade=False)
            ax.set_zlim(lowest, highest)
            ax.set_zticks([])
            ax.set_xlabel(r'$r$')
            ax.set_ylabel(r"$r'$")
            ax.set_title(rf"$[G_n(r,r')]_{{{i + 1}{j + 1}}}$", y=0.97)
            ax.set_box_aspect(None, zoom=1.1)
            ax.patch.set_visible(False)          # no panel hides the labels of its neighbor

    # ---- the color bar right of the surfaces, the title above them
    top = 1.0 - 0.12 / N
    color_bar = fig.colorbar(plt.cm.ScalarMappable(cmap=color_map, norm=color_scale),
                             cax=fig.add_axes([0.945, top / 2 - 0.36 / N, 0.022, 0.72 / N]),
                             ticks=MaxNLocator(nbins=4))
    color_bar.ax.set_ylim(lowest, highest)
    fig.suptitle(rf"Radial off-coincident Green's function at $n={args.n}$, $s^2={args.s2:g}$",
                 y=top + 0.054 / N, va='bottom')
    # an invisible point: without it the saved picture cuts the lowest labels
    fig.text(0.5, -0.02 / N, '.', alpha=0.0)
    save(fig, background, 'plot_greensfct_off_coincident_radial_v2',
         f'n{args.n}_s2_{args.s2:g}_3d_surface')


if __name__ == '__main__':
    main()
