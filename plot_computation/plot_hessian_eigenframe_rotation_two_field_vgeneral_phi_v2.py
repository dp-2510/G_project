"""plot_hessian_eigenframe_rotation_two_field_vgeneral_phi_v2.py -- two fields: the rotation of the
eigenvectors of the Hessian H' = H'(phi_b(r)) along the bounce against the axes of the primed field
space frame,
    theta'(r) = 1/2 atan2(2 [H']_12, [H']_11 - [H']_22),    [H']_ij = m_i^2 delta_ij + [U_int]_ij,
    e'^(1)(r) = (cos theta', sin theta'),   e'^(2)(r) = (-sin theta', cos theta'),
with e'^(1) the eigenvector of the larger eigenvalue.  Top: the two eigenvectors as arrows at
N_ARROWS radii.  Bottom: the angle theta'(r) in degrees (90 and -90 are the same direction) and the
wall radius r_w.
Printed: the largest rotation.

READS   bounce_data_<tag>.npz
WRITES  plot_hessian_eigenframe_rotation_two_field_vgeneral_phi_v2_<bounce>.png
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import legend_outside, save
import matplotlib.pyplot as plt
from pipeline_helpers_vgeneral_phi_v2 import load_background, parse_options, standard_parser

N_ARROWS = 36


def main():
    args = parse_options(standard_parser('two fields: the rotation of the eigenvectors of the '
                                         'Hessian along the bounce'))
    background = load_background(args.data_dir, args.tag)
    R, m2, r_w = background['R'], background['m2'], background['r_w']
    if len(m2) != 2:
        print('no picture of the rotation of the eigenvectors: it is one angle for two fields only')
        return
    H_b_matrix = np.diag(m2) + background['U_int_matrix']
    theta = 0.5 * np.arctan2(2.0 * H_b_matrix[:, 0, 1], H_b_matrix[:, 0, 0] - H_b_matrix[:, 1, 1])
    k = np.argmax(np.abs(theta))
    print(f"largest rotation: theta' = {np.degrees(theta[k]):.3f} degrees at r = {R[k]:.4f}")

    fig = plt.figure(figsize=(7.7, 9.0))
    panels = fig.add_gridspec(2, 1, height_ratios=(2.0, 1.0), hspace=0.05)

    # ---- top: the eigenvectors in the (phi'_1, phi'_2) plane, starting on the r axis at the grid
    #      points next to N_ARROWS equally spaced radii
    ax = fig.add_subplot(panels[0], projection='3d')
    arrows = np.searchsorted(R, np.linspace(R[0], R[-1], N_ARROWS))
    r, cos, sin = R[arrows], np.cos(theta[arrows]), np.sin(theta[arrows])
    for color, e_1, e_2, label in (
            ('C0', cos, sin, r"$e'^{(1)}(r) = (\cos\theta', \sin\theta')$"),
            ('C1', -sin, cos, r"$e'^{(2)}(r) = (-\sin\theta', \cos\theta')$")):
        ax.quiver(r, 0, 0, 0, e_1, e_2, color=color, arrow_length_ratio=0.12)
        ax.plot([], [], color=color, label=label)              # the legend entry of the arrows
    ax.set_xlabel('$r$')
    ax.set_ylabel(r"$\phi'_1$")
    ax.set_zlabel(r"$\phi'_2$")
    ax.set_ylim(1.0, -1.0)                                     # phi'_1 points towards the viewer
    ax.set_zlim(-1.0, 1.0)
    legend_outside(ax)

    # ---- bottom: the rotation angle, in a panel of 60 % of the width
    ax = fig.add_subplot(panels[1].subgridspec(1, 3, width_ratios=(0.2, 0.6, 0.2))[1])
    ax.plot(R, np.degrees(theta),
            label=r"$\theta'(r) = \frac{1}{2}\,\mathrm{atan2}(2 [H']_{12},\,"
                  r" [H']_{11} - [H']_{22})$," "\n" r"$H' = H'(\overline{\phi}^{\,b}(r))$")
    ax.axvline(r_w, color='crimson', ls='--', label=rf'$r_w = {r_w:.2f}$')
    ax.set_xlabel('$r$')
    ax.set_ylabel(r"Rotation angle $\theta'(r)$ (degrees)")
    ax.set_ylim(-95.0, 95.0)
    ax.grid(True)
    legend_outside(ax)
    save(fig, background, 'plot_hessian_eigenframe_rotation_two_field')


if __name__ == '__main__':
    main()
