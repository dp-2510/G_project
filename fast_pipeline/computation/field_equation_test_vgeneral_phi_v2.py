"""field_equation_test_vgeneral_phi_v2.py -- the field equation test: how well does a bounce
phi_b(r) satisfy the radial equation of motion in the primed field space frame,
    d^2phi^b_i/dr^2 + (3/r) dphi^b_i/dr = dV'/dphi'_i,        i = 1, ..., N ?
At every radius each of the three terms is a vector in field space.  The remainder, left side minus
right side, is zero for the exact bounce.  The violation of the equation at the radius r is the
length of the remainder divided by the length of the longest of the three terms.
"""
import numpy as np
from scipy.interpolate import make_interp_spline


def largest_violation(R, phi_b, pot_prime):
    """The largest violation of the equation by the bounce phi_b, (radii, N), on the radii R."""
    phi_curve = make_interp_spline(R, phi_b, k=5)        # a smooth curve through the stored values
    r, phi_b = R[1:-1], phi_b[1:-1]
    acceleration = phi_curve(r, 2)                       # d^2phi_b/dr^2
    friction = 3.0 / r[:, None] * phi_curve(r, 1)        # (3/r) dphi_b/dr
    force = pot_prime.dV(phi_b)                          # dV'/dphi'
    remainder = np.linalg.norm(acceleration + friction - force, axis=1)
    longest = np.max([np.linalg.norm(term, axis=1) for term in (acceleration, friction, force)],
                     axis=0)
    moving = longest > 1e-6 * longest.max()              # elsewhere the field rests in a vacuum
    return (remainder[moving] / longest[moving]).max()
