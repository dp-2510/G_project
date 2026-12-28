"""field_equation_test_vgeneral_phi_v2.py -- the field equation test: how strongly do the CT-bounce,
which CosmoTransitions finds with its default settings, and the polished bounce violate the bounce
equation of motion in the primed field space frame,
    d^2phi^b_i/dr^2 + (3/r) dphi^b_i/dr = dV'/dphi'_i,        i = 1, ..., N ?
At every radius r of a bounce finite differences of the stored values take the place of the
derivatives:
    d^2phi/dr^2 = (-phi(r-2h) + 16 phi(r-h) - 30 phi(r) + 16 phi(r+h) - phi(r+2h))/(12 h^2),
    dphi/dr     = (phi(r-2h) - 8 phi(r-h) + 8 phi(r+h) - phi(r+2h))/(12 h).
rho^(h)_i is the left side of the equation minus its right side.  The error e_i of the finite
differences is proportional to h^4.  So the same calculation with 2h gives e_i, and without e_i the
error rho_i of the bounce itself is left:
    e_i = (rho^(2h)_i - rho^(h)_i)/15,        rho_i = rho^(h)_i - e_i.
The violation is rho_i in percent of the largest term of the same equation:
    violation_i = 100 rho_i / max(|d^2phi^b_i/dr^2|, |(3/r) dphi^b_i/dr|, |dV'/dphi'_i|).

RUN     python test/bounce_test/field_equation_test_vgeneral_phi_v2.py
        (every run of the pipeline does it after stage 0)
READS   bounce_data_<tag>.npz
WRITES  field_equation_test_<tag>.npz: the tested radii and the violation at them, (radii, N), r_ct
        and violation_ct for the CT-bounce, r and violation for the polished bounce
"""
import os
import sys

import numpy as np
from cosmoTransitions import pathDeformation

PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PIPELINE_FOLDER, 'computation'))
from pipeline_helpers_vgeneral_phi_v2 import (load_result, parse_options, save_result,
                                              standard_parser)
from potential_vgeneral_phi_v2 import Potential, PrimedPotential


def field_equation_test(R, phi_b, H, pot_prime, limit=np.inf):
    """The test of the bounce phi_b, (radii, N), on the radii R; H is the distance h at each radius.
    Returns r and violation for all radii r with stored values at r +- h, +- 2h, +- 4h at which
    rho^(h) and rho^(2h) differ by less than `limit` times the largest term."""

    def phi(r):
        """The stored values of the bounce at the radius r; nan if r is not one of the radii R."""
        k = np.argmin(np.abs(R - r))
        return phi_b[k] if abs(R[k] - r) < 1e-9 * R[-1] else np.full(pot_prime.N, np.nan)

    def terms(r, h):
        """The three terms of the equation at the radius r, [term, i]; their sum is rho^(h)_i."""
        acceleration = (-phi(r - 2*h) + 16*phi(r - h) - 30*phi(r)
                        + 16*phi(r + h) - phi(r + 2*h)) / (12*h**2)
        slope = (phi(r - 2*h) - 8*phi(r - h) + 8*phi(r + h) - phi(r + 2*h)) / (12*h)
        return np.array([acceleration, 3/r * slope, -pot_prime.dV(phi(r))])

    test = []
    for r, h in zip(R[1:], H[1:]):                       # not at r = 0, because of the factor 3/r
        terms_h, terms_2h = terms(r, h), terms(r, 2*h)
        rho_h, rho_2h = terms_h.sum(axis=0), terms_2h.sum(axis=0)
        e = (rho_2h - rho_h) / 15
        rho = rho_h - e
        largest = np.abs(terms_h).max(axis=0) + 1e-300      # never 0, also if a field does not move
        if (np.abs(rho_2h - rho_h) < limit * largest).all():              # not true for nan
            test.append((r, 100 * rho / largest))
    return [np.array(column) for column in zip(*test)]


def main():
    args = parse_options(standard_parser('the field equation test of the CT-bounce and of the '
                                         'polished bounce'))
    bounce = load_result(args.data_dir, 'bounce_data', args.tag)
    pot_prime = PrimedPotential(Potential(bounce['fields'], bounce['params']), bounce['false_vac'])

    # the CT-bounce: h is the distance of its radii.  It is joined from several pieces.  Next to a
    # joint the finite differences are not accurate, and rho^(h) and rho^(2h) differ
    first_path = np.array([pot_prime.to_prime(bounce['true_vac']), np.zeros(pot_prime.N)])
    ct = pathDeformation.fullTunneling(first_path, pot_prime.V, pot_prime.dV,
                                       tunneling_init_params={'alpha': 3})      # the 3 of 3/r
    R_ct = ct.profile1D.R
    r_ct, violation_ct = field_equation_test(R_ct, ct.Phi, np.diff(R_ct, append=np.nan), pot_prime,
                                             limit=0.001)

    # the polished bounce: its radii lie closer together, and h is three times their distance,
    # because the rounding error grows like 1/h^2
    R, phi_b = bounce['R'], bounce['phi_b']
    r, violation = field_equation_test(R, phi_b, np.full(len(R), 3 * np.diff(R).max()), pot_prime)

    print('field equation test: the largest violation of the equations i = 1, ..., N in percent')
    for name, largest in (('CT-bounce', np.abs(violation_ct).max(axis=0)),
                          ('polished bounce', np.abs(violation).max(axis=0))):
        print(f"{name:16s} {'  '.join(f'{v:.2g}' for v in largest)}")
    save_result(args.data_dir, 'field_equation_test', args.tag,
                r=r, violation=violation, r_ct=r_ct, violation_ct=violation_ct)


if __name__ == '__main__':
    main()
