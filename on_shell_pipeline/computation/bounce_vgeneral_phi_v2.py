"""bounce_vgeneral_phi_v2.py -- stage 0: the vacua of the potential V, and the bounce phi_b(r)
between two of them.  Without --pair the vacua are listed and stored, and the program ends.  They
are ordered by their height in the inverted potential -V, vacua of equal height by their position:
TV, the true vacuum, is the first, FV, the false vacuum, the last, and M0, M1, ... are those between
them.  With --pair <false>_<true>, for example M1_TV, five steps follow:
    1. the potential in the primed field space frame of the false vacuum of this bounce,
           phi = phi_fv + L phi',   V'(phi') = V(phi) - V(phi_fv);
    2. the CT-bounce of the package CosmoTransitions;
    3. the polished bounce, its action S_E and its wall radius r_w, and the field equation test,
       which shows how accurate the two bounces are;
    4. the interaction Hessian  [U_int(r)]_ij = [H'(phi_b(r))]_ij - m_i^2 delta_ij;
    5. the dangerous mode eigenvalues omega2_00 and omega2_10.

READS   the options --fields and --couplings (the potential), --pair
WRITES  without --pair: vacua_vgeneral_phi_v2.npz, the potential (fields, params) and its vacua
        (vacuum_labels, vacuum_positions);
        with --pair: bounce_data_<tag>.npz, in addition the two vacua of the bounce (pair_name,
        false_vac, true_vac), m2 = m_i^2 and L_matrix, the radial grid R, the bounce phi_b on it
        in the primed and phi_b_orig in the original frame, S_E, r_w, U_int_matrix, and the
        entries of dangerous_mode_eigenvalues
"""
import numpy as np
from cosmoTransitions import pathDeformation

from bounce_polish_vgeneral_phi_v2 import polished_bounce, wall_radius
from dangerous_mode_eigenvalues_vgeneral_phi_v2 import dangerous_mode_eigenvalues
from field_equation_test_vgeneral_phi_v2 import largest_violation
from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import save_result, standard_parser
from potential_vgeneral_phi_v2 import Potential, PrimedPotential, find_vacua, monomials

# the relative tolerance of the profile of the CT-bounce: with the default of CosmoTransitions,
# 1e-4, a thin bubble wall lies too far from its true place for a first guess
CT_PHITOL = 1e-8


def read_potential(fields, couplings):
    """The Potential of the options --fields 'x,y' and --couplings 'x2=-2,x4=1,...'."""
    fields = fields.split(',')
    if len(set(fields)) < len(fields) or not set(fields) <= set('abdefghijklmnopqrstuvwxyz'):
        raise SystemExit('[ABORT FIELDS] --fields needs different single lowercase letters '
                         'except c (the constant term), for example x,y')
    c = dict.fromkeys(monomials(fields), 0.0)              # a monomial that is not named: 0
    try:
        for term in couplings.split(','):
            name, value = term.split('=')
            c[name] += float(value)
    except (KeyError, ValueError):                         # no such monomial, or no number
        raise SystemExit(f"[ABORT COUPLINGS] --couplings needs name=value,name=value,... without "
                         f"spaces, with these names:\n{', '.join(c)}")
    return Potential(fields, list(c.values()))


def ct_bounce(pot_prime, true_vac):
    """The CT-bounce in the primed frame: its radii and the bounce, (radii, N).  CosmoTransitions
    solves the equation of motion along a path in field space, first the straight line between
    the two vacua, and moves the path until the normal force that keeps phi on it is small."""
    first_path = np.array([pot_prime.to_prime(true_vac), np.zeros(pot_prime.N)])
    try:
        ct = pathDeformation.fullTunneling(          # alpha = 3: the friction term (3/r) dphi/dr
            first_path, pot_prime.V, pot_prime.dV, tunneling_init_params={'alpha': 3},
            tunneling_findProfile_params={'phitol': CT_PHITOL})
        assert ct.action > 0.0, f'action {ct.action:.6g}, must be positive'
    except Exception as error:                 # CosmoTransitions stops with errors of many kinds
        raise SystemExit(
            f'[ABORT CT-BOUNCE] CosmoTransitions found no bounce between these two vacua '
            f'({error}).\nUsual causes: another vacuum lies between them, or the bubble wall is '
            f'very thin.  Another pair of vacua can still have a bounce.')
    return ct.profile1D.R, ct.Phi


def main():
    parser = standard_parser('stage 0: the vacua of the potential; with --pair, the bounce between '
                             'two of them and its dangerous mode eigenvalues')
    parser.add_argument('--fields', required=True,
                        help='the scalar fields, single lowercase letters except c, for example '
                             'x,y')
    parser.add_argument('--couplings', required=True,
                        help="the couplings of the monomials of degree <= 4, for example "
                             "'x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1'")
    parser.add_argument('--pair', metavar='FALSE_TRUE',
                        help='the bounce, named by its two vacua: FV_TV, M1_TV, ...')
    args = parser.parse_args()

    # ---- the vacua of the potential
    potential = read_potential(args.fields, args.couplings)
    labels, positions, V_vacua = find_vacua(potential)
    print('The vacua and their heights -V, without the constant term c of V:\n'
          f"vacuum    height -V    position ({', '.join(potential.fields)})")
    for label, phi, V in zip(labels, positions, V_vacua):    # 0.0 - V prints 0, not -0, for V = 0
        print(f"{label:6s} {0.0 - V:12.6f}    ({', '.join(f'{phi_a:.6f}' for phi_a in phi)})")
    if len(labels) < 2:
        raise SystemExit('[ABORT VACUA] V has fewer than two vacua (minima at which every field '
                         'has a mass): there is no bounce.')
    stored = dict(fields=potential.fields, params=potential.params,
                  vacuum_labels=labels, vacuum_positions=positions)
    if args.pair is None:
        save_result(args.data_dir, 'vacua', 'vgeneral_phi_v2', **stored)
        return

    # ---- the two vacua of the bounce
    V_of = dict(zip(labels, V_vacua))
    false_label, _, true_label = args.pair.partition('_')
    if not (false_label in V_of and true_label in V_of
            and V_of[false_label] > V_of[true_label]):
        raise SystemExit(f'[ABORT PAIR] --pair {args.pair} must be <false>_<true>, two vacua of '
                         f'the list above, the true vacuum higher in -V than the false vacuum.')
    false_vac, true_vac = positions[labels.index(false_label)], positions[labels.index(true_label)]

    # ---- steps 1 to 4: the primed frame, the CT-bounce, the polished bounce, U_int along it
    pot_prime = PrimedPotential(potential, false_vac)
    R_ct, phi_ct = ct_bounce(pot_prime, true_vac)
    R, phi_b, S_E = polished_bounce(R_ct, phi_ct, pot_prime)
    r_w = wall_radius(R, phi_b)
    print(f'bounce {args.pair}: S_E = {S_E:.6f}, r_w = {r_w:.4f}, {len(R)} radii up to r_max = '
          f'{R[-1]:.4f}')
    print(f'field equation test, largest violation: CT-bounce '
          f'{largest_violation(R_ct, phi_ct, pot_prime):.1e}, polished bounce '
          f'{largest_violation(R, phi_b, pot_prime):.1e}')
    H_b_matrix = pot_prime.H_matrix(phi_b)
    U_int_matrix = H_b_matrix - np.diag(pot_prime.m2)

    # ---- step 5: the dangerous mode eigenvalues
    engine = GreensFunction(R, U_int_matrix, pot_prime.m2)
    modes = dangerous_mode_eigenvalues(engine, H_b_matrix)
    print(f"dangerous mode eigenvalues: n = 0: {modes['omega2_0r']}, n = 1: {modes['omega2_1r']}")
    save_result(args.data_dir, 'bounce_data', args.tag or args.pair, **stored,
                pair_name=args.pair, false_vac=false_vac, true_vac=true_vac, m2=pot_prime.m2,
                L_matrix=pot_prime.L_matrix, R=R, phi_b=phi_b,
                phi_b_orig=pot_prime.to_original(phi_b), S_E=S_E, r_w=r_w,
                U_int_matrix=U_int_matrix, **modes)


if __name__ == '__main__':
    main()
