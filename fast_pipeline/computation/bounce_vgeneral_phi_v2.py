"""bounce_vgeneral_phi_v2.py -- stage 0: the vacua of the potential V, and the bounce phi_b(r)
between two of them.  Without --pair the vacua are listed and stored, and the program ends.  They
are ordered by their height in the inverted potential -V, vacua of equal height by their position:
TV, the true vacuum, is the first, FV, the false vacuum, the last, and M0, M1, ... are those between
them.  With --pair <false>_<true>, for example M1_TV, six steps follow:
    1. the potential in the primed field space frame of the false vacuum of this bounce,
           phi = phi_fv + L phi',   V'(phi') = V(phi) - V(phi_fv);
       the guard MASSES stops the run if one of its masses m_i is too large or too small a number;
    2. the CT-bounce of the package CosmoTransitions;
    3. the polished bounce, its action S_E and its wall radius r_w;
    4. the interaction Hessian  [U_int(r)]_ij = [H'(phi_b(r))]_ij - m_i^2 delta_ij;
    5. the guard JUMP-CONDITION, which stops the run if the masses are too different for a bubble of
       this size;
    6. the dangerous mode eigenvalues omega2_00 and omega2_10.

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
from scipy.integrate import simpson

from bounce_polish_vgeneral_phi_v2 import polished_bounce, wall_radius
from dangerous_mode_eigenvalues_vgeneral_phi_v2 import dangerous_mode_eigenvalues
from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import save_result, standard_parser
from potential_vgeneral_phi_v2 import Potential, PrimedPotential, find_vacua, monomials

# the relative tolerance of the profile of the CT-bounce, small enough for a thin bubble wall
CT_PHITOL = 1e-8
# the guard MASSES stops the run if a mass m_i of the false vacuum is smaller than MASS_MIN, or if
# it is MASS_MAX or larger
MASS_MIN, MASS_MAX = 0.001, 1000.0
# the guard JUMP-CONDITION stops the run if the error of the jump condition is larger than this
JUMP_CONDITION_MAX = 1e-7


def read_potential(fields, couplings):
    """The Potential of the options --fields 'x,y' and --couplings 'x2=-2,x4=1,...'."""
    fields = fields.split(',')
    if len(set(fields)) < len(fields) or not set(fields) <= set('abdefghijklmnopqrstuvwxyz'):
        raise SystemExit('[ABORT FIELDS] The run stopped because: --fields needs different single '
                         'lowercase letters except c (the constant term), for example x,y')
    c = dict.fromkeys(monomials(fields), 0.0)              # a monomial that is not named: 0
    try:
        for term in couplings.split(','):
            name, value = term.split('=')
            c[name] += float(value)
    except (KeyError, ValueError):                         # no such monomial, or no number
        raise SystemExit(f"[ABORT COUPLINGS] The run stopped because: --couplings needs "
                         f"name=value,name=value,... without spaces, with these names:\n"
                         f"{', '.join(c)}")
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
            f'[ABORT CT-BOUNCE] The run stopped because: CosmoTransitions found no bounce between '
            f'these two vacua ({error}).\nPossible causes: another vacuum lies between them, or '
            f'the bubble wall is very thin.  Another pair of vacua can still have a bounce.')
    return ct.profile1D.R, ct.Phi


def assert_masses(m_i):
    """GUARD MASSES: stops the run if a mass m_i of the false vacuum is too large or too small a
    number for the tadpole addback A1_fin.  Its radial tail needs the linear term of
        [H'(x)]_ii = m_i^2 + linear term + quadratic term,
    with x_j = Int_{r_max}^inf dr r^3 phi^b_j(r), which is proportional to 1/m^3.  Compared with the
    linear term, m_i^2 grows like m^4 and the quadratic term like 1/m^4.  The computer stores 16
    digits of a number: next to a number that is 10^16 times larger nothing is left."""
    if m_i.max() >= MASS_MAX:
        mass, limit = f'maximum mass is m_i = {m_i.max():.6g}', f'{MASS_MAX:g} or larger'
        unit = 'larger mass unit, for example TeV instead of GeV'
    elif m_i.min() < MASS_MIN:
        mass, limit = f'minimum mass is m_i = {m_i.min():.6g}', f'smaller than {MASS_MIN:g}'
        unit = 'smaller mass unit, for example GeV instead of TeV'
    else:
        return
    raise SystemExit(f"""\
[ABORT MASSES] The run stopped because: the {mass}.
If a mass is {limit}, the tadpole addback A1_fin loses digits, and ln D is not accurate.
Give the couplings in a {unit}.""")


def assert_jump_condition(engine, R, H_b_matrix):
    """GUARD JUMP-CONDITION: stops the run if the masses are too different for this bubble.
    engine: the h-ODE engine of the bounce; R: its radial grid; H_b_matrix: the Hessian along the
    bounce, (radii, N, N).
    The basisfunctions phi^-_{ia} = B^-_i (delta_ia + h^-_{ia}) grow with r like exp{Int dr m}, each
    with its own mass m.  From r = 0 to r_max the one of the largest mass becomes larger than the
    one of the smallest mass by up to the factor
        exp{Int_0^{r_max} dr [m_heavy(r) - m_light(r)]},
    where m_heavy(r) and m_light(r) are the largest and the smallest of these masses: the m_i of the
    false vacuum and the masses along the bounce at the radius r.  Coupled fields mix the two, and
    the computer stores 16 digits of a number: of a light part next to a heavy one that is 10^16
    times larger nothing is left.  Then C^-1 is wrong, and the Green's function violates its jump
    condition.  It is tested at n = 2 and s2 = 0: the masses matter most at small n and s2, and
    n = 2 is the smallest n without a dangerous mode."""
    # the masses along the bounce, [radius, field]: their squares are the eigenvalues of the
    # Hessian; a negative eigenvalue counts as the mass 0
    m_b = np.sqrt(np.maximum(np.linalg.eigvalsh(H_b_matrix), 0.0))
    m_i = np.sort(np.sqrt(engine.m2))                              # the masses at the false vacuum
    m_heavy, m_light = np.maximum(m_b[:, -1], m_i[-1]), np.minimum(m_b[:, 0], m_i[0])
    mass_integral = simpson(m_heavy - m_light, x=R)      # Int_0^{r_max} dr (m_heavy - m_light)
    print('masses at the false vacuum:         ' + ', '.join(f'{m:.3g}' for m in m_i))
    print('masses in the centre of the bubble: ' + ', '.join(f'{m:.3g}' for m in m_b[0]))
    print(f'Int_0^r_max dr [m_heavy(r) - m_light(r)] = {mass_integral:.1f}   '
          '(a negative squared mass counts as the mass 0)')
    print("jump condition of the Green's function at n = 2, s2 = 0: ", end='', flush=True)
    try:
        error = engine.jump_condition_error(2, 0.0)
    except np.linalg.LinAlgError:                  # no digits are left: C has no inverse any more
        error = np.inf
    print(f'error {error:.1e} (at most {JUMP_CONDITION_MAX:g})')
    if not error <= JUMP_CONDITION_MAX:
        digits = mass_integral / np.log(10.0)                      # exp(mass_integral) = 10^digits
        raise SystemExit(f"""\
[ABORT JUMP-CONDITION] The run stopped because: the masses of the fields are too different for this
bubble.  The solution of the heaviest field becomes up to 10^{digits:.0f} times larger than the one
of the lightest field.  The computer stores only 16 digits of a number, so too few digits of the
light solution are left, and ln D would be wrong.
Change the couplings so that the masses printed above are closer to each other.  It is enough if
the integral printed above is below about 15.""")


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
    for label, phi, V in zip(labels, positions, V_vacua):
        print(f"{label:6s} {0.0 - V:12.6f}    ({', '.join(f'{phi_a:.6f}' for phi_a in phi)})")
    if len(labels) < 2:
        raise SystemExit('[ABORT VACUA] The run stopped because: V has fewer than two vacua '
                         '(minima at which every field has a mass), so there is no bounce.')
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
        raise SystemExit(f'[ABORT PAIR] The run stopped because: --pair {args.pair} must be '
                         f'<false>_<true>, two vacua of the list above, the true vacuum higher in '
                         f'-V than the false vacuum.')
    false_vac, true_vac = positions[labels.index(false_label)], positions[labels.index(true_label)]

    # ---- steps 1 to 4: the primed frame, the CT-bounce, the polished bounce, U_int along it
    pot_prime = PrimedPotential(potential, false_vac)
    assert_masses(np.sqrt(pot_prime.m2))                               # the guard MASSES
    R_ct, phi_ct = ct_bounce(pot_prime, true_vac)
    R, phi_b, S_E = polished_bounce(R_ct, phi_ct, pot_prime)
    r_w = wall_radius(R, phi_b)
    print(f'bounce {args.pair}: S_E = {S_E:.6f}, r_w = {r_w:.4f}, {len(R)} radii up to r_max = '
          f'{R[-1]:.4f}')
    H_b_matrix = pot_prime.H_matrix(phi_b)
    U_int_matrix = H_b_matrix - np.diag(pot_prime.m2)

    # ---- steps 5 and 6: the guard JUMP-CONDITION, the dangerous mode eigenvalues
    engine = GreensFunction(R, U_int_matrix, pot_prime.m2)
    assert_jump_condition(engine, R, H_b_matrix)
    modes = dangerous_mode_eigenvalues(engine, H_b_matrix)
    print(f"dangerous mode eigenvalues: n = 0: {modes['omega2_0r']}, n = 1: {modes['omega2_1r']}")
    save_result(args.data_dir, 'bounce_data', args.tag or args.pair, **stored,
                pair_name=args.pair, false_vac=false_vac, true_vac=true_vac, m2=pot_prime.m2,
                L_matrix=pot_prime.L_matrix, R=R, phi_b=phi_b,
                phi_b_orig=pot_prime.to_original(phi_b), S_E=S_E, r_w=r_w,
                U_int_matrix=U_int_matrix, **modes)


if __name__ == '__main__':
    main()
