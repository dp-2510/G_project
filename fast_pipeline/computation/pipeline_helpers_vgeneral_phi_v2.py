"""pipeline_helpers_vgeneral_phi_v2.py -- the options --data-dir and --tag of every program, and
the three result files of a run <tag>, each a set of named arrays:
    bounce_data_<tag>.npz          stage 0, the bounce
    G_partial_traces_<tag>.npz     stage 1, the partial traces of the Green's function
    lnD_ren_<tag>.npz              stage 2, the result
"""
import argparse
import glob
import os
import numpy as np

# the default data folder: results/ in the main folder of the pipeline, wherever a program is
# started from
RESULTS_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              'results')


def standard_parser(description):
    """The options of every program: --data-dir and --tag."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--data-dir', default=RESULTS_FOLDER,
                        help='folder of the result files (default: results)')
    parser.add_argument('--tag', default=None,
                        help='name of the run (default: the newest run; for bounce: the pair; '
                             'plot_vacua does not use it)')
    return parser


def parse_options(parser):
    """The options of the command line; without --tag, the run with the newest bounce file."""
    args = parser.parse_args()
    if args.tag is None:
        bounce_files = glob.glob(result_file(args.data_dir, 'bounce_data', '*'))
        if not bounce_files:
            raise SystemExit(f'[ABORT RUN] The run stopped because: there is no bounce file in '
                             f'{args.data_dir}.  Start '
                             'run_vgeneral_phi_v2_production.sh first.')
        newest = os.path.basename(max(bounce_files, key=os.path.getmtime))
        args.tag = newest.removeprefix('bounce_data_').removesuffix('.npz')
    return args


def result_file(data_dir, name, tag):
    """The path of the result file <name>_<tag>.npz."""
    return os.path.join(data_dir, f'{name}_{tag}.npz')


def save_result(data_dir, name, tag, **arrays):
    """Writes the arrays into the result file <name>_<tag>.npz."""
    path = result_file(data_dir, name, tag)
    np.savez(path, **arrays)
    print('wrote', path)


def load_result(data_dir, name, tag):
    """The arrays of the result file <name>_<tag>.npz as a dict {name: array}."""
    path = result_file(data_dir, name, tag)
    if not os.path.isfile(path):
        raise SystemExit(f'[ABORT RUN] The run stopped because: {path} does not exist.  Start the '
                         f'code that writes it first.')
    with np.load(path) as npz:
        return dict(npz)


def load_background(data_dir, tag):
    """The bounce file of stage 0 as a dict, with three quantities that follow from it:
        m_min2         m^2 = min_i m_i^2, the smallest squared mass at the false vacuum
        mu             the renormalization scale mu = sum_i m_i
        U_int3_trace   tr[U_int(r)^3] on the radial grid R"""
    background = load_result(data_dir, 'bounce_data', tag)
    m2, U_int_matrix = background['m2'], background['U_int_matrix']
    background['m_min2'] = m2.min()
    background['mu'] = np.sqrt(m2).sum()
    background['U_int3_trace'] = np.einsum('rij,rjk,rki->r', U_int_matrix, U_int_matrix,
                                           U_int_matrix)
    return background
