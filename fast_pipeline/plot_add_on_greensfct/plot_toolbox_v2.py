"""plot_toolbox_v2.py -- what the figure codes of the add-on share: the first radius that is drawn,
and the folder and the name of a picture.
"""
import os
import sys

import numpy as np

# a code that imports this file can import the codes of plot_computation/ and add_on_greensfct/, too
PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ('plot_computation', 'add_on_greensfct'):
    sys.path.insert(0, os.path.join(PIPELINE_FOLDER, folder))
from plot_common_vgeneral_phi_v2 import figure_folder, save_picture


def trim_edge(r_grid):
    """The index of the first radius that is drawn, 4 % of r_max: closer to r = 0 the free
    modefunction B^+_i grows like r^-(nu+1) and the Green's function like 1/r^2, and the curves
    would show nothing else."""
    return np.searchsorted(r_grid, 0.04 * r_grid[-1])


def save(fig, background, name, picture):
    """Writes the figure into the figure folder of the bounce, as <name>_<bounce>_<picture>.png."""
    save_picture(fig, os.path.join(figure_folder(background, 'add_on_greensfct'),
                                   f"{name}_{background['pair_name']}_{picture}.png"), dpi=160)
