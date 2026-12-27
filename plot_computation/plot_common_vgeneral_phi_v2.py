"""plot_common_vgeneral_phi_v2.py -- what all figure codes share: the sizes and the grid of a
figure, the legend outside the axes, numbers in labels, and the folder and the name of a picture.
"""
import os
import sys
import zlib

import matplotlib
matplotlib.use('Agg')                     # figures are written to files, not shown
import matplotlib.patheffects as patheffects

# a code that imports this file can import the codes of computation/, too
PIPELINE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PIPELINE_FOLDER, 'computation'))
from potential_vgeneral_phi_v2 import monomials

# the grid of every figure: light gray, thick enough to stay visible in a small picture
matplotlib.rcParams.update({'grid.color': '0.72', 'grid.linewidth': 1.3,
                            'grid.alpha': 1.0, 'grid.linestyle': '-'})
# the sizes of the texts and lines of every figure, for \includegraphics[scale=0.69]
matplotlib.rcParams.update({'font.size': 11, 'axes.labelsize': 13,
                            'xtick.labelsize': 11, 'ytick.labelsize': 11,
                            'legend.fontsize': 12, 'legend.title_fontsize': 12,
                            'axes.titlesize': 13, 'figure.titlesize': 13,
                            'lines.linewidth': 1.5})
POINT_SIZE = 4.0                          # of every data point
DOTTED_LINE_WIDTH = 2.2                   # thicker: its dots look lighter than other lines


def tex_number(x):
    """x for a label, with 6 digits: 3.06177 \\times 10^{-12} instead of 3.06177e-12."""
    text = f'{x:.6g}'
    if 'e' not in text:
        return text
    mantissa, exponent = text.split('e')
    return rf'{mantissa} \times 10^{{{int(exponent)}}}'


def legend_outside(ax, where='right', ncol=1, below=-0.17):
    """The legend of ax outside the axes, so that it never covers a curve: to the right of them,
    or below them at the height `below`, in units of the height of the axes."""
    if where == 'right':
        loc, anchor = 'upper left', (1.02, 1.0)
    else:
        loc, anchor = 'upper center', (0.5, below)
    ax.legend(loc=loc, bbox_to_anchor=anchor, borderaxespad=0.0, ncol=ncol)


def figure_folder(background, group):
    """The folder of the figures of one bounce, created if it is missing:
        pictures/pictures_<potential>_<bounce>/<group>/.
    <potential> names the fields and the couplings, x-y_-2x2_-2y2_..., or holds a checksum of
    the couplings if this is longer than 60 characters; potential_and_bounce.txt lists them."""
    fields, params = [str(field) for field in background['fields']], background['params']
    couplings = [(name, c) for name, c in zip(monomials(fields), params) if c != 0.0]
    potential = '-'.join(fields) + '_' + '_'.join(f'{c:g}{name}' for name, c in couplings)
    if len(potential) > 60:
        potential = f'{"-".join(fields)}_{zlib.crc32(params.tobytes())}'
    folder = os.path.join(PIPELINE_FOLDER, 'pictures',
                          f"pictures_{potential}_{background['pair_name']}")
    os.makedirs(os.path.join(folder, group), exist_ok=True)
    with open(os.path.join(folder, 'potential_and_bounce.txt'), 'w') as note:
        note.write(f"fields: {', '.join(fields)}\nbounce: {background['pair_name']}\n"
                   + ''.join(f'{name} = {c:g}\n' for name, c in couplings))
    return os.path.join(folder, group)


def save_picture(fig, path, dpi=150):
    """Writes the figure to path, with slightly thicker titles."""
    for title in [ax.title for ax in fig.axes] + [getattr(fig, '_suptitle', None)]:
        if title is not None and title.get_text():
            title.set_path_effects([patheffects.withStroke(linewidth=0.6,
                                                           foreground=title.get_color())])
    fig.savefig(path, dpi=dpi, bbox_inches='tight')         # 'tight': large enough for the legend
    print('wrote', path)


def save(fig, background, name, group='computation', picture='', dpi=150):
    """Writes the figure into the figure folder of the bounce, as
    <name>_vgeneral_phi_v2_<bounce><picture>.png."""
    save_picture(fig, os.path.join(
        figure_folder(background, group),
        f"{name}_vgeneral_phi_v2_{background['pair_name']}{picture}.png"), dpi)
