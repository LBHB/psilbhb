# Generates main-icon.png and main-icon.ico. Run from anywhere:
#   python make_icon.py
#
# The frame, palette and output sizes come from psi.launcher.icons, shared with
# the other psi programs (pip install psiexperiment[icons]). Only the motif is
# drawn here: the LBHB logo's coiled signal running past an ear
# (https://hearingbrain.org/lbhb_logo_small.jpg). The logo's arrows are left
# out, since they blur into the coil at 16x16.
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch

from psi.launcher.icons import FILL, FOREGROUND, TRACE_WIDTH, make_icon


HERE = Path(__file__).parent

#: Width of the ear's outline, in points. Heavier than the coil, so the ear
#: still reads as a shape behind it at small sizes.
EAR_WIDTH = 7


def ear_path():
    '''
    Outline of an ear facing left, as in the logo: the rim, running from the
    front of the helix over the top and down the back to the lobe, and the
    antihelix inside it. In data units (the icon spans -14 to 14).
    '''
    M, C = MPath.MOVETO, MPath.CURVE4
    rim = [
        ((-6.5, 5), M),
        ((-7, 12), C), ((3, 14), C), ((7, 9), C),
        ((10, 5), C), ((8, -1), C), ((5.5, -4), C),
        ((3.5, -6.5), C), ((5, -11.5), C), ((0.5, -11.5), C),
        ((-2.5, -11.5), C), ((-3, -8.5), C), ((-3, -7.5), C),
    ]
    antihelix = [
        ((-2.5, 5.5), M),
        ((-2, 9), C), ((3.5, 9), C), ((3.5, 4.5), C),
        ((3.5, 2), C), ((1.5, 0.5), C), ((0.5, -1), C),
    ]
    vertices, codes = zip(*(rim + antihelix))
    return MPath(vertices, codes)


def coil(x0=-16, x1=16, loops=5, radius=2.6):
    '''
    The logo's coiled signal: a looping trochoid from `x0` to `x1`.

    It starts and ends beyond the edges of the icon, so it runs under the
    frame rather than ending in a visible cap. Few enough loops that each
    stays open at 32x32.
    '''
    s = np.linspace(0, 2 * np.pi * loops, 2000)
    step = (x1 - x0) / s[-1]
    x = x0 + step * s - radius * np.sin(s)
    y = radius * np.cos(s)
    return x, y


def draw(ax):
    ax.add_patch(PathPatch(ear_path(), facecolor='none', edgecolor=FILL,
                           linewidth=EAR_WIDTH, capstyle='round', zorder=2))
    x, y = coil()
    ax.plot(x, y, color=FOREGROUND, linewidth=TRACE_WIDTH,
            solid_capstyle='round', zorder=3)


if __name__ == '__main__':
    # Both ranges are the same length so the ear keeps its shape.
    make_icon(draw, HERE / 'main-icon.png', HERE / 'main-icon.ico',
              xlim=(-14, 14), ylim=(-14, 14))
