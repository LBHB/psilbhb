'''
Where the lab's sound libraries are on this computer.

The paradigms' sound folders (e.g., FgBgSet's `fg_path`, VowelSet's and
BigNat's `sound_path`) are relative to `PSILBHB_SOUNDS_ROOT`, so the same
saved settings work on every computer, wherever its copy of the libraries
is. An absolute path is used as it is.
'''
from pathlib import Path
import re

from psi import get_config


#: A sound folder written with the root of the libraries on one of the
#: rigs, e.g. ``h:/sounds/`` or ``E:\sounds\``, as saved settings had before
#: `PSILBHB_SOUNDS_ROOT` (see psilbhb.util.update_preferences).
LEGACY_ROOT = re.compile(r'(?<![\w/\\])[a-z]:[\\/]+sounds[\\/]+', re.IGNORECASE)


def sound_folder(path):
    '''
    The folder `path` names: under `PSILBHB_SOUNDS_ROOT` if it is relative
    (e.g., ``'backgrounds/v3'``), and as it is if absolute.

    An empty path (e.g., FgBgSet's `prb_bg_path` when there are no probes)
    is returned as it is.
    '''
    if not str(path):
        return path
    path = Path(path)
    if path.is_absolute() or path.drive:
        return path
    return Path(get_config('PSILBHB_SOUNDS_ROOT')) / path
