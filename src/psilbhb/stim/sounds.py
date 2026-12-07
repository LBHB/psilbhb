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


def wav_files(path):
    '''
    The .wav files in the sound folder `path` (see `sound_folder`), sorted.

    Raises
    ------
    FileNotFoundError
        If the folder does not exist or has no .wav files, saying where it
        was looked for. Otherwise the paradigm failed later, choosing
        sounds from an empty list, with an IndexError.
    '''
    if not str(path):
        raise FileNotFoundError('No sound folder is set.')
    folder = sound_folder(path)
    if folder.is_dir():
        files = sorted(folder.glob('*.wav'))
        if files:
            return files
        problem = 'has no .wav files'
    else:
        problem = 'does not exist'
    mesg = f'Sound folder {folder} {problem}.'
    if LEGACY_ROOT.match(str(path)):
        mesg += (
            f' The setting is {path!r}, a folder on one rig\'s drive. Make it '
            'relative to PSILBHB_SOUNDS_ROOT by running python -m '
            'psilbhb.util.update_preferences on the saved preferences.')
    elif not (Path(path).is_absolute() or Path(path).drive):
        root = get_config('PSILBHB_SOUNDS_ROOT')
        mesg += (
            f' The setting is {path!r}, under PSILBHB_SOUNDS_ROOT ({root}). '
            'If the sound libraries are elsewhere on this computer, run: '
            'psi-config set PSILBHB_SOUNDS_ROOT <folder>')
    raise FileNotFoundError(mesg)
