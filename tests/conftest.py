import os
import tempfile

# psilbhb.stim.wav_set calls get_config('PSILBHB_CACHE_ROOT') at import time. psi
# reads settings from the environment before the config file, so point it at
# a throwaway folder. This has to happen before any test module imports
# wav_set, which is why it is done at conftest import rather than in a
# fixture.
os.environ['PSILBHB_CACHE_ROOT'] = tempfile.mkdtemp(prefix='psilbhb-test-cache-')


import numpy as np
import pytest
from scipy.io import wavfile


def pytest_addoption(parser):
    parser.addoption(
        '--update-golden', action='store_true',
        help='Rewrite the golden files (tests/golden) from the current code '
        'instead of checking against them. Review the diff before '
        'committing it.')


@pytest.fixture
def update(request):
    '''
    True to rewrite the golden files rather than check against them.
    '''
    return request.config.getoption('--update-golden')


@pytest.fixture(scope='session', autouse=True)
def app():
    '''
    The workbench tests need the enaml application. Enaml allows only one
    per process.
    '''
    from enaml.qt.qt_application import QtApplication
    from enaml.qt.QtWidgets import QApplication
    return QApplication.instance() or QtApplication()


#: Generated sounds: as many files as the paradigms' saved settings index
#: into (e.g., NFB's fg_range [28, 21] and bg_range [4]).
N_FG = 30
N_BG = 6
SOUND_DURATION = 0.5

#: Backgrounds for NFB-passive (saved bg_range [10, 12, 24]).
N_BG_PASSIVE = 25

#: Vowels, by the names in the lab's vowel folders.
VOWELS = [
    # v5
    '01_AE_106', '02_AE_151', '04_AW_106', '05_AW_151', '07_EE_106',
    '08_EE_151', '10_OO_106', '11_OO_151', '13_EH_106', '14_EH_151',
    # v3
    'EH_106', 'IH_106',
]

#: BigNat sequences.
N_BIGNAT = 56
#: The same rate as the speakers (`harness.FS`), so the sounds are not resampled.
FS = 48000


@pytest.fixture(scope='session')
def sounds(tmp_path_factory):
    '''
    Folders of generated sounds (noise, seeded) standing in for the lab's
    sound libraries.
    '''
    root = tmp_path_factory.mktemp('sounds')
    rng = np.random.default_rng(0)
    folders = {
        'fg': [f'{i:02d}_fg{i:02d}.wav' for i in range(N_FG)],
        'bg': [f'bg{i:02d}.wav' for i in range(N_BG)],
        'prb': ['00_fg00_chimera.wav', '01_other_chimera.wav'],
    }
    fs = FS
    for folder, names in folders.items():
        (root / folder).mkdir()
        for name in names:
            w = rng.normal(scale=0.1, size=int(fs * SOUND_DURATION))
            wavfile.write(root / folder / name, fs,
                          (w * 32767).astype(np.int16))

    # Sounds added for the paradigms tested later. Each set has its own
    # generator so the sounds above (and the NFB golden files made from
    # them) stay the same.
    more = {
        # NFB-passive's saved bg_range goes up to 24.
        'bg': [f'bg{i:02d}.wav' for i in range(N_BG, N_BG_PASSIVE)],
        # VowelSet matches names by prefix: the v5 names (BVP's saved
        # sets) and the v3 names (VOW's saved set, VowelSet's defaults).
        'vowels': [f'{n}.wav' for n in VOWELS],
        # BigNat: BNT's saved fit_range is slice(6, 51).
        'bignat': [f'seq{i:04d}.wav' for i in range(N_BIGNAT)],
    }
    for seed, (folder, names) in enumerate(more.items(), 1):
        rng = np.random.default_rng(seed)
        (root / folder).mkdir(exist_ok=True)
        for name in names:
            w = rng.normal(scale=0.1, size=int(fs * SOUND_DURATION))
            wavfile.write(root / folder / name, fs,
                          (w * 32767).astype(np.int16))
    return root
