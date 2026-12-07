'''
Finding the sound libraries under PSILBHB_SOUNDS_ROOT (psilbhb.stim.sounds).
'''
from pathlib import Path

import pytest
from psi import get_config

from psilbhb.stim.sounds import sound_folder, wav_files
from psilbhb.stim.wav_set import MCWavFileSet


def test_default_root():
    # The default, not this computer's configured value.
    from psilbhb.config_defaults import DEFAULTS
    assert DEFAULTS['PSILBHB_SOUNDS_ROOT'].default() == Path('H:/sounds')


def test_root_is_configurable(monkeypatch):
    monkeypatch.setenv('PSILBHB_SOUNDS_ROOT', 'E:/sounds')
    assert get_config('PSILBHB_SOUNDS_ROOT') == Path('E:/sounds')


def test_relative_folders_are_under_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv('PSILBHB_SOUNDS_ROOT', str(tmp_path))
    assert sound_folder('backgrounds/v3') == tmp_path / 'backgrounds' / 'v3'
    assert sound_folder(r'BigNat\v2') == tmp_path / 'BigNat' / 'v2'


def test_absolute_folders_are_kept(monkeypatch, tmp_path):
    monkeypatch.setenv('PSILBHB_SOUNDS_ROOT', 'H:/sounds')
    assert sound_folder(tmp_path / 'fg') == tmp_path / 'fg'
    assert sound_folder('e:/sounds/fg') == Path('e:/sounds/fg')


def test_empty_folder_is_kept():
    # FgBgSet's prb_bg_path when there are no probes.
    assert sound_folder('') == ''


def test_wav_file_set_finds_sounds_under_the_root(monkeypatch, sounds):
    monkeypatch.setenv('PSILBHB_SOUNDS_ROOT', str(sounds))
    relative = MCWavFileSet(path='fg', fs=48000, fit_range=-1)
    absolute = MCWavFileSet(path=sounds / 'fg', fs=48000, fit_range=-1)
    assert relative.filenames
    assert relative.filenames == absolute.filenames


def test_missing_folder_is_named(monkeypatch, tmp_path):
    monkeypatch.setenv('PSILBHB_SOUNDS_ROOT', str(tmp_path))
    with pytest.raises(FileNotFoundError) as e:
        MCWavFileSet(path='backgrounds/v3', fs=48000, fit_range=-1)
    mesg = str(e.value)
    assert str(tmp_path / 'backgrounds' / 'v3') in mesg
    assert 'does not exist' in mesg
    assert 'PSILBHB_SOUNDS_ROOT' in mesg


def test_empty_folder_is_named(monkeypatch, tmp_path):
    monkeypatch.setenv('PSILBHB_SOUNDS_ROOT', str(tmp_path))
    (tmp_path / 'fg').mkdir()
    with pytest.raises(FileNotFoundError, match='has no .wav files'):
        wav_files('fg')


def test_legacy_folder_points_to_the_update_script():
    with pytest.raises(FileNotFoundError, match='update_preferences'):
        wav_files('q:/sounds/backgrounds/v3')


def test_no_folder():
    with pytest.raises(FileNotFoundError, match='No sound folder'):
        wav_files('')


def test_bignat_names_missing_folder(monkeypatch, tmp_path):
    # The NTD background (BigNaturalSequence token).
    from psilbhb.stim.bignat import BigNaturalSequenceFactory
    monkeypatch.setenv('PSILBHB_SOUNDS_ROOT', str(tmp_path))
    with pytest.raises(FileNotFoundError, match='does not exist'):
        BigNaturalSequenceFactory(fs=48000, path='BigNat/v2', level=60,
                                  fit_range=slice(0, 2), test_range=slice(0))
