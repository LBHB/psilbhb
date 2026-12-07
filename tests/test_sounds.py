'''
Finding the sound libraries under PSILBHB_SOUNDS_ROOT (psilbhb.stim.sounds).
'''
from pathlib import Path

from psi import get_config

from psilbhb.stim.sounds import sound_folder
from psilbhb.stim.wav_set import MCWavFileSet


def test_default_root(monkeypatch):
    monkeypatch.delenv('PSILBHB_SOUNDS_ROOT', raising=False)
    assert get_config('PSILBHB_SOUNDS_ROOT') == Path('H:/sounds')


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
