'''
psilbhb's icon (psilbhb/icons), which the celldb launcher shows.
'''
from importlib import resources

from PIL import Image


def test_icon_files_are_shipped():
    icons = resources.files('psilbhb').joinpath('icons')
    with icons.joinpath('main-icon.png').open('rb') as fh:
        assert Image.open(fh).size == (256, 256)
    with icons.joinpath('main-icon.ico').open('rb') as fh:
        sizes = Image.open(fh).info['sizes']
    assert (16, 16) in sizes and (256, 256) in sizes


def test_launcher_loads_the_icon():
    from psi.experiment.util import load_icon
    icon = load_icon('psilbhb', 'icons/main-icon.png')
    assert len(icon.images) == 1
