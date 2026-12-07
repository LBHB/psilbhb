'''
The microphones the paradigms record and plot (paradigms/behavior/
microphones.py), which depend on the booth's IO.
'''
from types import SimpleNamespace

from psilbhb.paradigms.behavior import microphones


class Controller:
    '''
    The parts of psi's controller plugin the module uses: inputs by name, and
    the analog input channels.
    '''
    def __init__(self, inputs, channels):
        self.inputs = inputs
        self.channels = channels

    def get_input(self, name):
        if name not in self.inputs:
            raise KeyError(name)
        return name

    def get_channels(self, mode, direction, active):
        assert (mode, direction, active) == ('analog', 'input', False)
        return [SimpleNamespace(name=n) for n in self.channels]


# As weasel and badger declare them (config/psi/io, psilbhb.io.rig).
WEASEL = Controller(
    inputs=['microphone', 'microphone_calibration', 'microphone_2',
            'np_contact'],
    channels=['microphone_calibration', 'microphone_2', 'np_contact'],
)
BADGER = Controller(
    inputs=['microphone', 'microphone_calibration', 'np_contact'],
    channels=['microphone_calibration', 'np_contact'],
)


def test_microphone_inputs():
    assert microphones.microphone_inputs(WEASEL) == ['microphone',
                                                     'microphone_2']
    # badger has one microphone, so nothing asks for microphone_2, which psi
    # would fail on.
    assert microphones.microphone_inputs(BADGER) == ['microphone']


def test_microphone_channels():
    assert microphones.microphone_channels(WEASEL) == [
        'microphone_calibration', 'microphone_2']
    assert microphones.microphone_channels(BADGER) == [
        'microphone_calibration']


def test_check_microphones_sets_them_and_rebuilds_plots():
    refreshed = []
    plugins = {
        'psi.controller': BADGER,
        'psi.data': SimpleNamespace(
            _refresh_plots=lambda: refreshed.append(True)),
    }
    workbench = SimpleNamespace(get_plugin=plugins.__getitem__)
    manifest = SimpleNamespace(microphones=[], microphone_channels=[])
    microphones.check_microphones(workbench, manifest)
    assert manifest.microphones == ['microphone']
    assert manifest.microphone_channels == ['microphone_calibration']
    assert refreshed == [True]


def test_a_color_for_each_microphone():
    # The keyboard IO has three microphone channels, and the passive
    # paradigms plot each.
    colors = [microphones.microphone_color(i) for i in range(6)]
    assert colors[:len(microphones.COLORS)] == microphones.COLORS
    assert colors[len(microphones.COLORS)] == microphones.COLORS[0]
