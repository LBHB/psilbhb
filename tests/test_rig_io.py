'''
The booths' IO manifests (config/psi/io), built on psilbhb.io.rig.

They are loaded, not run: no NI-DAQ is needed. Where the NI-DAQmx driver is
not installed, PyDAQmx is replaced by a stand-in so the manifests can be
built.
'''
import sys
from pathlib import Path
from unittest import mock

import pytest
from enaml.core.declarative import Declarative

from psi.application import load_io_manifest

IO_DIR = Path(__file__).parents[1] / 'src' / 'psilbhb' / 'config' / 'psi' / 'io'

#: The NI-DAQ setups. weasel_inear is left out: it loads the in-ear
#: calibrations from cftscal as it is built.
RIGS = ['badger', 'weasel', 'weasel_NTD', 'weasel_NTD_reversed',
        'weasel_back_reversed', 'weasel_gonogo']


def load_io(name):
    '''
    Build the IO manifest config/psi/io/<name>.enaml, and initialize it as
    psi's workbench does when it registers it (which expands, e.g., the IR
    sensors' `Conditional` blocks).
    '''
    try:
        import PyDAQmx  # noqa: F401
    except Exception:
        sys.modules['PyDAQmx'] = mock.MagicMock()
    manifest = load_io_manifest(str(IO_DIR / f'{name}.enaml'))()
    manifest.initialize()
    return manifest


def io_objects(manifest):
    '''
    Everything the manifest declares for psi.controller.io, at any depth.
    '''
    def walk(obj):
        for child in obj.children:
            if isinstance(child, Declarative):
                yield child
                yield from walk(child)
    for extension in manifest.extensions:
        if extension.point == 'psi.controller.io':
            yield from walk(extension)


def io_names(manifest):
    '''
    The names of the manifest's channels, inputs and outputs (not engines),
    which the paradigms look things up by.
    '''
    from psi.controller.engine import Engine
    return {o.name for o in io_objects(manifest)
            if getattr(o, 'name', '') and not isinstance(o, Engine)}


def channels(manifest):
    from psi.controller.channel import Channel
    return {o.name: o for o in io_objects(manifest) if isinstance(o, Channel)}


@pytest.mark.parametrize('rig', RIGS)
def test_has_what_every_booth_has(rig):
    names = io_names(load_io(rig))
    for name in ['speaker_1', 'speaker_2', 'speaker_1_monitor',
                 'sync_monitor', 'sync_trigger',
                 'water_dispense_1', 'water_dispense_2', 'room_light',
                 'reward_contact', 'np_contact', 'spout_contact_1',
                 'spout_contact_2', 'microphone']:
        assert name in names


@pytest.mark.parametrize('rig, has_second', [
    ('badger', False),
    ('weasel', True),
    ('weasel_back_reversed', False),
])
def test_microphone_2_only_where_there_is_one(rig, has_second):
    # badger and weasel_back_reversed have one microphone. They used to
    # declare it as microphone_2 too, so paradigms recorded it twice.
    assert ('microphone_2' in io_names(load_io(rig))) == has_second


@pytest.mark.parametrize('rig', RIGS)
def test_connects_start_triggers(rig):
    # Every setup with more than one task connects their start triggers
    # before the experiment. weasel_back_reversed never did.
    manifest = load_io(rig)
    actions = [e for e in manifest.extensions
               if e.point == 'psi.controller.actions']
    assert bool(actions) == (rig != 'weasel_back_reversed')


@pytest.mark.parametrize('rig, settings', [
    ('badger', {'reference_clock': '', 'threshold': 2.5,
                'sync_clock': '/Dev1/ao/SampleClock'}),
    ('weasel', {'reference_clock': 'PXI_Clk10', 'threshold': 0.75,
                'sync_clock': '/Dev1/ai/SampleClock'}),
])
def test_booth_settings(rig, settings):
    manifest = load_io(rig)
    found = channels(manifest)
    assert found['speaker_1'].reference_clock == settings['reference_clock']
    assert found['np_contact'].reference_clock == settings['reference_clock']
    assert found['sync_trigger'].sample_clock == settings['sync_clock']
    thresholds = {o.threshold for o in io_objects(manifest)
                  if type(o).__name__ == 'ADC'}
    assert thresholds == {settings['threshold']}


@pytest.mark.parametrize('rig, wiring', [
    ('weasel', {'reward_contact': 'Dev1/ai0', 'np_contact': 'Dev1/ai1',
                'water_dispense_1': 'Dev1/port0/line0',
                'water_dispense_2': 'Dev1/port0/line2'}),
    ('weasel_NTD', {'np_contact': 'Dev1/ai5'}),
    ('weasel_NTD_reversed', {'reward_contact': 'Dev1/ai5',
                             'np_contact': 'Dev1/ai0',
                             'water_dispense_1': 'Dev1/port0/line2',
                             'water_dispense_2': 'Dev1/port0/line0'}),
    ('weasel_gonogo', {'water_dispense_1': 'Dev1/port0/line7'}),
    ('weasel_back_reversed', {'reward_contact': 'Dev1/ai5',
                              'np_contact': 'Dev1/ai0',
                              'spout_contact_1': 'Dev1/ai5',
                              'water_dispense_1': 'Dev1/port0/line7'}),
])
def test_wiring(rig, wiring):
    found = channels(load_io(rig))
    for name, channel in wiring.items():
        assert found[name].channel == channel


@pytest.mark.parametrize('rig, fs', [
    ('weasel', 20e6 / 454),
    ('weasel_back_reversed', 20e6 / 200),
])
def test_sampling_rate(rig, fs):
    # Every hardware-timed channel; the software-timed ones (water valves,
    # room light) have no sampling rate (fs is 0).
    from psi.controller.channel import HardwareMixin
    found = channels(load_io(rig))
    rates = {c.fs for c in found.values() if isinstance(c, HardwareMixin)}
    assert rates == {fs}


def objects_of(manifest, type_name):
    return [o for o in io_objects(manifest) if type(o).__name__ == type_name]


def test_badger_strobes_spout_1_ir():
    # Spout 1's IR sensor (also the go/nogo reward spout's, on ai0) has a
    # strobed emitter, on port0/line4. The other IR sensors are steady.
    manifest = load_io('badger')
    strobed = objects_of(manifest, 'StrobedIRInput')
    assert {o.base_name for o in strobed} == {'spout_contact_1',
                                              'reward_contact'}
    assert {o.frequency for o in strobed} == {500}
    assert {o.name for o in objects_of(manifest, 'ADC')} ==         {'np_contact', 'spout_contact_2'}

    found = channels(manifest)
    assert found['ir_emitter'].channel == '/Dev1/port0/line4'
    assert found['ir_emitter'].sample_clock ==         found['sync_trigger'].sample_clock
    # cftscal's configure_wavegen plays the strobe on ir_emitter_wavegen.
    emitter, = [o for o in io_objects(manifest)
                if getattr(o, 'name', '') == 'ir_emitter_wavegen']
    assert emitter.target_name == 'hw_do::ir_emitter'
    actions = [a for e in manifest.extensions
               if e.point == 'psi.controller.actions' for a in e.children]
    assert any(a.event == 'experiment_prepare' and
               a.command == 'badger.strobe_ir_emitter' for a in actions)

    # The paradigms find the same inputs as on a steady sensor.
    names = io_names(manifest)
    for name in ['spout_contact_1', 'reward_contact']:
        assert {f'{name}_analog', f'{name}_digital'} <= names


@pytest.mark.parametrize('rig', [r for r in RIGS if r != 'badger'])
def test_other_booths_ir_is_steady(rig):
    manifest = load_io(rig)
    assert not objects_of(manifest, 'StrobedIRInput')
    assert 'ir_emitter_wavegen' not in io_names(manifest)
