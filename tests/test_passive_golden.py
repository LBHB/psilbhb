'''
Golden copies of what the passive paradigms (`PassivePlugin`) do now, to
catch any change to the stimuli they play or to the data they save.

Each session loads a paradigm as psi does (`harness.load_paradigm`): its
plugins, its saved preferences, and the real `PassivePlugin` and stimulus
set. A passive trial plays its stimulus and ends when the stimulus has
played; the intertrial interval follows. For each trial, the golden copy has
the row sent to the trial log (every column, with its value), what was done
with the waveforms and the sync trigger. Every event and action, with its
time, is kept as one timeline.

The stimulus table (`stim_list`) of each session and the waveforms of a few
stimuli of each paradigm are kept too, and NFC-passive's continuous
background.

Paradigms with saved preferences run with them. The rest (NFC-passive,
AMD-passive, BNB, BTF, BAM) run on their defaults, widened where the
defaults make only one or two stimuli. Sound folders point at
generated sounds (the `sounds` fixture in conftest), and BigNat plays 1 s
sounds rather than 18 s ones so the tests stay quick.

If a change is intended, rewrite the golden files with
`pytest tests/test_passive_golden.py --update-golden` and review the diff.
'''
import numpy as np
import pytest

import harness
from test_behavior_golden import (
    GOLDEN, N_STIMULI, SEED, check_background, check_json, check_stimuli,
    compact, pick_stimuli, to_json,
)


N_TRIALS = 30

BIGNAT = {
    'duration': '1',
    'pre_silence': '0.25',
    'post_silence': '0.25',
}
FGBG_SOUNDS = {
    'fg_path': '"{sounds}/fg"',
    'bg_path': '"{sounds}/bg"',
}

#: Settings for each paradigm, on top of its saved preferences.
SESSIONS = {
    'NFB-passive': FGBG_SOUNDS,
    # The defaults of NFC-passive, AMD-passive and BAM make one or two
    # stimuli, so these sessions ask for more.
    'NFC-passive': {
        **FGBG_SOUNDS,
        'fg_range': '[0, 1]',
        'bg_range': '[0, 1]',
        'fg_level': '[55, 65]',
        'fg_switch_channels': 'True',
        'background_sound_path': '"{sounds}/bignat"',
        **{'background_' + k: v for k, v in BIGNAT.items()},
        'background_fit_range': 'slice(2, 8)',
        'background_test_range': 'slice(0, 2)',
        'background_test_reps': '2',
    },
    'AMD-passive': {
        'go_frequency': '[1000, 2000]',
        'distractor_offset': '[0, 0.05]',
        'distractor_level': '[0, 55]',
        'switch_channels': 'Yes',
    },
    'FTC': {},
    'FRA': {},
    'BNB': {},
    'BNT': {'sound_path': '"{sounds}/bignat"', **BIGNAT},
    'BLT': {},
    'BTF': {},
    'BAM': {
        'am_rate': '[10, 20]',
        'modulation_depth': '[0, 1]',
        'probe_level': '[-10, 0]',
        'switch_channels': 'Yes',
    },
    'BVP': {'sound_path': '"{sounds}/vowels"'},
}

PARADIGMS = sorted(SESSIONS)


def load(paradigm, monkeypatch, sounds, **extra):
    np.random.seed(SEED)
    parameters = {k: v.format(sounds=sounds.as_posix())
                  for k, v in SESSIONS[paradigm].items()}
    parameters.update(extra)
    return harness.load_paradigm(paradigm, monkeypatch, parameters)


def run_session(session, n_trials=N_TRIALS):
    '''
    The trials of `session`, each trial's waveforms, and every action
    invoked.
    '''
    plugin = session.controller
    assert isinstance(plugin, harness.PassiveHarnessPlugin)
    sync = plugin.get_output('sync_trigger')
    session.start()
    trials, waveforms = [], []
    for _ in range(n_trials):
        trial_waveforms = list(plugin.waveforms)
        n_results = len(plugin.h_results)
        n_sync = len(sync.triggers)

        # The stimulus plays out and the trial ends.
        assert plugin.timer_name == 'trial_duration_elapsed'
        plugin.fire()
        results = plugin.h_results[n_results:]
        assert len(results) == 1
        # The intertrial interval elapses and the next trial starts.
        assert plugin.timer_name == 'iti_duration_elapsed'
        plugin.fire()

        trials.append({
            'log': results[0],
            'waveforms': [{'start': w.actual_ts, 'cancelled': w.cancelled,
                           'ramp_time': w.ramp_time,
                           'samples': len(w.samples)}
                          for w in trial_waveforms],
            'sync': sync.triggers[n_sync:],
        })
        waveforms.append((results[0]['wav_set_idx'],
                          np.stack([w.samples for w in trial_waveforms])))
    return trials, waveforms, list(plugin.h_actions)


@pytest.mark.parametrize('paradigm', PARADIGMS)
def test_trial_sequence(paradigm, monkeypatch, sounds, update):
    session = load(paradigm, monkeypatch, sounds)
    try:
        trials, _, actions = run_session(session)
    finally:
        session.stop()
    actual = compact(trials, sounds)
    actual['actions'] = to_json(actions, sounds)
    golden = check_json(GOLDEN / f'passive-sequence-{paradigm}.json', actual,
                        update)
    assert actual['columns'] == golden['columns']
    assert actual['constant'] == golden['constant']
    assert len(actual['trials']) == len(golden['trials'])
    for i, (a, e) in enumerate(zip(actual['trials'], golden['trials'])):
        assert a == e, f'trial {i + 1}'
    assert actual['actions'] == golden['actions']


@pytest.mark.parametrize('paradigm', PARADIGMS)
def test_stim_list(paradigm, monkeypatch, sounds, update):
    session = load(paradigm, monkeypatch, sounds)
    try:
        wavset = session.controller.wavset
        actual = to_json({
            'class': type(wavset).__name__,
            'stim_list': wavset.stim_list.to_dict('list'),
            'trial_wav_idx': wavset.trial_wav_idx,
        }, sounds)
    finally:
        session.stop()
    path = GOLDEN / f'passive-stim_list-{paradigm}.json'
    assert actual == check_json(path, actual, update)


@pytest.mark.parametrize('paradigm', PARADIGMS)
def test_stimuli(paradigm, monkeypatch, sounds, update):
    session = load(paradigm, monkeypatch, sounds)
    try:
        _, waveforms, _ = run_session(session, n_trials=3 * N_STIMULI)
    finally:
        session.stop()
    check_stimuli(GOLDEN / f'passive-stimuli-{paradigm}.npz',
                  pick_stimuli(waveforms), update)


def test_background(monkeypatch, sounds, update):
    '''
    NFC-passive's continuous background.
    '''
    session = load('NFC-passive', monkeypatch, sounds)
    try:
        check_background('NFC-passive', session, sounds, update)
    finally:
        session.stop()


@pytest.mark.parametrize('paradigm, extra_trials', [
    ('BVP', 0),
    ('AMD-passive', 0),
    # BinauralTone counts its repetitions one trial later than the other
    # sets, so BLT plays one stimulus of the next repetition first.
    ('BLT', 1),
])
def test_experiment_ends_after_trial_reps(paradigm, extra_trials,
                                          monkeypatch, sounds):
    '''
    With one repetition (`trial_reps`), the experiment ends once every
    stimulus has played, and not before.
    '''
    session = load(paradigm, monkeypatch, sounds, trial_reps='1')
    try:
        n = len(session.controller.wavset.stim_list)
        plugin = session.controller
        session.start()
        ended_at = None
        for trial in range(1, n + 3):
            plugin.fire()  # the trial ends
            if ended_at is None and \
                    ('experiment_end', None) in plugin.h_actions:
                ended_at = trial
            plugin.fire()  # the next trial starts
    finally:
        session.stop()
    assert ended_at == n + extra_trials, \
        f'ended after trial {ended_at} of {n}'
