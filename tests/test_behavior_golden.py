'''
Golden copies of what the behavior paradigms do now, to catch any change to
the trials an animal gets or to the data they save.

Each session loads a paradigm as psi does (`harness.load_paradigm`): its
plugins, its saved preferences, and the real `BehaviorPlugin` and stimulus
set, with a scripted animal (seeded) doing the trials. For each trial, the
golden copy has:

* what the animal did;
* every event and action, with its time;
* the row sent to the trial log (every column, with its value);
* what was done with the waveforms (when they started, whether they were
  cancelled) and the sync trigger.

The stimulus table (`stim_list`) of each session and the waveforms of a few
stimuli of each paradigm are kept too.

Each paradigm runs with its saved settings and with settings that give it
more stimuli to choose from (more frequencies, distractors and probe
trials), under each repeat mode.

NFB, NFC and the vowel paradigms play the lab's sound libraries. Here they
get folders of generated sounds (the `sounds` fixture in conftest), as many
as their saved settings index into. NFC's continuous background is kept
too (`test_background`).

If a change is intended, rewrite the golden files with
`pytest tests/test_behavior_golden.py --update-golden` and review the diff.
'''
import json
from pathlib import Path

import numpy as np
import pytest

import harness
from psilbhb.util import update_preferences as up


GOLDEN = Path(__file__).parent / 'golden'

N_TRIALS = 60
SEED = 0

#: How often the animal takes each action (see `harness.ACTIONS`), and how
#: often it first pokes too briefly to start the trial.
ACTION_P = {
    'correct': 0.45,
    'incorrect': 0.25,
    'no_response': 0.1,
    'repoke': 0.1,
    'early_np': 0.1,
}
SHORT_POKE_P = 0.1

#: Stimuli kept per paradigm (from its `varied` session).
N_STIMULI = 3

#: Settings for each session, on top of the saved preferences. `{sounds}`
#: is the folder of generated sounds (the `sounds` fixture in conftest).
NFB_SOUNDS = {
    'fg_path': '"{sounds}/fg"',
    'bg_path': '"{sounds}/bg"',
    'prb_bg_path': '"{sounds}/prb"',
}
VOWEL_SOUNDS = {'sound_path': '"{sounds}/vowels"'}
NFC_SOUNDS = {
    'fg_path': '"{sounds}/fg"',
    'bg_path': '"{sounds}/bg"',
    'background_sound_path': '"{sounds}/bignat"',
    'background_duration': '1',
    'background_pre_silence': '0.25',
    'background_post_silence': '0.25',
}
SESSIONS = {
    ('AMF', 'saved'): {},
    ('AMF', 'varied'): {
        'target_frequency': '[1000, 2000]',
        'distractor_offset': '[0, 0.05, 1]',
        'distractor_level': '[0, 60]',
        'switch_channels': 'Yes',
        'reward_ambiguous_frac': 'random 50%',
    },
    ('AMD', 'saved'): {},
    ('AMD', 'varied'): {
        'go_frequency': '[1000, 2000]',
        'distractor_offset': '[0, 0.05]',
        'distractor_level': '[0, 55]',
        'switch_channels': 'Yes',
        'hold_duration': '0.2',
    },
    ('NFB', 'saved'): NFB_SOUNDS,
    ('NFB', 'varied'): {
        **NFB_SOUNDS,
        'prb_bg_range': '[0, 1]',
        'prb_f': '0.25',
        # Probes more than 4 dB from the background are dropped, and
        # FgBgSet divides by zero if none are left.
        'fg_level': '[60, 65]',
    },
    ('VOW', 'saved'): VOWEL_SOUNDS,
    ('VOW', 'varied'): {
        **VOWEL_SOUNDS,
        'target_set': "['01_AE_106', '13_EH_106+07_EE_106']",
        'non_target_set': "['10_OO_106', '07_EE_106+01_AE_106']",
        'catch_set': "['04_AW_106+07_EE_106']",
        'switch_channels': 'Yes',
        'tar_to_cat_ratio': '2',
    },
    # VGN has no saved preferences: its saved session runs on the defaults.
    ('VGN', 'saved'): VOWEL_SOUNDS,
    ('VGN', 'varied'): {
        **VOWEL_SOUNDS,
        'target_set': "['01_AE_106', '13_EH_106']",
        'non_target_set': "['10_OO_106', '07_EE_106']",
        'catch_set': "['04_AW_106']",
        'nogo_attenuation': '10',
        'repeat_count': '1',
    },
    # NFC has no saved preferences either. Its continuous background
    # (BigNat, prefixed background_) plays 1 s sounds rather than its 18 s
    # default so the tests stay quick.
    ('NFC', 'saved'): NFC_SOUNDS,
    ('NFC', 'varied'): {
        **NFC_SOUNDS,
        'fg_range': '[0, 1]',
        'bg_range': '[0, 1]',
        'fg_level': '[55, 65]',
        'bg_level': '[55]',
        'fg_switch_channels': 'True',
        'background_fit_range': 'slice(2, 8)',
        'background_test_range': 'slice(0, 2)',
        'background_test_reps': '2',
    },
}

#: Paradigms with a continuous background, and how much of it is kept.
BACKGROUND_DURATION = 2.5

#: The repeat_incorrect choices, as psilbhb named them (and the golden files
#: still do). The paradigms now use psibehavior's names (see
#: `repeat_label`).
REPEAT_MODES = ['No', 'Early only', 'Yes']


def repeat_label(paradigm, repeat_mode):
    '''
    psibehavior's name of `repeat_mode` (one of REPEAT_MODES) in `paradigm`.
    '''
    if repeat_mode not in up.REPEAT_LABELS:
        return repeat_mode
    one, more = up.REPEAT_LABELS[repeat_mode]
    return one if up.nafc_paradigms()[paradigm] == 1 else more


def session_name(paradigm, variant, repeat_mode=None):
    name = f'{paradigm}-{variant}'
    if repeat_mode is not None:
        name += '-repeat_' + repeat_mode.lower().replace(' ', '_')
    return name


SEQUENCE_PARAMS = [
    pytest.param(p, v, m, id=session_name(p, v, m))
    for p, v in SESSIONS for m in REPEAT_MODES
]
SESSION_PARAMS = [pytest.param(p, v, id=session_name(p, v))
                  for p, v in SESSIONS]


def to_json(value, sounds):
    '''
    `value` as JSON-compatible data that compares equal after a round trip,
    with the folder of generated sounds replaced by `<sounds>`.
    '''
    if isinstance(value, dict):
        return {str(k): to_json(v, sounds) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v, sounds) for v in value]
    if isinstance(value, np.ndarray):
        return to_json(value.tolist(), sounds)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return 'nan'
    if isinstance(value, str):
        return value.replace(sounds.as_posix(), '<sounds>')
    if isinstance(value, slice):
        # e.g., BigNat's fit_range.
        return repr(value)
    if hasattr(value, 'name') and hasattr(value, 'value'):  # Enum
        return f'{type(value).__name__}.{value.name}'
    return value


def load(paradigm, variant, monkeypatch, sounds, repeat_mode=None):
    np.random.seed(SEED)
    parameters = {k: v.format(sounds=sounds.as_posix())
                  for k, v in SESSIONS[paradigm, variant].items()}
    if repeat_mode is not None:
        parameters['repeat_incorrect'] = repeat_label(paradigm, repeat_mode)
    return harness.load_paradigm(paradigm, monkeypatch, parameters)


def run_session(session, n_trials=N_TRIALS):
    '''
    The trials of `session` with the scripted animal, and each trial's
    waveforms.
    '''
    plugin = session.controller
    animal = np.random.default_rng(SEED + 1)
    session.start()
    trials, waveforms = [], []
    for _ in range(n_trials):
        actions = harness.available_actions(plugin)
        p = np.array([ACTION_P[a] for a in actions])
        action = str(animal.choice(actions, p=p / p.sum()))
        short_poke = bool(animal.random() < SHORT_POKE_P)
        n_events = len(plugin.h_actions)
        n_results = len(plugin.h_results)
        trial_waveforms = list(plugin.waveforms)
        sync = plugin.get_output('sync_trigger')
        n_sync = len(sync.triggers)

        harness.run_trial(plugin, action, short_poke)

        results = plugin.h_results[n_results:]
        assert len(results) == 1
        trials.append({
            'action': action,
            'short_poke': short_poke,
            'events': plugin.h_actions[n_events:],
            'log': results[0],
            'waveforms': [{'start': w.actual_ts, 'cancelled': w.cancelled,
                           'ramp_time': w.ramp_time}
                          for w in trial_waveforms],
            'sync': sync.triggers[n_sync:],
        })
        waveforms.append((results[0]['wav_set_idx'],
                          np.stack([w.samples for w in trial_waveforms])))
    return trials, waveforms


def compact(trials, sounds):
    '''
    The trials as JSON, with the trial log columns that have the same value
    on every trial (mostly the settings) kept once.
    '''
    trials = to_json(trials, sounds)
    columns = sorted(trials[0]['log'])
    for t in trials:
        assert sorted(t['log']) == columns, 'trial log columns differ'
    constant = {c: trials[0]['log'][c] for c in columns
                if all(t['log'][c] == trials[0]['log'][c] for t in trials)}
    for t in trials:
        t['log'] = {c: v for c, v in t['log'].items() if c not in constant}
    return {'columns': columns, 'constant': constant, 'trials': trials}


def check_json(path, actual, update):
    if update:
        GOLDEN.mkdir(exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, sort_keys=True) + '\n')
        pytest.skip(f'{path.name} rewritten')
    return json.loads(path.read_text())


@pytest.mark.parametrize('paradigm, variant, repeat_mode', SEQUENCE_PARAMS)
def test_trial_sequence(paradigm, variant, repeat_mode, monkeypatch, sounds,
                        update):
    session = load(paradigm, variant, monkeypatch, sounds, repeat_mode)
    try:
        trials, _ = run_session(session)
    finally:
        session.stop()
    actual = compact(trials, sounds)
    name = session_name(paradigm, variant, repeat_mode)
    golden = check_json(GOLDEN / f'sequence-{name}.json', actual, update)
    assert actual['columns'] == golden['columns']
    assert actual['constant'] == golden['constant']
    assert len(actual['trials']) == len(golden['trials'])
    for i, (a, e) in enumerate(zip(actual['trials'], golden['trials'])):
        assert a == e, f'trial {i + 1}'


@pytest.mark.parametrize('paradigm, variant', SESSION_PARAMS)
def test_stim_list(paradigm, variant, monkeypatch, sounds, update):
    session = load(paradigm, variant, monkeypatch, sounds)
    try:
        wavset = session.controller.wavset
        actual = to_json({
            'class': type(wavset).__name__,
            'stim_list': wavset.stim_list.to_dict('list'),
            'trial_wav_idx': wavset.trial_wav_idx,
        }, sounds)
    finally:
        session.stop()
    path = GOLDEN / f'stim_list-{session_name(paradigm, variant)}.json'
    assert actual == check_json(path, actual, update)


def pick_stimuli(waveforms):
    '''
    The first `N_STIMULI` distinct stimuli played.
    '''
    picked = {}
    for idx, samples in waveforms:
        if idx not in picked and len(picked) < N_STIMULI:
            picked[int(idx)] = samples
    return picked


def assert_samples_equal(actual, expected, label):
    actual = np.asarray(actual, dtype='float32')
    assert actual.shape == expected.shape, label
    scale = max(np.abs(expected).max(), 1e-12)
    np.testing.assert_allclose(actual, expected, rtol=1e-5,
                               atol=1e-6 * scale, err_msg=label)


def check_stimuli(path, picked, update):
    '''
    Compare the stimuli `picked` (wav_set_idx to samples) with the golden
    copy at `path`.
    '''
    if update:
        GOLDEN.mkdir(exist_ok=True)
        np.savez_compressed(
            path, wav_set_idx=np.array(list(picked)), fs=harness.FS,
            **{f'stim_{i}': np.asarray(s, dtype='float32')
               for i, s in enumerate(picked.values())})
        pytest.skip(f'{path.name} rewritten')
    golden = np.load(path)
    assert float(golden['fs']) == harness.FS
    assert list(golden['wav_set_idx']) == list(picked)
    for i, (idx, samples) in enumerate(picked.items()):
        assert_samples_equal(samples, golden[f'stim_{i}'],
                             f'wav_set_idx {idx}')


@pytest.mark.parametrize('paradigm', sorted({p for p, _ in SESSIONS}))
def test_stimuli(paradigm, monkeypatch, sounds, update):
    session = load(paradigm, 'varied', monkeypatch, sounds)
    try:
        _, waveforms = run_session(session, n_trials=20)
    finally:
        session.stop()
    check_stimuli(GOLDEN / f'stimuli-{paradigm}.npz',
                  pick_stimuli(waveforms), update)


def check_background(name, session, sounds, update):
    '''
    Compare the first `BACKGROUND_DURATION` seconds of the session's
    continuous background, and the events it logs, with the golden copies
    (`background-<name>.npz` and `.json`).
    '''
    samples = session.background(BACKGROUND_DURATION)
    assert samples is not None, 'the paradigm has no continuous background'
    logged = to_json(session.controller.h_logged, sounds)
    npz = GOLDEN / f'background-{name}.npz'
    if update:
        np.savez_compressed(npz, fs=harness.FS,
                            samples=samples.astype('float32'))
    expected_logged = check_json(GOLDEN / f'background-{name}.json', logged,
                                 update)
    golden = np.load(npz)
    assert float(golden['fs']) == harness.FS
    assert_samples_equal(samples, golden['samples'], 'background')
    assert logged == expected_logged


@pytest.mark.parametrize('paradigm', ['NFC'])
def test_background(paradigm, monkeypatch, sounds, update):
    '''
    The continuous background, which plays across trials.
    '''
    session = load(paradigm, 'varied', monkeypatch, sounds)
    try:
        check_background(paradigm, session, sounds, update)
    finally:
        session.stop()
