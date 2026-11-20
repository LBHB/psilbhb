'''
Golden copies of what the go/nogo paradigms (behavior_gonogo: NTD-gonogo-np
and NTD-passive) do now, to catch any change to the trials an animal gets or
to the data they save.

Each session loads a paradigm as psi does (`harness.load_paradigm`): its
plugins, its saved preferences and the real go/nogo plugin, with a scripted
animal (seeded) doing the trials. For each trial, the golden copy has what
the animal did, every event and action with its time, and the row sent to
the trial log (every column, with its value, including the target's
settings for the trial).

These paradigms play psi tokens (a tone burst in a BigNat background),
which the outputs generate when the `target.start` action runs. The harness
records actions rather than running them, so the waveforms are not kept:
the target's settings in the trial log stand in for them.

Each paradigm runs with its saved settings and with settings that bring in
the remind and warmup trials and the limits on consecutive nogo trials.

If a change is intended, rewrite the golden files with
`pytest tests/test_gonogo_golden.py --update-golden` and review the diff.
'''
import numpy as np
import pytest

import harness
from harness import DT
from test_behavior_golden import GOLDEN, SEED, check_json, compact

from psilbhb.paradigms.behavior.behavior_gonogo import GoNogoTrialState as S


N_TRIALS = 60

#: How often the animal takes each action, and how often it first pokes too
#: briefly to start the trial (initiated paradigms only).
#:
#: * lick: licks the spout in the response window (a hit on a go trial, a
#:   false alarm on a nogo trial);
#: * withhold: does nothing until the response window ends;
#: * repoke: pokes the nose-poke in the response window (initiated only);
#: * early_lick: licks the spout during the hold.
ACTION_P = {
    'lick': 0.5,
    'withhold': 0.3,
    'repoke': 0.1,
    'early_lick': 0.1,
}
SHORT_POKE_P = 0.1

#: Settings for each session, on top of the saved preferences.
VARIED = {
    'remind_trials': '2',
    'warmup_trials': '3',
    'go_probability': '0.5',
    'min_nogo': '1',
    'max_nogo': '3',
}
SESSIONS = {
    ('NTD-gonogo-np', 'saved'): {},
    ('NTD-gonogo-np', 'varied'): VARIED,
    ('NTD-passive', 'saved'): {},
    ('NTD-passive', 'varied'): VARIED,
}


def load(paradigm, variant, monkeypatch):
    np.random.seed(SEED)
    session = harness.load_paradigm(paradigm, monkeypatch,
                                    SESSIONS[paradigm, variant])
    # The plugin chooses go or nogo with an unseeded generator.
    session.controller.rng = np.random.RandomState(SEED)
    return session


def initiated(plugin):
    return plugin.trial_state in (S.waiting_for_np_start,
                                  S.waiting_for_np_duration)


def run_trial(plugin, action, short_poke=False):
    '''
    Play one trial, starting from the trial waiting to start (for a
    nose-poke, or the hold of a trial that started on its own), with the
    animal doing `action`. Returns when the next trial is waiting to start.
    '''
    trial = plugin.trial
    if plugin.trial_state == S.waiting_for_np_start:
        if short_poke:
            plugin.event('np_start', DT)
            plugin.event('np_end', DT)
            assert plugin.trial_state == S.waiting_for_np_start
        plugin.event('np_start', DT)
        plugin.fire()  # np_duration: the trial starts
        plugin.event('np_end', DT)
    elif plugin.trial_state == S.waiting_for_np_duration:
        # The animal poked to end the last trial and is still poking.
        plugin.fire()
        plugin.event('np_end', DT)
    assert plugin.trial_state == S.waiting_for_hold, plugin.trial_state

    if action == 'early_lick':
        plugin.event('reward_start', DT)
    else:
        plugin.fire()  # hold
        if action == 'lick':
            plugin.event('reward_start', DT)
        elif action == 'repoke':
            plugin.event('np_start', DT)
        elif action == 'withhold':
            plugin.fire()  # response window
        else:
            raise ValueError(action)
    finish_trial(plugin, trial)


def finish_trial(plugin, trial, max_steps=20):
    '''
    Let the trial run out (the animal leaving the spout, and the timeout and
    intertrial interval elapsing) until the next trial is waiting to start.
    '''
    waiting = (S.waiting_for_np_start, S.waiting_for_np_duration,
               S.waiting_for_hold)
    for _ in range(max_steps):
        if plugin.trial > trial and plugin.trial_state in waiting:
            return
        if plugin.h_held:
            plugin.event('reward_end', DT)
        elif plugin.h_timer is not None:
            plugin.fire()
        else:
            raise RuntimeError(f'Trial stuck in {plugin.trial_state}')
    raise RuntimeError(f'Trial did not end ({plugin.trial_state})')


def run_session(session, n_trials=N_TRIALS):
    plugin = session.controller
    animal = np.random.default_rng(SEED + 1)
    session.start()
    trials = []
    for _ in range(n_trials):
        actions = list(ACTION_P)
        is_initiated = initiated(plugin)
        if not is_initiated:
            # Without a nose-poke (NTD-passive), the animal only licks.
            actions.remove('repoke')
        p = np.array([ACTION_P[a] for a in actions])
        action = str(animal.choice(actions, p=p / p.sum()))
        short_poke = bool(animal.random() < SHORT_POKE_P) and \
            plugin.trial_state == S.waiting_for_np_start
        n_events = len(plugin.h_actions)
        n_results = len(plugin.h_results)

        run_trial(plugin, action, short_poke)

        results = plugin.h_results[n_results:]
        assert len(results) == 1
        trials.append({
            'action': action,
            'short_poke': short_poke,
            'events': plugin.h_actions[n_events:],
            'log': results[0],
        })
    return trials


SEQUENCE_PARAMS = [pytest.param(p, v, id=f'{p}-{v}') for p, v in SESSIONS]


@pytest.mark.parametrize('paradigm, variant', SEQUENCE_PARAMS)
def test_trial_sequence(paradigm, variant, monkeypatch, sounds, update):
    session = load(paradigm, variant, monkeypatch)
    try:
        trials = run_session(session)
    finally:
        session.stop()
    actual = compact(trials, sounds)
    golden = check_json(GOLDEN / f'gonogo-sequence-{paradigm}-{variant}.json',
                        actual, update)
    assert actual['columns'] == golden['columns']
    assert actual['constant'] == golden['constant']
    assert len(actual['trials']) == len(golden['trials'])
    for i, (a, e) in enumerate(zip(actual['trials'], golden['trials'])):
        assert a == e, f'trial {i + 1}'


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="STD's manifest uses behavior_gonogo.BehaviorPlugin, "
                          "which has no start_trial, so no trial can start")
def test_std_starts_a_trial(monkeypatch):
    session = harness.load_paradigm('STD', monkeypatch)
    try:
        session.start()
        assert session.controller.trial_state == S.waiting_for_hold
    finally:
        session.stop()
