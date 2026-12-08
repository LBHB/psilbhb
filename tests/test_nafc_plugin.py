'''
psilbhb's N-AFC paradigms on psibehavior's controller, where the golden
tests (test_behavior_golden) don't reach: preparing a trial again (Apply,
Request Remind, Start Trial), and AMD's training reward.
'''
import pytest

import harness


@pytest.fixture
def amf(monkeypatch):
    session = harness.load_paradigm('AMF', monkeypatch)
    session.start()
    return session.controller


def started(plugin):
    S = type(plugin.trial_state)
    started = 'trial_start' in [e for e, _ in plugin.h_actions]
    return started and \
        plugin.trial_state in (S.waiting_for_hold, S.waiting_for_response)


def test_preparing_again_replaces_the_trial(amf):
    # E.g., settings applied while the animal has not poked yet: the trial
    # is prepared again with them, under the same trial number (psilbhb's own
    # controller left the prepared trial alone).
    S = type(amf.trial_state)
    assert amf.trial_state == S.waiting_for_np_start
    assert amf.trial == 1
    first = list(amf.waveforms)
    amf.prepare_trial()
    assert amf.trial == 1
    assert all(w.cancelled for w in first)
    assert not any(w.cancelled for w in amf.waveforms)
    assert amf.waveforms != first

    harness.run_trial(amf, 'correct')
    assert amf.trial == 2
    assert [r['trial_number'] for r in amf.h_results] == [1]


def test_remind_starts_the_prepared_trial(amf):
    # psilbhb has no remind trials. Request Remind starts the trial at once
    # (psilbhb's own controller prepared another, skipping a trial number).
    amf._request_remind()
    assert amf.trial == 1
    assert started(amf)
    assert not amf._remind_requested


def test_start_trial_starts_the_prepared_trial(amf):
    amf._request_trial()
    assert amf.trial == 1
    assert started(amf)
    assert [w.actual_ts for w in amf.waveforms] == \
        [amf.h_ts + amf.context.get_value('target_delay')] * 2


def test_amd_training_reward_is_given(monkeypatch):
    # AMDetect's response condition was True for a go trial, so the training
    # reward was asked for as deliver_reward_True, which no dispenser
    # answers. It is now 1 (spout 1).
    session = harness.load_paradigm('AMD', monkeypatch,
                                    {'training_mode': 'True'})
    plugin = session.controller
    session.start()
    for _ in range(10):
        if plugin.side:
            break
        harness.run_trial(plugin, 'no_response')
    assert plugin.side == 1
    assert type(plugin.side) is int
    n = len(plugin.h_actions)
    harness.run_trial(plugin, 'correct')
    events = [e for e, _ in plugin.h_actions[n:]]
    assert 'deliver_reward_1' in events
    assert 'deliver_reward_True' not in events
    assert plugin.h_results[-1]['response_condition'] == 1
    assert plugin.h_results[-1]['reward_delivered'] is True


def test_false_alarm_only_repeats_nogo_false_alarms(monkeypatch):
    # psibehavior's go/nogo choice (3), which psilbhb's WavSets do not know:
    # only a nogo trial the animal responded on is repeated.
    session = harness.load_paradigm(
        'VGN', monkeypatch, {'repeat_incorrect': 'False alarm (nogo) only'})
    plugin = session.controller
    session.start()
    wavset = plugin.wavset
    seen = set()
    for _ in range(40):
        nogo, trial = plugin.side == 0, plugin.trial
        harness.run_trial(plugin, 'incorrect')
        # A repeat is inserted as the next trial (index `trial`, from 0).
        seen.add((nogo, bool(wavset.trial_is_repeat[trial])))
        if len(seen) == 2:
            break
    assert seen == {(True, True), (False, False)}
