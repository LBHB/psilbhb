'''
Tests of the go/nogo controller plugin (behavior_gonogo) itself, rather than
the trials it runs (see test_gonogo_golden.py, whose harness replaces
`invoke_actions`).
'''
import threading
from types import SimpleNamespace

import enaml
import pytest

from psi.controller.plugin import ControllerPlugin

with enaml.imports():
    from psilbhb.paradigms.behavior import behavior_gonogo


def test_invoke_actions_returns_the_results(monkeypatch):
    # stop_experiment shows the end-of-experiment dialog, and psi's error
    # dialog, from what the experiment_end actions return. The go/nogo
    # plugin dropped them, so neither dialog appeared.
    results = ['Saved data to disk']
    calls = []

    def invoke_actions(self, *args, **kwargs):
        calls.append((args, kwargs))
        return results

    monkeypatch.setattr(ControllerPlugin, 'invoke_actions', invoke_actions)
    for plugin_class in (behavior_gonogo.BehaviorPlugin,
                         behavior_gonogo.AutoBehaviorPlugin,
                         behavior_gonogo.InitiatedBehaviorPlugin):
        plugin = plugin_class()
        assert plugin.invoke_actions('experiment_end', 1.0,
                                     skip_errors=True) is results
    assert calls[0] == (('experiment_end', 1.0), {'skip_errors': True})


@pytest.mark.parametrize('plugin_class', [
    behavior_gonogo.BehaviorPlugin,
    behavior_gonogo.AutoBehaviorPlugin,
    behavior_gonogo.InitiatedBehaviorPlugin,
])
def test_start_trial_does_not_hold_the_engine_lock(plugin_class):
    # The trial_start actions run on psi's control dispatcher thread, where
    # target.start takes the target's engine lock. start_trial held that
    # lock while it waited for them, so the two threads waited on each
    # other: the GUI froze (and a held key never came up) as soon as a
    # nose-poke started a trial.
    lock = threading.RLock()
    target = SimpleNamespace(engine=SimpleNamespace(lock=lock))
    acquired = []

    def invoke_actions(event_name, ts):
        # As the dispatcher would, from another thread.
        def dispatcher():
            got = lock.acquire(timeout=1)
            acquired.append(got)
            if got:
                lock.release()
        thread = threading.Thread(target=dispatcher)
        thread.start()
        thread.join()

    plugin = SimpleNamespace(
        get_output={'target': target}.__getitem__,
        get_ts=lambda: 1.5,
        invoke_actions=invoke_actions,
        advance_state=lambda state, ts: None,
        trial_info={},
    )
    plugin_class.start_trial(plugin)
    assert acquired == [True]
    assert plugin.trial_info['trial_start'] == 1.5
