'''
psilbhb's N-AFC (and go/nogo with one response port) controller: psibehavior's
`BehaviorPlugin`, with psilbhb's trials (`WavSetTrialManager`).

The trials are those psilbhb's own copy of the controller ran: the WavSet
chooses the stimulus and response condition of each trial, the trial plays on
both speakers with a sync trigger, and responses are scored as psilbhb
scored them. The event names, trial log columns and their values are kept.
psibehavior's controller adds a few events and columns (see psilbhb's
CHANGELOG).
'''
import logging
log = logging.getLogger(__name__)

import enum

from atom.api import Int, List, Typed, Value

from psibehavior.paradigms.behavior_nafc_plugin import (
    BehaviorPlugin as BaseNAFCPlugin, NAFCTrialState,
)
from psibehavior.paradigms.trial_manager_plugin import (
    BaseTrialManager, TrialOutcome,
)
from psilbhb.stim.wav_set import WavSet


class NAFCTrialScore(enum.IntEnum):
    '''
    The trial log's `score` (logged as the number).
    '''
    invalid = 0
    incorrect = 1
    correct = 2


class WavSetTrialManager(BaseTrialManager):
    '''
    The trials of a psilbhb WavSet (the controller's `wavset`, set when the
    experiment is prepared; see `WavSetManifest`).

    Trial `i` (numbered from 1) plays `wavset.trial_waveform(i)` on
    `output_1` and `output_2`, and logs `wavset.trial_parameters(i)`. Its
    `response_condition` is the port that is correct: 0 for the nose-poke
    (a nogo trial with one response port), -1 for any port.
    '''

    def __init__(self, controller, prefix='', *, N_response):
        super().__init__(controller, prefix, N_response=N_response)
        #: The prepared (or current) trial's waveforms, one per speaker.
        self.waveforms = []
        #: The prepared (or current) trial's response condition.
        self.side = -1
        #: True once the prepared trial has started.
        self.started = False

    @property
    def wavset(self):
        return self.controller.wavset

    @property
    def trial(self):
        '''
        The number of the prepared (or current) trial, from 1.
        '''
        return self.trial_number + 1

    def prepare_trial(self, remind_requested=False):
        # psilbhb has no remind trials. A requested remind starts the
        # prepared trial at once (see the plugin's `_request_remind`).
        self.fulfills_remind_request = remind_requested
        trial = self.trial

        outputs = [self.controller.get_output(f'output_{i+1}')
                   for i in range(2)]
        if self.context.get_value('replace_background'):
            # Values are in msec
            ramp = self.context.get_value('ramp') * 1e-3
        else:
            ramp = None

        # Generate the trial before discarding a trial prepared earlier
        # (e.g., before settings were applied), so that it is still there if
        # this fails.
        w = self.wavset.trial_waveform(trial)
        with outputs[0].engine.lock:
            for waveform in self.waveforms:
                waveform.cancel()
            self.waveforms = [o.add_waveform(w[i], ramp_time=ramp)
                              for i, o in enumerate(outputs)]
        self.started = False

        wavset_info = self.wavset.trial_parameters(trial)
        # Override dispense durations
        for i in range(self.N_response):
            duration = wavset_info.get(f'dispense_{i+1}_duration', 0)
            if duration > 0:
                self.context.set_value(f'water_dispense_{i+1}_duration',
                                       duration)
            duration = wavset_info.get('dispense_duration', 0)
            if duration > 0:
                self.context.set_value(f'water_dispense_{i+1}_duration',
                                       duration)

        # Logged with the trial (the plugin starts `trial_info` afresh each
        # time a trial is prepared).
        self.controller.trial_info['trial_number'] = trial
        self.controller.trial_info.update(wavset_info)
        self.side = wavset_info['response_condition']
        self.controller.trial = trial
        self.controller.side = self.side
        self.controller.waveforms = self.waveforms
        self.state_str = f'Trial {trial} (respond on {self.side})'

    def start_trial(self, delay):
        st = self.controller.get_output('sync_trigger')
        with self.controller.get_output('output_1').engine.lock:
            ts = self.controller.get_ts()
            for waveform in self.waveforms:
                waveform.start(ts + delay, True)
            st.trigger(ts + delay, 0.5)
        self.started = True
        return ts

    def end_trial(self, delay=0):
        # Stop the stimulus (e.g., the animal withdrew from the nose-poke).
        with self.controller.get_output('output_1').engine.lock:
            for waveform in self.waveforms:
                waveform.cancel()

    def training_reward_port(self):
        # In training mode, the correct port is rewarded when the response
        # window opens (none when any port, or the nose-poke, is correct).
        if self.side > 0:
            return self.side
        return None

    def score_response(self, response, side):
        S = NAFCTrialScore
        if response == 'early_np':
            return TrialOutcome(
                S.invalid, False,
                timeout=self.context.get_value('early_np_to_duration'),
                stop_stim=True)

        if self.N_response == 1 and response in ('np', 'no_response'):
            # Go/nogo: a nose-poke during the response window, or no
            # response, means the animal did not hear a target.
            correct = self.side == 0
            return self._outcome(correct, reward=False)

        if response == 'np':
            # With more than one response port, a nose-poke is not a
            # response.
            return None

        if response == 'no_response':
            return TrialOutcome(
                S.invalid, False,
                timeout=self.context.get_value('early_np_to_duration'),
                stop_stim=True)

        # A response port.
        correct = self.side == -1 or side == self.side
        return self._outcome(correct, reward=correct)

    def _outcome(self, correct, reward):
        S = NAFCTrialScore
        if correct:
            return TrialOutcome(S.correct, True, reward=reward)
        return TrialOutcome(S.incorrect, False,
                            timeout=self.context.get_value('to_duration'))

    def _repeat_mode(self, score):
        '''
        `repeat_incorrect` as the WavSet's `score_response` takes it (0: never
        repeat, 1: repeat invalid trials, 2: repeat invalid and incorrect
        trials).
        '''
        mode = self.context.get_value('repeat_incorrect')
        if mode == 3:
            # False alarm (nogo) only, with one response port: repeat a nogo
            # trial the animal responded on.
            false_alarm = self.side == 0 and score == NAFCTrialScore.incorrect
            return 2 if false_alarm else 0
        return mode

    def trial_complete(self, response, score, info):
        actual_ts = [w.actual_ts for w in self.waveforms]
        # In case code is looking for `ts_stim` and not one of the other stim.
        info['ts_stim'] = actual_ts[0]
        info['ts_stim_1'] = actual_ts[0]
        info['ts_stim_2'] = actual_ts[1]
        # psibehavior's columns for the stimulus (as its NAFCTrialManager).
        info['stim_start'] = actual_ts[0]
        info['stim_complete'] = all(w.complete for w in self.waveforms)
        # The trial log's score is the number.
        info['score'] = int(score)
        self.wavset.score_response(int(score),
                                   repeat_incorrect=self._repeat_mode(score),
                                   trial_idx=self.trial)
        self.trial_number += 1
        self.waveforms = []
        self.started = False


class BehaviorPlugin(BaseNAFCPlugin):
    '''
    psibehavior's N-AFC controller with psilbhb's trials, port names
    (`spout_contact_1`, ...) and event names (`response_1_start`, ...).
    '''
    #: The WavSet that chooses the trials (see `WavSetManifest`).
    wavset = Typed(WavSet)

    #: A continuous background (e.g., NFC's).
    continuous_wavset = Typed(WavSet)

    #: Number of the prepared (or current) trial, from 1.
    trial = Int(0)

    #: Response condition of the prepared (or current) trial (see
    #: `WavSetTrialManager`).
    side = Value(-1)

    #: The prepared (or current) trial's waveforms, one per speaker.
    waveforms = List()

    def _default_response_name(self):
        return 'spout'

    def _default_response_event_prefix(self):
        return 'response'

    def _default_trial_manager(self):
        return WavSetTrialManager(self, N_response=self.N_response)


__all__ = ['BehaviorPlugin', 'NAFCTrialScore', 'NAFCTrialState',
           'WavSetTrialManager']
