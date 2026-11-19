'''
The noise-band stimuli (AMFusion, AMDetect, BandpassNoise) are sums of
tones with random phases. The phases are frozen for each stimulus (seeded by
its index in `stim_list`), so a stimulus is the same every time it plays,
and the same waveform is made again offline from its `wav_set_idx`.
'''
import numpy as np
import pytest

from psilbhb.stim.wav_set import AMDetect, AMFusion, BandpassNoise


FS = 48000

SETS = {
    'AMFusion': (AMFusion, {'target_bandwidth': 0.5}),
    'AMDetect': (AMDetect, {'target_bandwidth': 0.5}),
    'BandpassNoise': (BandpassNoise, {'bandwidth': 0.5}),
}


def make(name):
    cls, extra = SETS[name]
    params = cls.default_values()
    params.update(extra, random_seed=1, fs=FS)
    return cls(**params)


@pytest.mark.parametrize('name', sorted(SETS))
def test_phases_frozen_per_stimulus(name):
    wavset = make(name)
    # Two repetitions of the stimulus list, as played in a session.
    n_trials = 2 * len(wavset.stim_list)
    played = {}
    for trial in range(1, n_trials + 1):
        idx = int(wavset.trial_parameters(trial)['wav_set_idx'])
        w = wavset.trial_waveform(trial)
        if idx in played:
            # The repeat is identical to the first presentation.
            np.testing.assert_array_equal(w, played[idx])
        played[idx] = w

    # Made again offline (a new set, as when regenerating from the trial
    # log), each stimulus is the one that played.
    offline = make(name)
    for idx, w in played.items():
        np.testing.assert_array_equal(
            offline.trial_waveform(wav_set_idx=idx), w,
            err_msg=f'wav_set_idx {idx}')
