# Changelog

Changes to what the paradigms do (what the animal gets, what is played, what
is saved), so that data from before and after a change can be told apart.
Code-only changes that do none of these are not listed.

## Unreleased

### Behavior

- **The N-AFC paradigms run on psibehavior's controller.** AMF, AMD, NFB,
  NFC, VOW and VGN use psibehavior's `BehaviorPlugin` instead of psilbhb's
  2023 copy of it, with psilbhb's trials (`WavSetTrialManager`: the WavSet
  chooses the trials, which play on both speakers with the sync trigger, and
  are scored as before). The trials, scoring, rewards, timeouts, event names
  and trial log columns are unchanged: the golden tests, which run each
  paradigm for 60 trials under every repeat mode, differ only by the
  additions below. What changes is what happens outside a trial in progress,
  where psibehavior's controller is more careful:
  - **Apply while the next trial waits for a nose-poke** prepares that
    trial again with the new settings, under the same trial number. The
    prepared trial used to keep the old settings, and the new ones started
    with the trial after.
  - **Request Remind** and **Start Trial** start the prepared trial. Both
    used to prepare another trial first, so a trial number was skipped.
  - **Manual control**: the animal's nose-pokes no longer start trials;
    only Start Trial does.
  - **Pause and Apply** clicked during a trial take effect once it ends, and
    a trial never starts while the experiment is paused.
  - **A trial that cannot be prepared** (e.g., a setting the stimulus set
    rejects) shows an error and waits for the settings to be corrected and
    applied, instead of stopping the experiment.
  - **Timers run from the event that started them** (e.g., the hold from
    the end of the nose-poke duration), not from when the controller got to
    them.

- **The N-AFC paradigms use psibehavior's settings panel.** AMF, AMD,
  NFB, NFC, VOW and VGN now use psibehavior's manifest (its settings, data
  stores and plots) with psilbhb's names, outputs and defaults, so the
  settings that existed keep their names and default values. Differences
  the operator will see:
  - *Repeat incorrect/invalid trials* (`repeat_incorrect`) has psibehavior's
    choices: ``Early only`` is now ``Early withdraw only``, and ``Yes`` is
    ``All trials`` (``All`` in the go/nogo paradigms, AMD and VGN). The
    values logged (0, 1, 2) are unchanged. Saved settings are converted by
    `python -m psilbhb.util.update_preferences` (run it on each rig).
  - AMD and VGN have a new choice, *False alarm (nogo) only* (3), which
    repeats only nogo trials the animal false alarmed on.
  - Some settings have psibehavior's labels and groups, and the status bar
    and plots are psibehavior's (the loopback plot shows the speaker 1
    monitor; one plot per microphone the booth has).

- **Timeouts start once.** On an incorrect response (NAFC: AMF, AMD, NFB,
  NFC, VOW, VGN) or an early nose-poke withdrawal, `to_start` was called two
  or three times for one timeout: twice when the trial ended and again when
  the animal left the spout. The go/nogo paradigms (NTD) called it again when
  the animal left the spout after a false alarm. It is now called once, when
  the trial ends. `to_start` turns the room light off (unless
  `keep_lights_on`), so the animal sees no difference, and the timeout's
  timing is unchanged (it still runs from when the animal leaves the spout).
  The event log has one `to_start` row per timeout instead of two or three.
  When the animal stayed on the spout longer than the timeout, the event log
  also had a `to_duration_elapsed` row for a timer that was then restarted;
  that row is gone.

- **Reward dispensers are psibehavior's.** Every paradigm with a water
  spout uses psibehavior's `WaterBolusDispenser` instead of psilbhb's copy
  of it, with the same outputs, events and settings (`water_dispense_1_duration`,
  ...). The IO manifests now declare only the valves (`water_dispense_1`,
  `water_dispense_2`); each dispenser adds the trigger that opens its valve.
- **The room light is psibehavior's timeout light.** The N-AFC and go/nogo
  paradigms (AMF, AMD, NFB, NFC, VOW, VGN, STD, NTD-gonogo-np, NTD-passive)
  use psibehavior's `timeout.Light` instead of their own copies of it, with
  the same setting (`keep_lights_on`) and events. The IO manifests now
  declare only the `room_light` channel; the timeout light adds the toggle
  that switches it (named `room_light`, not `room_light_toggle`), which is
  still in the Equipment menu as "Room light".
- **In the N-AFC paradigms, a reward that no dispenser answers is an
  error.** psi ignores an event that nothing answers, which is how AMD's
  training reward (`deliver_reward_True`) went missing unnoticed.
  psibehavior's controller now raises an error when a trial asks for a
  reward that no dispenser answers.

### Stimuli

- **Noise-band stimuli keep their phases.** AMFusion (AMF), AMDetect (AMD)
  and BandpassNoise (BNB) build noise bands from tones with random phases.
  During a session the phases were drawn anew on every presentation (seeded
  from the operating system), so a stimulus was never the same twice, and
  regenerating a stimulus offline from its `wav_set_idx` did not give what
  played. Each stimulus now has fixed phases, seeded by its index in
  `stim_list`. Pure tones (bandwidth 0) are unchanged. For data recorded
  before this change with a bandwidth above 0, the phases that played cannot
  be recovered.

### Data

- **badger's spout 1 IR sensor is strobed.** To check that a strobed
  sensor adds no artifact to the ephys recordings, spout 1's emitter (also
  the go/nogo reward spout's, on ai0) is driven with a 500 Hz square wave
  on Dev1/port0/line4 (cftscal's `StrobedIR` waveform), and the beam is detected from the receiver's power at
  500 Hz (cftscal's `StrobedIRInput`). The events and file names are
  unchanged, but on badger `spout_contact_1_analog` (and `reward_contact_analog`)
  now hold that power, scaled so the unbroken beam is about 1, instead of
  the receiver's filtered voltage. The other sensors and booths are as
  before.

- **Sound folders are relative to `PSILBHB_SOUNDS_ROOT`.** The sound
  folder settings (FgBgSet's `fg_path`, `bg_path` and `prb_bg_path`;
  VowelSet's and BigNat's `sound_path`; the NTD background's
  `background_sound_path` and `background_wav_sequence_path`) held
  absolute paths on one rig's drive, e.g. `e:/sounds/backgrounds/v3`. They
  are now relative (`backgrounds/v3`) to the new setting
  `PSILBHB_SOUNDS_ROOT` (default `H:\sounds`), which is saved with each
  recording. In recordings from after this change, the full folder is
  `PSILBHB_SOUNDS_ROOT` joined with the saved setting. An absolute path
  still works as before. psilbhb's saved preferences were updated with
  `python -m psilbhb.util.update_preferences`.
- **Booths with one microphone no longer save it twice.** badger (and the
  `weasel_back_reversed` setup) declared their one microphone as
  `microphone_2` too, so the NAFC (AMF, AMD, NFB, NFC, VOW, VGN) and go/nogo
  (NTD) paradigms saved it under both `microphone` and `microphone_2`. They
  now save and plot only the microphones a booth has: on badger, there is
  no `microphone_2` file. On badger before this change, `microphone_2` is a
  copy of `microphone`, not a second recording. weasel is unchanged.
- **The N-AFC paradigms save the speaker 1 monitor.** AMF, AMD, NFB, NFC,
  VOW and VGN sessions gain a `speaker_1_monitor.zarr` file, the speaker 1
  monitor signal they already plotted, so what the speaker played can be
  checked afterwards. The other files are unchanged (each input is saved
  to its own file, named after the input).
- **Each reward dispenser saves how many rewards it gave**, at the end of
  the experiment, in a text file named after it (e.g.,
  `water_dispense_1_bolus_dispenser`, with `n_dispensed`).
- **The N-AFC paradigms log a little more.** On psibehavior's controller
  (see Behavior), AMF, AMD, NFB, NFC, VOW and VGN keep every event name and
  trial log column, with the same values, and add:
  - trial log columns `np_end` (when the animal left the nose-poke),
    `np_actual_duration` (`np_end` - `np_start`), `reaction_time` (`np_end`
    - `trial_start`) and `reward_delivered`; and the settings
    `continuous_np` and `response_delay` (see below), which are logged
    with every trial like the other settings;
  - a `response_end` event when a go/nogo trial (AMD, VGN) ends with no
    response or a nose-poke, as other trials already had;
  - trial log columns `stim_start` (when the trial's stimulus started, as
    `ts_stim`) and `stim_complete` (True if it played to the end).

  In training mode, the reward at the start of the response window is now
  logged just after `response_start` rather than just before, at the same
  time.

  The two new settings keep psilbhb's behavior by default: *Allow continuous
  nose-poke?* (`continuous_np`, on: the next trial does not wait for the
  animal to leave the nose-poke) and *Response delay* (`response_delay`,
  0 s: how long after leaving the nose-poke a go/nogo animal must wait
  before a nose-poke counts as a response).

### Fixes

- **VGN, NFB and NFC start without saved settings.** The default sound
  folders of VowelSet (`vowels/v5`) and FgBgSet (`vocalizations/v4`,
  `backgrounds/v3`) were not valid settings (psi reads a setting as an
  expression, so `vowels/v5` meant `vowels` divided by `v5`), and a
  paradigm started without saved settings failed. Saved settings were not
  affected.

- **The Dispense buttons of the N-AFC paradigms work.** psilbhb's reward
  dispensers' toolbar buttons asked for `deliver_reward`, whatever the
  dispenser's event, so in AMF, AMD, NFB, NFC, VOW and VGN (whose
  dispensers answer `deliver_reward_1` and `deliver_reward_2`) clicking
  *Dispense* gave no water. The event log had a `deliver_reward` row for
  each click. psilbhb now uses psibehavior's dispensers (see Behavior),
  whose buttons ask for their own event: a click gives water and is logged
  as `deliver_reward_1` or `deliver_reward_2`. NTD and STD, whose
  dispensers answer `deliver_reward`, are unchanged.
- **AMD gives the training reward.** AMDetect's response condition was
  `True` for a go trial and `False` for a nogo trial, so in training mode
  the reward at the start of the response window was asked for as
  `deliver_reward_True`, which no dispenser answers. A correct response is
  not rewarded in training mode either, so AMD go trials gave no water at
  all in training mode. The response condition is now `1` (spout 1) or
  `0` (the nose-poke), and the reward is given. Outside training mode,
  rewards and scoring are unchanged. In the trial log of AMD and
  AMD-passive, `response_condition` is `1`/`0` instead of `True`/`False`.
- **BNT, NFC and NFC-passive load their saved settings.** Settings saved
  before BigNat's binaural crossover choice `None` was renamed `none`
  (March 2025) failed to load, since psi refuses a saved choice that no
  longer exists. psilbhb's saved preferences now use `none`
  (`python -m psilbhb.util.update_preferences` fixes others).
- **NFC, NFB-passive and NFC-passive apply their settings.** FgBgSet's probe
  path (`prb_bg_path`) defaulted to a blank expression, which psi cannot
  evaluate, so these paradigms could not start. It now defaults to `''` (no
  probes).
- **The go/nogo paradigms (NTD) no longer freeze when a trial starts.**
  Starting a trial held the target's engine lock while waiting for the
  `trial_start` actions, which psi now runs on its control thread, where
  starting the target needs that lock. The window froze and ignored input
  (so a held key, or a nose-poke on the keyboard IO, never ended) from the
  first trial on. This was on any IO, not only the keyboard.
- **STD can start a trial.** Its controller had no `start_trial` (only
  the other go/nogo controllers had one), so it failed as soon as a trial
  was due to start.
- **The go/nogo paradigms (NTD) show the end-of-experiment dialog.** When
  the experiment stopped, on an error or otherwise, psi's results or error
  dialog did not appear, so an error was only printed to the console. What
  is saved is unchanged.
- **celldb writes are committed.** With SQLAlchemy 2 (installed with this
  psilbhb), celldb's inserts, updates and deletes ran in a transaction that
  was never committed, so they may have been rolled back. They are now
  committed. If runs made with SQLAlchemy 2 are missing from celldb
  (`gDataRaw`, and the parameters and results in `gData`), this was the
  cause.
- **Test mode makes no celldb writes.** With `PSILBHB_MYSQL_TESTMODE` set,
  saving a run's results still deleted its earlier results from `gData`.
  It now prints the deletion, like the other writes.

### celldb

- **Offline mode for testing.** With `PSILBHB_CELLDB_OFFLINE` set, celldb
  uses a local SQLite file rather than the server, so the celldb launcher
  runs without celldb. Writes go to that file even in test mode
  (`PSILBHB_MYSQL_TESTMODE`), which only keeps writes off the server. The
  setting is saved with each recording.
- **The launcher moves on to the next run after a crash.** When psi exited
  with an error, or was stopped with Ctrl-C in the console (which also
  interrupted the launcher), the launcher stayed on the run's number, and
  the next launch failed with `KeyError: 'parmbase'` until the launcher was
  restarted. It now moves on to the next run, as it does after a run that
  ends normally. The crashed run keeps its celldb entry and folder, but its
  results are not saved to celldb.
- **A clearer error when celldb is not set up.** The launcher said
  `pd_query error on sql=...`. It now says that `PSILBHB_MYSQL_HOST` is not
  set, and other database errors show the error the server gave.

### Removed

- **CAT** (natural category discrimination), which is no longer run:
  `CategorySet`, its manifest, preferences and layout. To regenerate the
  stimuli of an old CAT session, use a psilbhb from before this change.
- **NFB/Old preferences**, from before FgBgSet's 2024 rewrite. psi could no
  longer apply them, and most of the settings they set no longer exist.
