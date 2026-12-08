# Changelog

Changes to what the paradigms do (what the animal gets, what is played, what
is saved), so that data from before and after a change can be told apart.
Code-only changes that do none of these are not listed.

## Unreleased

### Behavior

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

### Fixes

- **VGN, NFB and NFC start without saved settings.** The default sound
  folders of VowelSet (`vowels/v5`) and FgBgSet (`vocalizations/v4`,
  `backgrounds/v3`) were not valid settings (psi reads a setting as an
  expression, so `vowels/v5` meant `vowels` divided by `v5`), and a
  paradigm started without saved settings failed. Saved settings were not
  affected.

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
