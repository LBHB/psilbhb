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

### Fixes

- **NFC, NFB-passive and NFC-passive apply their settings.** FgBgSet's probe
  path (`prb_bg_path`) defaulted to a blank expression, which psi cannot
  evaluate, so these paradigms could not start. It now defaults to `''` (no
  probes).

### Removed

- **CAT** (natural category discrimination), which is no longer run:
  `CategorySet`, its manifest, preferences and layout. To regenerate the
  stimuli of an old CAT session, use a psilbhb from before this change.
- **NFB/Old preferences**, from before FgBgSet's 2024 rewrite. psi could no
  longer apply them, and most of the settings they set no longer exist.
