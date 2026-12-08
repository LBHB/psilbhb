'''
Update saved preferences files for changes to the paradigms' settings.

Run it on every computer with preferences files of its own (the rigs keep
some that are not in git), and on any files copied from elsewhere::

    python -m psilbhb.util.update_preferences            # psilbhb's own files
    python -m psilbhb.util.update_preferences <folder>   # another folder
    python -m psilbhb.util.update_preferences --dry-run  # only report

It reports each setting it changes, by file. Files that need no change are
left untouched, so running it twice changes nothing the second time.

The changes:

* **Sound folders relative to PSILBHB_SOUNDS_ROOT.** Settings such as
  FgBgSet's `fg_path` held absolute paths on one rig's drive, e.g.
  ``e:/sounds/backgrounds/v3``, which another computer may not have. The
  ``<drive>:/sounds/`` part is removed (``backgrounds/v3``), and the
  folder is found under `PSILBHB_SOUNDS_ROOT` (see psilbhb.stim.sounds).
* **BigNat's binaural crossover.** The choice ``None`` of
  `binaural_cross` (and `background_binaural_cross`, BigNat as the
  go/nogo background) was renamed ``none``, and psi refuses a saved choice
  that no longer exists. Other settings whose choice is called ``None``
  (e.g., `fit_binaural`) are left alone.
* **Repeat incorrect/invalid trials in the N-AFC paradigms.** These
  paradigms (AMF, AMD, NFB, NFC, VOW, VGN) use psibehavior's settings, whose
  choices for `repeat_incorrect` have other names: ``Early only`` is now
  ``Early withdraw only``, and ``Yes`` is ``All trials`` (``All`` with one
  response port, e.g., VGN). The values logged (0, 1, 2) are the same. The
  paradigm is the name of the folder a file is in (as in psi's preferences
  folders).

The files are edited as text, line by line, so everything else in them
(order, formatting, comments) stays as it was.
'''
import argparse
from functools import cache
from pathlib import Path
import re
import sys

from psilbhb.stim.sounds import LEGACY_ROOT


#: psilbhb's own preferences.
PREFERENCES = Path(__file__).parents[1] / 'config' / 'psi' / 'preferences'

#: A setting (a key with nothing after the colon, its values below it).
KEY = re.compile(r'^(?P<indent>\s*)(?P<name>[\w-]+):\s*$')


#: The N-AFC paradigms' manifest, whose settings are psibehavior's.
NAFC_MANIFEST = 'psilbhb.paradigms.behavior.behavior_nafc.BehaviorManifest'


@cache
def nafc_paradigms():
    """
    The paradigms on the N-AFC manifest, with their number of response
    ports: {name: N_response}.
    """
    import psilbhb.paradigms.lbhb  # noqa: F401 (registers the paradigms)
    from psi.experiment.api import paradigm_manager
    found = {}
    for paradigm in paradigm_manager.list_paradigms():
        for plugin in paradigm.plugins:
            if plugin._manifest == NAFC_MANIFEST:
                found[paradigm.name] = plugin._attrs.get('N_response', 1)
    return found


#: psilbhb's labels of `repeat_incorrect`, and psibehavior's (with one
#: response port, and with more).
REPEAT_LABELS = {
    'Early only': ('Early withdraw only', 'Early withdraw only'),
    'Yes': ('All', 'All trials'),
}

REPEAT_SELECTED = re.compile(
    r'^(?P<head>\s*selected:\s*)(?P<q>[\'"]?)(?P<label>.*?)(?P=q)\s*$')


def fix_repeat_incorrect(paradigm, name, line):
    if name != 'repeat_incorrect':
        return line
    n_response = nafc_paradigms().get(paradigm)
    if n_response is None:
        return line
    m = REPEAT_SELECTED.match(line)
    if m is None or m['label'] not in REPEAT_LABELS:
        return line
    one, more = REPEAT_LABELS[m['label']]
    label = one if n_response == 1 else more
    return f"{m['head']}{m['q']}{label}{m['q']}"


def fix_sound_path(name, line):
    if not line.lstrip().startswith('expression:'):
        return line
    return LEGACY_ROOT.sub('', line)


def fix_binaural_cross(name, line):
    if not name.endswith('binaural_cross'):
        return line
    return re.sub(r'^(\s*selected:\s*)None\s*$', r'\1none', line)


#: Each fix takes the name of the setting a line belongs to and the line,
#: and returns the line, changed or not.
FIXES = [fix_sound_path, fix_binaural_cross]

#: As FIXES, but also given the paradigm (first).
PARADIGM_FIXES = [fix_repeat_incorrect]


def update_text(text, paradigm=None):
    '''
    Apply the fixes to the text of a preferences file of `paradigm` (if
    None, the fixes that depend on the paradigm are not applied).

    Returns
    -------
    text : str
        The updated text.
    changes : list of (str, str, str)
        (setting, old line, new line) for each line changed.
    '''
    lines = text.splitlines(keepends=True)
    # The settings that the current line is nested in, as (indent, name).
    stack = []
    changes = []
    for i, line in enumerate(lines):
        body = line.rstrip('\r\n')
        indent = len(body) - len(body.lstrip())
        while stack and stack[-1][0] >= indent and body.strip():
            stack.pop()
        if m := KEY.match(body):
            stack.append((indent, m['name']))
            continue
        name = stack[-1][1] if stack else ''
        new = body
        for fix in FIXES:
            new = fix(name, new)
        if paradigm is not None:
            for fix in PARADIGM_FIXES:
                new = fix(paradigm, name, new)
        if new != body:
            lines[i] = new + line[len(body):]
            changes.append((name, body.strip(), new.strip()))
    return ''.join(lines), changes


def update_file(path, dry_run=False):
    '''
    Update one preferences file (unless `dry_run`), and return its changes
    (see `update_text`).
    '''
    path = Path(path)
    # newline='' keeps the file's own line endings.
    with path.open(encoding='utf-8', newline='') as fh:
        text = fh.read()
    # psi saves a paradigm's preferences in a folder named after it.
    new, changes = update_text(text, path.parent.name)
    if changes and not dry_run:
        with path.open('w', encoding='utf-8', newline='') as fh:
            fh.write(new)
    return changes


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Update saved psilbhb preferences files: sound folders '
                    'relative to PSILBHB_SOUNDS_ROOT, BigNat\'s binaural '
                    'crossover choice "None" renamed "none", and the N-AFC '
                    'paradigms\' repeat_incorrect choices renamed as '
                    'psibehavior names them.')
    parser.add_argument(
        'folders', nargs='*', type=Path, default=[PREFERENCES],
        help='Folders searched for *.preferences files (default: '
             'psilbhb\'s own preferences).')
    parser.add_argument('--dry-run', action='store_true',
                        help='Report the changes without making them.')
    args = parser.parse_args(argv)

    n_files = n_changes = 0
    for folder in args.folders:
        for path in sorted(Path(folder).rglob('*.preferences')):
            changes = update_file(path, args.dry_run)
            if not changes:
                continue
            n_files += 1
            n_changes += len(changes)
            print(path.relative_to(folder) if path.is_relative_to(folder)
                  else path)
            for name, old, new in changes:
                print(f'  {name}: {old}  ->  {new}')
    verb = 'Would change' if args.dry_run else 'Changed'
    print(f'{verb} {n_changes} settings in {n_files} files.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
