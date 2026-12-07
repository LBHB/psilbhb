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

The files are edited as text, line by line, so everything else in them
(order, formatting, comments) stays as it was.
'''
import argparse
from pathlib import Path
import re
import sys

from psilbhb.stim.sounds import LEGACY_ROOT


#: psilbhb's own preferences.
PREFERENCES = Path(__file__).parents[1] / 'config' / 'psi' / 'preferences'

#: A setting (a key with nothing after the colon, its values below it).
KEY = re.compile(r'^(?P<indent>\s*)(?P<name>[\w-]+):\s*$')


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


def update_text(text):
    '''
    Apply the fixes to the text of a preferences file.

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
    new, changes = update_text(text)
    if changes and not dry_run:
        with path.open('w', encoding='utf-8', newline='') as fh:
            fh.write(new)
    return changes


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Update saved psilbhb preferences files: sound folders '
                    'relative to PSILBHB_SOUNDS_ROOT, and BigNat\'s binaural '
                    'crossover choice "None" renamed "none".')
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
