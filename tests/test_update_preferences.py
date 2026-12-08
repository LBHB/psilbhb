'''
psilbhb.util.update_preferences, which updates saved preferences files.
'''
import pytest

from psilbhb.util import update_preferences as up


SAVED = '''context:
  parameters:
    FgBgSet:
      bg_path:
        expression: '"e:/sounds/backgrounds/v3"'
        rove: false
      fg_path:
        expression: '\'\'H:/sounds/vowels/v5/\'\''
        rove: false
      prb_bg_path:
        expression: '""'
        rove: false
    BigNat:
      background_wav_sequence_path:
        expression: r"E:\\sounds\\BigNat\\v2"
      binaural_cross:
        rove: false
        selected: None
      background_binaural_cross:
        selected: None
      fit_binaural:
        rove: false
        selected: None
      notes:
        expression: '"recorded from h:/sounds/x, see E:/data"'
  meta:
    calibration: e:/sounds/not_an_expression
'''


def test_sound_paths_made_relative():
    text, changes = up.update_text(SAVED)
    assert '''expression: '"backgrounds/v3"\'''' in text
    assert """expression: '\'\'vowels/v5/\'\''""" in text
    assert r'expression: r"BigNat\v2"' in text
    # An empty path (no probes) stays empty.
    assert '''expression: '""\'''' in text
    names = [name for name, _, _ in changes]
    assert names.count('bg_path') == 1
    assert names.count('fg_path') == 1
    assert names.count('background_wav_sequence_path') == 1


def test_binaural_cross_none_renamed():
    text, changes = up.update_text(SAVED)
    names = [name for name, old, new in changes if new.startswith('selected')]
    assert names == ['binaural_cross', 'background_binaural_cross']
    # fit_binaural's choice really is called None.
    assert 'fit_binaural:\n        rove: false\n        selected: None' in text


def test_only_expressions_of_sound_folders_change():
    text, _ = up.update_text(SAVED)
    # The ``<drive>:/sounds/`` of a folder is removed wherever it is in an
    # expression, which is where the paradigms' settings are saved...
    assert '"recorded from x, see E:/data"' in text
    # ...but not in other entries.
    assert 'calibration: e:/sounds/not_an_expression' in text


def test_running_twice_changes_nothing():
    text, _ = up.update_text(SAVED)
    again, changes = up.update_text(text)
    assert again == text
    assert changes == []


def test_line_endings_kept():
    text, changes = up.update_text(SAVED.replace('\n', '\r\n'))
    assert changes
    assert '\n' not in text.replace('\r\n', '')


def test_update_file(tmp_path, capsys):
    path = tmp_path / 'NFC' / 'x.preferences'
    path.parent.mkdir()
    path.write_bytes(SAVED.encode())

    up.main([str(tmp_path), '--dry-run'])
    assert path.read_bytes() == SAVED.encode()
    assert 'Would change 6 settings in 1 files.' in capsys.readouterr().out

    up.main([str(tmp_path)])
    assert path.read_bytes() == up.update_text(SAVED)[0].encode()
    assert 'Changed 6 settings in 1 files.' in capsys.readouterr().out


@pytest.mark.parametrize('path', sorted(up.PREFERENCES.rglob('*.preferences')),
                         ids=lambda p: p.relative_to(up.PREFERENCES).as_posix())
def test_saved_preferences_are_up_to_date(path):
    # Files copied in from a rig need the script run on them first:
    # python -m psilbhb.util.update_preferences
    assert up.update_file(path, dry_run=True) == []


REPEAT = '''\
context:
  parameters:
    repeat_incorrect:
      selected: {}
    other:
      selected: Yes
'''


@pytest.mark.parametrize('paradigm, old, new', [
    ('NFC', 'Yes', 'All trials'),             # two response ports
    ('VGN', 'Yes', 'All'),                    # one response port
    ('NFC', 'Early only', 'Early withdraw only'),
    ('VGN', 'Early only', 'Early withdraw only'),
    ('NFC', "'Yes'", "'All trials'"),         # quotes kept
    ('NFC', 'No', 'No'),                      # same name in psibehavior
    ('NFC', 'All trials', 'All trials'),      # already updated
])
def test_repeat_incorrect_renamed(paradigm, old, new):
    text, changes = up.update_text(REPEAT.format(old), paradigm)
    assert text == REPEAT.format(new)
    assert len(changes) == (old != new)
    # Running it again changes nothing.
    assert up.update_text(text, paradigm)[1] == []


def test_repeat_incorrect_left_alone_elsewhere():
    # Paradigms not on the N-AFC manifest, or no paradigm given.
    text = REPEAT.format('Yes')
    assert up.update_text(text, 'NTD-gonogo-np') == (text, [])
    assert up.update_text(text) == (text, [])


def test_nafc_paradigms():
    found = up.nafc_paradigms()
    assert found['VGN'] == 1
    assert found['NFC'] == 2
    assert 'STD' not in found
