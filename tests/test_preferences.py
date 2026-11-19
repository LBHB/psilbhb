'''
Every saved preferences file (`config/psi/preferences/<paradigm>/`) loads
into its paradigm and gives settings psi can apply.

psi refuses saved settings that no longer fit the paradigm, e.g., a choice
an EnumParameter no longer offers or an expression that cannot be
evaluated. These tests catch that here rather than when the experiment is
started on a rig. They load the settings only; the golden tests run the
paradigms (`test_behavior_golden.py`, `test_passive_golden.py`).
'''
import pytest

import harness

# The calibration paradigms (pistonphone_calibration, pt_calibration_golay)
# come from cftscal.
import cftscal.paradigms  # noqa: F401


PREFERENCES = harness.CONFIG / 'preferences'

FILES = sorted(PREFERENCES.rglob('*.preferences'))


def paradigm_name(path):
    # Files may be kept in subfolders of the paradigm's folder.
    return path.relative_to(PREFERENCES).parts[0]


def file_id(path):
    return path.relative_to(PREFERENCES).as_posix()


def test_found_files():
    assert len(FILES) > 0


@pytest.mark.parametrize('path', FILES, ids=file_id)
def test_preferences_load(path, monkeypatch):
    session = harness.build_session(paradigm_name(path), monkeypatch)
    harness.apply_context_preferences(session.workbench, path)
    # psi checks and evaluates every expression when the settings are
    # applied (as when the experiment starts). Only the settings are
    # checked: starting the controller would need the rig the file was
    # saved for (e.g., the calibration paradigms' microphones).
    session.context.apply_changes()
