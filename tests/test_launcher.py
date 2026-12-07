'''
The celldb launcher (psi-celldb), against the offline celldb.
'''
import subprocess
from types import SimpleNamespace

import pytest

from test_celldb_offline import db  # noqa: F401 (fixture)


@pytest.fixture
def launcher(db, tmp_path, monkeypatch):
    '''
    The launcher's state for the test animal, as a stand-in object that
    `CellDbLauncher`'s methods are called on. The class queries celldb when
    it is defined, so it is imported once the offline celldb is set up.
    '''
    monkeypatch.setenv('PSILBHB_OPENEPHYS_ROOT', str(tmp_path / 'oe'))
    from psilbhb.app.launcher import CellDbLauncher

    state = SimpleNamespace(
        db=db, experimenter='test', animal='Test', training='Yes',
        runclass='NTD', runnumber='', siteid='', penname='', channelcount='',
        note='', io=None, audio='Free-field', save_data=True,
        preferences=None, base_folder=tmp_path / 'psi',
        logging_level='info',
        experiment=SimpleNamespace(name='NTD-gonogo-np', plugins=[]),
        saved=[],
    )
    state._update = lambda: None
    state._update_choices = lambda: None
    state._update_site = lambda: CellDbLauncher._update_site(state)
    state._save_results = lambda rawdata, psipath: state.saved.append(rawdata)
    state.launch = lambda: CellDbLauncher.launch_subprocess(state)
    state._update_site()
    return state


def psi_exits(monkeypatch, returncode):
    def check_output(args, **kw):
        if returncode:
            raise subprocess.CalledProcessError(returncode, args)
        return b''
    monkeypatch.setattr(subprocess, 'check_output', check_output)


def psi_interrupted(monkeypatch):
    # Ctrl-C in the console reaches the launcher as well as psi, while the
    # launcher waits in check_output.
    def check_output(args, **kw):
        raise KeyboardInterrupt
    monkeypatch.setattr(subprocess, 'check_output', check_output)


def test_moves_to_the_next_run_after_a_run(launcher, monkeypatch):
    psi_exits(monkeypatch, 0)
    assert launcher.runnumber == '1'
    launcher.launch()
    assert launcher.runnumber == '2'
    assert len(launcher.saved) == 1


def test_moves_to_the_next_run_after_a_crash(launcher, db, monkeypatch):
    # psi exiting with an error used to skip the recount, so the launcher
    # stayed on the crashed run's number, and the next launch asked celldb
    # for a run that already existed: KeyError: 'parmbase'.
    psi_exits(monkeypatch, 1)
    launcher.launch()
    assert launcher.runnumber == '2'
    # The crashed run's results are not saved.
    assert launcher.saved == []

    launcher.launch()
    assert launcher.runnumber == '3'
    parmfiles = list(db.get_rawdata(siteid=launcher.siteid)['parmfile'])
    assert [p.rsplit('_', 1)[-1] for p in parmfiles] == ['1', '2']


def test_moves_to_the_next_run_after_ctrl_c(launcher, db, monkeypatch):
    # Ctrl-C (e.g., to break a frozen psi) raised KeyboardInterrupt in the
    # launcher too, which skipped the recount just as a crash did.
    psi_interrupted(monkeypatch)
    launcher.launch()
    assert launcher.runnumber == '2'
    assert launcher.saved == []

    psi_exits(monkeypatch, 0)
    launcher.launch()
    assert launcher.runnumber == '3'
    assert len(launcher.saved) == 1
