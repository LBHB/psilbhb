'''
The offline celldb (PSILBHB_CELLDB_OFFLINE): the calls the celldb launcher
makes, against a local SQLite file.
'''
import datetime

import numpy as np
import pandas as pd
import pytest

from psilbhb.util.celldb import celldb


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setenv('PSILBHB_CELLDB_OFFLINE', 'True')
    monkeypatch.setenv('PSILBHB_CELLDB_OFFLINE_PATH',
                       str(tmp_path / 'celldb.sqlite'))
    monkeypatch.setenv('PSI_DATA_ROOT', str(tmp_path / 'data'))
    monkeypatch.setenv('PSILBHB_VIDEO_ROOT', str(tmp_path / 'video'))
    monkeypatch.setenv('PSILBHB_MYSQL_TESTMODE', 'False')
    db = celldb()
    db.user = 'test'
    db.animal = 'Test'
    db.training = True
    return db


def test_lists_the_test_animal_and_experimenter(db):
    assert list(db.get_animals()['animal']) == ['Test']
    assert list(db.get_users()['userid']) == ['test']


def test_launcher_startup(db):
    '''
    What the launcher shows before the first run of the day (it creates
    nothing).
    '''
    assert db.get_current_penname(create_if_missing=False) == 'TST001T'
    site = db.get_current_site(create_if_missing=False)
    assert site['cellid'] == 'TST001Ta'
    assert len(db.get_rawdata(siteid=site['cellid'])) == 0
    assert db.last_pen_data().loc[0, 'penname'] == 'TST000T'


def run(db, filenum):
    return db.create_rawfile(
        siteid='TST001Ta', runclass='NTD', filenum=filenum,
        behavior='active', note='', pupil=True, psi_format=True,
        dataroot='D:/data', rawroot='E:/oe')


def test_runs_are_saved_and_numbered(db):
    rawdata = run(db, 1)
    year = datetime.date.today().strftime('%Y')
    assert rawdata['resppath'] == f'E:/oe/Test/training{year}/'
    assert rawdata['parmbase'].endswith('_NTD_1')
    # The penetration of the day was created, and the run is under it.
    assert db.last_pen_data().loc[0, 'penname'] == 'TST001T'
    assert db.get_current_penname() == 'TST001T'
    saved = db.get_rawdata(siteid='TST001Ta')
    assert list(saved['id']) == [rawdata['rawid']]
    assert saved.loc[0, 'runclass'] == 'NTD'

    second = run(db, 2)
    assert list(db.get_rawdata(siteid='TST001Ta')['id']) == \
        [rawdata['rawid'], second['rawid']]


def test_results_are_saved(db):
    rawid = run(db, 1)['rawid']
    # As the launcher saves them after a run: new columns, numpy values and
    # nan.
    db.sqlupdate('gDataRaw', rawid, d={'trials': np.int64(10), 'rt': np.nan,
                                       'runclass': 'NTD'})
    db.save_data(rawid, {'level': 60, 'sound_path': 'x'}, parmtype=0)
    db.save_data(rawid, {'trials': 10}, parmtype=1)
    row = db.get_rawdata(rawid=rawid).loc[0]
    assert row['trials'] == 10
    # nan is saved as NULL.
    assert pd.isna(row['rt'])
    assert db.read_data(rawid) is not None
    data = db.pd_query(f'SELECT name, svalue FROM gData WHERE rawid={rawid}')
    assert sorted(data['name']) == ['level', 'sound_path', 'trials']


def test_database_persists(db):
    rawid = run(db, 1)['rawid']
    again = celldb()
    assert list(again.get_rawdata(siteid='TST001Ta')['id']) == [rawid]


def test_test_mode_does_not_stop_offline_writes(db, monkeypatch):
    '''
    Test mode keeps writes off the server. Offline, the launcher needs them
    (it looks up the penetration it just created).
    '''
    monkeypatch.setenv('PSILBHB_MYSQL_TESTMODE', 'True')
    db = celldb()
    db.user, db.animal, db.training = 'test', 'Test', True
    assert not db.TESTMODE
    rawid = run(db, 1)['rawid']
    assert list(db.get_rawdata(siteid='TST001Ta')['id']) == [rawid]


def test_unconfigured_server_says_so(monkeypatch):
    monkeypatch.setenv('PSILBHB_CELLDB_OFFLINE', 'False')
    db = celldb()
    db.MYSQL_HOST = None
    with pytest.raises(ValueError, match='PSILBHB_CELLDB_OFFLINE'):
        db.get_animals()
