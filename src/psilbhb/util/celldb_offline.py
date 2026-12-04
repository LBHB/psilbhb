'''
A local stand-in for celldb, for testing the celldb launcher without the
server (set ``PSILBHB_CELLDB_OFFLINE``).

It is a SQLite file (``PSILBHB_CELLDB_OFFLINE_PATH``) with the celldb tables
the launcher uses, so `celldb` runs its usual queries against it, and
penetrations, sites and runs are created and numbered as on the server. The
file is created on first use with one animal (``Test``, cell prefix ``TST``)
and one experimenter (``test``). Delete it to start over.

Writes may name columns this schema does not list (e.g., the results saved
after a run). Those columns are added as they are written.
'''
import logging

from sqlalchemy import inspect, text

log = logging.getLogger(__name__)


#: The columns of each table, besides `id`. Only the columns that are read
#: (or that a query filters on) have to be listed here.
SCHEMA = {
    'gUserPrefs': ['userid', 'email', 'active'],
    'gAnimal': ['animal', 'lab', 'species', 'onschedule', 'cellprefix'],
    'gRunClass': ['name', 'stimclass', 'task'],
    'gPenetration': [
        'penname', 'animal', 'well', 'pendate', 'who', 'fixtime', 'ear',
        'rackid', 'racknotes', 'speakernotes', 'probenotes', 'electrodenotes',
        'training', 'numchans', 'addedby', 'info',
    ],
    'gCellMaster': [
        'siteid', 'cellid', 'penid', 'penname', 'animal', 'well', 'training',
        'findtime', 'area', 'comments', 'addedby', 'info',
    ],
    'gSingleCell': [
        'siteid', 'cellid', 'masterid', 'penid', 'channel', 'unit', 'channum',
        'addedby', 'info',
    ],
    'gDataRaw': [
        'cellid', 'masterid', 'runclass', 'runclassid', 'training',
        'resppath', 'parmfile', 'eyewin', 'eyecalfile', 'respfileevp',
        'respfile', 'task', 'comments', 'stimclass', 'behavior', 'timejuice',
        'fixtime', 'time', 'addedby', 'info',
    ],
    'gData': [
        'name', 'value', 'svalue', 'datatype', 'siteid', 'penid', 'masterid', 'rawid',
        'parmtype', 'addedby', 'info',
    ],
}


SEED = {
    'gUserPrefs': [{'userid': 'test', 'email': '', 'active': 1}],
    'gAnimal': [{'animal': 'Test', 'lab': 'lbhb', 'species': 'ferret',
                 'onschedule': 1, 'cellprefix': 'TST'}],
    # A past penetration (training and physiology), so that the first run
    # creates the next one, as for an animal on the server. celldb does not
    # create the first penetration of an animal.
    'gPenetration': [
        {'penname': 'TST000T', 'animal': 'Test', 'pendate': '2000-01-01',
         'training': 1, 'numchans': 0, 'addedby': 'test',
         'info': 'psilbhb.celldb_offline'},
        {'penname': 'TST000', 'animal': 'Test', 'pendate': '2000-01-01',
         'training': 0, 'numchans': 0, 'addedby': 'test',
         'info': 'psilbhb.celldb_offline'},
    ],
}


def create(engine):
    '''
    Create the tables that are missing and, in a new file, add the test
    animal and experimenter.
    '''
    existing = set(inspect(engine).get_table_names())
    with engine.begin() as conn:
        for table, columns in SCHEMA.items():
            if table in existing:
                continue
            cols = ', '.join(f'"{c}"' for c in columns)
            conn.execute(text(f'CREATE TABLE "{table}" '
                              f'(id INTEGER PRIMARY KEY, {cols})'))
            for row in SEED.get(table, []):
                insert(conn, table, row)
    log.info('Using the offline celldb at %s', engine.url.database)


def add_columns(conn, table, columns):
    '''
    Add the columns of `columns` that `table` does not have.
    '''
    existing = {c['name'] for c in inspect(conn).get_columns(table)}
    for column in columns:
        if column not in existing:
            conn.execute(text(f'ALTER TABLE "{table}" ADD COLUMN "{column}"'))


def insert(conn, table, row):
    '''
    Insert (or replace) `row`, a dict of column values. Returns the row's
    id.
    '''
    add_columns(conn, table, row)
    cols = ', '.join(f'"{c}"' for c in row)
    params = ', '.join(f':p{i}' for i in range(len(row)))
    values = {f'p{i}': python_value(v) for i, v in enumerate(row.values())}
    sql = f'REPLACE INTO "{table}" ({cols}) VALUES ({params})'
    return conn.execute(text(sql), values).lastrowid


def update(conn, table, idfield, id, row):
    '''
    Set the columns of `row` (a dict of column values) in the rows where
    `idfield` is `id`.
    '''
    add_columns(conn, table, row)
    assign = ', '.join(f'"{c}"=:p{i}' for i, c in enumerate(row))
    values = {f'p{i}': python_value(v) for i, v in enumerate(row.values())}
    values['id'] = python_value(id)
    sql = f'UPDATE "{table}" SET {assign} WHERE "{idfield}"=:id'
    conn.execute(text(sql), values)


def python_value(value):
    '''
    Convert numpy scalars (e.g., from a DataFrame row), which SQLite cannot
    store, to Python ones.
    '''
    if hasattr(value, 'item'):
        return value.item()
    return value


def ensure_runclass(conn, name):
    '''
    Add run class `name` if it is missing. The server lists every run class;
    here they are added as they are used.
    '''
    found = conn.execute(text('SELECT id FROM gRunClass WHERE name=:name'),
                         {'name': name}).first()
    if found is None:
        insert(conn, 'gRunClass', {'name': name, 'stimclass': '', 'task': ''})
