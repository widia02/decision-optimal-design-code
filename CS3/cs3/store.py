"""Result storage for CS3.

Rule of the package: every script that COMPUTES writes its results to data/,
and every script that makes a table or a figure only READS from data/.  The
figures and tables can therefore be redone at any time without repeating a
simulation.

Every JSON file starts with a "meta" block: when it was created, a hash of the
code that produced it, the Python/NumPy/SciPy versions, the ODE solver
tolerances and all settings of the run.  A number in a table can thus always be traced back to its run.
"""
import csv, datetime, glob, hashlib, json, os, platform
import numpy as np
from .physics import ODE_RTOL, ODE_ATOL

DATA = 'data'          # folder of the result files, relative to the case-study folder


def _jsonable(x):
    """Convert NumPy types and arrays into plain Python objects that the JSON
    format can store.  JSON has no NaN or infinity, so these become null."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and (x != x or x in (float('inf'), float('-inf'))):
        return None                      # JSON has no NaN/inf
    return x


def code_hash():
    """Short fingerprint of the cs3 package sources.  If two data files carry
    the same hash, they were produced by the same code."""
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for f in sorted(glob.glob(os.path.join(here, '*.py'))):
        h.update(open(f, 'rb').read())
    return h.hexdigest()[:12]


def meta(**settings):
    """The provenance block written at the top of every data file."""
    import scipy
    return {'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'code_hash': code_hash(), 'python': platform.python_version(),
            'numpy': np.__version__, 'scipy': scipy.__version__,
            'ode_tolerances': {'rtol': ODE_RTOL, 'atol': ODE_ATOL},
            'settings': _jsonable(settings)}


def save_json(name, payload, **settings):
    """Write data/<name> = {"meta": ..., **payload}."""
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    out = {'meta': meta(**settings), **_jsonable(payload)}
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'  wrote {path}', flush=True)
    return path


def load_json(name):
    """Read data/<name>."""
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def save_csv(name, rows, fields):
    """Write data/<name> as a table with one row per record (for spreadsheets
    and pandas).  Missing values are written as empty cells."""
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, name)
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in fields})
    print(f'  wrote {path}', flush=True)
    return path


def nan(x):
    """null read from a JSON file (Python None) -> NaN, for NumPy work."""
    return np.nan if x is None else x
