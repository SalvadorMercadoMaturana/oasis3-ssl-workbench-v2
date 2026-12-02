"""Read-only access to the course LMDB (``data/dementia/mni-dataset.lmdb``).

Each value is a pickled dict for one session, keyed by the zero-padded CSV ``idx``:
``image`` (int16 MNI volume, 2 mm, shape (97, 115, 97), axes left->right,
posterior->anterior, inferior->superior), ``roi`` (FreeSurfer aparc+aseg labels, when the
session has a parcellation), ``original_code`` (session key) and ``study_name``.
The store is trusted local data; nothing here writes to it.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import lmdb

_ENVIRONMENTS: dict[str, lmdb.Environment] = {}
_ENV_PID = os.getpid()


def open_lmdb(path: str | Path) -> lmdb.Environment:
    """Open the store read-only (no lock, no readahead) for one pass over sessions."""
    return lmdb.open(str(path), readonly=True, lock=False, readahead=False)


def shared_lmdb(path: str | Path) -> lmdb.Environment:
    """One read-only environment per path and process (DataLoader workers reopen it)."""
    global _ENV_PID
    pid = os.getpid()
    if pid != _ENV_PID:
        _ENVIRONMENTS.clear()
        _ENV_PID = pid
    path = str(path)
    if path not in _ENVIRONMENTS:
        _ENVIRONMENTS[path] = lmdb.open(
            path, readonly=True, lock=False, readahead=False, max_readers=64
        )
    return _ENVIRONMENTS[path]


def read_payload(txn: Any, key: str) -> dict:
    """Return the session dict stored under ``key`` (``image``, ``roi``, ``original_code``...)."""
    value = txn.get(key.encode("ascii"))
    if value is None:
        raise KeyError(f"Missing LMDB key {key}")
    return pickle.loads(value)
