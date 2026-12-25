"""Recover private training directories recorded by a trusted release journal."""

import os
import re
import secrets
import shutil
import stat
import warnings
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

# The trainer completed normally but could not select an improving protected step.
NO_IMPROVEMENT = 42

_PREFIX = ".slie-fit-"


def _open(root):
    return os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def _identity(info):
    return f"{info.st_dev}:{info.st_ino}"


def _remove(root, fd, identity):
    # The artifact store is single-writer. Never follow a replacement or a
    # nested symlink, even when an administrator moved the old directory.
    info = os.fstat(fd)
    if (
        _identity(info) != identity
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
        or not shutil.rmtree.avoids_symlink_attacks
    ):
        raise PermissionError("unverified training directory")
    if root.exists():
        if not os.path.samestat(root.lstat(), info):
            raise PermissionError("training directory replaced")
        shutil.rmtree(root)


def _after_trainer(root, fd, identity):
    import fcntl

    # No SQLite connection crosses the thread boundary. A later reopen drops
    # the stale row if the directory has already disappeared.
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _remove(root, fd, identity)
    except OSError:
        warnings.warn("deferred training cleanup failed", RuntimeWarning)
    finally:
        os.close(fd)


def recover(journal):
    """Called once under exclusive journal ownership, before serving."""
    import fcntl

    db = journal.db
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_scratch'"
    ).fetchone():
        return
    for name, identity in db.execute(
        "SELECT path, identity FROM training_scratch"
    ).fetchall():
        root = Path(name)
        if not root.is_absolute() or not re.fullmatch(
            _PREFIX + "[0-9a-f]{32}", root.name
        ):
            raise ValueError("invalid training directory record")
        try:
            fd = _open(root)
        except FileNotFoundError:
            pass
        else:
            try:
                if _identity(os.fstat(fd)) != identity:
                    raise PermissionError("training directory replaced")
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    Thread(
                        target=_after_trainer, args=(root, fd, identity), daemon=True
                    ).start()
                    fd = None
                    continue
                _remove(root, fd, identity)
            finally:
                if fd is not None:
                    os.close(fd)
        with db:
            db.execute("DELETE FROM training_scratch WHERE path=?", (name,))


@contextmanager
def training_directory(pair, directory):
    """Commit identity before writing decisions. Only an empty dir can predate it."""
    import fcntl

    root = directory.resolve(strict=True) / (_PREFIX + secrets.token_hex(16))
    root.mkdir(mode=0o700)
    fd = _open(root)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = _identity(os.fstat(fd))
        registered = False
        try:
            with pair._lock:
                pair._check()
                db = pair._journal.db
                with db:
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS training_scratch "
                        "(path TEXT PRIMARY KEY, identity TEXT NOT NULL)"
                    )
                    db.execute(
                        "INSERT INTO training_scratch VALUES (?,?)",
                        (str(root), identity),
                    )
                registered = True
            yield root, fd
        finally:
            _remove(root, fd, identity)
            if registered:
                with pair._lock:
                    if pair._state != "closed":
                        with db:
                            db.execute(
                                "DELETE FROM training_scratch WHERE path=?",
                                (str(root),),
                            )
    finally:
        os.close(fd)
