"""Test isolation: the suite must not depend on the settings of whoever runs it.

``cache.config`` reads ``config.toml`` and ``MEMORY_*`` variables when first imported, so this has
to happen here, at conftest import, before any test module is collected. Child processes started by
tests inherit the isolated environment.

Set ``MEMORIA_TEST_USE_USER_CONFIG=1`` to deliberately run against your own configuration.
"""
import atexit
import os
import shutil
import sys
import tempfile

if os.environ.get("MEMORIA_TEST_USE_USER_CONFIG") != "1":
    _home = tempfile.mkdtemp(prefix="memoria-test-home-")
    atexit.register(shutil.rmtree, _home, ignore_errors=True)
    for _name in [n for n in os.environ if n.startswith("MEMORY_")]:
        del os.environ[_name]
    # The repository ships no model weights. This one variable lets tests that embed use a model kept elsewhere.
    if os.environ.get("MEMORIA_TEST_EMBEDDING_MODEL"):
        os.environ["MEMORY_EMBEDDING_MODEL"] = os.environ["MEMORIA_TEST_EMBEDDING_MODEL"]
    os.environ["XDG_CONFIG_HOME"] = os.path.join(_home, "config")
    os.environ["XDG_DATA_HOME"] = os.path.join(_home, "data")
    if sys.platform == "darwin":          # platformdirs does not rely on XDG variables there
        os.environ["HOME"] = _home


# ---- Runaway-test guard --------------------------------------------------------------------------
# A test that loops (for example on end of input) is failed after its time limit instead of running
# for ever. If it cannot be interrupted, the whole run is killed with a traceback a little later.
#   MEMORIA_TEST_TIMEOUT=<seconds>   default limit per test (180)
#   @pytest.mark.time_limit(10)      limit for one test
import faulthandler
import signal
import threading

import pytest

_DEFAULT_LIMIT = float(os.environ.get("MEMORIA_TEST_TIMEOUT", "180"))
_stderr_fd = None


class TestRanTooLong(BaseException):
    """BaseException, so that ``except Exception`` in the code under test cannot swallow it."""


def pytest_configure(config):
    config.addinivalue_line("markers", "time_limit(seconds): fail the test if it runs longer than this")


def _limit(item):
    marker = item.get_closest_marker("time_limit")
    return float(marker.args[0]) if marker else _DEFAULT_LIMIT


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    # Between phases pytest has not redirected fd 2, so this is the real terminal. (Duplicating it in
    # pytest_configure meant touching pytest's capture, which hid every collection error.)
    global _stderr_fd
    if _stderr_fd is None:
        _stderr_fd = os.dup(2)
    faulthandler.dump_traceback_later(_limit(item) * 2 + 5, exit=True, file=_stderr_fd)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    # SIGALRM exists on Linux and macOS; elsewhere only the last-resort kill above applies.
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return
    limit = _limit(item)

    def expire(signum, frame):
        raise TestRanTooLong(f"test exceeded its {limit:g}s time limit")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, limit)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
