"""Compile the native codec with AddressSanitizer + UBSan and run its C++ self-test (default and SIMD builds).

Buffers in the self-test are allocated with exact slack, so any read past the margin a kernel was promised is an error.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "retrieval/backends/native/bp128_codec.cpp"
TEST = REPO / "tests/native/bp128_selftest.cpp"
COMPILER = shutil.which("g++") or shutil.which("clang++")

pytestmark = pytest.mark.skipif(COMPILER is None, reason="no C++ compiler")


def build(tmp_path, *flags):
    exe = tmp_path / "selftest"
    cmd = [COMPILER, "-std=c++17", "-O1", "-g", "-ffp-contract=off", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
           "-fno-sanitize-recover=all", *flags, str(TEST), str(SRC), "-o", str(exe)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        if "sanitize" in result.stderr or "libasan" in result.stderr or "libubsan" in result.stderr:
            pytest.skip("sanitizer runtime not available")
        pytest.fail(result.stderr[-2000:])
    return exe


@pytest.mark.parametrize("flags", [(), ("-DBP128_SIMD=1",)], ids=["default-build", "simd-build"])
def test_selftest_is_clean_under_sanitizers(tmp_path, flags):
    run = subprocess.run([str(build(tmp_path, *flags))], capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    assert run.stdout.strip().endswith("OK")
