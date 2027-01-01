"""The portable default build and the opt-in SIMD build: each correct, each honest about what it contains."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from core import cpu
from retrieval.backends import native_codec as N

REPO = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not N.available(), reason="native codec unavailable")


def child(code, **env):
    full = dict(os.environ, PYTHONPATH=str(REPO))
    full.update(env)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=full, cwd=REPO)


def test_default_build_is_portable_scalar_only():
    result = child("from retrieval.backends import native_codec as n; s = n.status(); print(s['simd_build'], s['kernel'])",
                   MEMORIA_BP128_SIMD="0", MEMORIA_BP128_KERNEL="auto")
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "scalar"]


def test_asking_the_default_build_for_a_simd_kernel_is_a_clear_error_not_a_silent_fallback():
    result = child("from retrieval.backends import native_codec as n; s = n.status(); print(s['available'], s['error'])",
                   MEMORIA_BP128_SIMD="0", MEMORIA_BP128_KERNEL="avx2")
    assert result.stdout.startswith("False") and "MEMORIA_BP128_SIMD=1" in result.stdout


def test_cpu_detection_is_reported_even_in_the_default_build():
    result = child("import json; from retrieval.backends import native_codec as n; print(json.dumps(n.status()['cpu_features']))",
                   MEMORIA_BP128_SIMD="0")
    import json
    assert set(json.loads(result.stdout)) == set(cpu.detect(None).features)


needs_avx2 = pytest.mark.skipif("avx2" not in cpu.detect().features, reason="CPU has no AVX2")


@needs_avx2
def test_simd_build_selects_avx2_by_default_and_reports_it():
    result = child("from retrieval.backends import native_codec as n; s = n.status(); print(s['simd_build'], s['kernel'])",
                   MEMORIA_BP128_SIMD="1")
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["True", "avx2"]


@needs_avx2
def test_simd_build_passes_the_full_native_and_equivalence_suites():
    """Re-run the differential suites against the SIMD kernels (they are not exercised by the default build)."""
    env = dict(os.environ, PYTHONPATH=str(REPO), MEMORIA_BP128_SIMD="1")
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short",
                             "tests/test_bp128_native.py", "tests/test_bp128_equivalence.py"],
                            capture_output=True, text=True, env=env, cwd=REPO, timeout=600)
    assert result.returncode == 0, result.stdout[-2500:]
    assert "passed" in result.stdout and "failed" not in result.stdout
