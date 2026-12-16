"""Optional runtime-built native BP128 codec with a safe pure-Python fallback.

The C++ source (``native/bp128_codec.cpp``) is compiled on first use with the system compiler and cached under
``~/.cache/memoria/bp128`` (no binary is shipped, and no ``-march`` flags are used, so the one library runs on
every x86-64 CPU and picks its kernel at run time).  When the platform, compiler or ABI is unsuitable nothing
breaks: callers get ``None`` / ``available() == False`` and use the Python reference implementation, which
produces byte-identical results.

Environment
    MEMORIA_BP128_NATIVE=off          never use the native library
    MEMORIA_BP128_SIMD=1              build with the optional AVX2/AVX-512 kernels (default: portable scalar only)
    MEMORIA_BP128_KERNEL=auto|scalar|avx2|avx512   force a decode kernel (error status if not available here)
    MEMORIA_BP128_PREFER_AVX512=1     with the SIMD build, let `auto` choose AVX-512 (VBMI) over AVX2 (see docs/BP128.md)
    MEMORIA_BP128_FORCE_SCALAR=1      legacy alias for MEMORIA_BP128_KERNEL=scalar
    MEMORIA_CPU_FEATURES=...          restrict usable instruction sets (see ``core.cpu``)
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

try:                                  # numpy is a core dependency, but never make the codec import fail on it
    import numpy as np
except Exception:                     # pragma: no cover
    np = None

_SOURCE = Path(__file__).parent / "native" / "bp128_codec.cpp"
ABI_VERSION = 2
_LIB = None
_ERROR: Optional[str] = None
_BACKEND = "python-scalar"
_KERNEL_IDS = {"auto": 0, "scalar": 1, "avx2": 2, "avx512": 3}
_KERNEL_NAMES = {1: "scalar", 2: "avx2", 3: "avx512"}

#: native error code -> message (same wording as the Python reference where one exists)
ERRORS = {
    -1: "invalid arguments",
    -2: "truncated BP128 block header",
    -3: "invalid BP128 block header",
    -4: "truncated BP128 posting block",
    -5: "invalid decoded posting",
    -6: "truncated or oversized varint",
    -7: "posting payload has trailing or unconsumed bytes",
    -8: "output buffer too small",
    -9: "document IDs must be ascending with uint32 deltas",
    -10: "term frequency must be a positive uint32",
    -11: "document IDs must be ascending",
    -12: "internal chunk length error",
}


class NativeCodecError(ValueError):
    """The native decoder/encoder rejected its input (mirrors the reference's ``BP128Error`` cases)."""

    def __init__(self, code: int):
        super().__init__(ERRORS.get(code, f"native codec error {code}"))
        self.code = code


def _simd_requested() -> bool:
    return os.environ.get("MEMORIA_BP128_SIMD", "0").lower() in {"1", "on", "true", "yes"}


def _disabled() -> bool:
    return os.environ.get("MEMORIA_BP128_NATIVE", "auto").lower() in {"0", "off", "false", "no"}


def _compile() -> Optional[Path]:
    global _ERROR
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64", "i386", "i686"}:
        _ERROR = "native runtime build currently supports Linux x86"
        return None
    compiler = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if not compiler:
        _ERROR = "no C++ compiler found"
        return None
    source = _SOURCE.read_bytes()
    simd = _simd_requested()
    digest = hashlib.sha256(source + compiler.encode() + str(ABI_VERSION).encode() + (b"simd" if simd else b"")).hexdigest()[:16]
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "memoria" / "bp128"
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"libbp128_{digest}.so"
    if library.exists():
        return library
    fd, tmp_name = tempfile.mkstemp(prefix="bp128-", suffix=".so", dir=cache)
    os.close(fd)
    try:
        # -ffp-contract=off: BM25 accumulation must use plain IEEE double operations (bit-identical to Python)
        flags = ["-DBP128_SIMD=1"] if simd else []
        subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", *flags, "-fPIC", "-shared", str(_SOURCE), "-o", tmp_name],
                       check=True, capture_output=True, text=True)
        os.replace(tmp_name, library)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return library


def _bind(lib) -> None:
    u32p, u64p, u8p = ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p
    lib.bp128_abi_version.restype = ctypes.c_uint32
    lib.bp128_cpu_features.restype = ctypes.c_uint32
    lib.bp128_simd_build.restype = ctypes.c_int
    lib.bp128_set_allowed_features.argtypes = [ctypes.c_uint32]
    lib.bp128_set_kernel.argtypes = [ctypes.c_int]
    lib.bp128_set_kernel.restype = ctypes.c_int
    lib.bp128_active_kernel.restype = ctypes.c_int
    lib.bp128_unpack_block.argtypes = [u32p, ctypes.c_uint32, u32p, ctypes.c_int]
    lib.bp128_unpack_block.restype = ctypes.c_int
    lib.bp128_unpack_block_ex.argtypes = [u8p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int, u32p]
    lib.bp128_unpack_block_ex.restype = ctypes.c_int
    lib.bp128_decode_postings.argtypes = [u8p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, u64p, u32p]
    lib.bp128_decode_postings.restype = ctypes.c_int64
    lib.bp128_encode_bound.argtypes = [ctypes.c_uint64]
    lib.bp128_encode_bound.restype = ctypes.c_uint64
    lib.bp128_encode_postings.argtypes = [ctypes.c_uint64, u64p, u32p, ctypes.c_uint64, ctypes.c_int, u8p,
                                          ctypes.c_uint64, u64p]
    lib.bp128_encode_postings.restype = ctypes.c_int64
    lib.bp128_lookup_doc_lengths.argtypes = [u8p, ctypes.c_uint64, u64p, ctypes.c_uint64, u32p]
    lib.bp128_lookup_doc_lengths.restype = ctypes.c_int64
    lib.bp128_accumulate_scores.argtypes = [u8p, ctypes.c_uint64, u64p, u32p, ctypes.c_uint64, ctypes.c_double,
                                            ctypes.c_double, ctypes.c_double, ctypes.c_double,
                                            ctypes.POINTER(ctypes.c_double), ctypes.c_void_p]
    lib.bp128_accumulate_scores.restype = ctypes.c_int64
    lib.bp128_lookup_rows.argtypes = [u8p, ctypes.c_uint64, u64p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int64), u32p]
    lib.bp128_lookup_rows.restype = ctypes.c_int64


def _load():
    global _LIB, _ERROR, _BACKEND
    if _LIB is not None:
        return _LIB
    if _ERROR is not None or _disabled() or np is None:
        if np is None and _ERROR is None:
            _ERROR = "numpy is unavailable"
        return None
    try:
        from core import cpu
        path = _compile()
        if path is None:
            return None
        lib = ctypes.CDLL(str(path))
        _bind(lib)
        if lib.bp128_abi_version() != ABI_VERSION:
            _ERROR = f"native ABI mismatch (library {lib.bp128_abi_version()}, expected {ABI_VERSION})"
            return None
        detected = cpu.detect(lib.bp128_cpu_features())
        lib.bp128_set_allowed_features(cpu.encode_mask(cpu.apply_overrides(detected.features)))
        requested = os.environ.get("MEMORIA_BP128_KERNEL", "auto").lower()
        if os.environ.get("MEMORIA_BP128_FORCE_SCALAR") == "1":
            requested = "scalar"
        if requested not in _KERNEL_IDS:
            _ERROR = f"MEMORIA_BP128_KERNEL={requested!r} is not one of {sorted(_KERNEL_IDS)}"
            return None
        if os.environ.get("MEMORIA_BP128_PREFER_AVX512", "0").lower() in {"1", "on", "true", "yes"}:
            lib.bp128_set_auto_prefer_avx512(1)
        if lib.bp128_set_kernel(_KERNEL_IDS[requested]) < 0:
            _ERROR = (f"kernel {requested!r} is not available ({'SIMD build' if lib.bp128_simd_build() else 'portable build without SIMD kernels; set MEMORIA_BP128_SIMD=1'}; "
                      f"usable CPU features: {sorted(cpu.apply_overrides(detected.features))})")
            return None
        _LIB = lib
        _BACKEND = "native"
        return _LIB
    except Exception as exc:
        _ERROR = f"native codec unavailable: {exc}"
        return None


def available() -> bool:
    return _load() is not None


def active_kernel() -> str:
    lib = _load()
    return _KERNEL_NAMES.get(lib.bp128_active_kernel(), "scalar") if lib else "python"


def set_kernel(name: str) -> str:
    """Select a kernel at run time; returns the kernel now active. Raises if unsupported on this CPU."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"native codec unavailable: {_ERROR}")
    if name not in _KERNEL_IDS:
        raise ValueError(f"kernel must be one of {sorted(_KERNEL_IDS)}")
    if lib.bp128_set_kernel(_KERNEL_IDS[name]) < 0:
        raise RuntimeError(f"kernel {name!r} is not available (unsupported on this CPU, masked by MEMORIA_CPU_FEATURES, "
                           "or the library was built without SIMD kernels: set MEMORIA_BP128_SIMD=1)")
    return active_kernel()


def set_auto_prefer_avx512(prefer: bool) -> None:
    lib = _load()
    if lib is not None:
        lib.bp128_set_auto_prefer_avx512(1 if prefer else 0)


def status() -> dict:
    lib = _load()
    info = {"available": lib is not None, "backend": _BACKEND if lib else "python-scalar", "error": _ERROR}
    if lib is not None:
        from core import cpu
        lib.bp128_native_version.restype = ctypes.c_char_p
        info.update(abi=ABI_VERSION, kernel=active_kernel(), version=lib.bp128_native_version().decode(),
                    simd_build=bool(lib.bp128_simd_build()),
                    cpu_features=sorted(cpu.decode_mask(lib.bp128_cpu_features())))
    return info


# ----------------------------------------------------------------------------------------
# buffers
# ----------------------------------------------------------------------------------------

def _view(buffer):
    """Read-only uint8 numpy view of bytes / bytearray / memoryview / mmap (no copy)."""
    return np.frombuffer(buffer, dtype=np.uint8)


# ----------------------------------------------------------------------------------------
# whole-list decode / encode
# ----------------------------------------------------------------------------------------

def decode_postings(buffer, offset: int, length: int, df: int) -> Optional[Tuple["np.ndarray", "np.ndarray"]]:
    """Decode one term's postings -> ``(doc_ids uint64[df], tfs uint32[df])``; ``None`` if native is unavailable.

    Raises :class:`NativeCodecError` for malformed data (the same inputs the Python reference rejects).
    """
    lib = _load()
    if lib is None:
        return None
    raw = _view(buffer)
    end = offset + length
    if offset < 0 or length < 0 or end > raw.size:
        raise NativeCodecError(-4)
    docs = np.empty(df, dtype=np.uint64)
    tfs = np.empty(df, dtype=np.uint32)
    base = raw.ctypes.data + offset
    code = lib.bp128_decode_postings(base, length, raw.size - end, df,
                                     docs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                     tfs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    if code < 0:
        raise NativeCodecError(int(code))
    return docs, tfs


def encode_postings(docs, tfs, prev: int = 0, final: bool = True) -> Optional[Tuple[bytes, int]]:
    """Encode ascending ``(doc, tf)`` arrays -> ``(bytes, last_doc_id)``; ``None`` if native is unavailable.

    A non-final chunk must hold a multiple of 128 postings; pass the returned ``last_doc_id`` as ``prev`` of the next.
    """
    lib = _load()
    if lib is None:
        return None
    docs = np.ascontiguousarray(docs, dtype=np.uint64)
    tfs = np.ascontiguousarray(tfs, dtype=np.uint32)
    if docs.shape != tfs.shape or docs.ndim != 1:
        raise ValueError("docs and tfs must be 1-D arrays of equal length")
    n = int(docs.size)
    out = (ctypes.c_uint8 * int(lib.bp128_encode_bound(n)))()
    last = ctypes.c_uint64(prev)
    code = lib.bp128_encode_postings(prev, docs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                     tfs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n, 1 if final else 0,
                                     ctypes.addressof(out), ctypes.sizeof(out), ctypes.byref(last))
    if code < 0:
        raise NativeCodecError(int(code))
    return bytes(memoryview(out)[:code]), int(last.value)


def lookup_doc_lengths(table, count: int, ids) -> Optional["np.ndarray"]:
    """Lengths for ascending ``ids`` from a ``(uint64 id, uint32 length)`` table; ``None`` if native is unavailable.

    Raises ``KeyError(missing_id)`` for an id that is not in the table.
    """
    lib = _load()
    if lib is None:
        return None
    ids = np.ascontiguousarray(ids, dtype=np.uint64)
    out = np.empty(ids.size, dtype=np.uint32)
    raw = _view(table) if count else np.zeros(1, dtype=np.uint8)
    code = lib.bp128_lookup_doc_lengths(raw.ctypes.data, count, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                        ids.size, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    if code:
        raise KeyError(int(ids[code - 1]))
    return out


def accumulate_scores(table, count: int, ids, tfs, idf: float, k1: float, b: float, avgdl: float, scores, touched) -> bool:
    """Add one term's BM25 contributions into ``scores`` (float64[count]) / ``touched`` (uint8[count]) in place.

    Returns False if native is unavailable. Raises ``KeyError(missing_id)`` for an id absent from the table.
    """
    lib = _load()
    if lib is None:
        return False
    ids = np.ascontiguousarray(ids, dtype=np.uint64)
    tfs = np.ascontiguousarray(tfs, dtype=np.uint32)
    raw = _view(table) if count else np.zeros(1, dtype=np.uint8)
    code = lib.bp128_accumulate_scores(raw.ctypes.data, count, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                                       tfs.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), ids.size, idf, k1, b, avgdl,
                                       scores.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), touched.ctypes.data)
    if code:
        raise KeyError(int(ids[code - 1]))
    return True


def lookup_rows(table, count: int, ids) -> Optional[Tuple["np.ndarray", "np.ndarray"]]:
    """Like :func:`lookup_doc_lengths` but also returns each id's row index: ``(rows int64[], lengths uint32[])``."""
    lib = _load()
    if lib is None:
        return None
    ids = np.ascontiguousarray(ids, dtype=np.uint64)
    lengths = np.empty(ids.size, dtype=np.uint32)
    rows = np.empty(ids.size, dtype=np.int64)
    raw = _view(table) if count else np.zeros(1, dtype=np.uint8)
    code = lib.bp128_lookup_rows(raw.ctypes.data, count, ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ids.size,
                                 rows.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                                 lengths.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
    if code:
        raise KeyError(int(ids[code - 1]))
    return rows, lengths


# ----------------------------------------------------------------------------------------
# legacy single-block API (kept for existing callers/tests)
# ----------------------------------------------------------------------------------------

def unpack_words(data, offset: int, width: int):
    """Return decoded 128 values and selected native kernel, or None."""
    lib = _load()
    if lib is None:
        return None
    count = 4 * width
    raw = bytes(data[offset:offset + count * 4])
    if len(raw) != count * 4:
        return None
    src = (ctypes.c_uint32 * count).from_buffer_copy(raw)
    dst = (ctypes.c_uint32 * 128)()
    force_scalar = int(os.environ.get("MEMORIA_BP128_FORCE_SCALAR", "0") == "1")
    status_code = lib.bp128_unpack_block(src, width, dst, force_scalar)
    if status_code < 0:
        return None
    return list(dst), ("avx2" if status_code == 2 else "native-scalar")
