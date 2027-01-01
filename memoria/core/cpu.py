"""CPU feature detection and the feature-override policy.

Memoria never *assumes* an instruction set.  Optimised code paths (currently the BP128 posting-list
decoder) are selected at run time from what this CPU and operating system actually provide, and every
optimised path has a portable fallback that produces identical results.

Detection order (first that works wins):

1. the native library (``__builtin_cpu_supports``: checks both the CPU and that the OS saves the vector state)
2. ``/proc/cpuinfo`` flags on Linux
3. nothing known -> no optional features (the portable path is used)

Overrides (environment ``MEMORIA_CPU_FEATURES``) can only *remove* capability:

* unset / ``auto``        use everything detected
* ``none`` / ``baseline`` use no optional instruction sets
* ``avx2,bmi2``           allow only these (intersected with what the CPU has)
* ``-avx512vbmi,-avx512f`` allow everything detected except these

Asking for a feature the CPU lacks is not an error: it simply stays unavailable.  An unrecognised name is
an error (a typo must not silently change what runs).

``python -m core.cpu`` prints what was detected and which kernels would be used.
"""
from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass, field
from typing import FrozenSet, Iterable, Optional

#: instruction-set features Memoria knows how to use (name -> bit in the native library's mask)
FEATURE_BITS = {
    "avx2": 1 << 0,
    "bmi2": 1 << 1,
    "avx512f": 1 << 2,
    "avx512bw": 1 << 3,
    "avx512vl": 1 << 4,
    "avx512vbmi": 1 << 5,
}
KNOWN = frozenset(FEATURE_BITS)
ENV_VAR = "MEMORIA_CPU_FEATURES"


class CpuFeatureError(ValueError):
    """An invalid ``MEMORIA_CPU_FEATURES`` value."""


@dataclass(frozen=True)
class CpuInfo:
    machine: str
    model: str
    features: FrozenSet[str]
    source: str                     # "native" | "/proc/cpuinfo" | "none"
    notes: tuple = field(default_factory=tuple)

    def has(self, feature: str) -> bool:
        return feature in self.features


def _parse_cpuinfo(text: str):
    model, flags = "", set()
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key == "model name" and not model:
            model = value.strip()
        elif key in ("flags", "features") and not flags:
            flags = set(value.split())
    mapping = {"avx2": "avx2", "bmi2": "bmi2", "avx512f": "avx512f", "avx512bw": "avx512bw",
               "avx512vl": "avx512vl", "avx512_vbmi": "avx512vbmi", "avx512vbmi": "avx512vbmi"}
    return model, frozenset(mapping[f] for f in flags if f in mapping)


def decode_mask(mask: int) -> FrozenSet[str]:
    return frozenset(name for name, bit in FEATURE_BITS.items() if mask & bit)


def encode_mask(features: Iterable[str]) -> int:
    mask = 0
    for name in features:
        mask |= FEATURE_BITS[name]
    return mask


def detect(native_mask: Optional[int] = None, cpuinfo_text: Optional[str] = None) -> CpuInfo:
    """Detect CPU features. ``native_mask`` is the native library's own report when it is loaded."""
    machine = platform.machine().lower()
    model, features, source, notes = "", frozenset(), "none", []
    text = cpuinfo_text
    if text is None and sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as handle:
                text = handle.read()
        except OSError:
            text = None
    if text:
        model, from_proc = _parse_cpuinfo(text)
        features, source = from_proc, "/proc/cpuinfo"
    if native_mask is not None:
        features, source = decode_mask(native_mask), "native"
        if text:
            extra = _parse_cpuinfo(text)[1] - features
            if extra:
                notes.append(f"/proc/cpuinfo lists {sorted(extra)} that the native dispatcher did not enable")
    if machine not in ("x86_64", "amd64", "i386", "i686", "x86") and features:
        features, notes = frozenset(), notes + ["x86 features ignored on a non-x86 machine"]
    return CpuInfo(machine=machine, model=model, features=features, source=source, notes=tuple(notes))


def apply_overrides(detected: Iterable[str], spec: Optional[str] = None) -> FrozenSet[str]:
    """Features that may be *used*: ``detected`` restricted by ``MEMORIA_CPU_FEATURES`` (or ``spec``)."""
    detected = frozenset(detected)
    spec = os.environ.get(ENV_VAR, "") if spec is None else spec
    spec = spec.strip().lower()
    if spec in ("", "auto"):
        return detected
    if spec in ("none", "baseline", "scalar"):
        return frozenset()
    names = [part.strip() for part in spec.split(",") if part.strip()]
    unknown = [n.lstrip("-") for n in names if n.lstrip("-") not in KNOWN]
    if unknown:
        raise CpuFeatureError(f"{ENV_VAR}: unknown feature(s) {unknown}; known: {sorted(KNOWN)}")
    removals = {n[1:] for n in names if n.startswith("-")}
    allows = {n for n in names if not n.startswith("-")}
    if removals and allows:
        raise CpuFeatureError(f"{ENV_VAR}: mix either allowed names or '-name' removals, not both")
    return detected - removals if removals else detected & allows


def describe(native_mask: Optional[int] = None) -> dict:
    info = detect(native_mask)
    try:
        usable = sorted(apply_overrides(info.features))
        error = None
    except CpuFeatureError as exc:
        usable, error = [], str(exc)
    out = {"machine": info.machine, "model": info.model, "detected": sorted(info.features),
           "detection_source": info.source, "usable": usable, "override": os.environ.get(ENV_VAR) or None,
           "override_error": error, "notes": list(info.notes)}
    try:                                    # FAISS selects its own kernels; report them, never override them
        import faiss
        out["faiss_instruction_sets"] = sorted(getattr(faiss, "supported_instruction_sets", lambda: [])())
    except Exception:
        pass
    return out


def main() -> int:  # pragma: no cover - thin CLI
    report = describe()
    try:
        from retrieval.backends import native_codec
        report["bp128"] = native_codec.status()
    except Exception as exc:
        report["bp128"] = {"available": False, "error": str(exc)}
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
