# CPU feature detection and optimization policy

Memoria runs on any CPU. It does **not** assume AVX2, AVX-512 or any other instruction set; where it can use one, it
detects it at run time, and every optimised path has a portable fallback that produces identical results.

## Policy

1. **Nothing is compiled for a specific CPU.** There are no `-march=native` flags and no shipped binaries.
2. **Architecture-specific code is kept only if it demonstrably helps.** Every candidate is benchmarked against the
   existing implementation with `python -m benchmark.bp128_bench`. A kernel that is faster in isolation but changes no
   user-visible result stays out of the default build (see below).
3. **AVX-512 is never required, never assumed and not the default.** It is used only when explicitly selected and only
   when the CPU reports the exact feature set the kernel needs.
4. **Correctness before speed.** Fast paths are compared against the reference bit for bit, fuzzed with corrupted
   input, and run under AddressSanitizer/UBSan.

## What is detected

`python -m core.cpu` prints a JSON report: the CPU model, the features Memoria knows how to use (`avx2`, `bmi2`,
`avx512f`, `avx512bw`, `avx512vl`, `avx512vbmi`), where the detection came from, which are *usable* after overrides, and
the state of the native BP128 library.

Detection order: the native library (`__builtin_cpu_supports`, which also checks that the OS saves vector state) →
`/proc/cpuinfo` flags on Linux → nothing known (the portable path is used). x86 features are ignored on other
architectures.

## Overriding

`MEMORIA_CPU_FEATURES` can only **remove** capability, never add it:

| value | meaning |
|---|---|
| unset / `auto` | everything detected |
| `none` / `baseline` | no optional instruction sets |
| `avx2,bmi2` | only these (intersected with what the CPU has) |
| `-avx512vbmi,-avx512f` | everything detected except these |

A feature the CPU lacks simply stays unavailable. An unknown name, or mixing allow-names with `-removals`, is an error
(a typo must not silently change what runs); the native codec then reports the error in its status and the Python
reference is used.

## What is optimised, and what is not

| component | CPU-specific code | status |
|---|---|---|
| BP128 posting-list decode/encode, BM25 accumulation | portable scalar native code | **default** |
| BP128 AVX2 shuffle kernel, AVX-512 VBMI kernel | yes (`MEMORIA_BP128_SIMD=1`) | opt-in; decode 2–5× faster in isolation, **no measurable effect on query time** |
| dense vector search (FAISS) | FAISS selects its own AVX2/AVX-512 builds at import | not controlled by Memoria; reported by `python -m core.cpu` when FAISS exposes it |
| embedding (ONNX Runtime / PyTorch) | the runtime selects its own kernels | not controlled by Memoria |

### Why the SIMD kernels are not the default

On the development VM, decoding a 1,000,000-posting list takes 2.6 ms with the scalar kernel and 0.65 ms (AVX2) /
0.53 ms (AVX-512) with SIMD, but the whole query takes ~36 ms either way. Across three corpora the end-to-end change
was between −14% and +14% with a larger run-to-run spread. Details and method: [BP128](BP128.md#measurements).

The AVX2 kernel deliberately avoids gather instructions (slow on Haswell) and uses byte shuffles with variable shifts;
that design has been verified for correctness but **its speed on a real Haswell i7-4770 has not been measured** — the
numbers in these docs come from a different, noisy machine. To measure on yours:

```bash
python -m core.cpu
python -m benchmark.bp128_bench --encode --json haswell.json
MEMORIA_BP128_SIMD=1 python -m benchmark.bp128_bench --skip-codec --docs 120000 --vocab 2500 --variants native-auto,native-avx2
```

If SIMD shows a repeatable end-to-end gain on your hardware, enable it with `MEMORIA_BP128_SIMD=1`.

## Safety properties of the SIMD kernels

* They read up to 64 bytes beyond a block. A kernel is used only while at least that many readable bytes remain in the
  buffer; the final blocks use an exact (no over-read) scalar path.
* The 32-bit SIMD prefix sum is used only when 128 deltas cannot overflow 32 bits (delta width ≤ 25); wider blocks use
  exact 64-bit scalar accumulation.
* Both guards are covered by sanitizer tests and by mutation tests that deliberately break them.
