// BP128 native codec (format "bp128-bitpack-v1", unchanged on disk).
//
// * Whole-posting-list decode / encode in ONE call (the Python/ctypes boundary is crossed once per
//   term, not once per 128-value block).
// * Default build: portable width-specialised scalar kernels only (runs on any CPU/architecture).
// * Optional SIMD build (-DBP128_SIMD=1, enabled from Python with MEMORIA_BP128_SIMD=1): additional kernels chosen at
//   run time from the CPU actually present (nothing is compiled with -march flags, so even this library loads on
//   every x86-64 CPU):
//       avx2     byte-shuffle + variable shift (no gathers: gathers are slow on Haswell)
//       avx512   AVX-512 VBMI byte permute, 16 values per step (only used when VBMI exists)
//   They decode whole lists 4x faster than scalar but were measured to make no end-to-end difference to BM25 query
//   time (decode is a few percent of a query), so they are NOT part of the default build. See docs/BP128.md.
// * SIMD kernels over-read up to 64 bytes past a block, so they are used only while at least that many
//   readable bytes remain in the buffer; the last blocks fall back to an exact (no over-read) scalar path.
// * Every length, width and arithmetic invariant the Python reference checks is checked here too.
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef BP128_SIMD
#define BP128_SIMD 0
#endif

#if defined(__x86_64__) || defined(__i386__)
#define BP128_X86 1
#if BP128_SIMD
#include <immintrin.h>
#endif
#else
#define BP128_X86 0
#endif

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "bp128 native codec requires a little-endian host"
#endif

#ifndef BP128_SIMD
#define BP128_SIMD 0
#endif

// Feature *detection* is independent of which kernels were compiled in (it is a diagnostic as well as the dispatch input).
#if BP128_X86 && (defined(__GNUC__) || defined(__clang__))
#define BP128_CAN_DETECT 1
#if (defined(__clang__) && __clang_major__ >= 6) || (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8)
#define BP128_DETECT_AVX512 1
#else
#define BP128_DETECT_AVX512 0
#endif
#else
#define BP128_CAN_DETECT 0
#define BP128_DETECT_AVX512 0
#endif

#if BP128_SIMD && BP128_X86 && (defined(__GNUC__) || defined(__clang__))
#define BP128_HAVE_AVX2 1
#if (defined(__clang__) && __clang_major__ >= 6) || (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8)
#define BP128_HAVE_AVX512 1
#else
#define BP128_HAVE_AVX512 0
#endif
#else
#define BP128_HAVE_AVX2 0
#define BP128_HAVE_AVX512 0
#endif

namespace {

constexpr uint32_t BLOCK = 128;
constexpr uint64_t MAX_U32 = 0xffffffffull;
constexpr size_t SIMD_MARGIN = 64;  // readable bytes required after a block's end for SIMD kernels

// error codes (negative return values)
enum {
    E_ARGS = -1, E_TRUNC_HEADER = -2, E_BAD_HEADER = -3, E_TRUNC_BLOCK = -4, E_BAD_POSTING = -5,
    E_VARINT = -6, E_TRAILING = -7, E_CAPACITY = -8, E_BLOCK_DELTA = -9, E_TF = -10, E_TAIL_DELTA = -11,
    E_CHUNK = -12,
};

// feature bits
enum : uint32_t {
    F_AVX2 = 1u << 0, F_BMI2 = 1u << 1, F_AVX512F = 1u << 2, F_AVX512BW = 1u << 3,
    F_AVX512VL = 1u << 4, F_AVX512VBMI = 1u << 5,
};
enum { K_AUTO = 0, K_SCALAR = 1, K_AVX2 = 2, K_AVX512 = 3 };

uint32_t g_hw = 0;            // what the CPU + OS really support
uint32_t g_allowed = ~0u;     // user/test mask: can only remove features, never add
int g_forced = K_AUTO;        // requested kernel
// Auto policy. Measured (docs/BP128.md): the AVX-512 kernel is only ~0-10% faster than AVX2 for whole-list decode,
// which is not a clear win, so `auto` stays on AVX2 and AVX-512 is opt-in (explicit kernel or prefer flag).
int g_auto_prefer_avx512 = 0;

inline uint32_t load32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

uint32_t detect_hw() {
    uint32_t f = 0;
#if BP128_CAN_DETECT
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) f |= F_AVX2;
    if (__builtin_cpu_supports("bmi2")) f |= F_BMI2;
#if BP128_DETECT_AVX512
    if (__builtin_cpu_supports("avx512f")) f |= F_AVX512F;
    if (__builtin_cpu_supports("avx512bw")) f |= F_AVX512BW;
    if (__builtin_cpu_supports("avx512vl")) f |= F_AVX512VL;
    if (__builtin_cpu_supports("avx512vbmi")) f |= F_AVX512VBMI;
#endif
#endif
    return f;
}

inline uint32_t usable() { return g_hw & g_allowed; }
inline bool can_avx2() { return BP128_HAVE_AVX2 && (usable() & F_AVX2); }
inline bool can_avx512() {
    const uint32_t need = F_AVX512F | F_AVX512BW | F_AVX512VBMI;
    return BP128_HAVE_AVX512 && ((usable() & need) == need);
}

int resolve_kernel_for(int requested) {
    if (requested == K_SCALAR) return K_SCALAR;
    if (requested == K_AVX2) return can_avx2() ? K_AVX2 : -1;
    if (requested == K_AVX512) return can_avx512() ? K_AVX512 : -1;
    if (can_avx512() && g_auto_prefer_avx512) return K_AVX512;
    if (can_avx2()) return K_AVX2;
    return K_SCALAR;
}
int resolve_kernel() { return resolve_kernel_for(g_forced); }

// ------------------------------------------------------------------------------------------
// scalar kernels
// ------------------------------------------------------------------------------------------

// Exact: never reads outside [p, p + 16*width). Used for the last blocks of a buffer and as the reference.
void unpack_exact(const uint8_t* p, uint32_t width, uint32_t* out) {
    const uint32_t mask = width == 32 ? 0xffffffffu : ((1u << width) - 1u);
    for (uint32_t i = 0; i < BLOCK; ++i) {
        const uint32_t bit = i * width;
        const uint32_t wi = bit >> 5;
        const uint32_t shift = bit & 31u;
        uint64_t pair = load32(p + 4 * wi);
        if (shift + width > 32u) pair |= (uint64_t)load32(p + 4 * (wi + 1)) << 32;
        out[i] = (uint32_t)((pair >> shift) & mask);
    }
}

// Width-specialised: one unaligned 64-bit load per value (may over-read up to 7 bytes past the block).
template <uint32_t W>
void unpack_w(const uint8_t* p, uint32_t* out) {
    constexpr uint32_t mask = W == 32 ? 0xffffffffu : ((1u << W) - 1u);
    for (uint32_t i = 0; i < BLOCK; ++i) {
        const uint32_t bit = i * W;
        out[i] = (uint32_t)((load64(p + (bit >> 3)) >> (bit & 7u)) & mask);
    }
}

using UnpackFn = void (*)(const uint8_t*, uint32_t*);

#define W4(a) &unpack_w<a>, &unpack_w<a + 1>, &unpack_w<a + 2>, &unpack_w<a + 3>
const UnpackFn SCALAR_FNS[32] = {W4(1), W4(5), W4(9), W4(13), W4(17), W4(21), W4(25), W4(29)};
#undef W4

#if BP128_HAVE_AVX2
// ------------------------------------------------------------------------------------------
// AVX2: shuffle + variable shift (widths 1..25; the 32-bit window always holds shift+width bits).
// For 8 consecutive values the bit offset advances by exactly `width` bytes, so one shuffle mask per
// (width, lane) serves all 16 iterations.
// ------------------------------------------------------------------------------------------
alignas(32) uint8_t g_shuf256[26][32];
alignas(32) uint32_t g_shift256[26][8];
uint32_t g_lane_off[26][2];

void init_avx2_tables() {
    for (uint32_t w = 1; w <= 25; ++w) {
        for (uint32_t lane = 0; lane < 2; ++lane) {
            const uint32_t bit0 = 4 * lane * w;
            const uint32_t byte0 = bit0 >> 3, sh0 = bit0 & 7u;
            g_lane_off[w][lane] = byte0;
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t rel = sh0 + k * w;
                for (uint32_t b = 0; b < 4; ++b) g_shuf256[w][16 * lane + 4 * k + b] = (uint8_t)((rel >> 3) + b);
                g_shift256[w][4 * lane + k] = rel & 7u;
            }
        }
    }
}

__attribute__((target("avx2")))
void unpack_avx2(const uint8_t* p, uint32_t width, uint32_t* out) {
    const __m256i shuf = _mm256_load_si256((const __m256i*)g_shuf256[width]);
    const __m256i shift = _mm256_load_si256((const __m256i*)g_shift256[width]);
    const __m256i mask = _mm256_set1_epi32((int)((1u << width) - 1u));
    const uint32_t off0 = g_lane_off[width][0], off1 = g_lane_off[width][1];
    for (uint32_t j = 0; j < 16; ++j) {
        const uint8_t* base = p + j * width;
        const __m128i lo = _mm_loadu_si128((const __m128i*)(base + off0));
        const __m128i hi = _mm_loadu_si128((const __m128i*)(base + off1));
        __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        v = _mm256_shuffle_epi8(v, shuf);
        v = _mm256_srlv_epi32(v, shift);
        _mm256_storeu_si256((__m256i*)(out + 8 * j), _mm256_and_si256(v, mask));
    }
}
#endif

#if BP128_HAVE_AVX512
// ------------------------------------------------------------------------------------------
// AVX-512 VBMI: 16 values per step. 16 values span exactly 2*width bytes, so every step starts on a byte
// boundary with shift 0; one 64-byte permute gathers each value's 4 bytes, then a variable shift.
// ------------------------------------------------------------------------------------------
alignas(64) uint8_t g_perm512[26][64];
alignas(64) uint32_t g_shift512[26][16];

void init_avx512_tables() {
    for (uint32_t w = 1; w <= 25; ++w) {
        for (uint32_t k = 0; k < 16; ++k) {
            const uint32_t bit = k * w;
            for (uint32_t b = 0; b < 4; ++b) g_perm512[w][4 * k + b] = (uint8_t)((bit >> 3) + b);
            g_shift512[w][k] = bit & 7u;
        }
    }
}

__attribute__((target("avx512f,avx512bw,avx512vbmi")))
void unpack_avx512(const uint8_t* p, uint32_t width, uint32_t* out) {
    const __m512i perm = _mm512_load_si512((const void*)g_perm512[width]);
    const __m512i shift = _mm512_load_si512((const void*)g_shift512[width]);
    const __m512i mask = _mm512_set1_epi32((int)((1u << width) - 1u));
    for (uint32_t m = 0; m < 8; ++m) {
        const __m512i v = _mm512_loadu_si512((const void*)(p + 2 * m * width));
        __m512i x = _mm512_permutexvar_epi8(perm, v);
        x = _mm512_srlv_epi32(x, shift);
        _mm512_storeu_si512((void*)(out + 16 * m), _mm512_and_si512(x, mask));
    }
}
#endif

// ------------------------------------------------------------------------------------------
// dispatch
// ------------------------------------------------------------------------------------------
struct Init {
    Init() {
        g_hw = detect_hw();
#if BP128_HAVE_AVX2
        init_avx2_tables();
#endif
#if BP128_HAVE_AVX512
        init_avx512_tables();
#endif
    }
} g_init;

// Unpack one block at `p` (exactly 16*width bytes) into out[128]. `margin` = readable bytes after the block.
// Returns the kernel that actually ran.
inline int unpack_block(int kernel, const uint8_t* p, uint32_t width, size_t margin, uint32_t* out) {
    (void)kernel;   // only consulted in the SIMD build
    if (width == 32) { std::memcpy(out, p, 512); return K_SCALAR; }
    if (margin >= SIMD_MARGIN) {
#if BP128_HAVE_AVX512
        if (kernel == K_AVX512 && width <= 25) { unpack_avx512(p, width, out); return K_AVX512; }
#endif
#if BP128_HAVE_AVX2
        if (kernel == K_AVX2 && width <= 25) { unpack_avx2(p, width, out); return K_AVX2; }
#endif
        SCALAR_FNS[width - 1](p, out);
        return K_SCALAR;
    }
    unpack_exact(p, width, out);
    return K_SCALAR;
}

inline uint32_t bit_width(uint32_t max_value) {
    return max_value == 0 ? 1u : 32u - (uint32_t)__builtin_clz(max_value);
}

// varint (LEB128, uint64). Returns bytes consumed, or 0 on truncation/overflow.
inline size_t read_varint(const uint8_t* p, size_t avail, uint64_t* value) {
    uint64_t v = 0;
    for (size_t i = 0; i < avail && i < 10; ++i) {
        const uint8_t b = p[i];
        if (i == 9 && b > 1) return 0;                 // would exceed 64 bits
        v |= (uint64_t)(b & 0x7f) << (7 * i);
        if (!(b & 0x80)) { *value = v; return i + 1; }
    }
    return 0;
}

inline size_t write_varint(uint8_t* p, uint64_t v) {
    size_t n = 0;
    while (v >= 0x80) { p[n++] = (uint8_t)((v & 0x7f) | 0x80); v >>= 7; }
    p[n++] = (uint8_t)v;
    return n;
}

// pack 128 values of `width` bits (little-endian 32-bit words) -> 16*width bytes
void pack_block(const uint32_t* values, uint32_t width, uint8_t* out) {
    uint64_t acc = 0;
    uint32_t bits = 0;
    uint8_t* o = out;
    for (uint32_t i = 0; i < BLOCK; ++i) {
        acc |= (uint64_t)values[i] << bits;
        bits += width;
        while (bits >= 32) {
            const uint32_t w = (uint32_t)acc;
            std::memcpy(o, &w, 4);
            o += 4;
            acc >>= 32;
            bits -= 32;
        }
    }
}

// ------------------------------------------------------------------------------------------
// Turn one block of deltas into absolute doc ids (uint64) and validate it. Returns false on invalid data.
// ------------------------------------------------------------------------------------------
// Portable and exact: handles any delta width, detects uint64 overflow element by element.
bool finalize_scalar(const uint32_t* deltas, uint64_t previous, uint64_t* d, uint64_t* last) {
    uint64_t acc = previous;
    for (uint32_t i = 0; i < BLOCK; ++i) {
        const uint64_t next = acc + deltas[i];
        if (next < acc) return false;
        acc = next;
        d[i] = acc;
    }
    *last = acc;
    return true;
}

inline bool any_zero(const uint32_t* v) {
    uint32_t zero = 0;
    for (uint32_t i = 0; i < BLOCK; ++i) zero |= (uint32_t)(v[i] == 0);
    return zero != 0;
}

#if BP128_HAVE_AVX2
// Valid when 128 deltas cannot overflow uint32 (delta width <= 25): inclusive prefix sum in 32-bit lanes,
// widened to uint64 on the way out. Overflow of the uint64 base is checked once per block.
__attribute__((target("avx2")))
bool finalize_avx2(const uint32_t* deltas, uint64_t previous, uint64_t* d, uint64_t* last) {
    __m256i carry = _mm256_setzero_si256();                      // running u32 total, broadcast to all lanes
    const __m256i top = _mm256_set1_epi32(7);
    const __m256i base = _mm256_set1_epi64x((long long)previous);
    for (uint32_t i = 0; i < BLOCK; i += 8) {
        __m256i x = _mm256_loadu_si256((const __m256i*)(deltas + i));
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 4));        // scan within each 128-bit lane
        x = _mm256_add_epi32(x, _mm256_slli_si256(x, 8));
        const __m256i lane3 = _mm256_shuffle_epi32(x, 0xFF);     // lane total broadcast across its 128 bits
        x = _mm256_add_epi32(x, _mm256_permute2x128_si256(lane3, lane3, 0x08));   // low lane total -> high lane
        x = _mm256_add_epi32(x, carry);
        carry = _mm256_permutevar8x32_epi32(x, top);             // last element -> every lane
        const __m256i lo = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(x));
        const __m256i hi = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(x, 1));
        _mm256_storeu_si256((__m256i*)(d + i), _mm256_add_epi64(lo, base));
        _mm256_storeu_si256((__m256i*)(d + i + 4), _mm256_add_epi64(hi, base));
    }
    const uint64_t total = (uint64_t)(uint32_t)_mm_cvtsi128_si32(_mm256_castsi256_si128(carry));   // GCC < 10 lacks _mm256_cvtsi256_si32
    if (previous + total < previous) return false;
    *last = previous + total;
    return true;
}

#if BP128_HAVE_AVX512
// 16-lane variant of the same idea (needs only AVX-512F): log-step scan with lane shifts.
__attribute__((target("avx512f")))
bool finalize_avx512(const uint32_t* deltas, uint64_t previous, uint64_t* d, uint64_t* last) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i top = _mm512_set1_epi32(15);
    const __m512i base = _mm512_set1_epi64((long long)previous);
    __m512i carry = zero;
    for (uint32_t i = 0; i < BLOCK; i += 16) {
        __m512i x = _mm512_loadu_si512((const void*)(deltas + i));
        x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, zero, 15));
        x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, zero, 14));
        x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, zero, 12));
        x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, zero, 8));
        x = _mm512_add_epi32(x, carry);
        carry = _mm512_permutexvar_epi32(top, x);
        const __m512i lo = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(x));
        const __m512i hi = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(x, 1));
        _mm512_storeu_si512((void*)(d + i), _mm512_add_epi64(lo, base));
        _mm512_storeu_si512((void*)(d + i + 8), _mm512_add_epi64(hi, base));
    }
    const uint64_t total = (uint64_t)(uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(carry));
    if (previous + total < previous) return false;
    *last = previous + total;
    return true;
}

__attribute__((target("avx512f")))
bool any_zero_avx512(const uint32_t* v) {
    __mmask16 hit = 0;
    const __m512i zero = _mm512_setzero_si512();
    for (uint32_t i = 0; i < BLOCK; i += 16)
        hit |= _mm512_cmpeq_epi32_mask(_mm512_loadu_si512((const void*)(v + i)), zero);
    return hit != 0;
}
#endif

__attribute__((target("avx2")))
bool any_zero_avx2(const uint32_t* v) {
    __m256i hit = _mm256_setzero_si256();
    const __m256i zero = _mm256_setzero_si256();
    for (uint32_t i = 0; i < BLOCK; i += 8)
        hit = _mm256_or_si256(hit, _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(v + i)), zero));
    return !_mm256_testz_si256(hit, hit);
}
#endif

}  // namespace

// ==========================================================================================
// C ABI
// ==========================================================================================
extern "C" {

uint32_t bp128_abi_version() { return 2; }
const char* bp128_native_version() { return "bp128-native-v2"; }
int bp128_simd_build() { return BP128_SIMD; }

uint32_t bp128_cpu_features() { return g_hw; }

// Restrict (never extend) the features the dispatcher may use. Used by tests and by MEMORIA_CPU_FEATURES.
void bp128_set_allowed_features(uint32_t mask) { g_allowed = mask; }

// 0 auto, 1 scalar, 2 avx2, 3 avx512. Returns the kernel that will run, or -1 if it is unsupported here
// (the previous selection is kept in that case).
int bp128_set_kernel(int kernel) {
    if (kernel < K_AUTO || kernel > K_AVX512) return -1;
    const int resolved = resolve_kernel_for(kernel);
    if (resolved >= 0) g_forced = kernel;
    return resolved;
}
int bp128_active_kernel() { return resolve_kernel(); }
void bp128_set_auto_prefer_avx512(int prefer) { g_auto_prefer_avx512 = prefer ? 1 : 0; }

// Legacy single-block entry point (kept so existing callers/tests keep working). The caller's buffer is
// exactly 16*width bytes, so only the exact (no over-read) path is safe here.
int bp128_unpack_block(const uint32_t* words, uint32_t width, uint32_t* out, int force_scalar) {
    if (!words || !out || width < 1 || width > 32) return -1;
    unpack_exact((const uint8_t*)words, width, out);
    return (!force_scalar && resolve_kernel() >= K_AVX2) ? 2 : 1;
}

// Test/benchmark entry: unpack one block with an explicit kernel and the readable margin the caller guarantees.
// Returns the kernel that ran (1 scalar, 2 avx2, 3 avx512) or -1 if `kernel` is unsupported on this CPU.
int bp128_unpack_block_ex(const uint8_t* p, uint32_t width, uint64_t margin, int kernel, uint32_t* out) {
    if (!p || !out || width < 1 || width > 32) return -2;
    const int resolved = resolve_kernel_for(kernel);
    if (resolved < 0) return -1;
    return unpack_block(resolved, p, width, (size_t)margin, out);
}

// Decode one term's whole posting list. `data` points at the list's first byte, `length` is its byte size.
// `margin` = readable bytes after data+length (the rest of the postings file; 0 if unknown) so SIMD kernels can
// be used right up to the last full block. Returns df on success or a negative error code.
int64_t bp128_decode_postings(const uint8_t* data, uint64_t length, uint64_t margin, uint64_t df,
                              uint64_t* doc_ids, uint32_t* tfs) {
    if ((!data && length) || (!doc_ids && df) || (!tfs && df)) return E_ARGS;
    int kernel = resolve_kernel();
    if (kernel < 0) kernel = K_SCALAR;
    const uint8_t* const end = data + length;
    const uint8_t* cur = data;
    uint64_t previous = 0, written = 0;
    const uint64_t full = df / BLOCK;
    alignas(64) uint32_t deltas[BLOCK];
    const bool simd_finalize = can_avx2();
    for (uint64_t b = 0; b < full; ++b) {
        if ((uint64_t)(end - cur) < 4) return E_TRUNC_HEADER;
        const uint32_t dw = cur[0], tw = cur[1];
        const uint32_t reserved = (uint32_t)cur[2] | ((uint32_t)cur[3] << 8);
        if (reserved != 0 || dw < 1 || dw > 32 || tw < 1 || tw > 32) return E_BAD_HEADER;
        cur += 4;
        const uint64_t dbytes = 16ull * dw, tbytes = 16ull * tw;
        const uint64_t left = (uint64_t)(end - cur);
        if (left < dbytes + tbytes) return E_TRUNC_BLOCK;
        const uint64_t after_d = left - dbytes + margin;           // readable bytes after the delta block
        const uint64_t after_t = left - dbytes - tbytes + margin;  // ... and after the tf block
        uint64_t* d = doc_ids + written;
        uint32_t* t = tfs + written;
        unpack_block(kernel, cur, dw, (size_t)(after_d > SIZE_MAX ? SIZE_MAX : after_d), deltas);
        cur += dbytes;
        unpack_block(kernel, cur, tw, (size_t)(after_t > SIZE_MAX ? SIZE_MAX : after_t), t);   // straight into the output
        cur += tbytes;
        uint64_t last = 0;
        bool ok;
#if BP128_HAVE_AVX512
        if (kernel == K_AVX512) {            // the 512-bit kernel is only ever selected with AVX-512F present
            ok = (dw <= 25 ? finalize_avx512(deltas, previous, d, &last) : finalize_scalar(deltas, previous, d, &last))
                 && !any_zero_avx512(t);
        } else
#endif
#if BP128_HAVE_AVX2
        if (simd_finalize) {
            ok = (dw <= 25 ? finalize_avx2(deltas, previous, d, &last) : finalize_scalar(deltas, previous, d, &last))
                 && !any_zero_avx2(t);
        } else
#endif
        {
            (void)simd_finalize;
            ok = finalize_scalar(deltas, previous, d, &last) && !any_zero(t);
        }
        if (!ok) return E_BAD_POSTING;
        previous = last;
        written += BLOCK;
    }
    const uint64_t tail = df - full * BLOCK;
    for (uint64_t i = 0; i < tail; ++i) {
        uint64_t delta = 0, tf = 0;
        size_t n = read_varint(cur, (size_t)(end - cur), &delta);
        if (!n) return E_VARINT;
        cur += n;
        n = read_varint(cur, (size_t)(end - cur), &tf);
        if (!n) return E_VARINT;
        cur += n;
        const uint64_t next = previous + delta;
        if (next < previous || tf < 1 || tf > MAX_U32) return E_BAD_POSTING;
        previous = next;
        doc_ids[written] = previous;
        tfs[written] = (uint32_t)tf;
        ++written;
    }
    if (cur != end) return E_TRAILING;
    return (int64_t)written;
}

uint64_t bp128_encode_bound(uint64_t n) { return (n / BLOCK) * (4 + 2 * 16 * 32) + (n % BLOCK) * 20 + 16; }

// Encode a chunk of one term's postings. `prev` is the last doc id of the previous chunk (0 for the first).
// A non-final chunk must hold a multiple of 128 postings. Returns bytes written or a negative error code;
// *prev_out receives the new last doc id.
int64_t bp128_encode_postings(uint64_t prev, const uint64_t* doc_ids, const uint32_t* tfs, uint64_t n, int final_chunk,
                              uint8_t* out, uint64_t capacity, uint64_t* prev_out) {
    if ((!doc_ids || !tfs) && n) return E_ARGS;
    if (!final_chunk && (n % BLOCK)) return E_CHUNK;
    if (capacity < bp128_encode_bound(n)) return E_CAPACITY;
    uint8_t* o = out;
    uint64_t previous = prev;
    const uint64_t full = n / BLOCK;
    alignas(64) uint32_t deltas[BLOCK];
    alignas(64) uint32_t freq[BLOCK];
    for (uint64_t b = 0; b < full; ++b) {
        uint32_t dmax = 0, tmax = 0;
        for (uint32_t i = 0; i < BLOCK; ++i) {
            const uint64_t doc = doc_ids[b * BLOCK + i];
            const uint32_t tf = tfs[b * BLOCK + i];
            if (doc < previous || doc - previous > MAX_U32) return E_BLOCK_DELTA;
            if (tf < 1) return E_TF;
            const uint32_t d = (uint32_t)(doc - previous);
            deltas[i] = d;
            freq[i] = tf;
            dmax |= d;
            tmax |= tf;
            previous = doc;
        }
        const uint32_t dw = bit_width(dmax), tw = bit_width(tmax);   // the OR has the same bit length as the max
        o[0] = (uint8_t)dw; o[1] = (uint8_t)tw; o[2] = 0; o[3] = 0;
        o += 4;
        pack_block(deltas, dw, o);
        o += 16 * dw;
        pack_block(freq, tw, o);
        o += 16 * tw;
    }
    for (uint64_t i = full * BLOCK; i < n; ++i) {
        const uint64_t doc = doc_ids[i];
        if (doc < previous) return E_TAIL_DELTA;
        if (tfs[i] < 1) return E_TF;
        o += write_varint(o, doc - previous);
        o += write_varint(o, tfs[i]);
        previous = doc;
    }
    if (prev_out) *prev_out = previous;
    return (int64_t)(o - out);
}

// Look up document rows and lengths. `table` is `n` fixed 12-byte records (uint64 id, uint32 length), sorted by id.
// `ids` must be ascending (posting order). `rows` (may be null) receives each id's row index.
// Returns 0, or (index of the first missing id) + 1.
int64_t bp128_lookup_rows(const uint8_t* table, uint64_t n, const uint64_t* ids, uint64_t count, int64_t* rows, uint32_t* out) {
    uint64_t lo = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t id = ids[i];
        // ids ascend, so the answer is at or after the previous hit: gallop to bracket it, then bisect.
        uint64_t bound = 1;
        while (lo + bound < n && load64(table + 12 * (lo + bound)) < id) bound <<= 1;
        uint64_t left = lo + (bound >> 1);
        uint64_t right = (lo + bound < n) ? lo + bound + 1 : n;
        while (left < right) {
            const uint64_t mid = left + ((right - left) >> 1);
            if (load64(table + 12 * mid) < id) left = mid + 1; else right = mid;
        }
        if (left >= n || load64(table + 12 * left) != id) return (int64_t)i + 1;
        out[i] = load32(table + 12 * left + 8);
        if (rows) rows[i] = (int64_t)left;
        lo = left;
    }
    return 0;
}

int64_t bp128_lookup_doc_lengths(const uint8_t* table, uint64_t n, const uint64_t* ids, uint64_t count, uint32_t* out) {
    return bp128_lookup_rows(table, n, ids, count, nullptr, out);
}

// BM25 accumulation for one term, in one pass: for each posting find its document row, compute
//     idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * length / avgdl))
// and add it to scores[row] (marking touched[row]). The operation order is exactly the Python reference's, in IEEE
// double arithmetic with no fused multiply-add (-ffp-contract=off), so scores are bit-identical to it. Call once per
// term in query order: additions to a document then happen in the same order as the reference.
// `avgdl` must already be max(avgdl, 1e-12). Returns 0, or (index of the first missing id) + 1.
int64_t bp128_accumulate_scores(const uint8_t* table, uint64_t n, const uint64_t* ids, const uint32_t* tfs, uint64_t count,
                                double idf, double k1, double b, double avgdl, double* scores, uint8_t* touched) {
    const double k1_plus_1 = k1 + 1.0;
    uint64_t lo = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t id = ids[i];
        uint64_t bound = 1;
        while (lo + bound < n && load64(table + 12 * (lo + bound)) < id) bound <<= 1;
        uint64_t left = lo + (bound >> 1);
        uint64_t right = (lo + bound < n) ? lo + bound + 1 : n;
        while (left < right) {
            const uint64_t mid = left + ((right - left) >> 1);
            if (load64(table + 12 * mid) < id) left = mid + 1; else right = mid;
        }
        if (left >= n || load64(table + 12 * left) != id) return (int64_t)i + 1;
        const double length = (double)load32(table + 12 * left + 8);
        const double tf = (double)tfs[i];
        const double norm = k1 * (1.0 - b + b * length / avgdl);
        scores[left] += idf * (tf * k1_plus_1) / (tf + norm);
        touched[left] = 1;
        lo = left;
    }
    return 0;
}

}  // extern "C"
