// Sanitizer self-test for the BP128 native codec. Build with -fsanitize=address,undefined (see
// tests/test_bp128_native_sanitized.py). Buffers are allocated with EXACT slack so any read past the margin a
// kernel was promised is an AddressSanitizer error.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

extern "C" {
uint32_t bp128_abi_version();
uint32_t bp128_cpu_features();
int bp128_set_kernel(int);
int bp128_active_kernel();
int bp128_unpack_block_ex(const uint8_t*, uint32_t, uint64_t, int, uint32_t*);
int64_t bp128_decode_postings(const uint8_t*, uint64_t, uint64_t, uint64_t, uint64_t*, uint32_t*);
uint64_t bp128_encode_bound(uint64_t);
int64_t bp128_encode_postings(uint64_t, const uint64_t*, const uint32_t*, uint64_t, int, uint8_t*, uint64_t, uint64_t*);
int64_t bp128_lookup_doc_lengths(const uint8_t*, uint64_t, const uint64_t*, uint64_t, uint32_t*);
}

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++failures; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static std::mt19937_64 rng(20261213);

// reference packer (independent of the library's)
static std::vector<uint8_t> pack_ref(const std::vector<uint32_t>& v, uint32_t w) {
    std::vector<uint32_t> words(4 * w, 0);
    for (uint32_t i = 0; i < 128; ++i) {
        const uint64_t bit = (uint64_t)i * w;
        const uint32_t wi = bit >> 5, sh = bit & 31;
        words[wi] |= (uint32_t)((uint64_t)v[i] << sh);
        if (sh + w > 32) words[wi + 1] |= (uint32_t)((uint64_t)v[i] >> (32 - sh));
    }
    std::vector<uint8_t> out(16 * w);
    std::memcpy(out.data(), words.data(), out.size());
    return out;
}

static void test_blocks() {
    const size_t slacks[] = {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 200};
    for (uint32_t w = 1; w <= 32; ++w) {
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<uint32_t> v(128);
            const uint32_t mask = w == 32 ? 0xffffffffu : ((1u << w) - 1u);
            for (auto& x : v) x = (uint32_t)rng() & mask;
            if (trial == 0) std::fill(v.begin(), v.end(), mask);
            if (trial == 1) std::fill(v.begin(), v.end(), 0u);
            const auto packed = pack_ref(v, w);
            for (size_t slack : slacks) {
                // exact allocation: block bytes + slack, nothing more
                uint8_t* buf = (uint8_t*)std::malloc(packed.size() + slack);
                std::memcpy(buf, packed.data(), packed.size());
                std::memset(buf + packed.size(), 0xAB, slack);
                for (int kernel = 1; kernel <= 3; ++kernel) {
                    uint32_t out[128];
                    std::memset(out, 0xCD, sizeof out);
                    const int ran = bp128_unpack_block_ex(buf, w, slack, kernel, out);
                    if (ran == -1) continue;  // kernel unsupported on this CPU
                    CHECK(ran >= 1, "w=%u kernel=%d ran=%d", w, kernel, ran);
                    CHECK(std::memcmp(out, v.data(), 512) == 0, "block mismatch w=%u kernel=%d slack=%zu ran=%d", w, kernel, slack, ran);
                }
                std::free(buf);
            }
        }
    }
}

static std::vector<std::pair<uint64_t, uint32_t>> make_list(size_t n, uint64_t max_gap, uint32_t max_tf) {
    std::vector<std::pair<uint64_t, uint32_t>> out;
    uint64_t doc = (uint64_t)(rng() % 5);
    for (size_t i = 0; i < n; ++i) {
        doc += rng() % (max_gap + 1);
        out.push_back({doc, 1 + (uint32_t)(rng() % max_tf)});
    }
    return out;
}

static std::vector<uint8_t> encode(const std::vector<std::pair<uint64_t, uint32_t>>& l) {
    std::vector<uint64_t> d(l.size());
    std::vector<uint32_t> t(l.size());
    for (size_t i = 0; i < l.size(); ++i) { d[i] = l[i].first; t[i] = l[i].second; }
    std::vector<uint8_t> out(bp128_encode_bound(l.size()));
    uint64_t prev = 0;
    const int64_t n = bp128_encode_postings(0, d.data(), t.data(), l.size(), 1, out.data(), out.size(), &prev);
    CHECK(n >= 0, "encode failed %lld", (long long)n);
    out.resize(n > 0 ? n : 0);
    return out;
}

static void test_lists() {
    const size_t sizes[] = {0, 1, 4, 127, 128, 129, 255, 256, 257, 1000, 4096, 10007};
    const uint64_t gaps[] = {1, 3, 200, 100000, 0x7fffffffull};
    const uint32_t tfs[] = {1, 5, 1000, 0xfffffff0u};
    for (size_t n : sizes) for (uint64_t gap : gaps) for (uint32_t mt : tfs) {
        const auto list = make_list(n, gap, mt);
        const auto bytes = encode(list);
        for (int kernel = 1; kernel <= 3; ++kernel) {
            if (bp128_set_kernel(kernel) < 0) continue;
            for (size_t margin : {(size_t)0, (size_t)8, (size_t)64, (size_t)5000}) {
                // exact allocation: list bytes + margin
                uint8_t* buf = (uint8_t*)std::malloc(bytes.size() + margin + 1);
                std::memcpy(buf, bytes.data(), bytes.size());
                std::memset(buf + bytes.size(), 0x5A, margin);
                std::vector<uint64_t> d(n + 1);
                std::vector<uint32_t> t(n + 1);
                const int64_t got = bp128_decode_postings(buf, bytes.size(), margin, n, d.data(), t.data());
                CHECK(got == (int64_t)n, "decode returned %lld expected %zu (kernel=%d margin=%zu)", (long long)got, n, kernel, margin);
                bool same = got == (int64_t)n;
                for (size_t i = 0; same && i < n; ++i) same = d[i] == list[i].first && t[i] == list[i].second;
                CHECK(same, "round trip mismatch n=%zu gap=%llu kernel=%d margin=%zu", n, (unsigned long long)gap, kernel, margin);
                std::free(buf);
            }
        }
    }
    bp128_set_kernel(0);
}

static void test_corruption() {
    // random and mutated inputs must never crash or over-read, whatever they decode to
    for (int trial = 0; trial < 3000; ++trial) {
        const size_t n = rng() % 600;
        auto list = make_list(n, 1 + rng() % 5000, 1 + rng() % 100);
        auto bytes = encode(list);
        const int mode = trial % 4;
        if (!bytes.empty()) {
            if (mode == 0) bytes[rng() % bytes.size()] ^= (uint8_t)(1u << (rng() % 8));
            if (mode == 1) bytes.resize(rng() % (bytes.size() + 1));
            if (mode == 2) { for (auto& b : bytes) if (rng() % 7 == 0) b = (uint8_t)rng(); }
            if (mode == 3) bytes.push_back((uint8_t)rng());
        }
        const size_t claimed = n + (mode == 3 ? rng() % 3 : 0);
        for (int kernel = 1; kernel <= 3; ++kernel) {
            if (bp128_set_kernel(kernel) < 0) continue;
            const size_t margin = (trial & 1) ? 0 : 64;
            uint8_t* buf = (uint8_t*)std::malloc(bytes.size() + margin + 1);
            if (!bytes.empty()) std::memcpy(buf, bytes.data(), bytes.size());
            std::memset(buf + bytes.size(), 0, margin);
            std::vector<uint64_t> d(claimed + 1);
            std::vector<uint32_t> t(claimed + 1);
            (void)bp128_decode_postings(buf, bytes.size(), margin, claimed, d.data(), t.data());
            std::free(buf);
        }
    }
    bp128_set_kernel(0);
}

static void test_lookup() {
    for (int trial = 0; trial < 200; ++trial) {
        const size_t n = rng() % 3000;
        std::vector<uint8_t> table(12 * n + 1);
        std::vector<uint64_t> ids;
        uint64_t id = 0;
        for (size_t i = 0; i < n; ++i) {
            id += 1 + rng() % 9;
            const uint32_t len = (uint32_t)rng();
            std::memcpy(&table[12 * i], &id, 8);
            std::memcpy(&table[12 * i + 8], &len, 4);
            ids.push_back(id);
        }
        // query a sorted subset, then a set with one missing id
        std::vector<uint64_t> q;
        for (size_t i = 0; i < n; i += 1 + rng() % 7) q.push_back(ids[i]);
        std::vector<uint32_t> out(q.size() + 1);
        CHECK(bp128_lookup_doc_lengths(table.data(), n, q.data(), q.size(), out.data()) == 0, "lookup failed trial %d", trial);
        for (size_t i = 0; i < q.size(); ++i) {
            const size_t pos = std::lower_bound(ids.begin(), ids.end(), q[i]) - ids.begin();
            uint32_t want;
            std::memcpy(&want, &table[12 * pos + 8], 4);
            CHECK(out[i] == want, "length mismatch");
        }
        if (!q.empty()) {
            auto bad = q;
            bad[bad.size() / 2] += 1 + (rng() % 2 ? 0 : 0);
            // make sure it is truly absent
            while (std::binary_search(ids.begin(), ids.end(), bad[bad.size() / 2])) bad[bad.size() / 2] += 1;
            std::sort(bad.begin(), bad.end());
            const int64_t miss = bp128_lookup_doc_lengths(table.data(), n, bad.data(), bad.size(), out.data());
            CHECK(miss > 0, "missing id not detected");
        }
    }
}

int main() {
    std::printf("abi=%u features=0x%x active_kernel=%d\n", bp128_abi_version(), bp128_cpu_features(), bp128_active_kernel());
    test_blocks();
    test_lists();
    test_corruption();
    test_lookup();
    std::printf(failures ? "FAILED: %d\n" : "OK\n", failures);
    return failures ? 1 : 0;
}
