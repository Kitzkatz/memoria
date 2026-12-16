"""Microbenchmark the BP128 Python reference against the optional native decoder."""
from __future__ import annotations
import argparse
import random
import statistics
import time

from retrieval.backends.bp128 import BLOCK_SIZE, pack_block, _unpack_values_at_width
from retrieval.backends.native_codec import unpack_words, status


def python_reference(data, offset, width):
    words = __import__('struct').unpack_from('<' + 'I' * (4 * width), data, offset)
    mask = (1 << width) - 1
    out = []
    for i in range(BLOCK_SIZE):
        bit = i * width
        word, shift = bit >> 5, bit & 31
        value = words[word] >> shift
        spill = shift + width - 32
        if spill > 0:
            value |= words[word + 1] << (width - spill)
        out.append(value & mask)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=20000)
    parser.add_argument('--width', type=int, default=12)
    args = parser.parse_args()
    rng = random.Random(128)
    values = [rng.randrange(1 << args.width) for _ in range(BLOCK_SIZE)]
    encoded = pack_block(values)
    native = unpack_words(memoryview(encoded), 1, args.width)
    if native is None:
        print('Native decoder unavailable; Python reference only:', status())
        return
    assert native[0] == values == python_reference(encoded, 1, args.width)
    timings = {}
    for name, fn in [('python_reference', lambda: python_reference(encoded, 1, args.width)),
                     ('native_' + native[1], lambda: unpack_words(memoryview(encoded), 1, args.width)[0])]:
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            for _ in range(args.iterations):
                fn()
            samples.append(time.perf_counter() - start)
        timings[name] = statistics.median(samples)
    print(f"width={args.width} iterations={args.iterations} dispatch={status()}")
    for name, elapsed in timings.items():
        print(f"{name}: {elapsed:.6f}s ({args.iterations / elapsed:,.0f} blocks/s)")
    if 'native_' + native[1] in timings:
        print(f"speedup: {timings['python_reference'] / timings['native_' + native[1]]:.2f}x")


if __name__ == '__main__':
    main()
