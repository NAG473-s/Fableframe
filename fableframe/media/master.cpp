// SPDX-License-Identifier: Apache-2.0
// Lossless RGB24 frame encoder for the QuickTime 'png ' sample description.
// The scanline filters, LZ77 parser, Huffman coding and checksums are local.
// Each independently decodable frame can be cut at an arbitrary boundary.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;

void put32(Bytes &dest, uint32_t word) {
    for (int i = 3; i >= 0; --i)
        dest.push_back(uint8_t(word >> (8 * i)));
}

uint32_t crc32(const uint8_t *p, size_t count) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < t.size(); ++i) {
            uint32_t x = i;
            for (int j = 0; j < 8; ++j)
                x = (x >> 1) ^ ((x & 1) ? 0xedb88320u : 0);
            t[i] = x;
        }
        return t;
    }();
    uint32_t state = 0xffffffffu;
    for (size_t i = 0; i < count; ++i)
        state = table[(state ^ p[i]) & 255] ^ (state >> 8);
    return ~state;
}

uint32_t adler32(const Bytes &src) {
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < src.size();) {
        size_t end = std::min(i + 4096, src.size());
        for (; i < end; ++i) {
            a += src[i];
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    return (b << 16) | a;
}

void chunk(Bytes &out, const char *tag, const Bytes &data) {
    put32(out, uint32_t(data.size()));
    size_t i = out.size();
    out.insert(out.end(), tag, tag + 4);
    out.insert(out.end(), data.begin(), data.end());
    put32(out, crc32(out.data() + i, 4 + data.size()));
}

inline int paeth(int a, int b, int c) {
    int x = std::abs(b - c), y = std::abs(a - c), z = std::abs(a + b - 2 * c);
    if (x <= y && x <= z)
        return a;
    return y <= z ? b : c;
}

Bytes predict(const uint8_t *pixels, int w, int h) {
    int row = w * 3;
    Bytes filtered(size_t(row + 1) * h);
    const Bytes black(row);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < h; ++y) {
        const uint8_t *p = pixels + size_t(row) * y, *q = y ? p - row : black.data();
        uint8_t *dst = filtered.data() + size_t(row + 1) * y;
        int64_t scores[5] = {};
        // Every seventh byte visits all three channels. Score the magnitude of
        // the signed residual instead of penalising negative differences.
        for (int i = 0; i < row; i += 7) {
            int a = i < 3 ? 0 : p[i - 3], b = q[i], c = i < 3 ? 0 : q[i - 3];
            int pred[5] = {0, a, b, (a + b) >> 1, paeth(a, b, c)};
            for (int f = 0; f < 5; ++f) {
                int r = std::abs(p[i] - pred[f]);
                scores[f] += std::min(r, 256 - r);
            }
        }
        int filter = int(std::min_element(scores, scores + 5) - scores);
        *dst++ = uint8_t(filter);
        // Dispatch once per scanline. The three leading bytes reference a
        // black left neighbor. The upper neighbor of the first row is black.
        if (filter == 0) {
            std::memcpy(dst, p, row);
        } else if (filter == 1) {
            std::memcpy(dst, p, 3);
            for (int i = 3; i < row; ++i)
                dst[i] = uint8_t(p[i] - p[i - 3]);
        } else if (filter == 2) {
            for (int i = 0; i < row; ++i)
                dst[i] = uint8_t(p[i] - q[i]);
        } else if (filter == 3) {
            for (int i = 0; i < 3; i++)
                dst[i] = uint8_t(p[i] - (q[i] >> 1));
            for (int i = 3; i < row; ++i)
                dst[i] = uint8_t(p[i] - ((p[i - 3] + q[i]) >> 1));
        } else {
            // Paeth(0, b, 0) always predicts b.
            for (int i = 0; i < 3; i++)
                dst[i] = uint8_t(p[i] - q[i]);
            for (int i = 3; i < row; i++)
                dst[i] = uint8_t(p[i] - paeth(p[i - 3], q[i], q[i - 3]));
        }
    }
    return filtered;
}

struct Bits {
    // At most 31 buffered bits and 16 incoming bits. Emit a word at a time.
    uint64_t pending = 0;
    int count = 0;
    Bytes data;
    void put(uint32_t code, int n) {
        pending |= uint64_t(code) << count;
        count += n;
        if (count >= 32) {
            for (int i = 0; i < 4; i++)
                data.push_back(uint8_t(pending >> (8 * i)));
            pending >>= 32;
            count -= 32;
        }
    }
    void align() {
        while (count > 0) {
            data.push_back(uint8_t(pending));
            pending >>= 8;
            count -= 8;
        }
        count = 0;
    }
};

// Construct canonical, bounded code lengths. If the code is too deep, scale
// the frequencies and rebuild. This terminates at a uniform distribution.
template <int N> struct Alphabet {
    std::array<int, N> hist{}, width{};
    std::array<uint16_t, N> bits{};
    int used = 0;
    void build(int limit) {
        using Entry = std::pair<int, int>;
        int present = 0;
        for (auto k : hist)
            present += k != 0;
        for (int i = 0; present < 2; ++i)
            if (!hist[i]) {
                hist[i] = 1;
                ++present;
            }
        while (true) {
            std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
            std::array<int, N * 2> parent{};
            for (int i = 0; i < N; ++i)
                if (hist[i])
                    queue.push({hist[i], i});
            int next = N;
            while (queue.size() > 1) {
                auto a = queue.top();
                queue.pop();
                auto b = queue.top();
                queue.pop();
                parent[a.second] = parent[b.second] = next;
                queue.push({a.first + b.first, next++});
            }
            int deepest = 0;
            for (int i = 0; i < N; ++i) {
                int length = 0;
                for (int p = i; parent[p]; p = parent[p])
                    ++length;
                width[i] = length;
                deepest = std::max(deepest, length);
                if (length)
                    used = i + 1;
            }
            if (deepest <= limit)
                break;
            for (int &k : hist)
                k = (k + 1) / 2;
        }
        int code = 0;
        for (int n = 1; n <= limit; ++n) {
            code *= 2;
            for (int i = 0; i < N; ++i)
                if (width[i] == n) {
                    // Canonical prefixes are emitted most significant bit first.
                    unsigned rev = 0;
                    for (int b = 0; b < n; ++b)
                        rev = rev * 2 + ((code >> b) & 1);
                    bits[i] = uint16_t(rev);
                    ++code;
                }
        }
    }
    void emit(Bits &out, int symbol) const { out.put(bits[symbol], width[symbol]); }
};

constexpr int lenBase[] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                           31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr int lenExtra[] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                            2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr int distBase[] = {1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
                            33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
                            1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr int order[] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

// Map every legal length and distance to its DEFLATE symbol once.
// Matching no longer performs two binary searches per back-reference.
template <int maximum, size_t N> constexpr auto slots(const int (&base)[N]) {
    std::array<uint8_t, maximum + 1> result{};
    for (size_t i = 0; i < N; ++i) {
        int end = i + 1 < N ? base[i + 1] : maximum + 1;
        for (int value = base[i]; value < end; ++value)
            result[value] = uint8_t(i);
    }
    return result;
}
constexpr auto lengthSlot = slots<258>(lenBase);
constexpr auto distanceSlot = slots<32768>(distBase);

struct Token {
    uint16_t symbol, delta;
    uint8_t slot, extra;
};

Bytes block(const uint8_t *src, int size, bool final) {
    Alphabet<286> literals;
    Alphabet<30> distances;
    std::vector<Token> tokens;
    tokens.reserve(size);
    std::vector<int> last(65536, -1);
    auto hash = [&](int i) {
        uint32_t x = src[i] | (uint32_t(src[i + 1]) << 8) | (uint32_t(src[i + 2]) << 16);
        return (x * 0x9e3779b1u) >> 16;
    };
    for (int i = 0; i < size;) {
        int length = 0, dist = 0;
        if (i + 3 <= size) {
            int index = hash(i), match = last[index];
            last[index] = i;
            if (match >= 0 && i - match <= 32768) {
                dist = i - match;
                int cap = std::min(258, size - i);
                while (length < cap && src[i + length] == src[match + length])
                    ++length;
            }
        }
        if (length < 4 && !(length == 3 && dist <= 256)) {
            tokens.push_back({src[i], 0, 0, 0});
            ++literals.hist[src[i++]];
            continue;
        }
        int symbol = lengthSlot[length];
        int slot = distanceSlot[dist];
        tokens.push_back({uint16_t(257 + symbol), uint16_t(dist - distBase[slot]), uint8_t(slot),
                          uint8_t(length - lenBase[symbol])});
        ++literals.hist[257 + symbol];
        ++distances.hist[slot];
        int end = i + length;
        for (int j = std::max(i + 1, end - 3); j < end && j + 2 < size; ++j)
            last[hash(j)] = j;
        i = end;
    }
    ++literals.hist[256];
    literals.build(15);
    distances.build(15);
    Alphabet<19> lengths;
    for (int i = 0; i < literals.used; ++i)
        ++lengths.hist[literals.width[i]];
    for (int i = 0; i < distances.used; ++i)
        ++lengths.hist[distances.width[i]];
    lengths.build(7);
    Bits out;
    out.data.reserve(size / 2);
    out.put(final, 1);
    out.put(2, 2);
    out.put(literals.used - 257, 5);
    out.put(distances.used - 1, 5);
    out.put(15, 4);
    for (auto k : order)
        out.put(lengths.width[k], 3);
    for (int i = 0; i < literals.used; ++i)
        lengths.emit(out, literals.width[i]);
    for (int i = 0; i < distances.used; ++i)
        lengths.emit(out, distances.width[i]);
    for (auto token : tokens) {
        literals.emit(out, token.symbol);
        if (token.symbol < 257)
            continue;
        out.put(token.extra, lenExtra[token.symbol - 257]);
        distances.emit(out, token.slot);
        out.put(token.delta, std::max(0, int(token.slot) / 2 - 1));
    }
    literals.emit(out, 256);
    // An empty stored block byte-aligns the next independently encoded slice.
    if (!final) {
        out.put(0, 3);
        out.align();
        out.put(0, 16);
        out.put(65535, 16);
    } else
        out.align();
    return std::move(out.data);
}

Bytes compress(const Bytes &filtered) {
    constexpr int stride = 131072;
    int count = int((filtered.size() + stride - 1) / stride);
    std::vector<Bytes> slices(count);
    bool failed = false;
#pragma omp parallel for schedule(dynamic) reduction(|| : failed)
    for (int i = 0; i < count; ++i) {
        size_t start = size_t(i) * stride;
        int extent = int(std::min<size_t>(stride, filtered.size() - start));
        try {
            slices[i] = block(filtered.data() + start, extent, i + 1 == count);
        } catch (...) {
            failed = true;
        }
    }
    if (failed)
        throw std::bad_alloc();
    size_t size = 6;
    for (const auto &part : slices)
        size += part.size();
    Bytes result{0x78, 0x9c};
    result.reserve(size);
    for (auto &s : slices)
        result.insert(result.end(), s.begin(), s.end());
    put32(result, adler32(filtered));
    return result;
}

} // namespace

extern "C" const uint8_t *pack_rgb(const uint8_t *pixels, int w, int h, size_t *size) {
    if (!pixels || !size || w <= 0 || h <= 0 || int64_t(w) * h > 36000000)
        return nullptr;
    try {
        static thread_local Bytes out;
        out = {137, 80, 78, 71, 13, 10, 26, 10};
        Bytes header;
        put32(header, w);
        put32(header, h);
        header.insert(header.end(), {8, 2, 0, 0, 0});
        chunk(out, "IHDR", header);
        chunk(out, "sRGB", {0});
        chunk(out, "IDAT", compress(predict(pixels, w, h)));
        chunk(out, "IEND", {});
        *size = out.size();
        return out.data();
    } catch (...) {
        return nullptr;
    }
}
