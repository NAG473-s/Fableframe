// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(__linux__) && !defined(FABLEFRAME_SCALAR)
#include <sys/mman.h>
#endif

#if defined(MADV_HUGEPAGE) && !defined(FABLEFRAME_SCALAR)
// Let Linux back large, temporary frame arrays with transparent huge pages.
// Keep the allocation and ownership rules of the standard allocator. The hint
// covers only complete 2 MiB spans inside this allocation and may be ignored.
template <class T> struct FrameStorage : std::allocator<T> {
    template <class U> struct rebind {
        using other = FrameStorage<U>;
    };
    FrameStorage() = default;
    template <class U> FrameStorage(const FrameStorage<U> &) noexcept {}
    T *allocate(std::size_t n) {
        T *buffer = std::allocator<T>::allocate(n);
        constexpr std::uintptr_t span = 2u << 20;
        if (n * sizeof(T) >= 2 * span) {
            auto address = reinterpret_cast<std::uintptr_t>(buffer);
            auto first = (address + span - 1) & ~(span - 1);
            auto last = (address + n * sizeof(T)) & ~(span - 1);
            madvise(reinterpret_cast<void *>(first), last - first, MADV_HUGEPAGE);
        }
        return buffer;
    }
};
template <class T> using vector = std::vector<T, FrameStorage<T>>;
#else
using std::vector;
#endif

constexpr float pi = 3.14159265359f;
constexpr float farPlane = 10000.f;

inline float sat(float x) {
    return std::clamp(x, 0.f, 1.f);
}
inline float sq(float x) {
    return x * x;
}
inline float smooth(float a, float b, float x) {
    float t = sat((x - a) / (b - a));
    return t * t * (3 - 2 * t);
}
inline float random01(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return (x & 0x00ffffff) / 16777216.f;
}

struct V {
    float x = 0, y = 0, z = 0;
    V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
    V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
    V operator-() const { return {-x, -y, -z}; }
    V operator*(V b) const { return {x * b.x, y * b.y, z * b.z}; }
    V operator*(float s) const { return {x * s, y * s, z * s}; }
    V operator/(float s) const { return *this * (1.f / s); }
    V &operator+=(V b) { return *this = *this + b; }
    V &operator-=(V b) { return *this = *this - b; }
};
constexpr V white{1, 1, 1};
inline float dot(V a, V b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline V cross(V a, V b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(V a) {
    return std::sqrt(dot(a, a));
}
inline V unit(V a) {
    return a / std::max(length(a), 1e-12f);
}
inline V mix(V a, V b, float t) {
    return a + (b - a) * t;
}
inline float luma(V c) {
    return dot(c, {.24f, .68f, .08f});
}

enum Material {
    Matte = 0,
    Skin,
    Metal,
    Hair,
    Eye,
    Fabric,
    Glow,
    Unlit,
    Gem,
    Leather,
    Stone,
    Leaf,
    Energy,
    Water,
    Straw,
    Cornea,
    Complexion
};

inline float noise(float x, float y) {
    int a = std::floor(x), b = std::floor(y);
    auto hash = [](int i, int j) { return random01(147163u * i + 257981u * j); };
    float u = smooth(0, 1, x - a), v = smooth(0, 1, y - b);
    float lo = hash(a, b) * (1 - u) + hash(a + 1, b) * u;
    return lo * (1 - v) + v * (hash(a, b + 1) * (1 - u) + hash(a + 1, b + 1) * u);
}

inline float pow5(float t) {
    return sq(sq(t)) * t;
}
inline V face(V n, V toward) {
    return dot(n, toward) < 0 ? -n : n;
}
inline V minimum(V a, V b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline V maximum(V a, V b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

struct Vertex {
    V position, normal, color;
    float u, v, material;
};
struct Triangle {
    int a, b, c;
};
constexpr int maxLamps = 8;
struct Lamp {
    V position, color, axis;
    float radius, invRange2, outer, inner;
    int shadowRays;

    // Return the finite-source inverse-square intensity and the unit
    // direction from receiver to centre. A quartic window bounds the work.
    float falloff(V delta, V &dir, float &distance) const {
        float d2 = dot(delta, delta), r2 = d2 * invRange2;
        if (r2 >= 1 || d2 < 1.e-14f)
            return 0;
        distance = std::sqrt(d2);
        dir = delta / distance;
        float beam = 1;
        if (outer > -1) {
            float angle = -dot(dir, axis);
            if (angle < outer)
                return 0;
            if (inner > outer)
                beam = smooth(outer, inner, angle);
        }
        return beam * sq(1 - sq(r2)) / (d2 + sq(radius));
    }
};

struct Settings {
    V eye, target, key, sun, sky, haze, keyColor, sunColor;
    float lens, focus, fstop, exposure, fog, bloom, roll, ambient;
    float keyRadius, sunRadius, scatter;
    V point, pointColor;
    float pointRadius, mist, vignette, clouds, bounce, jitterX, jitterY;
    int width, height, samples, quality, indirect, linear;
    int lampCount;
    Lamp lamps[maxLamps];
};
static_assert(sizeof(Vertex) == 12 * sizeof(float));
static_assert(sizeof(Lamp) == 14 * sizeof(float));
static_assert(sizeof(Settings) == (55 + 14 * maxLamps) * sizeof(float));

struct View {
    V eye, forward, right, down;
    int w, h;
    float focal, shiftX = 0, shiftY = 0;
    View(V pos, V aim, int w, int h, float focal, float roll = 0)
        : eye(pos), forward(unit(aim - pos)), w(w), h(h), focal(focal) {
        V axis = std::abs(forward.z) > .9999f ? V{0, 1, 0} : V{0, 0, 1};
        V across = unit(cross(forward, axis));
        right = across * std::cos(roll) + cross(forward, across) * std::sin(roll);
        down = cross(forward, right);
    }
    V ray(float x, float y) const {
        return forward +
               (right * (x + .5f + shiftX - w * .5f) + down * (y + .5f + shiftY - h * .5f)) / focal;
    }
    V toCamera(V p) const {
        V d = p - eye;
        return {dot(d, right), dot(d, down), dot(d, forward)};
    }
    V project(V v, bool ortho) const {
        float s = ortho ? focal : focal / v.z;
        return {v.x * s + .5f * (w - 1) - shiftX, v.y * s + .5f * (h - 1) - shiftY, v.z};
    }
};
