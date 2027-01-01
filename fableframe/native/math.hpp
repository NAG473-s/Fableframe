// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

using std::vector;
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

struct Vertex {
    V position, normal, color;
    float u, v, material;
};
struct Triangle {
    int a, b, c;
};
struct Settings {
    V eye, target, key, sun, sky, haze, keyColor, sunColor;
    float lens, focus, fstop, exposure, fog, bloom, roll, ambient;
    int width, height, samples, quality;
};
static_assert(sizeof(Vertex) == 12 * sizeof(float));
static_assert(sizeof(Settings) == 36 * sizeof(float));

struct View {
    V eye, forward, right, down;
    int w, h;
    float focal;
    View(V pos, V aim, int w, int h, float focal, float roll = 0)
        : eye(pos), forward(unit(aim - pos)), w(w), h(h), focal(focal) {
        V axis = std::abs(forward.z) > .9999f ? V{0, 1, 0} : V{0, 0, 1};
        V across = unit(cross(forward, axis));
        right = across * std::cos(roll) + cross(forward, across) * std::sin(roll);
        down = cross(forward, right);
    }
    V ray(float x, float y) const {
        return forward + (right * (x + .5f - w * .5f) + down * (y + .5f - h * .5f)) / focal;
    }
    V toCamera(V p) const {
        V d = p - eye;
        return {dot(d, right), dot(d, down), dot(d, forward)};
    }
    V project(V v, bool ortho) const {
        float s = ortho ? focal : focal / v.z;
        return {v.x * s + .5f * (w - 1), v.y * s + .5f * (h - 1), v.z};
    }
};
