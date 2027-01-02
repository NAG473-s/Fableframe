// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

// A pinned centreline with inextensible segments. The animation clock may
// jump, so integrate once in order and sample the resulting poses in Python.
namespace drape {
struct D {
    double x, y, z;
    D operator+(D b) const { return {x + b.x, y + b.y, z + b.z}; }
    D operator-(D b) const { return {x - b.x, y - b.y, z - b.z}; }
    D operator*(double f) const { return {x * f, y * f, z * f}; }
    double length() const { return std::sqrt(x * x + y * y + z * z); }
    D direction(D fallback) const {
        double r = length();
        return r > 1e-14 ? *this * (1 / r) : fallback;
    }
};
inline D read(const double *p) { return {p[0], p[1], p[2]}; }
inline D blend(D a, D b, double f) { return a + (b - a) * f; }

// Project free particles out of the body's moving collision proxies.
// The first two particles stay fixed by the knot even in a tight collar.
inline void contact(D &p, D prior, D guide, const double *spheres, int count) {
    for (int i = 0; i < count; ++i, spheres += 4) {
        const D centre = read(spheres);
        const double radius = spheres[3];
        const D delta = p - centre;
        const double d2 = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
        if (d2 < radius * radius) {
            const D outward = d2 > 1e-28 ? delta * (1 / std::sqrt(d2))
                                         : (prior - centre).direction(guide);
            p = centre + outward * radius;
        }
    }
}

inline void solve(const double *keys, int count, int links, double step, double interval,
                  double drag, double bend, int iterations, double *out,
                  const double *spheres = nullptr, int bodies = 0) {
    std::vector<D> p(links + 1), prev(links + 1), next(links + 1);
    D root = read(keys), guide = read(keys + 3);
    const double retain = std::exp(-drag * interval);
    for (int i = 0; i <= links; ++i)
        prev[i] = p[i] = root + guide * (i * step);

    for (int n = 0; n < count; ++n, keys += 9) {
        root = read(keys);
        guide = read(keys + 3);
        D force = read(keys + 6) * (interval * interval);
        next[0] = root;
        for (int i = 1; i <= links; ++i) {
            D velocity = (p[i] - prev[i]) * retain;
            next[i] = p[i] + velocity + force;
        }
        prev.swap(p);
        p.swap(next);
        for (int j = 0; j < iterations; ++j) {
            // Push a fraction of each bend into the adjoining segments.
            // Internal corrections conserve the free particles' centre of mass.
            for (int i = 1; i < links; ++i) {
                D delta = (p[i - 1] + p[i + 1] - p[i] * 2) * (bend / 6);
                if (i > 1)
                    p[i - 1] = p[i - 1] - delta;
                p[i] = p[i] + delta * 2;
                p[i + 1] = p[i + 1] - delta;
            }
            // The first link exits the knot in its guide direction. Alternating
            // sweeps avoid consistently favouring the free end over the pin.
            p[1] = root + guide * step;
            for (int k = 1; k < links; k++) {
                int i = j % 2 ? k : links - k;
                D edge = p[i + 1] - p[i];
                D delta = edge - edge.direction(guide) * step;
                if (i == 1) {
                    p[i + 1] = p[i + 1] - delta;
                } else {
                    p[i] = p[i] + delta * .5;
                    p[i + 1] = p[i + 1] - delta * .5;
                }
            }
            if (bodies)
                for (int i = 2; i <= links; ++i)
                    contact(p[i], prev[i], guide, spheres, bodies);
        }
        if (bodies)
            spheres += 4 * static_cast<std::size_t>(bodies);
        // Reconstruct from unit tangents, removing the residual stretch
        // without feeding that correction into the Verlet velocity.
        for (int i = 1; i <= links; ++i) {
            D axis = (p[i] - p[i - 1]).direction(guide);
            *out++ = axis.x;
            *out++ = axis.y;
            *out++ = axis.z;
        }
    }
}
} // namespace drape
