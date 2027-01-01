// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "math.hpp"

// Shadow maps and the main camera share the same clipping and coverage rules.
struct Surface {
    V normal, color, tangent;
    float u, v;
    int material;
};

struct Buffer {
    View view;
    vector<float> depth;
    vector<Surface> surface;
    vector<V> emission;
    vector<float> energyFocus;
    bool ortho;
    Buffer(View v, bool shadow)
        : view(v), depth(v.w * v.h, farPlane), surface(shadow ? 0 : v.w * v.h), ortho(shadow) {}

    static Vertex cut(Vertex a, Vertex b, float near) {
        float t = (near - a.position.z) / (b.position.z - a.position.z);
        return {mix(a.position, b.position, t), mix(a.normal, b.normal, t), mix(a.color, b.color, t),
                a.u + (b.u - a.u) * t,          a.v + (b.v - a.v) * t,      a.material};
    }

    template <bool shadow>
    void triangle(const Vertex &a, const Vertex &b, const Vertex &c, V p, V q, V r, V ta = {},
                  V tb = {}, V tc = {}) {
        int x0 = std::max(0.f, std::ceil(std::min({p.x, q.x, r.x})));
        int x1 = std::min(float(view.w - 1), std::floor(std::max({p.x, q.x, r.x})));
        int y0 = std::max(0.f, std::ceil(std::min({p.y, q.y, r.y})));
        int y1 = std::min(float(view.h - 1), std::floor(std::max({p.y, q.y, r.y})));
        if (x0 > x1 || y0 > y1)
            return;
        V e = q - p, f = r - p;
        float area = e.x * f.y - e.y * f.x;
        if (std::abs(area) < 1e-8f)
            return;
        float inv = 1 / area;
        float bx = f.y * inv, by = -f.x * inv, cx = -e.y * inv, cy = e.x * inv;
        float iz0 = 1 / p.z, iz1 = 1 / q.z, iz2 = 1 / r.z;
        // A thin triangle at a grazing angle can have an almost full-screen
        // bounding box. Intersect long scanlines with its three half-planes.
        for (int y = y0; y <= y1; ++y) {
            int left = x0, right = x1;
            if (x1 - x0 > 18) {
                float b0 = by * (y - p.y), c0 = cy * (y - p.y);
                auto clip = [&](float start, float slope) {
                    if (std::abs(slope) < 1.e-10f)
                        return;
                    float edge = p.x - start / slope;
                    if (slope > 0)
                        left = int(std::max(float(left), std::min(edge - .51f, float(x1 + 1))));
                    else
                        right = int(std::min(float(right), std::max(edge + .51f, -1.f)));
                };
                clip(b0, bx);
                clip(c0, cx);
                clip(1 - b0 - c0, -bx - cx);
            }
            for (int x = left; x <= right; ++x) {
                float wb = (x - p.x) * bx + (y - p.y) * by, wc = (x - p.x) * cx + (y - p.y) * cy;
                float wa = 1 - wb - wc;
                if (std::min({wa, wb, wc}) < -1e-5f)
                    continue;
                int i = y * view.w + x;
                if constexpr (shadow) {
                    depth[i] = std::min(depth[i], p.z * wa + q.z * wb + r.z * wc);
                } else {
                    wa *= iz0;
                    wb *= iz1;
                    wc *= iz2;
                    float z = 1 / (wa + wb + wc);
                    if (z >= depth[i])
                        continue;
                    if (int(a.material) == Energy) {
                        // For additive surfaces shared edges must be rasterized once.
                        auto ownsEdge = [&](float weight, V from, V to) {
                            if (weight * z > 1.e-6f)
                                return true;
                            if (weight * z < -1.e-6f)
                                return false;
                            if (area < 0)
                                std::swap(from, to);
                            return from.y < to.y || (from.y == to.y && from.x > to.x);
                        };
                        if (ownsEdge(wa, q, r) && ownsEdge(wb, r, p) && ownsEdge(wc, p, q)) {
                            V c0 = a.color * wa + b.color * wb + c.color * wc;
                            emission[i] += c0 * z;
                            // Accumulate luminance times reciprocal depth so
                            // the lens sees a particle at its own distance.
                            energyFocus[i] += luma(c0);
                        }
                        continue;
                    }
                    depth[i] = z;
                    wa *= z;
                    wb *= z;
                    wc *= z;
                    surface[i] = {a.normal * wa + b.normal * wb + c.normal * wc,
                                  a.color * wa + b.color * wb + c.color * wc,
                                  ta * wa + tb * wb + tc * wc,
                                  a.u * wa + b.u * wb + c.u * wc,
                                  a.v * wa + b.v * wb + c.v * wc,
                                  int(a.material)};
                }
            }
        }
    }

    template <bool shadow> void draw(const Vertex *vertices, int nv, const Triangle *indices, int nt) {
        // Smooth the direction of anisotropic highlights along the guide.
        // Estimate the tangent in world space before clipping and projection.
        vector<V> tangents;
        if constexpr (!shadow) {
            tangents.resize(nv);
            for (int i = 0; i < nt; ++i) {
                Triangle t = indices[i];
                auto &a = vertices[t.a], &b = vertices[t.b], &c = vertices[t.c];
                if (int(a.material) != Hair)
                    continue;
                V d = (c.position - a.position) * (b.u - a.u) - (b.position - a.position) * (c.u - a.u);
                if ((b.u - a.u) * (c.v - a.v) < (b.v - a.v) * (c.u - a.u))
                    d = -d;
                d = unit(d);
                tangents[t.a] += d;
                tangents[t.b] += d;
                tangents[t.c] += d;
            }
            for (int i = 0; i < nv; ++i)
                if (int(vertices[i].material) == Hair)
                    tangents[i] = unit(tangents[i]);
        }
        // Project a shared vertex once per view. Keep only screen coordinates
        // and depth, referring to the original arrays for shading attributes.
        constexpr float near = .025f;
        vector<V> screen(nv);
        for (int i = 0; i < nv; ++i) {
            V p = view.toCamera(vertices[i].position);
            screen[i] = p.z >= near ? view.project(p, shadow) : p;
        }
        vector<int> additive;
        for (int i = 0; i < nt + int(additive.size()); ++i) {
            if (i == nt) {
                emission.resize(depth.size());
                energyFocus.resize(depth.size());
            }
            Triangle t = indices[i < nt ? i : additive[i - nt]];
            const Vertex &a = vertices[t.a], &b = vertices[t.b], &c = vertices[t.c];
            int mat = int(a.material);
            if (shadow && (mat == Glow || mat == Unlit || mat == Energy))
                continue;
            if (!shadow && mat == Energy && i < nt) {
                additive.push_back(i);
                continue;
            }
            V p = screen[t.a], q = screen[t.b], r = screen[t.c];
            if (std::min({p.z, q.z, r.z}) >= near) {
                if (!shadow && mat == Hair)
                    triangle<shadow>(a, b, c, p, q, r, tangents[t.a], tangents[t.b], tangents[t.c]);
                else
                    triangle<shadow>(a, b, c, p, q, r);
            } else if (std::max({p.z, q.z, r.z}) >= near) {
                // A straddling face must be clipped in camera space first.
                Vertex clip[3] = {a, b, c};
                for (auto &v : clip)
                    v.position = view.toCamera(v.position);
                Vertex poly[4];
                int n = 0;
                const Vertex *prev = &clip[2];
                for (auto &vertex : clip) {
                    const Vertex *v = &vertex;
                    if ((v->position.z >= near) != (prev->position.z >= near))
                        poly[n++] = cut(*prev, *v, near);
                    if (v->position.z >= near)
                        poly[n++] = *v;
                    prev = v;
                }
                V tangent;
                if (!shadow && mat == Hair)
                    tangent = unit(tangents[t.a] + tangents[t.b] + tangents[t.c]);
                for (int j = 2; j < n; ++j)
                    triangle<shadow>(poly[0], poly[j - 1], poly[j],
                                     view.project(poly[0].position, shadow),
                                     view.project(poly[j - 1].position, shadow),
                                     view.project(poly[j].position, shadow), tangent, tangent, tangent);
            }
        }
    }
};

inline std::array<V, 64> spiral() {
    std::array<V, 64> points;
    for (int i = 0; i < 64; ++i) {
        float a = i * 2.39996323f;
        points[i] = {std::cos(a), std::sin(a), std::sqrt(i + .5f)};
    }
    return points;
}
const auto disk = spiral();

// Interleaved gradient noise decorrelates neighboring pixels without the grid
// visible when the image width and a short sample sequence share a divisor.
inline float phase(int x, int y, float dx = 0, float dy = 0) {
    auto fract = [](float v) { return v - std::floor(v); };
    return fract(52.982f * fract((x + dx) * .06711056f + (y + dy) * .00583715f));
}
inline V rotationAt(int x, int y, const Settings &s) {
    return disk[int(phase(x, y, s.jitterX * 7, s.jitterY * 11) * 64)];
}

inline V rotated(V v, V d) {
    return {v.x * d.x - v.y * d.y, v.x * d.y + v.y * d.x, v.z};
}

// Two-scale blocker search for contact-hardening area shadows. Receiver-plane
// correction accounts for the change in depth along a sloping lit surface.
struct Shadow : Buffer {
    float softness;
    Shadow(V center, V light, int size, float span, float radius)
        : Buffer(View(center + light * 50.f, center, size, size, size / span), true), softness(radius) {
    }
    inline float sample(int x, int y) const {
        return unsigned(x) < unsigned(view.w) && unsigned(y) < unsigned(view.h) ? depth[y * view.w + x]
                                                                                : farPlane;
    }
    float quick(V p) const {
        V q = view.project(view.toCamera(p), true);
        return (sample(int(q.x + .5f), int(q.y + .5f)) + .004f) >= q.z;
    }
    float visibility(V pos, V normal, V rotation, int taps) const {
        float nf = std::max(.14f, -dot(normal, view.forward));
        V q = view.project(view.toCamera(pos + normal * (.93f / view.focal)), true);
        if (q.x < 0 || q.y < 0 || q.x >= view.w || q.y >= view.h)
            return 1;
        V slope{dot(normal, view.right) / nf, dot(normal, view.down) / nf, 0};
        auto delta = [&](float x, float y) {
            int sx = int(q.x + x + .5f), sy = int(q.y + y + .5f);
            float dz = (q.z - sample(sx, sy)) * view.focal;
            float correction = (sx - q.x) * slope.x + (sy - q.y) * slope.y;
            return dz + std::clamp(correction, -10.f, 10.f);
        };
        float occluders = 0, total = 0;
        float search = std::clamp(view.focal * softness * .183f, 1.5f, .054f * view.w);
        int searchTaps = taps > 12 ? 10 : 5;
        for (int k = 0; k < searchTaps; ++k) {
            V d = rotated(disk[k], rotation);
            float r = search * sq(k / float(searchTaps));
            float depthDelta = delta(r * d.x, r * d.y);
            // Reject geometry which cannot cast a shadow onto the receiver.
            if (depthDelta > 1.3f && r < softness * depthDelta + 2) {
                total += std::min(depthDelta, .54f * view.focal);
                occluders += 1;
            }
        }
        float radius = std::clamp(softness * total / std::max(1.f, occluders), 1.25f, search * 1.6f);
        float sum = 0, step = radius / std::sqrt(float(taps));
        for (int k = 0; k < taps; ++k) {
            V d = rotated(disk[k], rotation);
            float r = d.z * step;
            float dz = delta(d.x * r, d.y * r);
            float bias = .76f + r * .021f + (1 - nf) * .7f;
            sum += sat(.5f + (bias - dz) * .91f);
        }
        return sum / taps;
    }
};

inline float occlusion(const Buffer &g, int x, int y, float z, V rel, V normal, V rotation, int count) {
    auto &view = g.view;
    float radius = std::min(view.focal * .23f / z, .15f * view.h);
    float sum = 0;
    for (int k = 0; k < count; ++k) {
        V d = rotated(disk[k], rotation);
        float r = 1.5f + radius * sq((k + .5f) / count);
        int sx = int(x + .5f + d.x * r), sy = int(y + .5f + d.y * r);
        if (unsigned(sx) >= unsigned(view.w) || unsigned(sy) >= unsigned(view.h))
            continue;
        float dep = g.depth[sy * view.w + sx];
        if (std::abs(dep - z) > .32f)
            continue;
        V delta = view.ray(sx, sy) * dep - rel;
        float len = length(delta);
        sum += sat(dot(delta, normal) / (len + 1.e-5f) - .051f) * sat(1 - 3.13f * len);
    }
    return std::exp(-2.87f * sum / count);
}
