// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "math.hpp"

// Shadow maps and the main camera share the same clipping and coverage rules.
struct Surface {
    V normal, color;
    float u, v;
    int material;
};

struct Buffer {
    View view;
    vector<float> depth;
    vector<Surface> surface;
    bool ortho;
    Buffer(View v, bool shadow)
        : view(v), depth(v.w * v.h, farPlane), surface(shadow ? 0 : v.w * v.h), ortho(shadow) {}

    static Vertex cut(Vertex a, Vertex b, float near) {
        float t = (near - a.position.z) / (b.position.z - a.position.z);
        return {mix(a.position, b.position, t), mix(a.normal, b.normal, t), mix(a.color, b.color, t),
                a.u + (b.u - a.u) * t,          a.v + (b.v - a.v) * t,      a.material};
    }

    template <bool shadow> void triangle(const Vertex &a, const Vertex &b, const Vertex &c) {
        V p = view.project(a.position, shadow), q = view.project(b.position, shadow),
          r = view.project(c.position, shadow);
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
                    depth[i] = z;
                    wa *= z;
                    wb *= z;
                    wc *= z;
                    surface[i] = {a.normal * wa + b.normal * wb + c.normal * wc,
                                  a.color * wa + b.color * wb + c.color * wc,
                                  a.u * wa + b.u * wb + c.u * wc, a.v * wa + b.v * wb + c.v * wc,
                                  int(a.material)};
                }
            }
        }
    }

    template <bool shadow> void draw(const Vertex *vertices, int nv, const Triangle *indices, int nt) {
        vector<Vertex> local(vertices, vertices + nv);
        for (auto &v : local)
            v.position = view.toCamera(v.position);
        constexpr float near = .025f;
        for (int i = 0; i < nt; ++i) {
            Triangle t = indices[i];
            const Vertex &a = local[t.a], &b = local[t.b], &c = local[t.c];
            if (shadow && (int(a.material) == 6 || int(a.material) == 7))
                continue;
            if (std::min({a.position.z, b.position.z, c.position.z}) >= near) {
                triangle<shadow>(a, b, c);
            } else if (std::max({a.position.z, b.position.z, c.position.z}) >= near) {
                Vertex poly[4];
                int n = 0;
                const Vertex *prev = &c;
                for (auto v : {&a, &b, &c}) {
                    if ((v->position.z >= near) != (prev->position.z >= near))
                        poly[n++] = cut(*prev, *v, near);
                    if (v->position.z >= near)
                        poly[n++] = *v;
                    prev = v;
                }
                for (int j = 2; j < n; ++j)
                    triangle<shadow>(poly[0], poly[j - 1], poly[j]);
            }
        }
    }
};

inline std::array<V, 32> spiral() {
    std::array<V, 32> points;
    for (int i = 0; i < 32; ++i) {
        float angle = i * 2.39996323f;
        points[i] = {std::cos(angle), std::sin(angle), std::sqrt(i + .5f)};
    }
    return points;
}
const auto disk = spiral();

struct Shadow : Buffer {
    Shadow(V center, V light, int size, float span)
        : Buffer(View(center + light * 50.f, center, size, size, size / span), true) {}
    float visibility(V pos, V normal, int count) const {
        V q = view.project(view.toCamera(pos + normal * (1.6f / view.focal)), true);
        float radius = std::clamp(.015f * view.focal, 1.3f, 9.f);
        float slope = 1 - sat(-dot(normal, view.forward));
        float inv = radius / std::sqrt(float(count)), sum = 0;
        for (int k = 0; k < count; ++k) {
            V d = disk[k];
            float r = d.z * inv;
            int x = int(q.x + d.x * r + .5f), y = int(q.y + d.y * r + .5f);
            if (x < 0 || y < 0 || x >= view.w || y >= view.h) {
                sum += 1;
                continue;
            }
            float dz = q.z - depth[y * view.w + x];
            sum += sat(1.3f + slope * r * 1.35f - dz * view.focal * .72f);
        }
        return sum / count;
    }
};

// Hemisphere visibility from nearby depth samples, attenuated in world units.
inline float occlusion(const Buffer &g, int x, int y, float z, V rel, V normal, int count) {
    auto &view = g.view;
    float radius = std::min(view.focal * .25f / z, .13f * view.h);
    float sum = 0;
    for (int k = 0; k < count; ++k) {
        V d = disk[k];
        float r = 2 + radius * sq((k + .5f) / count);
        int sx = int(x + .5f + d.x * r), sy = int(y + .5f + d.y * r);
        if (sx < 0 || sy < 0 || sx >= view.w || sy >= view.h)
            continue;
        float dep = g.depth[sy * view.w + sx];
        if (std::abs(dep - z) > .36f)
            continue;
        V delta = view.ray(sx, sy) * dep - rel;
        float len = length(delta);
        sum += sat(dot(delta, normal) / (len + 1.e-5f) - .055f) * sat(1.f - 2.8f * len);
    }
    return std::exp(-2.75f * sum / count);
}
