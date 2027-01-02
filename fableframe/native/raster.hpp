// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "math.hpp"
#if defined(__AVX__) && !defined(FABLEFRAME_SCALAR)
#include <immintrin.h>
#endif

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
    vector<uint8_t> filter;
    vector<V> emission;
    vector<float> energyFocus;
    bool ortho;
    Buffer(View v, bool shadow)
        : view(v), depth(v.w * v.h, farPlane), surface(shadow ? 0 : v.w * v.h), ortho(shadow) {}

    // Every successful depth write decreases z. A snapshot therefore stays
    // conservative even after later triangles cover part of the tile.
    static constexpr int tile = 8;
    vector<float> farthest;
    unsigned submitted = 0;

    void refresh() {
        int cols = (view.w + tile - 1) / tile;
        int rows = (view.h + tile - 1) / tile;
        farthest.resize(cols * rows);
        for (int by = 0; by < rows; ++by) {
            for (int bx = 0; bx < cols; ++bx) {
                int left = bx * tile, top = by * tile;
                int r = std::min(view.w, left + tile), b = std::min(view.h, top + tile);
                auto row = depth.data() + top * view.w + left;
                // Unwritten samples are already the largest possible depth.
                float z = row[0];
                if (z != farPlane) {
#if defined(__AVX__) && !defined(FABLEFRAME_SCALAR)
                    static_assert(tile == 8, "AVX reduction assumes eight rows of eight samples");
                    if (r - left == tile && b - top == tile) {
                        auto scan = [&](int y) { return _mm256_loadu_ps(row + y * view.w); };
                        auto a = _mm256_max_ps(scan(0), scan(1));
                        auto c = _mm256_max_ps(scan(2), scan(3));
                        auto d = _mm256_max_ps(scan(4), scan(5));
                        auto e = _mm256_max_ps(scan(6), scan(7));
                        auto m = _mm256_max_ps(_mm256_max_ps(a, c), _mm256_max_ps(d, e));
                        auto h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
                        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
                        z = _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
                    } else
#endif
                    {
                        for (int y = top; y < b; ++y)
                            for (int x = left; x < r; ++x)
                                z = std::max(z, depth[y * view.w + x]);
                    }
                }
                farthest[by * cols + bx] = z;
            }
        }
    }

    bool hidden(int x0, int x1, int y0, int y1, float nearest) {
        if (++submitted % 131072 == 0)
            refresh();
        if (farthest.empty())
            return false;
        int cols = (view.w + tile - 1) / tile;
        for (int by = y0 / tile; by <= y1 / tile; ++by)
            for (int bx = x0 / tile; bx <= x1 / tile; ++bx)
                if (farthest[by * cols + bx] > nearest)
                    return false;
        return true;
    }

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
        // Two barycentric weights can be negative within the edge
        // tolerance. Leave headroom for that and for floating point error.
        float nearest = std::min({p.z, q.z, r.z}) - .00005f * std::max({p.z, q.z, r.z});
        if (hidden(x0, x1, y0, y1, nearest))
            return;
        V e = q - p, f = r - p;
        float area = e.x * f.y - e.y * f.x;
        if (std::abs(area) < 1e-8f)
            return;
        float inv = 1 / area;
        float bx = f.y * inv, by = -f.x * inv, cx = -e.y * inv, cy = e.x * inv;
        float iz0 = 1 / p.z, iz1 = 1 / q.z, iz2 = 1 / r.z;
        auto paint = [&](int i, float wa, float wb, float wc, float z) {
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
        };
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
#if defined(__AVX512F__) && !defined(FABLEFRAME_SCALAR)
            // Sixteen adjacent pixel centers share the two scanline constants.
            // Mask the last vector to stay inside the row, including narrow images.
            if ((shadow || int(a.material) != Energy) && right - left >= (shadow ? 4 : 8) &&
                view.w <= (1 << 24)) {
                const __m512 dyB = _mm512_set1_ps((y - p.y) * by);
                const __m512 dyC = _mm512_set1_ps((y - p.y) * cy);
                const __m512 offset =
                    _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
                for (int sx = left; sx <= right; sx += 16) {
                    __m512 xs = _mm512_add_ps(offset, _mm512_set1_ps(float(sx)));
                    __m512 dx = _mm512_sub_ps(xs, _mm512_set1_ps(p.x));
                    __m512 wb = _mm512_add_ps(_mm512_mul_ps(dx, _mm512_set1_ps(bx)), dyB);
                    __m512 wc = _mm512_add_ps(_mm512_mul_ps(dx, _mm512_set1_ps(cx)), dyC);
                    __m512 wa = _mm512_sub_ps(_mm512_sub_ps(_mm512_set1_ps(1), wb), wc);
                    __m512 least = _mm512_min_ps(wa, _mm512_min_ps(wb, wc));
                    __mmask16 mask = (1u << std::min(16, right - sx + 1)) - 1u;
                    mask &= _mm512_cmp_ps_mask(least, _mm512_set1_ps(-1e-5f), _CMP_GE_OQ);
                    if (!mask)
                        continue;
                    float *out = depth.data() + y * view.w + sx;
                    __m512 prev = _mm512_maskz_loadu_ps(mask, out);
                    if constexpr (shadow) {
                        __m512 z = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(wa, _mm512_set1_ps(p.z)),
                                                               _mm512_mul_ps(wb, _mm512_set1_ps(q.z))),
                                                 _mm512_mul_ps(wc, _mm512_set1_ps(r.z)));
                        _mm512_mask_storeu_ps(out, mask & _mm512_cmp_ps_mask(z, prev, _CMP_LT_OQ), z);
                    } else {
                        wa = wa * _mm512_set1_ps(iz0);
                        wb = wb * _mm512_set1_ps(iz1);
                        wc = wc * _mm512_set1_ps(iz2);
                        __m512 z = _mm512_maskz_div_ps(mask, _mm512_set1_ps(1), wa + wb + wc);
                        unsigned visible = mask & _mm512_cmp_ps_mask(z, prev, _CMP_LT_OQ);
                        while (visible) {
                            int lane = __builtin_ctz(visible);
                            paint(y * view.w + sx + lane, wa[lane], wb[lane], wc[lane], z[lane]);
                            visible &= visible - 1;
                        }
                    }
                }
                continue;
            }
#endif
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
                    paint(i, wa, wb, wc, z);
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
inline int phaseIndex(int x, int y, float ox, float oy) {
    return std::min(63, int(phase(x, y, ox, oy) * 64));
}
inline int phaseIndex(int x, int y, const Settings &s) {
    return phaseIndex(x, y, s.jitterX * 7, s.jitterY * 11);
}
inline V rotationAt(int x, int y, const Settings &s) {
    return disk[phaseIndex(x, y, s)];
}

// The lens, both shadow maps and the occlusion filter sample the same
// 64 rotated spirals. Tabulate the unit directions once at startup.
struct alignas(64) Pattern {
    float x[48], y[48], z[48];
    V operator[](int k) const { return {x[k], y[k], z[k]}; }
};
const auto patterns = []() {
    std::array<Pattern, 64> out;
    for (int i = 0; i < 64; i++) {
        V d = disk[i];
        for (int j = 0; j < 48; j++) {
            V v = disk[j];
            out[i].x[j] = v.x * d.x - v.y * d.y;
            out[i].y[j] = v.x * d.y + v.y * d.x;
            out[i].z[j] = v.z;
        }
    }
    return out;
}();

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
    // Depth from the illuminated side approximates the path through a thin
    // feature. A distant blocker suppresses transmission. Interpolate the
    // attenuation, not the depth, across silhouettes and shadow edges.
    float transmission(V pos) const {
        V q = view.project(view.toCamera(pos), true);
        if (q.x < 0 || q.y < 0 || q.x >= view.w - 1 || q.y >= view.h - 1)
            return 0;
        int x = int(q.x), y = int(q.y);
        float u = q.x - x, v = q.y - y;
        auto pass = [&](int i, int j) {
            float path = q.z - depth[j * view.w + i];
            return path < -.002f || path > .065f ? 0.f : std::exp(-68.f * std::max(path, 0.f));
        };
        return (pass(x, y) * (1 - u) + pass(x + 1, y) * u) * (1 - v) +
               (pass(x, y + 1) * (1 - u) + pass(x + 1, y + 1) * u) * v;
    }
    float visibility(V pos, V normal, const Pattern &rotation, int taps) const {
        float nf = std::max(.14f, -dot(normal, view.forward));
        V q = view.project(view.toCamera(pos + normal * (.93f / view.focal)), true);
        if (q.x < 0 || q.y < 0 || q.x >= view.w || q.y >= view.h)
            return 1;
        V slope{dot(normal, view.right) / nf, dot(normal, view.down) / nf, 0};
        float occluders = 0, total = 0;
        float search = std::clamp(view.focal * softness * .183f, 1.5f, .054f * view.w);
        int searchTaps = taps > 12 ? 10 : 5;
#if defined(__AVX512F__) && !defined(FABLEFRAME_SCALAR)
        // Evaluate receiver depth and slope compensation on sixteen shadow taps.
        // The scalar sum preserves the order of the reference filter.
        auto difference = [&](int k, __m512 r, __mmask16 mask) {
            __m512 dx = _mm512_load_ps(rotation.x + k) * r;
            __m512 dy = _mm512_load_ps(rotation.y + k) * r;
            __m512i sx = _mm512_cvttps_epi32(_mm512_set1_ps(q.x) + dx + _mm512_set1_ps(.5f));
            __m512i sy = _mm512_cvttps_epi32(_mm512_set1_ps(q.y) + dy + _mm512_set1_ps(.5f));
            mask &= _mm512_cmplt_epu32_mask(sx, _mm512_set1_epi32(view.w));
            mask &= _mm512_cmplt_epu32_mask(sy, _mm512_set1_epi32(view.h));
            auto i = _mm512_add_epi32(sx, _mm512_mullo_epi32(sy, _mm512_set1_epi32(view.w)));
            auto d = _mm512_mask_i32gather_ps(_mm512_set1_ps(farPlane), mask, i, depth.data(), 4);
            auto u = _mm512_cvtepi32_ps(sx) - _mm512_set1_ps(q.x);
            auto v = _mm512_cvtepi32_ps(sy) - _mm512_set1_ps(q.y);
            auto correction = u * _mm512_set1_ps(slope.x) + v * _mm512_set1_ps(slope.y);
            auto dz = (_mm512_set1_ps(q.z) - d) * _mm512_set1_ps(view.focal);
            return dz + _mm512_min_ps(_mm512_max_ps(correction, _mm512_set1_ps(-10.f)),
                                      _mm512_set1_ps(10.f));
        };
        alignas(64) float values[16];
        const __m512 indices = _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512 factors = indices / _mm512_set1_ps(searchTaps);
        auto dist = _mm512_set1_ps(search) * (factors * factors);
        auto deltaZ = difference(0, dist, (1u << searchTaps) - 1u);
        unsigned blocked =
            ((1u << searchTaps) - 1u) & _mm512_cmp_ps_mask(deltaZ, _mm512_set1_ps(1.3f), _CMP_GT_OQ) &
            _mm512_cmp_ps_mask(dist, _mm512_set1_ps(softness) * deltaZ + _mm512_set1_ps(2), _CMP_LT_OQ);
        _mm512_store_ps(values, _mm512_min_ps(deltaZ, _mm512_set1_ps(.54f * view.focal)));
        while (blocked) {
            total += values[__builtin_ctz(blocked)];
            occluders += 1;
            blocked &= blocked - 1;
        }
        float radius = std::clamp(softness * total / std::max(1.f, occluders), 1.25f, search * 1.6f);
        float sum = 0, step = radius / std::sqrt(float(taps));
        for (int k = 0; k < taps; k += 16) {
            auto r = _mm512_load_ps(rotation.z + k) * _mm512_set1_ps(step);
            int count = std::min(taps - k, 16);
            auto dz = difference(k, r, (1u << count) - 1u);
            auto bias =
                _mm512_set1_ps(.76f) + r * _mm512_set1_ps(.021f) + _mm512_set1_ps((1 - nf) * .7f);
            auto light = _mm512_set1_ps(.5f) + (bias - dz) * _mm512_set1_ps(.91f);
            _mm512_store_ps(
                values, _mm512_min_ps(_mm512_set1_ps(1), _mm512_max_ps(_mm512_setzero_ps(), light)));
            for (int j = 0; j < count; ++j)
                sum += values[j];
        }
#else
        auto delta = [&](float x, float y) {
            int sx = int(q.x + x + .5f), sy = int(q.y + y + .5f);
            float dz = (q.z - sample(sx, sy)) * view.focal;
            float correction = (sx - q.x) * slope.x + (sy - q.y) * slope.y;
            return dz + std::clamp(correction, -10.f, 10.f);
        };
        for (int k = 0; k < searchTaps; ++k) {
            V d = rotation[k];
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
            V d = rotation[k];
            float r = d.z * step;
            float dz = delta(d.x * r, d.y * r);
            float bias = .76f + r * .021f + (1 - nf) * .7f;
            sum += sat(.5f + (bias - dz) * .91f);
        }
#endif
        return sum / taps;
    }
};

template <int count>
inline float occlusion(const Buffer &g, int x, int y, float z, V rel, V normal,
                       const Pattern &rotation) {
    // Tap radii are fixed for the three quality and distance tiers. Keep
    // the original floating-point order, including the division before squaring.
    static constexpr auto fractions = []() {
        std::array<float, count> r{};
        for (int k = 0; k < count; ++k) {
            float unitRadius = (k + .5f) / count;
            r[k] = unitRadius * unitRadius;
        }
        return r;
    }();
    auto &view = g.view;
    float radius = std::min(view.focal * .23f / z, .15f * view.h);
    float sum = 0;
    for (int k = 0; k < count; ++k) {
        V d = rotation[k];
        float r = 1.5f + radius * fractions[k];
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
