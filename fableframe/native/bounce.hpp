// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "raster.hpp"
#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
#include <immintrin.h>
#endif

// Secondary rays use a compact hierarchy over nearby surfaces. The primary
// camera and the two shadow passes always use exact rasterized geometry.
struct Bounds {
    V lo{farPlane, farPlane, farPlane}, hi{-farPlane, -farPlane, -farPlane};
    void extend(V p) {
        lo = minimum(lo, p);
        hi = maximum(hi, p);
    }
    bool intersects(V p, V inv, float limit) const {
        V a = (lo - p) * inv, b = (hi - p) * inv;
        V n = minimum(a, b), f = maximum(a, b);
        return std::max({.0001f, n.x, n.y, n.z}) <= std::min({limit, f.x, f.y, f.z});
    }
};

inline float component(V p, int axis) {
    return axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
}

constexpr int maxIndirect = 128;

struct Contact {
    int index = -1;
    float distance, u = 0, v = 0;
};

#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
// Index by the direction code and hit mask. The low bits describe the
// farthest child, which must be pushed first onto a last-in-first-out stack.
template <int levels> static auto makeOrders() {
    constexpr int lanes = 1 << levels, masks = 1 << lanes;
    constexpr int codes = 1 << (lanes - 1);
    std::array<unsigned, codes * masks> data{};
    for (int code = 0; code < codes; ++code)
        for (int visible = 0; visible < masks; ++visible) {
            unsigned order = 0;
            for (int i = 0; i < lanes; i++) {
                int k = 0;
                for (int j = levels - 1; j >= 0; --j)
                    k = k * 2 + 1 + (((i >> j) ^ (code >> k)) & 1);
                k -= lanes - 1;
                if (visible & (1 << k))
                    order = (order << levels) | k;
            }
            data[masks * code + visible] = order;
        }
    return data;
}

// Keep the table local to this translation unit. Multiple CPU variants can
// coexist in one process, each with a different number of lanes.
template <int levels> static const auto childOrders = makeOrders<levels>();
#endif

class RayScene {
    struct Primitive {
        V a, b, c;
        int source;
        V center() const { return a + (b + c) * (1.f / 3); }
        void intersect(V p, V dir, Contact &hit) const {
            V m = cross(dir, c);
            float det = dot(b, m);
            if (std::abs(det) < 1.e-11f)
                return;
            V d = p - a;
            float u = dot(d, m) / det;
            if (u < 0 || u > 1)
                return;
            V q = cross(d, b);
            float v = dot(dir, q) / det;
            if (v < 0 || u + v > 1)
                return;
            float t = dot(c, q) / det;
            if (t > .00017f && t < hit.distance)
                hit = {source, t, u, v};
        }
    };
    struct Node {
        Bounds bounds;
        int start, length, axis, right;
    };
    // Only the centroid and source index move during partitioning. Rebuild
    // the edges once, directly in the final leaf order.
    struct Key {
        V center;
        int source;
    };
    vector<Key> keys;
#if !defined(__AVX2__) || defined(FABLEFRAME_SCALAR)
    vector<Primitive> triangles;
#endif
    vector<Node> nodes;
    const Vertex *vertices;
    const Triangle *indices;

#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
#ifdef __AVX2__
    // Test a leaf's triangles with the same Möller–Trumbore arithmetic
    // and tie order used by Primitive::intersect.
    struct alignas(32) Packet {
        struct Triple {
            __m256 x, y, z;
            Triple operator-(Triple other) const { return {x - other.x, y - other.y, z - other.z}; }
            Triple cross(Triple other) const {
                return {y * other.z - z * other.y, z * other.x - x * other.z,
                        x * other.y - y * other.x};
            }
            __m256 dot(Triple other) const { return x * other.x + y * other.y + z * other.z; }
            static Triple splat(V v) {
                return {_mm256_set1_ps(v.x), _mm256_set1_ps(v.y), _mm256_set1_ps(v.z)};
            }
        };
        alignas(32) float a[3][8]{}, b[3][8]{}, c[3][8]{};
        int id[8]{};

        Packet(const Primitive *first, int count) {
            for (int j = 0; j < count; ++j) {
                for (int k = 0; k < 3; ++k) {
                    a[k][j] = component(first[j].a, k);
                    b[k][j] = component(first[j].b, k);
                    c[k][j] = component(first[j].c, k);
                }
                id[j] = first[j].source;
            }
        }
        void intersect(V origin, V direction, Contact &hit) const {
            auto load = [](const float (*v)[8]) {
                return Triple{_mm256_load_ps(v[0]), _mm256_load_ps(v[1]), _mm256_load_ps(v[2])};
            };
            const auto o = Triple::splat(origin), d = Triple::splat(direction);
            const auto start = load(a), side = load(b), edge = load(c);
            const auto m = d.cross(edge);
            const auto det = side.dot(m);
            const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1);
            auto valid = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), det),
                                       _mm256_set1_ps(1.e-11f), _CMP_GE_OQ);
            const auto divisor = _mm256_blendv_ps(one, det, valid);
            const auto delta = o - start;
            const auto u = delta.dot(m) / divisor;
            valid = _mm256_and_ps(valid, _mm256_cmp_ps(u, zero, _CMP_GE_OQ));
            valid = _mm256_and_ps(valid, _mm256_cmp_ps(u, one, _CMP_LE_OQ));
            // Keep the divisions independent. Apply all edge masks before
            // reading candidates in their original order.
            const auto q = delta.cross(side);
            const auto v = d.dot(q) / divisor;
            valid = _mm256_and_ps(valid, _mm256_cmp_ps(v, zero, _CMP_GE_OQ));
            valid = _mm256_and_ps(valid, _mm256_cmp_ps(u + v, one, _CMP_LE_OQ));
            const auto t = edge.dot(q) / divisor;
            valid = _mm256_and_ps(valid, _mm256_cmp_ps(t, _mm256_set1_ps(.00017f), _CMP_GT_OQ));
            valid = _mm256_and_ps(valid, _mm256_cmp_ps(t, _mm256_set1_ps(hit.distance), _CMP_LT_OQ));
            unsigned mask = _mm256_movemask_ps(valid);
            while (mask) {
                int j = __builtin_ctz(mask);
                if (t[j] < hit.distance)
                    hit = {id[j], t[j], u[j], v[j]};
                mask &= mask - 1;
            }
        }
    };
    vector<Packet> leaves;
#endif

    // Pack two binary levels on SSE2 and three on AVX2. Child order is
    // determined by the original split axes, including exact distance ties.
#ifdef __AVX2__
    static constexpr int levels = 3;
    using Lane = __m256;
    static Lane splat(float v) { return _mm256_set1_ps(v); }
    static Lane load(const float *v) { return _mm256_load_ps(v); }
    static Lane lower(Lane a, Lane b) { return _mm256_min_ps(a, b); }
    static Lane upper(Lane a, Lane b) { return _mm256_max_ps(a, b); }
    static unsigned mask(Lane a, Lane b, float *enter) {
        _mm256_store_ps(enter, a);
        return _mm256_movemask_ps(_mm256_cmp_ps(a, b, _CMP_LE_OQ));
    }
#else
    static constexpr int levels = 2;
    using Lane = __m128;
    static Lane splat(float v) { return _mm_set1_ps(v); }
    static Lane load(const float *v) { return _mm_load_ps(v); }
    static Lane lower(Lane a, Lane b) { return _mm_min_ps(a, b); }
    static Lane upper(Lane a, Lane b) { return _mm_max_ps(a, b); }
    static unsigned mask(Lane a, Lane b, float *enter) {
        _mm_store_ps(enter, a);
        return _mm_movemask_ps(_mm_cmple_ps(a, b));
    }
#endif
    static constexpr int lanes = 1 << levels;
    static constexpr int masks = 1 << lanes;
    struct alignas(64) Wide {
        float lo[3][lanes]{}, hi[3][lanes]{};
        int address[lanes]{};
#ifndef __AVX2__
        uint8_t count[lanes]{};
#endif
        uint8_t active{}, order[8]{};

        unsigned hits(Lane x, Lane y, Lane z, Lane ix, Lane iy, Lane iz, float limit,
                      float *enter) const {
            auto slabs = [&](int k, Lane p, Lane inv, Lane &near, Lane &far) {
                Lane a = (load(lo[k]) - p) * inv;
                Lane b = (load(hi[k]) - p) * inv;
                near = upper(near, lower(a, b));
                far = lower(far, upper(a, b));
            };
            Lane near = splat(.0001f), far = splat(limit);
            slabs(0, x, ix, near, far);
            slabs(1, y, iy, near, far);
            slabs(2, z, iz, near, far);
            return active & mask(near, far, enter);
        }
    };
    static_assert(sizeof(Wide) == 32 * lanes);
    vector<Wide> blocks;

    int pack(int root) {
        int base = int(blocks.size());
        blocks.emplace_back();
        Wide row;
        // A zero-based binary heap gives each split a bit in the direction
        // code. An early leaf takes the first lane of its unused subtree.
        int splitAxes[lanes - 1]{};
        auto append = [&](auto &self, int next, int i) -> void {
            const auto &n = nodes[next];
            if (i < lanes - 1 && !n.length) {
                splitAxes[i] = n.axis;
                self(self, next + 1, 2 * i + 1);
                self(self, n.right, 2 * i + 2);
                return;
            }
            while (i < lanes - 1)
                i = 2 * i + 1;
            int k = i - (lanes - 1);
            row.active |= 1 << k;
            for (int d = 0; d < 3; d++) {
                row.lo[d][k] = component(n.bounds.lo, d);
                row.hi[d][k] = component(n.bounds.hi, d);
            }
#ifndef __AVX2__
            row.count[k] = uint8_t(n.length);
#endif
            row.address[k] = n.length ? ~n.start : pack(next);
        };
        append(append, root, 0);
        for (int octant = 0; octant < 8; ++octant) {
            int code = 0;
            for (int i = 0; i < lanes - 1; ++i)
                code |= ((octant >> splitAxes[i]) & 1) << i;
            row.order[octant] = code;
        }
        blocks[base] = row;
        return base;
    }

    bool traceWide(V p, V dir, V inv, Contact &hit) const {
        Lane x = splat(p.x), y = splat(p.y), z = splat(p.z);
        Lane ix = splat(inv.x), iy = splat(inv.y), iz = splat(inv.z);
        int octant = (dir.x < 0 ? 1 : 0) | (dir.y < 0 ? 2 : 0) | (dir.z < 0 ? 4 : 0);
        // Descend straight into the first candidate and stack only siblings.
        // A negative address identifies a leaf, including leaf zero.
        struct Entry {
            int address;
            float near;
#ifndef __AVX2__
            int count;
#endif
        };
        // At most 42 midpoint plus 31 balanced splits. Each packed level
        // leaves at most lanes-1 siblings pending.
        Entry stack[1 + (lanes - 1) * ((73 + levels - 1) / levels)];
        Entry current{};
        int n = 0;
        const auto &orders = childOrders<levels>;
        for (;;) {
            if (current.address < 0) {
                int first = ~current.address;
#ifdef __AVX2__
                leaves[first].intersect(p, dir, hit);
#else
                for (int i = first; i < first + current.count; ++i)
                    triangles[i].intersect(p, dir, hit);
#endif
            } else {
                const auto &node = blocks[current.address];
                alignas(32) float near[lanes];
                unsigned visible = node.hits(x, y, z, ix, iy, iz, hit.distance, near);
                if (visible) {
                    auto child = [&](int k) {
#ifdef __AVX2__
                        return Entry{node.address[k], near[k]};
#else
                        return Entry{node.address[k], near[k], node.count[k]};
#endif
                    };
                    if ((visible & (visible - 1)) == 0) {
                        current = child(__builtin_ctz(visible));
                    } else {
                        unsigned order = orders[masks * node.order[octant] + visible];
                        int last = __builtin_popcount(visible) - 1;
                        for (int j = 0; j < last; ++j, order >>= levels)
                            stack[n++] = child(order & (lanes - 1));
                        current = child(order & (lanes - 1));
                    }
                    continue;
                }
            }
            do {
                if (!n)
                    return hit.index >= 0;
                current = stack[--n];
            } while (current.near > hit.distance);
        }
    }
#endif

    static constexpr int leafSize = 6;
    int split(int first, int last, int depth) {
        int index = int(nodes.size());
        nodes.push_back({{}, first, last - first, 0, 0});
        if (last - first <= leafSize) {
            auto &box = nodes[index].bounds;
            Primitive row[leafSize];
            for (int i = first; i < last; ++i) {
                int id = keys[i].source;
                auto tri = indices[id];
                auto a = vertices[tri.a].position;
                auto b = vertices[tri.b].position;
                auto c = vertices[tri.c].position;
                Primitive t{a, b - a, c - a, id};
                row[i - first] = t;
                box.extend(t.a);
                box.extend(t.a + t.b);
                box.extend(t.a + t.c);
            }
#if defined(__AVX2__) && !defined(FABLEFRAME_SCALAR)
            nodes[index].start = int(leaves.size());
            leaves.emplace_back(row, last - first);
#else
            triangles.insert(triangles.end(), row, row + (last - first));
#endif
            return index;
        }
        Bounds centers;
        for (int i = first; i < last; i++)
            centers.extend(keys[i].center);
        V span = centers.hi - centers.lo;
        int axis = span.x >= std::max(span.y, span.z) ? 0 : (span.y >= span.z ? 1 : 2);
        float pivot = component(centers.lo + span * .5f, axis);
        auto mid = std::partition(keys.begin() + first, keys.begin() + last,
                                  [&](const Key &t) { return component(t.center, axis) < pivot; });
        int cut = int(mid - keys.begin());
        // Cap recursion on clustered centroids but keep the six-triangle leaf limit.
        if (cut == first || cut == last || depth >= 42)
            cut = first + (last - first) / 2;
        int left = split(first, cut, depth + 1);
        int right = split(cut, last, depth + 1);
        // Each triangle contributes its vertices exactly once. Internal
        // boxes are unions of the two disjoint ranges beneath them.
        auto &box = nodes[index].bounds;
        box = nodes[left].bounds;
        box.extend(nodes[right].bounds.lo);
        box.extend(nodes[right].bounds.hi);
        nodes[index].length = 0;
        nodes[index].axis = axis;
        nodes[index].right = right;
        return index;
    }

  public:
    RayScene(const Vertex *v, const Triangle *f, int n, const Settings &s) : vertices(v), indices(f) {
        // A shadow-casting lamp may see an occluder beyond the camera's
        // short bounce range. Include the whole scene for that opt-in pass.
        bool shadows = false;
        for (int i = 0; i < s.lampCount; ++i)
            shadows |= s.lamps[i].shadowRays > 0;
        if (!s.indirect && !shadows)
            return;
        keys.reserve(n);
        V center = s.target;
        float reach = std::max(3.2f, 1.25f * s.focus * 36 / s.lens);
        for (int i = 0; i < n; ++i) {
            int m = int(v[f[i].a].material);
            if (m == Energy || m == Glow || m == Unlit)
                continue;
            V a = v[f[i].a].position, b = v[f[i].b].position, c = v[f[i].c].position;
            V d = maximum(minimum(a, minimum(b, c)) - center, center - maximum(a, maximum(b, c)));
            if (!shadows && std::max({d.x, d.y, d.z}) > reach)
                continue;
            keys.push_back({Primitive{a, b - a, c - a, i}.center(), i});
        }
        if (!keys.empty()) {
            nodes.reserve(keys.size() / 2);
#if defined(__AVX2__) && !defined(FABLEFRAME_SCALAR)
            leaves.reserve(keys.size() / 4 + 1);
#else
            triangles.reserve(keys.size());
#endif
            split(0, int(keys.size()), 0);
            vector<Key>().swap(keys);
#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
            blocks.reserve(nodes.size() / (lanes - 1) + 1);
            pack(0);
            vector<Node>().swap(nodes);
#endif
        }
    }
    bool trace(V p, V dir, Contact &hit) const {
#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
        if (blocks.empty())
#else
        if (triangles.empty())
#endif
            return false;
        auto inverse = [](float d) { return std::abs(d) < 1e-10f ? std::copysign(1e10f, d) : 1.f / d; };
        V inv{inverse(dir.x), inverse(dir.y), inverse(dir.z)};
#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
        return traceWide(p, dir, inv, hit);
#else
        int stack[80] = {0}, n = 1;
        while (n) {
            int index = stack[--n];
            const Node &node = nodes[index];
            if (!node.bounds.intersects(p, inv, hit.distance))
                continue;
            if (node.length == 0) {
                bool pos = component(dir, node.axis) >= 0;
                stack[n++] = pos ? node.right : index + 1;
                stack[n++] = pos ? index + 1 : node.right;
            } else {
                for (int i = node.start; i < node.start + node.length; ++i)
                    triangles[i].intersect(p, dir, hit);
            }
        }
        return hit.index >= 0;
#endif
    }
    void sample(Contact hit, V &normal, V &albedo) const {
        auto tri = indices[hit.index];
        auto &a = vertices[tri.a], &b = vertices[tri.b], &c = vertices[tri.c];
        float w = 1 - hit.u - hit.v;
        normal = unit(a.normal * w + b.normal * hit.u + c.normal * hit.v);
        albedo = a.color * w + b.color * hit.u + c.color * hit.v;
        if (int(a.material) == Eye || int(a.material) == Cornea)
            albedo = {.22f, .19f, .17f};
    }
};

inline V ambient(V n, const Settings &s) {
    V ground{.26f, .131f, .079f}, horizon{.202f, .232f, .31f}, sky{.30f, .46f, .697f};
    V result = n.z > 0 ? mix(horizon, sky, n.z) : mix(horizon, ground, -n.z);
    return result * s.ambient;
}

inline V environment(V d, const Settings &s) {
    float band = smooth(-.29f, .07f, d.z);
    V env = mix({.154f, .070f, .046f}, {.488f, .722f, 1.123f}, band);
    float skylight = smooth(.27f, .99f, 1 - std::abs(d.z - .132f) * 2.1f);
    env += V{1.f, .812f, .623f} * (.55f * skylight);
    env +=
        V{.98f, .935f, .83f} * (1.46f * std::pow(sat(dot(d, unit(s.key + V{.45f, .13f, .46f}))), 17.f));
    return env;
}

struct Probe {
    V color, normal;
    float depth = farPlane, visibility = 1;
};

// Reconstruct low-frequency diffuse bounce at full resolution, rejecting
// samples that belong to a separate surface or face the wrong way.
class Bounce {
    const Settings &s;
    const Shadow &key, &sun;
    const RayScene &scene;
    int pitch, w, h;
    vector<Probe> cache;
    vector<V> glossy;

    V litHit(V p, V dir, Contact h) const {
        V n, c;
        scene.sample(h, n, c);
        n = face(n, -dir);
        V q = p + dir * h.distance + n * .003f;
        V energy = ambient(n, s);
        if (dot(n, s.key) > 0)
            energy += s.keyColor * (dot(n, s.key) * key.quick(q));
        if (dot(n, s.sun) > 0)
            energy += s.sunColor * (dot(n, s.sun) * sun.quick(q));
        return c * energy;
    }
    // Trace short glossy rays into the same local hierarchy as the diffuse
    // probes. Filter the reflected radiance before applying each surface tint.
    void reflections(const Buffer &g) {
        auto &v = g.view;
        glossy.resize(g.depth.size());
        vector<V> tmp(glossy.size());
        auto eligible = [&](int i) {
            return g.filter[i] == Metal || g.filter[i] == Gem || g.filter[i] == Water;
        };
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
        for (int top = 0; top < v.h; top += 24)
            for (int left = 0; left < v.w; left += 24)
                for (int y = top; y < std::min(top + 24, v.h); ++y)
                    for (int x = left; x < std::min(left + 24, v.w); ++x) {
                        int i = y * v.w + x;
                        if (!eligible(i))
                            continue;
                        V ray = v.ray(x, y), eye = unit(-ray), n = face(g.surface[i].normal, eye);
                        V p = v.eye + ray * g.depth[i] + n * .00145f;
                        V mirror = n * (2 * dot(n, eye)) - eye;
                        V a = unit(cross(mirror, std::abs(mirror.z) < .98f ? V{0, 0, 1} : V{0, 1, 0})),
                          b = cross(mirror, a);
                        bool water = g.filter[i] == Water;
                        float rough = water ? .014f : g.surface[i].material == Metal ? .196f : .071f;
                        float radius = rough * std::sqrt(phase(y, x, 4 * s.jitterX, 6 * s.jitterY));
                        V offset = rotationAt(x, y, s);
                        V dir = unit(mirror + (a * offset.x + b * offset.y) * radius);
                        V incoming = environment(dir, s);
                        Contact h{-1, water ? 14.f : 2.4f};
                        if (dot(dir, n) > 0 && scene.trace(p, dir, h)) {
                            float amount = water ? .96f * (1.f - smooth(8.f, 14.f, h.distance))
                                                 : .49f * (1.f - smooth(.64f, 2.4f, h.distance));
                            incoming = mix(incoming, litHit(p, dir, h), amount);
                        }
                        glossy[i] = incoming;
                    }
        // Sparse à trous kernel, clipped to the local facet at silhouettes.
        for (int stride : {1, 2, 4}) {
#pragma omp parallel for schedule(dynamic, 12)
            for (int y = 0; y < v.h; ++y)
                for (int x = 0; x < v.w; ++x) {
                    int i = y * v.w + x;
                    if (!eligible(i))
                        continue;
                    V n = g.surface[i].normal;
                    V total = glossy[i] * 4;
                    float sum = 4;
                    for (int dy : {-stride, 0, stride})
                        for (int dx : {-stride, 0, stride}) {
                            if ((dx == 0 && dy == 0) || unsigned(x + dx) >= unsigned(v.w) ||
                                unsigned(y + dy) >= unsigned(v.h))
                                continue;
                            int j = i + dx + dy * v.w;
                            if (g.filter[i] != g.filter[j])
                                continue;
                            float a = dot(n, g.surface[j].normal);
                            float weight = sat(48.f * (a - .976f)) *
                                           sat(1 - std::abs(g.depth[i] - g.depth[j]) * 28.f);
                            if (dx == 0 || dy == 0)
                                weight *= 2;
                            total += glossy[j] * weight;
                            sum += weight;
                        }
                    tmp[i] = total / sum;
                }
            glossy.swap(tmp);
        }
    }

  public:
    Bounce(const Settings &settings, const Shadow &key, const Shadow &sun, const Buffer &g,
           const RayScene &rays)
        : s(settings), key(key), sun(sun), scene(rays) {
        if (!s.indirect)
            return;
        auto &v = g.view;
        reflections(g);
        pitch = std::max(2, 3 * s.samples);
        w = (v.w + pitch - 1) / pitch;
        h = (v.h + pitch - 1) / pitch;
        cache.resize(w * h);
        std::array<float, maxIndirect> radial, axial;
        for (int j = 0; j < s.indirect; ++j) {
            float u = (j + .5f) / s.indirect;
            radial[j] = std::sqrt(u);
            axial[j] = std::sqrt(1 - u);
        }
#pragma omp parallel for collapse(2) schedule(dynamic, 4)
        for (int top = 0; top < h; top += 8)
            for (int left = 0; left < w; left += 8)
                for (int y = top; y < std::min(top + 8, h); ++y)
                    for (int x = left; x < std::min(left + 8, w); ++x) {
                        int k = y * w + x, sx = std::min(v.w - 1, x * pitch + pitch / 2),
                            sy = std::min(v.h - 1, y * pitch + pitch / 2);
                        int i = sy * v.w + sx;
                        float z = g.depth[i];
                        if (z > s.focus + 1.68f || z >= farPlane)
                            continue;
                        V ray = v.ray(sx, sy);
                        V n = face(g.surface[i].normal, -ray);
                        if (dot(n, n) < .94f)
                            continue;
                        V p = v.eye + ray * z + n * .00078f;
                        V a = unit(cross(n, std::abs(n.z) < .98f ? V{0, 0, 1} : V{0, 1, 0})),
                          b = cross(n, a);
                        V rot = rotationAt(x, y, s);
                        V dirX = a * rot.x + b * rot.y, dirY = b * rot.x - a * rot.y;
                        V acc;
                        float blocked = 0;
                        for (int j = 0; j < s.indirect; ++j) {
                            V d = disk[j % 64];
                            V dir = (dirX * d.x + dirY * d.y) * radial[j] + n * axial[j];
                            Contact hit{-1, .77f};
                            if (!scene.trace(p, dir, hit))
                                continue;
                            float weight = sq(1 - hit.distance / .77f);
                            blocked += weight;
                            V diffuse = minimum(litHit(p, dir, hit), {1.8f, 1.65f, 1.43f});
                            acc += diffuse * (weight * .528f);
                        }
                        cache[k] = {acc / s.indirect, n, z, 1 - blocked / s.indirect};
                    }
    }
    V diffuse(int x, int y, float z, V n, float &ao) const {
        V field = ambient(n, s);
        if (!s.indirect || z > s.focus + 1.68f)
            return field * ao;
        int gx = x / pitch, gy = y / pitch;
        float fx = float(x - pitch / 2) / pitch, fy = float(y - pitch / 2) / pitch;
        float weight = 0, visible = 0;
        V acc;
        for (int j = std::max(0, gy - 1); j <= std::min(gy + 1, h - 1); ++j) {
            for (int i = std::max(0, gx - 1); i <= std::min(gx + 1, w - 1); ++i) {
                auto &q = cache[j * w + i];
                float a = sat(1.f - std::abs(z - q.depth) * 18.f) * sat(2.5f * dot(q.normal, n) - 1.5f);
                float wt = sq(a) * sat(1.f - .32f * (sq(i - fx) + sq(j - fy)));
                weight += wt;
                visible += wt * q.visibility;
                acc += q.color * wt;
            }
        }
        float blend = smooth(.03f, .77f, weight);
        float inv = 1.f / std::max(.0001f, weight);
        float sky = visible * inv;
        ao = ao * (1 - blend * .5f) + sky * (.5f * blend);
        return mix(field * ao, field * (.08f + .92f * sky) + acc * (inv * s.bounce), blend);
    }
    V reflected(int i, V direction, bool near) const {
        return s.indirect && near ? glossy[i] : environment(direction, s);
    }
};
