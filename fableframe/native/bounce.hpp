// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "raster.hpp"
#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
#include <emmintrin.h>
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

struct Contact {
    int index = -1;
    float distance, u = 0, v = 0;
};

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
    vector<Primitive> triangles;
    vector<Node> nodes;
    const Vertex *vertices;
    const Triangle *indices;

#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
    // Collapse two binary levels. Four boxes can now be tested in a single
    // SIMD operation on x86, without changing triangle order at shared edges.
    struct alignas(64) Wide {
        float lo[3][4]{}, hi[3][4]{};
        int start[4]{};
        uint8_t count[4]{}, order[8]{}, active{};

        unsigned hits(__m128 x, __m128 y, __m128 z, __m128 ix, __m128 iy, __m128 iz, float limit,
                      float *enter) const {
            auto slabs = [&](int k, __m128 p, __m128 inv, __m128 &near, __m128 &far) {
                __m128 a = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(lo[k]), p), inv);
                __m128 b = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(hi[k]), p), inv);
                near = _mm_max_ps(near, _mm_min_ps(a, b));
                far = _mm_min_ps(far, _mm_max_ps(a, b));
            };
            __m128 near = _mm_set1_ps(.0001f), far = _mm_set1_ps(limit);
            slabs(0, x, ix, near, far);
            slabs(1, y, iy, near, far);
            slabs(2, z, iz, near, far);
            _mm_store_ps(enter, near);
            return active & _mm_movemask_ps(_mm_cmple_ps(near, far));
        }
    };
    static_assert(sizeof(Wide) == 128);
    vector<Wide> blocks;

    int pack(int root) {
        int base = int(blocks.size());
        blocks.emplace_back();
        Wide row;
        int splitAxes[3] = {nodes[root].axis};
        for (int side = 0; side < 2; ++side) {
            if (nodes[root].length && side)
                break;
            int subtree = nodes[root].length ? root : side ? nodes[root].right : root + 1;
            const auto &branch = nodes[subtree];
            splitAxes[side + 1] = branch.axis;
            for (int j = 0; j < (branch.length ? 1 : 2); ++j) {
                int k = 2 * side + j;
                int child = branch.length ? subtree : j ? branch.right : subtree + 1;
                const auto &desc = nodes[child];
                row.active |= 1 << k;
                for (int direction = 0; direction < 3; ++direction) {
                    row.lo[direction][k] = component(desc.bounds.lo, direction);
                    row.hi[direction][k] = component(desc.bounds.hi, direction);
                }
                row.start[k] = desc.length ? desc.start : pack(child);
                row.count[k] = uint8_t(desc.length);
            }
        }
        // Pack far-to-near push order, indexed by the direction octant.
        for (int octant = 0; octant < 8; ++octant) {
            auto reverse = [&](int i) { return (octant >> splitAxes[i]) & 1; };
            int a = 2 * reverse(0), b = 2 - a;
            int i = a + reverse(1 + a / 2), j = b + reverse(1 + b / 2);
            row.order[octant] = uint8_t((i << 6) | ((i ^ 1) << 4) | (j << 2) | (j ^ 1));
        }
        blocks[base] = row;
        return base;
    }

    bool traceWide(V p, V dir, V inv, Contact &hit) const {
        __m128 x = _mm_set1_ps(p.x), y = _mm_set1_ps(p.y), z = _mm_set1_ps(p.z);
        __m128 ix = _mm_set1_ps(inv.x), iy = _mm_set1_ps(inv.y), iz = _mm_set1_ps(inv.z);
        int octant = (dir.x < 0 ? 1 : 0) | (dir.y < 0 ? 2 : 0) | (dir.z < 0 ? 4 : 0);
        struct Entry {
            int start, count;
            float near;
        };
        // split() bounds the tree to at most 42 midpoint levels plus
        // 31 balanced levels. The stack holds three pending siblings per
        // pair of levels, plus the active node.
        Entry stack[128];
        stack[0] = {0, 0, 0};
        int n = 1;
        while (n) {
            auto item = stack[--n];
            if (item.near > hit.distance)
                continue;
            if (item.count) {
                for (int i = item.start; i < item.start + item.count; ++i)
                    triangles[i].intersect(p, dir, hit);
                continue;
            }
            const auto &node = blocks[item.start];
            alignas(16) float near[4];
            unsigned mask = node.hits(x, y, z, ix, iy, iz, hit.distance, near);
            if (!mask)
                continue;
            unsigned order = node.order[octant];
            if ((mask & (mask - 1)) == 0) {
                int k = __builtin_ctz(mask);
                stack[n++] = {node.start[k], node.count[k], near[k]};
                continue;
            }
            for (int j = 0; j < 4; ++j, order >>= 2) {
                int k = order & 3;
                stack[n] = {node.start[k], node.count[k], near[k]};
                n += (mask >> k) & 1;
            }
        }
        return hit.index >= 0;
    }
#endif

    int split(int first, int last, int depth) {
        Bounds box, centers;
        for (int i = first; i < last; ++i) {
            auto &t = triangles[i];
            box.extend(t.a);
            box.extend(t.a + t.b);
            box.extend(t.a + t.c);
            centers.extend(t.center());
        }
        int index = int(nodes.size());
        nodes.push_back({box, first, last - first, 0, 0});
        if (last - first <= 6)
            return index;
        V span = centers.hi - centers.lo;
        int axis = span.x >= std::max(span.y, span.z) ? 0 : (span.y >= span.z ? 1 : 2);
        float pivot = component(centers.lo + span * .5f, axis);
        auto mid =
            std::partition(triangles.begin() + first, triangles.begin() + last,
                           [&](const Primitive &t) { return component(t.center(), axis) < pivot; });
        int cut = int(mid - triangles.begin());
        // Cap recursion on clustered centroids but keep the six-triangle leaf limit.
        if (cut == first || cut == last || depth >= 42)
            cut = first + (last - first) / 2;
        split(first, cut, depth + 1);
        int right = split(cut, last, depth + 1);
        nodes[index].length = 0;
        nodes[index].axis = axis;
        nodes[index].right = right;
        return index;
    }

  public:
    RayScene(const Vertex *v, const Triangle *f, int n, const Settings &s) : vertices(v), indices(f) {
        if (!s.indirect)
            return;
        triangles.reserve(n);
        V center = s.target;
        float reach = std::max(3.2f, 1.25f * s.focus * 36 / s.lens);
        for (int i = 0; i < n; ++i) {
            int m = int(v[f[i].a].material);
            if (m == Energy || m == Glow || m == Unlit)
                continue;
            V a = v[f[i].a].position, b = v[f[i].b].position, c = v[f[i].c].position;
            V d = maximum(minimum(a, minimum(b, c)) - center, center - maximum(a, maximum(b, c)));
            if (std::max({d.x, d.y, d.z}) > reach)
                continue;
            triangles.push_back({a, b - a, c - a, i});
        }
        if (!triangles.empty()) {
            nodes.reserve(triangles.size() / 2);
            split(0, int(triangles.size()), 0);
#if defined(__SSE2__) && !defined(FABLEFRAME_SCALAR)
            blocks.reserve(nodes.size() / 3);
            pack(0);
            vector<Node>().swap(nodes);
#endif
        }
    }
    bool trace(V p, V dir, Contact &hit) const {
        if (triangles.empty())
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
        if (int(a.material) == Eye)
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
    RayScene scene;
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
            int m = g.surface[i].material;
            return (m == Metal || m == Gem) && g.depth[i] < s.focus + 1.61f;
        };
#pragma omp parallel for schedule(dynamic, 8)
        for (int y = 0; y < v.h; ++y)
            for (int x = 0; x < v.w; ++x) {
                int i = y * v.w + x;
                if (!eligible(i))
                    continue;
                V ray = v.ray(x, y), eye = unit(-ray), n = face(unit(g.surface[i].normal), eye);
                V p = v.eye + ray * g.depth[i] + n * .00145f;
                V mirror = n * (2 * dot(n, eye)) - eye;
                V a = unit(cross(mirror, std::abs(mirror.z) < .98f ? V{0, 0, 1} : V{0, 1, 0})),
                  b = cross(mirror, a);
                float rough = g.surface[i].material == Metal ? .196f : .071f;
                float radius = rough * std::sqrt(phase(y, x, 4 * s.jitterX, 6 * s.jitterY));
                V offset = rotationAt(x, y, s);
                V dir = unit(mirror + (a * offset.x + b * offset.y) * radius);
                V incoming = environment(dir, s);
                Contact h{-1, 2.4f};
                if (dot(dir, n) > 0 && scene.trace(p, dir, h)) {
                    float amount = .49f * (1.f - smooth(.64f, 2.4f, h.distance));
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
                    V n = unit(g.surface[i].normal);
                    V total = glossy[i] * 4;
                    float sum = 4;
                    for (int dy : {-stride, 0, stride})
                        for (int dx : {-stride, 0, stride}) {
                            if ((dx == 0 && dy == 0) || unsigned(x + dx) >= unsigned(v.w) ||
                                unsigned(y + dy) >= unsigned(v.h))
                                continue;
                            int j = i + dx + dy * v.w;
                            if (!eligible(j) || g.surface[i].material != g.surface[j].material)
                                continue;
                            float a = dot(n, unit(g.surface[j].normal));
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
           const Vertex *vertices, const Triangle *faces, int count)
        : s(settings), key(key), sun(sun), scene(vertices, faces, count, s) {
        if (!s.indirect)
            return;
        auto &v = g.view;
        reflections(g);
        pitch = std::max(2, 3 * s.samples);
        w = (v.w + pitch - 1) / pitch;
        h = (v.h + pitch - 1) / pitch;
        cache.resize(w * h);
#pragma omp parallel for schedule(dynamic, 2)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int k = y * w + x, sx = std::min(v.w - 1, x * pitch + pitch / 2),
                    sy = std::min(v.h - 1, y * pitch + pitch / 2);
                int i = sy * v.w + sx;
                float z = g.depth[i];
                if (z > s.focus + 1.68f || z >= farPlane)
                    continue;
                V ray = v.ray(sx, sy);
                V n = face(unit(g.surface[i].normal), -ray);
                if (dot(n, n) < .94f)
                    continue;
                V p = v.eye + ray * z + n * .00078f;
                V a = unit(cross(n, std::abs(n.z) < .98f ? V{0, 0, 1} : V{0, 1, 0})), b = cross(n, a);
                V rot = rotationAt(x, y, s);
                V dirX = a * rot.x + b * rot.y, dirY = b * rot.x - a * rot.y;
                V acc;
                float blocked = 0;
                for (int j = 0; j < s.indirect; ++j) {
                    float u = (j + .5f) / s.indirect;
                    V d = disk[j % 64];
                    V dir = (dirX * d.x + dirY * d.y) * std::sqrt(u) + n * std::sqrt(1 - u);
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
