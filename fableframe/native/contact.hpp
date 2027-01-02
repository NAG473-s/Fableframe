// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// The ray tracer uses a reduced scene for indirect light. Production checks
// need the full shapes, including small decorations and back-facing triangles.
namespace contact {
using Point = std::array<double, 3>;
inline Point operator-(Point a, Point b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline Point lerp(Point a, Point b, double t) {
    return {a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])};
}
inline double dot(Point a, Point b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Point cross(Point a, Point b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

struct Box {
    Point low, high;
    explicit Box(Point p) : low(p), high(p) {}
    void add(Point p) {
        for (int k = 0; k < 3; ++k) {
            low[k] = std::min(low[k], p[k]);
            high[k] = std::max(high[k], p[k]);
        }
    }
    bool meets(const Box &box) const {
        for (int k = 0; k < 3; ++k)
            if (high[k] < box.low[k] || low[k] > box.high[k])
                return false;
        return true;
    }
};

struct Mesh {
    const double *xyz;
    const int32_t *faces;
    int count;
    Point vertex(int i) const {
        const double *p = xyz + 3ULL * faces[i];
        return {p[0], p[1], p[2]};
    }
    Box bounds(int first, int last) const {
        Box box(vertex(first));
        for (int i = first + 1; i < last; i++)
            box.add(vertex(i));
        return box;
    }
};

struct Face {
    Point p[3];
    Point normal;
    Face(const Mesh &mesh, int start)
        : p{mesh.vertex(start), mesh.vertex(start + 1), mesh.vertex(start + 2)},
          normal(cross(p[1] - p[0], p[2] - p[0])) {}

    // Clip an edge to the triangle's plane. An edge already on the plane
    // starts with its full interval, so two coplanar faces work as well.
    bool clips(Point a, Point b, Point &hit) const {
        constexpr double eps = 32 * std::numeric_limits<double>::epsilon();
        auto distance = [](Point v, Point n) {
            double d = dot(v, n);
            return std::abs(d) <= eps * std::sqrt(dot(v, v) * dot(n, n)) ? 0. : d;
        };
        double u = distance(a - p[0], normal), v = distance(b - p[0], normal);
        if ((u > 0 && v > 0) || (u < 0 && v < 0))
            return false;
        double lo = 0., hi = 1.;
        if (u != v)
            lo = hi = u / (u - v);
        for (int i = 0; i < 3; ++i) {
            Point axis = cross(normal, p[(i + 1) % 3] - p[i]);
            double da = distance(a - p[i], axis), db = distance(b - p[i], axis);
            if (da < 0 && db < 0)
                return false;
            if (da < 0)
                lo = std::max(lo, da / (da - db));
            if (db < 0)
                hi = std::min(hi, da / (da - db));
            if (lo > hi + eps)
                return false;
        }
        hit = lerp(a, b, (lo + hi) * .5);
        return true;
    }
    bool meets(const Face &b, Point &hit) const {
        if (normal == Point{} || b.normal == Point{})
            return false;
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3;
            if (b.clips(p[i], p[j], hit) || clips(b.p[i], b.p[j], hit))
                return true;
        }
        return false;
    }
};

// Split only faces near the other mesh. This keeps the common case of two
// large meshes grazing at the edges cheap, even on a deforming character.
struct Entry {
    Box box;
    int index;
};
struct Tree {
    struct Node {
        Box box;
        int first, last;
        int left = -1, right = -1;
    };
    Mesh mesh;
    std::vector<Entry> entries;
    std::vector<Node> nodes;
    Tree(Mesh m, const Box &clip) : mesh(m) {
        for (int i = 0; i < m.count * 3; i += 3) {
            Box box = m.bounds(i, i + 3);
            if (box.meets(clip))
                entries.push_back({box, i});
        }
        if (!entries.empty())
            split(0, int(entries.size()));
    }
    int split(int first, int last) {
        int position = int(nodes.size());
        Box box = entries[first].box;
        for (int i = first + 1; i < last; i++) {
            box.add(entries[i].box.low);
            box.add(entries[i].box.high);
        }
        nodes.push_back({box, first, last});
        if (last - first > 8) {
            Point span = box.high - box.low;
            int k = int(std::max_element(span.begin(), span.end()) - span.begin());
            int mid = first + (last - first) / 2;
            auto cut = [k](const Entry &a, const Entry &b) {
                return a.box.low[k] + a.box.high[k] < b.box.low[k] + b.box.high[k];
            };
            std::nth_element(entries.begin() + first, entries.begin() + mid, entries.begin() + last,
                             cut);
            int l = split(first, mid);
            int r = split(mid, last);
            nodes[position].left = l;
            nodes[position].right = r;
        }
        return position;
    }
    bool meets(const Tree &other, Point &hit, int i = 0, int j = 0) const {
        const Node &a = nodes[i];
        const Node &b = other.nodes[j];
        if (!a.box.meets(b.box))
            return false;
        if (a.left >= 0 && a.last - a.first >= b.last - b.first)
            return meets(other, hit, a.left, j) || meets(other, hit, a.right, j);
        if (b.left >= 0)
            return meets(other, hit, i, b.left) || meets(other, hit, i, b.right);
        for (int u = a.first; u < a.last; u++)
            for (int v = b.first; v < b.last; v++) {
                const auto &x = entries[u];
                const auto &y = other.entries[v];
                if (x.box.meets(y.box) && Face(mesh, x.index).meets(Face(other.mesh, y.index), hit))
                    return true;
            }
        return false;
    }
};

inline bool intersects(Mesh a, Mesh b, Point &hit) {
    if (!a.count || !b.count)
        return false;
    auto first = a.bounds(0, 3 * a.count), second = b.bounds(0, 3 * b.count);
    if (!first.meets(second))
        return false;
    Tree l(a, second);
    if (l.nodes.empty())
        return false;
    Tree r(b, l.nodes.front().box);
    return !r.nodes.empty() && l.meets(r, hit);
}

// Bind many short rays on the complete mesh. Clip before building the tree,
// e.g. only keep the strip of the forehead covered by a row of brow roots.
struct Ray {
    Point origin, axis;
    int k, i, j;
    double slopeX, slopeY, limit;
    int best = -1;
    Point weights{};

    Ray(const double *p, const double *v, double reach)
        : origin{p[0], p[1], p[2]}, axis{v[0], v[1], v[2]}, k(0), limit(reach) {
        for (int d = 1; d < 3; d++)
            if (std::abs(axis[d]) > std::abs(axis[k]))
                k = d;
        i = (k + 1) % 3;
        j = (k + 2) % 3;
        // Preserve the original ratios at exact edges. Normalizing first
        // changes 3/4 to .6/.8 and can move a ray just outside a vertex.
        slopeX = axis[i] / axis[k];
        slopeY = axis[j] / axis[k];
        double main = std::copysign(1 / std::sqrt(1 + slopeX * slopeX + slopeY * slopeY), axis[k]);
        axis[k] = main;
        axis[i] = main * slopeX;
        axis[j] = main * slopeY;
    }
    bool meets(const Box &box) const {
        double enter = 0, leave = limit;
        for (int d = 0; d < 3; d++) {
            if (axis[d] == 0) {
                if (origin[d] < box.low[d] || origin[d] > box.high[d])
                    return false;
                continue;
            }
            double a = (box.low[d] - origin[d]) / axis[d];
            double b = (box.high[d] - origin[d]) / axis[d];
            if (a > b)
                std::swap(a, b);
            enter = std::max(enter, a);
            leave = std::min(leave, b);
        }
        // Keep shared vertices and grazing rays for the exact face test.
        return enter <= leave || (leave >= 0 && enter <= leave * (1 + 1e-14));
    }
    void test(const Mesh &mesh, int face) {
        // Shear around the dominant component, as in SurfacePin.cast. Each
        // shared edge is evaluated with identical operands from either face.
        Point x, y, t;
        for (int d = 0; d < 3; ++d) {
            Point p = mesh.vertex(face + d) - origin;
            x[d] = p[i] - p[k] * slopeX;
            y[d] = p[j] - p[k] * slopeY;
            t[d] = p[k] / axis[k];
        }
        Point w = cross(x, y);
        if (std::min({w[0], w[1], w[2]}) < 0 && std::max({w[0], w[1], w[2]}) > 0)
            return;
        double area = w[0] + w[1] + w[2];
        if (!area)
            return;
        for (double &a : w)
            a /= area;
        double depth = dot(w, t);
        if (depth >= 0 && depth <= limit && (depth < limit || best < 0 || face < best)) {
            limit = depth;
            best = face;
            weights = w;
        }
    }
    void visit(const Tree &tree, int index = 0) {
        const auto &node = tree.nodes[index];
        if (!meets(node.box))
            return;
        if (node.left >= 0) {
            visit(tree, node.left);
            visit(tree, node.right);
        } else {
            for (int e = node.first; e < node.last; ++e)
                test(tree.mesh, tree.entries[e].index);
        }
    }
};

inline void cast(Mesh mesh, const double *starts, const double *axes, double reach, int rays,
                 int32_t *indices, double *weights) {
    if (!rays || !mesh.count)
        return;
    Box clip({starts[0], starts[1], starts[2]});
    for (int n = 0; n < rays; ++n) {
        Ray ray(starts + n * 3ULL, axes + n * 3ULL, reach);
        clip.add(ray.origin);
        Point end = ray.origin;
        for (int d = 0; d < 3; ++d)
            if (ray.axis[d] != 0)
                end[d] += ray.axis[d] * (reach * (1 + 1e-14));
        clip.add(end);
    }
    Tree tree(mesh, clip);
    if (tree.nodes.empty())
        return;
    for (int n = 0; n < rays; ++n) {
        Ray ray(starts + n * 3ULL, axes + n * 3ULL, reach);
        ray.visit(tree);
        if (ray.best >= 0) {
            indices[n] = ray.best / 3;
            std::copy(ray.weights.begin(), ray.weights.end(), weights + n * 3ULL);
        }
    }
}
} // namespace contact
