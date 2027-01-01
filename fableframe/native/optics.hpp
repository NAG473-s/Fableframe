// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "light.hpp"

// Separable approximation to a three-channel diffusion profile. Keep the
// reflection buffer sharp. Samples across a silhouette have zero weight.
static void scatterSkin(vector<V> &image, const Buffer &g, const Settings &s) {
    if (s.scatter <= 0)
        return;
    int w = g.view.w, h = g.view.h;
    vector<V> horizontal(image.size());
    const float distances[] = {.13f, .285f, .49f, .756f, 1.08f, 1.51f, 2.1f, 2.79f};
    const V weights[] = {{.116f, .116f, .121f},  {.104f, .089f, .072f},   {.079f, .062f, .033f},
                         {.054f, .039f, .014f},  {.038f, .017f, .005f},   {.022f, .005f, .0015f},
                         {.012f, .002f, .0008f}, {.005f, .0008f, .00042f}};
    for (int pass = 0; pass < 2; ++pass) {
        const auto &src = pass ? horizontal : image;
        auto &dest = pass ? image : horizontal;
        int stride = pass ? w : 1;
#pragma omp parallel for schedule(dynamic, 16)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int i = y * w + x;
                if (g.surface[i].material != Skin)
                    continue;
                float z = g.depth[i];
                float radius = std::min(s.scatter * g.view.focal / z, .031f * h);
                V total = src[i] * V{.14f, .34f, .51f};
                V sum{.14f, .34f, .51f};
                int coord = pass ? y : x, end = pass ? h : w;
                for (int k = 0; k < 8; ++k) {
                    int off = int(.5f + distances[k] * radius);
                    for (int sign : {-1, 1}) {
                        if (unsigned(coord + sign * off) >= unsigned(end))
                            continue;
                        int j = i + stride * sign * off;
                        if (g.surface[j].material != Skin)
                            continue;
                        float falloff =
                            sat(1.f - std::abs(g.depth[j] - z) / (s.scatter * (1.73f + distances[k])));
                        V wt = weights[k] * falloff;
                        total += src[j] * wt;
                        sum += wt;
                    }
                }
                dest[i] = {total.x / sum.x, total.y / sum.y, total.z / sum.z};
            }
    }
}

static void atmosphere(vector<V> &image, const Buffer &g, const Shadow &sun, const Settings &s) {
    if (s.mist <= 0)
        return;
    auto &view = g.view;
#pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < view.h; ++y)
        for (int x = 0; x < view.w; ++x) {
            int i = y * view.w + x;
            V ray = view.ray(x, y);
            float start = std::max(.01f, s.focus - .79f);
            float end = std::min(g.depth[i], s.focus + 4.25f);
            if (end <= start)
                continue;
            float direct = sat(dot(unit(ray), s.sun));
            float phase = .158f + .91f * pow5(direct) + 1.2f * sq(pow5(direct));
            int samples = s.quality ? 16 : 6;
            float step = (end - start) / samples;
            float light = 0;
            V a = sun.view.project(sun.view.toCamera(view.eye + ray * start), true);
            V b = sun.view.project(sun.view.toCamera(view.eye + ray * end), true);
            V delta = (b - a) / samples;
            V q = a + delta * random01(i);
            for (int k = 0; k < samples; ++k) {
                light += sun.sample(int(q.x + .5f), int(q.y + .5f)) >= q.z;
                q += delta;
            }
            image[i] += s.sunColor * (s.mist * phase * light * step);
        }
}

inline uint8_t film(float linear, float dither) {
    float x = std::max(0.f, linear);
    float y = (x * (2.34f * x + .034f)) / (x * (2.27f * x + .615f) + .164f);
    return uint8_t(std::clamp(std::sqrt(y) * 251.f + 3.1f + dither, 0.f, 255.f));
}

static void finish_frame(const V *image, uint8_t *rgb, int count) {
#pragma omp parallel for
    for (int i = 0; i < count; ++i) {
        V c = image[i];
        // Ease intense warm highlights toward white on the shoulder of the curve.
        float y = luma(c);
        c = mix(c, white * y, .248f * smooth(1.02f, 3.54f, y));
        float grain = random01(i) - .5f;
        rgb[3 * i] = film(c.x, grain);
        rgb[3 * i + 1] = film(c.y, grain);
        rgb[3 * i + 2] = film(c.z, grain);
    }
}

// Scatter visible light into lens disks. A small spark in front of a distant
// tree must stay sharp. A nearer spark over the subject should form bokeh.
// Quantize the disk radius to eighths of a pixel and precompute the scanlines.
// Adding each span by its two endpoints keeps the work linear in the diameter.
static vector<V> focusEmission(const Buffer &g, const Settings &s, float aperture) {
    if (g.emission.empty())
        return {};
    int w = g.view.w, h = g.view.h;
    constexpr int resolution = 8;
    int limit = int(std::min(72.f, h * .023f) * resolution);
    struct Row {
        int dy, halfWidth;
        float core, edge;
    };
    vector<vector<Row>> filters(limit + 1);
    for (int k = 1; k <= limit; ++k) {
        float r = float(k) / resolution;
        float area = 0;
        auto &rows = filters[k];
        for (int dy = -int(r + .5f); dy <= int(r + .5f); ++dy) {
            float extent = std::sqrt(std::max(0.f, r * r - float(dy * dy)));
            float cover = sat(r + .5f - std::abs(dy));
            int half = int(std::max(0.f, extent - .5f));
            float core = cover * sat(extent * 2);
            float edge = cover * sat(extent - half - .5f);
            if (core == 0)
                continue;
            rows.push_back({dy, half, core, edge});
            area += (2 * half + 1) * core + 2 * edge;
        }
        for (Row &row : rows) {
            row.core /= area;
            row.edge /= area;
        }
    }

    vector<V> field(w * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            V c = g.emission[i];
            float total = luma(c);
            if (total <= 0)
                continue;
            float diopters = g.energyFocus[i] / total;
            float r = aperture * std::abs(diopters - 1.f / s.focus);
            int k = int(std::min(float(limit), r * resolution + .5f));
            if (k <= resolution / 2) {
                field[i] += c;
                if (x + 1 < w)
                    field[i + 1] -= c;
                continue;
            }
            for (auto line : filters[k]) {
                int row = y + line.dy;
                if (unsigned(row) >= unsigned(h))
                    continue;
                V *out = field.data() + row * w;
                int a = x - line.halfWidth, b = x + line.halfWidth + 1;
                if (a > 0) {
                    out[a - 1] += c * line.edge;
                    out[a] += c * (line.core - line.edge);
                } else
                    out[0] += c * line.core;
                if (b < w)
                    out[b] -= c * (line.core - line.edge);
                if (b + 1 < w)
                    out[b + 1] -= c * line.edge;
            }
        }
#pragma omp parallel for
    for (int y = 0; y < h; ++y) {
        V sum;
        for (int x = 0; x < w; ++x) {
            sum += field[y * w + x];
            field[y * w + x] = maximum(sum, {});
        }
    }
    return field;
}
