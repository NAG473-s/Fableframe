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
