// SPDX-License-Identifier: Apache-2.0
#include "optics.hpp"
#include <cstring>
#include <exception>

// Gather samples over a lens disk. Focused geometry occludes the far field.
static V defocus(const vector<V> &image, const vector<float> &radius, int x, int y, const Buffer &g,
                 int taps) {
    int w = g.view.w, h = g.view.h, i = y * w + x;
    float r = radius[i];
    if (r < .55f)
        return image[i];
    float sum = 1;
    V acc = image[i];
    float step = r / std::sqrt(float(taps));
    const auto &pattern = patterns[phaseIndex(x, y, g.view.shiftX * 8, g.view.shiftY * 4)];
    for (int k = 0; k < taps; ++k) {
        V d = pattern[k];
        float off = d.z * step;
        int sx = std::clamp(int(x + d.x * off + .5f), 0, w - 1);
        int sy = std::clamp(int(y + d.y * off + .5f), 0, h - 1);
        int j = sy * w + sx;
        float weight = g.depth[j] < g.depth[i] ? sat(radius[j] - off + 1) : 1;
        acc += image[j] * weight;
        sum += weight;
    }
    return mix(image[i], acc / sum, smooth(.55f, 1.3f, r));
}

static void blur(vector<V> &pixels, int w, int h, int radius, vector<V> &tmp) {
    tmp.resize(pixels.size());
    const float gain = 1.f / (2 * radius + 1);
#pragma omp parallel for
    for (int y = 0; y < h; ++y) {
        const V *row = pixels.data() + y * w;
        V sum;
        for (int x = -radius; x <= radius; ++x)
            sum += row[std::clamp(x, 0, w - 1)];
        for (int x = 0; x < w; ++x) {
            tmp[y * w + x] = sum * gain;
            sum += row[std::min(w - 1, x + radius + 1)] - row[std::max(0, x - radius)];
        }
    }
    // Process a strip of neighboring columns in lockstep. Each scanline
    // remains contiguous in memory and each sum keeps the original order.
    constexpr int width = 128;
#pragma omp parallel for
    for (int x = 0; x < w; x += width) {
        alignas(64) V sums[width];
        int n = std::min(width, w - x);
        for (int j = -radius; j <= radius; ++j) {
            const V *row = tmp.data() + std::clamp(j, 0, h - 1) * w + x;
            for (int i = 0; i < n; ++i)
                sums[i] += row[i];
        }
        for (int y = 0; y < h; ++y) {
            V *dest = pixels.data() + y * w + x;
            const V *upper = tmp.data() + std::min(h - 1, y + radius + 1) * w + x;
            const V *lower = tmp.data() + std::max(0, y - radius) * w + x;
            for (int i = 0; i < n; ++i) {
                dest[i] = sums[i] * gain;
                sums[i] += upper[i] - lower[i];
            }
        }
    }
}

static void develop(const vector<V> &hdr, const Buffer &g, const Settings &s, uint8_t *rgb) {
    int ss = s.samples, w = s.width, h = s.height;
    vector<float> radius(hdr.size());
    float aperture = .0005f * s.lens * g.view.focal / s.fstop;
#pragma omp parallel for
    for (int i = 0; i < int(radius.size()); ++i)
        radius[i] = std::min(g.view.h * .023f, aperture * std::abs(1 / g.depth[i] - 1 / s.focus));
    // A small prefilter suppresses high-frequency shimmer in distant bokeh.
    vector<V> scratch;
    vector<V> soft;
    if (s.quality) {
        soft = hdr;
        blur(soft, g.view.w, g.view.h, std::max(1, g.view.h / 515), scratch);
#pragma omp parallel for
        for (int i = 0; i < int(radius.size()); ++i)
            soft[i] = mix(hdr[i], soft[i], smooth(2.f, 6.f, radius[i]));
    }
    const auto &src = s.quality ? soft : hdr;
    auto energy = focusEmission(g, s, aperture);
    vector<V> image(w * h), bright(w * h);
#pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            V pixel;
            for (int dy = 0; dy < ss; ++dy)
                for (int dx = 0; dx < ss; ++dx) {
                    int u = x * ss + dx, v = y * ss + dy;
                    pixel += defocus(src, radius, u, v, g, s.quality ? 48 : 12);
                    if (!energy.empty())
                        pixel += energy[v * g.view.w + u];
                }
            pixel = pixel * (s.exposure / (ss * ss));
            image[y * w + x] = pixel;
            bright[y * w + x] = pixel * sat((luma(pixel) - .7f) * .85f);
        }
    if (s.bloom > 0) {
        blur(bright, w, h, std::max(1, h / 100), scratch);
        blur(bright, w, h, std::max(1, h / 65), scratch);
        blur(bright, w, h, std::max(1, h / 55), scratch);
    }
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            float vignette = 1 - s.vignette * (sq(x * 2.f / w - 1) + sq(y * 2.f / h - 1));
            image[i] = (image[i] + bright[i] * s.bloom) * std::max(0.f, vignette);
        }
    if (s.linear)
        std::memcpy(rgb, image.data(), image.size() * sizeof(V));
    else
        finish_frame(image.data(), rgb, w * h);
}

extern "C" void develop_film(const V *pixels, uint8_t *result, int count) {
    finish_frame(pixels, result, count);
}

extern "C" int render_frame(const Settings *settings, const Vertex *vertices, int nv,
                            const Triangle *indices, int nt, uint8_t *rgb) {
    try {
        const Settings &s = *settings;
        if (s.indirect < 0 || s.indirect > maxIndirect)
            return 1;
        int w = s.width * s.samples, h = s.height * s.samples;
        float focal = std::max(w, h) * s.lens / 36;
        Buffer camera(View(s.eye, s.target, w, h, focal, s.roll), false);
        camera.view.shiftX = s.jitterX * s.samples;
        camera.view.shiftY = s.jitterY * s.samples;
        int size = s.quality ? std::clamp(std::max(w, h) * 5 / 4, 1792, 3072) : 896;
        float span = std::max(1.65f, 1.34f * s.focus * 36 / s.lens);
        Shadow key(s.target, s.key, size, span, s.keyRadius),
            sun(s.target, s.sun, size, span, s.sunRadius);
#pragma omp parallel sections
        {
#pragma omp section
            camera.draw<false>(vertices, nv, indices, nt);
#pragma omp section
            key.draw<true>(vertices, nv, indices, nt);
#pragma omp section
            sun.draw<true>(vertices, nv, indices, nt);
        }
        // Reflection filtering, diffuse probes and shading all need the
        // same unit normal. Normalize once after opaque depth testing.
        camera.filter.resize(w * h);
#pragma omp parallel for
        for (int i = 0; i < w * h; ++i) {
            auto &surface = camera.surface[i];
            surface.normal = unit(surface.normal);
            int m = surface.material;
            bool glossy = (m == Metal || m == Gem) && camera.depth[i] < s.focus + 1.61f;
            camera.filter[i] = m == Skin || glossy || m == Water ? m : 0;
        }
        Bounce gi(s, key, sun, camera, vertices, indices, nt);
        Lighting light{s, key, sun, camera, gi};
        vector<V> hdr(w * h), gloss(w * h);
#pragma omp parallel for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                hdr[y * w + x] = light.shade(x, y, gloss[y * w + x]);
        scatterSkin(hdr, camera, s);
        atmosphere(hdr, camera, sun, s);
#pragma omp parallel for
        for (int i = 0; i < w * h; ++i)
            hdr[i] += gloss[i];
        develop(hdr, camera, s, rgb);
        return 0;
    } catch (const std::exception &) {
        return 1;
    }
}
