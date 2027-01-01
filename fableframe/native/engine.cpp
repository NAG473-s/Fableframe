// SPDX-License-Identifier: Apache-2.0
#include "light.hpp"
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
    for (int k = 0; k < taps; ++k) {
        V d = disk[k];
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

static void blur(vector<V> &pixels, int w, int h, int radius) {
    vector<V> tmp(pixels.size());
    for (int axis = 0; axis < 2; ++axis) {
        int count = axis ? w : h, size = axis ? h : w, step = axis ? w : 1;
        float gain = 1.f / (2 * radius + 1);
#pragma omp parallel for
        for (int i = 0; i < count; ++i) {
            int start = axis ? i : i * w;
            auto at = [&](int k) { return pixels[start + std::clamp(k, 0, size - 1) * step]; };
            V sum;
            for (int j = -radius; j <= radius; ++j)
                sum += at(j);
            for (int j = 0; j < size; ++j) {
                tmp[start + j * step] = sum * gain;
                sum += at(j + radius + 1) - at(j - radius);
            }
        }
        pixels.swap(tmp);
    }
}

static uint8_t film(float linear, float dither) {
    float x = std::max(0.f, linear);
    float y = (x * (2.51f * x + .03f)) / (x * (2.43f * x + .59f) + .14f);
    return uint8_t(std::clamp(std::sqrt(y) * 252.f + 3.f + dither, 0.f, 255.f));
}

static void develop(const vector<V> &hdr, const Buffer &g, const Settings &s, uint8_t *rgb) {
    int ss = s.samples, w = s.width, h = s.height;
    vector<float> radius(hdr.size());
    float aperture = .0005f * s.lens * g.view.focal / s.fstop;
#pragma omp parallel for
    for (int i = 0; i < int(radius.size()); ++i)
        radius[i] = std::min(g.view.h * .023f, aperture * std::abs(1 / g.depth[i] - 1 / s.focus));
    // A small prefilter suppresses high-frequency shimmer in distant bokeh.
    vector<V> src = hdr;
    if (s.quality) {
        vector<V> soft = hdr;
        blur(soft, g.view.w, g.view.h, std::max(1, g.view.h / 460));
#pragma omp parallel for
        for (int i = 0; i < int(radius.size()); ++i)
            src[i] = mix(hdr[i], soft[i], smooth(2.f, 6.f, radius[i]));
    }
    vector<V> image(w * h), bright(w * h);
#pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            V pixel;
            for (int dy = 0; dy < ss; ++dy)
                for (int dx = 0; dx < ss; ++dx)
                    pixel += defocus(src, radius, x * ss + dx, y * ss + dy, g, s.quality ? 32 : 12);
            pixel = pixel * (s.exposure / (ss * ss));
            image[y * w + x] = pixel;
            bright[y * w + x] = pixel * sat((luma(pixel) - .7f) * .85f);
        }
    if (s.bloom > 0) {
        blur(bright, w, h, std::max(1, h / 100));
        blur(bright, w, h, std::max(1, h / 65));
        blur(bright, w, h, std::max(1, h / 55));
    }
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int i = y * w + x;
            float vignette = 1 - .26f * (sq(x * 2.f / w - 1) + sq(y * 2.f / h - 1));
            V c = (image[i] + bright[i] * s.bloom) * vignette;
            float grain = random01(i) - .5f;
            rgb[3 * i] = film(c.x, grain);
            rgb[3 * i + 1] = film(c.y, grain);
            rgb[3 * i + 2] = film(c.z, grain);
        }
}

extern "C" int render_frame(const Settings *settings, const Vertex *vertices, int nv,
                            const Triangle *indices, int nt, uint8_t *rgb) {
    try {
        const Settings &s = *settings;
        int w = s.width * s.samples, h = s.height * s.samples;
        float focal = std::max(w, h) * s.lens / 36;
        Buffer camera(View(s.eye, s.target, w, h, focal, s.roll), false);
        int size = s.quality ? 1440 : 896;
        float span = std::max(2.5f, 1.6f * s.focus * 36 / s.lens);
        Shadow key(s.target, s.key, size, span), sun(s.target, s.sun, size, span);
#pragma omp parallel sections
        {
#pragma omp section
            camera.draw<false>(vertices, nv, indices, nt);
#pragma omp section
            key.draw<true>(vertices, nv, indices, nt);
#pragma omp section
            sun.draw<true>(vertices, nv, indices, nt);
        }
        Lighting light{s, key, sun, camera};
        vector<V> hdr(w * h);
#pragma omp parallel for schedule(dynamic, 8)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                hdr[y * w + x] = light.shade(x, y);
        develop(hdr, camera, s, rgb);
        return 0;
    } catch (const std::exception &) {
        return 1;
    }
}
