// SPDX-License-Identifier: Apache-2.0
#include "contact.hpp"
#include "drape.hpp"
#include "optics.hpp"
#include <cstring>
#include <exception>
#include <type_traits>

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

static void develop(vector<V> hdr, vector<V> scratch, const Buffer &g, const Settings &s, uint8_t *rgb,
                    bool add) {
    int ss = s.samples, w = s.width, h = s.height;
    vector<float> radius(hdr.size());
    float aperture = .0005f * s.lens * g.view.focal / s.fstop;
#pragma omp parallel for
    for (int i = 0; i < int(radius.size()); ++i)
        radius[i] = std::min(g.view.h * .023f, aperture * std::abs(1 / g.depth[i] - 1 / s.focus));
    // A small prefilter suppresses high-frequency shimmer in distant bokeh.
    vector<V> image, bright;
    if (s.quality) {
        image = hdr;
        blur(image, g.view.w, g.view.h, std::max(1, g.view.h / 515), scratch);
#pragma omp parallel for
        for (int i = 0; i < int(radius.size()); ++i)
            hdr[i] = mix(hdr[i], image[i], smooth(2.f, 6.f, radius[i]));
    }
    // The prefilter output and its scratch buffer have both expired.
    // Recycle them for the downsampled image and bloom threshold.
    image.resize(w * h);
    bright.swap(scratch);
    bright.resize(w * h);
    auto energy = focusEmission(g, s, aperture);
#pragma omp parallel for schedule(dynamic, 8)
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            V pixel;
            for (int dy = 0; dy < ss; ++dy)
                for (int dx = 0; dx < ss; ++dx) {
                    int u = x * ss + dx, v = y * ss + dy;
                    pixel += defocus(hdr, radius, u, v, g, s.quality ? 48 : 12);
                    if (!energy.empty())
                        pixel += energy[v * g.view.w + u];
                }
            pixel = pixel * (s.exposure / (ss * ss));
            image[y * w + x] = pixel;
            bright[y * w + x] = pixel * sat((luma(pixel) - .7f) * .85f);
        }
    if (s.bloom > 0) {
        scratch.swap(hdr);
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
    if (add) {
        auto *sum = reinterpret_cast<float *>(rgb);
#pragma omp parallel for
        for (int i = 0; i < w * h; ++i) {
            sum[3 * i] += image[i].x;
            sum[3 * i + 1] += image[i].y;
            sum[3 * i + 2] += image[i].z;
        }
    } else if (s.linear)
        std::memcpy(rgb, image.data(), image.size() * sizeof(V));
    else
        finish_frame(image.data(), rgb, w * h);
}

extern "C" void develop_film(const V *pixels, uint8_t *result, int count) {
    finish_frame(pixels, result, count);
}

// A closed shutter has one pose and many sampling locations. Shadow maps
// and ray geometry depend on that pose, never on a camera pixel offset.
static int render_samples(Settings s, const Vertex *vertices, int nv, const Triangle *indices, int nt,
                          uint8_t *rgb, const float *offsets, int samples) {
    if (s.lampCount < 0 || s.lampCount > maxLamps)
        return 1;
    if (s.indirect < 0 || s.indirect > maxIndirect || samples < 1 || samples > 256 ||
        (samples > 1 && (!offsets || !s.linear)))
        return 1;
    int w = s.width * s.samples, h = s.height * s.samples;
    float focal = std::max(w, h) * s.lens / 36;
    int size = s.quality ? std::clamp(std::max(w, h) * 5 / 4, 1792, 3072) : 896;
    float span = std::max(1.65f, 1.34f * s.focus * 36 / s.lens);
    Shadow key(s.target, s.key, size, span, s.keyRadius), sun(s.target, s.sun, size, span, s.sunRadius);
    std::unique_ptr<RayScene> rays;
    for (int sample = 0; sample < samples; ++sample) {
        if (offsets) {
            s.jitterX = offsets[2 * sample];
            s.jitterY = offsets[2 * sample + 1];
        }
        Buffer camera(View(s.eye, s.target, w, h, focal, s.roll), false);
        camera.view.shiftX = s.jitterX * s.samples;
        camera.view.shiftY = s.jitterY * s.samples;
        if (sample == 0) {
            // An exception must be caught on the thread that raised it.
            std::exception_ptr errors[4];
            auto attempt = [&](int pass, auto fn) {
                try {
                    fn();
                } catch (...) {
                    errors[pass] = std::current_exception();
                }
            };
#pragma omp parallel sections
            {
#pragma omp section
                attempt(0, [&] { camera.draw<false>(vertices, nv, indices, nt); });
#pragma omp section
                attempt(1, [&] { key.draw<true>(vertices, nv, indices, nt); });
#pragma omp section
                attempt(2, [&] { sun.draw<true>(vertices, nv, indices, nt); });
#pragma omp section
                attempt(3, [&] { rays = std::make_unique<RayScene>(vertices, indices, nt, s); });
            }
            for (auto &error : errors)
                if (error)
                    std::rethrow_exception(error);
        } else {
            camera.draw<false>(vertices, nv, indices, nt);
        }
        // Reflection filtering, diffuse probes and shading all need the
        // same unit normal. Normalize once after opaque depth testing.
        camera.filter.resize(w * h);
#pragma omp parallel for
        for (int i = 0; i < w * h; ++i) {
            auto &surface = camera.surface[i];
            surface.normal = unit(surface.normal);
            int m = surface.material == Complexion ? Skin : surface.material;
            bool glossy = (m == Metal || m == Gem) && camera.depth[i] < s.focus + 1.61f;
            camera.filter[i] = m == Skin || glossy || m == Water ? m : 0;
        }
        vector<V> hdr, gloss;
        {
            Bounce gi(s, key, sun, camera, *rays);
            Lighting light{s, key, sun, camera, gi, *rays};
            hdr.resize(w * h);
            gloss.resize(w * h);
            // Dispatch once per view so shots without lamps keep a compact shader.
            auto shade = [&](auto local) {
#pragma omp parallel for schedule(dynamic, 8)
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                        hdr[y * w + x] = light.shade<decltype(local)::value>(x, y, gloss[y * w + x]);
            };
            if (s.lampCount)
                shade(std::true_type{});
            else
                shade(std::false_type{});
        }
        // Diffusion, haze and optics read depth and material flags only.
        vector<Surface>().swap(camera.surface);
        scatterSkin(hdr, camera, s);
        atmosphere(hdr, camera, sun, s);
#pragma omp parallel for
        for (int i = 0; i < w * h; ++i)
            hdr[i] += gloss[i];
        develop(std::move(hdr), std::move(gloss), camera, s, rgb, sample != 0);
    }
    return 0;
}

extern "C" int render_frame(const Settings *settings, const Vertex *vertices, int nv,
                            const Triangle *indices, int nt, uint8_t *rgb) {
    try {
        return render_samples(*settings, vertices, nv, indices, nt, rgb, nullptr, 1);
    } catch (const std::exception &) {
        return 1;
    }
}

extern "C" int render_hold(const Settings *settings, const Vertex *vertices, int nv,
                           const Triangle *indices, int nt, uint8_t *rgb, const float *offsets,
                           int samples) {
    try {
        return render_samples(*settings, vertices, nv, indices, nt, rgb, offsets, samples);
    } catch (const std::exception &) {
        return 1;
    }
}

extern "C" int surface_contact(const double *a, const int32_t *fa, int na, const double *b,
                               const int32_t *fb, int nb, double *out) {
    try {
        contact::Point hit;
        if (!contact::intersects({a, fa, na}, {b, fb, nb}, hit))
            return 0;
        std::copy(hit.begin(), hit.end(), out);
        return 1;
    } catch (const std::exception &) {
        return -1;
    }
}

extern "C" int surface_pins(const double *vertices, const int32_t *faces, int count,
                            const double *starts, const double *axes, double reach, int rays,
                            int32_t *indices, double *weights) {
    try {
        contact::cast({vertices, faces, count}, starts, axes, reach, rays, indices, weights);
        return 0;
    } catch (const std::exception &) {
        return -1;
    }
}

extern "C" int ribbon_motion(const double *keys, int count, int links, double step, double interval,
                             double drag, double bend, int iterations, double *out) {
    try {
        drape::solve(keys, count, links, step, interval, drag, bend, iterations, out);
        return 0;
    } catch (const std::exception &) {
        return -1;
    }
}

extern "C" int ribbon_contact(const double *keys, int count, int links, double step,
                              double interval, double drag, double bend, int iterations,
                              double *out, const double *spheres, int bodies) {
    try {
        drape::solve(keys, count, links, step, interval, drag, bend, iterations, out,
                     spheres, bodies);
        return 0;
    } catch (const std::exception &) {
        return -1;
    }
}
