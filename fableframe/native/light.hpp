// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "raster.hpp"

inline V sky(V d, const Settings &s) {
    float sun = sat(dot(d, s.sun));
    return mix(s.haze, s.sky, smooth(-.18f, .48f, d.z)) +
           s.sunColor * (.24f * std::pow(sun, 16.f) + 3.f * std::pow(sun, 512.f));
}

// Parametric iris in local gaze coordinates. The glints stay on the cornea.
inline V eye(float x, float y, V iris, float light) {
    float r = std::sqrt(x * x + y * y), a = std::atan2(y, x);
    float fibers = .5f + .25f * std::sin(47 * a + 7 * r) + .25f * std::sin(93 * a - 9 * r);
    V c = iris * (.45f + .56f * fibers) * (.38f + 1.6f * sat(.35f - y));
    c += V{.8f, .34f, .07f} * (sat(1 - std::abs(r - .67f) * 6.f) * .36f * fibers);
    c = mix(c, {.012f, .008f, .026f}, smooth(.79f, .99f, r));
    c = mix({.005f, .004f, .016f}, c, smooth(.53f, .62f, r));
    c = mix(c, {1.f, .94f, .87f}, smooth(.975f, 1.025f, r)) * light;
    c += V{.11f, .19f, .32f} * (smooth(.0f, .65f, y) * sat(1 - r));
    c += white * (2.f * smooth(.031f, .02f, sq(x + .28f) + sq(y - .38f)) +
                  1.4f * smooth(.008f, .005f, sq(x - .08f) + sq(y - .53f)));
    return c;
}

inline float noise(float x, float y) {
    int a = std::floor(x), b = std::floor(y);
    auto hash = [](int i, int j) { return random01(147163u * i + 257981u * j); };
    float u = smooth(0, 1, x - a), v = smooth(0, 1, y - b);
    float lo = hash(a, b) * (1 - u) + hash(a + 1, b) * u;
    return lo * (1 - v) + v * (hash(a, b + 1) * (1 - u) + hash(a + 1, b + 1) * u);
}

struct Lighting {
    const Settings &s;
    const Shadow &keyMap, &sunMap;
    const Buffer &camera;

    V shade(int x, int y) const {
        auto &v = camera.view;
        int i = y * v.w + x;
        float z = camera.depth[i];
        V ray = v.ray(x, y), eyeDir = unit(-ray);
        if (z >= farPlane)
            return sky(-eyeDir, s);
        Surface f = camera.surface[i];
        V n = unit(f.normal), rel = ray * z, p = v.eye + rel, c = f.color;
        if (dot(n, eyeDir) < 0)
            n = -n;
        if (f.material == 6)
            return c * 3.5f;
        if (f.material == 7)
            return c;

        bool skin = f.material == 1, metal = f.material == 2, hair = f.material == 3;
        bool gem = f.material == 8, cloth = f.material == 5, stone = f.material == 10;
        int taps = s.quality ? 16 : 7;
        float ao = occlusion(camera, x, y, z, rel, n, s.quality ? 24 : 12);
        float key = keyMap.visibility(p, n, taps);
        float sun = sunMap.visibility(p, n, taps);
        float nl = dot(n, s.key), ns = dot(n, s.sun), nv = sat(dot(n, eyeDir));
        float a = sat((nl + .23f) / 1.23f), b = sat((ns + .1f) / 1.1f);
        if (f.material == 4)
            return eye(f.u, f.v, c,
                       (.60f + .43f * a * key) * (.29f + .71f * ao) *
                           (.98f - .46f * smooth(.28f, 1.4f, f.v)));

        if (hair) {
            float u = f.u * 31.f + .15f * std::sin(f.v * 20);
            c = c * (.72f + .14f * std::sin(2 * pi * u) + .48f * noise(u * 2, f.v * 3));
        }
        if (stone || cloth) {
            float u = f.u * 10, v = f.v * 10;
            c = c * (.74f + .25f * noise(u, v) + .2f * noise(7 * u, 7 * v));
        }
        float e = 1 - nv, rim = e * e;
        V bounce = mix({.21f, .09f, .12f}, {.25f, .40f, .66f}, .5f + .5f * n.z) * s.ambient;
        V aoc = skin ? mix({.22f, .04f, .035f}, white, ao) : white * ao;
        V direct = s.keyColor * (a * (key * .88f + .12f)) + s.sunColor * (b * sun);
        V light = bounce * aoc + direct * mix(aoc, white, .6f);
        if (skin) {
            light += V{.32f, .066f, .024f} * (a * (1 - key) + sat(nl + .65f) * .38f);
            light += V{.9f, .19f, .065f} * (sun * rim);
        }
        float shine = metal ? 60.f : (gem ? 105.f : (hair ? 57.f : 22.f));
        float strength = metal ? 1.8f : (gem ? .83f : (hair ? .18f : (cloth || stone ? .015f : .075f)));
        V h = unit(eyeDir + s.key), hs = unit(eyeDir + s.sun);
        V spec = s.keyColor * (std::pow(sat(dot(n, h)), shine) * key) +
                 s.sunColor * (std::pow(sat(dot(n, hs)), shine * .67f) * sun);
        V reflection = n * (2 * nv) - eyeDir;
        if (metal || gem) {
            float band = smooth(-.24f, .08f, reflection.z);
            V env = mix({.09f, .048f, .09f}, {.72f, .86f, 1.25f}, band);
            env += white * (1.9f * std::pow(sat(1 - std::abs(reflection.z - .32f)), 14.f));
            light = light * (metal ? .31f : .67f) + env * ao * (metal ? .86f : .37f);
        }
        if (hair) {
            float streak = .5f + .5f * noise(f.u * 110.f, f.v * 3.f);
            spec = spec * V{1.f, .56f, .31f} * (.35f + streak);
            light = light * (.4f + .62f * ao);
        }
        V base = c * light + spec * (metal ? mix(c, white, .35f) : white) * strength;
        float edge = sat(.36f + ns);
        base += s.sunColor * mix(c, white, hair ? .52f : .33f) *
                (rim * sun * edge * (hair ? 2.45f : 1.18f));
        base += V{.074f, .185f, .46f} * (rim * ao * sat(.55f + n.x) * (stone ? .2f : .66f));
        if (gem)
            base += c * (.26f + .3f * rim);
        float dist = std::max(0.f, z - s.focus * .78f);
        float haze = 1 - std::exp(-s.fog * dist);
        return mix(base, s.haze, haze);
    }
};
