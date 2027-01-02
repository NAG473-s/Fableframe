// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "bounce.hpp"

inline V sky(V d, const Settings &s) {
    float sun = sat(dot(d, s.sun));
    V background = mix(s.haze, s.sky, smooth(-.11f, .555f, d.z));
    if (s.clouds > 0) {
        float inv = 1.f / std::max(.08f, d.z + .37f);
        float x = d.x * inv * 4.3f + 17, y = d.y * inv * 6.4f + 5;
        float density = noise(x, y) + .48f * noise(2.31f * x, 2.51f * y) + .195f * noise(6 * x, 7 * y);
        V cloud = mix({1.09f, 1.07f, 1.3f}, {2.9f, 2.59f, 2.22f}, smooth(.79f, 1.24f, density));
        background = mix(background, cloud, smooth(.798f, 1.19f, density) * s.clouds);
    }
    return background + s.sunColor * (.268f * std::pow(sun, 15.f) + 7.32f * std::pow(sun, 607.f));
}

inline V pigmentLayer(float x, float y, V pigment, V light) {
    float r = std::sqrt(x * x + y * y), a = std::atan2(y, x);
    float threads = noise(19.2f * a + .31f * std::sin(12 * r), r * 3.1f);
    float striae = noise(39.1f * a + 1.2f * threads, 2 * r);
    float fibers = .47f + .58f * threads + .39f * striae;
    float caustic = .17f + 1.45f * sat(.423f - .95f * y);
    V c = pigment * (caustic * fibers);
    c += V{.55f, .342f, .118f} *
         (sat(1 - std::abs(r - .666f + .023f * threads) * 6.8f) * .535f * fibers * caustic);
    c = mix(c, {.009f, .008f, .016f}, smooth(.799f, .978f, r));
    c = mix({.004f, .003f, .0095f}, c, smooth(.534f, .614f, r + .057f * striae));
    float edge = smooth(1.13f, 2.26f, r);
    V sclera = mix({.867f, .85f, .827f}, {.79f, .489f, .369f}, edge);
    c = mix(c, sclera, smooth(.969f, 1.04f, r));
    float lid = smooth(.03f, 1.369f, y);
    c = c * light * mix(white, {.475f, .415f, .492f}, lid);
    return c;
}

inline V iris(float x, float y, V pigment, V light, float visibility) {
    // Keep the illustrated catchlights on existing Eye surfaces.
    float r = std::sqrt(x * x + y * y);
    V c = pigmentLayer(x, y, pigment, light);
    float falloff = sat(1 - r * .72f);
    c += V{.118f, .217f, .337f} * (smooth(-.02f, .627f, y) * falloff * .612f);
    float box = sq(sq((x + .313f) / .151f)) + sq(sq((y - .344f + x * .095f) / .132f));
    float glint = 2.2f * smooth(1.7f, .28f, box) + .49f * smooth(16, .73f, box);
    glint += 1.36f * smooth(.0052f, .0009f, sq(x + .044f) + sq(y - .49f));
    glint += .628f * smooth(.0049f, .0006f, sq(x - .64f) + sq(y + .25f));
    c += V{.98f, 1.f, 1.2f} * (glint * (.48f + .52f * visibility));
    return c;
}

// A soft disk reflected by the transparent corneal layer. Compare directions
// in reflection space so the diameter varies with the source's angular size.
inline float catchlight(V reflected, V direction, float radius) {
    float chord2 = 2.f * (1.f - sat(dot(reflected, direction)));
    float spread = .0027f + .30f * sq(std::min(radius, 1.f));
    float edge = chord2 / spread;
    return (smooth(1.43f, .29f, edge) + .27f * smooth(5.2f, .25f, edge)) /
           (.19f + 5.26f * spread);
}

inline float ggx(float nh, float nv, float nl, float alpha) {
    if (nl <= 0 || nh <= 0)
        return 0;
    float a2 = alpha * alpha;
    float d = a2 / (pi * sq(nh * nh * (a2 - 1) + 1));
    float visL = nv * std::sqrt(nl * nl * (1 - a2) + a2);
    float visV = nl * std::sqrt(nv * nv * (1 - a2) + a2);
    return .5f * d * nl / (visL + visV + .00001f);
}

// Two shifted lobes along the actual fiber tangent. Offset the highlights
// toward the root at the surface and toward the tip after internal reflection.
inline V hairSpec(V n, V tangent, V half, V base, float variation) {
    float a = dot(tangent, half), b = dot(n, half);
    float primary = a + b * (.087f + .056f * variation);
    float secondary = a - b * (.19f - .079f * variation);
    float facing = smooth(-.32f, .61f, b);
    V first = V{.98f, .826f, .716f} * (.145f * std::exp(-78.f * primary * primary));
    V internal = mix(base, white, .056f) * (.93f * std::exp(-29.f * secondary * secondary));
    return (first + internal) * facing;
}

struct Lighting {
    const Settings &s;
    const Shadow &keyMap, &sunMap;
    const Buffer &camera;
    const Bounce &gi;
    const RayScene &rays;

    float visibility(const Lamp &lamp, V p, V n, V direction, const Pattern &pattern) const {
        int count = lamp.shadowRays;
        if (count == 0)
            return 1;
        V a = unit(cross(direction, std::abs(direction.z) < .98f ? V{0, 0, 1} : V{0, 1, 0}));
        V b = cross(direction, a);
        // Keep the receiver's own triangle behind the outgoing shadow ray.
        V start = p + n * (dot(direction, n) < 0 ? -.00075f : .00075f);
        V delta = lamp.position - start;
        float scale = count > 1 ? lamp.radius / std::sqrt(float(count)) : 0;
        int clear = 0;
        for (int i = 0; i < count; ++i) {
            V d = pattern[i];
            V ray = delta + (a * d.x + b * d.y) * (d.z * scale);
            Contact hit{-1, length(ray) - .0003f};
            clear += !rays.trace(start, unit(ray), hit);
        }
        return float(clear) / count;
    }

    // Evaluate the source disk once for diffuse lighting and its glint.
    // The light's apparent angular radius broadens a nearby reflection.
    void lamps(V p, V n, V eye, V base, float nv, float wrap, int material, float skinRoughness,
               const Pattern &pattern, V &direct, V &glints) const {
        bool metal = material == Metal, skin = material == Skin || material == Complexion;
        float roughness = metal               ? .163f
                          : material == Gem   ? .112f
                          : material == Eye   ? .068f
                          : material == Water ? .044f
                          : skin              ? skinRoughness
                                              : .61f;
        float strength = material == Fabric ? .009f : material == Gem ? .091f : .034f;
        for (int k = 0; k < s.lampCount; ++k) {
            const auto &lamp = s.lamps[k];
            V dir;
            float distance;
            float power = lamp.falloff(lamp.position - p, dir, distance);
            if (power <= 0)
                continue;
            float nl = dot(n, dir);
            if (nl <= -wrap)
                continue;
            float visible = visibility(lamp, p, n, dir, pattern);
            if (visible == 0)
                continue;
            V light = lamp.color * (visible * power);
            direct += light * sat((nl + wrap) / (1 + wrap));
            if (nl <= 0)
                continue;
            if (material == Cornea) {
                glints += light * catchlight(n * (2 * nv) - eye, dir, lamp.radius / distance);
                continue;
            }
            V h = unit(eye + dir);
            float alpha = std::min(.91f, std::sqrt(sq(roughness) + .46f * sq(lamp.radius / distance)));
            float f = pow5(1 - sat(dot(eye, h)));
            V tint = metal ? mix(base, white, f) : white * (strength + (1 - strength) * f);
            glints += light * tint * std::min(16.f, ggx(dot(n, h), nv, nl, alpha) * pi);
        }
    }

    template <bool local> V shade(int x, int y, V &gloss) const {
        auto &v = camera.view;
        int i = y * v.w + x;
        float z = camera.depth[i];
        V ray = v.ray(x, y), eyeDir = unit(-ray);
        if (z >= farPlane)
            return sky(-eyeDir, s);
        const auto &f = camera.surface[i];
        V n = face(f.normal, eyeDir), rel = ray * z, p = v.eye + rel, c = f.color;
        if (f.material == Glow)
            return c * 3.25f;
        if (f.material == Unlit)
            return c;
        bool portrait = f.material == Complexion, skin = portrait || f.material == Skin;
        bool metal = f.material == Metal, gem = f.material == Gem;
        float skinRoughness = portrait ? std::clamp(f.u, .08f, .85f) : .448f;
        bool straw = f.material == Straw;
        bool hair = f.material == Hair, leaf = f.material == Leaf || straw, cloth = f.material == Fabric;
        bool stone = f.material == Stone, leather = f.material == Leather;
        bool near = z < s.focus + 1.61f;
        const auto &rotation = patterns[phaseIndex(x, y, s)];
        int taps = s.quality ? (near ? 25 : 10) : 7;
        float ao = !s.quality ? occlusion<9>(camera, x, y, z, rel, n, rotation)
                   : near       ? occlusion<24>(camera, x, y, z, rel, n, rotation)
                                : occlusion<12>(camera, x, y, z, rel, n, rotation);
        V indirect = gi.diffuse(x, y, z, n, ao);
        float nl = dot(n, s.key), ns = dot(n, s.sun), nv = sat(dot(n, eyeDir));
        float key = nl > -.39f || leaf ? keyMap.visibility(p, n, rotation, taps) : 0;
        float sun = ns > -.38f || leaf || hair
                        ? sunMap.visibility(p, n, rotation, s.quality && near ? 18 : 8)
                        : 0;
        float wrap = skin ? .365f : hair ? .17f : .09f;
        float a = sat((nl + wrap) / (1 + wrap)), b = sat((ns + .045f) / 1.045f);
        float rim = sq(1 - nv);
        V h = unit(eyeDir + s.key), hs = unit(eyeDir + s.sun);
        V pointLight{}, pointDir{};
        if (luma(s.pointColor) > 0) {
            V delta = s.point - p;
            float d2 = dot(delta, delta);
            pointDir = unit(delta);
            pointLight = s.pointColor * (1.f / (d2 + sq(s.pointRadius)));
        }
        float lamp = sat((dot(pointDir, n) + wrap) / (1 + wrap));
        V direct = s.keyColor * (a * (key * .97f + .03f)) + s.sunColor * (b * sun) + pointLight * lamp;
        V glints;
        if constexpr (local)
            lamps(p, n, eyeDir, c, nv, wrap, f.material, skinRoughness, rotation, direct, glints);
        V light = indirect + direct * (.818f + .182f * ao);
        if (f.material == Eye) {
            V eyeLight = white * (.38f + .25f * ao) + indirect * .38f + direct * .203f;
            V result = iris(f.u, f.v, c, eyeLight * (.42f + .58f * ao), key);
            return local ? result + glints : result;
        }
        V reflection = n * (2 * nv) - eyeDir;
        if (f.material == Cornea) {
            V eyeLight = white * (.34f + .24f * ao) + indirect * .40f + direct * .244f;
            V result = pigmentLayer(f.u, f.v, c, eyeLight * (.42f + .58f * ao));
            // Dielectric sky reflection fades under the lid. Directional
            // sources use their shadow maps and local ones their ray visibility.
            float fresnel = .027f + .36f * pow5(1 - nv);
            V environment = mix(s.haze, s.sky, smooth(-.1f, .56f, reflection.z));
            result += environment * (ao * s.ambient * (fresnel + .192f * sat(reflection.z)));
            V source = s.keyColor * (key * catchlight(reflection, s.key, s.keyRadius));
            source += s.sunColor * (sun * catchlight(reflection, s.sun, s.sunRadius));
            if (luma(pointLight) > 0) {
                float radius = s.pointRadius / std::max(.0001f, length(s.point - p));
                source += pointLight * catchlight(reflection, pointDir, radius);
            }
            if constexpr (local)
                source += glints;
            // The reflective layer thins towards the conjunctiva.
            return result + source * (1.f - .935f * smooth(.53f, 1.24f, sq(f.u) + sq(f.v)));
        }
        V spec;
        if (f.material == Water) {
            // The input tint describes radiance returning from the riverbed.
            // Reflect the sky and nearby geometry in the actual wave normals.
            float fresnel = .0204f + .9796f * pow5(1 - nv);
            V reflected = gi.reflected(i, reflection, true);
            float flash = std::min(57.f, ggx(sat(dot(n, hs)), nv, ns, .035f)) * sun;
            float spark = .028f * std::pow(sat(dot(reflection, s.key)), 14.f) * key;
            V through = c * (indirect * .82f + direct * .49f + V{.09f, .163f, .18f});
            V water = mix(through, reflected, fresnel) + s.sunColor * (flash * .083f) + s.keyColor * spark;
            if constexpr (local)
                water += glints;
            return mix(water, s.haze, 1 - std::exp(-s.fog * std::max(0.f, z - s.focus * .89f)));
        }
        if (hair) {
            V tangent = unit(f.tangent - n * dot(n, f.tangent));
            float u = f.u * 55 + .177f * std::sin(f.v * 11.7f + f.u * 16);
            float coarse = noise(u * .379f, f.v * 2.7f);
            float fine = noise(u * 2.53f, f.v * 4.57f);
            float groove = .50f + .546f * fine + .525f * coarse;
            float variation = coarse - .48f;
            c = c * (groove * (.71f + .33f * smooth(.0f, .65f, f.v)));
            V panel = hairSpec(n, tangent, h, c, variation);
            V back = hairSpec(n, tangent, hs, c, variation);
            spec = (s.keyColor * panel * (key * .68f) + s.sunColor * back * (sun * 1.29f)) * groove *
                   (.2f + .8f * ao);
            spec += s.sunColor * mix(c, white, .14f) * (sun * rim * sat(dot(n, s.sun) + .66f) * 1.99f);
            spec += s.sunColor * mix(c, white, .066f) *
                    (sun * .65f * sat(ns + .69f) * std::pow(1 - nv, 1.42f));
            spec += mix(V{.044f, .054f, .114f}, c, .28f) * (ao * rim * .45f);
            light = light * (.56f + .49f * ao);
        } else {
            if (straw) {
                // v follows the stems. Depress the pigment along the grooves.
                float u = f.u * 291.f, v = f.v * 5.3f;
                u += 1.75f * noise(.11f * u, v) + .57f * std::sin(v + u * .07f);
                float band = noise(u, v) * .68f + noise(3.1f * u, 2.8f * v) * .32f;
                c = c * (.48f + band * .88f);
                c += V{.28f, .161f, .041f} * smooth(.59f, .78f, band);
            }
            if (stone || leather) {
                float u = f.u * 15, v = f.v * 12;
                c = c * (.703f + .34f * noise(u, v) + .178f * noise(9 * u, 9 * v) +
                         .074f * noise(53 * u, 53 * v));
            }
            if (cloth) {
                float u = f.u * 247.8f, v = f.v * 139;
                float pattern = std::sin(2 * pi * u + .56f * std::sin(pi * v)) * std::cos(pi * v);
                c = c *
                    (.898f + .14f * noise(u * .17f, v * .117f) + .058f * pattern + .061f * noise(u, v));
            }
            if (skin) {
                // Approximate transmitted light at grazing angles. The red
                // channel diffuses farther in the subsequent skin-only pass.
                float warm = sat(1. - nl) * a * (1 - key);
                light += V{.135f, .14f, .181f} * (.55f + .45f * ao);
                float forward = sun * rim * sat(ns + .86f);
                light += V{.329f, .063f, .023f} * (warm + .54f * (1 - ao));
                light += V{1.f, .174f, .057f} * (forward * .79f);
                if (portrait) {
                    V back;
                    if (f.v > 0 && nl < 0)
                        back += s.keyColor * (-nl * keyMap.transmission(p));
                    if (f.v > 0 && ns < 0)
                        back += s.sunColor * (-ns * sunMap.transmission(p));
                    light += V{1.31f, .231f, .099f} * back * sat(f.v);
                } else {
                    c = c * (.98f + .038f * noise(f.u * 390, f.v * 255));
                }
            }
            float rough = metal ? .163f : gem ? .112f : skin ? skinRoughness : leather ? .448f : .61f;
            float strength = metal     ? .80f
                             : gem     ? .091f
                             : skin    ? .036f
                             : leather ? .053f
                             : cloth   ? .009f
                             : stone   ? .016f
                                       : .034f;
            auto micro = [&](V halfway, float nl, float spread) {
                float f = pow5(1 - sat(dot(halfway, eyeDir)));
                float alpha = std::min(.91f, std::sqrt(rough * rough + spread * spread * .46f));
                V fresnel = metal ? mix(c, white, f) : white * (strength + (1 - strength) * f);
                return fresnel * std::min(5.8f, ggx(dot(n, halfway), nv, nl, alpha) * pi);
            };
            spec = s.keyColor * micro(h, nl, s.keyRadius) * key +
                   s.sunColor * micro(hs, ns, s.sunRadius) * sun;
            if (lamp > 0 && luma(pointLight) > 0)
                spec += pointLight * micro(unit(pointDir + eyeDir), dot(n, pointDir), .32f);
            if (metal || gem) {
                V env = gi.reflected(i, reflection, near);
                if (metal) {
                    light = light * .19f + env * (.69f + .24f * ao);
                    spec = spec * .614f;
                } else {
                    light = light * .78f + env * .19f + white * (.18f + .36f * (1 - nv));
                    spec += env * (.057f + .313f * pow5(1 - nv));
                }
            }
            if (leaf) {
                light += s.sunColor * (.88f * sat(-ns) * (.263f + sun * .737f));
                spec += V{1.f, .89f, .45f} * (sun * rim * std::max(.1f, ns) * 1.04f);
            }
            if (!stone && !metal) {
                float velvet = cloth ? 1.563f : (skin ? .724f : .4f);
                spec += s.sunColor * mix(c, white, .39f) * (rim * sun * sat(.476f + ns) * velvet);
                spec += mix(V{.13f, .24f, .474f}, white, .085f) * (rim * ao * (cloth ? .44f : .19f));
            }
        }
        if constexpr (local)
            spec += glints;
        V base = c * light;
        float dist = std::max(0.f, z - s.focus * .89f);
        float haze = 1 - std::exp(-s.fog * dist);
        base = mix(base, s.haze, haze);
        spec = spec * (1 - haze);
        if (skin && s.scatter > 0) {
            // Keep the short-path component of the outer layer in focus.
            // Scatter only the remaining light through the deeper tissue.
            if (portrait) {
                gloss = spec + base * .26f;
                return base * .74f;
            }
            gloss = spec;
            return base;
        }
        return base + spec;
    }
};
