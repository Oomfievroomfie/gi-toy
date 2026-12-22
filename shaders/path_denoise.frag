#version 460

#ifndef PATH_DENOISE_INPUT_BINDING
#define PATH_DENOISE_INPUT_BINDING 22
#endif
#ifndef PATH_DENOISE_SURFACE_BINDING
#define PATH_DENOISE_SURFACE_BINDING 25
#endif

layout(set = 0, binding = PATH_DENOISE_INPUT_BINDING) uniform sampler2D u_path_input;
layout(set = 0, binding = PATH_DENOISE_SURFACE_BINDING) uniform sampler2D u_path_surface;

layout(push_constant) uniform Push {
    int step;
} pc;

layout(location = 0) out vec4 out_color;

// Single-frame edge-avoiding a-trous wavelet denoiser. The first pass estimates
// luminance noise from the 3x3 raw neighborhood; later passes filter at
// increasing step sizes with normal, depth, and noise-scaled luminance edge
// stopping. RGB is filtered radiance; alpha carries the raw-local luminance
// standard deviation used to scale the luminance gate. No history or
// inter-frame accumulation is used.
const vec3 LUMINANCE = vec3(0.2126, 0.7152, 0.0722);
const float B3_3[3] = float[3](0.25, 0.5, 0.25);
const float B3_5[5] = float[5](0.0625, 0.25, 0.375, 0.25, 0.0625);
const float NORMAL_EXPONENT = 64.0;
const float LUMINANCE_SIGMA = 16.0;
const float SIGMA_FLOOR = 0.003;
const float HISTORY_FREE_SIGMA_FLOOR = 0.004;

float geometryWeight(vec3 cn, float cd, vec4 s) {
    if (s.a <= 0.0) {
        return 0.0;
    }
    vec3 n = normalize(s.xyz);
    float nw = pow(max(dot(cn, n), 0.0), NORMAL_EXPONENT);
    float dz = abs(s.a - cd);
    float depthSigma = max(0.03 * cd + 0.08, 0.05);
    return nw * exp(-dz / depthSigma);
}

vec3 fillSky(ivec2 px, ivec2 size) {
    float bestDist = 1e9;
    vec3 nearest = texelFetch(u_path_input, px, 0).rgb;
    for (int dy = -8; dy <= 8; dy++) {
        for (int dx = -8; dx <= 8; dx++) {
            ivec2 q = clamp(px + ivec2(dx, dy), ivec2(0), size - 1);
            vec4 s = texelFetch(u_path_surface, q, 0);
            if (s.a <= 0.0) {
                continue;
            }
            float d = float(dx * dx + dy * dy);
            if (d < bestDist) {
                bestDist = d;
                nearest = texelFetch(u_path_input, q, 0).rgb;
            }
        }
    }
    return nearest;
}

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(u_path_input, 0);
    vec4 centerSurface = texelFetch(u_path_surface, px, 0);

#ifdef PATH_DENOISE_FIRST_PASS
    if (centerSurface.a <= 0.0) {
        out_color = vec4(fillSky(px, size), 0.0);
        return;
    }

    vec3 cn = normalize(centerSurface.xyz);
    float cd = centerSurface.a;

    // Estimate the luminance variance only from samples on the same geometry.
    // This keeps edges and the sky out of the noise estimate.
    float momentWeight = 0.0;
    float meanLuma = 0.0;
    float meanLuma2 = 0.0;
    for (int oy = -1; oy <= 1; oy++) {
        for (int ox = -1; ox <= 1; ox++) {
            ivec2 q = px + ivec2(ox, oy);
            if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
                continue;
            }
            vec4 s = texelFetch(u_path_surface, q, 0);
            float g = geometryWeight(cn, cd, s);
            if (g <= 1e-4) {
                continue;
            }
            float l = dot(texelFetch(u_path_input, q, 0).rgb, LUMINANCE);
            float w = g * B3_3[ox + 1] * B3_3[oy + 1];
            momentWeight += w;
            meanLuma += l * w;
            meanLuma2 += l * l * w;
        }
    }
    float lumaVariance = 0.0;
    if (momentWeight > 1e-6) {
        meanLuma /= momentWeight;
        lumaVariance = max(meanLuma2 / momentWeight - meanLuma * meanLuma, 0.0);
    }
    float sigma = max(sqrt(lumaVariance), HISTORY_FREE_SIGMA_FLOOR);

    vec3 sumColor = vec3(0.0);
    float sumWeight = 0.0;
    for (int oy = -1; oy <= 1; oy++) {
        for (int ox = -1; ox <= 1; ox++) {
            ivec2 q = px + ivec2(ox, oy);
            if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
                continue;
            }
            vec4 s = texelFetch(u_path_surface, q, 0);
            float g = geometryWeight(cn, cd, s);
            if (g <= 1e-4) {
                continue;
            }
            vec3 c = texelFetch(u_path_input, q, 0).rgb;
            float l = dot(c, LUMINANCE);
            float lw = exp(-abs(l - meanLuma) / (LUMINANCE_SIGMA * sigma));
            float w = g * lw * B3_3[ox + 1] * B3_3[oy + 1];
            sumColor += c * w;
            sumWeight += w;
        }
    }
    if (sumWeight <= 1e-6) {
        out_color = vec4(texelFetch(u_path_input, px, 0).rgb, sigma);
        return;
    }
    out_color = vec4(
        sumColor / sumWeight,
        sigma
    );
#else
    if (centerSurface.a <= 0.0) {
        // Pass 0 has already filled sky texels from the nearest covered input.
        out_color = texelFetch(u_path_input, px, 0);
        return;
    }

    vec3 cn = normalize(centerSurface.xyz);
    float cd = centerSurface.a;
    vec4 centerColor = texelFetch(u_path_input, px, 0);
    float centerLuma = dot(centerColor.rgb, LUMINANCE);
    float centerSigma = max(centerColor.a, SIGMA_FLOOR) * LUMINANCE_SIGMA;
    int step = max(pc.step, 1);

    vec3 sumColor = vec3(0.0);
    float sumWeight = 0.0;
    for (int oy = -2; oy <= 2; oy++) {
        for (int ox = -2; ox <= 2; ox++) {
            ivec2 q = px + ivec2(ox, oy) * step;
            if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
                continue;
            }
            vec4 s = texelFetch(u_path_surface, q, 0);
            float g = geometryWeight(cn, cd, s);
            if (g <= 1e-4) {
                continue;
            }
            vec4 c = texelFetch(u_path_input, q, 0);
            float l = dot(c.rgb, LUMINANCE);
            float lw = exp(-abs(l - centerLuma) / centerSigma);
            float spatial = B3_5[ox + 2] * B3_5[oy + 2];
            float w = g * lw * spatial;
            sumColor += c.rgb * w;
            sumWeight += w;
        }
    }
    if (sumWeight <= 1e-6) {
        out_color = centerColor;
        return;
    }
    out_color = vec4(
        sumColor / sumWeight,
        centerColor.a
    );
#endif
}
