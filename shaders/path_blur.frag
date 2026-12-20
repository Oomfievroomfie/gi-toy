#version 460

#ifndef PATH_BLUR_RAW_BINDING
#define PATH_BLUR_RAW_BINDING 22
#endif
#ifndef PATH_BLUR_SURFACE_BINDING
#define PATH_BLUR_SURFACE_BINDING 25
#endif

layout(set = 0, binding = PATH_BLUR_RAW_BINDING) uniform sampler2D u_path_raw;
layout(set = 0, binding = PATH_BLUR_SURFACE_BINDING) uniform sampler2D u_path_surface;

layout(location = 0) out vec4 out_color;

// A surface-aware filter at the quarter-resolution path buffer. Normals and
// camera distance keep the Gaussian footprint from bleeding across geometry
// silhouettes and depth jumps.
const int PATH_BLUR_MIN_RADIUS = 4;
const int PATH_BLUR_MAX_RADIUS = 8;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(u_path_raw, 0);
    vec4 center = texelFetch(u_path_surface, px, 0);

    if (center.a <= 0.0) {
        // Sky texels are not shaded from the path buffer. Filling them from
        // the nearest covered neighbour keeps bilinear upsampling at a
        // silhouette from blending foreground GI with black.
        float bestDist = 1e9;
        vec3 nearest = texelFetch(u_path_raw, px, 0).rgb;
        for (int dy = -PATH_BLUR_MAX_RADIUS; dy <= PATH_BLUR_MAX_RADIUS; dy++) {
            for (int dx = -PATH_BLUR_MAX_RADIUS; dx <= PATH_BLUR_MAX_RADIUS; dx++) {
                ivec2 q = clamp(px + ivec2(dx, dy), ivec2(0), size - 1);
                vec4 s = texelFetch(u_path_surface, q, 0);
                if (s.a <= 0.0) {
                    continue;
                }
                float d = float(dx * dx + dy * dy);
                if (d < bestDist) {
                    bestDist = d;
                    nearest = texelFetch(u_path_raw, q, 0).rgb;
                }
            }
        }
        out_color = vec4(nearest, 1.0);
        return;
    }

    vec3 cn = normalize(center.xyz);
    float cd = center.a;
    vec3 centerColor = texelFetch(u_path_raw, px, 0).rgb;
    float luma = dot(centerColor, vec3(0.2126, 0.7152, 0.0722));
    // Low indirect radiance needs a wider footprint because its relative
    // estimator variance is much larger. Keep interior detail sharp in the
    // brighter outdoor field and widen to a 17x17 support in dark rooms.
    float darkness = 1.0 - smoothstep(0.004, 0.04, luma);
    int radius = PATH_BLUR_MIN_RADIUS + int(darkness * 4.0 + 0.5);
    float spatialSigma = mix(2.5, 4.5, darkness);
    float normalExponent = mix(8.0, 4.0, darkness);
    float depthSigma = mix(0.04 * cd + 0.15, 0.06 * cd + 0.25, darkness);
    vec3 sum = vec3(0.0);
    float wsum = 0.0;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            ivec2 q = clamp(px + ivec2(dx, dy), ivec2(0), size - 1);
            vec4 s = texelFetch(u_path_surface, q, 0);
            if (s.a <= 0.0) {
                continue;
            }
            vec3 n = normalize(s.xyz);
            float ndl = max(dot(cn, n), 0.0);
            float nw = pow(ndl, normalExponent);
            if (nw <= 0.001) {
                continue;
            }
            float dw = exp(-abs(s.a - cd) / depthSigma);
            float spatial = exp(
                -float(dx * dx + dy * dy) / (2.0 * spatialSigma * spatialSigma)
            );
            float w = spatial * nw * dw;
            sum += texelFetch(u_path_raw, q, 0).rgb * w;
            wsum += w;
        }
    }
    vec3 color = wsum > 1e-6
        ? sum / wsum
        : centerColor;
    out_color = vec4(max(color, vec3(0.0)), 1.0);
}
