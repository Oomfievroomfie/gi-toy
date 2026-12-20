#version 460

layout(set = 0, binding = 22) uniform sampler2D u_path_raw;
layout(set = 0, binding = 25) uniform sampler2D u_path_surface;

layout(location = 0) out vec4 out_color;

// A surface-aware filter at the quarter-resolution path buffer. Normals and
// camera distance keep the Gaussian footprint from bleeding across geometry
// silhouettes and depth jumps.
const int PATH_BLUR_RADIUS = 4;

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
        for (int dy = -PATH_BLUR_RADIUS; dy <= PATH_BLUR_RADIUS; dy++) {
            for (int dx = -PATH_BLUR_RADIUS; dx <= PATH_BLUR_RADIUS; dx++) {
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
    vec3 sum = vec3(0.0);
    float wsum = 0.0;
    for (int dy = -PATH_BLUR_RADIUS; dy <= PATH_BLUR_RADIUS; dy++) {
        for (int dx = -PATH_BLUR_RADIUS; dx <= PATH_BLUR_RADIUS; dx++) {
            ivec2 q = clamp(px + ivec2(dx, dy), ivec2(0), size - 1);
            vec4 s = texelFetch(u_path_surface, q, 0);
            if (s.a <= 0.0) {
                continue;
            }
            vec3 n = normalize(s.xyz);
            float ndl = max(dot(cn, n), 0.0);
            float nw = ndl * ndl;
            nw *= nw;
            nw *= nw;
            if (nw <= 0.001) {
                continue;
            }
            float dw = exp(-abs(s.a - cd) / (0.04 * cd + 0.15));
            float spatial = exp(
                -float(dx * dx + dy * dy) / (2.0 * 2.5 * 2.5)
            );
            float w = spatial * nw * dw;
            sum += texelFetch(u_path_raw, q, 0).rgb * w;
            wsum += w;
        }
    }
    vec3 color = wsum > 1e-6
        ? sum / wsum
        : texelFetch(u_path_raw, px, 0).rgb;
    out_color = vec4(max(color, vec3(0.0)), 1.0);
}
