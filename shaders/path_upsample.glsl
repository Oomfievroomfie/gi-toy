#ifndef GITOY_PATH_UPSAMPLE_GLSL
#define GITOY_PATH_UPSAMPLE_GLSL

// Full-resolution PATH GI comes from the quarter-resolution filtered image.
// Instead of accepting all four bilinear texels, reject taps whose stored
// primary/reflected surface does not match the full-resolution surface. The
// remaining taps are interpolated with their bilinear (barycentric in the
// four-texel cell) weights and renormalized. If none match, keep the hardware
// bilinear result as the fallback.
const float PATH_UPSAMPLE_NORMAL_MIN = 0.8;

vec3 pathUpsampleTapPosition(ivec2 texel, ivec2 size, float linearDistance) {
    vec2 uv = (vec2(texel) + 0.5) / vec2(size);
    vec4 farPoint = u.inv_view_proj * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec3 direction = normalize(
        farPoint.xyz / max(farPoint.w, 1e-6) - u.camera_pos.xyz
    );
    return u.camera_pos.xyz + direction * linearDistance;
}

vec3 pathGiBilinearSurface(
    sampler2D pathGi,
    sampler2D pathSurface,
    vec2 uv,
    vec3 fullPosition,
    vec3 fullNormal
) {
    ivec2 size = textureSize(pathGi, 0);
    vec2 tc = uv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(tc));
    vec2 f = fract(tc);
    float weights[4] = float[4](
        (1.0 - f.x) * (1.0 - f.y),
        f.x * (1.0 - f.y),
        (1.0 - f.x) * f.y,
        f.x * f.y
    );
    vec3 n = normalize(fullNormal);
    float distanceToCamera = length(fullPosition - u.camera_pos.xyz);
    float planeTolerance = max(0.035, 0.02 * distanceToCamera);
    vec3 sum = vec3(0.0);
    float weightSum = 0.0;
    for (int iy = 0; iy < 2; iy++) {
        for (int ix = 0; ix < 2; ix++) {
            ivec2 q = clamp(base + ivec2(ix, iy), ivec2(0), size - 1);
            vec4 s = texelFetch(pathSurface, q, 0);
            if (s.a <= 0.0) {
                continue;
            }
            if (dot(n, normalize(s.xyz)) < PATH_UPSAMPLE_NORMAL_MIN) {
                continue;
            }
            vec3 tapPosition = pathUpsampleTapPosition(q, size, s.a);
            float planeDistance = abs(dot(tapPosition - fullPosition, n));
            if (planeDistance > planeTolerance) {
                continue;
            }
            float w = weights[iy * 2 + ix];
            sum += texelFetch(pathGi, q, 0).rgb * w;
            weightSum += w;
        }
    }
    if (weightSum <= 1e-6) {
        return texture(pathGi, uv).rgb;
    }
    return sum / weightSum;
}

// Water body shading has the full-resolution opaque world position behind the
// water but no matching full-resolution opaque normal. Compare the reconstructed
// world position directly, then use the same weighted taps and fallback.
vec3 pathGiBilinearPosition(
    sampler2D pathGi,
    sampler2D pathSurface,
    vec2 uv,
    vec3 fullPosition
) {
    ivec2 size = textureSize(pathGi, 0);
    vec2 tc = uv * vec2(size) - 0.5;
    ivec2 base = ivec2(floor(tc));
    vec2 f = fract(tc);
    float weights[4] = float[4](
        (1.0 - f.x) * (1.0 - f.y),
        f.x * (1.0 - f.y),
        (1.0 - f.x) * f.y,
        f.x * f.y
    );
    float distanceToCamera = length(fullPosition - u.camera_pos.xyz);
    float positionTolerance = max(0.06, 0.03 * distanceToCamera);
    vec3 sum = vec3(0.0);
    float weightSum = 0.0;
    for (int iy = 0; iy < 2; iy++) {
        for (int ix = 0; ix < 2; ix++) {
            ivec2 q = clamp(base + ivec2(ix, iy), ivec2(0), size - 1);
            vec4 s = texelFetch(pathSurface, q, 0);
            if (s.a <= 0.0) {
                continue;
            }
            vec3 tapPosition = pathUpsampleTapPosition(q, size, s.a);
            if (length(tapPosition - fullPosition) > positionTolerance) {
                continue;
            }
            float w = weights[iy * 2 + ix];
            sum += texelFetch(pathGi, q, 0).rgb * w;
            weightSum += w;
        }
    }
    if (weightSum <= 1e-6) {
        return texture(pathGi, uv).rgb;
    }
    return sum / weightSum;
}

#endif
