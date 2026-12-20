#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#define NORMAL_ATLAS_BINDING 10
#define RAY_ACCEL_BINDING 13
#define RAY_VERTEX_BINDING 14
#define FIXED_TRACE_TYPE 4
#include "common.glsl"

layout(location = 0) in vec3 v_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_surface;

const float PATH_MAX_DIST = 500.0;
const float PATH_SHADOW_DIST = 300.0;

uint pathHash(uint x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

// Cosine-weighted hemisphere sampling: pdf = cos(theta) / pi. The Lambert
// cos(theta) / pi factor is therefore already carried by the sampling pdf, so
// throughput only multiplies by albedo at each diffuse hit. Direct-sun NEE
// below applies its own explicit normal-light cosine.
vec3 pathCosineHemisphere(vec3 n, vec2 xi) {
    float r = sqrt(xi.x);
    float phi = 6.28318530718 * xi.y;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - xi.x));
    vec3 up = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, n));
    vec3 bitangent = cross(n, tangent);
    return normalize(tangent * x + bitangent * y + n * z);
}

vec3 pathDirectSun(vec3 position, vec3 normal, bool backface) {
    if (backface) {
        return vec3(0.0);
    }
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float ndl = max(dot(normal, sunDir), 0.0);
    if (ndl <= 0.0) {
        return vec3(0.0);
    }
    Hit shadowHit;
    // Keep this in line with the bounce-ray bias. The 0.6 bias used by probe
    // updates (to clear impostor-cell boundaries) moves the shadow origin past
    // door and wall corners, leaking sunlit GI into the adjacent room.
    if (raycastWorld(
        position + normal * 0.05,
        sunDir,
        PATH_SHADOW_DIST,
        shadowHit
    )) {
        return vec3(0.0);
    }
    return u.sun_color.rgb * ndl;
}

vec3 pathSample(vec3 position, vec3 normal, vec2 xi, uint seed) {
    vec3 radiance = vec3(0.0);
    vec3 throughput = vec3(1.0);
    vec3 direction = pathCosineHemisphere(normal, xi);
    vec3 origin = position + normal * 0.05;
    uint rng = seed;
    // Four indirect surface hits per path after the primary surface. The
    // runtime-opaque bound keeps this loop rolled rather than expanding four
    // nested copies of the complete bounce into the shader.
    int maxHits = int(u.cube_dims.w) / 2;
    for (int b = 0; b < maxHits; b++) {
        Hit hit;
        if (!raycastWorld(origin, direction, PATH_MAX_DIST, hit)) {
            radiance += throughput * skyRadiance(direction);
            break;
        }
        vec3 hitNormal = normalize(hit.normal);
        if (dot(hitNormal, -direction) < 0.0) {
            hitNormal = -hitNormal;
        }
        throughput *= hit.albedo;
        // Lambert direct-sun next-event estimate: albedo * (N.L / pi) with
        // the scene's calibrated sun_color convention, times visibility.
        radiance += throughput * pathDirectSun(
            hit.pos,
            hitNormal,
            hit.backface
        );
        rng = pathHash(rng ^ 0x9E3779B9u);
        vec2 nextXi = vec2(
            float(rng & 0xFFFFFFu) / 16777216.0,
            float((rng >> 8) & 0xFFFFFFu) / 16777216.0
        );
        direction = pathCosineHemisphere(hitNormal, nextXi);
        origin = hit.pos + hitNormal * 0.05;
    }
    return radiance;
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uint h = pathHash(
        uint(p.x) * 73856093u
        ^ uint(p.y) * 19349663u
        ^ 0x9E3779B9u
    );
    vec3 n = normalize(v_normal);
    vec3 indirect = vec3(0.0);
    // 32 independent cosine-weighted paths per quarter-resolution pixel.
    // Derive the loop bound from the runtime UBO so the compiler keeps the
    // path loop rolled instead of expanding 32 copies of the tracer.
    int samples = int(u.cube_dims.w) * 4;
    for (int i = 0; i < samples; i++) {
        uint sampleBits = pathHash(h ^ (uint(i) + 1u) * 0x9E3779B9u);
        vec2 sampleXi = vec2(
            float(sampleBits & 0xFFFFFFu) / 16777216.0,
            float((sampleBits >> 8) & 0xFFFFFFu) / 16777216.0
        );
        uint sampleSeed = pathHash(sampleBits ^ 0x85EBCA6Bu);
        indirect += pathSample(v_pos, n, sampleXi, sampleSeed);
    }
    out_color = vec4(max(indirect / float(samples), vec3(0.0)), 1.0);
    out_surface = vec4(n, distance(v_pos, u.camera_pos.xyz));
}
