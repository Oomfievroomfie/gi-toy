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
    if (raycastWorld(
        position + normal * 0.6,
        sunDir,
        PATH_SHADOW_DIST,
        shadowHit
    )) {
        return vec3(0.0);
    }
    return u.sun_color.rgb * ndl;
}

vec3 pathSample(vec3 position, vec3 normal, vec2 xi, uint seed) {
    vec3 d1 = pathCosineHemisphere(normal, xi);
    Hit h1;
    if (!raycastWorld(position + normal * 0.05, d1, PATH_MAX_DIST, h1)) {
        return skyRadiance(d1);
    }

    vec3 n1 = normalize(h1.normal);
    if (dot(n1, -d1) < 0.0) {
        n1 = -n1;
    }
    vec3 radiance = pathDirectSun(h1.pos, n1, h1.backface);

    uint h = pathHash(seed ^ 0x9E3779B9u);
    vec2 xi2 = vec2(
        float(h & 0xFFFFFFu) / 16777216.0,
        float((h >> 8) & 0xFFFFFFu) / 16777216.0
    );
    vec3 d2 = pathCosineHemisphere(n1, xi2);
    Hit h2;
    if (!raycastWorld(h1.pos + n1 * 0.05, d2, PATH_MAX_DIST, h2)) {
        radiance += skyRadiance(d2);
    } else {
        vec3 n2 = normalize(h2.normal);
        if (dot(n2, -d2) < 0.0) {
            n2 = -n2;
        }
        radiance += h2.albedo * pathDirectSun(h2.pos, n2, h2.backface);
    }
    return h1.albedo * radiance;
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
