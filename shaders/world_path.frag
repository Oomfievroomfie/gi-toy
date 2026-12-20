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
#include "path_shared.glsl"

layout(location = 0) in vec3 v_pos;
layout(location = 1) in vec3 v_normal;
#ifdef PATH_REFLECTION_ONLY
layout(location = 0) out vec4 out_reflection_color;
layout(location = 1) out vec4 out_reflection_surface;
layout(location = 2) out vec4 out_reflection_fog;
#else
layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_surface;
#endif

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    uint h = pathHash(
        uint(p.x) * 73856093u
        ^ uint(p.y) * 19349663u
        ^ 0x9E3779B9u
    );
    vec3 n = normalize(v_normal);
    int samples = int(u.cube_dims.w) * 4;
#ifdef PATH_REFLECTION_ONLY
    out_reflection_color = vec4(0.0);
    out_reflection_surface = vec4(0.0);
    out_reflection_fog = vec4(0.0, 0.0, 0.0, 1.0);
    vec3 viewDir = normalize(u.camera_pos.xyz - v_pos);
    vec3 reflectionDir = reflect(-viewDir, n);
    float viewSide = dot(n, viewDir) >= 0.0 ? 1.0 : -1.0;
    vec3 reflectionOrigin = v_pos + n * viewSide * 0.05;
    Hit reflectedHit;
    if (raycastWorld(
        reflectionOrigin,
        reflectionDir,
        PATH_MAX_DIST,
        reflectedHit
    )) {
        vec3 reflectedNormal = normalize(reflectedHit.normal);
        vec3 scatterNormal = reflectedNormal;
        if (dot(scatterNormal, -reflectionDir) < 0.0) {
            scatterNormal = -scatterNormal;
        }
        vec3 reflectedIndirect = vec3(0.0);
        uint reflectionSeed = pathHash(h ^ 0xA511E9B3u);
        for (int i = 0; i < samples; i++) {
            uint bits = pathHash(
                reflectionSeed ^ (uint(i) + 1u) * 0x9E3779B9u
            );
            vec2 sampleXi = vec2(
                float(bits & 0xFFFFFFu) / 16777216.0,
                float((bits >> 8) & 0xFFFFFFu) / 16777216.0
            );
            reflectedIndirect += pathSample(
                reflectedHit.pos,
                scatterNormal,
                sampleXi,
                pathHash(bits ^ 0x85EBCA6Bu)
            );
        }
        out_reflection_color = vec4(
            max(reflectedIndirect / float(samples), vec3(0.0)),
            1.0
        );
        out_reflection_surface = vec4(
            scatterNormal,
            distance(reflectedHit.pos, u.camera_pos.xyz)
        );
        if (u.water_params.x > 0.5
            && u.gi_params.y > 0.5 && u.gi_params.y < 1.5) {
            float reflTransmit;
            vec3 reflScatter;
            pathWaterFogMarch(
                reflectionOrigin,
                reflectionDir,
                distance(reflectedHit.pos, reflectionOrigin),
                p,
                reflTransmit,
                reflScatter
            );
            out_reflection_fog = vec4(reflScatter, 1.0);
        }
    }
#else
    vec3 indirect = vec3(0.0);
    // 32 independent cosine-weighted paths per quarter-resolution pixel.
    // Derive the loop bound from the runtime UBO so the compiler keeps the
    // path loop rolled instead of expanding 32 copies of the tracer.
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
#endif
}
