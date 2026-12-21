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

layout(set = 0, binding = 12) uniform sampler2D u_water_normal;
layout(set = 0, binding = 15) uniform sampler2D u_world_depth;
layout(set = 0, binding = 16) uniform sampler2D u_water_depth;

layout(location = 0) out vec4 out_color;

vec3 pathVolumeRadiance(vec3 p, vec3 direction, uint seed) {
    Hit hit;
    if (!raycastWorld(p, direction, PATH_MAX_DIST, hit)) {
        return skyRadiance(direction);
    }
    vec3 normal = normalize(hit.normal);
    vec3 scatterNormal = normal;
    if (dot(scatterNormal, -direction) < 0.0) {
        scatterNormal = -scatterNormal;
    }
    uint next = pathHash(seed ^ 0x85EBCA6Bu);
    vec2 xi = vec2(
        float(next & 0xFFFFFFu) / 16777216.0,
        float((next >> 8) & 0xFFFFFFu) / 16777216.0
    );
    vec3 indirect = pathSample(
        hit.pos,
        scatterNormal,
        xi,
        pathHash(next ^ 0xA511E9B3u)
    );
    return hit.albedo * (pathDirectSun(hit.pos, normal, hit.backface) + indirect);
}

vec3 pathFogS0(vec3 p, ivec2 lowPixel, int step) {
    ivec3 ip = ivec3(floor(p * 8.0));
    uint seed = pathHash(
        uint(ip.x) * 73856093u
        ^ uint(ip.y) * 19349663u
        ^ uint(ip.z) * 83492791u
        ^ uint(lowPixel.x) * 19349663u
        ^ uint(lowPixel.y) * 83492791u
        ^ (uint(step) + 1u) * 2654435761u
        ^ 0x9E3779B9u
    );
    int samples = int(u.cube_dims.w) / 2;
    float rotation = 6.28318530718
        * float(pathHash(seed) & 0xFFFFFFu) / 16777216.0;
    float cs = cos(rotation);
    float sn = sin(rotation);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < samples; i++) {
        vec3 direction = giUniformProbeDirection(i, samples);
        direction.xz = vec2(
            direction.x * cs - direction.z * sn,
            direction.x * sn + direction.z * cs
        );
        uint s = pathHash(
            seed ^ (uint(i) + 1u) * 0x9E3779B9u
        );
        sum += pathVolumeRadiance(p, direction, s);
    }
    return sum / float(samples);
}

void waterFogMarch(
    vec3 start,
    vec3 dir,
    float dist,
    out float transmit,
    out vec3 inScatter
) {
    const float DENSITY = 0.11;
    int steps = int(u.cube_dims.w) - 2;
    transmit = exp(-DENSITY * dist);
    inScatter = vec3(0.0);
    if (dist <= 1e-5) {
        return;
    }
    float stepLen = dist / float(steps);
    float stepT = exp(-DENSITY * stepLen);
    float runningT = 1.0;
    ivec2 lowPixel = ivec2(gl_FragCoord.xy);
    for (int i = 0; i < steps; i++) {
        float t = (float(i) + 0.5) * stepLen;
        vec3 giS0 = pathFogS0(start + dir * t, lowPixel, i);
        vec3 scatter = vec3(0.055, 0.20, 0.30) * giS0 * u.gi_params.x;
        inScatter += scatter * runningT * (1.0 - stepT);
        runningT *= stepT;
    }
}

void main() {
    ivec2 fullSize = ivec2(u.dims.w, int(u.water_params.w));
    ivec2 lowSize = ivec2(max(fullSize.x / 4, 1), max(fullSize.y / 4, 1));
    ivec2 px = clamp(
        ivec2(vec2(gl_FragCoord.xy) / vec2(lowSize) * vec2(fullSize)),
        ivec2(0),
        fullSize - 1
    );
    vec4 result = vec4(0.0, 0.0, 0.0, 1.0);
    if (u.water_params.y > 0.5 && u.gi_params.y > 0.5 && u.gi_params.y < 1.5) {
        float depth = texelFetch(u_world_depth, px, 0).r;
        vec2 uv = vec2(px) / vec2(fullSize);
        vec4 behind = u.inv_view_proj * vec4(uv * 2.0 - 1.0, depth, 1.0);
        behind /= max(behind.w, 1e-6);
        vec3 worldPos = behind.xyz;
        vec3 rayDir = normalize(worldPos - u.camera_pos.xyz);
        float worldDist = distance(worldPos, u.camera_pos.xyz);
        vec4 waterNormal = texelFetch(u_water_normal, px, 0);
        float waterDist = texelFetch(u_water_depth, px, 0).r;
        bool hasWater = waterNormal.a > 0.5 && waterDist > 0.0;
        vec3 inScatter = vec3(0.0);
        float transmit = 1.0;
        if (u.water_params.x > 0.5) {
            if (hasWater) {
                waterFogMarch(
                    u.camera_pos.xyz, rayDir, waterDist, transmit, inScatter
                );
            } else {
                waterFogMarch(
                    u.camera_pos.xyz, rayDir, worldDist, transmit, inScatter
                );
            }
        } else if (hasWater) {
            float path = max(worldDist - waterDist, 0.0);
            vec3 surfacePoint = u.camera_pos.xyz + rayDir * waterDist;
            waterFogMarch(surfacePoint, rayDir, path, transmit, inScatter);
        }
        result = vec4(inScatter, transmit);
    }
    out_color = result;
}
