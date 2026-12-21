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
                pathWaterFogMarch(
                    u.camera_pos.xyz, rayDir, waterDist, ivec2(gl_FragCoord.xy),
                    transmit, inScatter
                );
            } else {
                pathWaterFogMarch(
                    u.camera_pos.xyz, rayDir, worldDist, ivec2(gl_FragCoord.xy),
                    transmit, inScatter
                );
            }
        } else if (hasWater) {
            float path = max(worldDist - waterDist, 0.0);
            vec3 surfacePoint = u.camera_pos.xyz + rayDir * waterDist;
            pathWaterFogMarch(
                surfacePoint, rayDir, path, ivec2(gl_FragCoord.xy),
                transmit, inScatter
            );
        }
        result = vec4(inScatter, transmit);
    }
    out_color = result;
}
