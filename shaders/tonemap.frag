#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#define NORMAL_ATLAS_BINDING 10
#include "common.glsl"

layout(set = 0, binding = 11) uniform sampler2D u_world_color;
layout(set = 0, binding = 12) uniform sampler2D u_water_color;
layout(set = 0, binding = 15) uniform sampler2D u_world_depth;
layout(set = 0, binding = 16) uniform sampler2D u_water_aux;
layout(set = 0, binding = 17) uniform sampler2D u_water_depth;

layout(location = 0) out vec4 out_color;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec3 world = texelFetch(u_world_color, px, 0).rgb;
    vec4 water = texelFetch(u_water_color, px, 0);
    vec3 col = world;

    if (u.water_params.y > 0.5) {
        float depth = texelFetch(u_world_depth, px, 0).r;
        vec2 uv = vec2(px) / vec2(textureSize(u_world_depth, 0));
        vec4 behind = u.inv_view_proj * vec4(uv * 2.0 - 1.0, depth, 1.0);
        behind /= max(behind.w, 1e-6);
        float worldDist = distance(behind.xyz, u.camera_pos.xyz);
        bool hasWater = water.a > 1e-4;
        float waterDist = texelFetch(u_water_depth, px, 0).r;
        vec3 fogColor = texelFetch(u_water_aux, px, 0).rgb;
        const float WATER_FOG_DENSITY = 0.11;

        if (u.water_params.x > 0.5) {
            // Camera center is inside a water volume. The whole view ray is
            // underwater until it reaches the surface (if visible) or the
            // opaque hit. No global water height is assumed.
            float path = worldDist;
            if (hasWater) {
                path = waterDist;
                col = water.rgb + (1.0 - water.a) * world;
            } else {
                // Submerged terrain without a visible surface pixel: sample
                // the same GI probe field for the blue in-scatter light.
                vec3 n = vec3(0.0, 1.0, 0.0);
                vec3 gi = sampleGiBounce(behind.xyz + n * 0.25, n);
                fogColor = vec3(0.055, 0.20, 0.30)
                    * (gi + u.sun_color.rgb * max(dot(n, normalize(u.sun_dir.xyz)), 0.0) * 0.4);
                fogColor *= u.gi_params.x;
            }
            float transmit = exp(-WATER_FOG_DENSITY * path);
            col = fogColor * (1.0 - transmit) + col * transmit;
        } else if (hasWater) {
            // Camera above water: fog occupies only the opaque path below the
            // visible water surface. The surface's own reflection is untouched;
            // the water-gbuffer color is premultiplied over the fogged world.
            float path = max(worldDist - waterDist, 0.0);
            float transmit = exp(-WATER_FOG_DENSITY * path);
            vec3 fogged = fogColor * (1.0 - transmit) + world * transmit;
            col = water.rgb + (1.0 - water.a) * fogged;
        }
    }

    col = col / (1.0 + col);
    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
    out_color = vec4(col, 1.0);
}
