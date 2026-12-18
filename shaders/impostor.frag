#version 460

layout(set = 0, binding = 0) uniform sampler2DArray u_atlas;

layout(location = 0) in vec3 v_uv_layer;
layout(location = 1) in float v_depth_raw;
layout(location = 2) in vec3 v_normal;

layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_depth;
layout(location = 2) out vec4 out_normal;

void main() {
    vec3 albedo = texture(u_atlas, v_uv_layer).rgb;
    out_color = vec4(albedo, 1.0);
    // 0 marks uncovered pixels in the depth target. Hits get a small offset so
    // they can never be confused with an empty texel after BC4 compression.
    out_depth = 0.01 + 0.99 * clamp(v_depth_raw, 0.0, 1.0);
    out_normal = vec4(normalize(v_normal) * 0.5 + 0.5, 1.0);
}
