#version 460

// Rasterizes one orthographic view of a metacube's 8^3 voxels. The view basis
// is supplied per view direction via push constants.

layout(push_constant) uniform Push {
    vec4 view_u;
    vec4 view_v;
    vec4 view_n;
} pc;

layout(location = 0) in vec3 in_pos;   // local cube position, 0..8
layout(location = 1) in vec2 in_uv;
layout(location = 2) in float in_layer;
layout(location = 3) in vec3 in_normal;

layout(location = 0) out vec3 v_uv_layer;
layout(location = 1) out float v_depth_raw;
layout(location = 2) out vec3 v_normal;

const float R_BOUND = 6.928203230275509;

void main() {
    vec3 local = in_pos - vec3(4.0);
    // Vulkan's NDC +Y points down the framebuffer. Flip the image Y axis here
    // so that +V (the view's up vector) is stored at the top of the tile,
    // matching the UV convention used by impostorUV() when sampling.
    vec2 ndc = vec2(dot(local, pc.view_u.xyz), -dot(local, pc.view_v.xyz)) / R_BOUND;
    float zraw = 0.5 + dot(local, pc.view_n.xyz) / (2.0 * R_BOUND);
    // Vulkan's NDC depth is [0, 1]; invert so higher (closer to the +n camera)
    // becomes a smaller depth and regular LESS testing keeps the near surface.
    gl_Position = vec4(ndc, 1.0 - zraw, 1.0);
    v_uv_layer = vec3(in_uv, in_layer);
    v_depth_raw = clamp(zraw, 0.0, 1.0);
    v_normal = in_normal;
}
