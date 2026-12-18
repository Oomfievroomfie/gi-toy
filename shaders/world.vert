#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in float in_layer;

layout(location = 0) out vec3 v_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) flat out float v_layer;

void main() {
    gl_Position = u.view_proj * vec4(in_pos, 1.0);
    v_pos = in_pos;
    v_normal = in_normal;
    v_uv = in_uv;
    v_layer = in_layer;
}
