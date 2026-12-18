#version 460
#extension GL_GOOGLE_include_directive : require

// Debug billboard for one metacube: a world-space quad lying in the selected
// selected view's image plane (half-size R_BOUND around the cube centre).
#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec2 in_local; // view-plane coordinate in [-1, 1]
layout(location = 2) in float in_view;

layout(location = 0) out vec3 v_pos;
layout(location = 1) out vec2 v_local;
layout(location = 2) flat out int v_view;

void main() {
    gl_Position = u.view_proj * vec4(in_pos, 1.0);
    v_pos = in_pos;
    v_local = in_local;
    v_view = int(in_view + 0.5);
}
