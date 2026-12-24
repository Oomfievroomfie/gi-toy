#version 460
#extension GL_GOOGLE_include_directive : require

// Probe-debug view 4: draw a small tangent/normal cross at every published
// radiance surfel. Colour is the surfel normal in RGB, so opposite sides of a
// thin surface remain visually distinct.
#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

layout(location = 0) out vec4 v_color;

const float SURFEL_MARKER_LENGTH = 0.06;

void main() {
    uint recordIndex = uint(gl_InstanceIndex);
    uint activeCount = min(
        u_surfel_grid.radiance_surfel_grid[0],
        uint(GI_RADIANCE_SURFEL_CAPACITY)
    );
    if (recordIndex >= activeCount) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_color = vec4(0.0);
        return;
    }
    RadianceSurfel surfel = u_surfel_records.radiance_surfels[recordIndex];
    if (surfel.position.w < 0.0 || surfel.radiance.w <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        v_color = vec4(0.0);
        return;
    }
    vec3 n = normalize(surfel.normal.xyz);
    vec3 reference = abs(n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(reference, n));
    vec3 bitangent = cross(n, tangent);
    vec3 center = surfel.position.xyz + n * 0.025;
    vec3 offset;
    if (gl_VertexIndex < 2) {
        offset = n * (gl_VertexIndex == 0 ? 0.0 : SURFEL_MARKER_LENGTH);
    } else if (gl_VertexIndex < 4) {
        offset = tangent * (gl_VertexIndex == 2
            ? -SURFEL_MARKER_LENGTH : SURFEL_MARKER_LENGTH);
    } else {
        offset = bitangent * (gl_VertexIndex == 4
            ? -SURFEL_MARKER_LENGTH : SURFEL_MARKER_LENGTH);
    }
    gl_Position = u.view_proj * vec4(center + offset, 1.0);
    v_color = vec4(n * 0.5 + 0.5, 1.0);
}
