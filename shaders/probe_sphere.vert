#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

const int PROBE_SPHERE_SEGMENTS = 12;
const float PROBE_SPHERE_RADIUS = 0.025;

void main() {
    ivec3 dims = giDims();
    uint probeIndex = uint(gl_InstanceIndex);
    uint nx = uint(dims.x);
    uint ny = uint(dims.y);
    ivec3 cell = ivec3(
        int(probeIndex % nx),
        int((probeIndex / nx) % ny),
        int(probeIndex / (nx * ny))
    );
    vec3 center = giProbePosition(cell);

    int edge = gl_VertexIndex >> 1;
    int end = gl_VertexIndex & 1;
    int circle = edge / PROBE_SPHERE_SEGMENTS;
    int segment = edge - circle * PROBE_SPHERE_SEGMENTS;
    float angle = 6.283185307179586
        * float(segment + end) / float(PROBE_SPHERE_SEGMENTS);
    float c = cos(angle);
    float s = sin(angle);
    vec3 unit;
    if (circle == 0) {
        unit = vec3(c, s, 0.0);
    } else if (circle == 1) {
        unit = vec3(c, 0.0, s);
    } else {
        unit = vec3(0.0, c, s);
    }

    vec3 pos = center + unit * PROBE_SPHERE_RADIUS;
    gl_Position = u.view_proj * vec4(pos, 1.0);
}
