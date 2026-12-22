#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

layout(location = 0) out vec4 v_color;

const float LINK_DEBUG_RADIUS = 4.0;

bool surfelCubeTouchesProbe(vec3 center, ivec3 probeCell, vec3 probePos) {
    float halfSize = GI_SURFEL_CELL * 0.5;
    // A corner probe belongs to the eight surrounding coarse cubes; a middle
    // probe belongs only to its one cube. Outside the y extent the corner
    // lattice's first/last layer is extended.
    bool corner = (probeCell.z & 1) == 0;
    float reach = corner ? GI_SPACING : 1.0;
    float yMin = corner && probeCell.y == 0
        ? -1e30 : probePos.y - reach;
    float yMax = corner && probeCell.y == giCoarseDims().y - 1
        ? 1e30 : probePos.y + reach;
    if (center.y + halfSize <= yMin || center.y - halfSize >= yMax) {
        return false;
    }
    reach += halfSize;
    return abs(center.x - probePos.x) < reach
        && abs(center.z - probePos.z) < reach;
}

void main() {
    uint slot = uint(gl_InstanceIndex);
    uvec2 key = uvec2(
        u_surfels.surfel_words[slot * 2u],
        u_surfels.surfel_words[slot * 2u + 1u]
    );
    if (key.x == 0u || key.y == 0xFFFFFFFFu) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    ivec3 probeCell = ivec3(
        int(key.y & 63u),
        int((key.y >> 13u) & 31u),
        int((key.y >> 6u) & 127u)
    );
    vec3 probePos = giProbePosition(probeCell);
    if (distance(probePos, u.camera_pos.xyz) > LINK_DEBUG_RADIUS) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    uint surfel = key.x - 1u;
    ivec3 q = ivec3(
        int(surfel & 255u),
        int((surfel >> 16u) & 255u),
        int((surfel >> 8u) & 255u)
    );
    int normalCode = int((surfel >> 24u) & 31u);
    if (normalCode >= 13) normalCode += 1;
    vec3 surfelNormal = normalize(vec3(
        float(normalCode % 3 - 1),
        float((normalCode / 3) % 3 - 1),
        float(normalCode / 9 - 1)
    ));
    vec3 surfelCenter = (vec3(q) + vec3(0.5)) * GI_SURFEL_CELL;
    vec3 surfelMarker = surfelCenter + surfelNormal * 0.1;
    if (!surfelCubeTouchesProbe(surfelCenter, probeCell, probePos)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    vec3 pos;
    if (gl_VertexIndex == 0) pos = probePos;
    else if (gl_VertexIndex <= 2) pos = surfelMarker;
    else pos = surfelCenter;
    gl_Position = u.view_proj * vec4(pos, 1.0);
    if (gl_VertexIndex == 0) {
        v_color = vec4(1.0, 0.82, 0.16, 1.0);
    } else if (gl_VertexIndex == 1) {
        v_color = vec4(0.12, 0.8, 1.0, 1.0);
    } else {
        v_color = vec4(1.0, 0.08, 0.08, 1.0);
    }
}
