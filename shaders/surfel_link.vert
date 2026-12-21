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

const uint EVEN_CELLS[18] = uint[18](
    0x15554400u, 0x15441400u, 0x15154100u, 0x15545040u, 0x25564510u,
    0x25955450u, 0x15148504u, 0x25558914u, 0x15558214u, 0x19255608u,
    0x09255148u, 0x19665558u, 0x16595441u, 0x16195141u, 0x265A5551u,
    0x16189545u, 0x26599955u, 0x16599255u
);
const uint ODD_CELLS[18] = uint[18](
    0x15151504u, 0x19545504u, 0x25561914u, 0x29955914u, 0x15561454u,
    0x29A59554u, 0x22495851u, 0x12495151u, 0x228A5561u, 0x1A699545u,
    0x16192545u, 0x1A586545u, 0x2AAA9955u, 0x265A2955u, 0x2A996955u,
    0x2A6A9655u, 0x165A2495u, 0x2AA9A595u
);

vec3 surfelCellVertex(uint packed, int index, ivec3 probeCell) {
    uint v = (packed >> (6 * index)) & 63u;
    ivec3 offset = ivec3(
        int(v & 3u) - 1,
        int((v >> 2u) & 3u) - 1,
        int((v >> 4u) & 3u) - 1
    );
    return giProbePosition(probeCell + offset);
}

bool cubeOverlapsPyramid(
    vec3 verts[5], vec3 cubeCenter, float cubeHalf
) {
    float yMin = 1e30;
    float yMax = -1e30;
    int n = int(u.cube_dims.w) - 3; // 5
    for (int i = 0; i < n; i++) {
        yMin = min(yMin, verts[i].y);
        yMax = max(yMax, verts[i].y);
    }
    int lowCount = 0;
    for (int i = 0; i < n; i++) {
        lowCount += int(abs(verts[i].y - yMin) < 1e-5);
    }
    bool lowIsBase = lowCount == 4;
    float baseY = lowIsBase ? yMin : yMax;
    float apexY = lowIsBase ? yMax : yMin;
    float xMin = 1e30;
    float xMax = -1e30;
    float zMin = 1e30;
    float zMax = -1e30;
    for (int i = 0; i < n; i++) {
        if (abs(verts[i].y - baseY) < 1e-5) {
            xMin = min(xMin, verts[i].x);
            xMax = max(xMax, verts[i].x);
            zMin = min(zMin, verts[i].z);
            zMax = max(zMax, verts[i].z);
        }
    }
    float cx = 0.5 * (xMin + xMax);
    float cz = 0.5 * (zMin + zMax);
    float halfX = 0.5 * (xMax - xMin);
    float halfZ = 0.5 * (zMax - zMin);
    float lo = max(cubeCenter.y - cubeHalf, yMin);
    float hi = min(cubeCenter.y + cubeHalf, yMax);
    if (lo > hi) return false;
    float tLo = (lo - apexY) / (baseY - apexY);
    float tHi = (hi - apexY) / (baseY - apexY);
    float t = max(tLo, tHi);
    float dx = max(max(cubeCenter.x - cubeHalf - cx, cx - (cubeCenter.x + cubeHalf)), 0.0);
    float dz = max(max(cubeCenter.z - cubeHalf - cz, cz - (cubeCenter.z + cubeHalf)), 0.0);
    return t > 0.0 && dx <= halfX * t + 1e-5 && dz <= halfZ * t + 1e-5;
}

bool cubeOverlapsTetra(
    vec3 verts[5], vec3 probePos, vec3 cubeCenter, float cubeHalf
) {
    vec3 neighbor = vec3(0.0);
    float oppositeY = 0.0;
    for (int i = 0; i < 4; i++) {
        float dy = verts[i].y - probePos.y;
        if (abs(dy) < 1e-5 && distance(verts[i], probePos) > 1e-4) {
            neighbor = verts[i] - probePos;
        }
        if (abs(dy) > 1.0) {
            oppositeY = dy;
        }
    }
    float signY = oppositeY >= 0.0 ? 1.0 : -1.0;
    bool axisX = abs(neighbor.x) > abs(neighbor.z);
    vec3 center = 0.25 * (verts[0] + verts[1] + verts[2] + verts[3]);
    float du;
    float dv;
    if (axisX) {
        du = max(max(cubeCenter.x - cubeHalf - center.x, center.x - (cubeCenter.x + cubeHalf)), 0.0);
        dv = max(max(cubeCenter.z - cubeHalf - center.z, center.z - (cubeCenter.z + cubeHalf)), 0.0);
    } else {
        du = max(max(cubeCenter.z - cubeHalf - center.z, center.z - (cubeCenter.z + cubeHalf)), 0.0);
        dv = max(max(cubeCenter.x - cubeHalf - center.x, center.x - (cubeCenter.x + cubeHalf)), 0.0);
    }
    float a = (cubeCenter.y - cubeHalf - probePos.y) * signY;
    float b = (cubeCenter.y + cubeHalf - probePos.y) * signY;
    float lo = max(max(min(a, b), -2.0), 2.0 * (du - 1.0));
    float hi = min(min(max(a, b), 0.0), -2.0 * dv);
    return lo <= hi + 1e-5;
}

bool surfelCubeTouchesProbe(vec3 center, ivec3 probeCell, vec3 probePos) {
    float halfSize = GI_SURFEL_CELL * 0.5;
    if (probeCell.y == 0 && center.y - halfSize < probePos.y) {
        return true;
    }
    if (probeCell.y == giDims().y - 1
        && center.y + halfSize >= probePos.y - GI_SPACING * 0.5) {
        return true;
    }
    bool odd = (probeCell.y & 1) != 0;
    for (int i = 0; i < 18; i++) {
        uint packed = odd ? ODD_CELLS[i] : EVEN_CELLS[i];
        vec3 verts[5];
        for (int j = 0; j < 5; j++) {
            verts[j] = surfelCellVertex(packed, j, probeCell);
        }
        bool tetra = all(equal(verts[3], verts[4]));
        if (tetra) {
            if (cubeOverlapsTetra(verts, probePos, center, halfSize)) return true;
        } else {
            if (cubeOverlapsPyramid(verts, center, halfSize)) return true;
        }
    }
    return false;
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
        int((key.y >> 12u) & 31u),
        int((key.y >> 6u) & 63u)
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
