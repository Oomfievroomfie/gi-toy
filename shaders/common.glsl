// Shared voxel / impostor raytracing and GI sampling code.
//
// Included by the GI compute shaders (compute descriptor layout) and by the
// graphics shaders (graphics descriptor layout). Binding numbers are supplied
// with macros before including this file.

#ifdef RAY_QUERY
#extension GL_EXT_ray_query : require
#endif

#ifndef UBO_BINDING
#define UBO_BINDING 11
#endif
#ifndef BC1_BINDING
#define BC1_BINDING 0
#endif
#ifndef BC4_BINDING
#define BC4_BINDING 1
#endif
#ifndef VOXEL_BINDING
#define VOXEL_BINDING 10
#endif
#ifndef CHUNK_BINDING
#define CHUNK_BINDING 18
#endif
#ifndef ATLAS_BINDING
#define ATLAS_BINDING 12
#endif
#ifndef RAY_ACCEL_BINDING
#define RAY_ACCEL_BINDING 13
#endif
#ifndef RAY_VERTEX_BINDING
#define RAY_VERTEX_BINDING 14
#endif
#ifndef NORMAL_ATLAS_BINDING
#define NORMAL_ATLAS_BINDING 15
#endif
#ifndef SH0_BINDING
#define SH0_BINDING 2
#define SH1_BINDING 3
#define SH2_BINDING 4
#define SH3_BINDING 5
#define SH4_BINDING 19
#define SH5_BINDING 20
#define SH6_BINDING 23
#define SH7_BINDING 24
#endif
#ifndef GI_VIS_BINDING
#define GI_VIS_BINDING 17
#endif

#ifdef FIXED_TRACE_TYPE
#define TRACE_TYPE int(FIXED_TRACE_TYPE)
#else
#define TRACE_TYPE int(u.gi_params.z + 0.5)
#endif

const int CUBE_SIZE = 8;
const int VIEW_COUNT = 34;   // cube faces + edges + vertices, horizontal views split +/-15 deg
const int VIEW_COLS = 17;    // 34 views tiled 17 x 2
const int VIEW_RES = 32;
const int SHADOW_CASCADES = 4;
const float ATLAS_W = 2176.0;
const float ATLAS_H = 64.0;
const float R_BOUND = 6.928203230275509; // half diagonal of an 8^3 cube
const float SH_C0 = 0.28209479177387814;
const float SH_C1 = 0.4886025119029199;
const float SH_IRR1 = 0.32573500793527993; // (2/3) * SH_C1

struct Scene {
    mat4 view_proj;
    mat4 inv_view_proj;
    vec4 camera_pos;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 sky_zenith;
    vec4 sky_horizon;
    vec4 sky_ground;
vec4 gi_params;   // x = exposure, y = lighting mode (0 noGI, 1 GI), z = trace type (0 I, 1 DDA, 2 IX, 3 Raycast), w = water-reflection DDA debug
    ivec4 dims;       // world width, height, depth
    ivec4 cube_dims;  // metacube counts x/y/z, cube size
    vec4 view_n[VIEW_COUNT];
    vec4 view_u[VIEW_COUNT];
    vec4 view_v[VIEW_COUNT];
    mat4 shadow_vp[SHADOW_CASCADES];
    vec4 shadow_splits;  // far view depth of each cascade
    vec4 shadow_params;  // x = render-sun-with-CSM, y = CSM depth-range base, z = lit billboard debug, w = active view count
    uvec4 view_lut[384]; // 6 faces * 32x32 cells, four view-index bytes per u32
    vec4 water_params;   // x = camera center inside water volume, y = water gbuffer valid
};

layout(std140, set = 0, binding = UBO_BINDING) uniform SceneBlock {
    Scene u;
};

const float GI_SPACING = 2.0;
ivec3 giDims() { return ivec3(u.dims.xyz) >> 1; }
// The storage lattice stays rectangular, but alternate horizontal layers are
// displaced by half a grid cell in both x and z. A probe position is always
// derived from its storage cell so updating, visibility, and interpolation
// cannot disagree about the staggered geometry.
vec3 giProbePosition(ivec3 cell) {
    float stagger = float(cell.y & 1);
    // Keep the full grid's half-cell world-space origin. The coarse cell c
    // then corresponds to full-grid cell 2*c, not to the block boundary at
    // (c + 0.5) * GI_SPACING. The staggered axes add half a coarse step.
    return vec3(cell) * GI_SPACING + vec3(0.5)
        + 0.5 * GI_SPACING * stagger * vec3(1.0, 0.0, 1.0);
}

int activeViewCount() {
    return int(u.shadow_params.w + 0.5);
}

// View whose outward normal most opposes a ray direction. Callers with a
// fixed direction (sun shadow rays, a primary GI view ray, one reflection
// ray) can compute this once instead of repeating the 34-view search in
// every metacube the ray visits.
int nearestView(vec3 rayDir) {
    int best = 0;
    float bestDot = -1e9;
    for (int i = 0; i < activeViewCount(); i++) {
        float d = dot(u.view_n[i].xyz, -rayDir);
        if (d > bestDot) {
            bestDot = d;
            best = i;
        }
    }
    return best;
}

// The same nearest-view selection for per-fragment reflection and shadow
// directions, using the CPU-built cube-face table in the UBO. One lookup
// replaces the active view-set dot-product loop on every water pixel.
int viewLookup(vec3 rayDir) {
    vec3 a = abs(rayDir);
    int face;
    vec2 uv;
    if (a.x >= a.y && a.x >= a.z) {
        face = rayDir.x >= 0.0 ? 0 : 1;
        uv = vec2(rayDir.x >= 0.0 ? rayDir.z : -rayDir.z, rayDir.y) / a.x;
    } else if (a.y >= a.z) {
        face = rayDir.y >= 0.0 ? 2 : 3;
        uv = vec2(rayDir.x, rayDir.z) / a.y;
    } else {
        face = rayDir.z >= 0.0 ? 4 : 5;
        uv = vec2(rayDir.z >= 0.0 ? rayDir.x : -rayDir.x, rayDir.y) / a.z;
    }
    ivec2 cell = clamp(ivec2((uv * 0.5 + 0.5) * 32.0), ivec2(0), ivec2(31));
    int index = (face * 32 + cell.y) * 32 + cell.x;
    uint word = u.view_lut[(index >> 2) >> 2][(index >> 2) & 3];
    return int((word >> ((index & 3) * 8)) & 0xffu);
}

layout(set = 0, binding = BC1_BINDING) uniform sampler2DArray u_bc1;
layout(set = 0, binding = BC4_BINDING) uniform sampler2DArray u_bc4;
layout(set = 0, binding = ATLAS_BINDING) uniform sampler2DArray u_atlas;

layout(std430, set = 0, binding = VOXEL_BINDING) readonly buffer VoxelBuffer {
    uint voxel_words[];
} u_voxels;

layout(std430, set = 0, binding = CHUNK_BINDING) readonly buffer ChunkBuffer {
    uint chunk_nonempty[];
} u_chunks;

#ifdef RAY_QUERY
layout(set = 0, binding = RAY_ACCEL_BINDING) uniform accelerationStructureEXT u_ray_accel;
layout(std430, set = 0, binding = RAY_VERTEX_BINDING) readonly buffer RayVertexFloats {
    float ray_vertex_floats[];
} u_ray_vertices;
#endif
#ifdef USE_NORMAL_ATLAS
layout(set = 0, binding = NORMAL_ATLAS_BINDING) uniform sampler2DArray u_bcN;
#endif

// Nine L2 radiance SH coefficients packed across eight RGBA16F probe images.
// gi0.a is the history count and gi1.a is ray-coverage confidence.
layout(set = 0, binding = SH0_BINDING, rgba16f) uniform image3D gi0;
layout(set = 0, binding = SH1_BINDING, rgba16f) uniform image3D gi1;
layout(set = 0, binding = SH2_BINDING, rgba16f) uniform image3D gi2;
layout(set = 0, binding = SH3_BINDING, rgba16f) uniform image3D gi3;
layout(set = 0, binding = SH4_BINDING, rgba16f) uniform image3D gi4;
layout(set = 0, binding = SH5_BINDING, rgba16f) uniform image3D gi5;
layout(set = 0, binding = SH6_BINDING, rgba16f) uniform image3D gi6;
layout(set = 0, binding = SH7_BINDING, rgba16f) uniform image3D gi7;

// Per-probe directional visibility moments on a 16x8 2:1-packed octahedral
// map. This 16x8 resolution exists EXCLUSIVELY for the low-density half grid;
// never use it with the full-density grid, which stays at 8x4.
// The positive and negative hemispheres each occupy one 8x8 square, with their
// poles at the square centres and the equator on the square perimeter. The
// shared edge of the two squares is the +X/+Z equator arc.
const int GI_VIS_W = 16;
const int GI_VIS_H = 8;
layout(set = 0, binding = GI_VIS_BINDING, rg16f) uniform image3D giVis;
#ifdef GI_VIS_DST_BINDING
layout(set = 0, binding = GI_VIS_DST_BINDING, rg16f) uniform image3D giVisDst;
#endif

vec2 giVisibilityUV(vec3 dir) {
    float invL1 = 1.0 / max(abs(dir.x) + abs(dir.y) + abs(dir.z), 1e-6);
    vec2 p = vec2(dir.x, dir.z) * invL1;
    if (dir.y >= 0.0) {
        // Upper hemisphere: its octahedral diamond rotated 45 degrees fills
        // the first square.
        vec2 q = vec2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
        return vec2(q.x * 0.5, q.y);
    }

    // Lower hemisphere: fold to the four corners and rotate. Its four
    // outside triangles are then packed into the second square (left, top,
    // bottom and right quadrants respectively); their common apex is the
    // negative pole.
    vec2 signNotZero = vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    p = (1.0 - abs(p.yx)) * signNotZero;
    vec2 q = vec2(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
    vec2 r;
    if (p.x >= 0.0 && p.y >= 0.0) {
        r = q;
    } else if (p.x >= 0.0) {
        r = vec2(q.x + 1.0, 2.0 - q.y);
    } else if (p.y >= 0.0) {
        r = vec2(q.x + 1.0, -q.y);
    } else {
        r = vec2(q.x + 2.0, q.y);
    }
    return vec2(r.x * 0.5, r.y);
}

// Both hemisphere squares represent their equator on all four sides, with the
// same parameter direction along each side. Across the top or bottom, the
// other hemisphere is therefore the same x shifted by half the atlas width.
// The outer left/right edges are one more copy of the same equator arc and
// wrap periodically.
ivec2 giVisibilityWrap(ivec2 t) {
    if (t.x < 0) t.x += GI_VIS_W;
    if (t.x >= GI_VIS_W) t.x -= GI_VIS_W;
    if (t.y < 0) {
        t.y = 0;
        t.x += GI_VIS_W / 2;
        if (t.x >= GI_VIS_W) t.x -= GI_VIS_W;
    } else if (t.y >= GI_VIS_H) {
        t.y = GI_VIS_H - 1;
        t.x += GI_VIS_W / 2;
        if (t.x >= GI_VIS_W) t.x -= GI_VIS_W;
    }
    return t;
}

// Deterministic equal-weight spherical quadrature for DDA/Raycast probe rays.
// A Fibonacci lattice is nearly equal-area and has zero first moment, so
// directional light is not biased toward the sunlit part of the floor.
vec3 giUniformProbeDirection(int index, int count) {
    float y = 1.0 - (2.0 * float(index) + 1.0) / float(count);
    float radius = sqrt(max(0.0, 1.0 - y * y));
    float phi = float(index) * 2.399963229728653;
    return vec3(radius * cos(phi), y, radius * sin(phi));
}

float giChebyshevVisibility(vec2 moments, float dist) {
    float mean = moments.x;
    if (mean <= 0.0) return 1.0;
    float variance = max(moments.y - mean * mean, 1e-4);
    float deltaDepth = dist - mean;
    if (deltaDepth <= 0.0) return 1.0;
    float cheb = variance / (variance + deltaDepth * deltaDepth);
    return cheb * cheb;
}

float giProbeVisibility(ivec3 cell, vec3 point) {
    vec3 delta = point - giProbePosition(cell);
    float dist = length(delta);
    if (dist < 1e-4) return 1.0;
    vec2 uv = giVisibilityUV(delta / dist);
    vec2 texel = vec2(uv.x * float(GI_VIS_W), uv.y * float(GI_VIS_H)) - 0.5;
    ivec2 lo = ivec2(floor(texel));
    vec2 blend = texel - vec2(lo);
    ivec3 origin = ivec3(cell.x * GI_VIS_W, cell.y * GI_VIS_H, cell.z);
    vec2 m00 = imageLoad(giVis, origin + ivec3(giVisibilityWrap(lo), 0)).rg;
    vec2 m10 = imageLoad(giVis, origin + ivec3(giVisibilityWrap(ivec2(lo.x + 1, lo.y)), 0)).rg;
    vec2 m01 = imageLoad(giVis, origin + ivec3(giVisibilityWrap(ivec2(lo.x, lo.y + 1)), 0)).rg;
    vec2 m11 = imageLoad(giVis, origin + ivec3(giVisibilityWrap(lo + ivec2(1)), 0)).rg;
    vec2 moments = mix(mix(m00, m10, blend.x), mix(m01, m11, blend.x), blend.y);
    float visibility = giChebyshevVisibility(moments, dist);
    // Do not let an under-sampled moment map act as a hard occluder. Shrink
    // its visibility toward 1 in proportion to the probe's observed ray
    // coverage; fully covered probes keep the unmodified Chebyshev result.
    float coverage = clamp(imageLoad(gi1, cell).a, 0.0, 1.0);
    return mix(1.0, visibility, coverage);
}

struct Hit {
    vec3 pos;
    vec3 normal;       // estimated surface normal (depth gradient or voxel face)
    vec3 albedo;
    float t;
    bool backface;     // Raycast only: crossed the primitive from its back side
};

int voxelAt(ivec3 c) {
    ivec3 dims = u.dims.xyz;
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, dims))) {
        return 0;
    }
    int idx = c.x + dims.x * (c.y + dims.y * c.z);
    uint word = u_voxels.voxel_words[idx >> 2];
    return int((word >> ((idx & 3) * 8)) & 255u);
}

// One u32 flag per metacube in the chunk lattice. This is scene-content
// existence, independent of voxels: both the voxel world and the triangle
// mesh world derive it from the geometry stored for each chunk.
int chunkNonEmpty(ivec3 c) {
    ivec3 cd = u.cube_dims.xyz;
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, cd))) {
        return 0;
    }
    uint index = uint(c.x + cd.x * (c.y + cd.y * c.z));
    return int(u_chunks.chunk_nonempty[index] & 1u);
}

// Per-cell scalar cuts appended after the chunk flags as f32 bit patterns.
// Texture array layer for a block and face index (+X,-X,+Y,-Y,+Z,-Z).
int blockLayer(int block, int face) {
    if (block == 1) { // grass
        if (face == 2) return 0;
        if (face == 3) return 2;
        return 1;
    }
    if (block == 2) return 2; // dirt
    if (block == 3) return 3; // stone
    if (block == 4) return 4; // sand
    if (block == 5) return 5; // snow
    if (block == 6) return (face == 2 || face == 3) ? 7 : 6; // log
    if (block == 7) return 8; // leaves
    if (block == 8) return 9; // bedrock
    return 0;
}

// Texture UV on a voxel face, matching the mesh corner table.
vec2 faceUV(vec3 fpos, int face) {
    vec3 f = fract(fpos);
    if (face == 0) return vec2(f.z, 1.0 - f.y);          // +X
    if (face == 1) return vec2(1.0 - f.z, 1.0 - f.y);    // -X
    if (face == 2) return vec2(f.x, f.z);                // +Y
    if (face == 3) return vec2(f.x, f.z);                // -Y
    if (face == 4) return vec2(1.0 - f.x, 1.0 - f.y);    // +Z
    return vec2(f.x, 1.0 - f.y);                         // -Z
}

vec3 skyRadiance(vec3 d) {
    float up = clamp(d.y, 0.0, 1.0);
    vec3 sky = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, pow(up, 0.45));
    return mix(sky, u.sky_ground.rgb, clamp(-d.y * 2.0, 0.0, 1.0));
}

vec3 hemisphereAmbient(vec3 n) {
    vec3 sky_ambient = vec3(0.36, 0.44, 0.56);
    vec3 ground_ambient = vec3(0.18, 0.16, 0.14);
    return mix(ground_ambient, sky_ambient, 0.5 + 0.5 * n.y);
}

// ---------------------------------------------------------------------------
// Intra-cube voxel DDA (used for rays that start inside a metacube and as the
// exact fallback where the impostor views cannot represent the geometry).
// ---------------------------------------------------------------------------
bool ddaVoxels(ivec3 cube, float tStart, float tEnd, vec3 origin, vec3 dir, out Hit hit) {
    ivec3 cmin = cube * CUBE_SIZE;
    ivec3 cmax = cmin + CUBE_SIZE;
    vec3 p = origin + dir * (tStart + 1e-4);
    ivec3 v = clamp(ivec3(floor(p)), cmin, cmax - ivec3(1));
    ivec3 stepv = ivec3(sign(dir));

    vec3 tMax;
    vec3 tDelta;
    for (int a = 0; a < int(u.cube_dims.w) - 5; a++) {
        if (abs(dir[a]) > 1e-7) {
            float boundary = float(v[a] + (stepv[a] > 0 ? 1 : 0));
            tMax[a] = (boundary - origin[a]) / dir[a];
            tDelta[a] = 1.0 / abs(dir[a]);
        } else {
            tMax[a] = 1e30;
            tDelta[a] = 1e30;
        }
    }

    float tCur = tStart;
    int lastAxis = -1;
    int maxSteps = u.cube_dims.w * 6;
    for (int i = 0; i < maxSteps; i++) {
        int block = voxelAt(v);
        if (block != 0) {
            vec3 n;
            int face;
            if (lastAxis < 0) {
                // Origin started inside geometry; this normally only happens
                // for shadow rays after a bad offset. Pick the facing side.
                n = -normalize(dir);
                vec3 an = abs(n);
                if (an.x >= an.y && an.x >= an.z) {
                    face = n.x > 0.0 ? 0 : 1;
                } else if (an.y >= an.z) {
                    face = n.y > 0.0 ? 2 : 3;
                } else {
                    face = n.z > 0.0 ? 4 : 5;
                }
            } else {
                n = vec3(0.0);
                n[lastAxis] = -float(stepv[lastAxis]);
                face = lastAxis * 2 + (stepv[lastAxis] > 0 ? 1 : 0);
            }
            hit.t = tCur;
            hit.pos = origin + dir * tCur;
            hit.normal = n;
            int layer = blockLayer(block, face);
            hit.albedo = textureLod(u_atlas, vec3(faceUV(hit.pos, face), float(layer)), 0.0).rgb;
            return true;
        }

        int axis = 0;
        if (tMax[1] < tMax[axis]) axis = 1;
        if (tMax[2] < tMax[axis]) axis = 2;
        float tNext = tMax[axis];
        if (tNext > tEnd + 1e-4) {
            break;
        }
        v[axis] += stepv[axis];
        if (v[axis] < cmin[axis] || v[axis] >= cmax[axis]) {
            break;
        }
        tCur = tNext;
        tMax[axis] += tDelta[axis];
        lastAxis = axis;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Impostor sampling: choose one of the active views from the ray's absolute direction,
// project the ray/entry point into that view and read one texel of the BC1
// color and BC4 depth atlases. Each view set is tiled 17 columns by 2 rows
// in a 544x64 panel; the 34-view, 26-view, Tammes 16-view and Tammes 32-view
// sets sit side by side.
// ---------------------------------------------------------------------------
vec2 impostorUV(int view, float un, float vn) {
    int count = activeViewCount();
    float panelOffset = count == 26 ? float(VIEW_COLS)
        : (count == 16 ? float(VIEW_COLS * 2)
        : (count == 32 ? float(VIEW_COLS * 3) : 0.0));
    vec2 tile = vec2(float(view % VIEW_COLS) + panelOffset, float(view / VIEW_COLS));
    float half_res = 0.5 * float(VIEW_RES);
    vec2 px = vec2((un + 1.0) * half_res, (1.0 - vn) * half_res);
    px = clamp(px, vec2(0.0), vec2(float(VIEW_RES) - 0.001));
    return (tile * float(VIEW_RES) + px) / vec2(ATLAS_W, ATLAS_H);
}

ivec2 impostorLocal(float un, float vn) {
    vec2 px = vec2((un + 1.0) * 0.5 * float(VIEW_RES), (1.0 - vn) * 0.5 * float(VIEW_RES));
    px = clamp(px, vec2(0.0), vec2(float(VIEW_RES) - 0.001));
    return ivec2(px);
}

ivec2 impostorTileOrigin(int view) {
    int col = view % VIEW_COLS;
    int row = view / VIEW_COLS;
    int count = activeViewCount();
    if (count == 26) {
        col += VIEW_COLS;
    } else if (count == 16) {
        col += VIEW_COLS * 2;
    } else if (count == 32) {
        col += VIEW_COLS * 3;
    }
    return ivec2(col, row) * VIEW_RES;
}

float impostorDepth(int view, int layer, float un, float vn) {
    ivec2 local = impostorLocal(un, vn);
    return texelFetch(u_bc4, ivec3(impostorTileOrigin(view) + local, layer), 0).r;
}

vec3 impostorColor(int view, int layer, float un, float vn) {
    ivec2 local = impostorLocal(un, vn);
    return texelFetch(u_bc1, ivec3(impostorTileOrigin(view) + local, layer), 0).rgb;
}

vec4 impostorRGBA(int view, int layer, float un, float vn) {
    ivec2 local = impostorLocal(un, vn);
    return texelFetch(u_bc1, ivec3(impostorTileOrigin(view) + local, layer), 0);
}

// BC1 alpha is the coverage cutout: 0 means the texel is empty and its BC4
// depth was filled from a neighbor only to keep the depth block well-behaved.
float impostorAlpha(int view, int layer, float un, float vn) {
    ivec2 local = impostorLocal(un, vn);
    return texelFetch(u_bc1, ivec3(impostorTileOrigin(view) + local, layer), 0).a;
}

float depthToZ(float depth) {
    float zraw = (depth - 0.01) / 0.99;
    return (zraw * 2.0 - 1.0) * R_BOUND;
}

bool traceImpostor(ivec3 cube, vec3 origin, vec3 dir, float tStart, float tEnd, bool insideOrigin, int viewHint, bool alignedHint, vec2 texelJitter, out Hit hit) {
    // Per-metacube existence quick-out: an absent metacube has no impostor
    // atlas layer containing geometry, so there is nothing to trace.
    if (chunkNonEmpty(cube) == 0) {
        return false;
    }
    vec3 center = (vec3(cube) + 0.5) * float(CUBE_SIZE);
    vec3 p0 = origin + dir * tStart;
    vec3 local = p0 - center;

    // Pick the cube face/edge/vertex view looking most directly into the ray.
    // For view-aligned GI rays the caller supplies the exact view index.
    int best = viewHint;
    bool viewAligned = alignedHint;
    if (best < 0) {
        best = 0;
        float bestDot = -1e9;
        for (int i = 0; i < activeViewCount(); i++) {
            float d = dot(u.view_n[i].xyz, -dir);
            if (d > bestDot) {
                bestDot = d;
                best = i;
            }
        }
        viewAligned = bestDot > 0.9999;
    }

    vec3 n = u.view_n[best].xyz;
    vec3 U = u.view_u[best].xyz;
    vec3 V = u.view_v[best].xyz;
    float un = dot(local, U) / R_BOUND;
    float vn = dot(local, V) / R_BOUND;
    un += texelJitter.x;
    vn += texelJitter.y;
    float zEntry = dot(local, n);
    float dn = dot(dir, n);
    if (dn > -1e-5) {
        return false;
    }

    ivec3 cd = u.cube_dims.xyz;
    int layer = cube.x + cd.x * (cube.y + cd.y * cube.z);

    // View-aligned ("cuboid") rays are already exact orthographic rays for
    // this view, so they need no reprojection step and an empty texel is a
    // plain miss. Non-aligned rays are handled below.
    if (viewAligned && impostorAlpha(best, layer, un, vn) <= 0.5) {
        return false;
    }
    // Empty texels carry depth inherited from a non-empty neighbor. Use that
    // filled depth to reproject the lookup before testing the cutout, moving
    // the cutout edge together with the depth field.
    float depth = impostorDepth(best, layer, un, vn);
    float zHit = depthToZ(depth);
    float t = tStart + (zHit - zEntry) / dn;

    // Single-step displacement (angle compensation, not iterative parallax):
    // the first depth sample estimates where along the actual ray the surface
    // lies. Move the lookup footprint to the ray's projected position at that
    // depth and take the final sample there. This removes most of the error
    // between the ray direction and the chosen view axis. The cutout is also
    // tested at the displaced position so empty/populated edges move together.
    // Keep this acceptance window tight: widening it lets far-away impostor
    // hits act as occluders outside their cube, causing cell-border artifacts.
    // The depth codec (BC4) is responsible for keeping the stored depth close
    // enough to the true surface that genuine hits stay inside this window.
    // Origin-cube impostor hits are accepted up to this far behind the ray
    // start. Keep it below the 0.6 normal bias: 1.05 treated GI points just
    // above a hillside as hits on the surface behind them, producing false
    // grazing-sun shadows.
    const float EARLY_TOLERANCE = 0.35;
    const float LATE_TOLERANCE = 1.05;
    float earlyTol = EARLY_TOLERANCE;
    float lateTol = LATE_TOLERANCE;
    float along = t - tStart;
    bool immediateBlock = false;
    if (insideOrigin && t < tStart - earlyTol) {
        // The view behind the origin is blocked by a surface that lies behind
        // the origin along the ray. Check the opposite view's depth at the
        // point to see whether the point can nevertheless reach outside the
        // cube in the ray direction.
        int opposite;
        if (viewHint >= 0) {
            opposite = int(u.view_u[viewHint].w + 0.5);
        } else {
            opposite = 0;
            float oppositeDot = -1e9;
            for (int i = 0; i < activeViewCount(); i++) {
                float d = dot(u.view_n[i].xyz, dir);
                if (d > oppositeDot) {
                    oppositeDot = d;
                    opposite = i;
                }
            }
        }
        vec3 oppositeN = u.view_n[opposite].xyz;
        vec3 oppositeU = u.view_u[opposite].xyz;
        vec3 oppositeV = u.view_v[opposite].xyz;
        float oppositeUn = dot(local, oppositeU) / R_BOUND;
        float oppositeVn = dot(local, oppositeV) / R_BOUND;
        if (impostorAlpha(opposite, layer, oppositeUn, oppositeVn) > 0.5) {
            float oppositeZ = depthToZ(impostorDepth(opposite, layer, oppositeUn, oppositeVn));
            float pointZ = dot(local, oppositeN);
            if (oppositeZ > pointZ + 0.05) {
                // There is solid between the point and the outside along the
                // ray direction: block the ray at the origin (basic same-cell
                // IX approximation for mostly-infilled cubes).
                t = tStart;
                along = 0.0;
                immediateBlock = true;
            }
        }
    }
    if (!viewAligned && !immediateBlock
        && along > 0.0
        && t <= tEnd + lateTol) {
        float un1 = un + dot(dir, U) * along / R_BOUND;
        float vn1 = vn + dot(dir, V) * along / R_BOUND;
        if (impostorAlpha(best, layer, un1, vn1) <= 0.5) {
            // The reprojected lookup is outside the moved cutout edge: miss.
            return false;
        }
        float depth1 = impostorDepth(best, layer, un1, vn1);
        float zHit1 = depthToZ(depth1);
        float t1 = tStart + (zHit1 - zEntry) / dn;
        if (t1 >= tStart - earlyTol && t1 <= tEnd + lateTol) {
            un = un1;
            vn = vn1;
            depth = depth1;
            zHit = zHit1;
            t = t1;
        }
    }

    // A slight negative error can happen at the entry face because the view is
    // not exactly parallel to the ray. Anything farther in front is a miss.
    if (t < tStart - earlyTol || t > tEnd + lateTol) {
        return false;
    }
    t = clamp(t, tStart, tEnd);
    un = clamp(un, -1.0, 1.0);
    vn = clamp(vn, -1.0, 1.0);
    ivec2 localTexel = impostorLocal(un, vn);
    ivec2 tileOrigin = impostorTileOrigin(best);
    vec4 finalTexel = texelFetch(u_bc1, ivec3(tileOrigin + localTexel, layer), 0);
    if (finalTexel.a <= 0.5) {
        return false;
    }
    vec3 color = finalTexel.rgb;

    vec3 nrm;
#ifdef USE_NORMAL_ATLAS
    vec3 encodedNormal = texelFetch(
        u_bcN,
        ivec3(tileOrigin + localTexel, layer),
        0
    ).rgb;
    nrm = normalize(encodedNormal * 2.0 - 1.0);
#else
    // Reconstruct a shading normal from the depth gradient of the view.
    ivec2 maxLocal = ivec2(VIEW_RES - 1);
    ivec3 leftCoord = ivec3(tileOrigin + clamp(localTexel + ivec2(-1, 0), ivec2(0), maxLocal), layer);
    ivec3 rightCoord = ivec3(tileOrigin + clamp(localTexel + ivec2(1, 0), ivec2(0), maxLocal), layer);
    ivec3 downCoord = ivec3(tileOrigin + clamp(localTexel + ivec2(0, 1), ivec2(0), maxLocal), layer);
    ivec3 upCoord = ivec3(tileOrigin + clamp(localTexel + ivec2(0, -1), ivec2(0), maxLocal), layer);
    float zL = depthToZ(texelFetch(u_bc4, leftCoord, 0).r);
    float zR = depthToZ(texelFetch(u_bc4, rightCoord, 0).r);
    float zD = depthToZ(texelFetch(u_bc4, downCoord, 0).r);
    float zU = depthToZ(texelFetch(u_bc4, upCoord, 0).r);
    const float du = 2.0 / 32.0;
    float dzdu = (zR - zL) / (2.0 * R_BOUND * du);
    float dzdv = (zU - zD) / (2.0 * R_BOUND * du);
    nrm = normalize(n - dzdu * U - dzdv * V);
#endif

    hit.pos = origin + dir * t;
    hit.normal = nrm;
    hit.albedo = color;
    hit.t = t;
    return true;
}

// ---------------------------------------------------------------------------
// Pure-DDA debug fallback: exact voxel traversal through the entire world, with
// no impostors. This is the ground-truth reference for checking GI/sun-shadow
// light leaks. It is selected at runtime by gi_params.z == 1 (DDA trace type).
// ---------------------------------------------------------------------------
bool ddaWorld(vec3 origin, vec3 dir, float maxDist, out Hit hit) {
    hit.pos = origin;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.albedo = vec3(0.0);
    hit.t = 0.0;
    hit.backface = false;

    ivec3 dims = u.dims.xyz;
    ivec3 v = ivec3(floor(origin + dir * 1e-4));
    if (any(lessThan(v, ivec3(0))) || any(greaterThanEqual(v, dims))) {
        return false;
    }
    ivec3 stepv = ivec3(sign(dir));
    vec3 tMax;
    vec3 tDelta;
    for (int a = 0; a < int(u.cube_dims.w) - 5; a++) {
        if (abs(dir[a]) > 1e-7) {
            float boundary = float(v[a] + (stepv[a] > 0 ? 1 : 0));
            tMax[a] = (boundary - origin[a]) / dir[a];
            tDelta[a] = 1.0 / abs(dir[a]);
        } else {
            tMax[a] = 1e30;
            tDelta[a] = 1e30;
        }
    }

    float tCur = 0.0;
    int lastAxis = -1;
    int maxSteps = u.dims.x + u.dims.y + u.dims.z;
    for (int i = 0; i < maxSteps; i++) {
        ivec3 chunk = v / CUBE_SIZE;
        if (chunkNonEmpty(chunk) == 0) {
            // Quick-out for an empty 8x8x8 metacube: jump to its exit instead
            // of visiting every empty voxel along the way.
            int skipAxis = 0;
            float tSkip = 1e30;
            for (int a = 0; a < int(u.cube_dims.w) - 5; a++) {
                float boundary;
                if (stepv[a] > 0) {
                    boundary = float((chunk[a] + 1) * CUBE_SIZE);
                } else if (stepv[a] < 0) {
                    boundary = float(chunk[a] * CUBE_SIZE);
                } else {
                    continue;
                }
                float tb = (boundary - origin[a]) / dir[a];
                if (tb < tSkip) {
                    tSkip = tb;
                    skipAxis = a;
                }
            }
            if (tSkip > maxDist) {
                break;
            }
            v = ivec3(floor(origin + dir * (tSkip + 1e-4)));
            if (any(lessThan(v, ivec3(0))) || any(greaterThanEqual(v, dims))) {
                return false;
            }
            tCur = tSkip;
            for (int a = 0; a < int(u.cube_dims.w) - 5; a++) {
                if (abs(dir[a]) > 1e-7) {
                    float boundary = float(v[a] + (stepv[a] > 0 ? 1 : 0));
                    tMax[a] = (boundary - origin[a]) / dir[a];
                    tDelta[a] = 1.0 / abs(dir[a]);
                } else {
                    tMax[a] = 1e30;
                    tDelta[a] = 1e30;
                }
            }
            lastAxis = skipAxis;
            continue;
        }
        int block = voxelAt(v);
        if (block != 0) {
            vec3 n;
            int face;
            if (lastAxis < 0) {
                n = -normalize(dir);
                vec3 an = abs(n);
                if (an.x >= an.y && an.x >= an.z) {
                    face = n.x > 0.0 ? 0 : 1;
                } else if (an.y >= an.z) {
                    face = n.y > 0.0 ? 2 : 3;
                } else {
                    face = n.z > 0.0 ? 4 : 5;
                }
            } else {
                n = vec3(0.0);
                n[lastAxis] = -float(stepv[lastAxis]);
                face = lastAxis * 2 + (stepv[lastAxis] > 0 ? 1 : 0);
            }
            hit.t = tCur;
            hit.pos = origin + dir * tCur;
            hit.normal = n;
            int layer = blockLayer(block, face);
            hit.albedo = textureLod(u_atlas, vec3(faceUV(hit.pos, face), float(layer)), 0.0).rgb;
            return true;
        }

        int axis = 0;
        if (tMax[1] < tMax[axis]) axis = 1;
        if (tMax[2] < tMax[axis]) axis = 2;
        float tNext = tMax[axis];
        if (tNext > maxDist) {
            break;
        }
        v[axis] += stepv[axis];
        if (v[axis] < 0 || v[axis] >= dims[axis]) {
            return false;
        }
        tCur = tNext;
        tMax[axis] += tDelta[axis];
        lastAxis = axis;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Hardware ray-query reference path. It traverses a TLAS over the same opaque
// world triangle mesh that CSM renders: exact triangle intersections, no
// voxel DDA and no impostors.
// ---------------------------------------------------------------------------
#ifdef RAY_QUERY
vec3 rayVertexPos(int i) {
    int b = i * 9;
    return vec3(
        u_ray_vertices.ray_vertex_floats[b],
        u_ray_vertices.ray_vertex_floats[b + 1],
        u_ray_vertices.ray_vertex_floats[b + 2]
    );
}

vec3 rayVertexNormal(int i) {
    int b = i * 9 + 3;
    return vec3(
        u_ray_vertices.ray_vertex_floats[b],
        u_ray_vertices.ray_vertex_floats[b + 1],
        u_ray_vertices.ray_vertex_floats[b + 2]
    );
}

bool raycastWorld(vec3 origin, vec3 dir, float maxDist, out Hit hit) {
    hit.pos = origin;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.albedo = vec3(0.0);
    hit.t = 0.0;
    hit.backface = false;
    rayQueryEXT q;
    rayQueryInitializeEXT(
        q,
        u_ray_accel,
        gl_RayFlagsOpaqueEXT,
        0xff,
        origin,
        0.0,
        dir,
        maxDist
    );
    while (rayQueryProceedEXT(q)) {}
    if (rayQueryGetIntersectionTypeEXT(q, true)
        != gl_RayQueryCommittedIntersectionTriangleEXT) {
        return false;
    }
    float t = rayQueryGetIntersectionTEXT(q, true);
    int prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, true);
    vec2 bary = rayQueryGetIntersectionBarycentricsEXT(q, true);
    float w0 = 1.0 - bary.x - bary.y;
    int v0 = prim * 3;
    int v1 = v0 + 1;
    int v2 = v0 + 2;
    hit.pos = origin + dir * t;
    hit.normal = normalize(
        rayVertexNormal(v0) * w0
        + rayVertexNormal(v1) * bary.x
        + rayVertexNormal(v2) * bary.y
    );
    int u0 = v0 * 9 + 6;
    int u1 = v1 * 9 + 6;
    int u2 = v2 * 9 + 6;
    vec2 uv = vec2(
        u_ray_vertices.ray_vertex_floats[u0] * w0
            + u_ray_vertices.ray_vertex_floats[u1] * bary.x
            + u_ray_vertices.ray_vertex_floats[u2] * bary.y,
        u_ray_vertices.ray_vertex_floats[u0 + 1] * w0
            + u_ray_vertices.ray_vertex_floats[u1 + 1] * bary.x
            + u_ray_vertices.ray_vertex_floats[u2 + 1] * bary.y
    );
    float layer = u_ray_vertices.ray_vertex_floats[v0 * 9 + 8] * w0
        + u_ray_vertices.ray_vertex_floats[v1 * 9 + 8] * bary.x
        + u_ray_vertices.ray_vertex_floats[v2 * 9 + 8] * bary.y;
    hit.albedo = textureLod(u_atlas, vec3(uv, layer), 0.0).rgb;
    hit.t = t;
    hit.backface = !rayQueryGetIntersectionFrontFaceEXT(q, true);
    return true;
}
#endif

// ---------------------------------------------------------------------------
// Scene trace used for GI and sun shadows. gi_params.z selects the trace type:
//   0 = I  (hybrid: exact DDA inside the origin cube, impostors after that)
//   1 = DDA (pure voxel traversal for the whole ray, debug reference)
//   2 = IX (impostor views for every cube, including the origin cube)
//   3 = hardware ray query over the opaque triangle mesh (DDA-like exact path)
// ---------------------------------------------------------------------------
bool traceSceneHintJitter(vec3 origin, vec3 dir, float maxDist, int viewHint, bool alignedHint, vec2 texelJitter, out Hit hit) {
    hit.pos = origin;
    hit.normal = vec3(0.0, 1.0, 0.0);
    hit.albedo = vec3(0.0);
    hit.t = 0.0;
    hit.backface = false;

    int traceType = TRACE_TYPE;
#ifdef RAY_QUERY
    if (traceType == 3) {
        return raycastWorld(origin, dir, maxDist, hit);
    }
#else
    if (traceType == 3) {
        return false;
    }
#endif
    if (traceType == 1) {
        return ddaWorld(origin, dir, maxDist, hit);
    }

    ivec3 cd = u.cube_dims.xyz;
    ivec3 c = ivec3(floor(origin / float(CUBE_SIZE)));
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, cd))) {
        return false;
    }

    ivec3 stepc = ivec3(sign(dir));
    vec3 tMaxC;
    vec3 tDeltaC;
    for (int a = 0; a < int(u.cube_dims.w) - 5; a++) {
        if (abs(dir[a]) > 1e-7) {
            int boundary = (c[a] + (stepc[a] > 0 ? 1 : 0)) * CUBE_SIZE;
            tMaxC[a] = (float(boundary) - origin[a]) / dir[a];
            tDeltaC[a] = float(CUBE_SIZE) / abs(dir[a]);
        } else {
            tMaxC[a] = 1e30;
            tDeltaC[a] = 1e30;
        }
    }

    // 1. Origin metacube: exact DDA for the hybrid mode, the cube's own
    // impostor views for IX.
    float tExit = min(tMaxC.x, min(tMaxC.y, tMaxC.z));
    float firstEnd = min(tExit, maxDist);
    if (firstEnd > 1e-5) {
        if (traceType == 2) {
            if (traceImpostor(c, origin, dir, 1e-4, firstEnd, true, viewHint, alignedHint, texelJitter, hit)) {
                return true;
            }
        } else {
            if (ddaVoxels(c, 0.0, firstEnd, origin, dir, hit)) {
                return true;
            }
        }
    }
    if (tExit >= maxDist) {
        return false;
    }

    // 2. For every following metacube test its impostor views.
    int maxCells = u.cube_dims.x + u.cube_dims.y + u.cube_dims.z;
    for (int i = 0; i < maxCells; i++) {
        int axis = 0;
        if (tMaxC[1] < tMaxC[axis]) axis = 1;
        if (tMaxC[2] < tMaxC[axis]) axis = 2;
        c[axis] += stepc[axis];
        if (c[axis] < 0 || c[axis] >= cd[axis]) {
            return false;
        }
        tMaxC[axis] += tDeltaC[axis];
        float tEnter = tExit;
        tExit = min(tMaxC.x, min(tMaxC.y, tMaxC.z));
        if (tEnter > maxDist) {
            return false;
        }
        float tLeave = min(tExit, maxDist);
        float tStart = tEnter + 1e-4;
        if (tStart < tLeave) {
            if (traceImpostor(c, origin, dir, tStart, tLeave, false, viewHint, alignedHint, texelJitter, hit)) {
                return true;
            }
        }
        if (tExit >= maxDist) {
            return false;
        }
    }
    return false;
}

bool traceSceneHint(vec3 origin, vec3 dir, float maxDist, int viewHint, bool alignedHint, out Hit hit) {
    return traceSceneHintJitter(
        origin, dir, maxDist, viewHint, alignedHint, vec2(0.0), hit
    );
}

bool traceScene(vec3 origin, vec3 dir, float maxDist, out Hit hit) {
    return traceSceneHint(origin, dir, maxDist, -1, false, hit);
}

// ---------------------------------------------------------------------------
// Interpolation on the staggered probe lattice. Alternate y layers are offset
// by half a cell in x and z, so the regular-grid trilinear cube no longer
// matches the sample neighbourhood. In coordinates local to one slab, lower
// probes sit at integer (a,b) and upper probes at (a+1/2,b+1/2).
//
// Each slab is tiled by:
//   * upward square pyramids: a lower-layer square with an upper probe as apex;
//   * inverted square pyramids: a lower probe as apex with an upper-layer
//     square as base; and
//   * two edge tetrahedra per cell, filling the corridors left between those
//     pyramids (the two pyramid families alone cover only 2/3 of the slab).
//
// The two five-node pyramid types use barycentric subdivision about the mean
// of their five nodes. The separate gap cells are four-node tetrahedra with
// ordinary barycentric coordinates. Together these closed cells form a
// conforming Delaunay partition: weights are nonnegative, sum to one, and
// reproduce every probe position exactly. Up to six probes contribute to a
// sample. Outside the y extent, the nearest layer is sampled bilinearly.
// ---------------------------------------------------------------------------
// Closed-form barycentric weights for the six tetrahedral cones around the
// pyramid centroid. Keeping these as scalar expressions avoids compiling the
// generic 3D matrix inversions and indexed arrays into every consumer shader.
void giPyramidBarycentric(vec3 q, bool inverted, out float result[5]) {
    float x = q.x;
    float y = q.y;
    float z = inverted ? 1.0 - q.z : q.z;
    if (z >= 0.0 && z <= 1.0
        && 0.5 - x - 2.5 * z >= -1e-5
        && x - y >= -1e-5
        && 0.5 + y - 2.5 * z >= -1e-5) {
        result[0] = 0.5 - x - 1.5 * z;
        result[1] = x - y + z;
        result[2] = z;
        result[3] = 0.5 + y - 1.5 * z;
        result[4] = z;
    } else if (z >= 0.0 && z <= 1.0
        && 0.5 - y - 2.5 * z >= -1e-5
        && -x + y >= -1e-5
        && 0.5 + x - 2.5 * z >= -1e-5) {
        result[0] = 0.5 - y - 1.5 * z;
        result[1] = z;
        result[2] = -x + y + z;
        result[3] = 0.5 + x - 1.5 * z;
        result[4] = z;
    } else if (-x - y >= -1e-5
        && x - y >= -1e-5
        && -0.25 - 0.5 * y + 1.25 * z >= -1e-5
        && 1.25 + 2.5 * y - 1.25 * z >= -1e-5) {
        result[0] = 0.25 - x - 0.5 * y - 0.25 * z;
        result[1] = 0.25 + x - 0.5 * y - 0.25 * z;
        result[2] = 0.25 + 0.5 * y - 0.25 * z;
        result[3] = result[2];
        result[4] = z;
    } else if (x - y >= -1e-5
        && x + y >= -1e-5
        && -0.25 + 0.5 * x + 1.25 * z >= -1e-5
        && 1.25 - 2.5 * x - 1.25 * z >= -1e-5) {
        result[0] = 0.25 - 0.5 * x - 0.25 * z;
        result[1] = 0.25 + 0.5 * x - y - 0.25 * z;
        result[2] = result[0];
        result[3] = 0.25 + 0.5 * x + y - 0.25 * z;
        result[4] = z;
    } else if (-x + y >= -1e-5
        && x + y >= -1e-5
        && -0.25 + 0.5 * y + 1.25 * z >= -1e-5
        && 1.25 - 2.5 * y - 1.25 * z >= -1e-5) {
        result[0] = 0.25 - 0.5 * y - 0.25 * z;
        result[1] = result[0];
        result[2] = 0.25 - x + 0.5 * y - 0.25 * z;
        result[3] = 0.25 + x + 0.5 * y - 0.25 * z;
        result[4] = z;
    } else {
        // Fifth lateral cone; any remaining boundary roundoff belongs here.
        result[0] = 0.25 - 0.5 * x - y - 0.25 * z;
        result[1] = 0.25 + 0.5 * x - 0.25 * z;
        result[2] = 0.25 - 0.5 * x + y - 0.25 * z;
        result[3] = result[1];
        result[4] = z;
    }
}

void giInterpolationCells(vec3 p, out ivec3 cells[6], out float weights[6]) {
    // u.cube_dims.w is CUBE_SIZE (8), so this runtime bound is the six slots.
    // Keep it rolled: a literal bound here gets inlined and unrolled into every
    // caller by the graphics driver.
    for (int i = 0; i < int(u.cube_dims.w) - 2; i++) {
        cells[i] = ivec3(0);
        weights[i] = 0.0;
    }
    // giProbePosition(0) was moved back from 1.0 to 0.5 world units, so the
    // normalized lattice origin moves by the same quarter coarse cell.
    vec3 g = p / GI_SPACING + vec3(0.25);
    ivec3 dims = giDims();
    if (g.y < 0.0 || g.y >= float(dims.y) + 0.5) {
        return;
    }

    // Below the first / above the last layer, interpolate on that layer.
    if (g.y < 0.5 || g.y >= float(dims.y) - 0.5) {
        int layer = g.y < 0.5 ? 0 : dims.y - 1;
        int parity = layer & 1;
        float a = g.x - (0.5 + 0.5 * float(parity));
        float b = g.z - (0.5 + 0.5 * float(parity));
        int i = int(floor(a));
        int k = int(floor(b));
        float fu = a - float(i);
        float fv = b - float(k);
        cells[0] = ivec3(i, layer, k);
        cells[1] = ivec3(i + 1, layer, k);
        cells[2] = ivec3(i, layer, k + 1);
        cells[3] = ivec3(i + 1, layer, k + 1);
        weights[0] = (1.0 - fu) * (1.0 - fv);
        weights[1] = fu * (1.0 - fv);
        weights[2] = (1.0 - fu) * fv;
        weights[3] = fu * fv;
        return;
    }

    int j = int(floor(g.y - 0.5));
    float t = g.y - (float(j) + 0.5);
    int parity = j & 1;
    float a = g.x - (0.5 + 0.5 * float(parity));
    float b = g.z - (0.5 + 0.5 * float(parity));
    int i = int(floor(a));
    int k = int(floor(b));
    float u = a - float(i);
    float v = b - float(k);
    int ai = int(floor(a + 0.5));
    int bk = int(floor(b + 0.5));
    float da = abs(a - float(ai));
    float db = abs(b - float(bk));
    float halfT = 0.5 * t;

    // The four comparisons (da,db against t/2) select the Delaunay cell.
    // At the upper layer choose the inverted pyramids outright; otherwise
    // the measure-zero equality cases could select a collapsed cell and
    // divide by (1-t). The tiny bias here is far below probe spacing.
    bool upperPyramid = t >= 1.0 - 1e-6
        || (da < halfT && db < halfT);
    if (upperPyramid) {
        float dx = a - float(ai);
        float dz = b - float(bk);
        // In the regular t<1 region the down-pyramid inequalities already
        // keep these in [0,1]. The forced upper-layer branch can round a
        // boundary coordinate a few ulps outside, so clamp explicitly to
        // keep every kernel weight nonnegative.
        float bu = clamp(0.5 + dx / t, 0.0, 1.0);
        float bv = clamp(0.5 + dz / t, 0.0, 1.0);
        cells[0] = ivec3(ai, j, bk);
        weights[0] = 1.0 - t;
        cells[1] = ivec3(ai - 1 + parity, j + 1, bk - 1 + parity);
        cells[2] = ivec3(ai + parity, j + 1, bk - 1 + parity);
        cells[3] = ivec3(ai - 1 + parity, j + 1, bk + parity);
        cells[4] = ivec3(ai + parity, j + 1, bk + parity);
        float pb[5];
        giPyramidBarycentric(vec3(t * (bu - 0.5), t * (bv - 0.5), t), true, pb);
        weights[0] = pb[4];
        weights[1] = pb[0];
        weights[2] = pb[1];
        weights[3] = pb[2];
        weights[4] = pb[3];
    } else if (da >= halfT && db >= halfT) {
        // Upward pyramid: lower square base, upper probe at its centre.
        float inv = 1.0 / (1.0 - t);
        float bu = (u - 0.5 * t) * inv;
        float bv = (v - 0.5 * t) * inv;
        float baseWeight = 1.0 - t;
        cells[0] = ivec3(i, j, k);
        cells[1] = ivec3(i + 1, j, k);
        cells[2] = ivec3(i, j, k + 1);
        cells[3] = ivec3(i + 1, j, k + 1);
        cells[4] = ivec3(i + parity, j + 1, k + parity);
        float pb[5];
        giPyramidBarycentric(
            vec3((1.0 - t) * (bu - 0.5), (1.0 - t) * (bv - 0.5), t),
            false,
            pb
        );
        weights[0] = pb[0];
        weights[1] = pb[1];
        weights[2] = pb[2];
        weights[3] = pb[3];
        weights[4] = pb[4];
    } else if (da >= halfT) {
        // Tetrahedron around a lower-layer x-aligned edge. Its opposite edge
        // joins two upper probes flanking that edge in z.
        float bu = (a - float(i) - 0.5 * t) / (1.0 - t);
        float dz = b - float(bk);
        float lowerWeight = 1.0 - t;
        cells[0] = ivec3(i, j, bk);
        cells[1] = ivec3(i + 1, j, bk);
        cells[2] = ivec3(i + parity, j + 1, bk - 1 + parity);
        cells[3] = ivec3(i + parity, j + 1, bk + parity);
        weights[0] = lowerWeight * (1.0 - bu);
        weights[1] = lowerWeight * bu;
        weights[2] = halfT - dz;
        weights[3] = halfT + dz;
    } else if (db >= halfT) {
        // Tetrahedron around a lower-layer z-aligned edge.
        float bv = (b - float(k) - 0.5 * t) / (1.0 - t);
        float dx = a - float(ai);
        float lowerWeight = 1.0 - t;
        cells[0] = ivec3(ai, j, k);
        cells[1] = ivec3(ai, j, k + 1);
        cells[2] = ivec3(ai - 1 + parity, j + 1, k + parity);
        cells[3] = ivec3(ai + parity, j + 1, k + parity);
        weights[0] = lowerWeight * (1.0 - bv);
        weights[1] = lowerWeight * bv;
        weights[2] = halfT - dx;
        weights[3] = halfT + dx;
    } else {
        // The comparisons above are exhaustive. Keep a defensive fallback so
        // an unexpected NaN or precision edge never reads uninitialised cells.
        weights[0] = 0.0;
    }
}

// Last-resort coverage for the staggered half grid. Sparse Delaunay cells can
// have every contributing probe inside solid geometry. That is a coverage hole
// in the probe lattice, not a zero-irradiance sample: flat display ambient in
// that hole produced hard wall-sized triangles in final shading. Prefer axial
// horizontal neighbors, then take the closest remaining valid probe within
// two coarse lattice cells in every axis, using actual lattice positions.
bool giNearestValidProbe(vec3 p, out ivec3 bestCell) {
    vec3 g = p / GI_SPACING + vec3(0.25);
    ivec3 center = ivec3(floor(g));
    ivec3 dims = giDims();
    // Axially adjacent horizontal neighbors come first. They are the least
    // likely to cross a trunk, wall, floor, or canopy boundary.
    const ivec3 axial[4] = ivec3[4](
        ivec3(1, 0, 0), ivec3(-1, 0, 0),
        ivec3(0, 0, 1), ivec3(0, 0, -1)
    );
    float bestDist2 = 1e30;
    bool found = false;
    for (int n = 0; n < 4; n++) {
        ivec3 cell = center + axial[n];
        if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, dims))) {
            continue;
        }
        if (imageLoad(gi0, cell).a <= 0.0) {
            continue;
        }
        vec3 delta = giProbePosition(cell) - p;
        float dist2 = dot(delta, delta);
        if (dist2 < bestDist2) {
            bestDist2 = dist2;
            bestCell = cell;
            found = true;
        }
    }
    if (found) {
        return true;
    }
    // Then all remaining neighbors, closest first by their actual lattice
    // positions. On the staggered lattice vertical neighbors may precede
    // horizontal diagonals; on the regular lattice this follows its distances.
    bestDist2 = 1e30;
    found = false;
    // Runtime-opaque bounds keep the driver from unrolling this 3x3x3 search
    // into every shader that calls giNearestValidProbe.
    int search = int(u.cube_dims.w) - 6; // 2: visits -1..1
    for (int dy = 1 - search; dy < search; dy++) {
        for (int dz = 1 - search; dz < search; dz++) {
            for (int dx = 1 - search; dx < search; dx++) {
                if (dx == 0 && dy == 0 && dz == 0) {
                    continue;
                }
                ivec3 cell = center + ivec3(dx, dy, dz);
                if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, dims))) {
                    continue;
                }
                if (imageLoad(gi0, cell).a <= 0.0) {
                    continue;
                }
                vec3 delta = giProbePosition(cell) - p;
                float dist2 = dot(delta, delta);
                if (dist2 < bestDist2) {
                    bestDist2 = dist2;
                    bestCell = cell;
                    found = true;
                }
            }
        }
    }
    if (found) {
        return true;
    }
    return false;
}

vec3 giProbeRadiance(ivec3 cell, vec3 n) {
    vec4 g0 = imageLoad(gi0, cell);
    vec4 g1 = imageLoad(gi1, cell);
    vec4 g2 = imageLoad(gi2, cell);
    vec4 g3 = imageLoad(gi3, cell);
    vec4 g4 = imageLoad(gi4, cell);
    vec3 c8 = vec3(g2.a, g3.a, g4.a);
    float x = n.x;
    float y = n.y;
    float z = n.z;
    vec3 result = g0.rgb * SH_C0 + (g1.rgb * x + g2.rgb * y + g3.rgb * z) * SH_IRR1;
    vec3 l2 = g4.rgb * (1.09254843 * x * y)
            + imageLoad(gi5, cell).rgb * (1.09254843 * y * z)
            + imageLoad(gi6, cell).rgb * (0.315391565 * (3.0 * z * z - 1.0))
            + imageLoad(gi7, cell).rgb * (1.09254843 * x * z)
            + c8 * (0.546274215 * (x * x - y * y));
    return result + l2 * 0.25;
}

// Weighted lookup of the incident-radiance SH probe field. Invalid/solid
// probe cells are skipped; the remaining air probes are renormalized.
vec3 sampleGiBounceInternal(vec3 p, vec3 n, bool useVisibility) {
    ivec3 dims = giDims();
    vec3 surfacePoint = p - n * 0.75;
    ivec3 probeCells[6];
    float kernels[6];
    giInterpolationCells(p, probeCells, kernels);

    vec3 c0 = vec3(0.0);
    vec3 c1 = vec3(0.0);
    vec3 c2 = vec3(0.0);
    vec3 c3 = vec3(0.0);
    vec3 c4 = vec3(0.0);
    vec3 c5 = vec3(0.0);
    vec3 c6 = vec3(0.0);
    vec3 c7 = vec3(0.0);
    vec3 c8 = vec3(0.0);
    float wsum = 0.0;

    // The pyramid/tetrahedron interpolation kernel is combined with the
    // probe's facing of the surface, inverse-square proximity, and its
    // depth-moment visibility.
    for (int ci = 0; ci < int(u.cube_dims.w) - 2; ci++) {
        ivec3 cell = probeCells[ci];
        if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, dims))) {
            continue;
        }
        float kernel = kernels[ci];
        if (kernel <= 0.0) {
            continue;
        }
        vec4 g0 = imageLoad(gi0, cell);
        if (g0.a <= 0.0) {
#ifndef GI_VIS_DST_BINDING
            // Negative coverage marks a vertex already filled by the update.
            // Zero means unfilled (for example before the first sweep).
            if (g0.a >= 0.0) {
                ivec3 fallback;
                if (!giNearestValidProbe(giProbePosition(cell), fallback)) {
                    continue;
                }
                cell = fallback;
                g0 = imageLoad(gi0, cell);
            }
#else
            continue;
#endif
        }
        float w = kernel;
        if (useVisibility) {
            vec3 toProbe = giProbePosition(cell) - surfacePoint;
            float probeDist = length(toProbe);
            vec3 probeDir = toProbe / max(probeDist, 1e-4);
            // A sparse Delaunay cell (often only four probes near a thin
            // wall) can lie entirely behind the local tangent plane. Hard
            // zeroing every back-facing trial then leaves no sample at all;
            // the old final-pass ambient fallback painted flat, hard-edged
            // wedges into the interior. Keep the facing preference, but
            // give back-facing probes a small positive floor so the convex
            // kernel still has a valid normalized set to interpolate.
            float normalWeight = max(dot(n, probeDir), 0.0) + 0.05;
            // Do not add an inverse-square proximity factor here. The
            // pyramid/tetrahedron kernel already carries spatial proximity;
            // multiplying it by 1/d^2 over-peaks near individual probes and
            // showed up as dark splotches on walls under the staggered grid.
            w *= normalWeight;
            bool exactBake = false;
#ifdef GI_VIS_DST_BINDING
#ifdef RAY_QUERY
            exactBake = TRACE_TYPE == 3;
#endif
#endif
            if (exactBake) {
                // Raycast probe baking only: test the bounce against the
                // actual geometry. Other modes use their visibility moments
                // below, just like final shading.
                vec3 rayOrigin = surfacePoint + n * 0.05;
                vec3 toProbeRay = giProbePosition(cell) - rayOrigin;
                float rayLen = length(toProbeRay);
                Hit blocker;
                if (traceSceneHint(
                    rayOrigin,
                    toProbeRay / max(rayLen, 1e-5),
                    rayLen - 0.01,
                    -1,
                    false,
                    blocker
                )) {
                    continue;
                }
            } else if (TRACE_TYPE == 3) {
                // Chebyshev moments are meaningful only for the raycast
                // geometry. DDA depths are spatially incoherent from
                // rounding, and I/IX depths vary inside each metacube cell.
                // Skip the moment factor entirely for those trace types.
                w *= giProbeVisibility(cell, p);
            }
            if (w <= 0.0) {
                continue;
            }
        }
        vec4 g1 = imageLoad(gi1, cell);
        vec4 g2 = imageLoad(gi2, cell);
        vec4 g3 = imageLoad(gi3, cell);
        vec4 g4 = imageLoad(gi4, cell);
        c0 += g0.rgb * w;
        c1 += g1.rgb * w;
        c2 += g2.rgb * w;
        c3 += g3.rgb * w;
        c4 += g4.rgb * w;
        c5 += imageLoad(gi5, cell).rgb * w;
        c6 += imageLoad(gi6, cell).rgb * w;
        c7 += imageLoad(gi7, cell).rgb * w;
        c8 += vec3(g2.a, g3.a, g4.a) * w;
        wsum += w;
    }
    // With the positive facing floor, any valid contributing probe gives a
    // positive weight. Only treat an actual zero/underflow as no coverage;
    // the old 1e-6 cutoff threw away valid tiny weights and re-enabled the
    // flat ambient fallback on a handful of pixels.
    if (wsum <= 1e-12) {
#ifdef GI_VIS_DST_BINDING
        // GI updates must conserve actual radiance. Injecting the display
        // ambient fallback here puts light into sealed, never-lit regions on
        // every sweep, so they can never converge to zero.
        return vec3(0.0);
#endif
        ivec3 fallbackCell;
        if (giNearestValidProbe(p, fallbackCell)) {
            return giProbeRadiance(fallbackCell, n);
        }
        return hemisphereAmbient(n);
    }
    c0 /= wsum; c1 /= wsum; c2 /= wsum; c3 /= wsum; c4 /= wsum;
    c5 /= wsum; c6 /= wsum; c7 /= wsum; c8 /= wsum;
    float x = n.x;
    float y = n.y;
    float z = n.z;
    vec3 result = c0 * SH_C0 + (c1 * x + c2 * y + c3 * z) * SH_IRR1;
    vec3 l2 = c4 * (1.09254843 * x * y)
            + c5 * (1.09254843 * y * z)
            + c6 * (0.315391565 * (3.0 * z * z - 1.0))
            + c7 * (1.09254843 * x * z)
            + c8 * (0.546274215 * (x * x - y * y));
    return result + l2 * 0.25;
}

vec3 sampleGiBounce(vec3 p, vec3 n) {
    return sampleGiBounceInternal(p, n, true);
}
