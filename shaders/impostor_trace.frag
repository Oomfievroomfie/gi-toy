#version 460
#extension GL_GOOGLE_include_directive : require

// Fullscreen impostor/GI-trace debug view. Each camera ray follows the same
// non-aligned trace path as a water reflection: one precomputed nearest-view
// lookup, alignedHint=false (the reprojected impostor lookup), and the same
// reflected-hit shading. The T reflection-DDA debug switch is honored too.
#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

#define USE_CSM (u.shadow_params.x > 0.75)
#define USE_SUN (u.shadow_params.x > 0.25)
#define LIGHTING_MODE u.gi_params.y

layout(set = 0, binding = 9) uniform sampler2DArrayShadow u_shadow;
layout(set = 0, binding = 21) uniform sampler2D u_path_gi;

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

float sampleCsm(vec3 pos, vec3 n, float ndl) {
    float viewDepth = distance(pos, u.camera_pos.xyz);
    int cascade = SHADOW_CASCADES - 1;
    for (int i = 0; i < SHADOW_CASCADES; i++) {
        if (viewDepth <= u.shadow_splits[i]) {
            cascade = i;
            break;
        }
    }
    vec4 lightPos = u.shadow_vp[cascade] * vec4(pos + n * 0.05, 1.0);
    vec3 ndc = lightPos.xyz / lightPos.w;
    if (ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
        return 1.0;
    }
    float depthRange = u.shadow_params.y + u.shadow_splits[cascade];
    float texelWorld = 2.0 * u.shadow_splits[cascade] / 2048.0;
    float bias = texelWorld * (1.0 + (1.0 - ndl)) / depthRange;
    return texture(u_shadow, vec4(uv, float(cascade), ndc.z - bias));
}

vec3 shadeReflectedHit(Hit rh, bool forceDda, vec3 rayDir) {
    vec3 rn = normalize(rh.normal);
    int traceType = int(u.gi_params.z + 0.5);
    bool exactTrace = forceDda || traceType == 1 || traceType == 3 || traceType == 4 || traceType == 5;
    vec3 biasDir = exactTrace ? rn : -normalize(rayDir);
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = LIGHTING_MODE;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    float ndl = max(dot(rn, sunDir), 0.0);
    float visibility = 1.0;
    float sunBias = exactTrace ? 0.0 : 1.2;
    if (ndl > 0.0 && USE_CSM) {
        visibility = sampleCsm(rh.pos + sunDir * sunBias, rn, ndl);
    }
    vec3 direct = USE_SUN ? u.sun_color.rgb * (ndl * visibility) : vec3(0.0);
    vec3 indirect = vec3(0.0);
    if (gi_enabled) {
        if (traceType == 4) {
            vec2 pathUV = gl_FragCoord.xy
                / vec2(float(u.dims.w), u.water_params.w);
            indirect = texture(u_path_gi, pathUV).rgb;
        } else {
            indirect = sampleGiBounce(rh.pos + biasDir * 0.8, rn);
        }
    } else {
        indirect = hemisphereAmbient(rn);
    }
    return rh.albedo * (direct + indirect);
}

void main() {
    vec4 farPoint = u.inv_view_proj * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(farPoint.xyz / farPoint.w - u.camera_pos.xyz);
    int traceType = int(u.gi_params.z + 0.5);
    bool impostorTrace = traceType == 2;
    bool reflectionDda = u.gi_params.w > 0.5;
    int viewHint = (!reflectionDda && impostorTrace) ? viewLookup(dir) : -1;
    Hit hit;
    bool didHit = reflectionDda
        ? ddaWorld(u.camera_pos.xyz, dir, 500.0, hit)
        : traceSceneHint(
            u.camera_pos.xyz,
            dir,
            500.0,
            viewHint,
            false,
            hit
        );
    vec3 color = didHit
        ? shadeReflectedHit(hit, reflectionDda, dir)
        : skyRadiance(dir);
    out_color = vec4(color, 1.0);
}
