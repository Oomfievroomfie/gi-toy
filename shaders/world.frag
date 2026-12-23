#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#define NORMAL_ATLAS_BINDING 10
#define USE_NORMAL_ATLAS 1
#include "common.glsl"

#ifdef FIXED_CSM
#define USE_CSM (FIXED_CSM > 0)
#define USE_SUN (FIXED_CSM > 0)
#else
#define USE_CSM (u.shadow_params.x > 0.75)
#define USE_SUN (u.shadow_params.x > 0.25)
#endif
#ifdef FIXED_LIGHTING_MODE
#define LIGHTING_MODE float(FIXED_LIGHTING_MODE)
#else
#define LIGHTING_MODE u.gi_params.y
#endif

layout(set = 0, binding = 9) uniform sampler2DArrayShadow u_shadow;
layout(set = 0, binding = 21) uniform sampler2D u_path_gi;
layout(set = 0, binding = 25) uniform sampler2D u_path_surface;
#include "path_upsample.glsl"

layout(location = 0) in vec3 v_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) flat in float v_layer;

layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_water_depth;

float sampleCsm(vec3 pos, vec3 n, float ndl) {
    // Cascades are isotropic spheres around the camera: selection uses radial
    // distance, not view direction, so camera rotation cannot change the fit.
    float viewDepth = distance(pos, u.camera_pos.xyz);
    int cascade = SHADOW_CASCADES - 1;
    for (int i = 0; i < int(u.cube_dims.w) / 2; i++) {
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
    // One lookup into the linear comparison sampler is the hardware 2x2 PCF.
    return texture(u_shadow, vec4(uv, float(cascade), ndc.z - bias));
}

const float PI = 3.141592653589793;

// Beckmann NDF and Smith masking-shadowing from the supplied CC0 shadertoy
// implementation (Walter's rational approximation for the Beckmann Lambda).
float distBeckmann(float NdotH, float alpha) {
    float alphaSquared = alpha * alpha;
    float cos2Theta = NdotH * NdotH;
    float numerator = exp((cos2Theta - 1.0) / (alphaSquared * cos2Theta));
    float denominator = PI * alphaSquared * cos2Theta * cos2Theta;
    return numerator / denominator;
}

float smithBeckmannLambdaWalter(float a) {
    a = min(a, 1.548133);
    return (1.0 - (1.259 - 0.396 * a) * a) / ((3.535 + 2.181 * a) * a);
}

// Returns G2 / (4 * NdotV); the BRDF's NdotL factor cancels algebraically.
float geoSmithBeckmann(vec3 N, vec3 V, vec3 L, float r) {
    float NdotL = max(0.0, dot(N, L));
    float NdotV = max(0.0, dot(N, V));
    if (NdotL <= 0.0 || NdotV <= 0.0) {
        return 0.0;
    }
    float aL = NdotL / (r * sqrt(1.0 - NdotL * NdotL) + 1e-9);
    float aV = NdotV / (r * sqrt(1.0 - NdotV * NdotV) + 1e-9);
    float lambdaL = smithBeckmannLambdaWalter(aL);
    float lambdaV = smithBeckmannLambdaWalter(aV);
    return 1.0 / (1.0 + lambdaL + lambdaV) / (4.0 * NdotV);
}

void main() {
    bool isWater = int(v_layer + 0.5) == 10; // blocks::WATER_LAYER
#ifdef WATER_ONLY
    if (!isWater) discard;
    const bool shadeWater = true;
#elif defined(OPAQUE_ONLY)
    if (isWater) discard;
    const bool shadeWater = false;
#else
    bool shadeWater = isWater;
#endif
    vec3 n = normalize(v_normal);
    if (shadeWater) {
        // Water shading happens entirely in tonemap.frag; the world pass
        // supplies only this normal and depth.
        out_color = vec4(n, 1.0);
        out_water_depth = distance(u.camera_pos.xyz, v_pos);
        return;
    }
    vec3 albedo = vec3(1.0);
#ifndef WATER_ONLY
    albedo = texture(u_atlas, vec3(v_uv, v_layer)).rgb;
#endif
    vec3 viewDir = normalize(u.camera_pos.xyz - v_pos);
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = LIGHTING_MODE;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;

    // Direct sunlight follows the sunlight mode: CSM shadows, unshadowed sun,
    // or ambient only (no direct sun). On water this visibility is used only
    // by the sun's specular glint below; the water body and world reflections
    // are not shadowed by the water surface's own visibility.
    float ndl = max(dot(n, sunDir), 0.0);
    float visibility = 1.0;
    if (ndl > 0.0 && USE_CSM) {
        visibility = sampleCsm(v_pos, n, ndl);
    }
    vec3 direct = USE_SUN ? u.sun_color.rgb * (ndl * visibility) : vec3(0.0);

    // Indirect light. With GI on this is the pyramid-interpolated probe
    // field. Non-GI mode uses a typical hemisphere ambient gradient instead:
    // cool sky ambient on upward-facing surfaces, warm ground bounce below.
    vec3 indirect = vec3(0.0);
    if (gi_enabled) {
#ifdef RAY_WORLD_RUNTIME_PATH
        bool pathLookup = int(u.gi_params.z + 0.5) == 4;
#else
        bool pathLookup = TRACE_TYPE == 4;
#endif
        if (pathLookup) {
            vec2 pathUV = gl_FragCoord.xy / vec2(float(u.dims.w), u.water_params.w);
            indirect = pathGiBilinearSurface(
                u_path_gi,
                u_path_surface,
                pathUV,
                v_pos,
                n
            );
        } else {
            indirect = sampleGiBounce(v_pos + n * 0.75, n);
        }
    } else {
        indirect = hemisphereAmbient(n);
    }

#ifdef DEBUG_SKIP_ALBEDO
    vec3 col = direct + indirect;
#else
    vec3 col = albedo * (direct + indirect);
#endif
    out_water_depth = 0.0;
    out_color = vec4(col, 1.0);
}
