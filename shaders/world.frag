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
#else
#define USE_CSM (u.shadow_params.x > 0.5)
#endif
#ifdef FIXED_LIGHTING_MODE
#define LIGHTING_MODE float(FIXED_LIGHTING_MODE)
#else
#define LIGHTING_MODE u.gi_params.y
#endif

layout(set = 0, binding = 9) uniform sampler2DArrayShadow u_shadow;
layout(set = 0, binding = 15) uniform sampler2D u_scene_depth;

layout(location = 0) in vec3 v_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) flat in float v_layer;

layout(location = 0) out vec4 out_color;

float sampleCsm(vec3 pos, vec3 n, float ndl) {
    // Cascades are isotropic spheres around the camera: selection uses radial
    // distance, not view direction, so camera rotation cannot change the fit.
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
    float bias = 0.0015 + 0.0020 * (1.0 - ndl);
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

// Shades a secondary reflection hit like an ordinary opaque surface: the
// current lighting mode picks GI/fallback indirect light and shadow method.
// forceDda is used only by the brute-force reflection debug reference.
vec3 shadeReflectedHit(Hit rh, bool forceDda, vec3 rayDir) {
    vec3 rn = normalize(rh.normal);
    bool exactTrace = forceDda || int(u.gi_params.z + 0.5) == 1;
    // In impostor ray space the estimated hit normal is less reliable than
    // the incoming reflection ray direction. Bias toward the medium the ray
    // came from for the sun/GI lookups, and push reflected-hit shadow rays
    // toward the sun past impostor self-occlusion. Pure DDA and the forced
    // debug reference keep the normal-based reference bias.
    vec3 biasDir = exactTrace ? rn : -normalize(rayDir);
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = LIGHTING_MODE;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    bool dda_sun_shadows = lighting_mode > 1.5;
    int traceType = int(u.gi_params.z + 0.5);
    bool impostorTrace = traceType == 0 || traceType == 2;
    int sunViewHint = (gi_enabled && !exactTrace && !USE_CSM && impostorTrace)
        ? viewLookup(sunDir)
        : -1;
    float ndl = max(dot(rn, sunDir), 0.0);
    float visibility = 1.0;
    float sunBias = exactTrace ? 0.0 : 1.2;
    if ((forceDda || gi_enabled || dda_sun_shadows) && ndl > 0.0) {
        if (!forceDda && USE_CSM) {
            visibility = sampleCsm(rh.pos + sunDir * sunBias, rn, ndl);
        } else {
            Hit shadowHit;
            bool blocked;
            if (forceDda || dda_sun_shadows) {
                blocked = ddaWorld(rh.pos + biasDir * 0.6, sunDir, 300.0, shadowHit);
            } else {
                blocked = traceSceneHint(
                    rh.pos + biasDir * 0.6 + sunDir * sunBias,
                    sunDir,
                    300.0,
                    sunViewHint,
                    false,
                    shadowHit
                );
            }
            if (blocked) {
                visibility = 0.0;
            }
        }
    }
    vec3 direct = u.sun_color.rgb * (ndl * visibility);
    vec3 indirect = vec3(0.0);
    if (gi_enabled) {
        indirect = sampleGiBounce(rh.pos + biasDir * 0.8, rn);
    } else {
        indirect = hemisphereAmbient(rn);
    }
    return rh.albedo * (direct + indirect);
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
    vec3 albedo = vec3(1.0);
#ifndef WATER_ONLY
    if (!isWater) {
        albedo = texture(u_atlas, vec3(v_uv, v_layer)).rgb;
    }
#endif
    vec3 n = normalize(v_normal);
    vec3 viewDir = normalize(u.camera_pos.xyz - v_pos);
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = LIGHTING_MODE;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    bool dda_sun_shadows = lighting_mode > 1.5;
    int traceType = int(u.gi_params.z + 0.5);
    bool impostorTrace = traceType == 0 || traceType == 2;
    int sunViewHint = (gi_enabled && !USE_CSM && impostorTrace)
        ? viewLookup(sunDir)
        : -1;

    // Direct sunlight. GI mode traces shadows through the impostor scene;
    // no-GI DDA-shadows mode traces them through exact voxels; no-GI
    // unshadowed mode leaves visibility at 1. On water this visibility is
    // used only by the sun's specular glint below; the water body and world
    // reflections are not shadowed by the water surface's own visibility.
    float ndl = max(dot(n, sunDir), 0.0);
    float visibility = 1.0;
    if ((gi_enabled || dda_sun_shadows) && ndl > 0.0) {
        if (USE_CSM) {
            visibility = sampleCsm(v_pos, n, ndl);
        } else {
            Hit shadowHit;
            // The 0.6-world-unit normal bias prevents false grazing hits from
            // impostor texels in the first neighboring cells at cube boundaries.
            bool blocked;
            if (gi_enabled) {
                blocked = traceSceneHint(
                    v_pos + n * 0.6,
                    sunDir,
                    300.0,
                    sunViewHint,
                    false,
                    shadowHit
                );
            } else {
                blocked = ddaWorld(v_pos + n * 0.6, sunDir, 300.0, shadowHit);
            }
            if (blocked) visibility = 0.0;
        }
    }
    vec3 direct = u.sun_color.rgb * (ndl * visibility);

    // Indirect light. With GI on this is the trilinearly interpolated probe
    // field. Non-GI mode uses a typical hemisphere ambient gradient instead:
    // cool sky ambient on upward-facing surfaces, warm ground bounce below.
    vec3 indirect = vec3(0.0);
    if (gi_enabled) {
        indirect = sampleGiBounce(v_pos + n * 0.75, n);
    } else {
        indirect = hemisphereAmbient(n);
    }

    vec3 col;
    float outAlpha = 1.0;
    if (shadeWater) {
        // The water normal comes from the surface and the reflection direction
        // is arbitrary relative to all cube-view axes. Production reflections
        // use the current GI trace mode's scene raytracer (I/IX/DDA); the
        // debug flag forces brute-force DDA as a reference. The water top is
        // exactly on a metacube boundary, so pick the starting side from the
        // viewer's side: upward reflection rays start in the cube above the
        // water, downward rays (underwater view) start in the cube below.
        vec3 reflDir = reflect(-viewDir, n);
        float ndv = abs(dot(n, viewDir));
        float viewSide = dot(n, viewDir) >= 0.0 ? 1.0 : -1.0;
        vec3 rayOrigin = v_pos + n * (viewSide * 0.05);
#ifdef FIXED_REFLECTION_DDA
        const bool reflectionDda = FIXED_REFLECTION_DDA > 0;
#else
        bool reflectionDda = u.gi_params.w > 0.5;
#endif
        int reflViewHint = (!reflectionDda && impostorTrace) ? viewLookup(reflDir) : -1;
        Hit rh;
        vec3 reflection;
        bool hit = reflectionDda
            ? ddaWorld(rayOrigin, reflDir, 500.0, rh)
            : traceSceneHint(rayOrigin, reflDir, 500.0, reflViewHint, false, rh);
        if (hit) {
            reflection = shadeReflectedHit(rh, reflectionDda, reflDir);
        } else {
            reflection = skyRadiance(reflDir);
        }
        // Schlick uses the unsigned incidence cosine; from below the
        // surface the view vector faces the back side of the normal.
        float f0 = 0.02;
        float fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
        // Directional sun specular: Beckmann NDF with separable Smith
        // masking-shadowing, evaluated from the same H/V/L geometry as the
        // world reflection. This is the only term the water surface's own
        // visibility is allowed to shadow.
        float alpha = 0.01;
        vec3 halfSum = viewDir + sunDir;
        float halfLen = length(halfSum);
        vec3 halfDir = halfLen > 1e-6 ? halfSum / halfLen : n;
        float ndh = max(dot(n, halfDir), 0.0);
        float D = ndh > 1e-4 ? distBeckmann(ndh, alpha) : 0.0;
        float geo = geoSmithBeckmann(n, viewDir, sunDir, alpha);
        float specFresnel = f0 + (1.0 - f0)
            * pow(1.0 - clamp(dot(viewDir, halfDir), 0.0, 1.0), 5.0);
        float sunGlint = specFresnel * D * geo * visibility;
        vec3 sunSpec = u.sun_color.rgb * sunGlint;
        // The diffuse body is lit by the GI field (or the non-GI ambient
        // fallback), so GI occlusion affects the diffuse part; direct cast
        // shadow still does not apply to the surface plane.
        vec3 body = vec3(0.018, 0.060, 0.075) * indirect;
        // A small absorption-term opacity keeps the water tinted while
        // the rest of the Fresnel energy is transmitted from the already
        // rendered underwater terrain through alpha blending.
        float bodyOpacity = 0.22;
        outAlpha = fresnel + (1.0 - fresnel) * bodyOpacity;
        col = (reflection * fresnel
            + body * (1.0 - fresnel) * bodyOpacity
            + sunSpec) / max(outAlpha, 1e-4);

        // Exponential water fog. The water pass runs after all opaque geometry,
        // and does not write depth, so u_scene_depth still holds the opaque
        // surface behind the water. Reconstruct that surface's distance along
        // the view ray instead of assuming a global water height.
        float surfaceDist = distance(u.camera_pos.xyz, v_pos);
        float waterDist = surfaceDist;
        if (viewSide > 0.0) {
            float sceneDepth = texelFetch(u_scene_depth, ivec2(gl_FragCoord.xy), 0).r;
            vec2 uv = gl_FragCoord.xy / vec2(textureSize(u_scene_depth, 0));
            vec4 behind = u.inv_view_proj * vec4(uv * 2.0 - 1.0, sceneDepth, 1.0);
            behind /= max(behind.w, 1e-6);
            waterDist = max(distance(behind.xyz, u.camera_pos.xyz) - surfaceDist, 0.0);
        }
        const float WATER_FOG_DENSITY = 0.11;
        float transmit = exp(-WATER_FOG_DENSITY * waterDist);
        // GI-lit blue-green in-scatter, with the sun glint's direct light
        // contributing when the fog itself is in direct sun.
        vec3 fogLight = indirect + direct * 0.4;
        vec3 fogColor = vec3(0.055, 0.20, 0.30) * fogLight;
        vec3 premul = col * outAlpha;
        if (viewSide > 0.0) {
            // Fog is below the surface: it only affects the transmitted
            // underwater background, not the reflected surface.
            float transmitted = 1.0 - outAlpha;
            premul += fogColor * transmitted * (1.0 - transmit);
            outAlpha = 1.0 - transmitted * transmit;
            col = premul / max(outAlpha, 1e-4);
        } else {
            // Fog is between the camera and the underside of the surface.
            premul = fogColor * (1.0 - transmit) + premul * transmit;
            outAlpha = 1.0 - transmit * (1.0 - outAlpha);
            col = premul / max(outAlpha, 1e-4);
        }
    } else {
        col = albedo * (direct + indirect);
    }
    col *= u.gi_params.x;
    out_color = vec4(col, outAlpha);
}
