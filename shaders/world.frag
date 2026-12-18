#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

layout(set = 0, binding = 9) uniform sampler2DArrayShadow u_shadow;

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
    float lighting_mode = u.gi_params.y;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    bool dda_sun_shadows = lighting_mode > 1.5;
    float ndl = max(dot(rn, sunDir), 0.0);
    float visibility = 1.0;
    float sunBias = exactTrace ? 0.0 : 1.2;
    if ((forceDda || gi_enabled || dda_sun_shadows) && ndl > 0.0) {
        if (!forceDda && u.shadow_params.x > 0.5) {
            visibility = sampleCsm(rh.pos + sunDir * sunBias, rn, ndl);
        } else {
            Hit shadowHit;
            bool blocked;
            if (forceDda || dda_sun_shadows) {
                blocked = ddaWorld(rh.pos + biasDir * 0.6, sunDir, 300.0, shadowHit);
            } else {
                blocked = traceScene(
                    rh.pos + biasDir * 0.6 + sunDir * sunBias,
                    sunDir,
                    300.0,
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
        vec3 sky_ambient = vec3(0.36, 0.44, 0.56);
        vec3 ground_ambient = vec3(0.18, 0.16, 0.14);
        indirect = mix(ground_ambient, sky_ambient, 0.5 + 0.5 * rn.y);
    }
    return rh.albedo * (direct + indirect);
}

void main() {
    bool isWater = v_layer > 9.5; // blocks::WATER_LAYER
    vec3 albedo = vec3(1.0);
    if (!isWater) {
        albedo = texture(u_atlas, vec3(v_uv, v_layer)).rgb;
    }
    vec3 n = normalize(v_normal);
    vec3 viewDir = normalize(u.camera_pos.xyz - v_pos);
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = u.gi_params.y;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    bool dda_sun_shadows = lighting_mode > 1.5;

    // Direct sunlight. GI mode traces shadows through the impostor scene;
    // no-GI DDA-shadows mode traces them through exact voxels; no-GI
    // unshadowed mode leaves visibility at 1. On water this visibility is
    // used only by the sun's specular glint below; the water body and world
    // reflections are not shadowed by the water surface's own visibility.
    float ndl = max(dot(n, sunDir), 0.0);
    float visibility = 1.0;
    if ((gi_enabled || dda_sun_shadows) && ndl > 0.0) {
        if (u.shadow_params.x > 0.5) {
            visibility = sampleCsm(v_pos, n, ndl);
        } else {
            Hit shadowHit;
            // The 0.6-world-unit normal bias prevents false grazing hits from
            // impostor texels in the first neighboring cells at cube boundaries.
            bool blocked;
            if (gi_enabled) {
                blocked = traceScene(v_pos + n * 0.6, sunDir, 300.0, shadowHit);
            } else {
                blocked = ddaWorld(v_pos + n * 0.6, sunDir, 300.0, shadowHit);
            }
            if (blocked) visibility = 0.0;
        }
    }
    vec3 direct = u.sun_color.rgb * (ndl * visibility);
    vec3 unshadowed_direct = u.sun_color.rgb * ndl;

    // Indirect light. With GI on this is the trilinearly interpolated probe
    // field. Non-GI mode uses a typical hemisphere ambient gradient instead:
    // cool sky ambient on upward-facing surfaces, warm ground bounce below.
    vec3 indirect = vec3(0.0);
    if (gi_enabled) {
        indirect = sampleGiBounce(v_pos + n * 0.75, n);
    } else {
        vec3 sky_ambient = vec3(0.36, 0.44, 0.56);
        vec3 ground_ambient = vec3(0.18, 0.16, 0.14);
        indirect = mix(ground_ambient, sky_ambient, 0.5 + 0.5 * n.y);
    }

    vec3 col;
    float outAlpha = 1.0;
    if (isWater) {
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
        bool reflectionDda = u.gi_params.w > 0.5;
        Hit rh;
        vec3 reflection;
        bool hit = reflectionDda
            ? ddaWorld(rayOrigin, reflDir, 500.0, rh)
            : traceScene(rayOrigin, reflDir, 500.0, rh);
        if (hit) {
            reflection = shadeReflectedHit(rh, reflectionDda, reflDir);
        } else {
            reflection = skyRadiance(reflDir);
        }
        if (reflectionDda) {
            col = reflection;
        } else {
            // Schlick uses the unsigned incidence cosine; from below the
            // surface the view vector faces the back side of the normal.
            float f0 = 0.02;
            float fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
            // The sun's specular reflection is a smooth Blinn-Phong glint.
            // Unlike the world reflection, it is what the surface visibility
            // above is allowed to shadow.
            vec3 halfDir = normalize(viewDir + sunDir);
            float ndh = max(dot(n, halfDir), 0.0);
            float specPower = 128.0;
            float specNorm = (specPower + 8.0) / (8.0 * 3.14159265);
            float specFresnel = f0 + (1.0 - f0)
                * pow(1.0 - clamp(dot(viewDir, halfDir), 0.0, 1.0), 5.0);
            float sunGlint = pow(ndh, specPower) * specNorm * ndl
                * specFresnel * visibility;
            // Clean water has no diffuse surface shadow. Its tinted body is
            // driven by unshadowed transmitted sun plus indirect light.
            vec3 body = vec3(0.018, 0.060, 0.075) * (unshadowed_direct + indirect);
            // A small absorption-term opacity keeps the water tinted while
            // the rest of the Fresnel energy is transmitted from the already
            // rendered underwater terrain through alpha blending.
            float bodyOpacity = 0.22;
            outAlpha = fresnel + (1.0 - fresnel) * bodyOpacity;
            col = (reflection * fresnel
                + body * (1.0 - fresnel) * bodyOpacity
                + u.sun_color.rgb * sunGlint) / max(outAlpha, 1e-4);
        }
    } else {
        col = albedo * (direct + indirect);
    }
    col *= u.gi_params.x;
    out_color = vec4(col, outAlpha);
}
