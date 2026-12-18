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
vec3 shadeReflectedHit(Hit rh, bool forceDda) {
    vec3 rn = normalize(rh.normal);
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = u.gi_params.y;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    bool dda_sun_shadows = lighting_mode > 1.5;
    float ndl = max(dot(rn, sunDir), 0.0);
    float visibility = 1.0;
    if ((forceDda || gi_enabled || dda_sun_shadows) && ndl > 0.0) {
        if (!forceDda && u.shadow_params.x > 0.5) {
            visibility = sampleCsm(rh.pos, rn, ndl);
        } else {
            Hit shadowHit;
            bool blocked;
            if (forceDda || dda_sun_shadows) {
                blocked = ddaWorld(rh.pos + rn * 0.6, sunDir, 300.0, shadowHit);
            } else {
                blocked = traceScene(rh.pos + rn * 0.6, sunDir, 300.0, shadowHit);
            }
            if (blocked) {
                visibility = 0.0;
            }
        }
    }
    vec3 direct = u.sun_color.rgb * (ndl * visibility);
    vec3 indirect = vec3(0.0);
    if (gi_enabled) {
        indirect = sampleGiBounce(rh.pos + rn * 0.8, rn);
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
    if (isWater) {
        // Tight, animated capillary ripples (shadow_params.z carries seconds).
        float time = u.shadow_params.z;
        float rx = v_pos.x * 5.3 + v_pos.z * 2.1 + time * 1.7;
        float rz = v_pos.z * 4.7 - v_pos.x * 1.9 + time * 2.3;
        float rx2 = v_pos.x * 11.3 - v_pos.z * 4.1 - time * 2.9;
        float rz2 = v_pos.z * 10.7 + v_pos.x * 3.7 + time * 3.1;
        float nx = (sin(rx) + 0.5 * sin(rx2)) * 0.045;
        float nz = (sin(rz) + 0.5 * sin(rz2)) * 0.045;
        n = normalize(vec3(nx, 1.0, nz));
        if (dot(n, viewDir) < 0.0) {
            n = -n;
        }
    }
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = u.gi_params.y;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    bool dda_sun_shadows = lighting_mode > 1.5;

    // Direct sunlight. GI mode traces shadows through the impostor scene;
    // no-GI DDA-shadows mode traces them through exact voxels; no-GI
    // unshadowed mode leaves visibility at 1.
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
        // debug flag forces brute-force DDA as a reference.
        vec3 reflDir = reflect(-viewDir, n);
        bool reflectionDda = u.gi_params.w > 0.5;
        Hit rh;
        vec3 reflection;
        bool hit = reflectionDda
            ? ddaWorld(v_pos + n * 0.05, reflDir, 500.0, rh)
            : traceScene(v_pos + n * 0.05, reflDir, 500.0, rh);
        if (hit) {
            reflection = shadeReflectedHit(rh, reflectionDda);
        } else {
            reflection = skyRadiance(reflDir);
        }
        if (reflectionDda) {
            col = reflection;
        } else {
            float ndv = clamp(dot(n, viewDir), 0.0, 1.0);
            float fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
            vec3 body = vec3(0.018, 0.060, 0.075) * (direct + indirect);
            // A small absorption-term opacity keeps the water tinted while
            // the rest of the Fresnel energy is transmitted from the already
            // rendered underwater terrain through alpha blending.
            float bodyOpacity = 0.22;
            outAlpha = fresnel + (1.0 - fresnel) * bodyOpacity;
            col = (reflection * fresnel + body * (1.0 - fresnel) * bodyOpacity)
                / max(outAlpha, 1e-4);
        }
    } else {
        col = albedo * (direct + indirect);
    }
    col *= u.gi_params.x;
    col = col / (1.0 + col);
    col = pow(col, vec3(1.0 / 2.2));
    out_color = vec4(col, outAlpha);
}
