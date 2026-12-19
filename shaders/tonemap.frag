#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#define NORMAL_ATLAS_BINDING 10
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
layout(set = 0, binding = 11) uniform sampler2D u_world_color;
layout(set = 0, binding = 12) uniform sampler2D u_water_normal;
layout(set = 0, binding = 15) uniform sampler2D u_world_depth;
layout(set = 0, binding = 16) uniform sampler2D u_water_depth;

layout(location = 0) out vec4 out_color;

float sampleCsm(vec3 pos, vec3 n, float ndl) {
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
    return texture(u_shadow, vec4(uv, float(cascade), ndc.z - bias));
}

const float PI = 3.141592653589793;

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

vec3 shadeReflectedHit(Hit rh, bool forceDda, vec3 rayDir) {
    vec3 rn = normalize(rh.normal);
    int traceType = TRACE_TYPE;
    bool exactTrace = forceDda || traceType == 1 || traceType == 3;
    vec3 biasDir = exactTrace ? rn : -normalize(rayDir);
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float lighting_mode = LIGHTING_MODE;
    bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
    bool dda_sun_shadows = lighting_mode > 1.5;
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

// L0-only probe lookup for participating water media. This mirrors the air
// probe interpolation in sampleGiBounce but ignores the directional L1 term:
// fog in-scatter is isotropic and only needs the zeroth-order radiance.
vec3 sampleGiS0(vec3 p) {
    vec3 q = p - 0.5;
    ivec3 base = ivec3(floor(q));
    vec3 f = q - vec3(base);
    ivec3 dims = u.dims.xyz;
    int octant = (f.x >= 0.5 ? 1 : 0)
        | (f.y >= 0.5 ? 2 : 0)
        | (f.z >= 0.5 ? 4 : 0);
    ProbeCutData cutData = probeInterpolationCutData(base, octant);
    vec3 a0 = vec3(0.0);
    float wsum = 0.0;
    float fallbackW = -1.0;
    vec3 fallbackA0 = vec3(0.0);
    for (int ci = 0; ci < int(u.cube_dims.w); ci++) {
        int dx = ci & 1;
        int dy = (ci >> 1) & 1;
        int dz = (ci >> 2) & 1;
        ivec3 cell = base + ivec3(dx, dy, dz);
                if (any(lessThan(cell, ivec3(0))) || any(greaterThanEqual(cell, dims))) {
                    continue;
                }
                if (voxelAt(cell) != 0) {
                    continue;
                }
                int corner = dx | (dy << 1) | (dz << 2);
                vec3 wv = mix(vec3(1.0) - f, f, vec3(float(dx), float(dy), float(dz)));
                float w = wv.x * wv.y * wv.z;
                if (w <= 0.0) {
                    continue;
                }
                if (w > fallbackW) {
                    fallbackW = w;
                    fallbackA0 = imageLoad(gi0, cell).rgb;
                }
                if (!probeInterpolationAllowedWithData(
                    cutData,
                    p,
                    base,
                    octant,
                    corner
                )) {
                    continue;
                }
                a0 += imageLoad(gi0, cell).rgb * w;
                wsum += w;
        }
    if (wsum <= 1e-6) {
        if (fallbackW >= 0.0) {
            return fallbackA0 * SH_C0;
        }
        return hemisphereAmbient(vec3(0.0, 1.0, 0.0));
    }
    return a0 / wsum * SH_C0;
}

void waterFogMarch(vec3 start, vec3 dir, float dist, out float transmit, out vec3 inScatter) {
    const float DENSITY = 0.11;
    int steps = int(u.cube_dims.w) - 2;
    transmit = exp(-DENSITY * dist);
    inScatter = vec3(0.0);
    if (dist <= 1e-5) {
        return;
    }
    float stepLen = dist / float(steps);
    float stepT = exp(-DENSITY * stepLen);
    float runningT = 1.0;
    for (int i = 0; i < steps; i++) {
        float t = (float(i) + 0.5) * stepLen;
        vec3 giS0 = sampleGiS0(start + dir * t);
        vec3 scatter = vec3(0.055, 0.20, 0.30) * giS0 * u.gi_params.x;
        inScatter += scatter * runningT * (1.0 - stepT);
        runningT *= stepT;
    }
}

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec3 world = texelFetch(u_world_color, px, 0).rgb;
    vec3 col = world;

    if (u.water_params.y > 0.5) {
        float depth = texelFetch(u_world_depth, px, 0).r;
        vec2 uv = vec2(px) / vec2(textureSize(u_world_depth, 0));
        vec4 behind = u.inv_view_proj * vec4(uv * 2.0 - 1.0, depth, 1.0);
        behind /= max(behind.w, 1e-6);
        vec3 worldPos = behind.xyz;
        vec3 rayDir = normalize(worldPos - u.camera_pos.xyz);
        float worldDist = distance(worldPos, u.camera_pos.xyz);

        vec4 waterNormal = texelFetch(u_water_normal, px, 0);
        float waterDist = texelFetch(u_water_depth, px, 0).r;
        bool hasWater = waterNormal.a > 0.5 && waterDist > 0.0;
        float exposure = u.gi_params.x;

        vec3 waterPremul = vec3(0.0);
        float waterAlpha = 0.0;
        if (hasWater) {
            vec3 v_pos = u.camera_pos.xyz + rayDir * waterDist;
            vec3 n = normalize(waterNormal.xyz);
            vec3 viewDir = normalize(u.camera_pos.xyz - v_pos);
            vec3 sunDir = normalize(u.sun_dir.xyz);
            float lighting_mode = LIGHTING_MODE;
            bool gi_enabled = lighting_mode > 0.5 && lighting_mode < 1.5;
            bool dda_sun_shadows = lighting_mode > 1.5;
    int traceType = TRACE_TYPE;
            bool impostorTrace = traceType == 0 || traceType == 2;
            int sunViewHint = (gi_enabled && !USE_CSM && impostorTrace)
                ? viewLookup(sunDir)
                : -1;

            float ndl = max(dot(n, sunDir), 0.0);
            float visibility = 1.0;
            if ((gi_enabled || dda_sun_shadows) && ndl > 0.0) {
                if (USE_CSM) {
                    visibility = sampleCsm(v_pos, n, ndl);
                } else {
                    Hit shadowHit;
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
                    if (blocked) {
                        visibility = 0.0;
                    }
                }
            }
            vec3 direct = u.sun_color.rgb * (ndl * visibility);
            vec3 indirect = vec3(0.0);
            if (gi_enabled) {
                indirect = sampleGiBounce(v_pos + n * 0.75, n);
            } else {
                indirect = hemisphereAmbient(n);
            }

            vec3 reflDir = reflect(-viewDir, n);
            float ndv = abs(dot(n, viewDir));
            float viewSide = dot(n, viewDir) >= 0.0 ? 1.0 : -1.0;
            vec3 rayOrigin = v_pos + n * (viewSide * 0.05);
            bool reflectionDda = u.gi_params.w > 0.5;
            int reflViewHint =
                (!reflectionDda && impostorTrace) ? viewLookup(reflDir) : -1;
            Hit rh;
            vec3 reflection;
            bool hit = reflectionDda
                ? ddaWorld(rayOrigin, reflDir, 500.0, rh)
                : traceSceneHint(
                    rayOrigin,
                    reflDir,
                    500.0,
                    reflViewHint,
                    false,
                    rh
                );
            if (hit) {
                reflection = shadeReflectedHit(rh, reflectionDda, reflDir);
            } else {
                reflection = skyRadiance(reflDir);
            }

            float f0 = 0.02;
            float fresnel = f0 + (1.0 - f0) * pow(1.0 - ndv, 5.0);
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
            vec3 body = vec3(0.018, 0.060, 0.075) * indirect;
            float bodyOpacity = 0.22;
            waterAlpha = fresnel + (1.0 - fresnel) * bodyOpacity;
            waterPremul = (reflection * fresnel
                + body * (1.0 - fresnel) * bodyOpacity
                + sunSpec) * exposure;
        }

        if (u.water_params.x > 0.5) {
            if (hasWater) {
                vec3 combined = waterPremul + (1.0 - waterAlpha) * world;
                float transmit;
                vec3 inScatter;
                waterFogMarch(u.camera_pos.xyz, rayDir, waterDist, transmit, inScatter);
                col = inScatter + combined * transmit;
            } else {
                float transmit;
                vec3 inScatter;
                waterFogMarch(u.camera_pos.xyz, rayDir, worldDist, transmit, inScatter);
                col = inScatter + world * transmit;
            }
        } else if (hasWater) {
            float path = max(worldDist - waterDist, 0.0);
            vec3 surfacePoint = u.camera_pos.xyz + rayDir * waterDist;
            float transmit;
            vec3 inScatter;
            waterFogMarch(surfacePoint, rayDir, path, transmit, inScatter);
            vec3 fogged = inScatter + world * transmit;
            col = waterPremul + (1.0 - waterAlpha) * fogged;
        }
    }

    col = col / (1.0 + col);
    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
    out_color = vec4(col, 1.0);
}
