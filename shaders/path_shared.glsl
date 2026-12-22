#ifndef GITOY_PATH_SHARED_GLSL
#define GITOY_PATH_SHARED_GLSL

const float PATH_MAX_DIST = 500.0;
const float PATH_SHADOW_DIST = 300.0;

uint pathHash(uint x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

// Cosine-weighted hemisphere sampling: pdf = cos(theta) / pi. The Lambert
// cos(theta) / pi factor is therefore already carried by the sampling pdf, so
// throughput only multiplies by albedo at each diffuse hit. Direct-sun NEE
// below applies its own explicit normal-light cosine.
vec3 pathCosineHemisphere(vec3 n, vec2 xi) {
    float r = sqrt(xi.x);
    float phi = 6.28318530718 * xi.y;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - xi.x));
    vec3 up = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, n));
    vec3 bitangent = cross(n, tangent);
    return normalize(tangent * x + bitangent * y + n * z);
}

// Select one of several cosine-hemisphere candidates with probability
// proportional to the probe-predicted incident radiance in that direction.
// The returned scale is the one-sample balance-heuristic weight
// (mean candidate weight / selected weight), so the full path estimator
// remains unbiased for any positive probe-derived weights. The candidate
// count comes from the UBO to keep this loop rolled.
const float PATH_PROBE_WEIGHT_FLOOR = 0.05;

vec3 pathProbeGuidedDirection(
    vec3 position,
    vec3 normal,
    vec2 xi,
    uint seed,
    out float importanceWeight
) {
    importanceWeight = 1.0;
    if (u.gi_params.y > 0.5 && u.gi_params.y < 1.5) {
        vec3 sh[9];
        if (giPureProbeSH(position + normal * 0.75, sh)) {
            int candidateCount = int(u.cube_dims.w) - 6;
            float weightSum = 0.0;
            float selectedWeight = 0.0;
            vec3 selected = vec3(0.0);
            uint rng = pathHash(seed ^ 0xC2B2AE35u);
            for (int i = 0; i < candidateCount; i++) {
                rng = pathHash(rng + 0x9E3779B9u);
                vec2 candidateXi = vec2(
                    float(rng & 0xFFFFFFu) / 16777216.0,
                    float((rng >> 8) & 0xFFFFFFu) / 16777216.0
                );
                vec3 direction = pathCosineHemisphere(normal, candidateXi);
                rng = pathHash(rng ^ 0x85EBCA6Bu);
                float pick = float(rng & 0xFFFFFFu) / 16777216.0;
                float luminance = max(
                    dot(
                        giEvaluateL2(sh, direction),
                        vec3(0.2126, 0.7152, 0.0722)
                    ),
                    0.0
                );
                float w = luminance + PATH_PROBE_WEIGHT_FLOOR;
                weightSum += w;
                if (pick * weightSum < w) {
                    selected = direction;
                    selectedWeight = w;
                }
            }
            importanceWeight = weightSum
                / (float(candidateCount) * max(selectedWeight, 1e-6));
            return selected;
        }
    }
    return pathCosineHemisphere(normal, xi);
}

vec3 pathDirectSun(vec3 position, vec3 normal, bool backface) {
    if (backface) {
        return vec3(0.0);
    }
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float ndl = max(dot(normal, sunDir), 0.0);
    if (ndl <= 0.0) {
        return vec3(0.0);
    }
    Hit shadowHit;
    // Keep this in line with the bounce-ray bias. The 0.6 bias used by probe
    // updates (to clear impostor-cell boundaries) moves the shadow origin past
    // door and wall corners, leaking sunlit GI into the adjacent room.
    if (raycastWorld(
        position + normal * 0.05,
        sunDir,
        PATH_SHADOW_DIST,
        shadowHit
    )) {
        return vec3(0.0);
    }
    return u.sun_color.rgb * ndl;
}

vec3 pathSample(vec3 position, vec3 normal, vec2 xi, uint seed) {
    vec3 radiance = vec3(0.0);
    vec3 throughput = vec3(1.0);
    float importanceWeight = 1.0;
    float directionWeight;
    vec3 direction = pathProbeGuidedDirection(
        position,
        normal,
        xi,
        seed,
        directionWeight
    );
    importanceWeight *= directionWeight;
    vec3 origin = position + normal * 0.05;
    uint rng = seed;
    // Four indirect surface hits per path after the primary surface. The
    // runtime-opaque bound keeps this loop rolled rather than expanding four
    // nested copies of the complete bounce into the shader.
    int maxHits = int(u.cube_dims.w) / 2;
    for (int b = 0; b < maxHits; b++) {
        Hit hit;
        if (!raycastWorld(origin, direction, PATH_MAX_DIST, hit)) {
            radiance += throughput * importanceWeight * skyRadiance(direction);
            break;
        }
        vec3 hitNormal = normalize(hit.normal);
        if (dot(hitNormal, -direction) < 0.0) {
            hitNormal = -hitNormal;
        }
        throughput *= hit.albedo;
        // Lambert direct-sun next-event estimate: albedo * (N.L / pi) with
        // the scene's calibrated sun_color convention, times visibility.
        radiance += throughput * pathDirectSun(
            hit.pos,
            hitNormal,
            hit.backface
        ) * importanceWeight;
        rng = pathHash(rng ^ 0x9E3779B9u);
        vec2 nextXi = vec2(
            float(rng & 0xFFFFFFu) / 16777216.0,
            float((rng >> 8) & 0xFFFFFFu) / 16777216.0
        );
        uint nextSeed = pathHash(rng ^ 0x85EBCA6Bu);
        direction = pathProbeGuidedDirection(
            hit.pos,
            hitNormal,
            nextXi,
            nextSeed,
            directionWeight
        );
        importanceWeight *= directionWeight;
        origin = hit.pos + hitNormal * 0.05;
    }
    return radiance;
}

vec3 pathVolumeRadiance(vec3 p, vec3 direction, uint seed) {
    Hit hit;
    if (!raycastWorld(p, direction, PATH_MAX_DIST, hit)) {
        return skyRadiance(direction);
    }
    vec3 normal = normalize(hit.normal);
    vec3 scatterNormal = normal;
    if (dot(scatterNormal, -direction) < 0.0) {
        scatterNormal = -scatterNormal;
    }
    uint next = pathHash(seed ^ 0x85EBCA6Bu);
    vec2 xi = vec2(
        float(next & 0xFFFFFFu) / 16777216.0,
        float((next >> 8) & 0xFFFFFFu) / 16777216.0
    );
    vec3 indirect = pathSample(
        hit.pos,
        scatterNormal,
        xi,
        pathHash(next ^ 0xA511E9B3u)
    );
    return hit.albedo * (pathDirectSun(hit.pos, normal, hit.backface) + indirect);
}

vec3 pathFogS0(vec3 p, ivec2 pixel, int step) {
    ivec3 ip = ivec3(floor(p * 8.0));
    uint seed = pathHash(
        uint(ip.x) * 73856093u
        ^ uint(ip.y) * 19349663u
        ^ uint(ip.z) * 83492791u
        ^ uint(pixel.x) * 19349663u
        ^ uint(pixel.y) * 83492791u
        ^ (uint(step) + 1u) * 2654435761u
        ^ 0x9E3779B9u
    );
    int samples = int(u.cube_dims.w) / 2;
    float rotation = 6.28318530718
        * float(pathHash(seed) & 0xFFFFFFu) / 16777216.0;
    float cs = cos(rotation);
    float sn = sin(rotation);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < samples; i++) {
        vec3 direction = giUniformProbeDirection(i, samples);
        direction.xz = vec2(
            direction.x * cs - direction.z * sn,
            direction.x * sn + direction.z * cs
        );
        uint s = pathHash(seed ^ (uint(i) + 1u) * 0x9E3779B9u);
        sum += pathVolumeRadiance(p, direction, s);
    }
    return sum / float(samples);
}

void pathWaterFogMarch(
    vec3 start,
    vec3 dir,
    float dist,
    ivec2 pixel,
    out float transmit,
    out vec3 inScatter
) {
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
        vec3 giS0 = pathFogS0(start + dir * t, pixel, i);
        vec3 scatter = vec3(0.055, 0.20, 0.30) * giS0;
        inScatter += scatter * runningT * (1.0 - stepT);
        runningT *= stepT;
    }
}

#endif
