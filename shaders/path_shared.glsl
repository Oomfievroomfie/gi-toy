#ifndef GITOY_PATH_SHARED_GLSL
#define GITOY_PATH_SHARED_GLSL

const float PATH_MAX_DIST = 500.0;
const float PATH_SHADOW_DIST = 300.0;

// PATH traces all surfaces two-sided. SURFEL radiance is built on front-face
// hits, so its rays deliberately cull backfaces: a surfel inside an object
// must be able to trace away through the backs of its enclosure to find light,
// rather than bouncing around the inside of the solid and staying black.
bool pathTraceSurface(vec3 origin, vec3 dir, float maxDist, out Hit hit) {
#ifdef PATH_CULL_BACKFACES
    return raycastWorldFrontfaceFast(origin, dir, maxDist, hit);
#else
    return raycastWorld(origin, dir, maxDist, hit);
#endif
}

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

// Resampled importance sampling for the first diffuse direction. Draw two
// independent cosine-hemisphere proposals and choose one by weighted reservoir
// sampling. The target weight is the probe-predicted incident-radiance
// luminance along the candidate direction, clamped nonnegative and given a
// positive floor so every proposal is selectable. Since the candidates come
// from cosine sampling, the RIS output weight is simply
// mean(candidateWeight) / selectedWeight. Multiplying the whole suffix by that
// weight is unbiased for any positive probe weights; the probe field only
// changes the noise distribution, never the expected image. The count comes
// from the UBO to keep this loop rolled. Only the first direction is guided:
// that avoids paying the target evaluation at every bounce.
const float PATH_PROBE_WEIGHT_FLOOR = 0.05;

vec3 pathProbeGuidedDirection(
    vec3 position,
    vec3 normal,
    vec2 xi,
    uint seed,
    out float importanceWeight
) {
    importanceWeight = 1.0;
    if (u.surfel_params.z > 0.5) {
        float sh[9];
        if (giPureProbeLuminanceSH(position + normal * 0.75, sh)) {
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
                    giEvaluateProbeRadianceLuminance(sh, direction),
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
    // Keep this in line with the bounce-ray bias. The 0.6 bias used by probe
    // updates (to clear impostor-cell boundaries) moves the shadow origin past
    // door and wall corners, leaking sunlit GI into the adjacent room.
#ifdef PATH_CULL_BACKFACES
    if (raycastWorldFrontfaceOccluded(
        position + normal * 0.05,
        sunDir,
        PATH_SHADOW_DIST
    )) {
        return vec3(0.0);
    }
#else
    Hit shadowHit;
    if (pathTraceSurface(
        position + normal * 0.05,
        sunDir,
        PATH_SHADOW_DIST,
        shadowHit
    )) {
        return vec3(0.0);
    }
#endif
    return u.sun_color.rgb * ndl;
}

vec3 pathSampleTracked(
    vec3 position,
    vec3 normal,
    vec2 xi,
    uint seed,
    bool trackBackface,
    out bool firstStepCrossedBackface
) {
    vec3 radiance = vec3(0.0);
    vec3 throughput = vec3(1.0);
    float importanceWeight = 1.0;
    firstStepCrossedBackface = false;
#ifdef PATH_UNGUIDED
    // SURFEL radiance is estimated only from its own world-space path.
    // Compile the probe-guidance lookup out instead of relying on a runtime
    // flag to keep DDGI from acting as a radiance oracle.
    vec3 direction = pathCosineHemisphere(normal, xi);
#else
    vec3 direction = pathProbeGuidedDirection(
        position,
        normal,
        xi,
        seed,
        importanceWeight
    );
#endif
    vec3 origin = position + normal * 0.05;
    uint rng = seed;
    // Four indirect surface hits per path after the primary surface. The
    // runtime-opaque bound keeps this loop rolled rather than expanding four
    // nested copies of the complete bounce into the shader.
    int maxHits = int(u.cube_dims.w) / 2;
    for (int b = 0; b < maxHits; b++) {
        Hit hit;
        bool hitSurface;
#ifdef PATH_CULL_BACKFACES
        if (b == 0 && trackBackface) {
            // The first ray is from the surfel itself. Record whether it had
            // to pass through backfaces before reaching its accepted hit/sky.
            hitSurface = raycastWorldFrontfaceTrackedFast(
                origin, direction, PATH_MAX_DIST, hit, firstStepCrossedBackface
            );
        } else {
            hitSurface = pathTraceSurface(origin, direction, PATH_MAX_DIST, hit);
        }
#else
        hitSurface = pathTraceSurface(origin, direction, PATH_MAX_DIST, hit);
#endif
        if (!hitSurface) {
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
        direction = pathCosineHemisphere(hitNormal, nextXi);
        origin = hit.pos + hitNormal * 0.05;
    }
    return radiance;
}

vec3 pathSample(vec3 position, vec3 normal, vec2 xi, uint seed) {
    bool ignoredBackfaceCrossing;
    return pathSampleTracked(
        position, normal, xi, seed, false, ignoredBackfaceCrossing
    );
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
