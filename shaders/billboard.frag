#version 460
#extension GL_GOOGLE_include_directive : require

// Renders a metacube impostor as a billboard (its selected view's image plane).
// The billboard is depth-tested using the depth texel, and a single basic
// non-POM parallax/displacement step shifts the view lookup to compensate for
// the angle between the actual camera and the chosen view direction.
#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

layout(location = 0) in vec3 v_pos;
layout(location = 1) in vec2 v_local;
layout(location = 2) flat in int v_view;

layout(location = 0) out vec4 out_color;

vec4 sampleView(int view, int layer, vec2 normUV) {
    vec2 uv = impostorUV(view, normUV.x, normUV.y);
    vec3 color = textureLod(u_bc1, vec3(uv, float(layer)), 0.0).rgb;
    float depth = textureLod(u_bc4, vec3(uv, float(layer)), 0.0).r;
    return vec4(color, depth);
}

float viewAlpha(int view, int layer, vec2 normUV) {
    vec2 uv = impostorUV(view, normUV.x, normUV.y);
    return textureLod(u_bc1, vec3(uv, float(layer)), 0.0).a;
}

void main() {
    vec3 N = u.view_n[v_view].xyz;
    vec3 U = u.view_u[v_view].xyz;
    vec3 V = u.view_v[v_view].xyz;

    // Recover the cube centre from the billboard-plane position and the local
    // view coordinates, then derive the texture-array layer from it.
    vec3 center = v_pos - R_BOUND * (v_local.x * U + v_local.y * V);
    ivec3 cube = ivec3(floor(center / float(CUBE_SIZE) + 1e-4));
    ivec3 cd = u.cube_dims.xyz;
    int layer = cube.x + cd.x * (cube.y + cd.y * cube.z);

    vec4 base = sampleView(v_view, layer, v_local);

    // Basic non-POM displacement: one depth sample gives the surface offset z
    // along the view normal. Slide the view lookup along the camera-to-texel
    // line so it hits the billboard plane where the camera actually sees it.
    // Empty BC4 texels carry depth filled from a neighboring occupied texel,
    // so the same reprojection applies before testing the cutout; the cutout
    // edge moves together with the depth and is tested at the shifted lookup.
    float z0 = ((base.a - 0.01) / 0.99 * 2.0 - 1.0) * R_BOUND;
    vec3 camLocal = vec3(
        dot(u.camera_pos.xyz - center, U),
        dot(u.camera_pos.xyz - center, V),
        dot(u.camera_pos.xyz - center, N)
    );
    float ez = max(camLocal.z, 0.25);
    vec2 b = v_local * R_BOUND;
    vec2 shifted = b + (camLocal.xy - b) * (z0 / ez);
    vec4 sample1 = sampleView(v_view, layer, shifted / R_BOUND);

    if (viewAlpha(v_view, layer, shifted / R_BOUND) <= 0.5) {
        discard;
    }
    vec3 color = sample1.rgb;
    float z = ((sample1.a - 0.01) / 0.99 * 2.0 - 1.0) * R_BOUND;

    // Place the fragment on the camera ray through this billboard texel at the
    // displaced depth so the depth buffer can sort the billboards.
    vec2 surfaceXY = b + (camLocal.xy - b) * (z / ez);
    vec3 surface = center + U * surfaceXY.x + V * surfaceXY.y + N * z;
    vec4 clip = u.view_proj * vec4(surface, 1.0);
    if (clip.w <= 0.0) {
        discard;
    }
    gl_FragDepth = clamp(clip.z / clip.w, 0.0, 1.0);

    // Simple impostor lighting only; no actual-world shadows, DDA, or GI.
    vec3 sunDir = normalize(u.sun_dir.xyz);
    float ndl = max(dot(N, sunDir), 0.0);
    vec3 ambient = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, 0.5) * 0.65;
    vec3 lit = color * (u.sun_color.rgb * (ndl * 0.55) + ambient);
    lit *= u.gi_params.x;
    lit = lit / (1.0 + lit);
    lit = pow(lit, vec3(1.0 / 2.2));
    out_color = vec4(lit, 1.0);
}
