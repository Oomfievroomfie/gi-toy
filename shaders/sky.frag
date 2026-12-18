#version 460
#extension GL_GOOGLE_include_directive : require

#define UBO_BINDING 0
#define ATLAS_BINDING 1
#define BC1_BINDING 6
#define BC4_BINDING 7
#define VOXEL_BINDING 8
#include "common.glsl"

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 out_color;

void main() {
    vec4 farPoint = u.inv_view_proj * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(farPoint.xyz / farPoint.w - u.camera_pos.xyz);

    vec3 sky = skyRadiance(dir);
    float sun = max(dot(dir, normalize(u.sun_dir.xyz)), 0.0);
    // A soft glow plus a small disc; GI rays only see the dome without the
    // disc so the direct sun is not counted twice.
    sky += u.sun_color.rgb * (0.055 * pow(sun, 48.0) + 3.0 * pow(sun, 1200.0));

    vec3 col = sky * u.gi_params.x;
    col = col / (1.0 + col);
    col = pow(col, vec3(1.0 / 2.2));
    out_color = vec4(col, 1.0);
}
