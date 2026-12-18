#version 460

layout(set = 0, binding = 0) uniform sampler2D u_scene;
layout(location = 0) out vec4 out_color;

void main() {
    vec3 col = texelFetch(u_scene, ivec2(gl_FragCoord.xy), 0).rgb;
    col = col / (1.0 + col);
    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
    out_color = vec4(col, 1.0);
}
