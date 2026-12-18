#version 460

layout(push_constant) uniform Push {
    mat4 light_vp;
} pc;

layout(location = 0) in vec3 in_pos;

void main() {
    gl_Position = pc.light_vp * vec4(in_pos, 1.0);
}
