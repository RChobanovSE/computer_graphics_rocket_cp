#version 460 core

in vec3 v_frag_pos;
in vec3 v_normal;
in vec2 v_tex_coord;

uniform sampler2D tex;
uniform vec3 u_light_pos;
uniform vec3 u_light_color;
uniform vec3 u_view_pos;
uniform vec3 u_color;
uniform int u_use_texture;

// Dynamic point light at the rocket engine nozzle
uniform vec3 u_engine_pos;
uniform vec3 u_engine_color;
uniform float u_engine_intensity;

out vec4 o_color;

void main()
{
    vec3 norm = normalize(v_normal);
    vec3 view_dir = normalize(u_view_pos - v_frag_pos);

    // 1. Directional Sun Light (works at any altitude)
    vec3 sun_dir = length(u_light_pos) > 0.001 ? normalize(u_light_pos) : vec3(0.0, 1.0, 0.0);
    vec3 ambient = 0.25 * u_light_color;

    float diff = max(dot(norm, sun_dir), 0.0);
    vec3 diffuse = diff * u_light_color;

    vec3 reflect_dir = reflect(-sun_dir, norm);
    float spec = pow(max(dot(view_dir, reflect_dir), 0.0), 32.0);
    vec3 specular = 0.4 * spec * u_light_color;

    vec3 lighting = ambient + diffuse + specular;

    // 2. Dynamic Engine Point Light (with distance attenuation)
    if (u_engine_intensity > 0.01)
    {
        vec3 to_engine = u_engine_pos - v_frag_pos;
        float dist = length(to_engine);
        vec3 eng_dir = to_engine / max(dist, 0.001);

        float attenuation = 1.0 / (1.0 + 0.14 * dist + 0.07 * dist * dist);
        float eng_diff = max(dot(norm, eng_dir), 0.0);

        lighting += u_engine_color * eng_diff * attenuation * u_engine_intensity;
    }

    vec3 base_color = u_color;
    if (u_use_texture == 1)
    {
        base_color *= texture(tex, v_tex_coord).rgb;
    }

    o_color = vec4(lighting * base_color, 1.0);
}