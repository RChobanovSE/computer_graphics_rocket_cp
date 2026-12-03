#include "glad/glad.h"

#include "ui.h"
#include "structs.h"
#include "vendor/stb_image.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <unordered_map>
#include <vector>
#include <string>

constexpr float PI = 3.14159265359f;
constexpr int MAX_PARTICLES = 1500;
constexpr int NUM_STARS = 350;

struct Mesh
{
    unsigned int vao = 0;
    unsigned int vbo = 0;
    int vertex_count = 0;
};

struct Particle
{
    glm::vec3 pos = glm::vec3(0.0f);
    glm::vec3 vel = glm::vec3(0.0f);
    float life = 0.0f;
    float max_life = 1.0f;
    float size = 1.0f;
    bool is_smoke = false;
};

struct PointVertex
{
    glm::vec3 pos;
    glm::vec4 color;
    float size;
};

/* Embedded shaders for soft circular particles and stars */
static const char* PARTICLE_VERTEX_SHADER = R"(
#version 460 core
layout(location = 0) in vec3 i_pos;
layout(location = 1) in vec4 i_color;
layout(location = 2) in float i_size;

uniform mat4 u_view;
uniform mat4 u_projection;

out vec4 v_color;

void main()
{
    v_color = i_color;
    vec4 clip_pos = u_projection * u_view * vec4(i_pos, 1.0);
    gl_Position = clip_pos;
    gl_PointSize = clamp(i_size * 520.0 / max(clip_pos.w, 0.1), 1.5, 130.0);
}
)";

static const char* PARTICLE_FRAGMENT_SHADER = R"(
#version 460 core
in vec4 v_color;
out vec4 o_color;

void main()
{
    vec2 coord = gl_PointCoord - vec2(0.5);
    float dist = length(coord);
    if (dist > 0.5)
        discard;

    float soft = smoothstep(0.5, 0.05, dist);
    o_color = vec4(v_color.rgb, soft * v_color.a);
}
)";

static std::unordered_map<std::string, int> g_uniform_locations;
static unsigned int g_program = 0;
static unsigned int g_particle_program = 0;

static glm::vec3 g_light_color = glm::vec3(1.0f, 0.98f, 0.95f);

/* Orbital camera parameters */
static float g_cam_angle = 0.4f;
static float g_cam_distance = 16.0f;
static float g_cam_height_offset = 5.0f;

/* Launch tower arm animation */
static float g_arm_offset = 0.0f;

/* Procedural 3D meshes */
static Mesh g_cube_mesh;
static Mesh g_cylinder_mesh;
static Mesh g_cone_mesh;

/* Particle system & starfield GPU buffers */
static std::vector<Particle> g_particles;
static std::vector<glm::vec3> g_star_offsets;
static unsigned int g_particle_vao = 0;
static unsigned int g_particle_vbo = 0;
static float g_spawn_timer = 0.0f;

static void set_view(unsigned int);
static void set_projection(unsigned int);

static float rand_float(float min_val, float max_val)
{
    float r = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
    return min_val + r * (max_val - min_val);
}

static unsigned int gl_print_error(void)
{
    unsigned int error = glGetError();
    if (error == 0)
        std::cout << "No GL errors." << std::endl;
    else
        std::cerr << "GL Error: " << error << std::endl;
    return error;
}

static void glfw_error_callback(int error, const char* description)
{
    std::cerr << "GLFW Error: " << error << " " << description << std::endl;
}

static void key_callback(GLFWwindow* window, int key, int scancode, int action, int mode)
{
    if (action == GLFW_RELEASE)
        return;

    switch (key)
    {
    case GLFW_KEY_ESCAPE:
        glfwSetWindowShouldClose(window, true);
        break;
    case GLFW_KEY_X:
        gl_print_error();
        break;
    case GLFW_KEY_A:
        g_cam_angle -= 0.08f;
        break;
    case GLFW_KEY_D:
        g_cam_angle += 0.08f;
        break;
    case GLFW_KEY_W:
        g_cam_distance = std::max(4.0f, g_cam_distance - 0.5f);
        break;
    case GLFW_KEY_S:
        g_cam_distance = std::min(60.0f, g_cam_distance + 0.5f);
        break;
    case GLFW_KEY_SPACE:
        if (action == GLFW_PRESS)
            cg::sim.launched = true;
        break;
    case GLFW_KEY_F:
        if (action == GLFW_PRESS)
            cg::sim.do_separate = true;
        break;
    case GLFW_KEY_R:
        if (action == GLFW_PRESS)
            cg::sim.do_reset = true;
        break;
    default:
        break;
    }
}

static void size_callback(GLFWwindow* window, int width, int height)
{
    if (width == 0 || height == 0)
        return;

    glViewport(0, 0, width, height);
    cg::perspective.aspect = static_cast<float>(width) / height;

    glUseProgram(g_program);
    set_projection(g_program);
    glUseProgram(g_particle_program);
    set_projection(g_particle_program);
}

GLFWwindow* init_window(void)
{
    glfwSetErrorCallback(glfw_error_callback);
    if (glfwInit() == GLFW_FALSE)
        return nullptr;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, cg::version.gl_major);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, cg::version.gl_minor);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    glfwWindowHint(GLFW_SAMPLES, 4);

    GLFWwindow* const window = glfwCreateWindow(cg::window.window_width,
        cg::window.window_height,
        "Rocket Launch Simulation - OpenGL",
        nullptr,
        nullptr);
    if (window == nullptr)
        return nullptr;

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetKeyCallback(window, key_callback);
    glfwSetWindowSizeCallback(window, size_callback);
    gladLoadGL();

    return window;
}

static float get_space_factor()
{
    return glm::clamp(cg::sim.altitude / 120.0f, 0.0f, 1.0f);
}

static void clear(void)
{
    glm::vec3 sky_day = glm::vec3(0.35f, 0.55f, 0.80f);
    glm::vec3 sky_space = glm::vec3(0.02f, 0.02f, 0.06f);
    glm::vec3 sky = glm::mix(sky_day, sky_space, get_space_factor());

    glClearColor(sky.x, sky.y, sky.z, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

static void cleanup_window(GLFWwindow* window)
{
    glfwDestroyWindow(window);
    glfwTerminate();
}

static std::optional<std::string> read_shader(const std::string& path)
{
    std::string result;
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in.good())
        return std::nullopt;

    in.seekg(0, std::ios::end);
    size_t size = in.tellg();
    if (size == static_cast<size_t>(-1))
        return std::nullopt;

    result.resize(size);
    in.seekg(0, std::ios::beg);
    in.read(&result[0], size);

#ifdef __APPLE__
    if (result.starts_with("#version") == false)
        return std::nullopt;
    const auto nl = result.find("\n");
    result.replace(0, nl, cg::version.glsl_version);
#endif

    return result;
}

static unsigned int compile_shader(const std::string shader_source, unsigned int type)
{
    unsigned int shader = glCreateShader(type);
    const char* c_str = shader_source.c_str();
    glShaderSource(shader, 1, &c_str, nullptr);
    glCompileShader(shader);

    int is_compiled = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &is_compiled);
    if (is_compiled == 0)
    {
        int length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        std::string log(length, '\0');
        glGetShaderInfoLog(shader, length, nullptr, &log[0]);

        std::string type_s = type == GL_VERTEX_SHADER ? "vertex" : "fragment";
        std::cerr << "Failed to compile " << type_s << " shader:\n" << log << std::endl;
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

static unsigned int create_shader(const std::string& vertex_source, const std::string& fragment_source)
{
    unsigned int program = glCreateProgram();
    unsigned int vertex_shader = compile_shader(vertex_source, GL_VERTEX_SHADER);
    if (vertex_shader == 0) return 0;
    unsigned int fragment_shader = compile_shader(fragment_source, GL_FRAGMENT_SHADER);
    if (fragment_shader == 0) return 0;

    glAttachShader(program, vertex_shader);
    glAttachShader(program, fragment_shader);
    glLinkProgram(program);
    glValidateProgram(program);

    glDeleteShader(vertex_shader);
    glDeleteShader(fragment_shader);
    return program;
}

/* Uniform cache keyed by (program + name) so multiple shaders do not collide */
static int get_uniform_location(unsigned int program, const std::string& location)
{
    std::string key = std::to_string(program) + ":" + location;
    if (g_uniform_locations.find(key) != g_uniform_locations.end())
        return g_uniform_locations[key];

    int uniform = glGetUniformLocation(program, location.c_str());
    g_uniform_locations[key] = uniform;
    return uniform;
}

static void set_int(unsigned int program, int value, const std::string& location)
{
    int uniform = get_uniform_location(program, location);
    if (uniform != -1) glUniform1i(uniform, value);
}

static void set_float(unsigned int program, float value, const std::string& location)
{
    int uniform = get_uniform_location(program, location);
    if (uniform != -1) glUniform1f(uniform, value);
}

static void set_vec3(unsigned int program, const glm::vec3& vector, const std::string& location)
{
    int uniform = get_uniform_location(program, location);
    if (uniform != -1) glUniform3fv(uniform, 1, glm::value_ptr(vector));
}

static void set_matrix(unsigned int program, const glm::mat4& matrix, const std::string& location)
{
    int uniform = get_uniform_location(program, location);
    if (uniform != -1) glUniformMatrix4fv(uniform, 1, false, glm::value_ptr(matrix));
}

static void set_view(unsigned int program)
{
    glm::mat4 view = glm::lookAt(cg::camera.eye, cg::camera.center, cg::camera.up);
    set_matrix(program, view, "u_view");
    set_vec3(program, cg::camera.eye, "u_view_pos");
}

static void set_projection(unsigned int program)
{
    glm::mat4 projection = glm::perspective(cg::perspective.fov,
        cg::perspective.aspect,
        cg::perspective.z_near,
        cg::perspective.z_far);
    set_matrix(program, projection, "u_projection");
}

static Mesh upload_mesh(const std::vector<float>& vertices)
{
    Mesh mesh;
    mesh.vertex_count = static_cast<int>(vertices.size() / 8);

    glGenVertexArrays(1, &mesh.vao);
    glGenBuffers(1, &mesh.vbo);

    glBindVertexArray(mesh.vao);
    glBindBuffer(GL_ARRAY_BUFFER, mesh.vbo);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);

    glVertexAttribPointer(0, 3, GL_FLOAT, false, 8 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, false, 8 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 2, GL_FLOAT, false, 8 * sizeof(float), (void*)(6 * sizeof(float)));
    glEnableVertexAttribArray(2);

    glBindVertexArray(0);
    return mesh;
}

static void push_vertex(std::vector<float>& v, glm::vec3 pos, glm::vec3 norm, glm::vec2 uv)
{
    v.insert(v.end(), { pos.x, pos.y, pos.z, norm.x, norm.y, norm.z, uv.x, uv.y });
}

static Mesh create_cube()
{
    std::vector<float> vertices = {
        // Front
        -0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 0.0f,
         0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 0.0f,
         0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 1.0f,
         0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  1.0f, 1.0f,
        -0.5f,  0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 1.0f,
        -0.5f, -0.5f,  0.5f,  0.0f,  0.0f,  1.0f,  0.0f, 0.0f,
        // Back
        -0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 0.0f,
         0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 0.0f,
         0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 1.0f,
         0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  1.0f, 1.0f,
        -0.5f,  0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 1.0f,
        -0.5f, -0.5f, -0.5f,  0.0f,  0.0f, -1.0f,  0.0f, 0.0f,
        // Left
        -0.5f, -0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 0.0f,
        -0.5f,  0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 0.0f,
        -0.5f,  0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 1.0f,
        -0.5f,  0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  1.0f, 1.0f,
        -0.5f, -0.5f,  0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 1.0f,
        -0.5f, -0.5f, -0.5f, -1.0f,  0.0f,  0.0f,  0.0f, 0.0f,
        // Right
         0.5f, -0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 0.0f,
         0.5f,  0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 0.0f,
         0.5f,  0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 1.0f,
         0.5f,  0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  1.0f, 1.0f,
         0.5f, -0.5f,  0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 1.0f,
         0.5f, -0.5f, -0.5f,  1.0f,  0.0f,  0.0f,  0.0f, 0.0f,
         // Top
         -0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 0.0f,
          0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 0.0f,
          0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 1.0f,
          0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  1.0f, 1.0f,
         -0.5f,  0.5f,  0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 1.0f,
         -0.5f,  0.5f, -0.5f,  0.0f,  1.0f,  0.0f,  0.0f, 0.0f,
         // Bottom
         -0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 0.0f,
          0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 0.0f,
          0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 1.0f,
          0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  1.0f, 1.0f,
         -0.5f, -0.5f,  0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 1.0f,
         -0.5f, -0.5f, -0.5f,  0.0f, -1.0f,  0.0f,  0.0f, 0.0f
    };
    return upload_mesh(vertices);
}

static Mesh create_cylinder(int segments = 32)
{
    std::vector<float> v;
    float r = 0.5f;

    for (int i = 0; i < segments; ++i)
    {
        float a0 = (2.0f * PI * i) / segments;
        float a1 = (2.0f * PI * (i + 1)) / segments;

        float x0 = r * cos(a0), z0 = r * sin(a0);
        float x1 = r * cos(a1), z1 = r * sin(a1);

        glm::vec3 n0 = glm::normalize(glm::vec3(x0, 0.0f, z0));
        glm::vec3 n1 = glm::normalize(glm::vec3(x1, 0.0f, z1));

        float u0 = 1.0f - static_cast<float>(i) / segments;
        float u1 = 1.0f - static_cast<float>(i + 1) / segments;

        push_vertex(v, { x0, -0.5f, z0 }, n0, { u0, 0.0f });
        push_vertex(v, { x1, -0.5f, z1 }, n1, { u1, 0.0f });
        push_vertex(v, { x1,  0.5f, z1 }, n1, { u1, 1.0f });

        push_vertex(v, { x1,  0.5f, z1 }, n1, { u1, 1.0f });
        push_vertex(v, { x0,  0.5f, z0 }, n0, { u0, 1.0f });
        push_vertex(v, { x0, -0.5f, z0 }, n0, { u0, 0.0f });

        push_vertex(v, { 0.0f, 0.5f, 0.0f }, { 0.0f, 1.0f, 0.0f }, { 0.5f, 0.5f });
        push_vertex(v, { x0,   0.5f, z0 }, { 0.0f, 1.0f, 0.0f }, { u0, 1.0f });
        push_vertex(v, { x1,   0.5f, z1 }, { 0.0f, 1.0f, 0.0f }, { u1, 1.0f });

        push_vertex(v, { 0.0f, -0.5f, 0.0f }, { 0.0f, -1.0f, 0.0f }, { 0.5f, 0.5f });
        push_vertex(v, { x1,   -0.5f, z1 }, { 0.0f, -1.0f, 0.0f }, { u1, 0.0f });
        push_vertex(v, { x0,   -0.5f, z0 }, { 0.0f, -1.0f, 0.0f }, { u0, 0.0f });
    }
    return upload_mesh(v);
}

static Mesh create_cone(int segments = 32)
{
    std::vector<float> v;
    float r = 0.5f;

    for (int i = 0; i < segments; ++i)
    {
        float a0 = (2.0f * PI * i) / segments;
        float a1 = (2.0f * PI * (i + 1)) / segments;

        float x0 = r * cos(a0), z0 = r * sin(a0);
        float x1 = r * cos(a1), z1 = r * sin(a1);

        glm::vec3 n0 = glm::normalize(glm::vec3(cos(a0), 0.5f, sin(a0)));
        glm::vec3 n1 = glm::normalize(glm::vec3(cos(a1), 0.5f, sin(a1)));
        glm::vec3 n_tip = glm::normalize(n0 + n1);

        push_vertex(v, { x0, -0.5f, z0 }, n0, { 0.0f, 0.0f });
        push_vertex(v, { x1, -0.5f, z1 }, n1, { 1.0f, 0.0f });
        push_vertex(v, { 0.0f, 0.5f, 0.0f }, n_tip, { 0.5f, 1.0f });

        push_vertex(v, { 0.0f, -0.5f, 0.0f }, { 0.0f, -1.0f, 0.0f }, { 0.5f, 0.5f });
        push_vertex(v, { x1,   -0.5f, z1 }, { 0.0f, -1.0f, 0.0f }, { 1.0f, 0.0f });
        push_vertex(v, { x0,   -0.5f, z0 }, { 0.0f, -1.0f, 0.0f }, { 0.0f, 0.0f });
    }
    return upload_mesh(v);
}

static void draw_part(const Mesh& mesh,
    const glm::mat4& parent_matrix,
    const glm::vec3& local_pos,
    const glm::vec3& scale,
    float rot_y_deg,
    const glm::vec3& color,
    bool use_texture = false)
{
    glm::mat4 model = parent_matrix;
    model = glm::translate(model, local_pos);
    model = glm::rotate(model, glm::radians(rot_y_deg), glm::vec3(0.0f, 1.0f, 0.0f));
    model = glm::scale(model, scale);

    set_matrix(g_program, model, "u_model");
    set_vec3(g_program, color, "u_color");
    set_int(g_program, use_texture ? 1 : 0, "u_use_texture");

    glBindVertexArray(mesh.vao);
    glDrawArrays(GL_TRIANGLES, 0, mesh.vertex_count);
}

static unsigned int init_texture(const std::string& path)
{
    int w = 0, h = 0, bpp = 0;
    stbi_set_flip_vertically_on_load(1);
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &bpp, 4);
    if (!data)
    {
        std::cerr << "Failed to load texture: " << path << std::endl;
        return 0;
    }

    unsigned int texture = 0;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
    glGenerateMipmap(GL_TEXTURE_2D);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture);
    stbi_image_free(data);
    return texture;
}

static unsigned int init_program(const std::string& vertex_path, const std::string& fragment_path)
{
    const auto v_src = read_shader(vertex_path);
    const auto f_src = read_shader(fragment_path);
    if (!v_src.has_value() || !f_src.has_value())
    {
        std::cerr << "Failed to read shaders." << std::endl;
        return 0;
    }
    return create_shader(v_src.value(), f_src.value());
}

static void init_particles_and_stars()
{
    g_particles.reserve(MAX_PARTICLES);

    // Generate random stars on a distant sphere around the camera
    g_star_offsets.reserve(NUM_STARS);
    for (int i = 0; i < NUM_STARS; ++i)
    {
        float theta = rand_float(0.0f, 2.0f * PI);
        float phi = acos(rand_float(-1.0f, 1.0f));
        float dist = rand_float(180.0f, 260.0f);
        g_star_offsets.push_back(glm::vec3(
            dist * sin(phi) * cos(theta),
            dist * cos(phi),
            dist * sin(phi) * sin(theta)
        ));
    }

    glGenVertexArrays(1, &g_particle_vao);
    glGenBuffers(1, &g_particle_vbo);

    glBindVertexArray(g_particle_vao);
    glBindBuffer(GL_ARRAY_BUFFER, g_particle_vbo);
    glBufferData(GL_ARRAY_BUFFER,
        (MAX_PARTICLES + NUM_STARS) * sizeof(PointVertex),
        nullptr,
        GL_DYNAMIC_DRAW);

    // 0: pos (3), 1: color (4), 2: size (1)
    glVertexAttribPointer(0, 3, GL_FLOAT, false, sizeof(PointVertex), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 4, GL_FLOAT, false, sizeof(PointVertex), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(2, 1, GL_FLOAT, false, sizeof(PointVertex), (void*)(7 * sizeof(float)));
    glEnableVertexAttribArray(2);

    glBindVertexArray(0);
}

static void init(void)
{
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_MULTISAMPLE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glEnable(GL_PROGRAM_POINT_SIZE);

    g_cube_mesh = create_cube();
    g_cylinder_mesh = create_cylinder(32);
    g_cone_mesh = create_cone(32);

    init_texture("resources/textures/tu_white.png");
    init_particles_and_stars();

    g_program = init_program("resources/shaders/tex_v.glsl",
        "resources/shaders/tex_f.glsl");
    g_particle_program = create_shader(PARTICLE_VERTEX_SHADER,
        PARTICLE_FRAGMENT_SHADER);

    if (g_program == 0 || g_particle_program == 0)
        return;

    glUseProgram(g_program);
    set_projection(g_program);
    set_vec3(g_program, g_light_color, "u_light_color");
    set_int(g_program, 0, "tex");

    glUseProgram(g_particle_program);
    set_projection(g_particle_program);
}

/*
 * Returns the world position of the currently firing rocket nozzle.
 */
static glm::vec3 get_active_nozzle_pos()
{
    float nozzle_y = cg::sim.stage_separated
        ? (cg::sim.altitude + 4.45f)
        : (cg::sim.altitude + 0.30f);
    return glm::vec3(0.0f, nozzle_y, 0.0f);
}

static void update_particles(float dt)
{
    auto& s = cg::sim;

    // 1. FIRST: update existing particles from previous frames
    for (auto it = g_particles.begin(); it != g_particles.end(); )
    {
        it->life -= dt;
        if (it->life <= 0.0f)
        {
            it = g_particles.erase(it);
            continue;
        }

        it->pos += it->vel * dt;

        // Ground blast wave: deflect exhaust sideways when hitting the launch pad
        if (it->pos.y < 0.35f)
        {
            it->pos.y = 0.35f;
            it->vel.y = rand_float(0.3f, 1.2f);
            glm::vec2 horiz(it->pos.x, it->pos.z);
            float len = glm::length(horiz);
            glm::vec2 dir = (len > 0.01f) ? (horiz / len) : glm::vec2(1.0f, 0.0f);
            float blast = rand_float(5.0f, 10.0f);
            it->vel.x = dir.x * blast;
            it->vel.z = dir.y * blast;
        }

        // Smoke slows down and expands over time
        if (it->is_smoke)
        {
            it->vel *= (1.0f - 1.5f * dt);
            it->size += 1.2f * dt;
        }

        ++it;
    }

    // 2. SECOND: spawn new particles right at the nozzle (they move starting next frame)
    if (s.launched && s.enable_particles)
    {
        g_spawn_timer = std::min(g_spawn_timer + dt, 0.05f);
        float spawn_interval = 0.002f;
        glm::vec3 nozzle = get_active_nozzle_pos();

        while (g_spawn_timer >= spawn_interval)
        {
            g_spawn_timer -= spawn_interval;
            if (static_cast<int>(g_particles.size()) >= MAX_PARTICLES)
                break;

            Particle p;
            p.is_smoke = (rand_float(0.0f, 1.0f) < 0.30f) && (s.altitude < 90.0f);

            p.pos = nozzle + glm::vec3(
                rand_float(-0.18f, 0.18f),
                rand_float(-0.45f, 0.0f),
                rand_float(-0.18f, 0.18f)
            );

            float spread = p.is_smoke ? 2.4f : 0.85f;
            float rel_down = p.is_smoke ? rand_float(5.0f, 9.0f) : rand_float(12.0f, 18.0f);

            float inherit = p.is_smoke ? (s.velocity * 0.4f) : s.velocity;
            p.vel = glm::vec3(
                rand_float(-spread, spread),
                inherit - rel_down,
                rand_float(-spread, spread)
            );

            p.max_life = p.is_smoke ? rand_float(1.1f, 2.0f) : rand_float(0.22f, 0.42f);
            p.life = p.max_life;
            p.size = p.is_smoke ? rand_float(1.2f, 2.0f) : rand_float(0.75f, 1.25f);

            g_particles.push_back(p);
        }
    }
}

static void update_simulation(float dt)
{
    auto& s = cg::sim;

    if (s.do_reset)
    {
        s.launched = false;
        s.stage_separated = false;
        s.altitude = 0.0f;
        s.velocity = 0.0f;
        s.stage1_y = 0.0f;
        s.stage1_vel = 0.0f;
        s.stage1_rot = 0.0f;
        g_arm_offset = 0.0f;
        g_particles.clear();
        s.do_reset = false;
        s.do_separate = false;
        return;
    }

    if (s.do_separate)
    {
        if (s.launched && !s.stage_separated)
        {
            s.stage_separated = true;
            s.stage1_y = s.altitude;
            s.stage1_vel = s.velocity - 2.0f;
            s.stage1_rot = 0.0f;
        }
        s.do_separate = false;
    }

    if (s.launched)
    {
        g_arm_offset = std::min(0.75f, g_arm_offset + dt * 1.2f);

        float gravity = 9.81f;
        float effective_thrust = s.stage_separated ? (s.thrust * 1.35f) : s.thrust;
        float net_accel = effective_thrust - gravity;

        s.velocity += net_accel * dt;
        s.altitude += s.velocity * dt;
    }

    if (s.stage_separated)
    {
        if (s.stage1_y > 0.0f || s.stage1_vel > 0.0f)
        {
            s.stage1_vel -= 9.81f * dt;
            s.stage1_y += s.stage1_vel * dt;
            s.stage1_rot += 28.0f * dt;

            if (s.stage1_y < 0.0f)
            {
                s.stage1_y = 0.0f;
                s.stage1_vel = 0.0f;
            }
        }
    }

    update_particles(dt);
}

static void render_particles_and_stars()
{
    glUseProgram(g_particle_program);
    set_view(g_particle_program);
    glBindVertexArray(g_particle_vao);
    glBindBuffer(GL_ARRAY_BUFFER, g_particle_vbo);
    glDepthMask(GL_FALSE); // Transparent points should not block each other

    // 1. Stars (fade in with altitude)
    float space_factor = get_space_factor();
    if (space_factor > 0.05f)
    {
        std::vector<PointVertex> star_verts;
        star_verts.reserve(NUM_STARS);
        for (const auto& offset : g_star_offsets)
        {
            star_verts.push_back({
                cg::camera.eye + offset,
                glm::vec4(0.95f, 0.97f, 1.0f, space_factor * 0.9f),
                1.2f
                });
        }

        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glBufferSubData(GL_ARRAY_BUFFER, 0, star_verts.size() * sizeof(PointVertex), star_verts.data());
        glDrawArrays(GL_POINTS, 0, static_cast<int>(star_verts.size()));
    }

    // 2. Smoke & Fire Particles
    if (!g_particles.empty() && cg::sim.enable_particles)
    {
        std::vector<PointVertex> smoke_verts;
        std::vector<PointVertex> fire_verts;

        for (const auto& p : g_particles)
        {
            float t = glm::clamp(p.life / p.max_life, 0.0f, 1.0f); // 1 = newborn, 0 = dead
            if (p.is_smoke)
            {
                float gray = glm::mix(0.45f, 0.78f, t);
                smoke_verts.push_back({ p.pos, glm::vec4(gray, gray, gray, t * 0.45f), p.size });
            }
            else
            {
                // Yellow-white core -> orange -> red
                glm::vec3 col = glm::mix(glm::vec3(1.0f, 0.25f, 0.02f), glm::vec3(1.0f, 0.92f, 0.55f), t);
                fire_verts.push_back({ p.pos, glm::vec4(col, t * 0.9f), p.size });
            }
        }

        // Draw smoke with normal alpha blending
        if (!smoke_verts.empty())
        {
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glBufferSubData(GL_ARRAY_BUFFER, 0, smoke_verts.size() * sizeof(PointVertex), smoke_verts.data());
            glDrawArrays(GL_POINTS, 0, static_cast<int>(smoke_verts.size()));
        }

        // Draw fire with additive blending so flames glow brightly
        if (!fire_verts.empty())
        {
            glBlendFunc(GL_SRC_ALPHA, GL_ONE);
            glBufferSubData(GL_ARRAY_BUFFER, 0, fire_verts.size() * sizeof(PointVertex), fire_verts.data());
            glDrawArrays(GL_POINTS, 0, static_cast<int>(fire_verts.size()));
        }
    }

    // Restore default state for next frame and ImGui
    glDepthMask(GL_TRUE);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glBindVertexArray(0);
}

static void render(void)
{
    auto& s = cg::sim;

    glUseProgram(g_program);
    set_vec3(g_program, s.sun_pos, "u_light_pos");

    // Dynamic pulsing orange engine light
    glm::vec3 nozzle_pos = get_active_nozzle_pos();
    float engine_intensity = 0.0f;
    if (s.launched && s.enable_engine_light)
    {
        float flicker = 0.85f + 0.25f * sin(static_cast<float>(glfwGetTime()) * 45.0f);
        engine_intensity = 2.8f * flicker;
    }
    set_vec3(g_program, nozzle_pos, "u_engine_pos");
    set_vec3(g_program, glm::vec3(1.0f, 0.55f, 0.15f), "u_engine_color");
    set_float(g_program, engine_intensity, "u_engine_intensity");

    // Update camera
    float target_y = s.follow_camera ? (s.altitude + 3.5f) : 3.5f;
    cg::camera.center = glm::vec3(0.0f, target_y, 0.0f);
    cg::camera.eye = glm::vec3(
        sin(g_cam_angle) * g_cam_distance,
        target_y + (g_cam_height_offset - 3.5f),
        cos(g_cam_angle) * g_cam_distance
    );
    set_view(g_program);

    glm::mat4 world_root = glm::mat4(1.0f);

    // --- 1. GROUND AND LAUNCH PAD ---
    draw_part(g_cube_mesh, world_root, { 0.0f, -0.5f, 0.0f }, { 120.0f, 1.0f, 120.0f }, 0.0f, { 0.25f, 0.35f, 0.25f });
    draw_part(g_cube_mesh, world_root, { 0.0f,  0.15f, 0.0f }, { 6.0f, 0.3f, 6.0f }, 0.0f, { 0.45f, 0.45f, 0.48f });
    draw_part(g_cube_mesh, world_root, { -2.2f, 3.5f, 0.0f }, { 0.8f, 6.5f, 0.8f }, 0.0f, { 0.75f, 0.25f, 0.20f });
    draw_part(g_cube_mesh, world_root, { -1.2f - g_arm_offset, 5.2f, 0.0f }, { 1.4f, 0.2f, 0.2f }, 0.0f, { 0.6f, 0.6f, 0.6f });

    // --- 2. PARENT MATRICES ---
    float shake_x = 0.0f;
    float shake_z = 0.0f;
    if (s.launched && s.altitude < 20.0f)
    {
        float t = static_cast<float>(glfwGetTime()) * 60.0f;
        shake_x = sin(t) * 0.03f;
        shake_z = cos(t * 1.3f) * 0.03f;
    }

    glm::mat4 stage2_mat = glm::translate(world_root, glm::vec3(shake_x, s.altitude, shake_z));

    glm::mat4 stage1_mat = stage2_mat;
    if (s.stage_separated)
    {
        stage1_mat = glm::translate(world_root, glm::vec3(0.0f, s.stage1_y + 2.5f, 0.0f));
        stage1_mat = glm::rotate(stage1_mat, glm::radians(s.stage1_rot), glm::vec3(0.0f, 0.0f, 1.0f));
        stage1_mat = glm::translate(stage1_mat, glm::vec3(0.0f, -2.5f, 0.0f));
    }

    // --- 3. STAGE 1 ---
    draw_part(g_cone_mesh, stage1_mat, { 0.0f, 0.65f, 0.0f }, { 0.7f, 0.7f, 0.7f }, 0.0f, { 0.2f, 0.2f, 0.22f });
    draw_part(g_cylinder_mesh, stage1_mat, { 0.0f, 2.7f,  0.0f }, { 1.0f, 3.5f, 1.0f }, 90.0f, { 0.95f, 0.95f, 0.98f }, s.enable_texture);
    draw_part(g_cylinder_mesh, stage1_mat, { 0.0f, 4.65f, 0.0f }, { 1.02f, 0.4f, 1.02f }, 0.0f, { 0.15f, 0.15f, 0.18f });

    for (int i = 0; i < 4; ++i)
    {
        float angle = i * 90.0f;
        float rad = glm::radians(angle);
        glm::vec3 fin_pos = { cos(rad) * 0.65f, 1.4f, -sin(rad) * 0.65f };
        draw_part(g_cube_mesh, stage1_mat, fin_pos, { 0.6f, 1.1f, 0.08f }, angle, { 0.85f, 0.18f, 0.18f });
    }

    // --- 4. STAGE 2 ---
    if (s.stage_separated)
    {
        draw_part(g_cone_mesh, stage2_mat, { 0.0f, 4.7f, 0.0f }, { 0.5f, 0.5f, 0.5f }, 0.0f, { 0.22f, 0.22f, 0.25f });
    }
    draw_part(g_cylinder_mesh, stage2_mat, { 0.0f, 5.65f, 0.0f }, { 0.98f, 1.6f, 0.98f }, 0.0f, { 0.92f, 0.92f, 0.95f });
    draw_part(g_cone_mesh, stage2_mat, { 0.0f, 7.2f,  0.0f }, { 1.0f, 1.5f, 1.0f }, 0.0f, { 0.85f, 0.18f, 0.18f });

    // --- 5. STARS, SMOKE AND FIRE ---
    render_particles_and_stars();
}

static void run(void)
{
    GLFWwindow* window = init_window();
    if (window == nullptr)
        std::exit(1);

    cg::init_ImGui(window);
    init();

    double last_time = glfwGetTime();

    while (glfwWindowShouldClose(window) == 0)
    {
        double current_time = glfwGetTime();
        float dt = static_cast<float>(current_time - last_time);
        last_time = current_time;
        dt = std::min(dt, 0.05f);

        glfwPollEvents();
        update_simulation(dt);

        cg::render_ImGui();

        clear();
        render();

        cg::display_ImGui();
        glfwSwapBuffers(window);
    }

    cg::cleanup_ImGui();
    cleanup_window(window);
}

int main(void)
{
    run();
}