#ifndef CG_STRUCTS
#define CG_STRUCTS

#include "glm/ext.hpp"

namespace cg
{

struct Version
{
    const int gl_major;
    const int gl_minor;
    const char* glsl_version;
};
extern const Version version;

struct Window
{
    const int window_width;
    const int window_height;
    const char* window_title;
};
extern const Window window;

struct Perspective
{
    float fov;
    float aspect;
    float z_near;
    float z_far;
};
extern Perspective perspective;

struct Camera
{
    glm::vec3 eye;
    glm::vec3 center;
    glm::vec3 up;
};
extern Camera camera;

struct SimState
{
    bool launched = false;
    bool stage_separated = false;
    bool follow_camera = true;

    float altitude = 0.0f;
    float velocity = 0.0f;
    float thrust = 18.0f;

    float stage1_y = 0.0f;
    float stage1_vel = 0.0f;
    float stage1_rot = 0.0f;

    glm::vec3 sun_pos = glm::vec3(15.0f, 20.0f, 15.0f);

    bool enable_particles = true;
    bool enable_engine_light = true;
    bool enable_texture = true;

    bool do_separate = false;
    bool do_reset = false;
};

extern SimState sim;

} // namespace cg

#endif

