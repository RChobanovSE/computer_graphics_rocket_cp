#include "imgui.h"
#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"
#include "ui.h"
#include "structs.h"

namespace cg
{

    void init_ImGui(GLFWwindow* window)
    {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

        ImGui::StyleColorsDark();

        ImGui_ImplGlfw_InitForOpenGL(window, true);
        ImGui_ImplOpenGL3_Init(cg::version.glsl_version);
    }

    void render_ImGui(void)
    {
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(ImVec2(15, 15), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(290, 340), ImGuiCond_FirstUseEver);

        ImGui::Begin("Rocket Telemetry & Controls");

        // Flight status
        const char* status = "ON LAUNCH PAD";
        if (sim.launched && !sim.stage_separated)
            status = "STAGE 1 BURN";
        else if (sim.launched && sim.stage_separated)
            status = "STAGE 2 IN FLIGHT";

        ImGui::Text("Status:   %s", status);
        ImGui::Text("Altitude: %.1f m", sim.altitude);
        ImGui::Text("Velocity: %.1f m/s", sim.velocity);
        ImGui::Separator();

        // Launch / Separate / Reset buttons
        if (!sim.launched)
        {
            if (ImGui::Button("LAUNCH ROCKET (Space)", ImVec2(-1, 35)))
                sim.launched = true;
        }
        else if (!sim.stage_separated)
        {
            if (ImGui::Button("SEPARATE STAGE 1 (F)", ImVec2(-1, 35)))
                sim.do_separate = true;
        }
        else
        {
            ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "Stage 1 separated!");
        }

        if (ImGui::Button("Reset Simulation (R)", ImVec2(-1, 28)))
            sim.do_reset = true;

        ImGui::Separator();

        // Controls
        ImGui::SliderFloat("Thrust", &sim.thrust, 12.0f, 35.0f, "%.1f m/s2");
        ImGui::Checkbox("Camera Follow Rocket", &sim.follow_camera);

        ImGui::Checkbox("Engine Particles (Fire/Smoke)", &sim.enable_particles);
        ImGui::Checkbox("Dynamic Engine Light", &sim.enable_engine_light);
        ImGui::Checkbox("Rocket Hull Texture", &sim.enable_texture);

        ImGui::Separator();
        ImGui::Text("Sun Position (Lighting):");
        ImGui::SliderFloat3("Sun XYZ", &sim.sun_pos.x, -30.0f, 30.0f, "%.1f");

        ImGui::Separator();
        ImGui::TextDisabled("Keys: A/D orbit | W/S zoom");

        ImGui::End();
        ImGui::Render();
    }

    void display_ImGui(void)
    {
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    }

    void cleanup_ImGui(void)
    {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }

} // namespace cg