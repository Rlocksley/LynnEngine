// LynnEngine Flagship Showcase — THE ASTRAL TESSERACT
// Interactive Free-Fly + SPACE-Triggered 40-Second 6-Act Flying/Rotating Hardware Ray Tracing Clip.
// Pure Procedural Geometry (src/shape/ProceduralShapes) + Pure Flecs ECS Modules + Custom KHR RT Shaders + HDR Bloom.
#include <app/App.hpp>
#include "demo/DemoComponents.hpp"
#include "demo/DemoChoreography.hpp"
#include "demo/DemoCameraModule.hpp"
#include "demo/DemoWorldModule.hpp"
#include "demo/DemoAnimationModule.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    uint32_t width  = 1280u;
    uint32_t height = 720u;
    uint64_t maxFrames = 0u;
    LynnDemo::DemoOptions opts{};

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--autoplay") {
            opts.autoplay = true;
        } else if (arg == "--no-loop") {
            opts.loopClip = false;
        } else if (arg == "--no-bloom") {
            opts.bloomEnabled = false;
        } else if (arg == "--sky-tex") {
            opts.useSkyTexture = true;
        } else if (arg == "--hi-res") {
            opts.texSize = 1024u;
        } else if (arg == "--no-lod") {
            opts.enableLod = false;
        } else if (arg == "--debug" && i + 1 < argc) {
            opts.lodDebugMode = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--characters" && i + 1 < argc) {
            opts.characterCount = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--1080p") {
            width = 1920u;
            height = 1080u;
        } else if (arg == "--start-time" && i + 1 < argc) {
            opts.startTime = std::stof(argv[++i]);
        } else if (arg == "--frames" && i + 1 < argc) {
            maxFrames = static_cast<uint64_t>(std::stoull(argv[++i]));
        } else if (arg == "--width" && i + 1 < argc) {
            width = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--height" && i + 1 < argc) {
            height = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: lynn_demo [options]\n"
                      << "  --autoplay           Start the 6-Act flying clip immediately\n"
                      << "  --start-time <sec>   Start clip/world at timestamp in [0, 40]\n"
                      << "  --no-loop            Stop at end of Act 6 instead of seamless loop\n"
                      << "  --no-bloom           Disable 4-mip Compute Kawase HDR Bloom\n"
                      << "  --characters <N>     Walking Elemental Kings & Wizards count (default 22, 0=off)\n"
                      << "  --debug <0..4>       Live RT debug view (0=PBR, 1=DAG LOD, 2=Meshlets, 3=Mip, 4=Rate)\n"
                      << "  --1080p              Launch at 1920x1080 resolution\n"
                      << "  --width <W>          Custom window width\n"
                      << "  --height <H>         Custom window height\n"
                      << "  --frames <N>         Exit cleanly after N rendered frames\n";
            return 0;
        }
    }

    auto sceneCfg = Lynn::Core::RenderSceneConfig::GameDefault();
    sceneCfg.rayTracing = Lynn::RayTracingConfig{
        .maxBounces                     = 7u,
        .samplesPerPixel                = 1u,
        .exposure                       = 1.04f,
        .bloomIntensity                 = opts.bloomEnabled ? 0.22f : 0.0f,
        .bloomThreshold                 = 1.28f,
        .enableLod                      = opts.enableLod,
        .enableDistanceCulling          = true,
        .enableStaggeredSkeletonUpdates = false, // Full 1-frame silky animation updates for all 22 hero characters!
        .lodBias                        = 0.0f,
        .lodErrorPixels                 = 1.5f,
        .lodHysteresis                  = 0.12f,
        .lodDebugMode                   = static_cast<Lynn::LodDebugMode>(std::min(opts.lodDebugMode, 4u))
    };

    Lynn::App app("LynnEngine — The Astral Tesseract (Press SPACE for Flying Clip)", width, height, sceneCfg);

    app.setMissShader(Lynn::Core::RAY_TYPE_RADIANCE, "shader/demo_sky.rmiss.spv")
       .setRayTracingConfig(sceneCfg.rayTracing)
       .threads(4u)
       .maxFrames(maxFrames);

    // Inject CLI options singleton before importing demo ECS modules
    app.world().component<LynnDemo::DemoOptions>().add(flecs::Singleton);
    app.world().set<LynnDemo::DemoOptions>(opts);

    app.importModule<LynnDemo::DemoCameraModule>()
       .importModule<LynnDemo::DemoWorldModule>()
       .importModule<LynnDemo::DemoAnimationModule>()
       .run();

    return (Lynn::Core::validationErrorCount.load() == 0u) ? 0 : 1;
}
