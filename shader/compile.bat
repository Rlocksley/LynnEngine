@echo off
setlocal enabledelayedexpansion

set "GLSLC=glslc"
if defined VULKAN_SDK (
    if exist "%VULKAN_SDK%\Bin\glslc.exe" set "GLSLC=%VULKAN_SDK%\Bin\glslc.exe"
)
where "%GLSLC%" >nul 2>&1
if errorlevel 1 (
    for /d %%D in ("C:\VulkanSDK\*") do (
        if exist "%%D\Bin\glslc.exe" set "GLSLC=%%D\Bin\glslc.exe"
    )
)

echo Using compiler: %GLSLC%
set "DIR=%~dp0"
if "%DIR:~-1%"=="\" set "DIR=%DIR:~0,-1%"
set "FAILED=0"

for %%F in (
    raygen_default.rgen
    miss_default.rmiss
    miss_shadow.rmiss
    fallback_error.rchit
    mesh_basic.rchit
    mesh_mirror.rchit
    mesh_alpha.rahit
    transform_transfer.comp
    mesh_transfer.comp
    clas_patch_addrs.comp
    clas_cut_static.comp
    clas_scatter_blas_addrs.comp
    deform_gather_clusters.comp
    skeleton_pose.comp
    skeleton_lod_cut.comp
    skeleton_skin_clusters.comp
    ptlas_build_instances.comp
    post_tonemap.vert
    post_tonemap.frag
    bloom_downsample.comp
    bloom_upsample.comp
    demo_sky.rmiss
    demo_obsidian_floor.rchit
    demo_brushed_metal.rchit
    demo_glass.rchit
    demo_iridescent.rchit
    demo_emissive_rune.rchit
    demo_brilliant_diamond.rchit
    demo_solar_fire.rchit
    demo_glacial_ice.rchit
    demo_astral_nebula.rchit
    demo_particle_ember.rchit
    demo_particle_crystal.rchit
    demo_deform_wisp.comp
    deform_normals_accum.comp
    deform_normals_finish.comp
    deform_gerstner_water.comp
    deform_wave_pde.comp
    deform_cloth_wind.comp
    deform_proctex_displace.comp
    deform_water.rchit
    physics_debug.rchit
    physics_debug.rahit
) do (
    echo Compiling %%F ...
    "%GLSLC%" --target-env=vulkan1.3 --target-spv=spv1.6 -I "%DIR%" "%DIR%\%%F" -o "%DIR%\%%F.spv"
    if errorlevel 1 (
        echo FAILED: %%F
        set "FAILED=1"
    )
)

if "%FAILED%"=="1" (
    echo Shader compilation FAILED.
    exit /b 1
)
echo All LynnEngine shaders compiled cleanly to SPIR-V (Vulkan 1.3).
exit /b 0
