#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GLSLC="${VULKAN_SDK:+$VULKAN_SDK/bin/}glslc"
if ! command -v "$GLSLC" >/dev/null 2>&1; then
    GLSLC="glslc"
fi

SHADERS=(
    raygen_default.rgen
    miss_default.rmiss
    miss_shadow.rmiss
    fallback_error.rchit
    mesh_basic.rchit
    mesh_mirror.rchit
    mesh_alpha.rahit
    transform_transfer.comp
    mesh_transfer.comp
    tlas_build_instances.comp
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
)

for f in "${SHADERS[@]}"; do
    echo "Compiling $f ..."
    "$GLSLC" --target-env=vulkan1.3 -I "$DIR" "$DIR/$f" -o "$DIR/$f.spv"
done

echo "All LynnEngine shaders compiled cleanly to SPIR-V (Vulkan 1.3)."
