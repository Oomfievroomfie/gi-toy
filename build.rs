use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_glslc() -> PathBuf {
    if let Ok(p) = env::var("GLSLC") {
        return PathBuf::from(p);
    }
    if let Ok(p) = env::var("VULKAN_SDK") {
        let candidate = Path::new(&p).join("Bin").join("glslc.exe");
        if candidate.exists() {
            return candidate;
        }
        let candidate = Path::new(&p).join("bin").join("glslc");
        if candidate.exists() {
            return candidate;
        }
    }
    // Look on PATH (Windows and Unix names).
    if let Ok(path) = env::var("PATH") {
        for dir in env::split_paths(&path) {
            for name in ["glslc.exe", "glslc"] {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    for candidate in [
        r"C:\msys64\clang64\bin\glslc.exe",
        r"C:\msys64\ucrt64\bin\glslc.exe",
        r"C:\VulkanSDK\Bin\glslc.exe",
    ] {
        let p = PathBuf::from(candidate);
        if p.is_file() {
            return p;
        }
    }
    panic!("glslc was not found. Set the GLSLC environment variable or install the Vulkan SDK.");
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest_dir.join("shaders");
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("path_shared.glsl").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        shader_dir.join("path_upsample.glsl").display()
    );
    println!("cargo:rerun-if-env-changed=GLSLC");
    println!("cargo:rerun-if-env-changed=GITOY_DEBUG_BYPASS_TONEMAP");
    println!("cargo:rerun-if-env-changed=GITOY_DEBUG_SKIP_ALBEDO");

    let glslc = find_glslc();
    let debug_bypass_tonemap = env::var("GITOY_DEBUG_BYPASS_TONEMAP")
        .map(|value| value == "1")
        .unwrap_or(false);
    let debug_skip_albedo = env::var("GITOY_DEBUG_SKIP_ALBEDO")
        .map(|value| value == "1")
        .unwrap_or(false);
    let debug_command = |program: &Path| {
        let mut command = Command::new(program);
        if debug_bypass_tonemap {
            command.arg("-DDEBUG_BYPASS_TONEMAP");
        }
        if debug_skip_albedo {
            command.arg("-DDEBUG_SKIP_ALBEDO");
        }
        command
    };
    let shaders = [
        ("impostor.vert", "impostor_vert.spv"),
        ("impostor.frag", "impostor_frag.spv"),
        ("compress.comp", "compress_comp.spv"),
        ("gi_copy.comp", "gi_copy_comp.spv"),
        ("gi_update.comp", "gi_update_comp.spv"),
        ("sky.vert", "sky_vert.spv"),
        ("sky.frag", "sky_frag.spv"),
        ("billboard.vert", "billboard_vert.spv"),
        ("billboard.frag", "billboard_frag.spv"),
        ("impostor_trace.frag", "impostor_trace_frag.spv"),
        ("world.vert", "world_vert.spv"),
        ("world.frag", "world_frag.spv"),
        ("tonemap.vert", "tonemap_vert.spv"),
        ("tonemap.frag", "tonemap_frag.spv"),
        ("hud.vert", "hud_vert.spv"),
        ("hud.frag", "hud_frag.spv"),
        ("probe_sphere.vert", "probe_sphere_vert.spv"),
        ("probe_sphere.frag", "probe_sphere_frag.spv"),
        ("surfel_link.vert", "surfel_link_vert.spv"),
        ("surfel_link.frag", "surfel_link_frag.spv"),
        ("surfel_debug.vert", "surfel_debug_vert.spv"),
        ("surfel_bvh.comp", "surfel_bvh_comp.spv"),
        ("shadow.vert", "shadow_vert.spv"),
        ("shadow.frag", "shadow_frag.spv"),
    ];

    for (src, dst) in shaders {
        let input = shader_dir.join(src);
        let output = out_dir.join(dst);
        println!("cargo:rerun-if-changed={}", input.display());
        let status = debug_command(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile {}", input.display());
        }
    }

    // PATH spatial denoiser: raw-input and ping-pong scratch variants for the
    // primary and water-reflection buffers. One push constant selects the
    // a-trous step size at draw time, so each variant is compiled only once.
    for (dst, input_binding, surface_binding, first_pass) in [
        ("path_denoise_raw_frag.spv", 22, 25, true),
        ("path_denoise_a_frag.spv", 40, 25, false),
        ("path_denoise_b_frag.spv", 41, 25, false),
        ("path_denoise_reflection_raw_frag.spv", 26, 27, true),
        ("path_denoise_reflection_a_frag.spv", 40, 27, false),
        ("path_denoise_reflection_b_frag.spv", 41, 27, false),
    ] {
        let input = shader_dir.join("path_denoise.frag");
        let output = out_dir.join(dst);
        let mut command = debug_command(&glslc);
        command
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg(format!("-DPATH_DENOISE_INPUT_BINDING={input_binding}"))
            .arg(format!("-DPATH_DENOISE_SURFACE_BINDING={surface_binding}"))
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output);
        if first_pass {
            command.arg("-DPATH_DENOISE_FIRST_PASS=1");
        }
        println!("cargo:rerun-if-changed={}", input.display());
        let status = command
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile {dst}");
        }
    }

    // IX has a fixed impostor trace type. J-TRACE/Raycast and PATH get their
    // own ray-query tonemap variants so path-only water/fog branches are folded
    // in without making the hot Raycast tonemap branch at runtime.
    for (dst, trace_type, ray_query) in [
        ("tonemap_ix.spv", 2, false),
        ("tonemap_ray.spv", 3, true),
        ("tonemap_path.spv", 4, true),
    ] {
        let input = shader_dir.join("tonemap.frag");
        let output = out_dir.join(dst);
        let mut command = debug_command(&glslc);
        command
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg(format!("-DFIXED_TRACE_TYPE={trace_type}"))
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output);
        if ray_query {
            command.arg("-DRAY_QUERY=1");
        }
        let status = command
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile {dst}");
        }
    }

    for (dst, extra) in [("billboard_frag_unlit.spv", "BILLBOARD_UNLIT")] {
        let input = shader_dir.join("billboard.frag");
        let output = out_dir.join(dst);
        let status = debug_command(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg(format!("-D{extra}"))
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile {dst}");
        }
    }

    // IX world variants split opaque and water fragments. Besides removing
    // the unused half of the shader, fixing the trace type folds the
    // reflection path's trace-mode branches.
    for (dst, extra) in [
        ("world_frag_opaque_ix.spv", "OPAQUE_ONLY"),
        ("world_frag_water_ix.spv", "WATER_ONLY"),
    ] {
        let input = shader_dir.join("world.frag");
        let output = out_dir.join(dst);
        let status = debug_command(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg(format!("-D{extra}"))
            .arg("-DFIXED_TRACE_TYPE=2")
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile IX world variant {dst}");
        }
    }

    // Common GI-on + CSM-on IX frame: constant-fold lighting and shadow-mode
    // branches too. The generic IX variants remain the fallback when either
    // runtime toggle (or the reflection-DDA debug toggle) is changed.
    for (dst, extra, reflection_dda) in [
        ("world_frag_opaque_ix_fast.spv", "OPAQUE_ONLY", false),
        ("world_frag_water_ix_fast.spv", "WATER_ONLY", true),
    ] {
        let input = shader_dir.join("world.frag");
        let output = out_dir.join(dst);
        let mut command = debug_command(&glslc);
        command
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg(format!("-D{extra}"))
            .arg("-DFIXED_TRACE_TYPE=2")
            .arg("-DFIXED_LIGHTING_MODE=1")
            .arg("-DFIXED_CSM=1");
        if reflection_dda {
            command.arg("-DFIXED_REFLECTION_DDA=0");
        }
        let status = command
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile fast IX world variant {dst}");
        }
    }

    // Optional hardware-ray-query variants. A device without VK_KHR_ray_query
    // never creates or binds these pipelines.
    for (src, dst) in [
        ("gi_update.comp", "gi_update_comp_ray.spv"),
        ("gi_surfel.comp", "gi_surfel_comp_ray.spv"),
        ("surfel_discover.comp", "surfel_discover_comp_ray.spv"),
        ("surfel_radiance.comp", "surfel_radiance_comp_ray.spv"),
        ("world.frag", "world_frag_ray.spv"),
        ("world_path.frag", "world_path_ray.spv"),
        ("billboard.frag", "billboard_frag_ray.spv"),
        ("impostor_trace.frag", "impostor_trace_frag_ray.spv"),
        ("tonemap.frag", "tonemap_frag_ray.spv"),
    ] {
        let input = shader_dir.join(src);
        let output = out_dir.join(dst);
        let status = debug_command(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg("-DRAY_QUERY=1")
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!(
                "glslc failed to compile ray-query variant of {}",
                input.display()
            );
        }
    }
    for (dst, extra) in [
        ("world_frag_opaque_ray.spv", "OPAQUE_ONLY"),
        ("world_frag_water_ray.spv", "WATER_ONLY"),
    ] {
        let input = shader_dir.join("world.frag");
        let output = out_dir.join(dst);
        let status = debug_command(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            // Final world shading does not trace rays: CSM supplies sunlight
            // visibility and GI is a probe gather. J-TRACE and Raycast share
            // this shading path, so fix its trace type and omit RAY_QUERY.
            // PATH also uses these world variants, so retain its one runtime
            // indirect-texture lookup instead of compiling it out below.
            .arg("-DFIXED_TRACE_TYPE=3")
            .arg("-DRAY_WORLD_RUNTIME_PATH=1")
            .arg(format!("-D{extra}"))
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile ray-query world variant {dst}");
        }
    }
    let input = shader_dir.join("world_path.frag");
    let status = debug_command(&glslc)
        .arg("--target-env=vulkan1.3")
        .arg("-O")
        .arg("-DRAY_QUERY=1")
        .arg("-DPATH_REFLECTION_ONLY=1")
        .arg("-I")
        .arg(&shader_dir)
        .arg(&input)
        .arg("-o")
        .arg(out_dir.join("world_path_reflection_ray.spv"))
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
    if !status.success() {
        panic!("glslc failed to compile ray-query reflection path variant");
    }
    let input = shader_dir.join("path_fog.frag");
    let status = debug_command(&glslc)
        .arg("--target-env=vulkan1.3")
        .arg("-O")
        .arg("-DRAY_QUERY=1")
        .arg("-DFIXED_TRACE_TYPE=4")
        .arg("-I")
        .arg(&shader_dir)
        .arg(&input)
        .arg("-o")
        .arg(out_dir.join("path_fog_ray.spv"))
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
    if !status.success() {
        panic!("glslc failed to compile ray-query PATH fog variant");
    }
}
