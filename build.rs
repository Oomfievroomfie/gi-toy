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
    println!("cargo:rerun-if-env-changed=GLSLC");

    let glslc = find_glslc();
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
        ("shadow.vert", "shadow_vert.spv"),
        ("shadow.frag", "shadow_frag.spv"),
    ];

    for (src, dst) in shaders {
        let input = shader_dir.join(src);
        let output = out_dir.join(dst);
        println!("cargo:rerun-if-changed={}", input.display());
        let status = Command::new(&glslc)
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

    // Keep GI update on its runtime trace-type branch. Specializing this
    // shader four ways made the driver spend roughly 27 s compiling the GI
    // update pipelines at startup; the generic pair takes about 8 s and has
    // the same behavior for every selectable trace mode.
    for (src, prefix) in [
        ("tonemap.frag", "tonemap_t"),
    ] {
        let input = shader_dir.join(src);
        for trace_type in 0..=2 {
            let output = out_dir.join(format!("{prefix}{trace_type}.spv"));
            let status = Command::new(&glslc)
                .arg("--target-env=vulkan1.3")
                .arg("-O")
                .arg(format!("-DFIXED_TRACE_TYPE={trace_type}"))
                .arg("-I")
                .arg(&shader_dir)
                .arg(&input)
                .arg("-o")
                .arg(&output)
                .status()
                .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
            if !status.success() {
                panic!("glslc failed to compile {prefix}{trace_type}");
            }
        }
        let output = out_dir.join(format!("{prefix}3.spv"));
        let status = Command::new(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg("-DRAY_QUERY=1")
            .arg("-DFIXED_TRACE_TYPE=3")
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!("glslc failed to compile {prefix}3");
        }
    }

    for (dst, extra) in [("billboard_frag_unlit.spv", "BILLBOARD_UNLIT")] {
        let input = shader_dir.join("billboard.frag");
        let output = out_dir.join(dst);
        let status = Command::new(&glslc)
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

    // Generic opaque/water variants share one non-specialized trace-mode
    // pipeline layout. Splitting the two draws lets the water pass read the
    // opaque scene depth without writing over it.
    for (dst, extra) in [
        ("world_frag_opaque.spv", "OPAQUE_ONLY"),
        ("world_frag_water.spv", "WATER_ONLY"),
    ] {
        let input = shader_dir.join("world.frag");
        let output = out_dir.join(dst);
        let status = Command::new(&glslc)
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
            panic!("glslc failed to compile generic world variant {dst}");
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
        let status = Command::new(&glslc)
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
        let mut command = Command::new(&glslc);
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
        ("world.frag", "world_frag_ray.spv"),
        ("billboard.frag", "billboard_frag_ray.spv"),
        ("impostor_trace.frag", "impostor_trace_frag_ray.spv"),
        ("tonemap.frag", "tonemap_frag_ray.spv"),
    ] {
        let input = shader_dir.join(src);
        let output = out_dir.join(dst);
        let status = Command::new(&glslc)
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
        let status = Command::new(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg("-DRAY_QUERY=1")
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
}
