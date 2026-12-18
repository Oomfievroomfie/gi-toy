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

    // View-set-dependent shaders are compiled as separate programs so their
    // view loops and atlas half offsets are compile-time constants.
    let view_variants = [
        ("gi_update.comp", "gi_update_comp_26.spv"),
        ("world.frag", "world_frag_26.spv"),
        ("billboard.frag", "billboard_frag_26.spv"),
    ];
    for (src, dst) in view_variants {
        let input = shader_dir.join(src);
        let output = out_dir.join(dst);
        let status = Command::new(&glslc)
            .arg("--target-env=vulkan1.3")
            .arg("-O")
            .arg("-DVIEW_SET_COUNT=26")
            .arg("-I")
            .arg(&shader_dir)
            .arg(&input)
            .arg("-o")
            .arg(&output)
            .status()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !status.success() {
            panic!(
                "glslc failed to compile view-26 variant of {}",
                input.display()
            );
        }
    }
}
