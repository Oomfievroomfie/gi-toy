//! gitoy: a tiny Minecraft-style voxel world with metacube-impostor GI.
//!
//! Windowed mode presents through a swapchain and winit. Headless mode renders
//! the same frames fully offscreen (no window, no Vulkan surface) and dumps a
//! PNG, which also makes automated screenshots reliable.

mod app;
mod vk;

use gitoy::views::{CLASSIC_VIEW_COUNT, TAMMES32_VIEW_COUNT, TAMMES_VIEW_COUNT, VIEW_COUNT};
use glam::Vec3;
use std::path::PathBuf;
use std::time::Instant;
use winit::event_loop::{ControlFlow, EventLoop};

const USAGE: &str = "\
gitoy - voxel world with metacube impostor GI (Vulkan 1.3 + winit)

USAGE:
  gitoy                                     Run the interactive window (click to capture mouse)
  gitoy --headless [OPTIONS]                Render offscreen without opening a window

HEADLESS OPTIONS:
  --headless                Do not create a window or Vulkan surface
  --out PATH                PNG file to write after the last frame (default: gitoy_headless.png)
  --frames N                Number of frames to render; each frame updates 8 GI z-slices (default: 512)
  --width W                 Output width in pixels (default: 1280)
  --height H                Output height in pixels (default: 720)
  --camera X,Y,Z,YAW,PITCH  Camera eye and look angles in radians (default: elevated scenic view, yaw -0.88, pitch -0.33)
  --gi-off                  Non-GI fallback: hemisphere ambient plus selected sunlight mode
  --impostor-debug          Billboards showing each metacube's selected impostor view (debug view)
  --impostor-lit-debug      Billboards with impostor normals and current sun-shadow mode
  --impostor-trace-debug    Fullscreen water-style non-aligned impostor/GI trace debug view
  --j-trace                 GI trace type J-TRACE: jittered hardware raytracing over the opaque world mesh
  --ix                      GI trace type IX: impostors for every cube, including the origin cube
  --raycast                 GI trace type Raycast: hardware ray queries over the opaque world mesh
  --surfel-gi               GI trace type SURFEL: path-traced radiance surfels with a moment-free probe fallback
  --surfel-debug            Show the radiance-surfel debug overlays (probe debug view 4)
  --path-trace              GI trace type PATH: quarter-resolution brute-force path-traced GI
  --csm                     Sunlight mode: sun+shadow (CSM shadows, default)
  --no-csm                  Sunlight mode: just sun (unshadowed direct sun)
  --ambient-only            Sunlight mode: ambient only (no direct sun)
  --reflection-dda-debug    Water reflection debug reference: brute-force non-aligned voxel DDA
  --views26                  Use the classic 26-view impostor atlas instead of the 34-view tilted set
  --views16                  Use the Tammes 16-view impostor atlas
  --views32                  Use the Tammes 32-view impostor atlas
  -h, --help                Show this help

SCENE OPTION:
  --trimesh                 Use the generated large triangle-mesh game-world scene (IX + CSM)

WINDOW CONTROLS:
  click               Capture the mouse (noclip first-person flight)
  mouse               Look around
  W A S D             Fly relative to the view
  Space / Shift       Fly up / down
  Ctrl                Speed boost
  X                   Toggle slow camera movement (0.1x)
  G                   Cycle lighting: GI -> no GI (M selects sunlight mode)
  R                   Reset GI history
  V                   Cycle view: mesh -> impostor debug -> lit impostor debug -> impostor trace debug
  N                   Cycle 34 tilted -> 32 Tammes -> 26 classic -> 16 Tammes impostor view sets (resets GI)
  B                   Cycle GI trace type: J-TRACE -> Raycast -> SURFEL -> PATH -> IX, clears GI history
  K                   Toggle IX-style GI lookup for J-TRACE/Raycast (skip moment/exact visibility weighting)
  L                   Cycle GI interpolation: pure Chebyshev -> surfel+Chebyshev -> Chebyshev+normals -> pure probe interpolation
  P                   Cycle probe debug: off -> spheres -> spheres + surfel links -> radiance surfels
  U                   Toggle vsync / uncapped present mode (recreates the swapchain)
  M                   Cycle sunlight: sun+shadow -> just sun -> ambient only
  T                   Toggle water reflections: GI probe field <-> brute-force DDA debug
  F12                 Save a screenshot to screenshots/gitoy_<time>.png
  Esc                 Release mouse capture (never closes the application)
";

#[derive(Clone, Copy)]
struct CameraSpec {
    eye: Vec3,
    yaw: f32,
    pitch: f32,
}

struct HeadlessOptions {
    width: u32,
    height: u32,
    frames: u32,
    out: PathBuf,
    camera: Option<CameraSpec>,
    gi: bool,
    billboard_mode: vk::BillboardMode,
    trace_mode: vk::TraceMode,
    probe_debug_mode: vk::ProbeDebugMode,
    sunlight_mode: vk::SunlightMode,
    reflection_dda_debug: bool,
    views26: bool,
    views16: bool,
    views32: bool,
    trimesh: bool,
}

enum RunMode {
    Window { trimesh: bool },
    Headless(HeadlessOptions),
}

fn parse_camera(text: &str) -> Result<CameraSpec, String> {
    let parts: Vec<f32> = text
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f32>()
                .map_err(|_| format!("invalid number in --camera: {s:?}"))
        })
        .collect::<Result<_, _>>()?;
    if parts.len() != 5 {
        return Err("--camera expects X,Y,Z,YAW,PITCH (5 comma-separated numbers)".to_string());
    }
    Ok(CameraSpec {
        eye: Vec3::new(parts[0], parts[1], parts[2]),
        yaw: parts[3],
        pitch: parts[4],
    })
}

fn parse_args(args: &[String]) -> Result<RunMode, String> {
    let mut headless = false;
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut frames = 512u32;
    let mut out = PathBuf::from("gitoy_headless.png");
    let mut camera = None;
    let mut gi = true;
    let mut billboard_mode = vk::BillboardMode::Normal;
    let mut trace_mode = vk::TraceMode::ImpostorAll;
    let mut probe_debug_mode = vk::ProbeDebugMode::Off;
    let mut sunlight_mode = vk::SunlightMode::SunAndShadow;
    let mut reflection_dda_debug = false;
    let mut views26 = false;
    let mut views16 = false;
    let mut views32 = false;
    let mut trimesh = false;
    let mut saw_headless_only_option = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--headless" => headless = true,
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--out" => {
                i += 1;
                let value = args.get(i).ok_or("--out requires a path")?;
                out = PathBuf::from(value);
                saw_headless_only_option = true;
            }
            "--frames" => {
                i += 1;
                let value = args.get(i).ok_or("--frames requires a number")?;
                frames = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --frames value: {value:?}"))?;
                saw_headless_only_option = true;
            }
            "--width" => {
                i += 1;
                let value = args.get(i).ok_or("--width requires a number")?;
                width = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --width value: {value:?}"))?;
                saw_headless_only_option = true;
            }
            "--height" => {
                i += 1;
                let value = args.get(i).ok_or("--height requires a number")?;
                height = value
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --height value: {value:?}"))?;
                saw_headless_only_option = true;
            }
            "--camera" => {
                i += 1;
                let value = args.get(i).ok_or("--camera requires X,Y,Z,YAW,PITCH")?;
                camera = Some(parse_camera(value)?);
                saw_headless_only_option = true;
            }
            "--gi-off" => {
                gi = false;
                saw_headless_only_option = true;
            }
            "--impostor-debug" => {
                billboard_mode = vk::BillboardMode::Impostor;
                saw_headless_only_option = true;
            }
            "--impostor-lit-debug" => {
                billboard_mode = vk::BillboardMode::ImpostorLit;
                saw_headless_only_option = true;
            }
            "--impostor-trace-debug" | "--impostor-gitrace-debug" => {
                billboard_mode = vk::BillboardMode::ImpostorTrace;
                saw_headless_only_option = true;
            }
            "--j-trace" => {
                trace_mode = vk::TraceMode::JTrace;
                saw_headless_only_option = true;
            }
            "--csm" => {
                sunlight_mode = vk::SunlightMode::SunAndShadow;
                saw_headless_only_option = true;
            }
            "--no-csm" => {
                sunlight_mode = vk::SunlightMode::SunOnly;
                saw_headless_only_option = true;
            }
            "--ambient-only" => {
                sunlight_mode = vk::SunlightMode::AmbientOnly;
                saw_headless_only_option = true;
            }
            "--reflection-dda-debug" => {
                reflection_dda_debug = true;
                saw_headless_only_option = true;
            }
            "--views26" => {
                views26 = true;
                saw_headless_only_option = true;
            }
            "--views16" => {
                views16 = true;
                saw_headless_only_option = true;
            }
            "--views32" => {
                views32 = true;
                saw_headless_only_option = true;
            }
            "--trimesh" => {
                trimesh = true;
            }
            "--ix" => {
                trace_mode = vk::TraceMode::ImpostorAll;
                saw_headless_only_option = true;
            }
            "--raycast" => {
                trace_mode = vk::TraceMode::Raycast;
                saw_headless_only_option = true;
            }
            "--surfel-gi" => {
                trace_mode = vk::TraceMode::SurfelRadiance;
                saw_headless_only_option = true;
            }
            "--surfel-debug" => {
                probe_debug_mode = vk::ProbeDebugMode::Surfels;
                saw_headless_only_option = true;
            }
            "--path-trace" | "--pathtrace" => {
                trace_mode = vk::TraceMode::PathTrace;
                saw_headless_only_option = true;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if headless {
        if width == 0 || height == 0 {
            return Err("--width and --height must be at least 1".to_string());
        }
        if frames == 0 {
            return Err("--frames must be at least 1".to_string());
        }
        Ok(RunMode::Headless(HeadlessOptions {
            width,
            height,
            frames,
            out,
            camera,
            gi,
            billboard_mode,
            trace_mode,
            probe_debug_mode,
            sunlight_mode,
            reflection_dda_debug,
            views26,
            views16,
            views32,
            trimesh,
        }))
    } else {
        if saw_headless_only_option {
            return Err(
                "options such as --out/--frames/--camera/--gi-off/--impostor-debug/--j-trace are only valid with --headless"
                    .to_string(),
            );
        }
        Ok(RunMode::Window { trimesh })
    }
}

fn run_window(trimesh: bool) {
    let event_loop = EventLoop::new().expect("failed to create the winit event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = app::App::new(trimesh);
    if let Err(e) = event_loop.run_app(&mut app) {
        eprintln!("event loop error: {e}");
        std::process::exit(1);
    }
}

fn run_headless(opts: &HeadlessOptions) -> Result<(), String> {
    let initialization_start = Instant::now();
    let mut renderer = vk::Renderer::new_headless(opts.width, opts.height, opts.trimesh)?;
    let initialization = initialization_start.elapsed();
    let mode = if opts.gi {
        vk::LightingMode::Gi
    } else {
        vk::LightingMode::NoGi
    };
    renderer.set_lighting_mode(mode);
    renderer.set_billboard_mode(opts.billboard_mode);
    renderer.set_probe_debug_mode(opts.probe_debug_mode);
    if opts.trace_mode.uses_ray_query() && !renderer.ray_query_supported() {
        return Err(
            "this GPU/driver does not support VK_KHR_ray_query; the J-TRACE, Raycast, SURFEL, and PATH GI modes are unavailable"
                .to_string(),
        );
    }
    let effective_trace = if opts.trimesh && !opts.trace_mode.uses_ray_query() {
        vk::TraceMode::ImpostorAll
    } else {
        opts.trace_mode
    };
    renderer.set_trace_mode(effective_trace);
    renderer.set_sunlight_mode(opts.sunlight_mode);
    renderer.set_reflection_dda_debug(opts.reflection_dda_debug);
    renderer.set_impostor_view_count(if opts.views32 {
        TAMMES32_VIEW_COUNT
    } else if opts.views16 {
        TAMMES_VIEW_COUNT
    } else if opts.views26 {
        CLASSIC_VIEW_COUNT
    } else {
        VIEW_COUNT
    });

    let (eye, yaw, pitch) = match opts.camera {
        Some(c) => (c.eye, c.yaw, c.pitch),
        None => (
            Vec3::from_array(vk::DEFAULT_EYE),
            vk::DEFAULT_YAW,
            vk::DEFAULT_PITCH,
        ),
    };

    let mut modes = vec![mode.label()];
    match opts.billboard_mode {
        vk::BillboardMode::Normal => {}
        vk::BillboardMode::Impostor => modes.push("impostor billboard debug view"),
        vk::BillboardMode::ImpostorLit => {
            modes.push("impostor billboard debug view + normals + shadows")
        }
        vk::BillboardMode::ImpostorTrace => {
            modes.push("impostor/GI trace debug view (water-style non-aligned rays)")
        }
    }
    modes.push(opts.sunlight_mode.label());
    if opts.reflection_dda_debug {
        modes.push("water reflection DDA debug reference");
    }
    modes.push(if opts.views32 {
        "Tammes 32 impostor views"
    } else if opts.views16 {
        "Tammes 16 impostor views"
    } else if opts.views26 {
        "classic 26 impostor views"
    } else {
        "tilted 34 impostor views"
    });
    if opts.trimesh {
        modes.push(if effective_trace.uses_ray_query() {
            "procedural trimesh scene (hardware raycast tracing)"
        } else {
            "procedural trimesh scene (IX all-impostor tracing)"
        });
    }
    modes.push(match effective_trace {
        vk::TraceMode::JTrace => "trace J-TRACE (jittered hardware ray query)",
        vk::TraceMode::ImpostorAll => "trace IX (all impostor)",
        vk::TraceMode::Raycast => "trace Raycast (hardware ray query)",
        vk::TraceMode::SurfelRadiance => {
            "trace SURFEL (path-traced radiance surfels + moment-free probe fallback)"
        }
        vk::TraceMode::PathTrace => "trace PATH (quarter-resolution brute-force path-traced GI)",
    });
    println!(
        "headless: rendering {} frames at {}x{} ({}), output {}",
        opts.frames,
        opts.width,
        opts.height,
        modes.join(", "),
        opts.out.display()
    );
    println!("headless: initialization in {:.2?}", initialization);
    let start = Instant::now();
    let mut convergence_reported = false;
    let mut steady_total = std::time::Duration::ZERO;
    let mut steady_frames = 0u32;
    let mut update_total = std::time::Duration::ZERO;
    let mut update_frames = 0u32;
    let mut update_min = std::time::Duration::MAX;
    let mut update_max = std::time::Duration::ZERO;
    for frame in 0..opts.frames {
        if frame + 1 == opts.frames {
            renderer.request_screenshot(opts.out.clone());
        }
        let was_converged = renderer.gi_converged();
        let tick_start = Instant::now();
        renderer.render(eye, yaw, pitch)?;
        let tick_time = tick_start.elapsed();
        if !was_converged && (renderer.gi_progress_active() || renderer.gi_converged()) {
            update_total += tick_time;
            update_frames += 1;
            update_min = update_min.min(tick_time);
            update_max = update_max.max(tick_time);
        }
        if renderer.gi_converged() && !convergence_reported {
            convergence_reported = true;
            println!(
                "headless: GI convergence reached in {:.3?}",
                initialization_start.elapsed()
            );
        } else if renderer.gi_converged() && frame + 1 < opts.frames {
            steady_total += tick_time;
            steady_frames += 1;
        }
    }
    if opts.trace_mode == vk::TraceMode::SurfelRadiance {
        if let Some((allocated, live, peak_allocated)) =
            unsafe { renderer.surfel_counts()? }
        {
            println!(
                "headless: {} path-traced radiance surfels live ({} allocated, peak {} during construction)",
                live, allocated, peak_allocated
            );
        }
    }
    if steady_frames > 0 {
        println!(
            "headless: post-convergence frame average {:.3} ms over {} frames",
            steady_total.as_secs_f64() * 1000.0 / steady_frames as f64,
            steady_frames
        );
    }
    if update_frames > 0 {
        println!(
            "headless: convergence-active render frame average {:.3} ms over {} frames (min {:.3}, max {:.3})",
            update_total.as_secs_f64() * 1000.0 / update_frames as f64,
            update_frames,
            update_min.as_secs_f64() * 1000.0,
            update_max.as_secs_f64() * 1000.0
        );
    }
    println!("headless: done in {:.2?}", start.elapsed());
    Ok(())
}

/// When the executable is started from Explorer or another context without a
/// terminal, Windows creates a console just for us. Hide it, but keep it when
/// a shell is already attached so CLI logs remain visible.
#[cfg(target_os = "windows")]
fn hide_orphan_console() {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleProcessList(process_list: *mut u32, process_count: u32) -> u32;
        fn GetConsoleWindow() -> *mut c_void;
    }
    #[link(name = "user32")]
    extern "system" {
        fn ShowWindow(hwnd: *mut c_void, cmd_show: i32) -> i32;
    }
    const SW_HIDE: i32 = 0;
    let mut list = [0u32; 8];
    let count = unsafe { GetConsoleProcessList(list.as_mut_ptr(), list.len() as u32) };
    if count == 1 {
        let hwnd = unsafe { GetConsoleWindow() };
        if !hwnd.is_null() {
            unsafe {
                ShowWindow(hwnd, SW_HIDE);
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn hide_orphan_console() {}

fn main() {
    hide_orphan_console();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&args) {
        Ok(RunMode::Window { trimesh }) => run_window(trimesh),
        Ok(RunMode::Headless(opts)) => {
            if let Err(e) = run_headless(&opts) {
                eprintln!("headless error: {e}");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("error: {e}\n");
            eprint!("{USAGE}");
            std::process::exit(2);
        }
    }
}
