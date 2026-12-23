//! Window, first-person noclip camera and input handling (winit 0.30).

use crate::vk::{BillboardMode, LightingMode, ProbeDebugMode, Renderer, SunlightMode};
use glam::Vec3;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

const SENSITIVITY: f32 = 0.0022;
const MOVE_SPEED: f32 = 12.0;
const SPRINT_MULTIPLIER: f32 = 3.5;
const SLOW_MOVE_MULTIPLIER: f32 = 0.1;

#[cfg(windows)]
mod clipboard {
    use std::ffi::c_void;
    use std::time::Duration;

    type Handle = *mut c_void;
    const CF_UNICODETEXT: u32 = 13;
    const GMEM_MOVEABLE: u32 = 0x0002;
    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(owner: Handle) -> i32;
        fn CloseClipboard() -> i32;
        fn EmptyClipboard() -> i32;
        fn GetClipboardData(format: u32) -> Handle;
        fn SetClipboardData(format: u32, memory: Handle) -> Handle;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalAlloc(flags: u32, size: usize) -> Handle;
        fn GlobalLock(memory: Handle) -> *mut c_void;
        fn GlobalUnlock(memory: Handle) -> i32;
        fn GlobalSize(memory: Handle) -> usize;
        fn GlobalFree(memory: Handle) -> Handle;
    }

    fn open() -> Result<(), String> {
        for _ in 0..10 {
            if unsafe { OpenClipboard(std::ptr::null_mut()) } != 0 {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        Err("could not open clipboard".to_string())
    }

    pub fn get_text() -> Result<String, String> {
        open()?;
        let result = unsafe {
            let handle = GetClipboardData(CF_UNICODETEXT);
            if handle.is_null() {
                Err("clipboard has no text".to_string())
            } else {
                let pointer = GlobalLock(handle) as *const u16;
                if pointer.is_null() {
                    Err("could not lock clipboard text".to_string())
                } else {
                    let units = std::slice::from_raw_parts(pointer, GlobalSize(handle) / 2);
                    let length = units.iter().position(|&c| c == 0).unwrap_or(units.len());
                    let text = String::from_utf16_lossy(&units[..length]);
                    GlobalUnlock(handle);
                    Ok(text)
                }
            }
        };
        unsafe { CloseClipboard() };
        result
    }

    pub fn set_text(text: &str) -> Result<(), String> {
        let units: Vec<u16> = text.encode_utf16().chain(std::iter::once(0)).collect();
        let bytes = units.len() * std::mem::size_of::<u16>();
        open()?;
        let result = unsafe {
            let memory = GlobalAlloc(GMEM_MOVEABLE, bytes);
            if memory.is_null() {
                Err("could not allocate clipboard memory".to_string())
            } else {
                let pointer = GlobalLock(memory) as *mut u16;
                if pointer.is_null() {
                    GlobalFree(memory);
                    Err("could not lock clipboard memory".to_string())
                } else {
                    std::ptr::copy_nonoverlapping(units.as_ptr(), pointer, units.len());
                    GlobalUnlock(memory);
                    if EmptyClipboard() == 0 {
                        GlobalFree(memory);
                        Err("could not clear clipboard".to_string())
                    } else if SetClipboardData(CF_UNICODETEXT, memory).is_null() {
                        GlobalFree(memory);
                        Err("could not set clipboard text".to_string())
                    } else {
                        Ok(())
                    }
                }
            }
        };
        unsafe { CloseClipboard() };
        result
    }
}

#[cfg(not(windows))]
mod clipboard {
    pub fn get_text() -> Result<String, String> {
        Err("camera clipboard shortcuts are only available on Windows".to_string())
    }
    pub fn set_text(_: &str) -> Result<(), String> {
        Err("camera clipboard shortcuts are only available on Windows".to_string())
    }
}

struct Camera {
    eye: Vec3,
    yaw: f32,
    pitch: f32,
}

impl Camera {
    fn forward(&self) -> Vec3 {
        Vec3::new(
            -self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        )
    }

    fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }
}

fn camera_clipboard_text(camera: &Camera) -> String {
    format!(
        "{},{},{},{},{}",
        camera.eye.x, camera.eye.y, camera.eye.z, camera.yaw, camera.pitch
    )
}

fn parse_camera_clipboard(text: &str) -> Result<Camera, String> {
    let values: Vec<f32> = text
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|part| {
            !part.is_empty()
                && !part.eq_ignore_ascii_case("pos")
                && !part.eq_ignore_ascii_case("yaw")
                && !part.eq_ignore_ascii_case("pitch")
        })
        .map(|part| {
            part.parse::<f32>()
                .map_err(|_| format!("invalid camera number {part:?}"))
        })
        .collect::<Result<_, _>>()?;
    if values.len() != 5 || values.iter().any(|v| !v.is_finite()) {
        return Err("clipboard must contain X Y Z YAW PITCH or X,Y,Z,YAW,PITCH".to_string());
    }
    Ok(Camera {
        eye: Vec3::new(values[0], values[1], values[2]),
        yaw: values[3],
        pitch: values[4],
    })
}

struct AppState {
    // Renderer must be dropped before the window it draws into.
    renderer: Renderer,
    camera: Camera,
    keys: HashSet<KeyCode>,
    captured: bool,
    last_frame: Instant,
    title_timer: Instant,
    title_frames: u32,
    stats_timer: Instant,
    stats_frames: u32,
    print_stats: bool,
    slow_camera: bool,
    window: Arc<Window>,
}

impl AppState {
    fn set_capture(&mut self, capture: bool) {
        if capture == self.captured {
            return;
        }
        let result = if capture {
            self.window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined))
                .map(|_| {
                    self.window.set_cursor_visible(false);
                })
        } else {
            self.window.set_cursor_visible(true);
            self.window.set_cursor_grab(CursorGrabMode::None)
        };
        match result {
            Ok(()) => {
                self.captured = capture;
                if !capture {
                    self.keys.clear();
                }
            }
            Err(e) => {
                eprintln!("could not change mouse capture: {e}");
            }
        }
    }

    fn update_title(&mut self, fps: f32) {
        let lighting = self.renderer.lighting_mode();
        let view = match self.renderer.billboard_mode() {
            BillboardMode::Normal => "mesh",
            BillboardMode::Impostor => "IMPOSTOR BILLBOARDS",
            BillboardMode::ImpostorLit => "IMPOSTOR BILLBOARDS + NORMALS + SHADOWS",
            BillboardMode::ImpostorTrace => "IMPOSTOR TRACE DEBUG",
        };
        let trace = self.renderer.trace_mode().label();
        let gi_weight = if self.renderer.ix_style_gi_weighting()
            && self.renderer.trace_mode().uses_ray_query()
            && self.renderer.trace_mode().uses_probe_gi()
        {
            " | GI IX-STYLE"
        } else {
            ""
        };
        let probes = match self.renderer.probe_debug_mode() {
            ProbeDebugMode::Off => "",
            ProbeDebugMode::Spheres => " | PROBES",
            ProbeDebugMode::SpheresAndLinks => " | PROBES+LINKS",
            ProbeDebugMode::Surfels => " | SURFELS",
        };
        let sunlight = self.renderer.sunlight_mode().label();
        let vsync = if self.renderer.vsync_enabled() {
            "on"
        } else {
            "off"
        };
        self.window.set_title(&format!(
            "gitoy | {:.0} fps | {} | {} | trace {} | impostor views {} | vsync {} | sun {}{}{} | click: capture mouse  G: lighting  R: reset GI  V: view  N: 34/32/26/16 views  B: trace  K: GI visibility toggle  L: GI interpolation  P: probe debug  T: reflection DDA  U: vsync  M: sun  X: slow movement  F12: screenshot  Esc: release mouse",
            fps,
            lighting.label(),
            view,
            trace,
            self.renderer.impostor_view_count(),
            vsync,
            sunlight,
            gi_weight,
            probes
        ));
    }

    fn render(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0, 0.1);
        self.last_frame = now;

        if self.captured {
            let (forward, right) = (self.camera.forward(), self.camera.right());
            let mut direction = Vec3::ZERO;
            if self.keys.contains(&KeyCode::KeyW) {
                direction += forward;
            }
            if self.keys.contains(&KeyCode::KeyS) {
                direction -= forward;
            }
            if self.keys.contains(&KeyCode::KeyD) {
                direction += right;
            }
            if self.keys.contains(&KeyCode::KeyA) {
                direction -= right;
            }
            if self.keys.contains(&KeyCode::Space) {
                direction += Vec3::Y;
            }
            if self.keys.contains(&KeyCode::ShiftLeft) || self.keys.contains(&KeyCode::ShiftRight) {
                direction -= Vec3::Y;
            }
            if direction.length_squared() > 0.0 {
                let mut speed = MOVE_SPEED;
                if self.keys.contains(&KeyCode::ControlLeft)
                    || self.keys.contains(&KeyCode::ControlRight)
                {
                    speed *= SPRINT_MULTIPLIER;
                }
                if self.slow_camera {
                    speed *= SLOW_MOVE_MULTIPLIER;
                }
                self.camera.eye += direction.normalize() * speed * dt;
            }
        }

        if let Err(e) = self
            .renderer
            .render(self.camera.eye, self.camera.yaw, self.camera.pitch)
        {
            eprintln!("render error: {e}");
            return;
        }

        self.title_frames += 1;
        let title_elapsed = self.title_timer.elapsed().as_secs_f32();
        if title_elapsed >= 0.5 {
            let fps = self.title_frames as f32 / title_elapsed;
            self.title_frames = 0;
            self.title_timer = Instant::now();
            self.update_title(fps);
        }

        if self.print_stats {
            self.stats_frames += 1;
            let stats_elapsed = self.stats_timer.elapsed().as_secs_f32();
            if stats_elapsed >= 1.0 {
                println!(
                    "stats: {:.1} fps, eye ({:.1}, {:.1}, {:.1}), mode {}",
                    self.stats_frames as f32 / stats_elapsed,
                    self.camera.eye.x,
                    self.camera.eye.y,
                    self.camera.eye.z,
                    self.renderer.lighting_mode().label()
                );
                self.stats_frames = 0;
                self.stats_timer = Instant::now();
            }
        }
    }
}

pub struct App {
    state: Option<AppState>,
    print_stats: bool,
    trimesh: bool,
}

impl App {
    pub fn new(trimesh: bool) -> Self {
        Self {
            state: None,
            print_stats: std::env::var_os("GITOY_STATS").is_some(),
            trimesh,
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title(
                "gitoy | click: capture mouse  WASD: move  Space/Shift: up/down  Ctrl: fast  X: slow  G: GI  R: reset  Esc: release",
            )
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = match event_loop.create_window(attributes) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("could not create window: {e}");
                event_loop.exit();
                return;
            }
        };
        let mut renderer = match Renderer::new(window.clone(), self.trimesh) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("renderer initialization failed: {e}");
                event_loop.exit();
                return;
            }
        };
        renderer.set_sunlight_mode(SunlightMode::SunAndShadow);
        println!("controls: click to capture the mouse; WASD fly, Space up, Shift down, Ctrl boost, X slow movement, mouse look, G cycle lighting (GI / no GI), R reset GI, V cycle view (mesh / impostor debug / lit impostor debug / impostor trace), N cycle 34/32/26/16 impostor views, B cycle trace type (J-TRACE / Raycast / SURFEL / PATH / IX), K toggle final GI visibility weighting, L cycle GI interpolation (Chebyshev / surfel / normals), P cycle probe debug, T toggle reflection DDA debug, U toggle vsync, M cycle sunlight (sun+shadow / just sun / ambient only), F12 screenshot, Esc release mouse.");
        let (nonempty, draws) = renderer.impostor_stats();
        println!("starting: {nonempty} non-empty metacubes, {draws} impostor view draws queued for incremental rasterization");
        let now = Instant::now();
        self.state = Some(AppState {
            renderer,
            camera: Camera {
                eye: Vec3::from_array(crate::vk::DEFAULT_EYE),
                yaw: crate::vk::DEFAULT_YAW,
                pitch: crate::vk::DEFAULT_PITCH,
            },
            keys: HashSet::new(),
            captured: false,
            last_frame: now,
            title_timer: now,
            title_frames: 0,
            stats_timer: now,
            stats_frames: 0,
            print_stats: self.print_stats,
            slow_camera: false,
            window,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                state.renderer.resize(size.width, size.height);
            }
            WindowEvent::RedrawRequested => {
                state.render();
            }
            WindowEvent::Focused(false) => {
                state.set_capture(false);
                state.keys.clear();
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !state.captured {
                    state.set_capture(true);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        repeat,
                        ..
                    },
                ..
            } => {
                if repeat {
                    return;
                }
                match key_state {
                    ElementState::Pressed => {
                        if code == KeyCode::Escape {
                            if state.captured {
                                state.set_capture(false);
                            }
                            return;
                        }
                        state.keys.insert(code);
                        let ctrl = state.keys.contains(&KeyCode::ControlLeft)
                            || state.keys.contains(&KeyCode::ControlRight);
                        if ctrl && code == KeyCode::KeyC {
                            let text = camera_clipboard_text(&state.camera);
                            match clipboard::set_text(&text) {
                                Ok(()) => println!("camera copied: {text}"),
                                Err(e) => eprintln!("camera copy failed: {e}"),
                            }
                            return;
                        }
                        if ctrl && code == KeyCode::KeyV {
                            match clipboard::get_text()
                                .and_then(|text| parse_camera_clipboard(&text))
                            {
                                Ok(camera) => {
                                    let text = camera_clipboard_text(&camera);
                                    state.camera = camera;
                                    println!("camera pasted: {text}");
                                }
                                Err(e) => eprintln!("camera paste failed: {e}"),
                            }
                            return;
                        }
                        match code {
                            KeyCode::KeyG => {
                                let mode = state.renderer.cycle_lighting_mode();
                                println!(
                                    "lighting: {}{}",
                                    mode.label(),
                                    if mode == LightingMode::Gi {
                                        " (accumulation restarts from zero)"
                                    } else {
                                        " (GI history cleared)"
                                    }
                                );
                            }
                            KeyCode::KeyR => {
                                state.renderer.reset_gi();
                                println!("GI: history reset");
                            }
                            KeyCode::KeyV => {
                                let mode = state.renderer.cycle_billboard_mode();
                                println!(
                                    "view: {}",
                                    match mode {
                                        BillboardMode::Normal => "raster mesh",
                                        BillboardMode::Impostor => {
                                            "impostor billboard debug (selected view per metacube, no world raytrace)"
                                        }
                                        BillboardMode::ImpostorLit => {
                                            "impostor billboards + rendered normals + current shadows"
                                        }
                                        BillboardMode::ImpostorTrace => {
                                            "impostor trace debug (water-style non-aligned GI trace rays)"
                                        }
                                    }
                                );
                            }
                            KeyCode::KeyB => {
                                let mode = state.renderer.cycle_trace_mode();
                                println!("trace: {} (GI accumulation cleared)", mode.label());
                            }
                            KeyCode::KeyK => {
                                let enabled = state.renderer.toggle_ix_style_gi_weighting();
                                println!(
                                    "ray-query GI visibility: {}",
                                    if enabled {
                                        "final lookup uses IX-style weights (update masking kept)"
                                    } else {
                                        "final lookup uses moment distance weighting"
                                    }
                                );
                            }
                            KeyCode::KeyL => {
                                let mode = state.renderer.cycle_gi_interpolation_mode();
                                println!(
                                    "GI interpolation: {} (GI accumulation cleared)",
                                    mode.label()
                                );
                            }
                            KeyCode::KeyP => {
                                let mode = state.renderer.cycle_probe_debug_mode();
                                println!("probe debug: {}", mode.label());
                            }
                            KeyCode::KeyX => {
                                state.slow_camera = !state.slow_camera;
                                println!(
                                    "camera slow mode: {}",
                                    if state.slow_camera { "on (0.1x)" } else { "off" }
                                );
                            }
                            KeyCode::KeyU => {
                                let enabled = state.renderer.toggle_vsync();
                                println!(
                                    "vsync: {} ({})",
                                    if enabled { "on" } else { "off" },
                                    if enabled {
                                        "FIFO"
                                    } else {
                                        "uncapped present mode"
                                    }
                                );
                            }
                            KeyCode::KeyM => {
                                let mode = state.renderer.cycle_sunlight_mode();
                                println!("sunlight: {}", mode.label());
                            }
                            KeyCode::KeyT => {
                                let enabled = state.renderer.toggle_reflection_dda_debug();
                                println!(
                                    "water reflections: {}",
                                    if enabled {
                                        "DDA debug reference"
                                    } else {
                                        "GI probe field"
                                    }
                                );
                            }
                            KeyCode::KeyN => {
                                let count = state.renderer.cycle_impostor_view_count();
                                println!("impostor views: {} (GI accumulation reset)", count);
                            }
                            KeyCode::F12 => {
                                let stamp = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .map(|d| d.as_millis())
                                    .unwrap_or(0);
                                let path = PathBuf::from(format!("screenshots/gitoy_{stamp}.png"));
                                state.renderer.request_screenshot(path.clone());
                                println!("screenshot queued: {}", path.display());
                            }
                            _ => {}
                        }
                    }
                    ElementState::Released => {
                        state.keys.remove(&code);
                    }
                }
            }
            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if !state.captured {
            return;
        }
        if let DeviceEvent::MouseMotion { delta } = event {
            let dx = delta.0 as f32 * SENSITIVITY;
            let dy = delta.1 as f32 * SENSITIVITY;
            state.camera.yaw -= dx;
            state.camera.pitch = (state.camera.pitch - dy).clamp(-1.553, 1.553);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}
