//! Raw Vulkan 1.3 renderer.
//!
//! Pipeline overview:
//! 1. At start-up the 34-view, classic 26-view, Tammes 16-view and Tammes
//!    32-view impostor sets of every 8^3 GI metacube are rasterized into a 2176x64 RGBA8 target, an R32F depth
//!    target and an RGBA8 normal target. A compute shader immediately encodes
//!    them as BC1 color, BC4 depth and BC1 normal blocks in staging buffers.
//! 2. Those buffers are copied into three texture arrays (BC1 color, BC4 depth,
//!    BC1 normals).
//! 3. GI compute shaders trace rays through those impostors (DDA inside the
//!    origin cube) and accumulate L1 spherical-harmonic incident radiance in
//!    a body-centered probe lattice using ping-pong history blending.
//! 4. The final graphics pass ray-traces sun shadows through the same data
//!    and shades terrain with direct sun + pyramid-interpolated GI.

use ash::khr;
use ash::vk;
use ash::{Device, Entry, Instance};
use bytemuck::{Pod, Zeroable};
use gitoy::blocks::WATER_LAYER;
use gitoy::mesh::{
    build_impostor_mesh, build_world_mesh, ImpostorRange, ImpostorVertex, WorldVertex,
};
use gitoy::trimesh_scene;
use gitoy::views::{
    self, ATLAS_H, ATLAS_W, BOUND_RADIUS, CLASSIC_VIEW_COUNT, TAMMES32_VIEW_COUNT,
    TAMMES_VIEW_COUNT, VIEW_COLS, VIEW_COUNT, VIEW_RES,
};
use gitoy::world::{self, World, CUBE, CUBE_COUNT, NCX, NCY, NCZ, WX, WY, WZ};
use glam::{Mat4, Vec3};
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use std::ffi::CString;
use std::mem::size_of;
use std::path::PathBuf;
use std::sync::Arc;
use winit::window::Window;

const SEED: u64 = 0xC0FF_EE12_3456_789A;
/// Default interactive/headless camera: a high, scenic overview near the spawn
/// area (the demo starts in noclip flight).
pub const DEFAULT_EYE: [f32; 3] = [20.0, 42.0, 106.0];
pub const DEFAULT_YAW: f32 = -0.88;
pub const DEFAULT_PITCH: f32 = -0.33;
const MAX_FRAMES_IN_FLIGHT: usize = 2;
/// GI coarse-cell lattice: two world units per corner spacing, doubled along
/// z in storage to interleave each cell's corner and middle probes.
const GI_WX: i32 = WX / 2;
const GI_WY: i32 = WY / 2;
const GI_WZ: i32 = WZ / 2;
const GI_STORAGE_WZ: i32 = GI_WZ * 2;
/// Directional visibility moments per probe. The doubled probe lattice keeps
/// each probe's equirectangular visibility map at 16x8: each hemisphere is an
/// 8x8 square.
const GI_VIS_W: i32 = 16;
const GI_VIS_H: i32 = 8;
/// Fixed-size sparse probe-to-surfel visibility hash table. Each slot stores
/// an exact two-word key; the buffer is cleared with the GI history.
const GI_SURFEL_TABLE_SIZE: u32 = 1 << 23;
const GI_SURFEL_TABLE_BYTES: u64 = GI_SURFEL_TABLE_SIZE as u64 * 8;
/// Fixed-capacity path-traced radiance surfel field. Records are three vec4s:
/// exact position, exact normal, and mean incident indirect radiance with the
/// path sample count in alpha. Two header words hold the allocated and live
/// counts. The same buffer holds the construction BVH, its Morton sort keys,
/// the compact CSR shading lookup.
const SURFEL_RADIANCE_CAPACITY: u32 = 1 << 20;
const SURFEL_DISCOVERY_CHUNKS: i32 = 4;
const SURFEL_RECORD_BYTES: u64 = std::mem::size_of::<[u32; 8]>() as u64;
const SURFEL_RADIANCE_BYTES: u64 = SURFEL_RADIANCE_CAPACITY as u64 * SURFEL_RECORD_BYTES;
const SURFEL_BVH_NODE_WORDS: u64 = 2 * SURFEL_RADIANCE_CAPACITY as u64 * 8;
const SURFEL_BVH_SORT_WORDS: u64 = SURFEL_RADIANCE_CAPACITY as u64 * 2;
const SURFEL_CELL_COUNT: u64 = WX as u64 * WY as u64 * WZ as u64;
const SURFEL_CSR_WORDS: u64 = SURFEL_CELL_COUNT * 2
    + 2 * SURFEL_RADIANCE_CAPACITY as u64
    + (SURFEL_CELL_COUNT + 255) / 256;
const SURFEL_CELL_BOUND_WORDS: u64 = SURFEL_CELL_COUNT * 2;
const SURFEL_PVS_HASH_SLOTS: u64 = 1 << 21;
const SURFEL_PVS_MAX_ENTRIES: u64 = 40_000_000;
const SURFEL_PVS_HASH_WORDS: u64 = SURFEL_PVS_HASH_SLOTS * 2;
const SURFEL_PVS_BLOCK_WORDS: u64 = SURFEL_PVS_HASH_SLOTS / 256;
const SURFEL_PVS_COUNT_WORDS: u64 = SURFEL_PVS_HASH_SLOTS;
const SURFEL_PVS_SH_CAPACITY: u64 = 1_000_000;
const SURFEL_PVS_SH_INDEX_WORDS: u64 = SURFEL_PVS_HASH_SLOTS;
const SURFEL_PVS_SH_WORDS: u64 = SURFEL_PVS_SH_CAPACITY * 6 * 18;
const SURFEL_PVS_SH_SLOT_WORDS: u64 = SURFEL_PVS_SH_CAPACITY;
const SURFEL_PVS_CLASS_BOUNDARY_WORDS: u64 = SURFEL_PVS_SH_CAPACITY * 6;
const SURFEL_GRID_BUCKETS: u64 = 4
    + SURFEL_BVH_NODE_WORDS
    + SURFEL_BVH_SORT_WORDS
    + SURFEL_CSR_WORDS
    + SURFEL_CELL_BOUND_WORDS
    + SURFEL_PVS_HASH_WORDS
    + SURFEL_PVS_MAX_ENTRIES
    + SURFEL_PVS_BLOCK_WORDS
    + SURFEL_PVS_COUNT_WORDS
    + SURFEL_PVS_SH_INDEX_WORDS
    + SURFEL_PVS_SH_WORDS
    + SURFEL_PVS_SH_SLOT_WORDS
    + SURFEL_PVS_CLASS_BOUNDARY_WORDS;
const SURFEL_GRID_BYTES: u64 = SURFEL_GRID_BUCKETS * std::mem::size_of::<u32>() as u64;
/// Three orthogonal 12-segment rings per probe sphere, two vertices per edge.
const PROBE_SPHERE_VERTEX_COUNT: u32 = 12 * 3 * 2;
/// Number of z slices written per frame while building the next generation.
/// A sweep reads a frozen source field and swaps generations only when all
/// slices are complete, so spreading the work does not mix generations.
const GI_SLICES_PER_FRAME: i32 = 8;
/// Fixed GI update budget. After this many complete sweeps, stop updating.
/// `gi_frame` counts completed staged sweeps, not rendered frames.
const GI_SWEEP_COUNT: u32 = 16;
const _: () = assert!((WZ as u32) % (GI_SLICES_PER_FRAME as u32) == 0);
const WORDS_PER_BC_LAYER: u32 = (ATLAS_W / 4) * (ATLAS_H / 4) * 2; // 8704 BC blocks, 2 uints each
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const TARGET_COLOR_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const TARGET_DEPTH_FORMAT: vk::Format = vk::Format::R32_SFLOAT;
const GI_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// Linear HDR scene color; tonemapping and gamma happen only in the final
/// presentation shader, after all linear-space alpha blending.
const HDR_SCENE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// Linear exposure, applied once at the end of tonemap immediately before Reinhard.
const SCENE_EXPOSURE: f32 = 2.0;
const IMPOSTOR_NORMAL_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const CASCADE_COUNT: usize = 4;
const SHADOW_MAP_SIZE: u32 = 2048;
const SHADOW_FAR: f32 = 240.0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LightingMode {
    Gi,
    NoGi,
}

impl LightingMode {
    pub fn label(self) -> &'static str {
        match self {
            LightingMode::Gi => "GI",
            LightingMode::NoGi => "no GI",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SunlightMode {
    SunAndShadow,
    SunOnly,
    AmbientOnly,
}

impl SunlightMode {
    pub fn label(self) -> &'static str {
        match self {
            SunlightMode::SunAndShadow => "sun+shadow",
            SunlightMode::SunOnly => "just sun",
            SunlightMode::AmbientOnly => "ambient only",
        }
    }

    fn hud_label(self) -> &'static str {
        match self {
            SunlightMode::SunAndShadow => "SUN+SHADOW",
            SunlightMode::SunOnly => "JUST SUN",
            SunlightMode::AmbientOnly => "AMBIENT ONLY",
        }
    }

    fn code(self) -> f32 {
        match self {
            SunlightMode::SunAndShadow => 1.0,
            SunlightMode::SunOnly => 0.5,
            SunlightMode::AmbientOnly => 0.0,
        }
    }

    fn next(self) -> Self {
        match self {
            SunlightMode::SunAndShadow => SunlightMode::SunOnly,
            SunlightMode::SunOnly => SunlightMode::AmbientOnly,
            SunlightMode::AmbientOnly => SunlightMode::SunAndShadow,
        }
    }

    pub fn uses_csm(self) -> bool {
        self == SunlightMode::SunAndShadow
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TraceMode {
    /// 1 = J-TRACE: jittered hardware ray query over the opaque mesh.
    JTrace,
    /// 2 = IX: impostor views for every cube, including the origin cube.
    ImpostorAll,
    /// 3 = hardware ray query over the opaque triangle mesh.
    Raycast,
    /// 5 = moment-free probe fallback plus path-traced radiance surfels.
    SurfelRadiance,
    /// 4 = low-resolution path tracing with probe-guided importance sampling.
    PathTrace,
}

impl TraceMode {
    pub fn label(self) -> &'static str {
        match self {
            TraceMode::JTrace => "J-TRACE",
            TraceMode::ImpostorAll => "IX",
            TraceMode::Raycast => "RAYCAST",
            TraceMode::SurfelRadiance => "SURFEL",
            TraceMode::PathTrace => "PATH",
        }
    }

    fn code(self) -> f32 {
        match self {
            TraceMode::JTrace => 1.0,
            TraceMode::ImpostorAll => 2.0,
            TraceMode::Raycast => 3.0,
            TraceMode::SurfelRadiance => 5.0,
            TraceMode::PathTrace => 4.0,
        }
    }

    pub fn uses_ray_query(self) -> bool {
        matches!(
            self,
            TraceMode::JTrace
                | TraceMode::Raycast
                | TraceMode::SurfelRadiance
                | TraceMode::PathTrace
        )
    }

    pub fn uses_probe_gi(self) -> bool {
        self != TraceMode::PathTrace
    }

    /// PATH also builds and sweeps the probe field, but uses it only as a
    /// direction-sampling heuristic. Final PATH shading never reads it as
    /// radiance, so this remains separate from `uses_probe_gi`.
    pub fn sweeps_probe_field(self) -> bool {
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BillboardMode {
    Normal,
    Impostor,
    ImpostorLit,
    ImpostorTrace,
}

impl BillboardMode {
    pub fn label(self) -> &'static str {
        match self {
            BillboardMode::Normal => "MESH",
            BillboardMode::Impostor => "BILLBOARDS",
            BillboardMode::ImpostorLit => "BILLBOARDS LIT",
            BillboardMode::ImpostorTrace => "IMPOSTOR TRACE",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ProbeDebugMode {
    Off,
    Spheres,
    SpheresAndLinks,
    Surfels,
}

impl ProbeDebugMode {
    pub fn label(self) -> &'static str {
        match self {
            ProbeDebugMode::Off => "off",
            ProbeDebugMode::Spheres => "probe spheres",
            ProbeDebugMode::SpheresAndLinks => "probe spheres + surfel links",
            ProbeDebugMode::Surfels => "radiance surfels",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GiInterpolationMode {
    Chebyshev,
    Surfel,
    ChebyshevNormals,
    ProbeOnly,
}

impl GiInterpolationMode {
    pub fn label(self) -> &'static str {
        match self {
            GiInterpolationMode::Chebyshev => "pure Chebyshev",
            GiInterpolationMode::Surfel => "surfel + Chebyshev",
            GiInterpolationMode::ChebyshevNormals => "Chebyshev + normals",
            GiInterpolationMode::ProbeOnly => "pure probe interpolation",
        }
    }
}

#[derive(Clone, Copy)]
struct CsmCascades {
    vps: [Mat4; CASCADE_COUNT],
    splits: [f32; CASCADE_COUNT],
}

macro_rules! vk_try {
    ($expr:expr, $ctx:expr) => {
        $expr.map_err(|e| format!("{}: {:?}", $ctx, e))?
    };
}

// ---------------------------------------------------------------------------
// Shader-facing uniform data
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SceneUbo {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    sun_color: [f32; 4],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    sky_ground: [f32; 4],
    gi_params: [f32; 4],
    /// World dimensions in xyz; w = full-resolution render width.
    dims: [i32; 4],
    cube_dims: [i32; 4],
    view_n: [[f32; 4]; VIEW_COUNT],
    view_u: [[f32; 4]; VIEW_COUNT],
    view_v: [[f32; 4]; VIEW_COUNT],
    shadow_vp: [[[f32; 4]; 4]; CASCADE_COUNT],
    shadow_splits: [f32; CASCADE_COUNT],
    /// x = sunlight mode (1 sun+shadow, 0.5 just sun, 0 ambient only).
    shadow_params: [f32; 4],
    /// 6 cube faces * 32 * 32 direction cells, four view-index bytes per u32.
    view_lut: [u32; 1536],
    /// x = camera center is inside a water volume, y = water pass was drawn,
    /// z = IX-style final GI weighting, w = full-resolution render height.
    water_params: [f32; 4],
    /// x = static surfel-visibility lookup enabled, y = normal-plane mode,
    /// z = PATH probe guidance enabled after the history set is publishable.
    /// Dynamic geometry callers explicitly take the Chebyshev path instead of
    /// this index.
    surfel_params: [f32; 4],
    /// L0-L2 spherical harmonics of the sunless sky dome, in the same
    /// unnormalized radiance-SH convention as the probe field.
    sky_sh: [[f32; 4]; 9],
}
const _: () = assert!(size_of::<SceneUbo>() == 8512);

fn sky_dome_radiance_cpu(
    y: f64,
    zenith: [f64; 3],
    horizon: [f64; 3],
    ground: [f64; 3],
) -> [f64; 3] {
    let up = y.clamp(0.0, 1.0);
    let sky_blend = 1.0 - (-up * 10.0).exp();
    let ground_blend = 1.0 - (y.min(0.0) * 20.0).exp();
    let mut result = [0.0; 3];
    for c in 0..3 {
        let sky = horizon[c] * (1.0 - sky_blend) + zenith[c] * sky_blend;
        result[c] = sky * (1.0 - ground_blend) + ground[c] * ground_blend;
    }
    result
}

/// Integrate the sunless `skyRadiance` dome against the nine real SH bases
/// used by `common.glsl`. The result uses the same raw-radiance projection as
/// the probe field, so the shared L2 cosine convolution applies unchanged.
fn sky_sh_coefficients(
    zenith: [f32; 3],
    horizon: [f32; 3],
    ground: [f32; 3],
) -> [[f32; 4]; 9] {
    const SH_C0: f64 = 0.28209479177387814;
    const SH_C1: f64 = 0.4886025119029199;
    let zenith64 = zenith.map(f64::from);
    let horizon64 = horizon.map(f64::from);
    let ground64 = ground.map(f64::from);
    let mut sh = [[0.0f64; 3]; 9];
    const Y_SAMPLES: usize = 1024;
    const PHI_SAMPLES: usize = 16;
    let dy = 2.0 / Y_SAMPLES as f64;
    let dphi = std::f64::consts::TAU / PHI_SAMPLES as f64;
    let domega = dy * dphi;
    for iy in 0..Y_SAMPLES {
        let y = -1.0 + (iy as f64 + 0.5) * dy;
        let radius = (1.0 - y * y).max(0.0).sqrt();
        let radiance = sky_dome_radiance_cpu(y, zenith64, horizon64, ground64);
        for ip in 0..PHI_SAMPLES {
            let phi = (ip as f64 + 0.5) * dphi;
            let x = radius * phi.cos();
            let z = radius * phi.sin();
            let basis = [
                SH_C0,
                SH_C1 * x,
                SH_C1 * y,
                SH_C1 * z,
                1.09254843 * x * y,
                1.09254843 * y * z,
                0.315391565 * (3.0 * z * z - 1.0),
                1.09254843 * x * z,
                0.546274215 * (x * x - y * y),
            ];
            for k in 0..9 {
                for c in 0..3 {
                    sh[k][c] += radiance[c] * basis[k] * domega;
                }
            }
        }
    }
    let mut out = [[0.0f32; 4]; 9];
    for k in 0..9 {
        for c in 0..3 {
            out[k][c] = sh[k][c] as f32;
        }
    }
    out
}

fn build_view_lut(views: &[views::ViewBasis]) -> [u32; 1536] {
    let mut lut = [0u32; 1536];
    for face in 0..6usize {
        for y in 0..32usize {
            for x in 0..32usize {
                let u = (x as f32 + 0.5) / 16.0 - 1.0;
                let v = (y as f32 + 0.5) / 16.0 - 1.0;
                let dir = match face {
                    0 => Vec3::new(1.0, v, u),
                    1 => Vec3::new(-1.0, v, -u),
                    2 => Vec3::new(u, 1.0, v),
                    3 => Vec3::new(u, -1.0, v),
                    4 => Vec3::new(u, v, 1.0),
                    _ => Vec3::new(-u, v, -1.0),
                }
                .normalize();
                let best = views
                    .iter()
                    .enumerate()
                    .max_by(|&(_, a), &(_, b)| a.n.dot(-dir).total_cmp(&b.n.dot(-dir)))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let index = (face * 32 + y) * 32 + x;
                lut[index >> 2] |= (best as u32) << ((index & 3) * 8);
            }
        }
    }
    lut
}

impl SceneUbo {
    #[allow(deprecated)]
    fn new(
        eye: Vec3,
        yaw: f32,
        pitch: f32,
        aspect: f32,
        views: &[views::ViewBasis],
        gi_enabled: bool,
        trace_mode: TraceMode,
        cascades: &CsmCascades,
        sunlight_mode: SunlightMode,
    ) -> Self {
        let forward = Vec3::new(
            -yaw.sin() * pitch.cos(),
            pitch.sin(),
            -yaw.cos() * pitch.cos(),
        );
        let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
        let up = right.cross(forward).normalize();

        let proj = Mat4::perspective_rh(70f32.to_radians(), aspect.max(0.01), 0.05, 500.0);
        let mut proj = proj;
        // Vulkan's NDC Y points down; flip the standard right-handed projection.
        proj.y_axis.y = -proj.y_axis.y;
        let view = Mat4::look_at_rh(eye, eye + forward, up);
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();

        let sun_dir = Vec3::new(0.45, 0.32, 0.35).normalize();

        let mut ubo = SceneUbo::zeroed();
        ubo.view_proj = view_proj.to_cols_array_2d();
        ubo.inv_view_proj = inv_view_proj.to_cols_array_2d();
        ubo.camera_pos = [eye.x, eye.y, eye.z, 1.0];
        ubo.sun_dir = [sun_dir.x, sun_dir.y, sun_dir.z, 0.0];
        // With the current sun elevation and sky palette, direct horizontal
        // sun plus cosine-weighted top-hemisphere sky is neutral RGB.
        ubo.sun_color = [3.509531, 3.343834, 2.346634, 0.0];
        // One scalar after palette selection: darken the whole sky dome to
        // keep the sky's integrated daylight energy below the sun's.
        let sky_scale = 0.85;
        // The zenith palette entry is an sRGB color with 60% HSV saturation;
        // the lighting UBO stores linear radiance.
        let zenith_srgb = [0.36_f32, 0.487529, 0.9];
        let zenith_linear = zenith_srgb.map(|c| {
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        });
        ubo.sky_zenith = [
            zenith_linear[0] * sky_scale,
            zenith_linear[1] * sky_scale,
            zenith_linear[2] * sky_scale,
            0.0,
        ];
        let horizon_linear = [3.08 * sky_scale, 3.14 * sky_scale, 3.2 * sky_scale];
        let ground_linear = [0.055 * sky_scale, 0.075 * sky_scale, 0.11 * sky_scale];
        ubo.sky_horizon = [
            horizon_linear[0],
            horizon_linear[1],
            horizon_linear[2],
            0.0,
        ];
        ubo.sky_ground = [
            ground_linear[0],
            ground_linear[1],
            ground_linear[2],
            0.0,
        ];
        static SKY_SH: std::sync::OnceLock<[[f32; 4]; 9]> = std::sync::OnceLock::new();
        ubo.sky_sh = *SKY_SH.get_or_init(|| {
            sky_sh_coefficients(
                zenith_linear.map(|c| c * sky_scale),
                horizon_linear,
                ground_linear,
            )
        });
        ubo.gi_params = [
            SCENE_EXPOSURE,
            if gi_enabled { 1.0 } else { 0.0 },
            trace_mode.code(),
            0.0,
        ];
        ubo.dims = [WX, WY, WZ, 0];
        ubo.cube_dims = [NCX, NCY, NCZ, CUBE];
        let view_lut = if views.len() == VIEW_COUNT {
            static LUT_34: std::sync::OnceLock<[u32; 1536]> = std::sync::OnceLock::new();
            LUT_34.get_or_init(|| build_view_lut(views))
        } else if views.len() == TAMMES_VIEW_COUNT {
            static LUT_16: std::sync::OnceLock<[u32; 1536]> = std::sync::OnceLock::new();
            LUT_16.get_or_init(|| build_view_lut(views))
        } else if views.len() == TAMMES32_VIEW_COUNT {
            static LUT_32: std::sync::OnceLock<[u32; 1536]> = std::sync::OnceLock::new();
            LUT_32.get_or_init(|| build_view_lut(views))
        } else {
            static LUT_26: std::sync::OnceLock<[u32; 1536]> = std::sync::OnceLock::new();
            LUT_26.get_or_init(|| build_view_lut(views))
        };
        ubo.view_lut.copy_from_slice(view_lut);
        for (i, v) in views.iter().enumerate() {
            let v = *v;
            let mut opposite = i;
            let mut opposite_dot = f32::NEG_INFINITY;
            for (j, w) in views.iter().enumerate() {
                let d = w.n.dot(-v.n);
                if d > opposite_dot {
                    opposite_dot = d;
                    opposite = j;
                }
            }
            ubo.view_n[i] = [v.n.x, v.n.y, v.n.z, v.weight];
            ubo.view_u[i] = [v.u.x, v.u.y, v.u.z, opposite as f32];
            ubo.view_v[i] = [v.v.x, v.v.y, v.v.z, 0.0];
        }
        for i in 0..CASCADE_COUNT {
            ubo.shadow_vp[i] = cascades.vps[i].to_cols_array_2d();
            ubo.shadow_splits[i] = cascades.splits[i];
        }
        ubo.shadow_params = [
            sunlight_mode.code(),
            SHADOW_FAR as f32 + 1.0 - 0.05,
            0.0,
            0.0,
        ];
        ubo.surfel_params = [1.0, 0.0, 0.0, 0.0];
        ubo
    }
}

#[allow(deprecated)]
fn compute_csm_cascades(eye: Vec3) -> CsmCascades {
    let sun_dir = Vec3::new(0.45, 0.32, 0.35).normalize();
    let near = 0.05f32;
    let far = SHADOW_FAR;
    let lambda = 0.55f32;

    let mut splits = [0f32; CASCADE_COUNT];
    for i in 1..=CASCADE_COUNT {
        let p = i as f32 / CASCADE_COUNT as f32;
        let log = near * (far / near).powf(p);
        let linear = near + (far - near) * p;
        splits[i - 1] = lambda * log + (1.0 - lambda) * linear;
    }

    let mut vps = [Mat4::IDENTITY; CASCADE_COUNT];
    for i in 0..CASCADE_COUNT {
        // Each cascade covers an isotropic sphere around the camera. The
        // fit depends only on camera position and the sun direction, never on
        // yaw/pitch/aspect, so rotating the view cannot change the shadow fit.
        let radius = splits[i];
        // Put the light eye beyond the whole shadowed world instead of only
        // immediately outside the receiver sphere. The orthographic XY box is
        // still tight around the receiver sphere, but the near/far depth range
        // must also contain casters between the receivers and the sun. At low
        // elevations deep underground those casters are much farther away
        // than `radius`, so clipping them caused CSM light leaks.
        let light_eye = eye + sun_dir * (SHADOW_FAR + 1.0);
        let light_view = Mat4::look_at_rh(light_eye, eye, Vec3::Y);
        let light_proj = Mat4::orthographic_rh(
            -radius,
            radius,
            -radius,
            radius,
            0.05,
            SHADOW_FAR + 1.0 + radius,
        );
        vps[i] = light_proj * light_view;
    }
    CsmCascades { vps, splits }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ViewPush {
    u: [f32; 4],
    v: [f32; 4],
    n: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompressPush {
    layer: u32,
    block_texels: u32,
    palette_max: u32,
    palette_small: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BillboardVertex {
    pos: [f32; 3],
    /// View-plane coordinate of this corner in [-1, 1].
    local: [f32; 2],
    view: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HudVertex {
    pos: [f32; 2],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GiPush {
    range: [i32; 4],
    frame: u32,
    /// Runtime loop bound so the driver cannot unroll all 128 visibility bins.
    vis_bins: i32,
    pad: [u32; 2],
}

fn shader_bytes(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let mut cursor = std::io::Cursor::new(bytes);
    ash::util::read_spv(&mut cursor).map_err(|e| format!("failed to read SPIR-V: {e}"))
}

// ---------------------------------------------------------------------------
// Core Vulkan objects and small helpers
// ---------------------------------------------------------------------------

struct VkCore {
    _entry: Entry,
    instance: Instance,
    surface: Option<vk::SurfaceKHR>,
    surface_loader: Option<khr::surface::Instance>,
    physical_device: vk::PhysicalDevice,
    device: Device,
    swapchain_loader: Option<khr::swapchain::Device>,
    queue_family: u32,
    queue: vk::Queue,
    gi_queue_family: u32,
    gi_queue: vk::Queue,
    command_pool: vk::CommandPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    sampler: vk::Sampler,
    linear_sampler: vk::Sampler,
    device_name: String,
    ray_query_supported: bool,
}

impl VkCore {
    /// Creates the Vulkan 1.3 instance/device. With `None` no surface is
    /// created and the renderer is fully headless (offscreen).
    unsafe fn new(window: Option<&Window>) -> Result<Self, String> {
        let entry = Entry::load().map_err(|e| format!("could not load vulkan-1: {e:?}"))?;

        #[cfg(not(target_os = "windows"))]
        {
            let _ = window;
            return Err("this demo currently creates windows with Win32; headless mode is also Windows-only in this build".to_string());
        }

        #[cfg(target_os = "windows")]
        {
            let wants_surface = window.is_some();
            let mut extension_names: Vec<*const std::os::raw::c_char> = Vec::new();
            if wants_surface {
                extension_names.push(khr::surface::NAME.as_ptr());
                extension_names.push(khr::win32_surface::NAME.as_ptr());
            }
            let app_name = CString::new("gitoy").unwrap();
            let engine_name = CString::new("gitoy").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .application_version(1)
                .engine_name(&engine_name)
                .engine_version(1)
                .api_version(vk::API_VERSION_1_3);
            let instance_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(&extension_names);
            let instance = vk_try!(
                entry.create_instance(&instance_info, None),
                "create instance"
            );

            let surface_loader = if wants_surface {
                Some(khr::surface::Instance::new(&entry, &instance))
            } else {
                None
            };
            let surface = if let Some(window) = window {
                let win32_loader = khr::win32_surface::Instance::new(&entry, &instance);
                let handle = window
                    .window_handle()
                    .map_err(|e| format!("window handle unavailable: {e:?}"))?
                    .as_raw();
                let RawWindowHandle::Win32(win32_handle) = handle else {
                    return Err("expected a Win32 window handle".to_string());
                };
                let hinstance = win32_handle.hinstance.map(|h| h.get()).unwrap_or(0);
                let surface_info = vk::Win32SurfaceCreateInfoKHR::default()
                    .hinstance(hinstance)
                    .hwnd(win32_handle.hwnd.get());
                Some(vk_try!(
                    win32_loader.create_win32_surface(&surface_info, None),
                    "create Win32 surface"
                ))
            } else {
                None
            };

            let physical_devices = vk_try!(
                instance.enumerate_physical_devices(),
                "enumerate physical devices"
            );
            if physical_devices.is_empty() {
                return Err("no Vulkan physical devices found".to_string());
            }

            let mut chosen: Option<(vk::PhysicalDevice, u32, String, i32)> = None;
            for &pd in &physical_devices {
                let props = instance.get_physical_device_properties(pd);
                let name = props
                    .device_name_as_c_str()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| "<unnamed>".to_string());

                let queue_families = instance.get_physical_device_queue_family_properties(pd);
                let mut chosen_qf = None;
                for (i, qf) in queue_families.iter().enumerate() {
                    if !qf
                        .queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                    {
                        continue;
                    }
                    let present = match (&surface_loader, surface) {
                        (Some(loader), Some(surface)) => loader
                            .get_physical_device_surface_support(pd, i as u32, surface)
                            .unwrap_or(false),
                        _ => true,
                    };
                    if present {
                        chosen_qf = Some(i as u32);
                        break;
                    }
                }
                let Some(queue_family) = chosen_qf else {
                    continue;
                };

                let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
                let has_storage_images = {
                    let mut features2 =
                        vk::PhysicalDeviceFeatures2::default().push_next(&mut features13);
                    instance.get_physical_device_features2(pd, &mut features2);
                    features2.features.shader_storage_image_extended_formats == vk::TRUE
                };
                let has_core_features = features13.dynamic_rendering == vk::TRUE
                    && features13.synchronization2 == vk::TRUE
                    && has_storage_images;
                if !has_core_features {
                    continue;
                }
                let fmt_props = instance.get_physical_device_format_properties(pd, GI_FORMAT);
                if !fmt_props
                    .optimal_tiling_features
                    .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
                {
                    continue;
                }

                let priority = match props.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 3,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 2,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => 1,
                    _ => 0,
                };
                let better = chosen.as_ref().map(|c| priority > c.3).unwrap_or(true);
                if better {
                    chosen = Some((pd, queue_family, name, priority));
                }
            }
            let Some((physical_device, queue_family, device_name, _)) = chosen else {
                return Err(
                    "no Vulkan 1.3 device with graphics+compute queues, dynamic rendering, synchronization2, and rgba16f storage images"
                        .to_string(),
                );
            };

            let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
                .dynamic_rendering(true)
                .synchronization2(true);
            let device_ext_props = instance
                .enumerate_device_extension_properties(physical_device)
                .unwrap_or_default();
            let has_device_ext = |name: &std::ffi::CStr| {
                device_ext_props
                    .iter()
                    .any(|p| p.extension_name_as_c_str().map_or(false, |n| n == name))
            };
            let ray_extensions_supported = has_device_ext(khr::acceleration_structure::NAME)
                && has_device_ext(khr::ray_query::NAME)
                && has_device_ext(khr::deferred_host_operations::NAME);
            let mut query_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut query_ray = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut query_bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
            let mut query_features = vk::PhysicalDeviceFeatures2::default();
            query_features = query_features.push_next(&mut query_accel);
            query_features = query_features.push_next(&mut query_ray);
            query_features = query_features.push_next(&mut query_bda);
            instance.get_physical_device_features2(physical_device, &mut query_features);
            let ray_query_supported = ray_extensions_supported
                && query_accel.acceleration_structure == vk::TRUE
                && query_ray.ray_query == vk::TRUE
                && query_bda.buffer_device_address == vk::TRUE;
            let mut accel_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(ray_query_supported);
            let mut ray_features =
                vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(ray_query_supported);
            let mut bda_features = vk::PhysicalDeviceBufferDeviceAddressFeatures::default()
                .buffer_device_address(ray_query_supported);
            let mut features2 = vk::PhysicalDeviceFeatures2::default();
            features2.features.shader_storage_image_extended_formats = vk::TRUE;
            features2 = features2.push_next(&mut features13);
            if ray_query_supported {
                features2 = features2.push_next(&mut accel_features);
                features2 = features2.push_next(&mut ray_features);
                features2 = features2.push_next(&mut bda_features);
            }

            let all_queue_families =
                instance.get_physical_device_queue_family_properties(physical_device);
            let family_queue_count = all_queue_families[queue_family as usize].queue_count;
            let compute_only_family = all_queue_families
                .iter()
                .enumerate()
                .find_map(|(i, q)| {
                    (i as u32 != queue_family
                        && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && q.queue_count > 0)
                        .then_some(i as u32)
                });
            let has_progress_queue =
                compute_only_family.is_some() || family_queue_count >= 2;
            let graphics_priorities = [1.0f32, 1.0f32];
            let gi_priorities = [1.0f32];
            let mut queue_info = vec![vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(if compute_only_family.is_some() {
                    &graphics_priorities[..1]
                } else {
                    &graphics_priorities[..family_queue_count.min(2) as usize]
                })];
            if let Some(compute_family) = compute_only_family {
                queue_info.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(compute_family)
                        .queue_priorities(&gi_priorities),
                );
            }
            let mut device_extension_names: Vec<*const std::os::raw::c_char> = Vec::new();
            if surface.is_some() {
                device_extension_names.push(khr::swapchain::NAME.as_ptr());
            }
            if ray_query_supported {
                device_extension_names.push(khr::acceleration_structure::NAME.as_ptr());
                device_extension_names.push(khr::ray_query::NAME.as_ptr());
                device_extension_names.push(khr::deferred_host_operations::NAME.as_ptr());
            }
            let device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_info)
                .enabled_extension_names(&device_extension_names)
                .push_next(&mut features2);
            let device = vk_try!(
                instance.create_device(physical_device, &device_info, None),
                "create logical device"
            );

            let swapchain_loader = if surface.is_some() {
                Some(khr::swapchain::Device::new(&instance, &device))
            } else {
                None
            };
            let queue = device.get_device_queue(queue_family, 0);
            let gi_queue_family = compute_only_family.unwrap_or(queue_family);
            let gi_queue = device.get_device_queue(
                gi_queue_family,
                if compute_only_family.is_some() {
                    0
                } else if has_progress_queue {
                    1
                } else {
                    0
                },
            );
            let mem_props = instance.get_physical_device_memory_properties(physical_device);

            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = vk_try!(
                device.create_command_pool(&pool_info, None),
                "create command pool"
            );

            let sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::REPEAT)
                .address_mode_v(vk::SamplerAddressMode::REPEAT)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .anisotropy_enable(false)
                .max_anisotropy(1.0)
                .compare_enable(false)
                .min_lod(0.0)
                .max_lod(0.0)
                .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK);
            let sampler = vk_try!(device.create_sampler(&sampler_info, None), "create sampler");
            let linear_sampler_info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .anisotropy_enable(false)
                .max_anisotropy(1.0)
                .compare_enable(false)
                .min_lod(0.0)
                .max_lod(0.0)
                .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK);
            let linear_sampler = vk_try!(
                device.create_sampler(&linear_sampler_info, None),
                "create linear sampler"
            );

            Ok(Self {
                _entry: entry,
                instance,
                surface,
                surface_loader,
                physical_device,
                device,
                swapchain_loader,
                queue_family,
                queue,
                gi_queue_family,
                gi_queue,
                command_pool,
                mem_props,
                sampler,
                linear_sampler,
                device_name,
                ray_query_supported,
            })
        }
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<u32, String> {
        for i in 0..self.mem_props.memory_type_count {
            if (type_bits & (1 << i)) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(properties)
            {
                return Ok(i);
            }
        }
        Err(format!(
            "no memory type for flags {:?} (bits {:#x})",
            properties, type_bits
        ))
    }

    unsafe fn create_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let families = [self.queue_family, self.gi_queue_family];
        let concurrent = self.queue_family != self.gi_queue_family;
        let mut info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(if concurrent {
                vk::SharingMode::CONCURRENT
            } else {
                vk::SharingMode::EXCLUSIVE
            });
        if concurrent {
            info = info.queue_family_indices(&families);
        }
        let buffer = vk_try!(self.device.create_buffer(&info, None), "create buffer");
        let req = self.device.get_buffer_memory_requirements(buffer);
        let memory_type = self.find_memory_type(req.memory_type_bits, properties)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(memory_type);
        let memory = match self.device.allocate_memory(&alloc, None) {
            Ok(m) => m,
            Err(e) => {
                self.device.destroy_buffer(buffer, None);
                return Err(format!("allocate buffer memory: {e:?}"));
            }
        };
        vk_try!(
            self.device.bind_buffer_memory(buffer, memory, 0),
            "bind buffer memory"
        );
        Ok((buffer, memory))
    }

    unsafe fn create_image(
        &self,
        image_type: vk::ImageType,
        format: vk::Format,
        extent: vk::Extent3D,
        array_layers: u32,
        usage: vk::ImageUsageFlags,
        tiling: vk::ImageTiling,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<(vk::Image, vk::DeviceMemory), String> {
        let families = [self.queue_family, self.gi_queue_family];
        let concurrent = self.queue_family != self.gi_queue_family;
        let mut info = vk::ImageCreateInfo::default()
            .image_type(image_type)
            .format(format)
            .extent(extent)
            .mip_levels(1)
            .array_layers(array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(tiling)
            .usage(usage)
            .sharing_mode(if concurrent {
                vk::SharingMode::CONCURRENT
            } else {
                vk::SharingMode::EXCLUSIVE
            })
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if concurrent {
            info = info.queue_family_indices(&families);
        }
        let image = vk_try!(self.device.create_image(&info, None), "create image");
        let req = self.device.get_image_memory_requirements(image);
        let memory_type = self.find_memory_type(req.memory_type_bits, properties)?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(memory_type);
        let memory = match self.device.allocate_memory(&alloc, None) {
            Ok(m) => m,
            Err(e) => {
                self.device.destroy_image(image, None);
                return Err(format!("allocate image memory: {e:?}"));
            }
        };
        vk_try!(
            self.device.bind_image_memory(image, memory, 0),
            "bind image memory"
        );
        Ok((image, memory))
    }

    unsafe fn create_image_view(
        &self,
        image: vk::Image,
        view_type: vk::ImageViewType,
        format: vk::Format,
        aspect: vk::ImageAspectFlags,
        base_layer: u32,
        layer_count: u32,
    ) -> Result<vk::ImageView, String> {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: base_layer,
                layer_count,
            });
        Ok(vk_try!(
            self.device.create_image_view(&info, None),
            "create image view"
        ))
    }

    /// Records one-time commands, submits them synchronously and frees the
    /// command buffer again. Used during start-up, world setup, and one-off
    /// resource initialization such as allocating the surfel table.
    unsafe fn one_time<F: FnOnce(&Device, vk::CommandBuffer)>(&self, f: F) -> Result<(), String> {
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = vk_try!(
            self.device.allocate_command_buffers(&alloc),
            "allocate init command buffer"
        )[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        vk_try!(
            self.device.begin_command_buffer(cb, &begin),
            "begin init cb"
        );
        f(&self.device, cb);
        vk_try!(self.device.end_command_buffer(cb), "end init cb");
        let command_buffers = [cb];
        let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
        vk_try!(
            self.device
                .queue_submit(self.queue, &[submit], vk::Fence::null()),
            "submit init cb"
        );
        vk_try!(self.device.queue_wait_idle(self.queue), "wait for init cb");
        self.device.free_command_buffers(self.command_pool, &[cb]);
        Ok(())
    }

    unsafe fn upload_buffer(
        &self,
        data: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let size = data.len().max(4) as u64;
        let (staging, staging_mem) = self.create_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mapped = vk_try!(
            self.device
                .map_memory(staging_mem, 0, size, vk::MemoryMapFlags::empty()),
            "map staging buffer"
        );
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped as *mut u8, data.len());
        self.device.unmap_memory(staging_mem);

        let (buffer, memory) = self.create_buffer(
            size,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let copy = vk::BufferCopy::default().size(data.len() as u64);
        let result = self.one_time(|device, cb| {
            device.cmd_copy_buffer(cb, staging, buffer, &[copy]);
        });
        self.device.destroy_buffer(staging, None);
        self.device.free_memory(staging_mem, None);
        result?;
        Ok((buffer, memory))
    }
}

impl Drop for VkCore {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_sampler(self.sampler, None);
            self.device.destroy_sampler(self.linear_sampler, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            if let (Some(loader), Some(surface)) = (&self.surface_loader, self.surface) {
                loader.destroy_surface(surface, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

// Barrier helpers (Vulkan 1.3 synchronization2).
unsafe fn barrier_image(
    device: &Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = vk::ImageMemoryBarrier2 {
        src_stage_mask: src_stage,
        src_access_mask: src_access,
        dst_stage_mask: dst_stage,
        dst_access_mask: dst_access,
        old_layout,
        new_layout,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image,
        subresource_range: vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        },
        ..Default::default()
    };
    let barriers = [barrier];
    let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    device.cmd_pipeline_barrier2(cmd, &dep);
}

unsafe fn barrier_memory(
    device: &Device,
    cmd: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let barrier = vk::MemoryBarrier2 {
        src_stage_mask: src_stage,
        src_access_mask: src_access,
        dst_stage_mask: dst_stage,
        dst_access_mask: dst_access,
        ..Default::default()
    };
    let barriers = [barrier];
    let dep = vk::DependencyInfo::default().memory_barriers(&barriers);
    device.cmd_pipeline_barrier2(cmd, &dep);
}

unsafe fn dispatch_surfel_bvh_stage(
    device: &Device,
    cmd: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    range: [i32; 4],
    frame: u32,
    groups: u32,
) {
    let push = GiPush {
        range,
        frame,
        vis_bins: GI_VIS_W * GI_VIS_H,
        pad: [0; 2],
    };
    device.cmd_push_constants(
        cmd,
        layout,
        vk::ShaderStageFlags::COMPUTE,
        0,
        bytemuck::bytes_of(&push),
    );
    device.cmd_dispatch(cmd, groups, 1, 1);
    barrier_memory(
        device,
        cmd,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_WRITE,
        vk::PipelineStageFlags2::COMPUTE_SHADER,
        vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
    );
}

unsafe fn destroy_buffer(device: &Device, buffer: vk::Buffer, memory: vk::DeviceMemory) {
    device.destroy_buffer(buffer, None);
    device.free_memory(memory, None);
}

unsafe fn destroy_image(
    device: &Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
) {
    if view != vk::ImageView::null() {
        device.destroy_image_view(view, None);
    }
    device.destroy_image(image, None);
    device.free_memory(memory, None);
}

// ---------------------------------------------------------------------------
// Swapchain
// ---------------------------------------------------------------------------

struct Swapchain {
    handle: vk::SwapchainKHR,
    format: vk::Format,
    screenshot_supported: bool,
    extent: vk::Extent2D,
    images: Vec<vk::Image>,
    views: Vec<vk::ImageView>,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    hdr_image: vk::Image,
    hdr_memory: vk::DeviceMemory,
    hdr_view: vk::ImageView,
    water: WaterGbuffer,
    path: PathGbuffer,
    render_finished: Vec<vk::Semaphore>,
}

struct WaterGbuffer {
    normal_image: vk::Image,
    normal_memory: vk::DeviceMemory,
    normal_view: vk::ImageView,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
}

#[derive(Clone, Copy)]
struct WaterHandles {
    normal_image: vk::Image,
    normal_view: vk::ImageView,
    depth_image: vk::Image,
    depth_view: vk::ImageView,
}

impl WaterGbuffer {
    fn handles(&self) -> WaterHandles {
        WaterHandles {
            normal_image: self.normal_image,
            normal_view: self.normal_view,
            depth_image: self.depth_image,
            depth_view: self.depth_view,
        }
    }
}

unsafe fn create_water_gbuffer(
    core: &VkCore,
    width: u32,
    height: u32,
) -> Result<WaterGbuffer, String> {
    let extent = vk::Extent3D {
        width: width.max(1),
        height: height.max(1),
        depth: 1,
    };
    let color_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
    let (normal_image, normal_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        HDR_SCENE_FORMAT,
        extent,
        1,
        color_usage,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let normal_view = core.create_image_view(
        normal_image,
        vk::ImageViewType::TYPE_2D,
        HDR_SCENE_FORMAT,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
    )?;
    let (depth_image, depth_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        vk::Format::R32_SFLOAT,
        extent,
        1,
        color_usage,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let depth_view = core.create_image_view(
        depth_image,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R32_SFLOAT,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
    )?;
    core.one_time(|device, cb| {
        for image in [normal_image, depth_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }
    })?;
    Ok(WaterGbuffer {
        normal_image,
        normal_memory,
        normal_view,
        depth_image,
        depth_memory,
        depth_view,
    })
}

unsafe fn destroy_water_gbuffer(core: &VkCore, water: &WaterGbuffer) {
    core.device.destroy_image_view(water.normal_view, None);
    core.device.destroy_image(water.normal_image, None);
    core.device.free_memory(water.normal_memory, None);
    core.device.destroy_image_view(water.depth_view, None);
    core.device.destroy_image(water.depth_image, None);
    core.device.free_memory(water.depth_memory, None);
}

struct PathGbuffer {
    width: u32,
    height: u32,
    raw_image: vk::Image,
    raw_memory: vk::DeviceMemory,
    raw_view: vk::ImageView,
    filtered_image: vk::Image,
    filtered_memory: vk::DeviceMemory,
    filtered_view: vk::ImageView,
    denoise_a_image: vk::Image,
    denoise_a_memory: vk::DeviceMemory,
    denoise_a_view: vk::ImageView,
    denoise_b_image: vk::Image,
    denoise_b_memory: vk::DeviceMemory,
    denoise_b_view: vk::ImageView,
    surface_image: vk::Image,
    surface_memory: vk::DeviceMemory,
    surface_view: vk::ImageView,
    reflection_raw_image: vk::Image,
    reflection_raw_memory: vk::DeviceMemory,
    reflection_raw_view: vk::ImageView,
    reflection_filtered_image: vk::Image,
    reflection_filtered_memory: vk::DeviceMemory,
    reflection_filtered_view: vk::ImageView,
    reflection_surface_image: vk::Image,
    reflection_surface_memory: vk::DeviceMemory,
    reflection_surface_view: vk::ImageView,
    reflection_fog_image: vk::Image,
    reflection_fog_memory: vk::DeviceMemory,
    reflection_fog_view: vk::ImageView,
    fog_image: vk::Image,
    fog_memory: vk::DeviceMemory,
    fog_view: vk::ImageView,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
}

#[derive(Clone, Copy)]
struct PathHandles {
    width: u32,
    height: u32,
    raw_image: vk::Image,
    raw_view: vk::ImageView,
    filtered_image: vk::Image,
    filtered_view: vk::ImageView,
    denoise_a_image: vk::Image,
    denoise_a_view: vk::ImageView,
    denoise_b_image: vk::Image,
    denoise_b_view: vk::ImageView,
    surface_image: vk::Image,
    surface_view: vk::ImageView,
    reflection_raw_image: vk::Image,
    reflection_raw_view: vk::ImageView,
    reflection_filtered_image: vk::Image,
    reflection_filtered_view: vk::ImageView,
    reflection_surface_image: vk::Image,
    reflection_surface_view: vk::ImageView,
    reflection_fog_image: vk::Image,
    reflection_fog_view: vk::ImageView,
    fog_image: vk::Image,
    fog_view: vk::ImageView,
    depth_view: vk::ImageView,
}

impl PathGbuffer {
    fn handles(&self) -> PathHandles {
        PathHandles {
            width: self.width,
            height: self.height,
            raw_image: self.raw_image,
            raw_view: self.raw_view,
            filtered_image: self.filtered_image,
            filtered_view: self.filtered_view,
            denoise_a_image: self.denoise_a_image,
            denoise_a_view: self.denoise_a_view,
            denoise_b_image: self.denoise_b_image,
            denoise_b_view: self.denoise_b_view,
            surface_image: self.surface_image,
            surface_view: self.surface_view,
            reflection_raw_image: self.reflection_raw_image,
            reflection_raw_view: self.reflection_raw_view,
            reflection_filtered_image: self.reflection_filtered_image,
            reflection_filtered_view: self.reflection_filtered_view,
            reflection_surface_image: self.reflection_surface_image,
            reflection_surface_view: self.reflection_surface_view,
            reflection_fog_image: self.reflection_fog_image,
            reflection_fog_view: self.reflection_fog_view,
            fog_image: self.fog_image,
            fog_view: self.fog_view,
            depth_view: self.depth_view,
        }
    }
}

unsafe fn create_path_color_image(
    core: &VkCore,
    extent: vk::Extent3D,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let (image, memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        HDR_SCENE_FORMAT,
        extent,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let view = core.create_image_view(
        image,
        vk::ImageViewType::TYPE_2D,
        HDR_SCENE_FORMAT,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
    )?;
    Ok((image, memory, view))
}

unsafe fn create_path_gbuffer(
    core: &VkCore,
    width: u32,
    height: u32,
) -> Result<PathGbuffer, String> {
    let path_width = (width / 4).max(1);
    let path_height = (height / 4).max(1);
    let extent = vk::Extent3D {
        width: path_width,
        height: path_height,
        depth: 1,
    };
    let (raw_image, raw_memory, raw_view) = create_path_color_image(core, extent)?;
    let (filtered_image, filtered_memory, filtered_view) =
        create_path_color_image(core, extent)?;
    let (denoise_a_image, denoise_a_memory, denoise_a_view) =
        create_path_color_image(core, extent)?;
    let (denoise_b_image, denoise_b_memory, denoise_b_view) =
        create_path_color_image(core, extent)?;
    let (surface_image, surface_memory, surface_view) =
        create_path_color_image(core, extent)?;
    let (reflection_raw_image, reflection_raw_memory, reflection_raw_view) =
        create_path_color_image(core, extent)?;
    let (
        reflection_filtered_image,
        reflection_filtered_memory,
        reflection_filtered_view,
    ) = create_path_color_image(core, extent)?;
    let (
        reflection_surface_image,
        reflection_surface_memory,
        reflection_surface_view,
    ) = create_path_color_image(core, extent)?;
    let (reflection_fog_image, reflection_fog_memory, reflection_fog_view) =
        create_path_color_image(core, extent)?;
    let (fog_image, fog_memory, fog_view) = create_path_color_image(core, extent)?;
    let (depth_image, depth_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        DEPTH_FORMAT,
        extent,
        1,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let depth_view = core.create_image_view(
        depth_image,
        vk::ImageViewType::TYPE_2D,
        DEPTH_FORMAT,
        vk::ImageAspectFlags::DEPTH,
        0,
        1,
    )?;
    core.one_time(|device, cb| {
        for image in [
            raw_image,
            filtered_image,
            denoise_a_image,
            denoise_b_image,
            surface_image,
            reflection_raw_image,
            reflection_filtered_image,
            reflection_surface_image,
            reflection_fog_image,
            fog_image,
        ] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }
        barrier_image(
            device,
            cb,
            depth_image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );
    })?;
    Ok(PathGbuffer {
        width: path_width,
        height: path_height,
        raw_image,
        raw_memory,
        raw_view,
        filtered_image,
        filtered_memory,
        filtered_view,
        denoise_a_image,
        denoise_a_memory,
        denoise_a_view,
        denoise_b_image,
        denoise_b_memory,
        denoise_b_view,
        surface_image,
        surface_memory,
        surface_view,
        reflection_raw_image,
        reflection_raw_memory,
        reflection_raw_view,
        reflection_filtered_image,
        reflection_filtered_memory,
        reflection_filtered_view,
        reflection_surface_image,
        reflection_surface_memory,
        reflection_surface_view,
        reflection_fog_image,
        reflection_fog_memory,
        reflection_fog_view,
        fog_image,
        fog_memory,
        fog_view,
        depth_image,
        depth_memory,
        depth_view,
    })
}

unsafe fn destroy_path_gbuffer(core: &VkCore, path: &PathGbuffer) {
    for (image, memory, view) in [
        (path.raw_image, path.raw_memory, path.raw_view),
        (
            path.filtered_image,
            path.filtered_memory,
            path.filtered_view,
        ),
        (
            path.denoise_a_image,
            path.denoise_a_memory,
            path.denoise_a_view,
        ),
        (
            path.denoise_b_image,
            path.denoise_b_memory,
            path.denoise_b_view,
        ),
        (
            path.surface_image,
            path.surface_memory,
            path.surface_view,
        ),
        (
            path.reflection_raw_image,
            path.reflection_raw_memory,
            path.reflection_raw_view,
        ),
        (
            path.reflection_filtered_image,
            path.reflection_filtered_memory,
            path.reflection_filtered_view,
        ),
        (
            path.reflection_surface_image,
            path.reflection_surface_memory,
            path.reflection_surface_view,
        ),
        (
            path.reflection_fog_image,
            path.reflection_fog_memory,
            path.reflection_fog_view,
        ),
        (path.fog_image, path.fog_memory, path.fog_view),
    ] {
        core.device.destroy_image_view(view, None);
        core.device.destroy_image(image, None);
        core.device.free_memory(memory, None);
    }
    core.device.destroy_image_view(path.depth_view, None);
    core.device.destroy_image(path.depth_image, None);
    core.device.free_memory(path.depth_memory, None);
}

fn preferred_surface_format(formats: &[vk::SurfaceFormatKHR]) -> Option<vk::SurfaceFormatKHR> {
    const PREFERRED: [vk::Format; 3] = [
        vk::Format::B8G8R8A8_UNORM,
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::A8B8G8R8_UNORM_PACK32,
    ];
    for want in PREFERRED {
        if let Some(f) = formats
            .iter()
            .find(|f| f.format == want && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        {
            return Some(*f);
        }
    }
    formats
        .iter()
        .find(|f| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
        .or_else(|| formats.first())
        .copied()
}

unsafe fn create_swapchain(
    core: &VkCore,
    width: u32,
    height: u32,
    vsync: bool,
) -> Result<Swapchain, String> {
    let surface = core.surface.ok_or("window mode needs a Vulkan surface")?;
    let surface_loader = core
        .surface_loader
        .as_ref()
        .ok_or("window mode needs a surface loader")?;
    let swapchain_loader = core
        .swapchain_loader
        .as_ref()
        .ok_or("window mode needs a swapchain loader")?;
    let caps = vk_try!(
        surface_loader.get_physical_device_surface_capabilities(core.physical_device, surface),
        "query surface capabilities"
    );
    let formats = vk_try!(
        surface_loader.get_physical_device_surface_formats(core.physical_device, surface),
        "query surface formats"
    );
    let present_modes = vk_try!(
        surface_loader.get_physical_device_surface_present_modes(core.physical_device, surface),
        "query present modes"
    );
    let surface_format =
        preferred_surface_format(&formats).ok_or("surface reports no formats".to_string())?;

    let extent = if caps.current_extent.width != u32::MAX && caps.current_extent.height != u32::MAX
    {
        caps.current_extent
    } else {
        vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        }
    };
    let width = extent.width.max(1);
    let height = extent.height.max(1);
    let extent = vk::Extent2D { width, height };

    let mut image_count = caps.min_image_count + 1;
    if caps.max_image_count > 0 {
        image_count = image_count.min(caps.max_image_count);
    }
    let present_mode = if vsync {
        vk::PresentModeKHR::FIFO
    } else if present_modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
        vk::PresentModeKHR::IMMEDIATE
    } else if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
        vk::PresentModeKHR::MAILBOX
    } else {
        vk::PresentModeKHR::FIFO
    };
    let composite_alpha = if caps
        .supported_composite_alpha
        .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
    {
        vk::CompositeAlphaFlagsKHR::OPAQUE
    } else if caps
        .supported_composite_alpha
        .contains(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED)
    {
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
    } else if caps
        .supported_composite_alpha
        .contains(vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED)
    {
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED
    } else {
        vk::CompositeAlphaFlagsKHR::INHERIT
    };

    let queue_families = [core.queue_family];
    let screenshot_supported = caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_SRC);
    let mut swapchain_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
    if screenshot_supported {
        swapchain_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    let info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .min_image_count(image_count)
        .image_format(surface_format.format)
        .image_color_space(surface_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .image_usage(swapchain_usage)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .queue_family_indices(&queue_families)
        .pre_transform(caps.current_transform)
        .composite_alpha(composite_alpha)
        .present_mode(present_mode)
        .clipped(true);
    let handle = vk_try!(
        swapchain_loader.create_swapchain(&info, None),
        "create swapchain"
    );
    let images = vk_try!(
        swapchain_loader.get_swapchain_images(handle),
        "get swapchain images"
    );
    let mut views = Vec::with_capacity(images.len());
    for &image in &images {
        let view = match core.create_image_view(
            image,
            vk::ImageViewType::TYPE_2D,
            surface_format.format,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        views.push(view);
    }

    let (depth_image, depth_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        DEPTH_FORMAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let depth_view = core.create_image_view(
        depth_image,
        vk::ImageViewType::TYPE_2D,
        DEPTH_FORMAT,
        vk::ImageAspectFlags::DEPTH,
        0,
        1,
    )?;
    let (hdr_image, hdr_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        HDR_SCENE_FORMAT,
        vk::Extent3D {
            width,
            height,
            depth: 1,
        },
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let hdr_view = core.create_image_view(
        hdr_image,
        vk::ImageViewType::TYPE_2D,
        HDR_SCENE_FORMAT,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
    )?;

    let mut render_finished = Vec::with_capacity(images.len());
    for _ in 0..images.len() {
        let sem = vk_try!(
            core.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None),
            "create render-finished semaphore"
        );
        render_finished.push(sem);
    }

    // The depth attachment stays in DEPTH_ATTACHMENT_OPTIMAL for its lifetime.
    core.one_time(|device, cb| {
        barrier_image(
            device,
            cb,
            depth_image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );
    })?;

    let water = create_water_gbuffer(core, width, height)?;
    let path = create_path_gbuffer(core, width, height)?;
    Ok(Swapchain {
        handle,
        format: surface_format.format,
        screenshot_supported,
        extent,
        images,
        views,
        depth_image,
        depth_memory,
        depth_view,
        hdr_image,
        hdr_memory,
        hdr_view,
        water,
        path,
        render_finished,
    })
}

impl Swapchain {
    unsafe fn destroy(&mut self, core: &VkCore) {
        for &sem in &self.render_finished {
            core.device.destroy_semaphore(sem, None);
        }
        if self.depth_view != vk::ImageView::null() {
            core.device.destroy_image_view(self.depth_view, None);
        }
        if self.depth_image != vk::Image::null() {
            core.device.destroy_image(self.depth_image, None);
            core.device.free_memory(self.depth_memory, None);
        }
        if self.hdr_view != vk::ImageView::null() {
            core.device.destroy_image_view(self.hdr_view, None);
        }
        if self.hdr_image != vk::Image::null() {
            core.device.destroy_image(self.hdr_image, None);
            core.device.free_memory(self.hdr_memory, None);
        }
        destroy_water_gbuffer(core, &self.water);
        destroy_path_gbuffer(core, &self.path);
        for &v in &self.views {
            core.device.destroy_image_view(v, None);
        }
        if self.handle != vk::SwapchainKHR::null() {
            if let Some(loader) = core.swapchain_loader.as_ref() {
                loader.destroy_swapchain(self.handle, None);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Descriptors, pipelines, resources
// ---------------------------------------------------------------------------

fn binding(
    binding: u32,
    descriptor_type: vk::DescriptorType,
    stage_flags: vk::ShaderStageFlags,
) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(descriptor_type)
        .descriptor_count(1)
        .stage_flags(stage_flags)
}

unsafe fn create_descriptor_pool(device: &Device) -> Result<vk::DescriptorPool, String> {
    let sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 12,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 96,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 224,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 32,
        },
    ];
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(24)
        .pool_sizes(&sizes);
    Ok(vk_try!(
        device.create_descriptor_pool(&info, None),
        "create descriptor pool"
    ))
}

unsafe fn allocate_sets(
    device: &Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
    count: usize,
) -> Result<Vec<vk::DescriptorSet>, String> {
    let layouts = vec![layout; count];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    Ok(vk_try!(
        device.allocate_descriptor_sets(&info),
        "allocate descriptor sets"
    ))
}

unsafe fn create_set_layout(
    device: &Device,
    bindings: &[vk::DescriptorSetLayoutBinding],
) -> Result<vk::DescriptorSetLayout, String> {
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    Ok(vk_try!(
        device.create_descriptor_set_layout(&info, None),
        "create descriptor set layout"
    ))
}

unsafe fn write_sampler_descriptor(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    view: vk::ImageView,
    sampler: vk::Sampler,
    layout: vk::ImageLayout,
) {
    let info = [vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(view)
        .image_layout(layout)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(&info);
    device.update_descriptor_sets(&[write], &[]);
}

unsafe fn write_storage_image_descriptor(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    view: vk::ImageView,
    layout: vk::ImageLayout,
) {
    let info = [vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(layout)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .image_info(&info);
    device.update_descriptor_sets(&[write], &[]);
}

unsafe fn write_buffer_descriptor(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    descriptor_type: vk::DescriptorType,
    buffer: vk::Buffer,
    offset: u64,
    range: u64,
) {
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(offset)
        .range(range)];
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(descriptor_type)
        .buffer_info(&info);
    device.update_descriptor_sets(&[write], &[]);
}

unsafe fn write_acceleration_descriptor(
    device: &Device,
    set: vk::DescriptorSet,
    binding: u32,
    acceleration_structure: vk::AccelerationStructureKHR,
) {
    let structures = [acceleration_structure];
    let mut accel_info = vk::WriteDescriptorSetAccelerationStructureKHR::default()
        .acceleration_structures(&structures);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_count(1)
        .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
        .push_next(&mut accel_info);
    device.update_descriptor_sets(&[write], &[]);
}

unsafe fn create_shader_module(device: &Device, bytes: &[u8]) -> Result<vk::ShaderModule, String> {
    let code = shader_bytes(bytes)?;
    let info = vk::ShaderModuleCreateInfo::default().code(&code);
    Ok(vk_try!(
        device.create_shader_module(&info, None),
        "create shader module"
    ))
}

unsafe fn create_compute_pipeline(
    device: &Device,
    bytes: &[u8],
    layout: vk::PipelineLayout,
) -> Result<vk::Pipeline, String> {
    let module = create_shader_module(device, bytes)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let result = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
    device.destroy_shader_module(module, None);
    match result {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, e)) => Err(format!("create compute pipeline: {e:?}")),
    }
}

struct GraphicsPipelineDesc<'a> {
    vert: &'a [u8],
    frag: &'a [u8],
    vertex_bindings: &'a [vk::VertexInputBindingDescription],
    vertex_attributes: &'a [vk::VertexInputAttributeDescription],
    color_formats: &'a [vk::Format],
    depth_format: vk::Format,
    depth_test: bool,
    blend: bool,
    cull_mode: vk::CullModeFlags,
    layout: vk::PipelineLayout,
}

unsafe fn create_graphics_pipeline(
    device: &Device,
    desc: &GraphicsPipelineDesc,
) -> Result<vk::Pipeline, String> {
    create_graphics_pipeline_depth_write(
        device,
        desc,
        desc.depth_test,
        vk::PrimitiveTopology::TRIANGLE_LIST,
    )
}

unsafe fn create_graphics_pipeline_depth_write(
    device: &Device,
    desc: &GraphicsPipelineDesc,
    depth_write: bool,
    topology: vk::PrimitiveTopology,
) -> Result<vk::Pipeline, String> {
    let vert_module = create_shader_module(device, desc.vert)?;
    let frag_module = match create_shader_module(device, desc.frag) {
        Ok(m) => m,
        Err(e) => {
            device.destroy_shader_module(vert_module, None);
            return Err(e);
        }
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_module)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(desc.vertex_bindings)
        .vertex_attribute_descriptions(desc.vertex_attributes);
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(topology)
        .primitive_restart_enable(false);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(desc.cull_mode)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(false)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1)
        .sample_shading_enable(false);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(desc.depth_test)
        .depth_write_enable(depth_write)
        .depth_compare_op(vk::CompareOp::LESS)
        .depth_bounds_test_enable(false)
        .stencil_test_enable(false)
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0);
    let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc
        .color_formats
        .iter()
        .map(|_| {
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(desc.blend)
                .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
                .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
                .alpha_blend_op(vk::BlendOp::ADD)
                .color_write_mask(vk::ColorComponentFlags::RGBA)
        })
        .collect();
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&blend_attachments);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(desc.color_formats)
        .depth_attachment_format(desc.depth_format);
    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(desc.layout)
        .push_next(&mut rendering_info);

    let result =
        device.create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None);
    device.destroy_shader_module(vert_module, None);
    device.destroy_shader_module(frag_module, None);
    match result {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, e)) => Err(format!("create graphics pipeline: {e:?}")),
    }
}

// ---- Scene resources --------------------------------------------------------

struct RaySceneResources {
    acceleration_structure: vk::AccelerationStructureKHR,
    acceleration_buffer: vk::Buffer,
    acceleration_memory: vk::DeviceMemory,
    blas: vk::AccelerationStructureKHR,
    blas_buffer: vk::Buffer,
    blas_memory: vk::DeviceMemory,
}

struct SceneResources {
    scene_buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    scene_memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    scene_ptrs: [*mut SceneUbo; MAX_FRAMES_IN_FLIGHT],
    atlas_image: vk::Image,
    atlas_memory: vk::DeviceMemory,
    atlas_view: vk::ImageView,
    voxel_buffer: vk::Buffer,
    voxel_memory: vk::DeviceMemory,
    chunk_buffer: vk::Buffer,
    chunk_memory: vk::DeviceMemory,
    world_vb: vk::Buffer,
    world_vb_memory: vk::DeviceMemory,
    world_vertex_count: u32,
    shadow_vertex_count: u32,
    ray_scene: Option<RaySceneResources>,
}

unsafe fn create_scene_resources(
    core: &VkCore,
    world: &World,
    atlas: &[u8],
    world_mesh: &[WorldVertex],
    ranges: &[ImpostorRange],
) -> Result<SceneResources, String> {
    let ubo_size = size_of::<SceneUbo>() as u64;
    let mut scene_buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
    let mut scene_memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
    let mut scene_ptrs = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let (buffer, memory) = core.create_buffer(
            ubo_size,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let ptr = vk_try!(
            core.device
                .map_memory(memory, 0, ubo_size, vk::MemoryMapFlags::empty()),
            "map scene UBO"
        ) as *mut SceneUbo;
        scene_buffers[i] = buffer;
        scene_memories[i] = memory;
        scene_ptrs[i] = ptr;
    }

    // Block texture array (R8G8B8A8_UNORM, 16x16xLAYER_COUNT).
    let (atlas_image, atlas_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        vk::Format::R8G8B8A8_UNORM,
        vk::Extent3D {
            width: gitoy::blocks::TEX_SIZE as u32,
            height: gitoy::blocks::TEX_SIZE as u32,
            depth: 1,
        },
        gitoy::blocks::LAYER_COUNT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let atlas_view = core.create_image_view(
        atlas_image,
        vk::ImageViewType::TYPE_2D_ARRAY,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
        0,
        gitoy::blocks::LAYER_COUNT,
    )?;
    {
        let (staging, staging_mem) = core.create_buffer(
            atlas.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mapped = vk_try!(
            core.device.map_memory(
                staging_mem,
                0,
                atlas.len() as u64,
                vk::MemoryMapFlags::empty()
            ),
            "map atlas staging buffer"
        );
        std::ptr::copy_nonoverlapping(atlas.as_ptr(), mapped as *mut u8, atlas.len());
        core.device.unmap_memory(staging_mem);
        let layer_size = (gitoy::blocks::TEX_SIZE * gitoy::blocks::TEX_SIZE * 4) as u64;
        core.one_time(|device, cb| {
            barrier_image(
                device,
                cb,
                atlas_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
            for layer in 0..gitoy::blocks::LAYER_COUNT {
                let region = vk::BufferImageCopy {
                    buffer_offset: layer as u64 * layer_size,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    image_extent: vk::Extent3D {
                        width: gitoy::blocks::TEX_SIZE as u32,
                        height: gitoy::blocks::TEX_SIZE as u32,
                        depth: 1,
                    },
                };
                device.cmd_copy_buffer_to_image(
                    cb,
                    staging,
                    atlas_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            barrier_image(
                device,
                cb,
                atlas_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        })?;
        core.device.destroy_buffer(staging, None);
        core.device.free_memory(staging_mem, None);
    }

    // Voxel grid as a tightly packed SSBO of u32 words (4 u8 voxels per word).
    let mut voxel_words = Vec::with_capacity(world.voxels.len() / 4);
    for chunk in world.voxels.chunks_exact(4) {
        voxel_words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let (voxel_buffer, voxel_memory) = core.upload_buffer(
        bytemuck::cast_slice(&voxel_words),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    // The metacube lattice is independent of the voxel grid. A chunk exists
    // when it contains voxels or any non-empty impostor sheet. This covers
    // chunks with solid voxel contents but no exposed faces, and trimesh
    // chunks with geometry but no voxels. Empty cells have no stored contents.
    debug_assert_eq!(ranges.len(), CUBE_COUNT);
    let mut chunk_flags = vec![0u32; CUBE_COUNT];
    for z in 0..WZ {
        for y in 0..WY {
            for x in 0..WX {
                if world.voxels[(x + WX * (y + WY * z)) as usize] != 0 {
                    let ci = (x / CUBE) + NCX * ((y / CUBE) + NCY * (z / CUBE));
                    chunk_flags[ci as usize] = 1;
                }
            }
        }
    }
    for (ci, range) in ranges.iter().enumerate() {
        if range.count != 0 {
            chunk_flags[ci] = 1;
        }
    }
    let (chunk_buffer, chunk_memory) = core.upload_buffer(
        bytemuck::cast_slice(&chunk_flags),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    let mut world_vb_usage = vk::BufferUsageFlags::VERTEX_BUFFER;
    if core.ray_query_supported {
        world_vb_usage |= vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
    let (world_vb, world_vb_memory) =
        core.upload_buffer(bytemuck::cast_slice(world_mesh), world_vb_usage)?;
    // Water quads are appended after the opaque terrain mesh. The shadow pass
    // must stop before them.
    let shadow_vertex_count = world_mesh
        .iter()
        .take_while(|v| v.layer != WATER_LAYER as f32)
        .count() as u32;
    let ray_scene = if core.ray_query_supported {
        Some(create_ray_scene_resources(
            core,
            world_vb,
            shadow_vertex_count / 3,
        )?)
    } else {
        None
    };

    Ok(SceneResources {
        scene_buffers,
        scene_memories,
        scene_ptrs,
        atlas_image,
        atlas_memory,
        atlas_view,
        voxel_buffer,
        voxel_memory,
        chunk_buffer,
        chunk_memory,
        world_vb,
        world_vb_memory,
        world_vertex_count: world_mesh.len() as u32,
        shadow_vertex_count,
        ray_scene,
    })
}

unsafe fn create_ray_scene_resources(
    core: &VkCore,
    world_vb: vk::Buffer,
    primitive_count: u32,
) -> Result<RaySceneResources, String> {
    let accel = ash::khr::acceleration_structure::Device::new(&core.instance, &core.device);
    let world_address = core
        .device
        .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(world_vb));
    let triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: world_address,
        })
        .vertex_stride(size_of::<WorldVertex>() as u64)
        .max_vertex(primitive_count * 3)
        .index_type(vk::IndexType::NONE_KHR)
        .index_data(vk::DeviceOrHostAddressConstKHR::default())
        .transform_data(vk::DeviceOrHostAddressConstKHR::default());
    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
    let geometries = [geometry];
    let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);
    let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    accel.get_acceleration_structure_build_sizes(
        vk::AccelerationStructureBuildTypeKHR::DEVICE,
        &build_info,
        &[primitive_count],
        &mut blas_sizes,
    );
    let (blas_buffer, blas_memory) = core.create_buffer(
        blas_sizes.acceleration_structure_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let blas = vk_try!(
        accel.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(blas_buffer)
                .size(blas_sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
            None
        ),
        "create BLAS"
    );
    let (blas_scratch, blas_scratch_memory) = core.create_buffer(
        blas_sizes.build_scratch_size + 255,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let blas_scratch_address = {
        let addr = core.device.get_buffer_device_address(
            &vk::BufferDeviceAddressInfo::default().buffer(blas_scratch),
        );
        (addr + 255) & !255
    };
    let build_info =
        build_info
            .dst_acceleration_structure(blas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: blas_scratch_address,
            });
    let range =
        vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(primitive_count);
    let ranges = [range];
    core.one_time(|device, cb| {
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ,
        );
        accel.cmd_build_acceleration_structures(cb, &[build_info], &[&ranges]);
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ,
        );
    })?;
    destroy_buffer(&core.device, blas_scratch, blas_scratch_memory);
    let blas_address = accel.get_acceleration_structure_device_address(
        &vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(blas),
    );
    let instance = vk::AccelerationStructureInstanceKHR {
        transform: vk::TransformMatrixKHR {
            matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
        instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
        instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
            0,
            vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
        ),
        acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
            device_handle: blas_address,
        },
    };
    let instance_bytes = std::slice::from_raw_parts(
        (&instance as *const vk::AccelerationStructureInstanceKHR) as *const u8,
        size_of::<vk::AccelerationStructureInstanceKHR>(),
    );
    let (instance_buffer, instance_memory) = core.upload_buffer(
        instance_bytes,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
    )?;
    let instance_address = core
        .device
        .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(instance_buffer));
    let instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .array_of_pointers(false)
        .data(vk::DeviceOrHostAddressConstKHR {
            device_address: instance_address,
        });
    let geometry = vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .flags(vk::GeometryFlagsKHR::OPAQUE)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances });
    let geometries = [geometry];
    let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);
    let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    accel.get_acceleration_structure_build_sizes(
        vk::AccelerationStructureBuildTypeKHR::DEVICE,
        &build_info,
        &[1],
        &mut tlas_sizes,
    );
    let (acceleration_buffer, acceleration_memory) = core.create_buffer(
        tlas_sizes.acceleration_structure_size,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let acceleration_structure = vk_try!(
        accel.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(acceleration_buffer)
                .size(tlas_sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
            None
        ),
        "create TLAS"
    );
    let (tlas_scratch, tlas_scratch_memory) = core.create_buffer(
        tlas_sizes.build_scratch_size + 255,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let tlas_scratch_address = {
        let addr = core.device.get_buffer_device_address(
            &vk::BufferDeviceAddressInfo::default().buffer(tlas_scratch),
        );
        (addr + 255) & !255
    };
    let build_info = build_info
        .dst_acceleration_structure(acceleration_structure)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: tlas_scratch_address,
        });
    let range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1);
    let ranges = [range];
    core.one_time(|device, cb| {
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ,
        );
        accel.cmd_build_acceleration_structures(cb, &[build_info], &[&ranges]);
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR | vk::AccessFlags2::SHADER_READ,
        );
    })?;
    destroy_buffer(&core.device, tlas_scratch, tlas_scratch_memory);
    destroy_buffer(&core.device, instance_buffer, instance_memory);
    Ok(RaySceneResources {
        acceleration_structure,
        acceleration_buffer,
        acceleration_memory,
        blas,
        blas_buffer,
        blas_memory,
    })
}

// ---- Impostor resources ----------------------------------------------------

struct ImpostorResources {
    bc1_image: vk::Image,
    bc1_memory: vk::DeviceMemory,
    bc1_view: vk::ImageView,
    bc4_image: vk::Image,
    bc4_memory: vk::DeviceMemory,
    bc4_view: vk::ImageView,
    normal_image: vk::Image,
    normal_memory: vk::DeviceMemory,
    normal_view: vk::ImageView,
    bc1_buffer: vk::Buffer,
    bc1_buffer_memory: vk::DeviceMemory,
    bc4_buffer: vk::Buffer,
    bc4_buffer_memory: vk::DeviceMemory,
    normal_buffer: vk::Buffer,
    normal_buffer_memory: vk::DeviceMemory,
    target_color_image: vk::Image,
    target_color_memory: vk::DeviceMemory,
    target_color_view: vk::ImageView,
    target_depth_image: vk::Image,
    target_depth_memory: vk::DeviceMemory,
    target_depth_view: vk::ImageView,
    target_normal_image: vk::Image,
    target_normal_memory: vk::DeviceMemory,
    target_normal_view: vk::ImageView,
    target_hw_depth_image: vk::Image,
    target_hw_depth_memory: vk::DeviceMemory,
    target_hw_depth_view: vk::ImageView,
    impostor_pipeline: vk::Pipeline,
    compress_pipeline: vk::Pipeline,
    impostor_set_layout: vk::DescriptorSetLayout,
    compress_set_layout: vk::DescriptorSetLayout,
    impostor_pipeline_layout: vk::PipelineLayout,
    compress_pipeline_layout: vk::PipelineLayout,
    impostor_set: vk::DescriptorSet,
    compress_set: vk::DescriptorSet,
    impostor_vb: vk::Buffer,
    impostor_vb_memory: vk::DeviceMemory,
    ranges: Vec<ImpostorRange>,
    next_cube: usize,
    completed_cubes: usize,
    done: bool,
    nonempty_cubes: usize,
    total_view_draws: usize,
    nonempty_layers: Vec<u32>,
}

unsafe fn create_impostor_resources(
    core: &VkCore,
    pool: vk::DescriptorPool,
    atlas_view: vk::ImageView,
    impostor_mesh: &[ImpostorVertex],
    ranges: &[ImpostorRange],
) -> Result<ImpostorResources, String> {
    let limits = core
        .instance
        .get_physical_device_properties(core.physical_device)
        .limits;
    if CUBE_COUNT as u32 > limits.max_image_array_layers {
        return Err(format!(
            "device supports only {} array layers, need {} for impostor atlases",
            limits.max_image_array_layers, CUBE_COUNT
        ));
    }

    let layer_count = CUBE_COUNT as u32;
    let atlas_extent = vk::Extent3D {
        width: ATLAS_W,
        height: ATLAS_H,
        depth: 1,
    };

    // Final BC1 colour and BC4 depth texture arrays.
    let (bc1_image, bc1_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        atlas_extent,
        layer_count,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let bc1_view = core.create_image_view(
        bc1_image,
        vk::ImageViewType::TYPE_2D_ARRAY,
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        vk::ImageAspectFlags::COLOR,
        0,
        layer_count,
    )?;
    let (bc4_image, bc4_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        vk::Format::BC4_UNORM_BLOCK,
        atlas_extent,
        layer_count,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let bc4_view = core.create_image_view(
        bc4_image,
        vk::ImageViewType::TYPE_2D_ARRAY,
        vk::Format::BC4_UNORM_BLOCK,
        vk::ImageAspectFlags::COLOR,
        0,
        layer_count,
    )?;
    // World-space normal atlas (encoded as n*0.5+0.5, then BC1 compressed).
    // It is used only by the lit billboard debug mode.
    let (normal_image, normal_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        atlas_extent,
        layer_count,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let normal_view = core.create_image_view(
        normal_image,
        vk::ImageViewType::TYPE_2D_ARRAY,
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        vk::ImageAspectFlags::COLOR,
        0,
        layer_count,
    )?;

    let words_bytes = CUBE_COUNT as u64 * WORDS_PER_BC_LAYER as u64 * 4;
    let (bc1_buffer, bc1_buffer_memory) = core.create_buffer(
        words_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let (bc4_buffer, bc4_buffer_memory) = core.create_buffer(
        words_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let (normal_buffer, normal_buffer_memory) = core.create_buffer(
        words_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    // Offscreen targets rasterized for one cube at a time.
    let (target_color_image, target_color_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        TARGET_COLOR_FORMAT,
        atlas_extent,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let target_color_view = core.create_image_view(
        target_color_image,
        vk::ImageViewType::TYPE_2D,
        TARGET_COLOR_FORMAT,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
    )?;
    let (target_depth_image, target_depth_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        TARGET_DEPTH_FORMAT,
        atlas_extent,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let target_depth_view = core.create_image_view(
        target_depth_image,
        vk::ImageViewType::TYPE_2D,
        TARGET_DEPTH_FORMAT,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
    )?;
    let (target_normal_image, target_normal_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        IMPOSTOR_NORMAL_FORMAT,
        atlas_extent,
        1,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let target_normal_view = core.create_image_view(
        target_normal_image,
        vk::ImageViewType::TYPE_2D,
        IMPOSTOR_NORMAL_FORMAT,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
    )?;
    let (target_hw_depth_image, target_hw_depth_memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        DEPTH_FORMAT,
        atlas_extent,
        1,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let target_hw_depth_view = core.create_image_view(
        target_hw_depth_image,
        vk::ImageViewType::TYPE_2D,
        DEPTH_FORMAT,
        vk::ImageAspectFlags::DEPTH,
        0,
        1,
    )?;

    // Source geometry for the impostor passes (destroyed after rasterization).
    let (impostor_vb, impostor_vb_memory) = core.upload_buffer(
        bytemuck::cast_slice(impostor_mesh),
        vk::BufferUsageFlags::VERTEX_BUFFER,
    )?;

    // Descriptor set layouts.
    let impostor_set_layout = create_set_layout(
        &core.device,
        &[binding(
            0,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            vk::ShaderStageFlags::FRAGMENT,
        )],
    )?;
    let impostor_pc = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::VERTEX,
        offset: 0,
        size: size_of::<ViewPush>() as u32,
    }];
    let impostor_layouts = [impostor_set_layout];
    let impostor_pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&impostor_layouts)
        .push_constant_ranges(&impostor_pc);
    let impostor_pipeline_layout = vk_try!(
        core.device.create_pipeline_layout(&impostor_pl_info, None),
        "create impostor pipeline layout"
    );

    let compress_set_layout = create_set_layout(
        &core.device,
        &[
            binding(
                0,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::COMPUTE,
            ),
            binding(
                1,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::COMPUTE,
            ),
            binding(
                2,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::COMPUTE,
            ),
            binding(
                3,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::COMPUTE,
            ),
            binding(
                4,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                vk::ShaderStageFlags::COMPUTE,
            ),
            binding(
                5,
                vk::DescriptorType::STORAGE_BUFFER,
                vk::ShaderStageFlags::COMPUTE,
            ),
        ],
    )?;
    let compress_pc = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: size_of::<CompressPush>() as u32,
    }];
    let compress_layouts = [compress_set_layout];
    let compress_pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&compress_layouts)
        .push_constant_ranges(&compress_pc);
    let compress_pipeline_layout = vk_try!(
        core.device.create_pipeline_layout(&compress_pl_info, None),
        "create compress pipeline layout"
    );

    // Impostor raster pipeline: two color targets (RGBA8 colour, R32F depth)
    // and an ordinary D32 hardware depth buffer.
    let imp_bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: size_of::<ImpostorVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let imp_attributes = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 12,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32_SFLOAT,
            offset: 20,
        },
        vk::VertexInputAttributeDescription {
            location: 3,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 24,
        },
    ];
    let target_formats = [
        TARGET_COLOR_FORMAT,
        TARGET_DEPTH_FORMAT,
        IMPOSTOR_NORMAL_FORMAT,
    ];
    let impostor_pipeline = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/impostor_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/impostor_frag.spv")),
            vertex_bindings: &imp_bindings,
            vertex_attributes: &imp_attributes,
            color_formats: &target_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::BACK,
            layout: impostor_pipeline_layout,
        },
    )?;
    let compress_pipeline = create_compute_pipeline(
        &core.device,
        include_bytes!(concat!(env!("OUT_DIR"), "/compress_comp.spv")),
        compress_pipeline_layout,
    )?;

    // Descriptor sets for the two impostor passes.
    let impostor_set = allocate_sets(&core.device, pool, impostor_set_layout, 1)?[0];
    write_sampler_descriptor(
        &core.device,
        impostor_set,
        0,
        atlas_view,
        core.sampler,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let compress_set = allocate_sets(&core.device, pool, compress_set_layout, 1)?[0];
    write_sampler_descriptor(
        &core.device,
        compress_set,
        0,
        target_color_view,
        core.sampler,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    write_sampler_descriptor(
        &core.device,
        compress_set,
        1,
        target_depth_view,
        core.sampler,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    write_buffer_descriptor(
        &core.device,
        compress_set,
        2,
        vk::DescriptorType::STORAGE_BUFFER,
        bc1_buffer,
        0,
        vk::WHOLE_SIZE,
    );
    write_buffer_descriptor(
        &core.device,
        compress_set,
        3,
        vk::DescriptorType::STORAGE_BUFFER,
        bc4_buffer,
        0,
        vk::WHOLE_SIZE,
    );
    write_sampler_descriptor(
        &core.device,
        compress_set,
        4,
        target_normal_view,
        core.sampler,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    write_buffer_descriptor(
        &core.device,
        compress_set,
        5,
        vk::DescriptorType::STORAGE_BUFFER,
        normal_buffer,
        0,
        vk::WHOLE_SIZE,
    );

    let layer_bytes = WORDS_PER_BC_LAYER as u64 * 4;
    let nonempty_layers: Vec<u32> = ranges
        .iter()
        .enumerate()
        .filter(|(_, range)| range.count > 0)
        .map(|(index, _)| index as u32)
        .collect();
    let nonempty_cubes = nonempty_layers.len();
    let total_view_draws = nonempty_cubes
        * (VIEW_COUNT + CLASSIC_VIEW_COUNT + TAMMES_VIEW_COUNT + TAMMES32_VIEW_COUNT);

    core.one_time(|device, cb| {
        // Start with every layer at the transparent default. Non-empty cubes
        // will overwrite their layer incrementally during rendering.
        for image in [bc1_image, bc4_image, normal_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
        }
        device.cmd_fill_buffer(cb, bc1_buffer, 0, words_bytes, 0xFFFF_FFFF);
        device.cmd_fill_buffer(cb, bc4_buffer, 0, words_bytes, 0);
        device.cmd_fill_buffer(cb, normal_buffer, 0, words_bytes, 0);
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        for layer in 0..layer_count {
            let region = vk::BufferImageCopy {
                buffer_offset: layer as u64 * layer_bytes,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: layer,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: atlas_extent,
            };
            device.cmd_copy_buffer_to_image(
                cb,
                bc1_buffer,
                bc1_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            device.cmd_copy_buffer_to_image(
                cb,
                bc4_buffer,
                bc4_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            device.cmd_copy_buffer_to_image(
                cb,
                normal_buffer,
                normal_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        for image in [bc1_image, bc4_image, normal_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }
        for image in [target_color_image, target_depth_image, target_normal_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
        }
        barrier_image(
            device,
            cb,
            target_hw_depth_image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );
    })?;

    println!(
        "impostors: {} cubes x ({} + {} + {} + {} views) queued for incremental rasterization ({:.1} MiB per format)",
        nonempty_cubes,
        VIEW_COUNT,
        CLASSIC_VIEW_COUNT,
        TAMMES_VIEW_COUNT,
        TAMMES32_VIEW_COUNT,
        (CUBE_COUNT as f64 * (ATLAS_W * ATLAS_H) as f64 / 2.0) / (1024.0 * 1024.0)
    );

    Ok(ImpostorResources {
        bc1_image,
        bc1_memory,
        bc1_view,
        bc4_image,
        bc4_memory,
        bc4_view,
        normal_image,
        normal_memory,
        normal_view,
        bc1_buffer,
        bc1_buffer_memory,
        bc4_buffer,
        bc4_buffer_memory,
        normal_buffer,
        normal_buffer_memory,
        target_color_image,
        target_color_memory,
        target_color_view,
        target_depth_image,
        target_depth_memory,
        target_depth_view,
        target_normal_image,
        target_normal_memory,
        target_normal_view,
        target_hw_depth_image,
        target_hw_depth_memory,
        target_hw_depth_view,
        impostor_pipeline,
        compress_pipeline,
        impostor_set_layout,
        compress_set_layout,
        impostor_pipeline_layout,
        compress_pipeline_layout,
        impostor_set,
        compress_set,
        impostor_vb,
        impostor_vb_memory,
        ranges: ranges.to_vec(),
        next_cube: 0,
        completed_cubes: 0,
        done: false,
        nonempty_cubes,
        total_view_draws,
        nonempty_layers,
    })
}

unsafe fn record_impostor_batch(
    device: &Device,
    cb: vk::CommandBuffer,
    impostor: &mut ImpostorResources,
    views34: &[views::ViewBasis; VIEW_COUNT],
    views26: &[views::ViewBasis; VIEW_COUNT],
    views16: &[views::ViewBasis; VIEW_COUNT],
    views32: &[views::ViewBasis; VIEW_COUNT],
) {
    const MAX_CUBES_PER_BATCH: usize = 32;
    if impostor.done {
        return;
    }
    let target_color_image = impostor.target_color_image;
    let target_color_view = impostor.target_color_view;
    let target_depth_image = impostor.target_depth_image;
    let target_depth_view = impostor.target_depth_view;
    let target_normal_image = impostor.target_normal_image;
    let target_normal_view = impostor.target_normal_view;
    let target_hw_depth_image = impostor.target_hw_depth_image;
    let target_hw_depth_view = impostor.target_hw_depth_view;
    let impostor_pipeline = impostor.impostor_pipeline;
    let impostor_set = impostor.impostor_set;
    let impostor_pipeline_layout = impostor.impostor_pipeline_layout;
    let impostor_vb = impostor.impostor_vb;
    let compress_pipeline = impostor.compress_pipeline;
    let compress_set = impostor.compress_set;
    let compress_pipeline_layout = impostor.compress_pipeline_layout;
    let bc1_buffer = impostor.bc1_buffer;
    let bc4_buffer = impostor.bc4_buffer;
    let normal_buffer = impostor.normal_buffer;
    let bc1_image = impostor.bc1_image;
    let bc4_image = impostor.bc4_image;
    let normal_image = impostor.normal_image;
    let atlas_extent = vk::Extent3D {
        width: ATLAS_W,
        height: ATLAS_H,
        depth: 1,
    };
    let layer_bytes = WORDS_PER_BC_LAYER as u64 * 4;
    let clear_color = vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        },
    };
    let clear_depth = vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth: 1.0,
            stencil: 0,
        },
    };
    let render_area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: ATLAS_W,
            height: ATLAS_H,
        },
    };
    let vertex_buffers = [impostor_vb];
    let vertex_offsets = [0u64];
    let mut processed_layers: Vec<u32> = Vec::with_capacity(MAX_CUBES_PER_BATCH);

    while impostor.next_cube < impostor.ranges.len() && processed_layers.len() < MAX_CUBES_PER_BATCH
    {
        let cube_idx = impostor.next_cube;
        let range = impostor.ranges[cube_idx];
        impostor.next_cube += 1;
        if range.count == 0 {
            continue;
        }
        processed_layers.push(cube_idx as u32);

        let color_attachments = [
            vk::RenderingAttachmentInfo::default()
                .image_view(target_color_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_color),
            vk::RenderingAttachmentInfo::default()
                .image_view(target_depth_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_color),
            vk::RenderingAttachmentInfo::default()
                .image_view(target_normal_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_color),
        ];
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(target_hw_depth_view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(clear_depth);
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&color_attachments)
            .depth_attachment(&depth_attachment);

        device.cmd_begin_rendering(cb, &rendering_info);
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, impostor_pipeline);
        device.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::GRAPHICS,
            impostor_pipeline_layout,
            0,
            &[impostor_set],
            &[],
        );
        device.cmd_bind_vertex_buffers(cb, 0, &vertex_buffers, &vertex_offsets);

        for (mode, view_set, view_count) in [
            (0usize, &views34, VIEW_COUNT),
            (1usize, &views26, CLASSIC_VIEW_COUNT),
            (2usize, &views16, TAMMES_VIEW_COUNT),
            (3usize, &views32, TAMMES32_VIEW_COUNT),
        ] {
            for (view_idx, basis) in view_set.iter().take(view_count).enumerate() {
                let col = (view_idx % VIEW_COLS) as u32 + (mode * VIEW_COLS) as u32;
                let row = (view_idx / VIEW_COLS) as u32;
                let viewport = vk::Viewport {
                    x: (col * VIEW_RES) as f32,
                    y: (row * VIEW_RES) as f32,
                    width: VIEW_RES as f32,
                    height: VIEW_RES as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                let scissor = vk::Rect2D {
                    offset: vk::Offset2D {
                        x: (col * VIEW_RES) as i32,
                        y: (row * VIEW_RES) as i32,
                    },
                    extent: vk::Extent2D {
                        width: VIEW_RES,
                        height: VIEW_RES,
                    },
                };
                device.cmd_set_viewport(cb, 0, &[viewport]);
                device.cmd_set_scissor(cb, 0, &[scissor]);
                let push = ViewPush {
                    u: [basis.u.x, basis.u.y, basis.u.z, 0.0],
                    v: [basis.v.x, basis.v.y, basis.v.z, 0.0],
                    n: [basis.n.x, basis.n.y, basis.n.z, 0.0],
                };
                device.cmd_push_constants(
                    cb,
                    impostor_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_draw(cb, range.count, 1, range.start, 0);
            }
        }
        device.cmd_end_rendering(cb);

        // Colour + depth-out + normal targets: render -> compute read.
        for image in [target_color_image, target_depth_image, target_normal_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }
        // Hardware depth is cleared again by the next cube's render pass.
        barrier_image(
            device,
            cb,
            target_hw_depth_image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );

        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, compress_pipeline);
        device.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            compress_pipeline_layout,
            0,
            &[compress_set],
            &[],
        );
        let push = CompressPush {
            layer: cube_idx as u32,
            block_texels: 16,
            palette_max: 8,
            palette_small: 6,
        };
        device.cmd_push_constants(
            cb,
            compress_pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(&push),
        );
        let compress_groups_x = (ATLAS_W / 4).div_ceil(8);
        let compress_groups_y = (ATLAS_H / 4).div_ceil(8);
        device.cmd_dispatch(cb, compress_groups_x, compress_groups_y, 1);

        for image in [target_color_image, target_depth_image, target_normal_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
        }
    }

    if !processed_layers.is_empty() {
        // Compressed blocks are ready for the transfer to the texture arrays.
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
        );
        for image in [bc1_image, bc4_image, normal_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::ALL_COMMANDS,
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
        }
        for &layer in &processed_layers {
            let region = vk::BufferImageCopy {
                buffer_offset: layer as u64 * layer_bytes,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: layer,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: atlas_extent,
            };
            device.cmd_copy_buffer_to_image(
                cb,
                bc1_buffer,
                bc1_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            device.cmd_copy_buffer_to_image(
                cb,
                bc4_buffer,
                bc4_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            device.cmd_copy_buffer_to_image(
                cb,
                normal_buffer,
                normal_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        for image in [bc1_image, bc4_image, normal_image] {
            barrier_image(
                device,
                cb,
                image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_READ,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
        );
    }

    impostor.completed_cubes += processed_layers.len();
    if impostor.next_cube >= impostor.ranges.len() {
        impostor.done = true;
        println!(
            "impostors: all {} metacubes rasterized incrementally",
            impostor.nonempty_cubes
        );
    }
}

// ---- GI probe resources ----------------------------------------------------

#[derive(Clone, Copy)]
struct GiImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

#[derive(Clone, Copy)]
struct SurfelTable {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

struct SurfelField {
    records_buffers: [vk::Buffer; 2],
    records_memories: [vk::DeviceMemory; 2],
    grid_buffers: [vk::Buffer; 2],
    grid_memories: [vk::DeviceMemory; 2],
}

struct GiResources {
    images: [[GiImage; 8]; 2],
    /// Per-probe luminance SH, cached with the RGB SH update so PATH does not
    /// re-evaluate it for every path sample. Alpha of the last image is the
    /// filled flag.
    lum: [[GiImage; 3]; 2],
    moments: [GiImage; 2],
    normals: [GiImage; 2],
    surfel_table: Option<SurfelTable>,
    surfel_field: Option<SurfelField>,
    pipeline_layout: vk::PipelineLayout,
    copy_pipeline: vk::Pipeline,
    update_pipeline: vk::Pipeline,
    update_pipeline_ray: Option<vk::Pipeline>,
    surfel_pipeline: Option<vk::Pipeline>,
    surfel_discovery_pipeline: Option<vk::Pipeline>,
    surfel_radiance_pipeline: Option<vk::Pipeline>,
    surfel_bvh_pipeline: Option<vk::Pipeline>,
    progress_command_buffer: vk::CommandBuffer,
    progress_command_pool: vk::CommandPool,
    progress_fence: vk::Fence,
    render_done_semaphore: vk::Semaphore,
    gi_done_semaphore: vk::Semaphore,
    progress_in_flight: bool,
    progress_sweep_end: bool,
    progress_next_slice: i32,
    progress_next_frame: u32,
    progress_next_front: usize,
    result_ready: bool,
    gi_ubo_buffer: vk::Buffer,
    gi_ubo_memory: vk::DeviceMemory,
    gi_ubo_ptr: *mut SceneUbo,
    pending_ubo: SceneUbo,
    /// Indexed [frame slot][history set currently used as readable input].
    compute_sets: [[vk::DescriptorSet; 2]; MAX_FRAMES_IN_FLIGHT],
}

const GI_EMPTY: GiImage = GiImage {
    image: vk::Image::null(),
    memory: vk::DeviceMemory::null(),
    view: vk::ImageView::null(),
};

unsafe fn create_gi_resources(
    core: &VkCore,
    pool: vk::DescriptorPool,
    compute_set_layout: vk::DescriptorSetLayout,
    scene: &SceneResources,
    impostor: &ImpostorResources,
) -> Result<GiResources, String> {
    let mut images = [[GI_EMPTY; 8]; 2];
    let mut lum = [[GI_EMPTY; 3]; 2];
    let extent = vk::Extent3D {
        width: GI_WX as u32,
        height: GI_WY as u32,
        depth: GI_STORAGE_WZ as u32,
    };
    for set in 0..2 {
        for i in 0..8 {
            let (image, memory) = core.create_image(
                vk::ImageType::TYPE_3D,
                GI_FORMAT,
                extent,
                1,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageTiling::OPTIMAL,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let view = core.create_image_view(
                image,
                vk::ImageViewType::TYPE_3D,
                GI_FORMAT,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
            )?;
            images[set][i] = GiImage {
                image,
                memory,
                view,
            };
        }
        for i in 0..3 {
            let (image, memory) = core.create_image(
                vk::ImageType::TYPE_3D,
                GI_FORMAT,
                extent,
                1,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageTiling::OPTIMAL,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let view = core.create_image_view(
                image,
                vk::ImageViewType::TYPE_3D,
                GI_FORMAT,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
            )?;
            lum[set][i] = GiImage {
                image,
                memory,
                view,
            };
        }
    }
    let moment_extent = vk::Extent3D {
        width: (GI_WX * GI_VIS_W) as u32,
        height: (GI_WY * GI_VIS_H) as u32,
        depth: GI_STORAGE_WZ as u32,
    };
    let mut moments = [GI_EMPTY; 2];
    for set in 0..2 {
        let (image, memory) = core.create_image(
            vk::ImageType::TYPE_3D,
            vk::Format::R16G16_SFLOAT,
            moment_extent,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageTiling::OPTIMAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let view = core.create_image_view(
            image,
            vk::ImageViewType::TYPE_3D,
            vk::Format::R16G16_SFLOAT,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
        )?;
        moments[set] = GiImage {
            image,
            memory,
            view,
        };
    }
    let mut normals = [GI_EMPTY; 2];
    for set in 0..2 {
        let (image, memory) = core.create_image(
            vk::ImageType::TYPE_3D,
            vk::Format::R16G16B16A16_SFLOAT,
            moment_extent,
            1,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST,
            vk::ImageTiling::OPTIMAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let view = core.create_image_view(
            image,
            vk::ImageViewType::TYPE_3D,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageAspectFlags::COLOR,
            0,
            1,
        )?;
        normals[set] = GiImage {
            image,
            memory,
            view,
        };
    }
    let surfel_field = if core.ray_query_supported {
        let mut records_buffers = [vk::Buffer::null(); 2];
        let mut records_memories = [vk::DeviceMemory::null(); 2];
        let mut grid_buffers = [vk::Buffer::null(); 2];
        let mut grid_memories = [vk::DeviceMemory::null(); 2];
        let surfel_usage =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        for side in 0..2 { // side is the ping-pong buffer index (0 or 1)
            let (buffer, memory) = core.create_buffer(
                SURFEL_RADIANCE_BYTES,
                surfel_usage,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            records_buffers[side] = buffer;
            records_memories[side] = memory;
            let (buffer, memory) = core.create_buffer(
                SURFEL_GRID_BYTES,
                surfel_usage,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            grid_buffers[side] = buffer;
            grid_memories[side] = memory;
        }
        core.one_time(|device, cb| {
            for buffer in records_buffers {
                device.cmd_fill_buffer(cb, buffer, 0, SURFEL_RADIANCE_BYTES, 0);
            }
            for buffer in grid_buffers {
                device.cmd_fill_buffer(cb, buffer, 0, SURFEL_GRID_BYTES, 0);
            }
            barrier_memory(
                device,
                cb,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        })?;
        Some(SurfelField {
            records_buffers,
            records_memories,
            grid_buffers,
            grid_memories,
        })
    } else {
        None
    };
    // Clear all probes (including the history counts in alpha) to zero.
    core.one_time(|device, cb| {
        let clear = vk::ClearColorValue {
            float32: [0.0, 0.0, 0.0, 0.0],
        };
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        for set in 0..2 {
            for img in &images[set] {
                barrier_image(
                    device,
                    cb,
                    img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
            for img in &lum[set] {
                barrier_image(
                    device,
                    cb,
                    img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                );
            }
        }
        for img in moments.iter().chain(normals.iter()) {
            barrier_image(
                device,
                cb,
                img.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            );
        }
        for set in 0..2 {
            for img in &images[set] {
                device.cmd_clear_color_image(
                    cb,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
            for img in &lum[set] {
                device.cmd_clear_color_image(
                    cb,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    &[range],
                );
            }
        }
        for img in moments.iter().chain(normals.iter()) {
            device.cmd_clear_color_image(
                cb,
                img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear,
                &[range],
            );
        }
        for set in 0..2 {
            for img in &images[set] {
                barrier_image(
                    device,
                    cb,
                    img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            }
            for img in &lum[set] {
                barrier_image(
                    device,
                    cb,
                    img.image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            }
        }
        for img in moments.iter().chain(normals.iter()) {
            barrier_image(
                device,
                cb,
                img.image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        }
        barrier_memory(
            device,
            cb,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    })?;

    let pc_range = [vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: size_of::<GiPush>() as u32,
    }];
    let compute_layouts = [compute_set_layout];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&compute_layouts)
        .push_constant_ranges(&pc_range);
    let pipeline_layout = vk_try!(
        core.device.create_pipeline_layout(&pl_info, None),
        "create GI pipeline layout"
    );
    let copy_pipeline = create_compute_pipeline(
        &core.device,
        include_bytes!(concat!(env!("OUT_DIR"), "/gi_copy_comp.spv")),
        pipeline_layout,
    )?;
    let update_pipeline = create_compute_pipeline(
        &core.device,
        include_bytes!(concat!(env!("OUT_DIR"), "/gi_update_comp.spv")),
        pipeline_layout,
    )?;
    let update_pipeline_ray = if core.ray_query_supported {
        Some(create_compute_pipeline(
            &core.device,
            include_bytes!(concat!(env!("OUT_DIR"), "/gi_update_comp_ray.spv")),
            pipeline_layout,
        )?)
    } else {
        None
    };
    let surfel_pipeline = if core.ray_query_supported {
        Some(create_compute_pipeline(
            &core.device,
            include_bytes!(concat!(env!("OUT_DIR"), "/gi_surfel_comp_ray.spv")),
            pipeline_layout,
        )?)
    } else {
        None
    };
    let surfel_discovery_pipeline = if core.ray_query_supported {
        Some(create_compute_pipeline(
            &core.device,
            include_bytes!(concat!(env!("OUT_DIR"), "/surfel_discover_comp_ray.spv")),
            pipeline_layout,
        )?)
    } else {
        None
    };
    let surfel_radiance_pipeline = if core.ray_query_supported {
        Some(create_compute_pipeline(
            &core.device,
            include_bytes!(concat!(env!("OUT_DIR"), "/surfel_radiance_comp_ray.spv")),
            pipeline_layout,
        )?)
    } else {
        None
    };
    let surfel_bvh_pipeline = if core.ray_query_supported {
        Some(create_compute_pipeline(
            &core.device,
            include_bytes!(concat!(env!("OUT_DIR"), "/surfel_bvh_comp.spv")),
            pipeline_layout,
        )?)
    } else {
        None
    };
    let gi_ubo_size = size_of::<SceneUbo>() as u64;
    let (gi_ubo_buffer, gi_ubo_memory) = core.create_buffer(
        gi_ubo_size,
        vk::BufferUsageFlags::UNIFORM_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let gi_ubo_ptr = vk_try!(
        core.device
            .map_memory(gi_ubo_memory, 0, gi_ubo_size, vk::MemoryMapFlags::empty()),
        "map GI progress UBO"
    ) as *mut SceneUbo;
    std::ptr::write(gi_ubo_ptr, SceneUbo::zeroed());
    let progress_command_pool = vk_try!(
        core.device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(core.gi_queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None
        ),
        "create GI compute-family command pool"
    );
    let progress_command_buffer = vk_try!(
        core.device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(progress_command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1)
        ),
        "allocate GI progress command buffer"
    )[0];
    let progress_fence = vk_try!(
        core.device.create_fence(&vk::FenceCreateInfo::default(), None),
        "create GI progress fence"
    );
    let render_done_semaphore = vk_try!(
        core.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None),
        "create GI render-done semaphore"
    );
    let gi_done_semaphore = vk_try!(
        core.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None),
        "create GI-done semaphore"
    );
    let mut compute_sets = [[vk::DescriptorSet::null(); 2]; MAX_FRAMES_IN_FLIGHT];
    for frame in 0..MAX_FRAMES_IN_FLIGHT {
        for front in 0..2 {
            let set = allocate_sets(&core.device, pool, compute_set_layout, 1)?[0];
            write_sampler_descriptor(
                &core.device,
                set,
                0,
                impostor.bc1_view,
                core.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                &core.device,
                set,
                1,
                impostor.bc4_view,
                core.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            for i in 0..4 {
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    2 + i as u32,
                    images[front][i].view,
                    vk::ImageLayout::GENERAL,
                );
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    6 + i as u32,
                    images[1 - front][i].view,
                    vk::ImageLayout::GENERAL,
                );
            }
            let read_bindings = [19u32, 20, 23, 24];
            let write_bindings = [21u32, 22, 25, 26];
            for i in 4..8 {
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    read_bindings[i - 4],
                    images[front][i].view,
                    vk::ImageLayout::GENERAL,
                );
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    write_bindings[i - 4],
                    images[1 - front][i].view,
                    vk::ImageLayout::GENERAL,
                );
            }
            for i in 0..3 {
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    34 + i as u32,
                    lum[front][i].view,
                    vk::ImageLayout::GENERAL,
                );
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    37 + i as u32,
                    lum[1 - front][i].view,
                    vk::ImageLayout::GENERAL,
                );
            }
            write_storage_image_descriptor(
                &core.device,
                set,
                15,
                moments[front].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                16,
                moments[1 - front].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                32,
                normals[front].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                33,
                normals[1 - front].view,
                vk::ImageLayout::GENERAL,
            );
            write_buffer_descriptor(
                &core.device,
                set,
                10,
                vk::DescriptorType::STORAGE_BUFFER,
                scene.voxel_buffer,
                0,
                vk::WHOLE_SIZE,
            );
            let (records_front, records_back, grid_front, grid_back) =
                match &surfel_field {
                    Some(field) => (
                        field.records_buffers[front],
                        field.records_buffers[1 - front],
                        field.grid_buffers[front],
                        field.grid_buffers[1 - front],
                    ),
                    None => (
                        scene.chunk_buffer,
                        scene.chunk_buffer,
                        scene.chunk_buffer,
                        scene.chunk_buffer,
                    ),
                };
            for (binding, buffer) in [
                (42, records_front),
                (43, records_back),
                (44, grid_front),
                (45, grid_back),
            ] {
                write_buffer_descriptor(
                    &core.device,
                    set,
                    binding,
                    vk::DescriptorType::STORAGE_BUFFER,
                    buffer,
                    0,
                    vk::WHOLE_SIZE,
                );
            }
            write_buffer_descriptor(
                &core.device,
                set,
                18,
                vk::DescriptorType::STORAGE_BUFFER,
                scene.chunk_buffer,
                0,
                vk::WHOLE_SIZE,
            );
            // A valid placeholder keeps the optional surfel binding present
            // without allocating the table outside surfel mode. The shader's
            // runtime mode check prevents every access in those modes.
            write_buffer_descriptor(
                &core.device,
                set,
                31,
                vk::DescriptorType::STORAGE_BUFFER,
                scene.chunk_buffer,
                0,
                vk::WHOLE_SIZE,
            );
            write_buffer_descriptor(
                &core.device,
                set,
                11,
                vk::DescriptorType::UNIFORM_BUFFER,
                gi_ubo_buffer,
                0,
                gi_ubo_size,
            );
            write_sampler_descriptor(
                &core.device,
                set,
                12,
                scene.atlas_view,
                core.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            if let Some(ray) = &scene.ray_scene {
                write_buffer_descriptor(
                    &core.device,
                    set,
                    14,
                    vk::DescriptorType::STORAGE_BUFFER,
                    scene.world_vb,
                    0,
                    vk::WHOLE_SIZE,
                );
                write_acceleration_descriptor(&core.device, set, 13, ray.acceleration_structure);
            }
            compute_sets[frame][front] = set;
        }
    }

    Ok(GiResources {
        images,
        lum,
        moments,
        normals,
        surfel_table: None,
        surfel_field,
        pipeline_layout,
        copy_pipeline,
        update_pipeline,
        update_pipeline_ray,
            surfel_pipeline,
            surfel_discovery_pipeline,
            surfel_radiance_pipeline,
            surfel_bvh_pipeline,
            progress_command_buffer,
        progress_command_pool,
        progress_fence,
        render_done_semaphore,
        gi_done_semaphore,
        progress_in_flight: false,
        progress_sweep_end: false,
        progress_next_slice: 0,
        progress_next_frame: 0,
        progress_next_front: 0,
        result_ready: false,
        gi_ubo_buffer,
        gi_ubo_memory,
        gi_ubo_ptr,
        pending_ubo: SceneUbo::zeroed(),
        compute_sets,
    })
}

unsafe fn cmd_clear_gi_set(device: &Device, cb: vk::CommandBuffer, images: &[GiImage]) {
    let clear = vk::ClearColorValue {
        float32: [0.0, 0.0, 0.0, 0.0],
    };
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    for img in images {
        barrier_image(
            device,
            cb,
            img.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::GENERAL,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        );
    }
    for img in images {
        device.cmd_clear_color_image(
            cb,
            img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &clear,
            &[range],
        );
    }
    for img in images {
        barrier_image(
            device,
            cb,
            img.image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    }
}

// ---- Final graphics pipelines ---------------------------------------------

struct GraphicsResources {
    pipeline_layout: vk::PipelineLayout,
    sky_pipeline: vk::Pipeline,
    world_opaque_ix: vk::Pipeline,
    world_water_ix: vk::Pipeline,
    world_opaque_ix_fast: vk::Pipeline,
    world_water_ix_fast: vk::Pipeline,
    world_pipeline_ray: Option<vk::Pipeline>,
    world_water_ray: Option<vk::Pipeline>,
    /// Quarter-resolution brute-force path-traced indirect lighting.
    world_path_pipeline_ray: Option<vk::Pipeline>,
    /// Quarter-resolution reflected-hit path lighting for water fragments.
    world_path_reflection_pipeline_ray: Option<vk::Pipeline>,
    /// Input variants for the single-frame a-trous PATH spatial denoiser.
    path_denoise_raw_pipeline: Option<vk::Pipeline>,
    path_denoise_a_pipeline: Option<vk::Pipeline>,
    path_denoise_b_pipeline: Option<vk::Pipeline>,
    /// Input variants for the same a-trous filter on the reflection buffer.
    path_denoise_reflection_raw_pipeline: Option<vk::Pipeline>,
    path_denoise_reflection_a_pipeline: Option<vk::Pipeline>,
    path_denoise_reflection_b_pipeline: Option<vk::Pipeline>,
    /// Quarter-resolution, locally path-traced water-fog in-scatter.
    path_fog_pipeline: Option<vk::Pipeline>,
    /// Rasterized impostor billboards (debug view).
    billboard_pipeline: vk::Pipeline,
    billboard_pipeline_unlit: vk::Pipeline,
    billboard_pipeline_ray: Option<vk::Pipeline>,
    /// Fullscreen non-aligned impostor trace (debug view, water-style rays).
    impostor_trace_pipeline: vk::Pipeline,
    impostor_trace_pipeline_ray: Option<vk::Pipeline>,
    /// Top-left bitmap-font camera/state readout.
    hud_pipeline: vk::Pipeline,
    /// Unlit, depth-tested wireframe spheres at DDGI probe centers.
    probe_pipeline: vk::Pipeline,
    /// Lines from probe centers to the surfels whose links they recorded.
    surfel_link_pipeline: vk::Pipeline,
    /// Small normal/tangent crosses at published path-traced radiance surfels.
    surfel_debug_pipeline: vk::Pipeline,
    /// Depth-only world pass for the cascaded shadow map.
    shadow_pipeline: vk::Pipeline,
    /// Linear HDR scene -> tonemapped/gamma-encoded presentation target.
    tonemap_pipeline_ix: vk::Pipeline,
    tonemap_pipeline_ray: Option<vk::Pipeline>,
    tonemap_pipeline_path: Option<vk::Pipeline>,
    /// Indexed [frame slot][GI history set to read].
    sets: [[vk::DescriptorSet; 2]; MAX_FRAMES_IN_FLIGHT],
}

unsafe fn create_graphics_resources(
    core: &VkCore,
    pool: vk::DescriptorPool,
    gfx_set_layout: vk::DescriptorSetLayout,
    swapchain_format: vk::Format,
    scene: &SceneResources,
    impostor: &ImpostorResources,
    gi: &GiResources,
    shadow: &ShadowResources,
) -> Result<GraphicsResources, String> {
    let gfx_layouts = [gfx_set_layout];
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(64);
    let push_ranges = [push_range];
    let pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&gfx_layouts)
        .push_constant_ranges(&push_ranges);
    let pipeline_layout = vk_try!(
        core.device.create_pipeline_layout(&pl_info, None),
        "create graphics pipeline layout"
    );

    let color_formats = [swapchain_format];
    let water_color_formats = [HDR_SCENE_FORMAT, vk::Format::R32_SFLOAT];
    let tonemap_pipeline_ix = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/tonemap_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/tonemap_ix.spv")),
            vertex_bindings: &[],
            vertex_attributes: &[],
            color_formats: &color_formats,
            depth_format: vk::Format::UNDEFINED,
            depth_test: false,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
    )?;
    let tonemap_pipeline_ray = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/tonemap_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/tonemap_ray.spv")),
                vertex_bindings: &[],
                vertex_attributes: &[],
                color_formats: &color_formats,
                depth_format: vk::Format::UNDEFINED,
                depth_test: false,
                blend: false,
                cull_mode: vk::CullModeFlags::NONE,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };
    let tonemap_pipeline_path = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/tonemap_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/tonemap_path.spv")),
                vertex_bindings: &[],
                vertex_attributes: &[],
                color_formats: &color_formats,
                depth_format: vk::Format::UNDEFINED,
                depth_test: false,
                blend: false,
                cull_mode: vk::CullModeFlags::NONE,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };
    let sky_pipeline = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/sky_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/sky_frag.spv")),
            vertex_bindings: &[],
            vertex_attributes: &[],
            color_formats: &color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: false,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
    )?;

    let world_bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: size_of::<WorldVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let world_attributes = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 12,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 24,
        },
        vk::VertexInputAttributeDescription {
            location: 3,
            binding: 0,
            format: vk::Format::R32_SFLOAT,
            offset: 32,
        },
    ];
    let world_pipeline_ray = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/world_frag_opaque_ray.spv")),
                vertex_bindings: &world_bindings,
                vertex_attributes: &world_attributes,
                color_formats: &color_formats,
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                blend: true,
                cull_mode: vk::CullModeFlags::BACK,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };
    let world_path_pipeline_ray = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/world_path_ray.spv")),
                vertex_bindings: &world_bindings,
                vertex_attributes: &world_attributes,
                color_formats: &[HDR_SCENE_FORMAT, HDR_SCENE_FORMAT],
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                blend: false,
                cull_mode: vk::CullModeFlags::BACK,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };
    let world_path_reflection_pipeline_ray = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
                frag: include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/world_path_reflection_ray.spv"
                )),
                vertex_bindings: &world_bindings,
                vertex_attributes: &world_attributes,
                color_formats: &[
                    HDR_SCENE_FORMAT,
                    HDR_SCENE_FORMAT,
                    HDR_SCENE_FORMAT,
                ],
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                blend: false,
                // Water is viewed from below when the camera is underwater;
                // the water-only reflection pass must keep those backfaces.
                cull_mode: vk::CullModeFlags::NONE,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };
    let make_path_denoise_pipeline =
        |frag: &'static [u8]| -> Result<Option<vk::Pipeline>, String> {
            if !core.ray_query_supported {
                return Ok(None);
            }
            Ok(Some(create_graphics_pipeline(
                &core.device,
                &GraphicsPipelineDesc {
                    vert: include_bytes!(concat!(env!("OUT_DIR"), "/sky_vert.spv")),
                    frag,
                    vertex_bindings: &[],
                    vertex_attributes: &[],
                    color_formats: &[HDR_SCENE_FORMAT],
                    depth_format: vk::Format::UNDEFINED,
                    depth_test: false,
                    blend: false,
                    cull_mode: vk::CullModeFlags::NONE,
                    layout: pipeline_layout,
                },
            )?))
        };
    let path_denoise_raw_pipeline = make_path_denoise_pipeline(include_bytes!(concat!(
        env!("OUT_DIR"),
        "/path_denoise_raw_frag.spv"
    )))?;
    let path_denoise_a_pipeline = make_path_denoise_pipeline(include_bytes!(concat!(
        env!("OUT_DIR"),
        "/path_denoise_a_frag.spv"
    )))?;
    let path_denoise_b_pipeline = make_path_denoise_pipeline(include_bytes!(concat!(
        env!("OUT_DIR"),
        "/path_denoise_b_frag.spv"
    )))?;
    let path_denoise_reflection_raw_pipeline = make_path_denoise_pipeline(include_bytes!(
        concat!(env!("OUT_DIR"), "/path_denoise_reflection_raw_frag.spv")
    ))?;
    let path_denoise_reflection_a_pipeline = make_path_denoise_pipeline(include_bytes!(
        concat!(env!("OUT_DIR"), "/path_denoise_reflection_a_frag.spv")
    ))?;
    let path_denoise_reflection_b_pipeline = make_path_denoise_pipeline(include_bytes!(
        concat!(env!("OUT_DIR"), "/path_denoise_reflection_b_frag.spv")
    ))?;
    let path_fog_pipeline = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/sky_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/path_fog_ray.spv")),
                vertex_bindings: &[],
                vertex_attributes: &[],
                color_formats: &[HDR_SCENE_FORMAT],
                depth_format: vk::Format::UNDEFINED,
                depth_test: false,
                blend: false,
                cull_mode: vk::CullModeFlags::NONE,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };
    let world_water_ray = if core.ray_query_supported {
        Some(create_graphics_pipeline_depth_write(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/world_frag_water_ray.spv")),
                vertex_bindings: &world_bindings,
                vertex_attributes: &world_attributes,
                color_formats: &water_color_formats,
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                blend: false,
                cull_mode: vk::CullModeFlags::NONE,
                layout: pipeline_layout,
            },
            false,
            vk::PrimitiveTopology::TRIANGLE_LIST,
        )?)
    } else {
        None
    };
    let world_opaque_ix = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/world_frag_opaque_ix.spv")),
            vertex_bindings: &world_bindings,
            vertex_attributes: &world_attributes,
            color_formats: &color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: true,
            cull_mode: vk::CullModeFlags::BACK,
            layout: pipeline_layout,
        },
    )?;
    let world_water_ix = create_graphics_pipeline_depth_write(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/world_frag_water_ix.spv")),
            vertex_bindings: &world_bindings,
            vertex_attributes: &world_attributes,
            color_formats: &water_color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
        false,
        vk::PrimitiveTopology::TRIANGLE_LIST,
    )?;
    let world_opaque_ix_fast = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/world_frag_opaque_ix_fast.spv")),
            vertex_bindings: &world_bindings,
            vertex_attributes: &world_attributes,
            color_formats: &color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: true,
            cull_mode: vk::CullModeFlags::BACK,
            layout: pipeline_layout,
        },
    )?;
    let world_water_ix_fast = create_graphics_pipeline_depth_write(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/world_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/world_frag_water_ix_fast.spv")),
            vertex_bindings: &world_bindings,
            vertex_attributes: &world_attributes,
            color_formats: &water_color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
        false,
        vk::PrimitiveTopology::TRIANGLE_LIST,
    )?;

    let billboard_bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: size_of::<BillboardVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let billboard_attributes = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 12,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32_SFLOAT,
            offset: 20,
        },
    ];
    let billboard_pipeline = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/billboard_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/billboard_frag.spv")),
            vertex_bindings: &billboard_bindings,
            vertex_attributes: &billboard_attributes,
            color_formats: &color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::BACK,
            layout: pipeline_layout,
        },
    )?;
    let billboard_pipeline_unlit = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/billboard_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/billboard_frag_unlit.spv")),
            vertex_bindings: &billboard_bindings,
            vertex_attributes: &billboard_attributes,
            color_formats: &color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::BACK,
            layout: pipeline_layout,
        },
    )?;
    let billboard_pipeline_ray = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/billboard_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/billboard_frag_ray.spv")),
                vertex_bindings: &billboard_bindings,
                vertex_attributes: &billboard_attributes,
                color_formats: &color_formats,
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                blend: false,
                cull_mode: vk::CullModeFlags::BACK,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };

    let impostor_trace_pipeline = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/sky_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/impostor_trace_frag.spv")),
            vertex_bindings: &[],
            vertex_attributes: &[],
            color_formats: &color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: false,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
    )?;
    let impostor_trace_pipeline_ray = if core.ray_query_supported {
        Some(create_graphics_pipeline(
            &core.device,
            &GraphicsPipelineDesc {
                vert: include_bytes!(concat!(env!("OUT_DIR"), "/sky_vert.spv")),
                frag: include_bytes!(concat!(env!("OUT_DIR"), "/impostor_trace_frag_ray.spv")),
                vertex_bindings: &[],
                vertex_attributes: &[],
                color_formats: &color_formats,
                depth_format: DEPTH_FORMAT,
                depth_test: false,
                blend: false,
                cull_mode: vk::CullModeFlags::NONE,
                layout: pipeline_layout,
            },
        )?)
    } else {
        None
    };

    let hud_bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: size_of::<HudVertex>() as u32,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let hud_attributes = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32A32_SFLOAT,
            offset: 8,
        },
    ];
    let hud_pipeline = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/hud_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/hud_frag.spv")),
            vertex_bindings: &hud_bindings,
            vertex_attributes: &hud_attributes,
            color_formats: &color_formats,
            depth_format: vk::Format::UNDEFINED,
            depth_test: false,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
    )?;
    let probe_color_formats = [HDR_SCENE_FORMAT];
    let probe_pipeline = create_graphics_pipeline_depth_write(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/probe_sphere_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/probe_sphere_frag.spv")),
            vertex_bindings: &[],
            vertex_attributes: &[],
            color_formats: &probe_color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
        false,
        vk::PrimitiveTopology::LINE_LIST,
    )?;
    let surfel_link_pipeline = create_graphics_pipeline_depth_write(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/surfel_link_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/surfel_link_frag.spv")),
            vertex_bindings: &[],
            vertex_attributes: &[],
            color_formats: &probe_color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
        false,
        vk::PrimitiveTopology::LINE_LIST,
    )?;
    let surfel_debug_pipeline = create_graphics_pipeline_depth_write(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/surfel_debug_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/surfel_link_frag.spv")),
            vertex_bindings: &[],
            vertex_attributes: &[],
            color_formats: &probe_color_formats,
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
        false,
        vk::PrimitiveTopology::LINE_LIST,
    )?;
    let shadow_pipeline = create_graphics_pipeline(
        &core.device,
        &GraphicsPipelineDesc {
            vert: include_bytes!(concat!(env!("OUT_DIR"), "/shadow_vert.spv")),
            frag: include_bytes!(concat!(env!("OUT_DIR"), "/shadow_frag.spv")),
            vertex_bindings: &world_bindings,
            vertex_attributes: &world_attributes[..1],
            color_formats: &[],
            depth_format: DEPTH_FORMAT,
            depth_test: true,
            blend: false,
            cull_mode: vk::CullModeFlags::NONE,
            layout: pipeline_layout,
        },
    )?;

    let mut sets = [[vk::DescriptorSet::null(); 2]; MAX_FRAMES_IN_FLIGHT];
    for frame in 0..MAX_FRAMES_IN_FLIGHT {
        for front in 0..2 {
            let set = allocate_sets(&core.device, pool, gfx_set_layout, 1)?[0];
            write_buffer_descriptor(
                &core.device,
                set,
                0,
                vk::DescriptorType::UNIFORM_BUFFER,
                scene.scene_buffers[frame],
                0,
                size_of::<SceneUbo>() as u64,
            );
            write_sampler_descriptor(
                &core.device,
                set,
                1,
                scene.atlas_view,
                core.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            for i in 0..4 {
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    2 + i as u32,
                    gi.images[front][i].view,
                    vk::ImageLayout::GENERAL,
                );
            }
            write_storage_image_descriptor(
                &core.device,
                set,
                19,
                gi.images[front][4].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                20,
                gi.images[front][5].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                23,
                gi.images[front][6].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                24,
                gi.images[front][7].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                17,
                gi.moments[front].view,
                vk::ImageLayout::GENERAL,
            );
            write_storage_image_descriptor(
                &core.device,
                set,
                32,
                gi.normals[front].view,
                vk::ImageLayout::GENERAL,
            );
            for i in 0..3 {
                write_storage_image_descriptor(
                    &core.device,
                    set,
                    34 + i as u32,
                    gi.lum[front][i].view,
                    vk::ImageLayout::GENERAL,
                );
            }
            write_sampler_descriptor(
                &core.device,
                set,
                6,
                impostor.bc1_view,
                core.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                &core.device,
                set,
                7,
                impostor.bc4_view,
                core.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_buffer_descriptor(
                &core.device,
                set,
                8,
                vk::DescriptorType::STORAGE_BUFFER,
                scene.voxel_buffer,
                0,
                vk::WHOLE_SIZE,
            );
            write_buffer_descriptor(
                &core.device,
                set,
                18,
                vk::DescriptorType::STORAGE_BUFFER,
                scene.chunk_buffer,
                0,
                vk::WHOLE_SIZE,
            );
            write_buffer_descriptor(
                &core.device,
                set,
                31,
                vk::DescriptorType::STORAGE_BUFFER,
                scene.chunk_buffer,
                0,
                vk::WHOLE_SIZE,
            );
            let (records_front, records_back, grid_front, grid_back) =
                match &gi.surfel_field {
                    Some(field) => (
                        field.records_buffers[front],
                        field.records_buffers[1 - front],
                        field.grid_buffers[front],
                        field.grid_buffers[1 - front],
                    ),
                    None => (
                        scene.chunk_buffer,
                        scene.chunk_buffer,
                        scene.chunk_buffer,
                        scene.chunk_buffer,
                    ),
                };
            for (binding, buffer) in [
                (42, records_front),
                (43, records_back),
                (44, grid_front),
                (45, grid_back),
            ] {
                write_buffer_descriptor(
                    &core.device,
                    set,
                    binding,
                    vk::DescriptorType::STORAGE_BUFFER,
                    buffer,
                    0,
                    vk::WHOLE_SIZE,
                );
            }
            write_sampler_descriptor(
                &core.device,
                set,
                9,
                shadow.frames[frame].array_view,
                shadow.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                &core.device,
                set,
                10,
                impostor.normal_view,
                core.sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            if let Some(ray) = &scene.ray_scene {
                write_buffer_descriptor(
                    &core.device,
                    set,
                    14,
                    vk::DescriptorType::STORAGE_BUFFER,
                    scene.world_vb,
                    0,
                    vk::WHOLE_SIZE,
                );
                write_acceleration_descriptor(&core.device, set, 13, ray.acceleration_structure);
            }
            sets[frame][front] = set;
        }
    }

    Ok(GraphicsResources {
        pipeline_layout,
        sky_pipeline,
        world_opaque_ix,
        world_water_ix,
        world_opaque_ix_fast,
        world_water_ix_fast,
        world_pipeline_ray,
        world_water_ray,
        world_path_pipeline_ray,
        world_path_reflection_pipeline_ray,
        path_denoise_raw_pipeline,
        path_denoise_a_pipeline,
        path_denoise_b_pipeline,
        path_denoise_reflection_raw_pipeline,
        path_denoise_reflection_a_pipeline,
        path_denoise_reflection_b_pipeline,
        path_fog_pipeline,
        billboard_pipeline,
        billboard_pipeline_unlit,
        billboard_pipeline_ray,
        impostor_trace_pipeline,
        impostor_trace_pipeline_ray,
        hud_pipeline,
        probe_pipeline,
        surfel_link_pipeline,
        surfel_debug_pipeline,
        shadow_pipeline,
        tonemap_pipeline_ix,
        tonemap_pipeline_ray,
        tonemap_pipeline_path,
        sets,
    })
}

// ---- Final renderer --------------------------------------------------------

unsafe fn create_gfx_set_layout(
    device: &Device,
    ray_query_supported: bool,
) -> Result<vk::DescriptorSetLayout, String> {
    let frag = vk::ShaderStageFlags::FRAGMENT;
    let vert_frag = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
    let mut bindings = Vec::new();
    bindings.push(binding(0, vk::DescriptorType::UNIFORM_BUFFER, vert_frag));
    bindings.push(binding(1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, frag));
    for b in 2..6 {
        bindings.push(binding(b, vk::DescriptorType::STORAGE_IMAGE, frag));
    }
    bindings.push(binding(6, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, frag));
    bindings.push(binding(7, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, frag));
    bindings.push(binding(8, vk::DescriptorType::STORAGE_BUFFER, frag));
    bindings.push(binding(9, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, frag));
    bindings.push(binding(
        10,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        frag,
    ));
    bindings.push(binding(17, vk::DescriptorType::STORAGE_IMAGE, frag));
    bindings.push(binding(32, vk::DescriptorType::STORAGE_IMAGE, frag));
    for b in 34..37 {
        bindings.push(binding(b, vk::DescriptorType::STORAGE_IMAGE, frag));
    }
    bindings.push(binding(19, vk::DescriptorType::STORAGE_IMAGE, frag));
    bindings.push(binding(20, vk::DescriptorType::STORAGE_IMAGE, frag));
    bindings.push(binding(23, vk::DescriptorType::STORAGE_IMAGE, frag));
    bindings.push(binding(24, vk::DescriptorType::STORAGE_IMAGE, frag));
    bindings.push(binding(18, vk::DescriptorType::STORAGE_BUFFER, frag));
    bindings.push(binding(
        21,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        frag,
    ));
    bindings.push(binding(
        22,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        frag,
    ));
    bindings.push(binding(
        25,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        frag,
    ));
    for b in 26..29 {
        bindings.push(binding(
            b,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            frag,
        ));
    }
    for b in 40..42 {
        bindings.push(binding(
            b,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            frag,
        ));
    }
    bindings.push(binding(
        29,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        frag,
    ));
    bindings.push(binding(
        30,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        frag,
    ));
    bindings.push(binding(
        15,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        frag,
    ));
    for b in [11, 12, 16] {
        bindings.push(binding(b, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, frag));
    }
    if ray_query_supported {
        bindings.push(binding(
            13,
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            frag,
        ));
        bindings.push(binding(14, vk::DescriptorType::STORAGE_BUFFER, frag));
    }
    bindings.push(binding(31, vk::DescriptorType::STORAGE_BUFFER, frag));
    bindings.push(binding(42, vk::DescriptorType::STORAGE_BUFFER, frag));
    bindings.push(binding(43, vk::DescriptorType::STORAGE_BUFFER, frag));
    bindings.push(binding(44, vk::DescriptorType::STORAGE_BUFFER, frag));
    bindings.push(binding(45, vk::DescriptorType::STORAGE_BUFFER, frag));
    create_set_layout(device, &bindings)
}

unsafe fn create_compute_set_layout(
    device: &Device,
    ray_query_supported: bool,
) -> Result<vk::DescriptorSetLayout, String> {
    let compute = vk::ShaderStageFlags::COMPUTE;
    let mut bindings = Vec::new();
    bindings.push(binding(
        0,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        compute,
    ));
    bindings.push(binding(
        1,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        compute,
    ));
    for b in 2..10 {
        bindings.push(binding(b, vk::DescriptorType::STORAGE_IMAGE, compute));
    }
    bindings.push(binding(10, vk::DescriptorType::STORAGE_BUFFER, compute));
    bindings.push(binding(15, vk::DescriptorType::STORAGE_IMAGE, compute));
    bindings.push(binding(16, vk::DescriptorType::STORAGE_IMAGE, compute));
    bindings.push(binding(32, vk::DescriptorType::STORAGE_IMAGE, compute));
    bindings.push(binding(33, vk::DescriptorType::STORAGE_IMAGE, compute));
    for b in 34..40 {
        bindings.push(binding(b, vk::DescriptorType::STORAGE_IMAGE, compute));
    }
    for b in 19..27 {
        bindings.push(binding(b, vk::DescriptorType::STORAGE_IMAGE, compute));
    }
    bindings.push(binding(18, vk::DescriptorType::STORAGE_BUFFER, compute));
    bindings.push(binding(11, vk::DescriptorType::UNIFORM_BUFFER, compute));
    bindings.push(binding(
        12,
        vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        compute,
    ));
    if ray_query_supported {
        bindings.push(binding(
            13,
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            compute,
        ));
        bindings.push(binding(14, vk::DescriptorType::STORAGE_BUFFER, compute));
    }
    bindings.push(binding(31, vk::DescriptorType::STORAGE_BUFFER, compute));
    bindings.push(binding(42, vk::DescriptorType::STORAGE_BUFFER, compute));
    bindings.push(binding(43, vk::DescriptorType::STORAGE_BUFFER, compute));
    bindings.push(binding(44, vk::DescriptorType::STORAGE_BUFFER, compute));
    bindings.push(binding(45, vk::DescriptorType::STORAGE_BUFFER, compute));
    create_set_layout(device, &bindings)
}

struct WorldData {
    world: World,
    atlas: Vec<u8>,
    world_mesh: Vec<WorldVertex>,
    impostor_mesh: Vec<ImpostorVertex>,
    ranges: Vec<ImpostorRange>,
    water_volume: Option<trimesh_scene::WaterVolume>,
}

/// Per-frame game-state volume query for whether the camera center is inside
/// water. Voxel worlds are an occupancy lookup; the trimesh quarry pond has
/// real water columns (surface-to-terrain volume) instead of a single plane.
struct CameraWater {
    voxel_water: Vec<bool>,
    trimesh: Option<trimesh_scene::WaterVolume>,
}

impl CameraWater {
    fn from_world_data(data: &WorldData) -> Self {
        Self {
            voxel_water: if data.water_volume.is_some() {
                Vec::new()
            } else {
                data.world.water.clone()
            },
            trimesh: data.water_volume.clone(),
        }
    }

    fn contains(&self, p: Vec3) -> bool {
        if let Some(volume) = &self.trimesh {
            return volume.contains(p);
        }
        let x = p.x.floor() as i32;
        let z = p.z.floor() as i32;
        if !world::in_bounds(x, 0, z) || p.y < 0.0 || p.y >= world::SEA_LEVEL as f32 + 1.0 + 0.001 {
            return false;
        }
        let y = (p.y.floor() as i32).min(world::SEA_LEVEL);
        self.voxel_water[world::index(x, y, z)]
    }
}

fn generate_world_data() -> WorldData {
    let t0 = std::time::Instant::now();
    let world = world::generate(SEED);
    let atlas = gitoy::blocks::generate_atlas();
    let world_mesh = build_world_mesh(&world);
    let (impostor_mesh, ranges) = build_impostor_mesh(&world);
    println!(
        "world: seed {:#x}, {}x{}x{} voxels, {} metacubes (8^3), {} solid blocks, {} terrain vertices, generated in {:.2?}",
        SEED,
        WX,
        WY,
        WZ,
        CUBE_COUNT,
        world.count_solid(),
        world_mesh.len(),
        t0.elapsed()
    );
    WorldData {
        world,
        atlas,
        world_mesh,
        impostor_mesh,
        ranges,
        water_volume: None,
    }
}

fn generate_trimesh_data() -> WorldData {
    let t0 = std::time::Instant::now();
    let scene = trimesh_scene::generate(SEED);
    let nonempty = scene.ranges.iter().filter(|r| r.count > 0).count();
    println!(
        "trimesh scene: {} triangles ({} houses, {} trees, {} rocks, {} props, {} abstract tori), {} impostor vertices, {} non-empty metacubes, generated in {:.2?}",
        scene.triangles,
        scene.houses,
        scene.trees,
        scene.rocks,
        scene.props,
        scene.tori,
        scene.impostor_mesh.len(),
        nonempty,
        t0.elapsed()
    );
    WorldData {
        world: scene.world,
        atlas: gitoy::blocks::generate_atlas(),
        world_mesh: scene.world_mesh,
        impostor_mesh: scene.impostor_mesh,
        ranges: scene.ranges,
        water_volume: Some(scene.water_volume),
    }
}

// ---- Cascaded shadow map resources -----------------------------------------

struct ShadowFrameResources {
    image: vk::Image,
    memory: vk::DeviceMemory,
    array_view: vk::ImageView,
    layer_views: [vk::ImageView; CASCADE_COUNT],
}

struct ShadowResources {
    frames: [ShadowFrameResources; MAX_FRAMES_IN_FLIGHT],
    sampler: vk::Sampler,
}

unsafe fn create_shadow_frame(core: &VkCore) -> Result<ShadowFrameResources, String> {
    let format = vk::Format::D32_SFLOAT;
    let extent = vk::Extent3D {
        width: SHADOW_MAP_SIZE,
        height: SHADOW_MAP_SIZE,
        depth: 1,
    };
    let (image, memory) = core.create_image(
        vk::ImageType::TYPE_2D,
        format,
        extent,
        CASCADE_COUNT as u32,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
        vk::ImageTiling::OPTIMAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;
    let array_view = core.create_image_view(
        image,
        vk::ImageViewType::TYPE_2D_ARRAY,
        format,
        vk::ImageAspectFlags::DEPTH,
        0,
        CASCADE_COUNT as u32,
    )?;
    let mut layer_views = [vk::ImageView::null(); CASCADE_COUNT];
    for (i, view) in layer_views.iter_mut().enumerate() {
        *view = core.create_image_view(
            image,
            vk::ImageViewType::TYPE_2D,
            format,
            vk::ImageAspectFlags::DEPTH,
            i as u32,
            1,
        )?;
    }
    core.one_time(|device, cb| {
        barrier_image(
            device,
            cb,
            image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
    })?;
    Ok(ShadowFrameResources {
        image,
        memory,
        array_view,
        layer_views,
    })
}

unsafe fn create_shadow_resources(core: &VkCore) -> Result<ShadowResources, String> {
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .anisotropy_enable(false)
        .max_anisotropy(1.0)
        .compare_enable(true)
        .compare_op(vk::CompareOp::LESS_OR_EQUAL)
        .min_lod(0.0)
        .max_lod(0.0)
        .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE);
    let sampler = vk_try!(
        core.device.create_sampler(&sampler_info, None),
        "create shadow comparison sampler"
    );
    let mut frames = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
    for _ in 0..MAX_FRAMES_IN_FLIGHT {
        frames.push(create_shadow_frame(core)?);
    }
    let frames: [ShadowFrameResources; MAX_FRAMES_IN_FLIGHT] = frames
        .try_into()
        .map_err(|_| "shadow frame resource count mismatch".to_string())?;
    Ok(ShadowResources { frames, sampler })
}

struct RenderAssets {
    pool: vk::DescriptorPool,
    gfx_set_layout: vk::DescriptorSetLayout,
    compute_set_layout: vk::DescriptorSetLayout,
    scene: SceneResources,
    impostor: ImpostorResources,
    gi: GiResources,
    gfx: GraphicsResources,
    shadow: ShadowResources,
}

unsafe fn write_target_gfx_descriptors(
    device: &Device,
    sampler: vk::Sampler,
    linear_sampler: vk::Sampler,
    sets: &[[vk::DescriptorSet; 2]; MAX_FRAMES_IN_FLIGHT],
    world_color_view: vk::ImageView,
    world_depth_view: vk::ImageView,
    water_normal_view: vk::ImageView,
    water_depth_view: vk::ImageView,
    path_filtered_view: vk::ImageView,
    path_raw_view: vk::ImageView,
    path_surface_view: vk::ImageView,
    path_denoise_a_view: vk::ImageView,
    path_denoise_b_view: vk::ImageView,
    path_reflection_filtered_view: vk::ImageView,
    path_reflection_raw_view: vk::ImageView,
    path_reflection_surface_view: vk::ImageView,
    path_reflection_fog_view: vk::ImageView,
    path_fog_view: vk::ImageView,
) {
    for frame in 0..MAX_FRAMES_IN_FLIGHT {
        for front in 0..2 {
            let set = sets[frame][front];
            write_sampler_descriptor(
                device,
                set,
                11,
                world_color_view,
                sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                12,
                water_normal_view,
                sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                15,
                world_depth_view,
                sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                16,
                water_depth_view,
                sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                21,
                path_filtered_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                22,
                path_raw_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                25,
                path_surface_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                40,
                path_denoise_a_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                41,
                path_denoise_b_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                26,
                path_reflection_raw_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                27,
                path_reflection_surface_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                28,
                path_reflection_filtered_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                29,
                path_fog_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
            write_sampler_descriptor(
                device,
                set,
                30,
                path_reflection_fog_view,
                linear_sampler,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );
        }
    }
}

unsafe fn create_render_assets(
    core: &VkCore,
    data: &WorldData,
    target_format: vk::Format,
    hdr_view: vk::ImageView,
    depth_view: vk::ImageView,
    water: &WaterGbuffer,
    path: PathHandles,
) -> Result<RenderAssets, String> {
    let pool = create_descriptor_pool(&core.device)?;
    let gfx_set_layout = create_gfx_set_layout(&core.device, core.ray_query_supported)?;
    let compute_set_layout = create_compute_set_layout(&core.device, core.ray_query_supported)?;
    let scene = create_scene_resources(
        core,
        &data.world,
        &data.atlas,
        &data.world_mesh,
        &data.ranges,
    )?;
    let shadow = create_shadow_resources(core)?;
    let impostor = create_impostor_resources(
        core,
        pool,
        scene.atlas_view,
        &data.impostor_mesh,
        &data.ranges,
    )?;
    let gi = create_gi_resources(core, pool, compute_set_layout, &scene, &impostor)?;
    let gfx = create_graphics_resources(
        core,
        pool,
        gfx_set_layout,
        target_format,
        &scene,
        &impostor,
        &gi,
        &shadow,
    )?;
    write_target_gfx_descriptors(
        &core.device,
        core.sampler,
        core.linear_sampler,
        &gfx.sets,
        hdr_view,
        depth_view,
        water.normal_view,
        water.depth_view,
        path.filtered_view,
        path.raw_view,
        path.surface_view,
        path.denoise_a_view,
        path.denoise_b_view,
        path.reflection_filtered_view,
        path.reflection_raw_view,
        path.reflection_surface_view,
        path.reflection_fog_view,
        path.fog_view,
    );
    let gi_mib = (2.0 * 11.0 * GI_WX as f64 * GI_WY as f64 * GI_STORAGE_WZ as f64 * 8.0) / (1024.0 * 1024.0);
    let vis_mib = (2.0
        * GI_VIS_W as f64
        * GI_VIS_H as f64
        * GI_WX as f64
        * GI_WY as f64
        * GI_STORAGE_WZ as f64
        * 4.0)
        / (1024.0 * 1024.0);
    println!(
        "GI: {} probes per L2 SH image, 2 ping-pong history sets (8 radiance + 3 luminance images each, {:.1} MiB), {}x{} equirectangular visibility moments ({:.1} MiB), {} slices per staged frame, view-direction rays per probe per update",
        GI_WX * GI_WY * GI_STORAGE_WZ,
        gi_mib,
        GI_VIS_W,
        GI_VIS_H,
        vis_mib,
        GI_SLICES_PER_FRAME
    );
    Ok(RenderAssets {
        pool,
        gfx_set_layout,
        compute_set_layout,
        scene,
        impostor,
        gi,
        gfx,
        shadow,
    })
}

unsafe fn create_frame_sync(
    core: &VkCore,
) -> Result<
    (
        [vk::Semaphore; MAX_FRAMES_IN_FLIGHT],
        [vk::Fence; MAX_FRAMES_IN_FLIGHT],
        [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT],
    ),
    String,
> {
    let mut image_available = [vk::Semaphore::null(); MAX_FRAMES_IN_FLIGHT];
    let mut in_flight = [vk::Fence::null(); MAX_FRAMES_IN_FLIGHT];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        image_available[i] = vk_try!(
            core.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None),
            "create image-available semaphore"
        );
        in_flight[i] = vk_try!(
            core.device.create_fence(
                &vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED),
                None
            ),
            "create frame fence"
        );
    }
    let cb_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(core.command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
    let cbs = vk_try!(
        core.device.allocate_command_buffers(&cb_info),
        "allocate frame command buffers"
    );
    Ok((image_available, in_flight, [cbs[0], cbs[1]]))
}

struct HeadlessTarget {
    width: u32,
    height: u32,
    color_image: vk::Image,
    color_memory: vk::DeviceMemory,
    color_view: vk::ImageView,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    hdr_image: vk::Image,
    hdr_memory: vk::DeviceMemory,
    hdr_view: vk::ImageView,
    water: WaterGbuffer,
    path: PathGbuffer,
}

// ---- Debug impostor billboards ---------------------------------------------

const MAX_BILLBOARD_VERTICES: usize = 6 * CUBE_COUNT;

struct BillboardResources {
    buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    ptrs: [*mut BillboardVertex; MAX_FRAMES_IN_FLIGHT],
    counts: [u32; MAX_FRAMES_IN_FLIGHT],
}

unsafe fn create_billboards(core: &VkCore) -> Result<BillboardResources, String> {
    let size = (MAX_BILLBOARD_VERTICES * size_of::<BillboardVertex>()) as u64;
    let mut buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
    let mut memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
    let mut ptrs = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let (buffer, memory) = core.create_buffer(
            size,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let ptr = vk_try!(
            core.device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty()),
            "map billboard vertex buffer"
        ) as *mut BillboardVertex;
        buffers[i] = buffer;
        memories[i] = memory;
        ptrs[i] = ptr;
    }
    Ok(BillboardResources {
        buffers,
        memories,
        ptrs,
        counts: [0; MAX_FRAMES_IN_FLIGHT],
    })
}

// ---- Debug HUD (5x7 bitmap font, drawn as solid rectangles) ----------------

const MAX_HUD_VERTICES: usize = 65536;

struct HudResources {
    buffers: [vk::Buffer; MAX_FRAMES_IN_FLIGHT],
    memories: [vk::DeviceMemory; MAX_FRAMES_IN_FLIGHT],
    ptrs: [*mut HudVertex; MAX_FRAMES_IN_FLIGHT],
    counts: [u32; MAX_FRAMES_IN_FLIGHT],
}

unsafe fn create_hud(core: &VkCore) -> Result<HudResources, String> {
    let size = (MAX_HUD_VERTICES * size_of::<HudVertex>()) as u64;
    let mut buffers = [vk::Buffer::null(); MAX_FRAMES_IN_FLIGHT];
    let mut memories = [vk::DeviceMemory::null(); MAX_FRAMES_IN_FLIGHT];
    let mut ptrs = [std::ptr::null_mut(); MAX_FRAMES_IN_FLIGHT];
    for i in 0..MAX_FRAMES_IN_FLIGHT {
        let (buffer, memory) = core.create_buffer(
            size,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let ptr = vk_try!(
            core.device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty()),
            "map HUD vertex buffer"
        ) as *mut HudVertex;
        buffers[i] = buffer;
        memories[i] = memory;
        ptrs[i] = ptr;
    }
    Ok(HudResources {
        buffers,
        memories,
        ptrs,
        counts: [0; MAX_FRAMES_IN_FLIGHT],
    })
}

fn hud_glyph(c: u8) -> [u8; 7] {
    match c {
        b'A' => [
            0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        b'B' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110,
        ],
        b'C' => [
            0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111,
        ],
        b'D' => [
            0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110,
        ],
        b'E' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111,
        ],
        b'F' => [
            0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        b'G' => [
            0b01111, 0b10000, 0b10000, 0b10011, 0b10001, 0b10001, 0b01111,
        ],
        b'H' => [
            0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001,
        ],
        b'I' => [
            0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        b'J' => [
            0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100,
        ],
        b'K' => [
            0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001,
        ],
        b'L' => [
            0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111,
        ],
        b'M' => [
            0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001,
        ],
        b'N' => [
            0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001,
        ],
        b'O' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        b'P' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000,
        ],
        b'Q' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101,
        ],
        b'R' => [
            0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001,
        ],
        b'S' => [
            0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        b'T' => [
            0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        b'U' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        b'V' => [
            0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100,
        ],
        b'W' => [
            0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010,
        ],
        b'X' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001,
        ],
        b'Y' => [
            0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100,
        ],
        b'Z' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111,
        ],
        b'0' => [
            0b01110, 0b10001, 0b10001, 0b10101, 0b10001, 0b10001, 0b01110,
        ],
        b'1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        b'2' => [
            0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
        ],
        b'3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        b'4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        b'5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        b'6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        b'7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        b'8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        b'9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        b'.' => [0, 0, 0, 0, 0, 0b00110, 0b00110],
        b'-' => [0, 0, 0, 0b11111, 0, 0, 0],
        b'+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        b'/' => [
            0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000,
        ],
        b':' => [0, 0b00110, 0b00110, 0, 0b00110, 0b00110, 0],
        b'*' => [
            0b00100, 0b00100, 0b11111, 0b01110, 0b10101, 0b00100, 0b00000,
        ],
        _ => [0; 7],
    }
}

fn hud_push_quad(
    verts: &mut Vec<HudVertex>,
    extent: vk::Extent2D,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [f32; 4],
) {
    if verts.len() + 6 > MAX_HUD_VERTICES {
        return;
    }
    let vw = extent.width.max(1) as f32;
    let vh = extent.height.max(1) as f32;
    let x0 = x / vw * 2.0 - 1.0;
    let x1 = (x + w) / vw * 2.0 - 1.0;
    let y0 = y / vh * 2.0 - 1.0;
    let y1 = (y + h) / vh * 2.0 - 1.0;
    let a = HudVertex {
        pos: [x0, y0],
        color,
    };
    let b = HudVertex {
        pos: [x1, y0],
        color,
    };
    let c = HudVertex {
        pos: [x1, y1],
        color,
    };
    let d = HudVertex {
        pos: [x0, y1],
        color,
    };
    verts.extend_from_slice(&[a, b, c, a, c, d]);
}

fn hud_vertices(lines: &[String; 2], extent: vk::Extent2D) -> Vec<HudVertex> {
    let mut verts = Vec::with_capacity(4096);
    let scale = (extent.width / 420).clamp(1, 3) as f32;
    let pad = 6.0 * scale;
    let line_h = 9.0 * scale;
    let char_w = 6.0 * scale;
    let max_chars = lines.iter().map(|s| s.len()).max().unwrap_or(0);
    let bar_w = (max_chars as f32 * char_w + pad * 2.0).min(extent.width as f32);
    let bar_h = (2.0 * line_h + pad * 2.0).min(extent.height as f32);
    hud_push_quad(
        &mut verts,
        extent,
        0.0,
        0.0,
        bar_w,
        bar_h,
        [0.015, 0.022, 0.028, 1.0],
    );
    let text_color = [0.94, 0.96, 0.90, 1.0];
    for (line_index, line) in lines.iter().enumerate() {
        let top = pad + line_index as f32 * line_h;
        for (ci, ch) in line.bytes().enumerate() {
            let rows = hud_glyph(ch);
            let x = pad + ci as f32 * char_w;
            for (row, bits) in rows.iter().enumerate() {
                let y = top + row as f32 * scale;
                let mut col = 0;
                while col < 5 {
                    if (bits >> (4 - col)) & 1 == 0 {
                        col += 1;
                        continue;
                    }
                    let start = col;
                    while col < 5 && ((bits >> (4 - col)) & 1) != 0 {
                        col += 1;
                    }
                    hud_push_quad(
                        &mut verts,
                        extent,
                        x + start as f32 * scale,
                        y,
                        (col - start) as f32 * scale,
                        scale,
                        text_color,
                    );
                }
            }
        }
    }
    verts
}

fn hud_lines(
    eye: Vec3,
    yaw: f32,
    pitch: f32,
    mode: LightingMode,
    trace_mode: TraceMode,
    ix_style_gi_weighting: bool,
    probe_spheres: bool,
    billboard_mode: BillboardMode,
    vsync: bool,
    sunlight_mode: SunlightMode,
    fps: f32,
    view_count: usize,
    impostor_completed: usize,
    impostor_total: usize,
) -> [String; 2] {
    let line1 = format!(
        "POS {:.2} {:.2} {:.2}  YAW {:.3}  PITCH {:.3}",
        eye.x, eye.y, eye.z, yaw, pitch
    );
    let view = billboard_mode.label();
    let vsync_label = if vsync { "ON" } else { "OFF" };
    let sunlight_label = sunlight_mode.hud_label();
    let trace_suffix = if ix_style_gi_weighting
        && trace_mode.uses_ray_query()
        && trace_mode.uses_probe_gi()
    {
        "*"
    } else {
        ""
    };
    let mut line2 = match mode {
        LightingMode::Gi => {
            let gi_state = if impostor_completed >= impostor_total {
                "GI ON"
            } else {
                "GI WAIT"
            };
            format!(
                "{}  TRACE {}{}  VIEW {}  VSYNC {}  {}",
                gi_state,
                trace_mode.label(),
                trace_suffix,
                view,
                vsync_label,
                sunlight_label
            )
        }
        LightingMode::NoGi => {
            format!(
                "GI OFF  {}  VIEW {}  VSYNC {}",
                sunlight_label, view, vsync_label
            )
        }
    };
    if probe_spheres {
        line2 = format!("PROBES  {}", line2);
    }
    line2.push_str(&format!("  FPS {:.0}", fps));
    if impostor_completed < impostor_total {
        line2.push_str(&format!(
            "  IMP {} {}/{}",
            view_count, impostor_completed, impostor_total
        ));
    } else {
        line2.push_str(&format!("  IMP {}", view_count));
    }
    [line1, line2]
}

/// Writes an 8-bit RGBA image as PNG (creating parent directories if needed).
fn write_png_rgba(
    path: &std::path::Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create screenshot directory {}: {e}", parent.display()))?;
        }
    }
    let file = std::fs::File::create(path)
        .map_err(|e| format!("create screenshot {}: {e}", path.display()))?;
    let writer = std::io::BufWriter::new(file);
    let mut encoder = png::Encoder::new(writer, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|e| format!("write PNG header: {e}"))?;
    writer
        .write_image_data(rgba)
        .map_err(|e| format!("write PNG data: {e}"))?;
    Ok(())
}

/// Converts a tightly packed swapchain/readback image to RGBA8 for PNG.
fn readback_to_rgba(raw: &[u8], format: vk::Format) -> Vec<u8> {
    let mut out = raw.to_vec();
    let swap = matches!(
        format,
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
    );
    if swap {
        for px in out.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
    }
    out
}

pub struct Renderer {
    core: VkCore,
    ray_query_supported: bool,
    pool: vk::DescriptorPool,
    gfx_set_layout: vk::DescriptorSetLayout,
    compute_set_layout: vk::DescriptorSetLayout,
    swapchain: Option<Swapchain>,
    headless: Option<HeadlessTarget>,
    scene: SceneResources,
    impostor: ImpostorResources,
    gi: GiResources,
    gfx: GraphicsResources,
    billboards: BillboardResources,
    hud: Option<HudResources>,
    shadow: ShadowResources,
    camera_water: CameraWater,
    camera_underwater: bool,
    views_34: [views::ViewBasis; VIEW_COUNT],
    views_26: [views::ViewBasis; VIEW_COUNT],
    views_16: [views::ViewBasis; VIEW_COUNT],
    views_32: [views::ViewBasis; VIEW_COUNT],
    impostor_view_count: usize,

    frame: usize,
    image_available: [vk::Semaphore; MAX_FRAMES_IN_FLIGHT],
    in_flight: [vk::Fence; MAX_FRAMES_IN_FLIGHT],
    command_buffers: [vk::CommandBuffer; MAX_FRAMES_IN_FLIGHT],

    requested_width: u32,
    requested_height: u32,
    swapchain_dirty: bool,
    gi_enabled: bool,
    gi_front: usize,
    gi_slice: i32,
    gi_frame: u32,
    gi_reset_pending: bool,
    gi_converged: bool,
    /// True only after a SURFEL-mode sweep (and its PVS lookup) has been
    /// published for the current field generation.
    surfel_ready: bool,
    pending_screenshot: Option<PathBuf>,
    billboard_mode: BillboardMode,
    /// GI/sun-shadow tracing strategy: IX, J-TRACE, Raycast, SURFEL, or low-res PATH.
    trace_mode: TraceMode,
    /// Final ray-query GI shading skips Chebyshev moment weights.
    ix_style_gi_weighting: bool,
    /// Probe interpolation mode: pure Chebyshev, surfel gating, normals, or
    /// unweighted five-node square-pyramid probe interpolation.
    gi_mode: GiInterpolationMode,
    /// Off, probe spheres, or probe spheres plus surfel-link lines.
    probe_debug_mode: ProbeDebugMode,
    vsync: bool,
    sunlight_mode: SunlightMode,
    reflection_dda_debug: bool,
    fps_window_start: std::time::Instant,
    fps_window_frames: u32,
    fps_display: f32,
    cascade_vps: [Mat4; CASCADE_COUNT],
}

impl Renderer {
    /// Windowed constructor: renders into a swapchain and presents to `window`.
    pub fn new(window: Arc<Window>, trimesh: bool) -> Result<Self, String> {
        let data = if trimesh {
            generate_trimesh_data()
        } else {
            generate_world_data()
        };
        let inner = window.inner_size();
        let requested_width = inner.width;
        let requested_height = inner.height;

        unsafe {
            let core = VkCore::new(Some(window.as_ref()))?;
            println!("gpu: {}", core.device_name);
            println!(
                "hardware ray query: {}",
                if core.ray_query_supported {
                    "available"
                } else {
                    "unavailable (Raycast mode skipped)"
                }
            );
            let swapchain =
                create_swapchain(&core, requested_width.max(1), requested_height.max(1), true)?;
            let assets = create_render_assets(
                &core,
                &data,
                swapchain.format,
                swapchain.hdr_view,
                swapchain.depth_view,
                &swapchain.water,
                swapchain.path.handles(),
            )?;
            let (image_available, in_flight, command_buffers) = create_frame_sync(&core)?;
            let billboards = create_billboards(&core)?;
            let hud = create_hud(&core)?;

            let ray_query_supported = core.ray_query_supported;
            Ok(Renderer {
                core,
                ray_query_supported,
                pool: assets.pool,
                gfx_set_layout: assets.gfx_set_layout,
                compute_set_layout: assets.compute_set_layout,
                swapchain: Some(swapchain),
                headless: None,
                scene: assets.scene,
                impostor: assets.impostor,
                gi: assets.gi,
                gfx: assets.gfx,
                billboards,
                hud: Some(hud),
                shadow: assets.shadow,
                camera_water: CameraWater::from_world_data(&data),
                camera_underwater: false,
                views_34: views::view_bases(),
                views_26: views::view_bases_26(),
                views_16: views::view_bases_16(),
                views_32: views::view_bases_32(),
                impostor_view_count: VIEW_COUNT,
                frame: 0,
                image_available,
                in_flight,
                command_buffers,
                requested_width,
                requested_height,
                swapchain_dirty: false,
                gi_enabled: true,
                trace_mode: TraceMode::ImpostorAll,
                ix_style_gi_weighting: false,
                gi_mode: GiInterpolationMode::Chebyshev,
                probe_debug_mode: ProbeDebugMode::Off,
                vsync: true,
                sunlight_mode: SunlightMode::SunAndShadow,
                reflection_dda_debug: false,
                fps_window_start: std::time::Instant::now(),
                fps_window_frames: 0,
                fps_display: 0.0,
                cascade_vps: [Mat4::IDENTITY; CASCADE_COUNT],
                gi_front: 0,
                gi_slice: 0,
                gi_frame: 0,
                gi_reset_pending: false,
            gi_converged: false,
            surfel_ready: false,
                pending_screenshot: None,
                billboard_mode: BillboardMode::Normal,
            })
        }
    }

    /// Headless constructor: no window and no surface. Frames are rendered into
    /// an offscreen R8G8B8A8_UNORM image and can be dumped with
    /// [`Renderer::request_screenshot`].
    pub fn new_headless(width: u32, height: u32, trimesh: bool) -> Result<Self, String> {
        let data = if trimesh {
            generate_trimesh_data()
        } else {
            generate_world_data()
        };
        let width = width.max(1);
        let height = height.max(1);
        let format = vk::Format::R8G8B8A8_UNORM;

        unsafe {
            let core = VkCore::new(None)?;
            println!("gpu (headless): {}", core.device_name);
            println!(
                "hardware ray query: {}",
                if core.ray_query_supported {
                    "available"
                } else {
                    "unavailable (Raycast mode skipped)"
                }
            );
            let extent = vk::Extent3D {
                width,
                height,
                depth: 1,
            };
            let (color_image, color_memory) = core.create_image(
                vk::ImageType::TYPE_2D,
                format,
                extent,
                1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                vk::ImageTiling::OPTIMAL,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let color_view = core.create_image_view(
                color_image,
                vk::ImageViewType::TYPE_2D,
                format,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
            )?;
            let (depth_image, depth_memory) = core.create_image(
                vk::ImageType::TYPE_2D,
                DEPTH_FORMAT,
                extent,
                1,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                vk::ImageTiling::OPTIMAL,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let depth_view = core.create_image_view(
                depth_image,
                vk::ImageViewType::TYPE_2D,
                DEPTH_FORMAT,
                vk::ImageAspectFlags::DEPTH,
                0,
                1,
            )?;
            let (hdr_image, hdr_memory) = core.create_image(
                vk::ImageType::TYPE_2D,
                HDR_SCENE_FORMAT,
                extent,
                1,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                vk::ImageTiling::OPTIMAL,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let hdr_view = core.create_image_view(
                hdr_image,
                vk::ImageViewType::TYPE_2D,
                HDR_SCENE_FORMAT,
                vk::ImageAspectFlags::COLOR,
                0,
                1,
            )?;
            let water = create_water_gbuffer(&core, width, height)?;
            let path = create_path_gbuffer(&core, width, height)?;
            let assets = create_render_assets(
                &core,
                &data,
                format,
                hdr_view,
                depth_view,
                &water,
                path.handles(),
            )?;
            let (image_available, in_flight, command_buffers) = create_frame_sync(&core)?;
            let billboards = create_billboards(&core)?;
            core.one_time(|device, cb| {
                barrier_image(
                    device,
                    cb,
                    depth_image,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    vk::AccessFlags2::NONE,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                );
            })?;

            let ray_query_supported = core.ray_query_supported;
            Ok(Renderer {
                core,
                ray_query_supported,
                pool: assets.pool,
                gfx_set_layout: assets.gfx_set_layout,
                compute_set_layout: assets.compute_set_layout,
                swapchain: None,
                headless: Some(HeadlessTarget {
                    width,
                    height,
                    color_image,
                    color_memory,
                    color_view,
                    depth_image,
                    depth_memory,
                    depth_view,
                    hdr_image,
                    hdr_memory,
                    hdr_view,
                    water,
                    path,
                }),
                scene: assets.scene,
                impostor: assets.impostor,
                gi: assets.gi,
                gfx: assets.gfx,
                billboards,
                hud: None,
                shadow: assets.shadow,
                camera_water: CameraWater::from_world_data(&data),
                camera_underwater: false,
                views_34: views::view_bases(),
                views_26: views::view_bases_26(),
                views_16: views::view_bases_16(),
                views_32: views::view_bases_32(),
                impostor_view_count: VIEW_COUNT,
                frame: 0,
                image_available,
                in_flight,
                command_buffers,
                requested_width: width,
                requested_height: height,
                swapchain_dirty: false,
                gi_enabled: true,
                trace_mode: TraceMode::ImpostorAll,
                ix_style_gi_weighting: false,
                gi_mode: GiInterpolationMode::Chebyshev,
                probe_debug_mode: ProbeDebugMode::Off,
                vsync: true,
                sunlight_mode: SunlightMode::SunAndShadow,
                reflection_dda_debug: false,
                fps_window_start: std::time::Instant::now(),
                fps_window_frames: 0,
                fps_display: 0.0,
                cascade_vps: [Mat4::IDENTITY; CASCADE_COUNT],
                gi_front: 0,
                gi_slice: 0,
                gi_frame: 0,
                gi_reset_pending: false,
            gi_converged: false,
            surfel_ready: false,
                pending_screenshot: None,
                billboard_mode: BillboardMode::Normal,
            })
        }
    }

    /// Whether the staged probe GI solve has completed its sweep budget.
    /// PATH also builds the probe field, using it only to guide path sampling.
    pub fn gi_converged(&self) -> bool {
        self.gi_converged
    }

    pub fn gi_progress_active(&self) -> bool {
        self.gi.progress_in_flight
    }

    /// Diagnostic `(allocated, live)` radiance surfel counts. This blocks
    /// until the eight-byte readback completes and is intended for end-of-run
    /// reporting.
    pub unsafe fn surfel_counts(&self) -> Result<Option<(u32, u32)>, String> {
        let Some(field) = &self.gi.surfel_field else {
            return Ok(None);
        };
        vk_try!(
            self.core.device.device_wait_idle(),
            "wait for surfel count readback"
        );
        let (staging, staging_memory) = self.core.create_buffer(
            8,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let copy = vk::BufferCopy::default().size(8);
        let copy_result = self.core.one_time(|device, cb| {
            device.cmd_copy_buffer(
                cb,
                field.grid_buffers[self.gi_front],
                staging,
                &[copy],
            );
            barrier_memory(
                device,
                cb,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::HOST,
                vk::AccessFlags2::HOST_READ,
            );
        });
        let result = if copy_result.is_ok() {
            let ptr = vk_try!(
                self.core
                    .device
                    .map_memory(staging_memory, 0, 8, vk::MemoryMapFlags::empty(),),
                "map surfel counts"
            ) as *const u32;
            let allocated = std::ptr::read_volatile(ptr);
            let live = std::ptr::read_volatile(ptr.add(1));
            self.core.device.unmap_memory(staging_memory);
            Ok(Some((allocated, live)))
        } else {
            copy_result.map(|_| None)
        };
        destroy_buffer(&self.core.device, staging, staging_memory);
        result
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if self.headless.is_some() {
            return;
        }
        if width != self.requested_width || height != self.requested_height {
            self.requested_width = width;
            self.requested_height = height;
            self.swapchain_dirty = true;
        }
    }

    pub fn lighting_mode(&self) -> LightingMode {
        if self.gi_enabled {
            LightingMode::Gi
        } else {
            LightingMode::NoGi
        }
    }

    pub fn set_lighting_mode(&mut self, mode: LightingMode) {
        let gi_enabled = mode == LightingMode::Gi;
        if self.gi_enabled && !gi_enabled {
            // Leaving GI discards the accumulated probe history. Both
            // ping-pong sets are cleared on the next frame, and the slice
            // sweep restarts from the beginning.
            self.gi_reset_pending = true;
            self.gi_slice = 0;
            self.gi_frame = 0;
            self.gi_converged = false;
            self.surfel_ready = false;
        }
        self.gi_enabled = gi_enabled;
    }

    pub fn cycle_lighting_mode(&mut self) -> LightingMode {
        let next = match self.lighting_mode() {
            LightingMode::Gi => LightingMode::NoGi,
            LightingMode::NoGi => LightingMode::Gi,
        };
        self.set_lighting_mode(next);
        next
    }

    pub fn reset_gi(&mut self) {
        self.gi_reset_pending = true;
        self.gi_slice = 0;
        self.gi_frame = 0;
        self.gi_converged = false;
        self.surfel_ready = false;
    }

    pub fn impostor_view_count(&self) -> usize {
        self.impostor_view_count
    }

    fn active_views(&self) -> &[views::ViewBasis] {
        if self.impostor_view_count == CLASSIC_VIEW_COUNT {
            &self.views_26[..CLASSIC_VIEW_COUNT]
        } else if self.impostor_view_count == TAMMES_VIEW_COUNT {
            &self.views_16[..TAMMES_VIEW_COUNT]
        } else if self.impostor_view_count == TAMMES32_VIEW_COUNT {
            &self.views_32[..TAMMES32_VIEW_COUNT]
        } else {
            &self.views_34[..]
        }
    }

    /// Switch between the 34-view tilted, Tammes 32-view, classic 26-view, and
    /// Tammes 16-view sets. All atlases are resident; GI is reset because ray
    /// directions change.
    pub fn set_impostor_view_count(&mut self, count: usize) {
        let count = if count == CLASSIC_VIEW_COUNT
            || count == TAMMES_VIEW_COUNT
            || count == TAMMES32_VIEW_COUNT
        {
            count
        } else {
            VIEW_COUNT
        };
        if self.impostor_view_count != count {
            self.impostor_view_count = count;
            self.gi_reset_pending = true;
            self.gi_slice = 0;
            self.gi_frame = 0;
            self.gi_converged = false;
            self.surfel_ready = false;
        }
    }

    pub fn cycle_impostor_view_count(&mut self) -> usize {
        let next = if self.impostor_view_count == VIEW_COUNT {
            TAMMES32_VIEW_COUNT
        } else if self.impostor_view_count == TAMMES32_VIEW_COUNT {
            CLASSIC_VIEW_COUNT
        } else if self.impostor_view_count == CLASSIC_VIEW_COUNT {
            TAMMES_VIEW_COUNT
        } else {
            VIEW_COUNT
        };
        self.set_impostor_view_count(next);
        next
    }

    pub fn billboard_mode(&self) -> BillboardMode {
        self.billboard_mode
    }

    pub fn set_billboard_mode(&mut self, mode: BillboardMode) {
        self.billboard_mode = mode;
    }

    pub fn cycle_billboard_mode(&mut self) -> BillboardMode {
        self.billboard_mode = match self.billboard_mode {
            BillboardMode::Normal => BillboardMode::Impostor,
            BillboardMode::Impostor => BillboardMode::ImpostorLit,
            BillboardMode::ImpostorLit => BillboardMode::ImpostorTrace,
            BillboardMode::ImpostorTrace => BillboardMode::Normal,
        };
        self.billboard_mode
    }

    pub fn trace_mode(&self) -> TraceMode {
        self.trace_mode
    }

    pub fn ray_query_supported(&self) -> bool {
        self.ray_query_supported
    }

    /// Switch GI/sun-shadow tracing between IX, J-TRACE, Raycast, SURFEL, and PATH.
    /// Switching clears the accumulated probe field.
    pub fn set_trace_mode(&mut self, mode: TraceMode) {
        if mode.uses_ray_query() && !self.ray_query_supported {
            return;
        }
        if self.trace_mode != mode {
            self.trace_mode = mode;
            self.gi_reset_pending = true;
            self.gi_slice = 0;
            self.gi_frame = 0;
            self.gi_converged = false;
            self.surfel_ready = false;
        }
    }

    pub fn cycle_trace_mode(&mut self) -> TraceMode {
        let mut next = match self.trace_mode {
            TraceMode::JTrace => TraceMode::Raycast,
            TraceMode::Raycast => TraceMode::SurfelRadiance,
            TraceMode::SurfelRadiance => TraceMode::PathTrace,
            TraceMode::PathTrace => TraceMode::ImpostorAll,
            TraceMode::ImpostorAll => TraceMode::JTrace,
        };
        if next.uses_ray_query() && !self.ray_query_supported {
            next = TraceMode::ImpostorAll;
        }
        self.set_trace_mode(next);
        next
    }

    pub fn ix_style_gi_weighting(&self) -> bool {
        self.ix_style_gi_weighting
    }

    /// Make final J-TRACE and Raycast GI lookups use the IX-style kernel and
    /// facing weights without distance-moment visibility weighting. GI probe
    /// updates keep their exact visibility masking.
    pub fn toggle_ix_style_gi_weighting(&mut self) -> bool {
        self.ix_style_gi_weighting = !self.ix_style_gi_weighting;
        self.ix_style_gi_weighting
    }

    /// Cycle pure Chebyshev -> surfel gating -> Chebyshev + normal agreement
    /// -> pure probe interpolation.
    /// GI updates and final shading use the same mode; clear its history.
    pub fn cycle_gi_interpolation_mode(&mut self) -> GiInterpolationMode {
        self.gi_mode = match self.gi_mode {
            GiInterpolationMode::Chebyshev => GiInterpolationMode::Surfel,
            GiInterpolationMode::Surfel => GiInterpolationMode::ChebyshevNormals,
            GiInterpolationMode::ChebyshevNormals => GiInterpolationMode::ProbeOnly,
            GiInterpolationMode::ProbeOnly => GiInterpolationMode::Chebyshev,
        };
        if self.trace_mode != TraceMode::SurfelRadiance {
            self.reset_gi();
        }
        self.gi_mode
    }

    fn uses_unweighted_probe_lookup(&self) -> bool {
        self.ix_style_gi_weighting
            || self.gi_mode == GiInterpolationMode::ProbeOnly
            || self.trace_mode == TraceMode::SurfelRadiance
    }

    pub fn probe_spheres_visible(&self) -> bool {
        self.probe_debug_mode != ProbeDebugMode::Off
    }

    pub fn probe_debug_mode(&self) -> ProbeDebugMode {
        self.probe_debug_mode
    }

    pub fn cycle_probe_debug_mode(&mut self) -> ProbeDebugMode {
        self.probe_debug_mode = match self.probe_debug_mode {
            ProbeDebugMode::Off => ProbeDebugMode::Spheres,
            ProbeDebugMode::Spheres => ProbeDebugMode::SpheresAndLinks,
            ProbeDebugMode::SpheresAndLinks => ProbeDebugMode::Surfels,
            ProbeDebugMode::Surfels => ProbeDebugMode::Off,
        };
        self.probe_debug_mode
    }

    pub fn set_probe_debug_mode(&mut self, mode: ProbeDebugMode) {
        self.probe_debug_mode = mode;
    }

    pub fn vsync_enabled(&self) -> bool {
        self.vsync
    }

    /// Switching present mode recreates the swapchain on the next frame.
    pub fn set_vsync(&mut self, enabled: bool) {
        if self.vsync != enabled {
            self.vsync = enabled;
            self.swapchain_dirty = true;
        }
    }

    pub fn toggle_vsync(&mut self) -> bool {
        let enabled = !self.vsync;
        self.set_vsync(enabled);
        enabled
    }

    pub fn sunlight_mode(&self) -> SunlightMode {
        self.sunlight_mode
    }

    pub fn set_sunlight_mode(&mut self, mode: SunlightMode) {
        self.sunlight_mode = mode;
    }

    /// Cycle direct sunlight: sun+shadow -> just sun -> ambient only.
    pub fn cycle_sunlight_mode(&mut self) -> SunlightMode {
        self.sunlight_mode = self.sunlight_mode.next();
        self.sunlight_mode
    }

    /// Debug reference: trace water reflection rays with exact non-aligned
    /// voxel DDA instead of sampling the L1 GI radiance field.
    pub fn set_reflection_dda_debug(&mut self, enabled: bool) {
        self.reflection_dda_debug = enabled;
    }

    pub fn toggle_reflection_dda_debug(&mut self) -> bool {
        self.reflection_dda_debug = !self.reflection_dda_debug;
        self.reflection_dda_debug
    }

    pub fn impostor_stats(&self) -> (usize, usize) {
        (self.impostor.nonempty_cubes, self.impostor.total_view_draws)
    }

    /// Rasterize and compress one batch of metacube view atlases. Runs through
    /// a synchronous one-shot submission so the atlas images are complete and
    /// readable before the normal frame is recorded.
    unsafe fn advance_impostor_generation(&mut self) -> Result<(), String> {
        if self.impostor.done {
            return Ok(());
        }
        let core = &self.core;
        let views34 = &self.views_34;
        let views26 = &self.views_26;
        let views16 = &self.views_16;
        let views32 = &self.views_32;
        let impostor = &mut self.impostor;
        core.one_time(|device, cb| {
            record_impostor_batch(device, cb, impostor, views34, views26, views16, views32)
        })
    }

    /// Schedules a PNG dump of the next rendered frame. In windowed mode this
    /// reads back the just-rendered swapchain image; in headless mode it reads
    /// back the offscreen color target.
    pub fn request_screenshot(&mut self, path: impl Into<PathBuf>) {
        self.pending_screenshot = Some(path.into());
    }

    unsafe fn create_readback_buffer(
        &self,
        width: u32,
        height: u32,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let size = width as u64 * height as u64 * 4;
        self.core.create_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    unsafe fn save_readback_buffer(
        &self,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        width: u32,
        height: u32,
        format: vk::Format,
        path: &std::path::Path,
    ) -> Result<(), String> {
        let _ = buffer;
        let size = width as u64 * height as u64 * 4;
        let mapped = vk_try!(
            self.core
                .device
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty()),
            "map readback buffer"
        );
        let raw = std::slice::from_raw_parts(mapped as *const u8, size as usize).to_vec();
        self.core.device.unmap_memory(memory);
        let rgba = readback_to_rgba(&raw, format);
        write_png_rgba(path, width, height, &rgba)
    }

    /// Non-blocking completion poll for progress on the dedicated GI queue.
    /// The graphics queue keeps rendering the previous front until this says
    /// the producer fence is complete.
    unsafe fn poll_gi_progress(&mut self) -> Result<(), String> {
        if !self.gi.progress_in_flight {
            return Ok(());
        }
        match self.core.device.get_fence_status(self.gi.progress_fence) {
            Ok(true) => {}
            Ok(false) => return Ok(()),
            Err(e) => return Err(format!("get GI progress fence status: {e:?}")),
        }
        vk_try!(
            self.core.device.reset_fences(&[self.gi.progress_fence]),
            "reset GI progress fence"
        );
        self.gi.progress_in_flight = false;
        // The producer semaphore was signalled by the submitted batch. The
        // next graphics submission must consume it before sampling whatever
        // this batch published, even if a reset discards its history update.
        self.gi.result_ready = true;
        let sweep_end = self.gi.progress_sweep_end;
        self.gi_slice = self.gi.progress_next_slice;
        if sweep_end {
            self.gi_front = self.gi.progress_next_front;
            self.gi_frame = self.gi.progress_next_frame;
            if !self.gi_reset_pending
                && self.trace_mode == TraceMode::SurfelRadiance {
                self.surfel_ready = true;
            }
        }
        if self.gi_reset_pending {
            self.gi_converged = false;
        } else if sweep_end && self.gi_frame >= GI_SWEEP_COUNT {
            self.gi_converged = true;
            println!("GI finished its fixed {}-sweep budget", self.gi_frame);
        }
        Ok(())
    }

    fn gi_progress_wanted(&self) -> bool {
        // Billboard debug views freeze GI progress, including a pending reset;
        // resume from the reset's slice zero when normal rendering returns.
        if self.billboard_mode != BillboardMode::Normal {
            return false;
        }
        let active = self.gi_enabled
            && self.impostor.done
            && self.trace_mode.sweeps_probe_field();
        !self.gi.progress_in_flight
            && (self.gi_reset_pending || (active && !self.gi_converged))
    }

    fn gi_progress_needs_render_wait(&self) -> bool {
        // Mid-sweep updates only touch the unpublished history set, which
        // graphics never reads. Only the slice-zero copy can overwrite a
        // front that earlier render frames may still be sampling; reset clears
        // both fronts. Those two cases wait for the graphics queue. Every
        // ordinary slice emits no wait and can overlap rendering.
        self.gi_reset_pending || self.gi_slice == 0
    }

    /// Submit one GI-update batch to the dedicated compute queue. It waits on
    /// the graphics submission that just finished recording (which may read
    /// the destination history from an earlier sweep), but graphics never
    /// waits on this submission.
    unsafe fn schedule_gi_progress(&mut self) -> Result<(), String> {
        if !self.gi_progress_wanted() {
            return Ok(());
        }
        let cb = self.gi.progress_command_buffer;
        vk_try!(
            self.core
                .device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()),
            "reset GI progress command buffer"
        );
        vk_try!(
            self.core.device.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
            ),
            "begin GI progress command buffer"
        );
        std::ptr::write(self.gi.gi_ubo_ptr, self.gi.pending_ubo);
        let reset = self.gi_reset_pending;
        if reset {
            self.gi_slice = 0;
            self.gi_frame = 0;
            self.gi_converged = false;
        }
        let active = self.gi_enabled
            && self.impostor.done
            && self.trace_mode.sweeps_probe_field();
        // PATH only uses the probe field as a sampling guide, so it can submit
        // a whole sweep per background command buffer instead of one 8-slice
        // batch per frame. That keeps convergence independent of slow path
        // frames while preserving a cancellation boundary after every sweep:
        // changing trace mode mid-sweep only waits for the in-flight sweep to
        // finish, then the pending reset discards its history and starts the
        // new mode. Other trace modes keep the one-slice-batch-per-frame
        // cadence because their final shading publishes each completed sweep.
        // The UBO only enables PATH guidance after the full field is published.
        let full_solve = active && self.trace_mode == TraceMode::PathTrace;
        let mut front = self.gi_front;
        let mut slice = self.gi_slice;
        let mut frame = self.gi_frame;
        let mut first_batch = reset;
        let mut sweep_end;
        loop {
            let (next_front, did_step, did_end) = self.record_gi_commands(
                cb,
                0,
                front,
                active,
                first_batch,
                slice,
                frame,
            );
            sweep_end = did_end;
            first_batch = false;
            if did_end {
                front = next_front;
                frame = frame.wrapping_add(1);
                slice = 0;
            } else if did_step {
                slice = (slice + GI_SLICES_PER_FRAME) % GI_WZ;
            }
            if !did_step || !full_solve || did_end {
                break;
            }
        }
        vk_try!(
            self.core.device.end_command_buffer(cb),
            "end GI progress command buffer"
        );
        let wait_for_render = self.gi_progress_needs_render_wait();
        let wait_semaphores = [self.gi.render_done_semaphore];
        let wait_stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let command_buffers = [cb];
        let signal_semaphores = [self.gi.gi_done_semaphore];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(if wait_for_render { &wait_semaphores[..] } else { &[] })
            .wait_dst_stage_mask(if wait_for_render { &wait_stages[..] } else { &[] })
            .command_buffers(&command_buffers)
            .signal_semaphores(&signal_semaphores);
        vk_try!(
            self.core
                .device
                .queue_submit(self.core.gi_queue, &[submit], self.gi.progress_fence),
            "submit GI progress"
        );
        self.gi.progress_in_flight = true;
        self.gi.progress_sweep_end = sweep_end;
        // A reset submitted while GI progress is inactive (GI off or a billboard
        // debug view) clears the history but dispatches no slice batch. The
        // unchanged cursors keep it at slice zero for when accumulation resumes.
        self.gi.progress_next_slice = slice;
        self.gi.progress_next_frame = frame;
        self.gi.progress_next_front = front;
        self.gi.result_ready = false;
        self.gi_reset_pending = false;
        Ok(())
    }

    /// Records one slice batch of the next probe generation. Returns
    /// `(sample_front, stepped, sweep_end)`: graphics sample the stable old
    /// generation until the final batch completes the other history set.
    unsafe fn record_gi_commands(
        &self,
        cb: vk::CommandBuffer,
        frame_slot: usize,
        gi_front: usize,
        gi_enabled: bool,
        gi_reset: bool,
        gi_slice: i32,
        gi_frame: u32,
    ) -> (usize, bool, bool) {
        let dev = &self.core.device;

        // After the fixed sweep budget is exhausted there is nothing left to
        // update: skip the history copy and slice dispatch entirely. A pending
        // reset restarts accumulation.
        if !gi_reset && (!gi_enabled || self.gi_converged) {
            return (gi_front, false, false);
        }

        // Order previous submissions' GI reads/writes before this frame's
        // compute and fragment accesses to the probe field.
        barrier_memory(
            dev,
            cb,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );

        if gi_reset {
            // Clear both ping-pong history sets so no stale accumulation can
            // survive a GI off/on cycle or an explicit reset.
            cmd_clear_gi_set(dev, cb, &self.gi.images[0]);
            cmd_clear_gi_set(dev, cb, &self.gi.images[1]);
            cmd_clear_gi_set(dev, cb, &self.gi.lum[0]);
            cmd_clear_gi_set(dev, cb, &self.gi.lum[1]);
            cmd_clear_gi_set(dev, cb, &self.gi.moments);
            cmd_clear_gi_set(dev, cb, &self.gi.normals);
            if let Some(table) = self.gi.surfel_table {
                dev.cmd_fill_buffer(cb, table.buffer, 0, GI_SURFEL_TABLE_BYTES, 0);
            }
            if let Some(field) = &self.gi.surfel_field {
                for buffer in field.records_buffers {
                    dev.cmd_fill_buffer(cb, buffer, 0, SURFEL_RADIANCE_BYTES, 0);
                }
                for buffer in field.grid_buffers {
                    dev.cmd_fill_buffer(cb, buffer, 0, SURFEL_GRID_BYTES, 0);
                }
            }
            barrier_memory(
                dev,
                cb,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        }
        if !gi_enabled {
            return (gi_front, false, false);
        }
        let next_front = 1 - gi_front;
        let sweep_end = gi_slice + GI_SLICES_PER_FRAME >= GI_WZ;
        let compute_set = self.gi.compute_sets[frame_slot][gi_front];

        if gi_slice == 0 && self.trace_mode == TraceMode::SurfelRadiance {
            // Seed this sweep's unpublished back surfel buffer from the front
            // buffer that graphics is currently reading. Discoveries and radiance
            // updates below only touch the back buffer, so the visible field can
            // advance at the next sweep boundary without a read/write race.
            if let Some(field) = &self.gi.surfel_field {
                let records_copy = vk::BufferCopy::default().size(SURFEL_RADIANCE_BYTES);
                let grid_copy = vk::BufferCopy::default().size(SURFEL_GRID_BYTES);
                dev.cmd_copy_buffer(
                    cb,
                    field.records_buffers[gi_front],
                    field.records_buffers[next_front],
                    &[records_copy],
                );
                dev.cmd_copy_buffer(
                    cb,
                    field.grid_buffers[gi_front],
                    field.grid_buffers[next_front],
                    &[grid_copy],
                );
                barrier_memory(
                    dev,
                    cb,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            }
        }

        // Discover every surfel link before any slice of this sweep consumes
        // probe data. This is a full-grid dispatch over all lattice nodes,
        // independent of the per-slice GI update below.
        if gi_slice == 0
            && self.gi_mode == GiInterpolationMode::Surfel
            && matches!(self.trace_mode, TraceMode::JTrace | TraceMode::Raycast)
            && self.gi.surfel_table.is_some()
        {
            if let Some(surfel_pipeline) = self.gi.surfel_pipeline {
                dev.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    surfel_pipeline,
                );
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gi.pipeline_layout,
                    0,
                    &[compute_set],
                    &[],
                );
                let surfel_push = GiPush {
                    range: [0, GI_WZ, 0, 0],
                    frame: gi_frame,
                    vis_bins: GI_VIS_W * GI_VIS_H,
                    pad: [0; 2],
                };
                dev.cmd_push_constants(
                    cb,
                    self.gi.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&surfel_push),
                );
                dev.cmd_dispatch(
                    cb,
                    (GI_WX as u32).div_ceil(4),
                    (GI_WY as u32).div_ceil(4),
                    (GI_STORAGE_WZ as u32).div_ceil(4),
                );
                barrier_memory(
                    dev,
                    cb,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            }
        }

        let surfel_discovery_stride = GI_WZ / SURFEL_DISCOVERY_CHUNKS;
        if self.trace_mode == TraceMode::SurfelRadiance
            && gi_slice < GI_WZ
            && gi_slice % surfel_discovery_stride == 0
        {
            let chunk = gi_slice / surfel_discovery_stride;
            let capacity = SURFEL_RADIANCE_CAPACITY;
            let groups = capacity.div_ceil(256);
            if let Some(pipeline) = self.gi.surfel_bvh_pipeline {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gi.pipeline_layout,
                    0,
                    &[compute_set],
                    &[],
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [23, 0, 0, 0],
                    gi_frame,
                    1,
                );
            }
            if let Some(pipeline) = self.gi.surfel_discovery_pipeline {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gi.pipeline_layout,
                    0,
                    &[compute_set],
                    &[],
                );
                let push = GiPush {
                    range: [chunk, GI_WZ, 0, 0],
                    frame: gi_frame,
                    vis_bins: GI_VIS_W * GI_VIS_H,
                    pad: [0; 2],
                };
                dev.cmd_push_constants(
                    cb,
                    self.gi.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push),
                );
                dev.cmd_dispatch(
                    cb,
                    (GI_WX as u32).div_ceil(4),
                    (GI_WY as u32).div_ceil(4),
                    (GI_STORAGE_WZ as u32).div_ceil(4),
                );
                barrier_memory(
                    dev,
                    cb,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            }
            if let Some(pipeline) = self.gi.surfel_bvh_pipeline {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gi.pipeline_layout,
                    0,
                    &[compute_set],
                    &[],
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [0, 0, 0, 0],
                    gi_frame,
                    groups,
                );
                let mut k = 2u32;
                while k <= capacity {
                    let mut j = k >> 1;
                    while j > 0 {
                        dispatch_surfel_bvh_stage(
                            dev,
                            cb,
                            self.gi.pipeline_layout,
                            [1, k as i32, j as i32, 0],
                            gi_frame,
                            groups,
                        );
                        j >>= 1;
                    }
                    k <<= 1;
                }
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [2, 0, 0, 0],
                    gi_frame,
                    groups,
                );
                let mut count = capacity / 2;
                while count >= 1 {
                    dispatch_surfel_bvh_stage(
                        dev,
                        cb,
                        self.gi.pipeline_layout,
                        [3, count as i32, 0, 0],
                        gi_frame,
                        count.div_ceil(256),
                    );
                    if count == 1 {
                        break;
                    }
                    count /= 2;
                }
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [24, 0, 0, 0],
                    gi_frame,
                    groups,
                );
            }
        }

        if gi_slice == 0 {
            // Seed the write generation once at the start of its sweep. This
            // preserves probes skipped by the update while the remaining
            // frames overwrite their own slices of the same target. Copying
            // every frame would destroy slices already produced this sweep.
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.gi.copy_pipeline);
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.gi.pipeline_layout,
                0,
                &[compute_set],
                &[],
            );
            dev.cmd_dispatch(
                cb,
                (GI_WX as u32).div_ceil(4),
                (GI_WY as u32).div_ceil(4),
                (GI_STORAGE_WZ as u32).div_ceil(4),
            );
            barrier_memory(
                dev,
                cb,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        }

        // Update the selected probe slices from the old history.
        let update_pipeline = if self.trace_mode.uses_ray_query() {
            self.gi
                .update_pipeline_ray
                .unwrap_or(self.gi.update_pipeline)
        } else {
            self.gi.update_pipeline
        };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, update_pipeline);
        dev.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            self.gi.pipeline_layout,
            0,
            &[compute_set],
            &[],
        );
        let push = GiPush {
            range: [gi_slice, GI_SLICES_PER_FRAME, 0, 0],
            frame: gi_frame,
            vis_bins: GI_VIS_W * GI_VIS_H,
            pad: [0; 2],
        };
        dev.cmd_push_constants(
            cb,
            self.gi.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck::bytes_of(&push),
        );
        dev.cmd_dispatch(
            cb,
            (GI_WX as u32).div_ceil(4),
            (GI_WY as u32).div_ceil(4),
            ((GI_SLICES_PER_FRAME * 2) as u32).div_ceil(4),
        );
        barrier_memory(
            dev,
            cb,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
        if sweep_end && self.trace_mode == TraceMode::SurfelRadiance {
            if let Some(pipeline) = self.gi.surfel_radiance_pipeline {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gi.pipeline_layout,
                    0,
                    &[compute_set],
                    &[],
                );
                let push = GiPush {
                    range: [0, 0, 0, 0],
                    frame: gi_frame,
                    vis_bins: GI_VIS_W * GI_VIS_H,
                    pad: [0; 2],
                };
                dev.cmd_push_constants(
                    cb,
                    self.gi.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push),
                );
                dev.cmd_dispatch(cb, (SURFEL_RADIANCE_CAPACITY as u32).div_ceil(64), 1, 1);
                barrier_memory(
                    dev,
                    cb,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            }
            if let Some(pipeline) = self.gi.surfel_bvh_pipeline {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gi.pipeline_layout,
                    0,
                    &[compute_set],
                    &[],
                );
                let capacity = SURFEL_RADIANCE_CAPACITY;
                let groups = capacity.div_ceil(256);
                let cell_groups = (SURFEL_CELL_COUNT as u32).div_ceil(256);
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [4, 0, 0, 0],
                    gi_frame,
                    cell_groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [5, 0, 0, 0],
                    gi_frame,
                    groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [6, 0, 0, 0],
                    gi_frame,
                    cell_groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [7, 0, 0, 0],
                    gi_frame,
                    1,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [8, 0, 0, 0],
                    gi_frame,
                    cell_groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [9, 0, 0, 0],
                    gi_frame,
                    groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [10, 0, 0, 0],
                    gi_frame,
                    cell_groups,
                );
                let pvs_slot_groups = (SURFEL_PVS_HASH_SLOTS as u32).div_ceil(256);
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [11, 0, 0, 0],
                    gi_frame,
                    pvs_slot_groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [12, 0, 0, 0],
                    gi_frame,
                    groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [13, 0, 0, 0],
                    gi_frame,
                    pvs_slot_groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [14, 0, 0, 0],
                    gi_frame,
                    1,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [15, 0, 0, 0],
                    gi_frame,
                    pvs_slot_groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [16, 0, 0, 0],
                    gi_frame,
                    groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [17, 0, 0, 0],
                    gi_frame,
                    (SURFEL_PVS_SH_CAPACITY as u32).div_ceil(256),
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [18, 0, 0, 0],
                    gi_frame,
                    (SURFEL_PVS_SH_CAPACITY as u32).div_ceil(256),
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [19, 0, 0, 0],
                    gi_frame,
                    groups,
                );
                dispatch_surfel_bvh_stage(
                    dev,
                    cb,
                    self.gi.pipeline_layout,
                    [21, 0, 0, 0],
                    gi_frame,
                    (SURFEL_PVS_SH_CAPACITY as u32 * 6).div_ceil(256),
                );
                barrier_memory(
                    dev,
                    cb,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            }
        }
        (
            if sweep_end { next_front } else { gi_front },
            true,
            sweep_end,
        )
    }

    /// Rebuilds the debug billboard vertex buffer for this frame's camera.
    /// Each non-empty metacube contributes one quad in the image plane of the
    /// cube-face/edge/vertex view whose normal is closest to the direction
    /// toward the camera. No actual terrain geometry is referenced here.
    unsafe fn update_billboards(&mut self, eye: Vec3, frame_slot: usize) {
        let ptr = self.billboards.ptrs[frame_slot];
        let active_views = self.active_views();
        let mut n = 0usize;
        for &layer in &self.impostor.nonempty_layers {
            let l = layer as i32;
            let cx = l % NCX;
            let cy = (l / NCX) % NCY;
            let cz = l / (NCX * NCY);
            let center = Vec3::new(
                (cx as f32 + 0.5) * CUBE as f32,
                (cy as f32 + 0.5) * CUBE as f32,
                (cz as f32 + 0.5) * CUBE as f32,
            );

            let mut best = 0usize;
            let to_cam = eye - center;
            if to_cam.length_squared() > 1e-8 {
                let d = to_cam.normalize();
                let mut best_dot = f32::NEG_INFINITY;
                for (i, view) in active_views.iter().enumerate() {
                    let dot = view.n.dot(d);
                    if dot > best_dot {
                        best_dot = dot;
                        best = i;
                    }
                }
            }
            let basis = active_views[best];
            let corners = [
                (-1.0f32, -1.0f32),
                (1.0, -1.0),
                (1.0, 1.0),
                (-1.0, -1.0),
                (1.0, 1.0),
                (-1.0, 1.0),
            ];
            for (sx, sy) in corners {
                let p = center + basis.u * (sx * BOUND_RADIUS) + basis.v * (sy * BOUND_RADIUS);
                *ptr.add(n) = BillboardVertex {
                    pos: [p.x, p.y, p.z],
                    local: [sx, sy],
                    view: best as f32,
                };
                n += 1;
            }
        }
        self.billboards.counts[frame_slot] = n as u32;
    }

    unsafe fn record_shadow_pass(&self, cb: vk::CommandBuffer, frame_slot: usize) {
        let dev = &self.core.device;
        let shadow = &self.shadow.frames[frame_slot];
        barrier_image(
            dev,
            cb,
            shadow.image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
            },
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: SHADOW_MAP_SIZE as f32,
            height: SHADOW_MAP_SIZE as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        };
        for i in 0..CASCADE_COUNT {
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(shadow.layer_views[i])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_depth);
            let info = vk::RenderingInfo::default()
                .render_area(render_area)
                .layer_count(1)
                .depth_attachment(&depth_attachment);
            dev.cmd_begin_rendering(cb, &info);
            dev.cmd_set_viewport(cb, 0, &[viewport]);
            dev.cmd_set_scissor(cb, 0, &[render_area]);
            dev.cmd_bind_pipeline(
                cb,
                vk::PipelineBindPoint::GRAPHICS,
                self.gfx.shadow_pipeline,
            );
            dev.cmd_bind_vertex_buffers(cb, 0, &[self.scene.world_vb], &[0]);
            let cols = self.cascade_vps[i].to_cols_array_2d();
            dev.cmd_push_constants(
                cb,
                self.gfx.pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::cast_slice(&cols),
            );
            dev.cmd_draw(cb, self.scene.shadow_vertex_count, 1, 0, 0);
            dev.cmd_end_rendering(cb);
        }
        barrier_image(
            dev,
            cb,
            shadow.image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );
    }

    unsafe fn record_final_graphics(
        &self,
        cb: vk::CommandBuffer,
        color_view: vk::ImageView,
        depth_view: vk::ImageView,
        depth_image: vk::Image,
        hdr_image: vk::Image,
        hdr_view: vk::ImageView,
        water: WaterHandles,
        path: PathHandles,
        extent: vk::Extent2D,
        gfx_set: vk::DescriptorSet,
        billboard_mode: BillboardMode,
        frame_slot: usize,
    ) {
        let dev = &self.core.device;
        let clear_color = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.04, 0.06, 0.09, 1.0],
            },
        };
        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        };
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };
        let color_attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(hdr_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_color)];
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_depth);
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&color_attachments)
            .depth_attachment(&depth_attachment);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: extent.width as f32,
            height: extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent,
        };

        if (billboard_mode == BillboardMode::Normal
            || billboard_mode == BillboardMode::ImpostorTrace)
            && self.gi_enabled
            && self.trace_mode == TraceMode::PathTrace
        {
            let path_clear_color = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            };
            let path_area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: path.width,
                    height: path.height,
                },
            };
            let path_viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: path.width as f32,
                height: path.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let path_color_attachments = [
                vk::RenderingAttachmentInfo::default()
                    .image_view(path.raw_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(path_clear_color),
                vk::RenderingAttachmentInfo::default()
                    .image_view(path.surface_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(path_clear_color),
            ];
            let path_depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(path.depth_view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_depth);
            let path_rendering_info = vk::RenderingInfo::default()
                .render_area(path_area)
                .layer_count(1)
                .color_attachments(&path_color_attachments)
                .depth_attachment(&path_depth_attachment);
            for image in [
                path.raw_image,
                path.surface_image,
                path.reflection_raw_image,
                path.reflection_surface_image,
                path.reflection_fog_image,
            ] {
                barrier_image(
                    dev,
                    cb,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
            }
            dev.cmd_begin_rendering(cb, &path_rendering_info);
            dev.cmd_set_viewport(cb, 0, &[path_viewport]);
            dev.cmd_set_scissor(cb, 0, &[path_area]);
            if let Some(path_pipeline) = self.gfx.world_path_pipeline_ray {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, path_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.pipeline_layout,
                    0,
                    &[gfx_set],
                    &[],
                );
                dev.cmd_bind_vertex_buffers(cb, 0, &[self.scene.world_vb], &[0]);
                dev.cmd_draw(cb, self.scene.shadow_vertex_count, 1, 0, 0);
            }
            dev.cmd_end_rendering(cb);

            barrier_memory(
                dev,
                cb,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            );

            let reflection_color_attachments = [
                vk::RenderingAttachmentInfo::default()
                    .image_view(path.reflection_raw_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(path_clear_color),
                vk::RenderingAttachmentInfo::default()
                    .image_view(path.reflection_surface_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(path_clear_color),
                vk::RenderingAttachmentInfo::default()
                    .image_view(path.reflection_fog_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(path_clear_color),
            ];
            let reflection_depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(path.depth_view)
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            let reflection_rendering_info = vk::RenderingInfo::default()
                .render_area(path_area)
                .layer_count(1)
                .color_attachments(&reflection_color_attachments)
                .depth_attachment(&reflection_depth_attachment);
            dev.cmd_begin_rendering(cb, &reflection_rendering_info);
            dev.cmd_set_viewport(cb, 0, &[path_viewport]);
            dev.cmd_set_scissor(cb, 0, &[path_area]);
            if let Some(path_pipeline) = self.gfx.world_path_reflection_pipeline_ray {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, path_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.pipeline_layout,
                    0,
                    &[gfx_set],
                    &[],
                );
                dev.cmd_bind_vertex_buffers(cb, 0, &[self.scene.world_vb], &[0]);
                dev.cmd_draw(
                    cb,
                    self.scene.world_vertex_count - self.scene.shadow_vertex_count,
                    1,
                    self.scene.shadow_vertex_count,
                    0,
                );
            }
            dev.cmd_end_rendering(cb);

            for image in [
                path.raw_image,
                path.surface_image,
                path.reflection_raw_image,
                path.reflection_surface_image,
                path.reflection_fog_image,
            ] {
                barrier_image(
                    dev,
                    cb,
                    image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
            }

            // Single-frame edge-avoiding a-trous denoiser. Pass 0 estimates the
            // luminance noise and writes scratch A; passes 2/4/8 ping-pong
            // through B and A before the final pass writes the filtered
            // surface. Every transition leaves the source readable by the next
            // pass and the final image readable by world/tonemap shading.
            let denoise_passes = [
                (
                    path.denoise_a_image,
                    path.denoise_a_view,
                    self.gfx.path_denoise_raw_pipeline,
                    1i32,
                ),
                (
                    path.denoise_b_image,
                    path.denoise_b_view,
                    self.gfx.path_denoise_a_pipeline,
                    2,
                ),
                (
                    path.denoise_a_image,
                    path.denoise_a_view,
                    self.gfx.path_denoise_b_pipeline,
                    4,
                ),
                (
                    path.filtered_image,
                    path.filtered_view,
                    self.gfx.path_denoise_a_pipeline,
                    8,
                ),
            ];
            for (target_image, target_view, pipeline, step) in denoise_passes {
                barrier_image(
                    dev,
                    cb,
                    target_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
                let denoise_color_attachments = [vk::RenderingAttachmentInfo::default()
                    .image_view(target_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(path_clear_color)];
                let denoise_rendering_info = vk::RenderingInfo::default()
                    .render_area(path_area)
                    .layer_count(1)
                    .color_attachments(&denoise_color_attachments);
                dev.cmd_begin_rendering(cb, &denoise_rendering_info);
                dev.cmd_set_viewport(cb, 0, &[path_viewport]);
                dev.cmd_set_scissor(cb, 0, &[path_area]);
                if let Some(pipeline) = pipeline {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.gfx.pipeline_layout,
                        0,
                        &[gfx_set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cb,
                        self.gfx.pipeline_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&step),
                    );
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                }
                dev.cmd_end_rendering(cb);
                barrier_image(
                    dev,
                    cb,
                    target_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
            }

            // The same four spatial scales denoise the quarter-resolution
            // reflected-hit indirect buffer, reusing scratch A/B after the
            // primary filter has finished. Its input and surface bindings are
            // the reflection variants compiled above.
            let reflection_denoise_passes = [
                (
                    path.denoise_a_image,
                    path.denoise_a_view,
                    self.gfx.path_denoise_reflection_raw_pipeline,
                    1i32,
                ),
                (
                    path.denoise_b_image,
                    path.denoise_b_view,
                    self.gfx.path_denoise_reflection_a_pipeline,
                    2,
                ),
                (
                    path.denoise_a_image,
                    path.denoise_a_view,
                    self.gfx.path_denoise_reflection_b_pipeline,
                    4,
                ),
                (
                    path.reflection_filtered_image,
                    path.reflection_filtered_view,
                    self.gfx.path_denoise_reflection_a_pipeline,
                    8,
                ),
            ];
            for (target_image, target_view, pipeline, step) in reflection_denoise_passes {
                barrier_image(
                    dev,
                    cb,
                    target_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                );
                let reflection_denoise_attachments = [vk::RenderingAttachmentInfo::default()
                    .image_view(target_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(path_clear_color)];
                let reflection_denoise_info = vk::RenderingInfo::default()
                    .render_area(path_area)
                    .layer_count(1)
                    .color_attachments(&reflection_denoise_attachments);
                dev.cmd_begin_rendering(cb, &reflection_denoise_info);
                dev.cmd_set_viewport(cb, 0, &[path_viewport]);
                dev.cmd_set_scissor(cb, 0, &[path_area]);
                if let Some(pipeline) = pipeline {
                    dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                    dev.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.gfx.pipeline_layout,
                        0,
                        &[gfx_set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cb,
                        self.gfx.pipeline_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        bytemuck::bytes_of(&step),
                    );
                    dev.cmd_draw(cb, 3, 1, 0, 0);
                }
                dev.cmd_end_rendering(cb);
                barrier_image(
                    dev,
                    cb,
                    target_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                );
            }
        }

        barrier_image(
            dev,
            cb,
            hdr_image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );

        dev.cmd_begin_rendering(cb, &rendering_info);
        dev.cmd_set_viewport(cb, 0, &[viewport]);
        dev.cmd_set_scissor(cb, 0, &[scissor]);

        dev.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::GRAPHICS,
            self.gfx.pipeline_layout,
            0,
            &[gfx_set],
            &[],
        );

        // Sky first (no depth test / write).
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.gfx.sky_pipeline);
        dev.cmd_draw(cb, 3, 1, 0, 0);

        let billboard_pipeline = if billboard_mode == BillboardMode::ImpostorLit
            && self.trace_mode.uses_ray_query()
        {
            self.gfx
                .billboard_pipeline_ray
                .unwrap_or(self.gfx.billboard_pipeline)
        } else if billboard_mode == BillboardMode::ImpostorLit {
            self.gfx.billboard_pipeline
        } else {
            self.gfx.billboard_pipeline_unlit
        };
        let water_vertex_count = self.scene.world_vertex_count - self.scene.shadow_vertex_count;
        let mut drew_water_gbuffer = false;
        if billboard_mode == BillboardMode::ImpostorTrace {
            // Fullscreen debug trace with the same non-aligned view lookup,
            // reprojection, and hit shading used by water reflections.
            let trace_pipeline = if self.trace_mode.uses_ray_query() {
                self.gfx
                    .impostor_trace_pipeline_ray
                    .unwrap_or(self.gfx.impostor_trace_pipeline)
            } else {
                self.gfx.impostor_trace_pipeline
            };
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, trace_pipeline);
            dev.cmd_draw(cb, 3, 1, 0, 0);
            dev.cmd_end_rendering(cb);
        } else if billboard_mode != BillboardMode::Normal {
            // Debug view: draw each metacube's selected cube-direction view as
            // a billboard quad (color/depth from the BC1/BC4 atlases). No DDA,
            // no terrain vertex buffer, and no actual-world GI or shadows.
            let count = self.billboards.counts[frame_slot];
            if count > 0 {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, billboard_pipeline);
                dev.cmd_bind_vertex_buffers(cb, 0, &[self.billboards.buffers[frame_slot]], &[0]);
                dev.cmd_draw(cb, count, 1, 0, 0);
            }
            dev.cmd_end_rendering(cb);
        } else {
            let (opaque_pipeline, water_pipeline) = if self.trace_mode == TraceMode::ImpostorAll {
                let fast = self.gi_enabled
                    && self.sunlight_mode.uses_csm()
                    && !self.reflection_dda_debug;
                if fast {
                    (self.gfx.world_opaque_ix_fast, self.gfx.world_water_ix_fast)
                } else {
                    (self.gfx.world_opaque_ix, self.gfx.world_water_ix)
                }
            } else {
                (
                    self.gfx
                        .world_pipeline_ray
                        .unwrap_or(self.gfx.world_opaque_ix),
                    self.gfx.world_water_ray.unwrap_or(self.gfx.world_water_ix),
                )
            };
            dev.cmd_bind_vertex_buffers(cb, 0, &[self.scene.world_vb], &[0]);
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, opaque_pipeline);
            dev.cmd_draw(cb, self.scene.shadow_vertex_count, 1, 0, 0);
            if matches!(
                self.probe_debug_mode,
                ProbeDebugMode::Spheres | ProbeDebugMode::SpheresAndLinks
            ) {
                dev.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.probe_pipeline,
                );
                dev.cmd_draw(
                    cb,
                    PROBE_SPHERE_VERTEX_COUNT,
                    (GI_WX * GI_WY * GI_STORAGE_WZ) as u32,
                    0,
                    0,
                );
            }
            if self.probe_debug_mode == ProbeDebugMode::SpheresAndLinks
                && self.gi.surfel_table.is_some()
            {
                dev.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.surfel_link_pipeline,
                );
                dev.cmd_draw(cb, 4, GI_SURFEL_TABLE_SIZE, 0, 0);
            }
            if self.probe_debug_mode == ProbeDebugMode::Surfels
                && self.gi_enabled
                && self.trace_mode == TraceMode::SurfelRadiance
            {
                dev.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.surfel_debug_pipeline,
                );
                dev.cmd_draw(cb, 6, SURFEL_RADIANCE_CAPACITY, 0, 0);
            }
            dev.cmd_end_rendering(cb);

            if water_vertex_count > 0 {
                // The water-only pass renders surface shading into its own
                // gbuffer targets, depth-tested read-only against the opaque
                // world depth. The final post-process composites both gbuffers.
                barrier_image(
                    dev,
                    cb,
                    depth_image,
                    vk::ImageAspectFlags::DEPTH,
                    vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::SHADER_READ,
                );
                for image in [water.normal_image, water.depth_image] {
                    barrier_image(
                        dev,
                        cb,
                        image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_READ,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_READ
                            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    );
                }
                let water_clear = vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 0.0],
                    },
                };
                let water_gbuffer_attachments = [
                    vk::RenderingAttachmentInfo::default()
                        .image_view(water.normal_view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(water_clear),
                    vk::RenderingAttachmentInfo::default()
                        .image_view(water.depth_view)
                        .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .load_op(vk::AttachmentLoadOp::CLEAR)
                        .store_op(vk::AttachmentStoreOp::STORE)
                        .clear_value(water_clear),
                ];
                let water_depth_attachment = vk::RenderingAttachmentInfo::default()
                    .image_view(depth_view)
                    .image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE);
                let water_rendering_info = vk::RenderingInfo::default()
                    .render_area(render_area)
                    .layer_count(1)
                    .color_attachments(&water_gbuffer_attachments)
                    .depth_attachment(&water_depth_attachment);
                dev.cmd_begin_rendering(cb, &water_rendering_info);
                dev.cmd_set_viewport(cb, 0, &[viewport]);
                dev.cmd_set_scissor(cb, 0, &[scissor]);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.pipeline_layout,
                    0,
                    &[gfx_set],
                    &[],
                );
                dev.cmd_bind_vertex_buffers(cb, 0, &[self.scene.world_vb], &[0]);
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, water_pipeline);
                dev.cmd_draw(cb, water_vertex_count, 1, self.scene.shadow_vertex_count, 0);
                dev.cmd_end_rendering(cb);

                for image in [water.normal_image, water.depth_image] {
                    barrier_image(
                        dev,
                        cb,
                        image,
                        vk::ImageAspectFlags::COLOR,
                        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                        vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        vk::AccessFlags2::SHADER_READ,
                    );
                }
                drew_water_gbuffer = true;
            }
        }

        barrier_image(
            dev,
            cb,
            hdr_image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );

        let depth_layout_before_tonemap = if drew_water_gbuffer {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
        };
        barrier_image(
            dev,
            cb,
            depth_image,
            vk::ImageAspectFlags::DEPTH,
            depth_layout_before_tonemap,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::SHADER_READ,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
        );

        if billboard_mode == BillboardMode::Normal
            && self.gi_enabled
            && self.trace_mode == TraceMode::PathTrace
        {
            let fog_area = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: path.width,
                    height: path.height,
                },
            };
            let fog_viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: path.width as f32,
                height: path.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let fog_clear = vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            };
            let fog_color_attachments = [vk::RenderingAttachmentInfo::default()
                .image_view(path.fog_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(fog_clear)];
            let fog_rendering_info = vk::RenderingInfo::default()
                .render_area(fog_area)
                .layer_count(1)
                .color_attachments(&fog_color_attachments);
            barrier_image(
                dev,
                cb,
                path.fog_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            );
            dev.cmd_begin_rendering(cb, &fog_rendering_info);
            dev.cmd_set_viewport(cb, 0, &[fog_viewport]);
            dev.cmd_set_scissor(cb, 0, &[fog_area]);
            if let Some(fog_pipeline) = self.gfx.path_fog_pipeline {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, fog_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.pipeline_layout,
                    0,
                    &[gfx_set],
                    &[],
                );
                dev.cmd_draw(cb, 3, 1, 0, 0);
            }
            dev.cmd_end_rendering(cb);
            barrier_image(
                dev,
                cb,
                path.fog_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ,
            );
        }

        let final_color_attachments = [vk::RenderingAttachmentInfo::default()
            .image_view(color_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_color)];
        let final_rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(&final_color_attachments);
        dev.cmd_begin_rendering(cb, &final_rendering_info);
        dev.cmd_set_viewport(cb, 0, &[viewport]);
        dev.cmd_set_scissor(cb, 0, &[scissor]);
        let tonemap_pipeline = if self.trace_mode == TraceMode::PathTrace {
            self.gfx
                .tonemap_pipeline_path
                .or(self.gfx.tonemap_pipeline_ray)
                .unwrap_or(self.gfx.tonemap_pipeline_ix)
        } else if self.trace_mode.uses_ray_query() {
            self.gfx
                .tonemap_pipeline_ray
                .unwrap_or(self.gfx.tonemap_pipeline_ix)
        } else {
            self.gfx.tonemap_pipeline_ix
        };
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, tonemap_pipeline);
        dev.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::GRAPHICS,
            self.gfx.pipeline_layout,
            0,
            &[gfx_set],
            &[],
        );
        dev.cmd_draw(cb, 3, 1, 0, 0);

        if let Some(hud) = &self.hud {
            let count = hud.counts[frame_slot];
            if count > 0 {
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, self.gfx.hud_pipeline);
                dev.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.gfx.pipeline_layout,
                    0,
                    &[gfx_set],
                    &[],
                );
                dev.cmd_bind_vertex_buffers(cb, 0, &[hud.buffers[frame_slot]], &[0]);
                dev.cmd_draw(cb, count, 1, 0, 0);
            }
        }
        dev.cmd_end_rendering(cb);

        barrier_image(
            dev,
            cb,
            depth_image,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::FRAGMENT_SHADER,
            vk::AccessFlags2::SHADER_READ,
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
        );
    }

    unsafe fn recreate_swapchain(&mut self) -> Result<(), String> {
        vk_try!(self.core.device.device_wait_idle(), "wait idle for resize");
        let old_format = self
            .swapchain
            .as_ref()
            .ok_or("window renderer has no swapchain")?
            .format;
        if let Some(mut old_swapchain) = self.swapchain.take() {
            old_swapchain.destroy(&self.core);
        }
        let new_swapchain = create_swapchain(
            &self.core,
            self.requested_width.max(1),
            self.requested_height.max(1),
            self.vsync,
        )?;
        if new_swapchain.format != old_format {
            return Err(format!(
                "surface format changed on resize ({:?} -> {:?}); restart the application",
                old_format, new_swapchain.format
            ));
        }
        write_target_gfx_descriptors(
            &self.core.device,
            self.core.sampler,
            self.core.linear_sampler,
            &self.gfx.sets,
            new_swapchain.hdr_view,
            new_swapchain.depth_view,
            new_swapchain.water.normal_view,
            new_swapchain.water.depth_view,
            new_swapchain.path.filtered_view,
            new_swapchain.path.raw_view,
            new_swapchain.path.surface_view,
            new_swapchain.path.denoise_a_view,
            new_swapchain.path.denoise_b_view,
            new_swapchain.path.reflection_filtered_view,
            new_swapchain.path.reflection_raw_view,
            new_swapchain.path.reflection_surface_view,
            new_swapchain.path.reflection_fog_view,
            new_swapchain.path.fog_view,
        );
        self.swapchain = Some(new_swapchain);
        self.swapchain_dirty = false;
        Ok(())
    }

    /// Renders one frame. `eye`, `yaw` and `pitch` are the first-person camera.
    pub fn render(&mut self, eye: Vec3, yaw: f32, pitch: f32) -> Result<(), String> {
        unsafe {
            self.refresh_surfel_table()?;
        }
        self.camera_underwater = self.camera_water.contains(eye);
        if self.headless.is_some() {
            unsafe { self.render_headless(eye, yaw, pitch) }
        } else {
            unsafe { self.render_window(eye, yaw, pitch) }
        }
    }

    fn surfel_links_active(&self) -> bool {
        self.gi_enabled
            && self.gi_mode == GiInterpolationMode::Surfel
            && matches!(self.trace_mode, TraceMode::JTrace | TraceMode::Raycast)
    }

    unsafe fn write_surfel_binding(&self, buffer: vk::Buffer) {
        let device = &self.core.device;
        for frame in 0..MAX_FRAMES_IN_FLIGHT {
            for front in 0..2 {
                for set in [self.gi.compute_sets[frame][front], self.gfx.sets[frame][front]] {
                    write_buffer_descriptor(
                        device,
                        set,
                        31,
                        vk::DescriptorType::STORAGE_BUFFER,
                        buffer,
                        0,
                        vk::WHOLE_SIZE,
                    );
                }
            }
        }
    }

    /// Allocates the fixed surfel table only while surfel interpolation really
    /// uses it, and releases it again when the selected mode stops using it.
    unsafe fn refresh_surfel_table(&mut self) -> Result<(), String> {
        let active = self.surfel_links_active();
        if active == self.gi.surfel_table.is_some() {
            return Ok(());
        }
        vk_try!(
            self.core.device.device_wait_idle(),
            "wait for surfel mode change"
        );
        if active {
            let (buffer, memory) = self.core.create_buffer(
                GI_SURFEL_TABLE_BYTES,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            let clear = self.core.one_time(|device, cb| {
                device.cmd_fill_buffer(cb, buffer, 0, GI_SURFEL_TABLE_BYTES, 0);
                barrier_memory(
                    device,
                    cb,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                );
            });
            if let Err(e) = clear {
                destroy_buffer(&self.core.device, buffer, memory);
                return Err(e);
            }
            self.write_surfel_binding(buffer);
            self.gi.surfel_table = Some(SurfelTable { buffer, memory });
            println!(
                "surfel index: allocated {} MiB",
                GI_SURFEL_TABLE_BYTES / (1024 * 1024)
            );
        } else if let Some(table) = self.gi.surfel_table.take() {
            self.write_surfel_binding(self.scene.chunk_buffer);
            destroy_buffer(&self.core.device, table.buffer, table.memory);
            println!("surfel index: released");
        }
        Ok(())
    }

    unsafe fn update_hud(
        &mut self,
        frame_slot: usize,
        extent: vk::Extent2D,
        eye: Vec3,
        yaw: f32,
        pitch: f32,
    ) {
        self.fps_window_frames = self.fps_window_frames.saturating_add(1);
        let now = std::time::Instant::now();
        let elapsed = now.duration_since(self.fps_window_start).as_secs_f32();
        if elapsed >= 0.25 {
            self.fps_display = self.fps_window_frames as f32 / elapsed;
            self.fps_window_frames = 0;
            self.fps_window_start = now;
        }
        let lines = hud_lines(
            eye,
            yaw,
            pitch,
            self.lighting_mode(),
            self.trace_mode,
            self.ix_style_gi_weighting,
            self.probe_spheres_visible(),
            self.billboard_mode,
            self.vsync,
            self.sunlight_mode,
            self.fps_display,
            self.impostor_view_count,
            self.impostor.completed_cubes,
            self.impostor.nonempty_cubes,
        );
        let verts = hud_vertices(&lines, extent);
        let count = verts.len().min(MAX_HUD_VERTICES);
        let Some(hud) = self.hud.as_mut() else {
            return;
        };
        if count > 0 {
            std::ptr::copy_nonoverlapping(verts.as_ptr(), hud.ptrs[frame_slot], count);
        }
        hud.counts[frame_slot] = count as u32;
    }

    unsafe fn render_window(&mut self, eye: Vec3, yaw: f32, pitch: f32) -> Result<(), String> {
        if self.requested_width == 0 || self.requested_height == 0 {
            return Ok(());
        }
        if self.swapchain_dirty {
            self.recreate_swapchain()?;
        }
        self.advance_impostor_generation()?;
        self.poll_gi_progress()?;
        let sc = self
            .swapchain
            .as_ref()
            .ok_or("window renderer has no swapchain")?;
        let swapchain_extent = sc.extent;
        let swapchain_handle = sc.handle;
        let surface_format = sc.format;
        let screenshot_supported = sc.screenshot_supported;

        let frame = self.frame;
        let fence = self.in_flight[frame];
        let cb = self.command_buffers[frame];

        vk_try!(
            self.core.device.wait_for_fences(&[fence], true, u64::MAX),
            "wait for frame fence"
        );

        let acquire = {
            let loader = self
                .core
                .swapchain_loader
                .as_ref()
                .ok_or("window renderer has no swapchain loader")?;
            loader.acquire_next_image(
                swapchain_handle,
                u64::MAX,
                self.image_available[frame],
                vk::Fence::null(),
            )
        };
        let (image_index, image_suboptimal) = match acquire {
            Ok(v) => v,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.swapchain_dirty = true;
                return Ok(());
            }
            Err(e) => return Err(format!("acquire swapchain image: {e:?}")),
        };
        let image_index = image_index as usize;

        vk_try!(self.core.device.reset_fences(&[fence]), "reset frame fence");
        vk_try!(
            self.core
                .device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()),
            "reset frame command buffer"
        );

        // Update this frame slot's UBO now that its previous GPU work has finished.
        let aspect = swapchain_extent.width as f32 / swapchain_extent.height.max(1) as f32;
        let cascades = compute_csm_cascades(eye);
        let gi_active = self.gi_enabled
            && (self.impostor.done || !self.trace_mode.uses_probe_gi());
        let mut ubo = SceneUbo::new(
            eye,
            yaw,
            pitch,
            aspect,
            self.active_views(),
            gi_active,
            self.trace_mode,
            &cascades,
            self.sunlight_mode,
        );
        ubo.gi_params[3] = if self.reflection_dda_debug { 1.0 } else { 0.0 };
        ubo.shadow_params[2] = if self.billboard_mode == BillboardMode::ImpostorLit {
            1.0
        } else {
            0.0
        };
        ubo.shadow_params[3] = self.impostor_view_count as f32;
        ubo.dims[3] = swapchain_extent.width as i32;
        ubo.water_params = [
            self.camera_underwater as u8 as f32,
            (self.billboard_mode == BillboardMode::Normal
                && self.scene.world_vertex_count > self.scene.shadow_vertex_count) as u8
                as f32,
            self.uses_unweighted_probe_lookup() as u8 as f32,
            swapchain_extent.height as f32,
        ];
        ubo.surfel_params[0] = (self.gi_mode == GiInterpolationMode::Surfel) as u8 as f32;
        ubo.surfel_params[1] = (self.gi_mode == GiInterpolationMode::ChebyshevNormals) as u8 as f32;
        // PATH may read the probe field only after the background solve has
        // published a complete, graphics-idle generation. During the batched
        // initial solve the compute queue rewrites both history sets.
        ubo.surfel_params[2] = (self.trace_mode == TraceMode::PathTrace
            && self.gi_enabled
            && self.gi_converged) as u8 as f32;
        ubo.surfel_params[3] = if self.gi_enabled && self.trace_mode == TraceMode::SurfelRadiance {
            if self.surfel_ready {
                2.0
            } else {
                1.0
            }
        } else {
            0.0
        };
        std::ptr::write(self.scene.scene_ptrs[frame], ubo);
        self.gi.pending_ubo = ubo;
        self.cascade_vps = cascades.vps;
        if matches!(
            self.billboard_mode,
            BillboardMode::Impostor | BillboardMode::ImpostorLit
        ) {
            self.update_billboards(eye, frame);
        }
        self.update_hud(frame, swapchain_extent, eye, yaw, pitch);

        let shot = self.pending_screenshot.clone();
        if shot.is_some() && !screenshot_supported {
            return Err(
                "swapchain images do not support readback on this device; use --headless"
                    .to_string(),
            );
        }
        let (shot_buffer, shot_memory) = if shot.is_some() {
            let (b, m) =
                self.create_readback_buffer(swapchain_extent.width, swapchain_extent.height)?;
            (Some(b), Some(m))
        } else {
            (None, None)
        };

        let (
            color_image,
            color_view,
            depth_view,
            depth_image,
            hdr_image,
            hdr_view,
            water_handles,
            path_handles,
            render_finished,
        ) = {
            let sc = self.swapchain.as_ref().unwrap();
            (
                sc.images[image_index],
                sc.views[image_index],
                sc.depth_view,
                sc.depth_image,
                sc.hdr_image,
                sc.hdr_view,
                sc.water.handles(),
                sc.path.handles(),
                sc.render_finished[image_index],
            )
        };

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        vk_try!(
            self.core.device.begin_command_buffer(cb, &begin),
            "begin frame command buffer"
        );

        let dev_owned = self.core.device.clone();
        let dev = &dev_owned;
        // Billboard debug view replaces all lit shading: do not spend any
        // frames updating GI history or the shadow maps while it is active.
        let shadow_pass_paused = self.billboard_mode == BillboardMode::Impostor;
        if self.sunlight_mode.uses_csm() && !shadow_pass_paused {
            self.record_shadow_pass(cb, frame);
        }

        // Acquire the swapchain image (discard old content).
        barrier_image(
            dev,
            cb,
            color_image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );

        let gfx_set = self.gfx.sets[frame][self.gi_front];
        self.record_final_graphics(
            cb,
            color_view,
            depth_view,
            depth_image,
            hdr_image,
            hdr_view,
            water_handles,
            path_handles,
            swapchain_extent,
            gfx_set,
            self.billboard_mode,
            frame,
        );

        if let (Some(buffer), Some(_)) = (shot_buffer, shot_memory) {
            barrier_image(
                dev,
                cb,
                color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            let region = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: swapchain_extent.width,
                    height: swapchain_extent.height,
                    depth: 1,
                },
            };
            dev.cmd_copy_image_to_buffer(
                cb,
                color_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
            barrier_image(
                dev,
                cb,
                color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            );
        } else {
            barrier_image(
                dev,
                cb,
                color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            );
        }

        vk_try!(dev.end_command_buffer(cb), "end frame command buffer");

        let mut wait_semaphores = vec![self.image_available[frame]];
        let mut wait_stages = vec![vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
        if self.gi.result_ready {
            wait_semaphores.push(self.gi.gi_done_semaphore);
            wait_stages.push(vk::PipelineStageFlags::FRAGMENT_SHADER);
        }
        let mut signal_semaphores = vec![render_finished];
        let schedule_progress = self.gi_progress_wanted();
        if schedule_progress && self.gi_progress_needs_render_wait() {
            signal_semaphores.push(self.gi.render_done_semaphore);
        }
        let submit_command_buffers = [cb];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&submit_command_buffers)
            .signal_semaphores(&signal_semaphores);
        vk_try!(
            self.core
                .device
                .queue_submit(self.core.queue, &[submit], fence),
            "submit frame"
        );
        if self.gi.result_ready {
            self.gi.result_ready = false;
        }
        if schedule_progress {
            self.schedule_gi_progress()?;
        }

        let swapchains = [swapchain_handle];
        let image_indices = [image_index as u32];
        let present_wait_semaphores = [render_finished];
        let present = vk::PresentInfoKHR::default()
            .wait_semaphores(&present_wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        let present_result = self
            .core
            .swapchain_loader
            .as_ref()
            .ok_or("window renderer has no swapchain loader")?
            .queue_present(self.core.queue, &present);
        match present_result {
            Ok(suboptimal) => {
                if suboptimal || image_suboptimal {
                    self.swapchain_dirty = true;
                }
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.swapchain_dirty = true;
            }
            Err(e) => return Err(format!("present: {e:?}")),
        }

        self.frame = (frame + 1) % MAX_FRAMES_IN_FLIGHT;

        if let Some(path) = shot {
            vk_try!(
                self.core.device.wait_for_fences(&[fence], true, u64::MAX),
                "wait for screenshot frame"
            );
            let save_result = self.save_readback_buffer(
                shot_buffer.unwrap(),
                shot_memory.unwrap(),
                swapchain_extent.width,
                swapchain_extent.height,
                surface_format,
                &path,
            );
            destroy_buffer(dev, shot_buffer.unwrap(), shot_memory.unwrap());
            self.pending_screenshot = None;
            save_result?;
            println!("saved screenshot: {}", path.display());
        }
        Ok(())
    }

    unsafe fn render_headless(&mut self, eye: Vec3, yaw: f32, pitch: f32) -> Result<(), String> {
        self.advance_impostor_generation()?;
        self.poll_gi_progress()?;
        let target = self
            .headless
            .as_ref()
            .ok_or("headless renderer has no offscreen target")?;
        let width = target.width;
        let height = target.height;
        let color_image = target.color_image;
        let color_view = target.color_view;
        let depth_view = target.depth_view;
        let depth_image = target.depth_image;
        let hdr_image = target.hdr_image;
        let hdr_view = target.hdr_view;
        let water_handles = target.water.handles();
        let path_handles = target.path.handles();
        let extent = vk::Extent2D { width, height };

        let frame_slot = 0usize;
        let fence = self.in_flight[frame_slot];
        let cb = self.command_buffers[frame_slot];

        vk_try!(
            self.core.device.wait_for_fences(&[fence], true, u64::MAX),
            "wait for headless frame fence"
        );
        vk_try!(
            self.core.device.reset_fences(&[fence]),
            "reset headless fence"
        );
        vk_try!(
            self.core
                .device
                .reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()),
            "reset headless command buffer"
        );

        let aspect = width as f32 / height.max(1) as f32;
        let cascades = compute_csm_cascades(eye);
        let gi_active = self.gi_enabled
            && (self.impostor.done || !self.trace_mode.uses_probe_gi());
        let mut ubo = SceneUbo::new(
            eye,
            yaw,
            pitch,
            aspect,
            self.active_views(),
            gi_active,
            self.trace_mode,
            &cascades,
            self.sunlight_mode,
        );
        ubo.gi_params[3] = if self.reflection_dda_debug { 1.0 } else { 0.0 };
        ubo.shadow_params[2] = if self.billboard_mode == BillboardMode::ImpostorLit {
            1.0
        } else {
            0.0
        };
        ubo.shadow_params[3] = self.impostor_view_count as f32;
        ubo.dims[3] = width as i32;
        ubo.water_params = [
            self.camera_underwater as u8 as f32,
            (self.billboard_mode == BillboardMode::Normal
                && self.scene.world_vertex_count > self.scene.shadow_vertex_count) as u8
                as f32,
            self.uses_unweighted_probe_lookup() as u8 as f32,
            height as f32,
        ];
        ubo.surfel_params[0] = (self.gi_mode == GiInterpolationMode::Surfel) as u8 as f32;
        ubo.surfel_params[1] = (self.gi_mode == GiInterpolationMode::ChebyshevNormals) as u8 as f32;
        // PATH may read the probe field only after the background solve has
        // published a complete, graphics-idle generation. During the batched
        // initial solve the compute queue rewrites both history sets.
        ubo.surfel_params[2] = (self.trace_mode == TraceMode::PathTrace
            && self.gi_enabled
            && self.gi_converged) as u8 as f32;
        ubo.surfel_params[3] = if self.gi_enabled && self.trace_mode == TraceMode::SurfelRadiance {
            if self.surfel_ready {
                2.0
            } else {
                1.0
            }
        } else {
            0.0
        };
        std::ptr::write(self.scene.scene_ptrs[frame_slot], ubo);
        self.gi.pending_ubo = ubo;
        self.cascade_vps = cascades.vps;
        if matches!(
            self.billboard_mode,
            BillboardMode::Impostor | BillboardMode::ImpostorLit
        ) {
            self.update_billboards(eye, frame_slot);
        }

        let shot = self.pending_screenshot.clone();
        let (shot_buffer, shot_memory) = if shot.is_some() {
            let (b, m) = self.create_readback_buffer(width, height)?;
            (Some(b), Some(m))
        } else {
            (None, None)
        };

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        vk_try!(
            self.core.device.begin_command_buffer(cb, &begin),
            "begin headless command buffer"
        );
        let dev_owned = self.core.device.clone();
        let dev = &dev_owned;

        let shadow_pass_paused = self.billboard_mode == BillboardMode::Impostor;
        if self.sunlight_mode.uses_csm() && !shadow_pass_paused {
            self.record_shadow_pass(cb, frame_slot);
        }

        barrier_image(
            dev,
            cb,
            color_image,
            vk::ImageAspectFlags::COLOR,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::PipelineStageFlags2::TOP_OF_PIPE,
            vk::AccessFlags2::NONE,
            vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
        );

        let gfx_set = self.gfx.sets[frame_slot][self.gi_front];
        self.record_final_graphics(
            cb,
            color_view,
            depth_view,
            depth_image,
            hdr_image,
            hdr_view,
            water_handles,
            path_handles,
            extent,
            gfx_set,
            self.billboard_mode,
            frame_slot,
        );

        if let (Some(buffer), Some(_)) = (shot_buffer, shot_memory) {
            barrier_image(
                dev,
                cb,
                color_image,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            );
            let region = vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
            };
            dev.cmd_copy_image_to_buffer(
                cb,
                color_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &[region],
            );
        }

        vk_try!(dev.end_command_buffer(cb), "end headless command buffer");
        let submit_command_buffers = [cb];
        let mut wait_semaphores = Vec::new();
        let mut wait_stages = Vec::new();
        if self.gi.result_ready {
            wait_semaphores.push(self.gi.gi_done_semaphore);
            wait_stages.push(vk::PipelineStageFlags::FRAGMENT_SHADER);
        }
        let mut signal_semaphores = Vec::new();
        let schedule_progress = self.gi_progress_wanted();
        if schedule_progress && self.gi_progress_needs_render_wait() {
            signal_semaphores.push(self.gi.render_done_semaphore);
        }
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&submit_command_buffers)
            .signal_semaphores(&signal_semaphores);
        vk_try!(
            self.core
                .device
                .queue_submit(self.core.queue, &[submit], fence),
            "submit headless frame"
        );
        if self.gi.result_ready {
            self.gi.result_ready = false;
        }
        if schedule_progress {
            self.schedule_gi_progress()?;
        }
        vk_try!(
            self.core.device.wait_for_fences(&[fence], true, u64::MAX),
            "wait for headless frame"
        );

        if let Some(path) = shot {
            let save_result = self.save_readback_buffer(
                shot_buffer.unwrap(),
                shot_memory.unwrap(),
                width,
                height,
                vk::Format::R8G8B8A8_UNORM,
                &path,
            );
            destroy_buffer(dev, shot_buffer.unwrap(), shot_memory.unwrap());
            self.pending_screenshot = None;
            save_result?;
            println!("wrote screenshot: {}", path.display());
        }
        Ok(())
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.core.device.device_wait_idle();
            let dev = &self.core.device;

            if let Some(mut swapchain) = self.swapchain.take() {
                swapchain.destroy(&self.core);
            }
            if let Some(target) = self.headless.take() {
                destroy_image(
                    dev,
                    target.color_image,
                    target.color_memory,
                    target.color_view,
                );
                destroy_image(
                    dev,
                    target.depth_image,
                    target.depth_memory,
                    target.depth_view,
                );
                destroy_image(dev, target.hdr_image, target.hdr_memory, target.hdr_view);
                destroy_water_gbuffer(&self.core, &target.water);
                destroy_path_gbuffer(&self.core, &target.path);
            }
            for sem in self.image_available {
                dev.destroy_semaphore(sem, None);
            }
            for fence in self.in_flight {
                dev.destroy_fence(fence, None);
            }

            dev.destroy_pipeline(self.gfx.sky_pipeline, None);
            dev.destroy_pipeline(self.gfx.world_opaque_ix, None);
            dev.destroy_pipeline(self.gfx.world_water_ix, None);
            dev.destroy_pipeline(self.gfx.world_opaque_ix_fast, None);
            dev.destroy_pipeline(self.gfx.world_water_ix_fast, None);
            dev.destroy_pipeline(self.gfx.billboard_pipeline, None);
            dev.destroy_pipeline(self.gfx.billboard_pipeline_unlit, None);
            if let Some(pipeline) = self.gfx.world_pipeline_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gfx.world_water_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gfx.world_path_pipeline_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gfx.world_path_reflection_pipeline_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            for pipeline in [
                self.gfx.path_denoise_raw_pipeline,
                self.gfx.path_denoise_a_pipeline,
                self.gfx.path_denoise_b_pipeline,
                self.gfx.path_denoise_reflection_raw_pipeline,
                self.gfx.path_denoise_reflection_a_pipeline,
                self.gfx.path_denoise_reflection_b_pipeline,
            ]
            .into_iter()
            .flatten()
            {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gfx.path_fog_pipeline {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gfx.billboard_pipeline_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            dev.destroy_pipeline(self.gfx.impostor_trace_pipeline, None);
            if let Some(pipeline) = self.gfx.impostor_trace_pipeline_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            dev.destroy_pipeline(self.gfx.hud_pipeline, None);
            dev.destroy_pipeline(self.gfx.probe_pipeline, None);
            dev.destroy_pipeline(self.gfx.surfel_link_pipeline, None);
            dev.destroy_pipeline(self.gfx.surfel_debug_pipeline, None);
            dev.destroy_pipeline(self.gfx.shadow_pipeline, None);
            dev.destroy_pipeline(self.gfx.tonemap_pipeline_ix, None);
            if let Some(pipeline) = self.gfx.tonemap_pipeline_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gfx.tonemap_pipeline_path {
                dev.destroy_pipeline(pipeline, None);
            }
            dev.destroy_pipeline_layout(self.gfx.pipeline_layout, None);
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                dev.unmap_memory(self.billboards.memories[i]);
                destroy_buffer(dev, self.billboards.buffers[i], self.billboards.memories[i]);
            }
            if let Some(hud) = &self.hud {
                for i in 0..MAX_FRAMES_IN_FLIGHT {
                    dev.unmap_memory(hud.memories[i]);
                    destroy_buffer(dev, hud.buffers[i], hud.memories[i]);
                }
            }

            dev.destroy_pipeline(self.gi.copy_pipeline, None);
            dev.destroy_pipeline(self.gi.update_pipeline, None);
            if let Some(pipeline) = self.gi.update_pipeline_ray {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gi.surfel_pipeline {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gi.surfel_discovery_pipeline {
                dev.destroy_pipeline(pipeline, None);
            }
            if let Some(pipeline) = self.gi.surfel_radiance_pipeline {
                dev.destroy_pipeline(pipeline, None);
            }
            dev.destroy_fence(self.gi.progress_fence, None);
            dev.destroy_command_pool(self.gi.progress_command_pool, None);
            dev.destroy_semaphore(self.gi.render_done_semaphore, None);
            dev.destroy_semaphore(self.gi.gi_done_semaphore, None);
            dev.unmap_memory(self.gi.gi_ubo_memory);
            destroy_buffer(dev, self.gi.gi_ubo_buffer, self.gi.gi_ubo_memory);
            dev.destroy_pipeline_layout(self.gi.pipeline_layout, None);
            for set in 0..2 {
                for img in &self.gi.images[set] {
                    destroy_image(dev, img.image, img.memory, img.view);
                }
            }
            for img in &self.gi.moments {
                destroy_image(dev, img.image, img.memory, img.view);
            }
            for img in &self.gi.normals {
                destroy_image(dev, img.image, img.memory, img.view);
            }
            if let Some(table) = self.gi.surfel_table {
                destroy_buffer(dev, table.buffer, table.memory);
            }
            if let Some(field) = &self.gi.surfel_field {
                for side in 0..2 { // side is the ping-pong buffer index (0 or 1)
                    destroy_buffer(
                        dev,
                        field.records_buffers[side],
                        field.records_memories[side],
                    );
                    destroy_buffer(dev, field.grid_buffers[side], field.grid_memories[side]);
                }
            }
            dev.destroy_pipeline(self.impostor.impostor_pipeline, None);
            dev.destroy_pipeline(self.impostor.compress_pipeline, None);
            dev.destroy_pipeline_layout(self.impostor.impostor_pipeline_layout, None);
            dev.destroy_pipeline_layout(self.impostor.compress_pipeline_layout, None);
            dev.destroy_descriptor_set_layout(self.impostor.impostor_set_layout, None);
            dev.destroy_descriptor_set_layout(self.impostor.compress_set_layout, None);
            destroy_image(
                dev,
                self.impostor.target_color_image,
                self.impostor.target_color_memory,
                self.impostor.target_color_view,
            );
            destroy_image(
                dev,
                self.impostor.target_depth_image,
                self.impostor.target_depth_memory,
                self.impostor.target_depth_view,
            );
            destroy_image(
                dev,
                self.impostor.target_normal_image,
                self.impostor.target_normal_memory,
                self.impostor.target_normal_view,
            );
            destroy_image(
                dev,
                self.impostor.target_hw_depth_image,
                self.impostor.target_hw_depth_memory,
                self.impostor.target_hw_depth_view,
            );
            destroy_image(
                dev,
                self.impostor.bc1_image,
                self.impostor.bc1_memory,
                self.impostor.bc1_view,
            );
            destroy_image(
                dev,
                self.impostor.bc4_image,
                self.impostor.bc4_memory,
                self.impostor.bc4_view,
            );
            destroy_image(
                dev,
                self.impostor.normal_image,
                self.impostor.normal_memory,
                self.impostor.normal_view,
            );
            destroy_buffer(
                dev,
                self.impostor.bc1_buffer,
                self.impostor.bc1_buffer_memory,
            );
            destroy_buffer(
                dev,
                self.impostor.bc4_buffer,
                self.impostor.bc4_buffer_memory,
            );
            destroy_buffer(
                dev,
                self.impostor.normal_buffer,
                self.impostor.normal_buffer_memory,
            );
            destroy_buffer(
                dev,
                self.impostor.impostor_vb,
                self.impostor.impostor_vb_memory,
            );

            if let Some(ray) = &self.scene.ray_scene {
                let accel = ash::khr::acceleration_structure::Device::new(
                    &self.core.instance,
                    &self.core.device,
                );
                accel.destroy_acceleration_structure(ray.acceleration_structure, None);
                accel.destroy_acceleration_structure(ray.blas, None);
                destroy_buffer(dev, ray.acceleration_buffer, ray.acceleration_memory);
                destroy_buffer(dev, ray.blas_buffer, ray.blas_memory);
            }
            destroy_buffer(dev, self.scene.world_vb, self.scene.world_vb_memory);
            destroy_buffer(dev, self.scene.chunk_buffer, self.scene.chunk_memory);
            destroy_buffer(dev, self.scene.voxel_buffer, self.scene.voxel_memory);
            destroy_image(
                dev,
                self.scene.atlas_image,
                self.scene.atlas_memory,
                self.scene.atlas_view,
            );
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                dev.unmap_memory(self.scene.scene_memories[i]);
                destroy_buffer(
                    dev,
                    self.scene.scene_buffers[i],
                    self.scene.scene_memories[i],
                );
            }
            for frame in &self.shadow.frames {
                for view in frame.layer_views {
                    dev.destroy_image_view(view, None);
                }
                destroy_image(dev, frame.image, frame.memory, frame.array_view);
            }
            dev.destroy_sampler(self.shadow.sampler, None);

            dev.destroy_descriptor_pool(self.pool, None);
            dev.destroy_descriptor_set_layout(self.gfx_set_layout, None);
            dev.destroy_descriptor_set_layout(self.compute_set_layout, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gi_sweeps_cover_every_slice() {
        assert_eq!(GI_WZ % GI_SLICES_PER_FRAME, 0);
    }

    #[test]
    fn sunlight_modes_cycle_through_all_three_states() {
        let shadowed = SunlightMode::SunAndShadow;
        assert_eq!(shadowed.label(), "sun+shadow");
        assert_eq!(shadowed.code(), 1.0);
        let sun = shadowed.next();
        assert_eq!(sun.label(), "just sun");
        assert_eq!(sun.code(), 0.5);
        let ambient = sun.next();
        assert_eq!(ambient.label(), "ambient only");
        assert_eq!(ambient.code(), 0.0);
        assert_eq!(ambient.next(), shadowed);
    }

    #[test]
    fn sky_sh_matches_the_sunless_dome() {
        let sky_scale = 0.85f32;
        let zenith = [0.36f32, 0.487529, 0.9].map(|c| {
            let linear = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            linear * sky_scale
        });
        let horizon = [3.08 * sky_scale, 3.14 * sky_scale, 3.2 * sky_scale];
        let ground = [0.055 * sky_scale, 0.075 * sky_scale, 0.11 * sky_scale];
        let sh = sky_sh_coefficients(zenith, horizon, ground);
        // The sky is symmetric around world Y, so only Y00, Y10 and the two
        // Y2m bands that combine into the Y-axis zonal harmonic survive.
        for k in [1usize, 3, 4, 5, 7] {
            assert!(sh[k][0].abs() < 2e-3);
            assert!(sh[k][1].abs() < 2e-3);
            assert!(sh[k][2].abs() < 2e-3);
        }
        fn evaluate(sh: &[[f32; 4]; 9], n: [f32; 3]) -> [f32; 3] {
            let [x, y, z] = n;
            let c0 = 0.28209479177387814;
            let c1 = 0.32573500793527993;
            let mut out = [0.0f32; 3];
            for c in 0..3 {
                let l2 = sh[4][c] * (1.09254843 * x * y)
                    + sh[5][c] * (1.09254843 * y * z)
                    + sh[6][c] * (0.315391565 * (3.0 * z * z - 1.0))
                    + sh[7][c] * (1.09254843 * x * z)
                    + sh[8][c] * (0.546274215 * (x * x - y * y));
                let l1 = sh[1][c] * x + sh[2][c] * y + sh[3][c] * z;
                out[c] = sh[0][c] * c0 + l1 * c1 + l2 * 0.25;
            }
            out
        }
        let up = evaluate(&sh, [0.0, 1.0, 0.0]);
        let horizontal = evaluate(&sh, [0.0, 0.0, 1.0]);
        let down = evaluate(&sh, [0.0, -1.0, 0.0]);
        assert!((up[0] - 0.186).abs() < 0.01);
        assert!((up[1] - 0.267).abs() < 0.01);
        assert!((up[2] - 0.751).abs() < 0.01);
        assert!((horizontal[0] - 0.316).abs() < 0.01);
        assert!((horizontal[1] - 0.365).abs() < 0.01);
        assert!((horizontal[2] - 0.600).abs() < 0.01);
        assert!((down[0] - 0.105).abs() < 0.01);
        assert!((down[1] - 0.122).abs() < 0.01);
        assert!((down[2] - 0.147).abs() < 0.01);
    }
}
