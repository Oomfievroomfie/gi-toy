# gitoy

A small Minecraft-style voxel world and procedural game-world scene in Rust, using **Vulkan 1.3**, **winit**, and progressive probe global illumination. The world is 128 × 48 × 128 voxels, divided into 1536 **GI metacubes** of 8 × 8 × 8 voxels. Four impostor orientation sets — the default 34-view tilted set, the classic 26-view set, a Tammes 16-point set, and a Tammes 32-point set — are rasterized at 32 × 32 and stored as BC1 color, BC4 depth, and BC1 normal texture arrays.

There are five GI trace modes. **IX** (the default) traces every metacube through its impostors. **J-TRACE** and **Raycast** use Vulkan ray queries over the same triangle mesh that CSM renders, with J-TRACE adding deterministic probe-origin jitter. **SURFEL** keeps the Raycast DDGI sweep for probe-field fallback, but shades from a surface radiance cache that is path-traced into sparse surfels. **PATH** is a quarter-resolution path tracer that also sweeps the probe field and uses it to guide path directions. The same modes also drive GI bounce rays, GI shadow rays, and water reflections. The build produces a windowed demo or offscreen headless PNGs.

Lowland voxel air at sea level seeds a water mask that floods sideways and down, never upward. The water surface is a separate flat mesh with Fresnel reflection and depth-based in-scattering; it is not part of the voxel occupancy used by tracing. The generated triangle-mesh scene has its own quarry pond. Water color is composed in the final fullscreen pass from an opaque HDR buffer and a water G-buffer that stores only surface normal and linear camera distance. The water pass has no color or depth write of its own. Probe-mode reflections trace the reflection ray with the selected GI tracer and shade the hit with the current lighting mode; `T` switches to an exact voxel-DDA reference. For underwater reflection segments the in-scatter follows the same exponential extinction as primary underwater rays. PATH uses local, quarter-resolution path-traced estimates for both its primary-view and reflected-view fog.

All intermediate buffers stay linear and unexposed. A single final tonemap pass applies `SCENE_EXPOSURE = 2.0`, then Reinhard `c / (1 + c)`, then `1/2.2` gamma. The windowed HUD is drawn afterward in display space.

![Voxel-world water with default IX-traced Fresnel reflections](docs/water.png)

![Brute-force DDA reflection reference for the same water view](docs/water_reflection_dda.png)

![Voxel world rendered with the default IX GI trace mode](docs/world.png)

## Build and run

Requirements:

- Rust (stable, 2021 edition)
- A Vulkan 1.3 device with dynamic rendering and `synchronization2`
- `glslc` on `PATH` (or set `GLSLC` to its path). `build.rs` compiles the GLSL shaders to SPIR-V at build time.
- Windows for the Win32 window surface; headless mode is also Windows-only in this build
- `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` for J-TRACE, Raycast, SURFEL, and PATH

```powershell
cargo build --release
cargo run --release
```

### Window controls

Click the window to capture the mouse for first-person noclip flight.

| Input | Action |
|---|---|
| Mouse | Look around |
| `W` `A` `S` `D` | Fly relative to the view |
| `Space` / `Shift` | Fly up / down |
| `Ctrl` | Speed boost |
| `X` | Toggle slow camera movement (0.1× translation speed; independent of mouse look) |
| `G` | Cycle lighting: **GI → no GI → GI**. Leaving GI clears probe history; returning restarts accumulation from zero |
| `R` | Reset GI history |
| `V` | Cycle view: **mesh → impostor billboard debug → lit impostor billboard debug → impostor trace debug** |
| `N` | Cycle the active impostor view set: **tilted 34 → Tammes 32 → classic 26 → Tammes 16 → tilted 34**. Resets GI accumulation |
| `B` | Cycle GI trace type: **J-TRACE → Raycast → SURFEL → PATH → IX (all impostors, default) → J-TRACE**. Ray-query modes are skipped when the GPU/driver lacks ray-query support. Clears GI history |
| `K` | Toggle IX-style final GI lookup for J-TRACE and Raycast: skip the Chebyshev/surfel visibility weighting in final shading. GI probe updates are unchanged |
| `L` | Cycle GI interpolation: **pure Chebyshev (default) → surfel + Chebyshev → Chebyshev + normals → pure probe interpolation**. Resets GI accumulation in Raycast/J-TRACE. In SURFEL, `surfel + Chebyshev` selects the L2-SH surfel experiment, `Chebyshev + normals` selects the normal-class-aware PVS, and the other modes scan the full exact list; switching does not reset GI |
| `P` | Cycle probe debug: off → unlit, depth-tested wireframe spheres at every GI probe center → probe spheres plus lines to every linked surfel → published radiance-surfel crosses (normal-coloured, SURFEL mode only) |
| `U` | Toggle vsync: FIFO ↔ uncapped present mode (IMMEDIATE, or MAILBOX fallback); recreates the swapchain |
| `M` | Cycle sunlight mode: **sun+shadow (CSM) → just sun → ambient only** |
| `T` | Toggle water reflections: selected GI tracer ↔ exact voxel-DDA debug reference |
| `F12` | Save a screenshot to `screenshots/gitoy_<time>.png` |
| `Ctrl+C` | Copy the exact camera pose as `X,Y,Z,YAW,PITCH` (also usable with `--camera`) |
| `Ctrl+V` | Paste a comma-separated or HUD-formatted camera pose from the clipboard |
| `Esc` | Release mouse capture only; it never closes the window |

The windowed build draws a bitmap-font debug HUD in the top-left with camera position, yaw/pitch, lighting mode, trace type, view, vsync state, sunlight mode, impostor/GI progress, and frame time.

### Headless mode (offscreen, no window)

```powershell
# 512 frames, the default scenic camera, GI on
.\target\release\gitoy.exe --headless --frames 512 --out target\headless.png

# The billboard debug view (each metacube's selected impostor view)
.\target\release\gitoy.exe --headless --frames 64 --impostor-debug --gi-off --out target\impostors.png

# Custom camera: X,Y,Z,YAW,PITCH in radians
.\target\release\gitoy.exe --headless --frames 512 --width 1280 --height 720 `
  --camera "20,42,106,-0.88,-0.33" --out target\view.png
```

`--headless` and its output, camera, trace, sunlight, view-set, and debug options are rejected without `--headless`. `--trimesh` is accepted in both windowed and headless mode.

| Option | Meaning |
|---|---|
| `--headless` | Do not create a window or Vulkan surface; render to an offscreen image |
| `--out PATH` | PNG to write after the last frame (default `gitoy_headless.png`) |
| `--frames N` | Number of frames to render (default 512) |
| `--width W`, `--height H` | Output size (default 1280 × 720) |
| `--camera X,Y,Z,YAW,PITCH` | Camera eye and look angles in radians (default `20,42,106,-0.88,-0.33`) |
| `--gi-off` | Non-GI fallback: L2 SH sky-dome ambient (sunless) plus selected sunlight mode; no GI accumulation |
| `--impostor-debug` | Draw the billboard debug view |
| `--impostor-lit-debug` | Billboard debug view using rendered impostor normals and current sun shadows |
| `--impostor-trace-debug` | Fullscreen water-style non-aligned impostor/GI trace debug view (`--impostor-gitrace-debug` is an alias) |
| `--trimesh` | Use the generated 848,502-triangle game-world scene instead of the voxel world |
| `--ix` | GI trace type IX: use impostors for every metacube (the default) |
| `--j-trace` | GI trace type J-TRACE: hardware ray queries over the triangle mesh with jittered probe origins |
| `--raycast` | GI trace type Raycast: hardware ray queries over the triangle mesh from probe centers |
| `--surfel-gi` | GI trace type SURFEL: path-traced radiance surfels with moment-free probe-field fallback |
| `--surfel-debug` | Show the radiance-surfel debug overlay (probe debug view 4) |
| `--path-trace` | GI trace type PATH: quarter-resolution path-traced GI with probe-guided sampling (`--pathtrace` is an alias) |
| `--views26` | Use the classic 26-view impostor set (default is the tilted 34-view set) |
| `--views16` | Use the Tammes 16-view impostor set |
| `--views32` | Use the Tammes 32-view impostor set |
| `--csm` | Sunlight mode: sun+shadow (CSM direct-sun shadows, default) |
| `--no-csm` | Sunlight mode: just sun (unshadowed direct sun) |
| `--ambient-only` | Sunlight mode: ambient only; disables direct sun, water glint, reflected direct sun, and the sky sun disc |
| `--reflection-dda-debug` | Water reflection debug reference: trace the voxel reflection direction with exact DDA |
| `-h`, `--help` | Show usage |

Headless mode needs no display and writes deterministic PNGs for automation. Impostor atlases are generated incrementally, at most 32 non-empty metacubes per frame; GI updates wait until every layer is ready. After that, each frame updates 8 of the 64 coarse z slices (both interleaved probe layers per slice), so one GI sweep takes 8 frames and the fixed 16-sweep budget takes 128 update frames. The default 512 frames cover both scenes. While a billboard debug view is active, GI updates stay paused.

### Trimesh test scene

`gitoy --trimesh` or `gitoy --headless --trimesh` replaces the voxel world with a generated triangle-mesh game world. It contains a 640 × 640-cell heightfield (819,200 terrain triangles), 9 hollow timber-and-stone houses (8 regular houses plus one outlying thick-walled variant), 375 low-poly trees, 115 rocks, 21 props, 4 watchtowers, a crenellated curtain wall with a walk-through gatehouse and oblique western extension, a fenced paddock, an open-sided market pavilion, fenced approach-road rail fences, a winding dirt road, a free-standing barrel-vault tunnel north of the gatehouse, a stone-and-timber well, a loaded wooden sled, snow-capped waymarkers, crates and iron-hooped barrels, a striped market canopy with amphorae, a painted cistern, colored wall banners, and a quarry pond with a single water rectangle extending under the surrounding terrain. Sixteen abstract torus rings float over the hills. The total is **848,502 source triangles**.

Every source triangle is clipped against the 8 × 8 × 8 metacube bounds it overlaps, producing 2,676,096 clipped impostor vertices in 543 non-empty metacubes. The visible mesh comes from the triangles, not voxel faces. Terrain, tori, tree canopies, and rocks use smooth vertex normals; boxes, roofs, and roads stay flat-shaded. Closed solids keep their enclosing surfaces (gable roofs have an eave-level ceiling, beams have end caps, and cylinders/cones have end caps) so backface rays do not leak through them. Regular-house foundations also have a second inward-facing stone lining inset by 0.02, which keeps a probe that falls inside the foundation from seeing sky through the outward-only shell. The outlying house at `(80,108)` uses the same interior cavity with 2.598-unit-thick exterior walls and a thicker floor/roof slab as a light-leak test.

The trimesh scene uses the same renderer settings as the voxel world: IX by default, with `--j-trace`, `--raycast`, `--surfel-gi`, or `--path-trace` selecting the corresponding raytraced GI. CSM is the default sunlight mode for both scenes.

![Procedural trimesh game-world scene with GI from runtime-rasterized impostors](docs/trimesh.png)

## Impostor billboard debug view

Press `V` in the window to cycle: mesh → impostor billboard debug → lit impostor billboard debug → impostor trace debug. In headless mode use `--impostor-debug`, `--impostor-lit-debug`, or `--impostor-trace-debug`.

![Impostor billboard debug view](docs/impostor_billboards.png)

For every non-empty 8³ metacube the CPU builds one billboard quad lying in the image plane of the active view-set direction whose normal is closest to the direction toward the camera. The fragment shader:

1. samples that cube's 32 × 32 BC1 color and BC4 depth texels for the selected view,
2. discards empty texels using the BC1 alpha coverage cutout,
3. applies one basic, non-POM displacement step using the depth and the camera angle relative to the view axis,
4. reconstructs the displaced point and writes `gl_FragDepth` so the billboards depth-sort against each other,
5. in the first debug mode uses only simple view-axis lighting (no GI, terrain mesh, or actual world DDA).

The lit billboard mode samples the world-normal impostor atlas at the displaced lookup and lights it with the selected sunlight mode: CSM in sun+shadow, unshadowed sun in just sun, and no direct sun in ambient only. It does not sample GI. The fourth mode is a fullscreen impostor/GI trace debug view: each camera ray follows the non-aligned water-reflection path with the current trace mode, optional PATH indirect buffer, and the `T` DDA override.

The remaining cracks between neighboring billboards are inherent to the coarse 32 × 32, 16/26/32/34-view impostor approximation. No conservative rasterization, dilation, or world expansion is used.

## How it works

### 1. World generation

- The voxel world is 128 × 48 × 128 voxels, divided into 16 × 6 × 16 metacubes of 8³ voxels.
- 3D Perlin noise (`src/noise.rs`) drives continental shape, hills, ridges, mountains, and winding caves. Carving reaches the terrain top, so some caves break through as natural mouths/skylights and receive real sky light.
- Voxel block types include grass, dirt, stone, sand, snow, log, leaves, bedrock, and the smaller colored palette used by the trimesh scene. The procedural texture is a 16 × 16 RGBA texture array (`src/blocks.rs`) with repeat addressing on U/V.
- Lowland outdoor air at sea level seeds the voxel water mask; water spreads sideways and down through air, never up. Exposed top faces are meshed at a 0.001-unit lift. The separate water surface uses the same GI/sun lighting facilities as the opaque world.
- `src/mesh.rs` builds the static voxel terrain and per-metacube impostor source meshes. `src/trimesh_scene.rs` builds the alternative triangle scene and its clipped impostor mesh.

### 2. Runtime impostor generation

For every metacube with geometry:

- Four view sets are packed side by side in one 2176 × 64 layer: the tilted 34-view set, the classic 26-view set, the Tammes 16-view set, and the Tammes 32-view set. Each set is a 544 × 64 panel of 17 × 2 32 × 32 tiles; the 16- and 32-view sets use the first 16/32 slots. View weights are approximate spherical Voronoi solid angles, normalized to sum to 4π. Press `N` to cycle 34 → 32 → 26 → 16 → 34; `--views26`, `--views16`, and `--views32` start with that set.
- A graphics pipeline rasterizes exposed voxel faces (or clipped trimesh triangles) into an `R8G8B8A8_UNORM` color target and an `R32_SFLOAT` depth target with a `D32_SFLOAT` hardware depth buffer. The projection accounts for Vulkan's top-left framebuffer and y-down NDC.
- A compute shader (`shaders/compress.comp`) encodes each 4 × 4 block into a BC1 color block and a BC4 depth block in storage buffers. Empty color texels use BC1's transparent cutout (alpha 0).
- Empty depth texels are filled from the nearest valid texel in the whole 32 × 32 view tile with a shared-memory jump flood (one 8 × 8-invocation workgroup per tile), then BC4-encoded. The shaders use BC1 alpha to decide whether a depth is real. This keeps BC4's endpoints and 3-bit levels confined to actual surface depths instead of wasting range on zeros.
- The buffers are copied into three texture arrays (`BC1_RGBA_UNORM_BLOCK` color, `BC4_UNORM_BLOCK` depth, and `BC1_RGBA_UNORM_BLOCK` normals), one 2176 × 64 layer per metacube. Each array is about 102 MiB for all 1536 layers. Empty color layers are initialized as transparent cutout blocks, not zero blocks (an all-zero BC1 block decodes as opaque); empty depth layers are zero.
- The same raster pass writes world-space normals (`n * 0.5 + 0.5`, RGBA8), compressed to BC1 into a separate atlas. The lit billboard debug view samples it; `world.frag` also enables normal-atlas sampling in its shared impostor code.
- Generation is incremental: each frame rasterizes and compresses at most 32 non-empty metacubes in a one-shot GPU submission. The HUD shows `IMP completed/total`; GI history and slices stay disabled until the final batch finishes. All of this is generated at runtime on the GPU. The source vertex buffer stays resident for the process lifetime.

### 3. Trace modes

`B` cycles five trace types. IX, J-TRACE, Raycast, and SURFEL share `traceScene` in `shaders/common.glsl` for GI radiance and GI shadow rays. Water reflections use the selected tracer, except for PATH's dedicated passes.

- **IX** (trace type 2, default): impostors for every non-empty cube, including the origin cube. The trace walks the metacube grid, picks the view whose outward normal best opposes the ray, and samples BC1 color/BC4 depth. There is no voxel or origin-cube DDA. GI rays are the active view directions, weighted by their spherical Voronoi solid angles; destination impostor lookups are jittered by up to half a texel while the ray origin stays at the probe center. View-aligned GI rays skip the displacement step; other rays perform one depth-based reprojection and test the cutout at the moved lookup. A same-cell ray blocked behind its origin also checks the opposite view to decide whether the point can reach the outside. IX does not use the Chebyshev visibility moments and is exempt from the optional surfel/normal weighting.
- **J-TRACE** (trace type 1): `VK_KHR_ray_query` traversal of the opaque triangle mesh with 32 equal-weight Fibonacci-sphere directions per probe, rotated by a probe/sweep-dependent SO(3) rotation. Every probe radiance ray (and optional sweep-start surfel-discovery ray) gets deterministic 3D origin jitter of up to ±0.5 world units. The origin is displaced unconditionally, with no occlusion check or fallback. The nine extra visibility-only rays remain centered at the probe. J-TRACE and Raycast reject back-facing hits for direct sun and depth-moment accumulation, but keep their indirect bounce contribution.
- **Raycast** (trace type 3): the same ray-query geometry path without probe-origin jitter. Probe radiance rays start at the probe center.
- **SURFEL** (trace type 5): a surface radiance-cache prototype built alongside the Raycast DDGI sweep. At the start of each sweep a world-space discovery pass makes every GI lattice node shoot 64 rotated Fibonacci rays up to 5 world units through the scene; each ray starts at a low-discrepancy jittered origin within ±0.5 world units of its lattice node (a per-node/sweep random phase advances along a rank-1 lattice across the 64 rays), since surfels are not linked to a probe, and every front-facing hit offers a candidate at its exact world position and normal. A GPU dynamic BVH over the live surfels is rebuilt after discovery each sweep and is used for construction-side exact neighbour queries. A tiny persistent two-bit-per-one-unit-cell/dominant-normal construction occupancy limits discovery candidates; the exact deduplication test compares positions and normals (within 0.25 world units and dot at least 0.85 of a lower-ID surfel to mark the higher ID dead), not cell identity. The shading acceleration is a separate compact CSR cell lookup built from the BVH order that points at the shared surfel records: each aligned two-word entry stores a full 32-bit surfel ID and 32-bit metadata (a quantized 7-bit-per-axis normal and an 8x8x8 position subcell), and each cell has just a count and offset. There is no dense cell-bucket grid in steady state. The buffers are double-buffered. At sweep start the front side is copied to the back; discovery and radiance only touch the back, and the front advances with the probe-field generation at the sweep boundary. Each sweep ends with sixteen unguided cosine-weighted paths per live surfel using the same `pathSample` tracer as PATH (up to four indirect surface hits, direct-sun next-event sampling, and sky). Cosine-weighted direction sampling supplies the Lambert cosine/π factor; the accumulated value is incident irradiance/π and final shading multiplies by the receiver albedo. The surfel path tracer culls backfaces for both surface hits and sun-shadow rays: a surfel inside an object traces away through the backs of its enclosure to find light instead of bouncing inside the solid and turning black. Each surfel also accumulates a 0–1 confidence: a first-step path ray that has to pass through at least one backface before its accepted front-face hit or sky counts against it, and confidence is `1 - backface-crossing first rays / total samples`, stored in `normal.w` and weighting surfel blending to the fourth power. The surfel shader also compiles the probe-guided direction path out entirely, so every surfel calculates its own radiance from its own world-space position and normal and never reads the DDGI probe field. A surfel discovered early collects up to 256 path samples over the fixed 16-sweep budget. The DDGI probe field is still solved for fallback, but this mode skips the visibility-only rays and moment writes; probe bounces and final fallback both use pure five-node barycentric probe interpolation, with no Chebyshev moments or facing weights. The front surfel side is used by shading as soon as the first sweep is published and continues updating after every sweep, not only after the final solve. Final shading searches the compact CSR cell lists intersecting a 1.25-unit radius, keeps the positive front-facing normal-agreement weight (`normalDot`), and uses a tighter **planar** support: only surfels within 0.2 world units of the queried tangent plane blend, with a smooth falloff inside that slab. There is no extra angular cutoff. Surfel coverage is `clamp(16 * weightSum, 0, 1)`; the DDGI fallback is evaluated only when that coverage is below 1 and its remaining weight exceeds 0.0001, so covered pixels branch around the probe lookup entirely. Before the first sweep and in genuinely sparse regions, it falls back to DDGI. This mode is separate from `L`'s older probe-to-surfel visibility-link interpolation. The fourth probe debug view (`P`, or `--surfel-debug` headless) draws normal-coloured crosses at the published surfels.
- **PATH** (trace type 4): quarter-width/height path GI. An opaque surface/depth pass traces 32 independent paths per low-resolution pixel, with up to four indirect surface hits after the primary hit and a next-event shadow ray at each hit. Each bounce uses a 0.05-unit normal bias. When GI is enabled, PATH also runs the fixed probe solve; after it completes, the first diffuse direction is importance-sampled from the per-probe luminance SH field (two cosine-hemisphere candidates, RIS reverse-weighted), steering samples toward brighter directions without using probes as final radiance. Later bounces use plain cosine sampling. A single-frame four-pass edge-avoiding a-trous denoiser filters the indirect buffer: a 3×3 geometry-weighted first pass estimates luminance noise, then 5×5 B3 filters at steps 2, 4, and 8 use normal, camera-distance, and noise-scaled luminance weights. Full-resolution composition uses a manual surface-aware bilinear upsample: fetch the four low-resolution taps, reconstruct their surface positions from the stored normal/distance, retain only taps compatible with the full-resolution surface, and interpolate them with normalized bilinear weights; if no tap matches, it falls back to ordinary bilinear sampling. This applies to opaque world shading, water-body indirect lighting, and reflected-hit indirect lighting. A water-only quarter-resolution reflection pass shares the opaque path depth, traces the mirror ray, and writes the reflected hit's path-traced indirect lighting plus a hit-normal/camera-distance surface buffer. The same spatial denoiser filters that reflected-hit lighting, reusing its two scratch images; full-resolution water shading retraces the reflection ray and combines the filtered indirect with high-resolution hit albedo and CSM direct sun. PATH uses dedicated fixed-trace-type-4 `world_path` and `tonemap_path` pipelines.

Ray-query variants need `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`; if unavailable, the renderer never creates those pipelines and the runtime cycle skips those modes.

Shared impostor sampling details:

- View selection uses the active view set's nearest outward normal. GI view rays pass their exact view index; water reflections and shadow rays can use a precomputed 6-face 32 × 32 direction-to-view LUT. Only GI view rays set the exact-aligned hint.
- Empty depth texels were jump-flood filled over the entire view tile. Non-aligned sampling uses that depth to reproject the lookup first and then tests the cutout there. The mapping is shared by GI tracing and the billboard debug view.
- Each metacube's impostor is built from its own isolated occupancy: faces on a cube boundary are kept even when the adjacent world voxel is solid, so thick solids do not disappear from views.
- Hit acceptance uses an early tolerance of 0.35 world units behind the ray interval and a late tolerance of 1.05 world units beyond it. The early window stays below the 0.6-unit normal bias used for GI shadow rays. The 0.6 bias avoids grazing-sun seams at cell boundaries.
- GI uses `traceScene` for both radiance rays and the sun-shadow rays cast from hits; IX samples the impostor path, while ray-query variants use hardware intersection. Outgoing ray origin/direction and shadow distance details remain in the shaders.

### 4. Probe field and GI accumulation

- The GI lattice has 64 × 24 × 64 **coarse cubic cells**, with corner probes at `c * 2 + 0.5`. Every interior 2 × 2 × 2 corner cube also gets a middle probe at `c * 2 + 1.5`. Storage depth interleaves the corner and middle sublattices into 128 z layers, so the allocated field is 64 × 24 × 128 = 196,608 probes.
- Each probe stores **L2 incident-radiance spherical harmonics** (9 RGB coefficients) packed into eight `RGBA16F` 3D images, plus their nine luminance coefficients in three `RGBA16F` images. The luminance copy is derived from the updated RGB coefficients once per probe update and is the only SH data PATH's sampling heuristic reads. `gi0.a` is the history count, `gi1.a` is ray-coverage confidence, and `gi2.a`–`gi4.a` carry the ninth RGB coefficient. The other alpha channels hold validity-source metadata on filled vertices; the last luminance alpha is the filled flag. Two ping-pong history sets use 33 MiB in total. Solid probes hold zero and update rays skip them.
- Each probe also stores a 16 × 8 `RG16F` equirectangular map of first and second depth moments. Longitude wraps horizontally; latitude clamps at the poles. Both history sets take 192 MiB. A same-resolution `RGBA16F` history stores the mean hit normal (xyz) and mean plane offset `dot(hitNormal, hitPosition - probePosition)` (w), accumulated from the same front-facing hits and splat weights as the moments.
- Raycast and J-TRACE shoot 32 rotated Fibonacci-sphere lighting rays per probe per sweep with weight 4π/32. IX shoots the active view directions weighted by their spherical Voronoi solid angles. Raycast and J-TRACE also shoot nine extra center-origin visibility-only directions per probe per sweep; over the 16 sweeps their 144 directions cover all 128 moment-map bins. Those extra rays update moments only, never SH radiance. IX has no extra coverage rays. SURFEL uses the same 32 Raycast radiance rays but skips the extra coverage rays and moment splats entirely; its probe bounces use pure five-node barycentric probe interpolation with no facing weights.
- A probe hit is shaded with direct sunlight (one shadow ray from the hit through the same trace mode, using a 0.6-unit normal bias) plus indirect light from the frozen source generation at `hit + normal * 0.75`. Sky misses contribute sky radiance. The result is projected to L2 SH, multiplied by the ray weight, and blended into the probe with `alpha = 1 / (count + 1)`, up to a history count of 128. The fixed shipping budget stops after 16 sweeps.
- GI is progressively accumulated over a **fixed 16-sweep budget**. Non-PATH modes update 8 coarse z-slices per frame, including both interleaved probe layers; a sweep is 8 update frames, and history sets swap only after all 64 coarse slices complete, so a sweep reads one frozen generation throughout. PATH's initial solve instead records one complete sweep per background command buffer (all eight 8-slice dispatches with the same barriers) and schedules the next sweep after that fence completes. It keeps convergence independent of slow path frame cadence, while changing trace mode mid-sweep only waits for the in-flight sweep to finish; the pending reset then discards its history and prevents any further PATH sweep. Guidance stays disabled until the complete 16-sweep field is published. Its converged field is identical, but it no longer needs 128 slow path frames to get there. Probes at the 128-sample cap are skipped. `gi_converged` stops slice work after the budget; there is no convergence threshold or readback-based early stop.
- Probe validity is geometry-derived: an upward ray that hits a back-facing surface classifies the probe as inside solid geometry. At update time, an invalid probe borrows the nearest valid probe from either sublattice of the surrounding 3 × 3 × 3 coarse-cell neighborhood and copies its SH radiance, moments, and normal data. A negative coverage marker distinguishes this filled probe from a real probe so update rays still reject it. A second valid source on the opposite side of the exit surface can be packed alongside the first; final Raycast/J-TRACE shading switches to it when the primary source is on the other side of that surface. No nearest-probe search occurs at shading time.
- The fixed-size surfel index is a `1 << 23`-slot, two-word exact-key hash table (64 MiB) storing a 1-unit surfel cell, a 26-class quantized normal, and a probe cell. The table is allocated only while surfel interpolation is active with GI on in J-TRACE or Raycast. In that mode, sweep-start discovery shoots deterministic Fibonacci directions out to 5 world units from every lattice node, and ordinary Raycast radiance rays within 3 units also record links during updates. Link allocation, insertion, and lookup all remain disabled in other interpolation and trace modes.
- The separate SURFEL radiance cache has two fixed 262,144-record buffers (three `vec4`s per record, 12 MiB each) and two 7,113,732-word auxiliary buffers (about 27.1 MiB each). Four header words (two counts plus alignment padding) precede the rest: the dynamic BVH node array (eight words per node), Morton sort keys, the compact CSR count/offset arrays and two-word entries, and the two-bit construction occupancy. They are allocated when ray queries are supported and cleared with GI history. At each sweep start the front records and auxiliary words are copied to the back; discovery appends candidates, the GPU rebuilds the BVH over live records, radiance uses that BVH for exact deduplication, and the CSR shading lookup is rebuilt before the sides swap with the probe generation at the sweep boundary. Both run on the GI queue around the 64-slice probe update, not on the graphics queue. `headless` reports the final live and allocated surfel counts for `--surfel-gi` runs.

#### Interpolation and shading

Shading partitions each coarse cube into six oriented square pyramids, one rooted at each face, with the middle probe as the shared apex. For a sample point, interpolation selects the nearest face and uses that pyramid's five-node barycentric weights: linear between the apex and the face, and bilinear over the four face corners. Weights are nonnegative, sum to one, reproduce all five probe positions, and stay continuous across pyramid and cube boundaries. Up to five probes contribute. Positions outside the lattice clamp to the endpoint layer on each axis. There is no eight-corner trilinear kernel or smooth two-layer slab.

The `L` key selects the interpolation mode for Raycast/J-TRACE (IX/impostor modes keep their non-normal lookup):

- **Pure Chebyshev** (default): the base kernel is multiplied per probe by `giProbeVisibility` and the result is normalized by the visibility-weighted sum. The 16 × 8 moment map evaluates the squared Chebyshev bound per texel, gates zero/negative depth differences to 1, bilinearly blends those per-texel results, and shrinks under-sampled moments toward 1 according to `gi1.a` coverage confidence. GI bounce shading in the probe update uses the same moment filter. `K` turns this final-lookup visibility block off for Raycast/J-TRACE only.
- **Surfel + Chebyshev**: a known surfel is gated to probes with recorded links, then still multiplied by Chebyshev visibility. An unknown surfel falls back to Chebyshev weighting. A known surfel whose contributing probes are all denied falls back to plain pyramid kernel weights with no moment lookup. In the probe updater, unknown destination surfels contribute zero radiance. IX is unaffected.
- **Chebyshev + normals**: an extra same-resolution normal/plane history is used only in final Raycast/J-TRACE lookup. Each moment texel has the mean hit normal and mean plane offset. A shading point behind that local plane reduces the probe's weight, with tolerance `max(0.08, 3.0 * sqrt(depthVariance))`; the normal-weighted sum is also the denominator. GI bounce shading keeps pure Chebyshev, and IX skips the normal factor. The normal map is copied and filled alongside the moments.
- **Pure probe interpolation**: disables Chebyshev moment weighting, surfel gating, and normal-plane weighting. Final shading and GI bounces use only the five-node square-pyramid probe interpolation. Resets GI accumulation. The SURFEL trace mode always uses this moment-free probe interpolation for its fallback, regardless of the `L` selection.

In SURFEL trace mode the `L` key cycles the same `gi_mode` state. **Surfel + Chebyshev** selects an experimental performance representation: instead of reading a PVS surfel list at shading time, each 0.25-unit sparse cube stores one DDGI-style L2 spherical-harmonics set (9 RGB coefficients plus the scalar weight coefficients) integrated over its surfels with 2x2x2 quadrature. The SH cube is evaluated with the query normal, and fragment shading interpolates eight neighboring SH cubes trilinearly by position only (no normal interpolation). This is an approximation with possible light leakage, and its construction is heavier than the exact list lookup. **Chebyshev + normals** selects the receiver-normal-class integrated PVS: construction evaluates the surfel SH integration at 16 octahedral receiver-normal classes per cube, storing the four-value (RGB plus weight) integrated result for each `(cube, normalClass)` hash id. Fragment shading selects its own normal class once and trilinearly interpolates eight cube values by position; there is no per-surfel loop at shade time. The other L selections scan the full exact PVS list; switching L in SURFEL mode does not clear the accumulated surfels or probe field. The shared `gi_mode` value remains the Raycast/J-TRACE DDGI override mode when switching back to those trace modes.

With GI on, a surface adds the selected indirect field to direct sun. If no valid contributing probe produces a nonzero weight, the lookup returns zero radiance; it does not inject the non-GI sky ambient. With GI off, ambient comes from the L0-L2 spherical harmonics of the sunless `skyRadiance` dome, evaluated with the same Lambert SH convolution used by probe lookup. The coefficients are computed once from the sky palette; the visible sun glow/disc is excluded because direct sunlight is handled separately. A reset, lighting-mode change, interpolation-mode change, or trace/view-set change restarts probe accumulation. In SURFEL mode, final opaque shading, water-body indirect lighting, and reflected-hit shading use the published surfel front plus its moment-free probe fallback from the first completed sweep onward; underwater fog still reads the probe field's S0 as its fallback.

PATH's first diffuse direction is the only sampled direction guided by probes; the remaining bounces use pure cosine sampling. When GI is on and its probe solve has completed, the shader draws two independent cosine-hemisphere candidates. For each candidate it evaluates the probe field's luminance SH along that direction (the true L2 incident-radiance reconstruction, not the cosine-convolved irradiance lookup), clamps the predicted radiance nonnegative, adds 0.05, and selects by weighted reservoir sampling. The probe lookup applies the five-node barycentric kernel to the per-probe cached luminance and skips Chebyshev moments, surfel gating, normal planes, and facing weights. The path suffix is multiplied by `meanCandidateWeight / selectedWeight`: with cosine proposals this is the standard RIS reverse weight, making the estimator unbiased for any positive probe weights. The probe field therefore changes only the noise profile, never the expected PATH image, and never replaces path-traced radiance. When GI is off or the field is not yet available, PATH uses pure cosine sampling.

### 5. Water, reflections, and fog

- The voxel water surface and the trimesh quarry pond are rendered into a separate G-buffer containing world normal and linear camera-to-surface distance, depth-tested read-only against the opaque depth. The pass writes no color or depth.
- For a non-PATH hit, the water reflection ray is traced from the surface on the viewer's side with the current GI trace mode (or voxel DDA when `T` is on). The hit is shaded with the selected GI/sun settings. Fresnel is Schlick with `F0 = 0.02` and the unsigned incidence cosine. Water body color comes from the local indirect field scaled by the water tint and opacity. Sun glint uses a Beckmann lobe and the sunlight mode's direct-sun visibility.
- Underwater camera fog follows a six-step Beer–Lambert march with `sigma = 0.11`: at each step the probe modes read the GI field's S0 radiance and integrate tinted, transmittance-weighted in-scatter. Probe modes evaluate this march in the final pass and apply its exact `exp(-0.11 * distance)` transmittance. The same march runs along reflected-hit segments when the camera is underwater.
- PATH's water fog (`path_fog.frag`) uses the same six-step segmentation in quarter resolution, but estimates local isotropic incident radiance at every world-space march point with four rotated uniform-sphere directions, each traced through `pathSample`. Its RGBA in-scatter/transmit target is sampled with a 3 × 3 filter in `tonemap_path`. PATH's reflected-hit fog is a separate water-only target: the reflection pass marches that segment locally and writes its in-scatter, and full-resolution shading applies it with the exact reflected-segment transmittance. Primary-view fog is never reused for a reflection.
- The final fullscreen pass reconstructs opaque world position and water-surface position from the two depth buffers and composes reflection, body, glint, fog, and the opaque image. All color is still unexposed at this point.

### 6. Sunlight and composition

- Sun+shadow uses four `D32_SFLOAT` cascaded shadow maps, 2048 × 2048 per cascade, rendered depth-only from the static mesh with orthographic light views fitted to isotropic spheres around the camera. Cascades are selected by radial distance from the camera; the fit is independent of camera yaw, pitch, and aspect. Shadow maps are per-frame-slot double buffered.
- **sun+shadow**: final direct sunlight uses CSM. **just sun**: unshadowed direct sun. **ambient only**: no direct sun, water glint, reflected direct sun, or sky sun disc. The selected GI or hemisphere indirect source is unchanged.
- CSM is not used inside GI probe computation. Probe sun-shadow rays use the selected trace mode and still bake sunlight in ambient-only mode.
- The opaque, sky, water-G-buffer, ray-query, PATH, reflection, and fog passes all write linear unexposed radiance. `tonemap.frag` multiplies by `SCENE_EXPOSURE = 2.0` exactly once, applies Reinhard, then gamma. `tonemap_ray.spv` is the shared J-TRACE/Raycast/SURFEL ray-query variant (it uses the runtime surfel-state flag for the SURFEL branch), `tonemap_path.spv` is the fixed PATH variant, and PATH must not run on the Raycast variant. PATH uses unguided cosine sampling until its probe solve publishes a complete field.

### 7. Vulkan renderer

- Raw `ash` Vulkan 1.3, dynamic rendering, and `synchronization2` barriers. Pipelines are created eagerly at boot.
- Compute work includes impostor compression, GI history copy, GI slice updates, the optional probe-to-surfel link discovery, and SURFEL path-traced radiance accumulation. Graphics work includes impostor view rasterization, sky, opaque/water world shading, debug billboards, shadow maps, PATH passes, probe/link debug overlays, tonemap, and HUD.
- The graphics queue owns presentation and normal rendering. GI progress runs on a separate compute-only queue family when available; otherwise it uses a second queue from the graphics family when one exists. Shared resources use concurrent sharing across families. GI submissions are driven by main-thread permits with an in-flight fence; there is no separate worker thread.
- Two frames are in flight, with per-frame UBO, shadow-map, and readback synchronization.
- `winit` 0.30 handles the window and input. Screenshot readback uses `TRANSFER_SRC` on the swapchain image (windowed `F12`) or an offscreen `R8G8B8A8_UNORM` image (headless). PNG encoding uses the `png` crate.

## Project layout

```
src/
  main.rs          CLI, window/headless entry points, timing output
  app.rs           winit handlers, first-person camera/input, screenshots
  vk.rs            Vulkan 1.3 renderer, resources, pipelines, GI scheduling, PATH/CSM
  lib.rs           library module exports
  noise.rs         3D Perlin noise + fBm
  world.rs         voxel world generation and water mask
  views.rs         view bases, projection constants, view weights
  blocks.rs        block table and procedural texture array
  mesh.rs          terrain and per-metacube source/impostor vertex builders
  trimesh_scene.rs procedural triangle-mesh scene and pond
shaders/
  common.glsl        impostor/voxel/DDA/ray-query tracing, GI lookup, interpolation
  path_shared.glsl   cosine path sampling, direct-sun NEE, local path fog
  gi_copy.comp       history ping-pong copy
  gi_update.comp     progressive probe accumulation, moments, normals, fill
  gi_surfel.comp     optional sweep-start surfel discovery
  surfel_discover.comp world-space ray discovery for SURFEL mode
  surfel_radiance.comp sweep-end path-traced radiance accumulation for SURFEL mode
  compress.comp      BC1/BC4 block encoding
  impostor.*         impostor view rasterization
  billboard.*        impostor billboard debug views
  world.frag         opaque shading and water G-buffer
  world_path.frag    quarter-resolution opaque/reflection path passes
  tonemap.frag       HDR composition, water/Fresnel/reflection, exposure/gamma
  path_denoise.frag  single-frame edge-avoiding a-trous denoiser
  path_upsample.glsl surface-aware manual bilinear PATH GI composition
  path_fog.frag      quarter-resolution path fog
  impostor_trace.frag/fullscreen trace debug
  probe_sphere.*, surfel_link.*, surfel_debug.vert   probe/link/radiance-surfel debug overlays
  sky.*, shadow.*, hud.*          background, CSM depth, HUD
docs/                README screenshots
```

## Limitations and notes

- The 32 × 32, 16/26/32/34-view impostors are deliberately primitive. Nearest-view selection, single-texel sampling, and one displacement step leave visible seams, blockiness, and angular error. The billboard debug view deliberately shows those impostors directly, including gaps between billboards.
- Probe GI is indirect-light-only; direct sun is added by full-resolution shading. Sky visibility comes from probes that miss the world.
- PATH is quarter-resolution and noisy at 32 samples per pixel by design; its single-frame normal/depth/luminance-aware a-trous denoiser is spatial only and has no temporal history. It is a visual leak/validity reference and a separate mode, not a drop-in numerical equivalent to DDGI.
- SURFEL is a prototype rather than a finished lightmap replacement. Its construction occupancy allows up to two new candidates per unit cell and dominant normal half-space, its GPU BVH is rebuilt from live records each sweep, and its compact CSR shading lookup uses a 1.25-unit radius and a 0.2-unit planar slab. It has fixed 262,144-record capacity per buffer and no per-candidate visibility test beyond normal agreement and that slab. It therefore cannot resolve every same-normal junction or guarantee complete coverage; uncovered and low-confidence pixels use the moment-free DDGI probe fallback. Like DDGI, its surface cache is static-geometry-only.
- Water is a single flat reflective/refractive-looking surface with homogeneous extinction and in-scattering. There are no waves, refracted primary rays, or general participating media.
- There are no entities, physics, or gameplay; this is a noclip fly-through demo. The world seed is fixed.
- The window path uses a Win32 surface via `raw-window-handle`; other desktop platforms need their corresponding surface extensions. Headless mode is Windows-only in this build.
- Scene exposure exists only at the end of `tonemap.frag`; do not fold it into GI, fog, reflection, or intermediate shading targets.
