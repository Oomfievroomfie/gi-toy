# gitoy

A small Minecraft-style voxel world in Rust using **Vulkan 1.3**, **winit**, and a primitive metacube-impostor global illumination system.

The world is 128 × 48 × 128 voxels generated with 3D Perlin noise (terrain heights, mountains, caves, trees). It is divided into 1536 **GI metacubes** of 8 × 8 × 8 voxels. Each metacube has four selectable impostor orientation sets — the 34-view tilted cube set, the classic 26-view set, a Tammes 16-point set, and a Tammes 32-point set — rasterized at 32 × 32, stored as BC1 color + BC4 depth + BC1 normal texture arrays, and ray traced in compute shaders for GI. No hardware ray tracing is used. All four sets are stored side by side in the same atlas layer and can be cycled at runtime with `N` (or selected at startup with `--views26`, `--views16`, or `--views32`). View-dependent shaders (world, billboard, GI update) are single dynamic SPIR-V programs: view loops use a runtime active-count uniform, the atlas panel is selected at runtime, and the main tracing loops use runtime-derived bounds, so the driver neither unrolls the huge nested tracers nor duplicates the programs.

During worldgen, sea-level outdoor air seeds a 3D voxel water mask that flood-fills sideways and down through air (never upward). Every exposed top face of that flooded volume is meshed at a 0.001-unit lift to suppress z-fighting. Outdoor airspace is found by flood-filling air from the sky and outer boundary, so open-sided overhangs still carry water while sealed low caves stay dry. Water is not part of the voxel grid, but its arbitrary reflection direction is traced by the current GI trace mode's scene raytracer (`traceScene`: IX, J-TRACE, Raycast, or PATH) and the hit is shaded with the current lighting mode — no SSR, mirrored camera, or extra ray tracer. Because the surface lies on a metacube boundary, reflection rays start just above or below it on the viewer's side: upward rays in the upper cube, underwater/downward rays in the lower cube. Reflected-hit shadow lookups in impostor trace modes use a separate sun-direction bias and ray-side offset to avoid reflected self-shadow seams; J-TRACE, Raycast, and PATH keep the normal-based reference bias. Fresnel uses Schlick with F0 = 0.02 and the unsigned incidence cosine. Underwater camera reflections that hit geometry receive the same six-step water-fog estimate as primary view rays along the reflection ray, instead of being fogless; PATH uses its locally path-traced fog estimate for that reflection segment. The water pass renders only a gbuffer of surface normals and linear camera-to-surface depth; it depth-tests read-only against the opaque world depth and writes no color and no depth. All water color — reflection, Fresnel, GI/sun body, specular, fog and compositing — is computed in the final fullscreen post-process from the world gbuffer plus that water geometry buffer. It reconstructs opaque hit distance and water-surface position from the two depth buffers, and applies homogeneous Beer-Lambert depth fog (`sigma = 0.11`) using a six-step ray march. Each step reads the GI field's S0 radiance and accumulates it as the blue fog in-scatter, rather than sampling a single ambient color. `T = exp(-0.11 * d)`: above water, `d` is the underwater path from the surface to the opaque hit; underwater, `d` runs from the camera to a visible water surface or to the opaque hit for submerged geometry. Per-frame game state records whether the camera center is inside a water volume: the same flood-filled 3D voxel water mask in the voxel world, and an actual quarry-pond water-column volume (surface to terrain bottom) in the trimesh world rather than a global water height. Clean water has no diffuse surface shadow: the surface's direct-sun visibility only masks the sun's specular glint, evaluated with a Beckmann NDF and Smith masking-shadowing (Walter's rational approximation). World reflections do not use that surface shadow. The tinted diffuse body is lit by the GI field (or the non-GI ambient fallback), so GI occlusion affects the diffuse water lighting. The brute-force DDA reflection debug toggle runs the exact same water shading path (Fresnel, tinted body, sun glint, transparency, fog) and only swaps the reflection tracer and its reflected-hit bias. Water is excluded from the CSM shadow pass. Press `T` (or `--reflection-dda-debug`) to force the brute-force non-aligned voxel-DDA reflection debug reference instead.

Sky, terrain and transparent water render into a linear `R16G16B16A16_SFLOAT` HDR target, so alpha blending happens in linear light. All intermediate shading and buffering is unexposed. A final fullscreen `tonemap.frag` pass is the only place exposure exists: it applies the linear scene exposure of `2.0` to the composited linear radiance, immediately before `c / (1 + c)`, and then the `1/2.2` gamma when writing the UNORM presentation target; the HUD is drawn afterward in display space.

![Transparent Fresnel water reflection traced with the current GI mode](docs/water.png)

![Brute-force DDA reflection debug reference for the same water view](docs/water_reflection_dda.png)

![World rendered with the normal mesh and accumulated GI](docs/world.png)

## Build and run

Requirements:

- Rust (stable, 2021 edition)
- A Vulkan 1.3 device
- `glslc` on `PATH` (or set `GLSLC` to its path). `build.rs` compiles the shaders to SPIR-V at build time.
- Windows for the Win32 window surface (headless mode in this build is also Windows-only).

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
| `G` | Cycle lighting: **GI -> no GI -> GI**. Leaving GI clears accumulated probe history; returning restarts accumulation from zero |
| `R` | Reset GI history |
| `V` | Cycle view: **mesh -> impostor billboard debug -> lit impostor billboard debug -> impostor trace debug** (water-style non-aligned GI trace) |
| `N` | Cycle the active impostor view set: **tilted 34 -> Tammes 32 -> classic 26 -> Tammes 16 -> tilted 34**. Resets GI accumulation |
| `B` | Cycle GI trace type: **J-TRACE -> Raycast -> PATH -> IX (all impostors, default)** -> J-TRACE. Ray-query modes are skipped when the GPU/driver lacks ray-query support. Clears GI history |
| `K` | Toggle IX-style final GI lookup for J-TRACE and Raycast: skip Chebyshev distance-moment weighting in final shading. GI probe updates keep their exact visibility masking |
| `L` | Cycle GI interpolation mode: pure Chebyshev (default) → surfel+Chebyshev → Chebyshev+renormalized opposite-normal weighting. Resets GI accumulation |
| `P` | Cycle probe debug: off → tiny unlit, depth-tested wireframe spheres at all DDGI probe centers → probe spheres plus lines to every linked surfel |
| `U` | Toggle vsync: FIFO ↔ uncapped present mode (IMMEDIATE, or MAILBOX fallback); recreates the swapchain |
| `M` | Cycle sunlight mode: **sun+shadow -> just sun -> ambient only**. Sun+shadow uses CSM; just sun is unshadowed; ambient only disables direct sunlight |
| `T` | Toggle water reflection: GI probe-field approximation ↔ brute-force non-aligned DDA debug reference |
| `F12` | Save a screenshot to `screenshots/gitoy_<time>.png` |
| `Ctrl+C` | Copy the exact camera pose as `X,Y,Z,YAW,PITCH` (also usable directly with `--camera`) |
| `Ctrl+V` | Paste a comma-separated or HUD-formatted camera pose from the clipboard |
| `Esc` | Release mouse capture only; it never closes the window |

The demo starts in the air above the forest. If the executable is launched without an attached terminal, its console window is hidden at startup; launching it from a terminal keeps the logs visible.

The windowed build draws a small 5×7 bitmap-font debug HUD at the top-left: camera position, yaw/pitch, lighting mode (GI / no GI), trace type (J-TRACE / RAYCAST / PATH / IX), view (mesh/billboards), vsync state, sunlight mode (SUN+SHADOW / JUST SUN / AMBIENT ONLY) and a frame-time readout.

### Headless mode (offscreen, no window)

```powershell
# 512 frames, default scenic camera, GI on
.\target\release\gitoy.exe --headless --frames 512 --out docs\headless.png

# The billboard debug view (each metacube's selected impostor view)
.\target\release\gitoy.exe --headless --frames 64 --impostor-debug --gi-off --out docs\impostors.png

# Custom camera: X,Y,Z,YAW,PITCH in radians
.\target\release\gitoy.exe --headless --frames 512 --width 1280 --height 720 `
  --camera "20,42,106,-0.88,-0.33" --out docs\view.png
```

| Option | Meaning |
|---|---|
| `--headless` | Do not create a window or Vulkan surface; render to an offscreen image |
| `--out PATH` | PNG to write after the last frame (default `gitoy_headless.png`) |
| `--frames N` | Number of frames to render; each frame updates 8 GI z-slices (default 512) |
| `--width W`, `--height H` | Output size (default 1280 × 720) |
| `--camera X,Y,Z,YAW,PITCH` | Camera eye and look angles in radians |
| `--gi-off` | Non-GI fallback: hemisphere ambient gradient plus the selected sunlight mode (no GI accumulation; history is cleared) |
| `--impostor-debug` | Draw the billboard debug view |
| `--impostor-lit-debug` | Billboard debug view using rendered impostor normals and current sun shadows |
| `--impostor-trace-debug` | Fullscreen water-style non-aligned impostor/GI trace debug view (`--impostor-gitrace-debug` is an alias) |
| `--views26` | Use the classic 26-view impostor set (default is the tilted 34-view set) |
| `--views16` | Use the Tammes 16-view impostor set |
| `--views32` | Use the Tammes 32-view impostor set |
| `--trimesh` | Use a generated 849,364-triangle game-world scene instead of the voxel world in either windowed or headless mode (defaults to IX plus CSM; combine with `--raycast` for ray-query tracing) |
| `--j-trace` | GI trace type J-TRACE: jittered hardware ray queries over the opaque world mesh |
| `--ix` | GI trace type IX: use impostor views for every cube, including intra-cell raytracing |
| `--raycast` | GI trace type Raycast: hardware ray-query traversal of the opaque world mesh (error if unsupported) |
| `--path-trace` | GI trace type PATH: quarter-resolution probe-free path-traced GI (`--pathtrace` is an alias; error if unsupported) |
| `--csm` | Sunlight mode: sun+shadow (CSM direct-sun shadows, default) |
| `--no-csm` | Sunlight mode: just sun (unshadowed direct sun) |
| `--ambient-only` | Sunlight mode: ambient only (no direct sun, water glint, reflected direct sun, or sky sun disc) |
| `--reflection-dda-debug` | Water reflection debug reference: trace the arbitrary reflection direction with exact voxel DDA |
| `-h`, `--help` | Show usage |

Headless mode needs no display and makes image dumping reliable for automation. After the initial impostor warm-up, each sweep takes 16 frames; give it a few hundred frames for the fixed update budget to finish.

### Trimesh test scene

`gitoy --trimesh` or `gitoy --headless --trimesh` swaps the voxel world for a generated triangle-mesh game-world scene: a 640 x 640-cell heightfield, 9 hollow timber-and-stone houses with open doorways, 375 low-poly trees, 115 boulders, 4 watchtowers, a tall crenellated curtain wall with a walk-through gatehouse and an oblique 10-degree western extension, an open-sided market pavilion, fenced paddocks and approach-road rail fences, a winding dirt road passing through a free-standing over-ground barrel-vault tunnel just north of the gatehouse, a stone-and-timber well, a loaded wooden sled, snow-capped stone waymarkers, wooden crates and iron-hooped barrels, a large red/cream striped market canopy with terracotta amphorae, a tall azure-painted cistern, painted red/blue curtain-wall banners, a terracotta-and-ochre pavilion roof, a quarry pond with a water surface near the rim (`y=20`), and 16 abstract floating rings. The ninth house is an outlying thick-walled variant at `(80, 108)` with the same interior cavity as a regular house. Its walls, solid roof slab and floor slab are all 1.5×√3 probes thick (2.598 world units, with one probe per voxel), growing only outward. Its door faces the sun azimuth on a cleared, gently descending approach. That is 849,364 source triangles total. The visible world mesh is rendered directly from those triangles; no voxel faces are used. Triangles are clipped against every 8^3 metacube they overlap to build the per-cube impostor vertex ranges (2.68M clipped impostor vertices across 543 non-empty metacubes). Terrain, tori, cylinders/cones, tree foliage and rocks use smooth per-vertex normals; boxes, roofs and roads stay flat-shaded. Enclosed solids are closed surfaces: gable roofs have a flat eave-level ceiling, beams have end caps, and cylinders/cones have base/top discs, so backfaces cannot leak green roof light into house interiors. Only the terrain and the at-grade road overlay remain single-surface decorative shells. The voxel grid remains only as the coarse probe-occupancy mask for DDA; chunk existence is stored in the separate chunk lattice and is true when a chunk contains voxels or any non-empty impostor sheet.

In both windowed and headless modes the trimesh test defaults to IX (all-impostor tracing). With `--j-trace` or `--raycast` it instead traces the actual trimesh geometry through a hardware ray-query acceleration structure. It also enables CSM for final direct-sun visibility because the fine geometric detail makes raw impostor shadow rays self-intersect; GI bounce light still comes from tracing the selected geometry.

![Procedural trimesh game-world scene with GI from runtime-rasterized impostors](docs/trimesh.png)

## Impostor billboard debug view

Press `V` in the window to cycle: mesh -> impostor billboard debug -> lit impostor billboard debug -> impostor trace debug. In headless mode use `--impostor-debug`, `--impostor-lit-debug`, or `--impostor-trace-debug`.

![Impostor billboard debug view](docs/impostor_billboards.png)

For every non-empty 8³ metacube the CPU builds one billboard quad lying in the image plane of the active view-set direction whose normal is closest to the direction toward the camera. The fragment shader:

1. samples that cube's 32 × 32 BC1 color and BC4 depth texels for the selected view,
2. discards empty depth texels,
3. applies a single basic, non-POM parallax/displacement step using the camera angle relative to the view axis,
4. reconstructs the displaced point and writes `gl_FragDepth` so the billboards depth-sort against each other,
5. in the first debug mode uses only simple view-axis lighting (no world DDA, terrain mesh, GI field, or actual-world shadows).

The lit billboard mode samples a rendered world-normal impostor atlas (the same active view set; world-space normals encoded as `n*0.5+0.5` and compressed to BC1) at the displaced lookup. It lights with those per-texel normals using the selected sunlight mode — CSM in sun+shadow, unshadowed direct sun in just sun, and no direct sun in ambient only — and does not enable or sample GI.
The fourth mode is a fullscreen impostor/GI trace debug view rather than billboard sampling. Each camera ray uses the same non-aligned path as a water reflection: nearest-view `viewLookup(dir)`, `alignedHint=false` (reprojected impostor lookup), the same reflected-hit shading, and the `T` DDA debug switch. This exposes the actual impostor trace result seen by water-style secondary rays.

The remaining cracks between neighboring billboards are inherent to this coarse 34-view, 32 × 32 impostor approximation. No conservative rasterization, dilation, or world expansion is used.

## How it works

### 1. World generation

- 128 × 48 × 128 voxels, divided into 16 × 6 × 16 metacubes of 8³ voxels.
- 3D Perlin noise (`src/noise.rs`) for continental shape, hills, ridge/mountain detail, and winding caves. Carving extends up to the terrain top, so a few tunnels break through as natural cave mouths/skylights and caves receive real sky light instead of being sealed pockets.
- Block types: grass, dirt, stone, sand, snow, log, leaves, bedrock. Block textures are generated procedurally into a 16×16 texture array (`src/blocks.rs`). The shared texture-array sampler repeats on U/V (each array layer has its own atlas tile and no mipmaps), so trimesh faces with world-space tiling UVs sample properly instead of clamping to an edge texel; the array layer coordinate remains clamped.
- A static terrain mesh is built from exposed voxel faces (`src/mesh.rs`).

### 2. Runtime impostor generation (34 views → BC1 + BC4 + BC1 normals)

For every metacube with geometry:

- Four view sets are packed side by side in one 2176 x 64 layer per metacube: the tilted 34-view set, the classic 26-view set, the Tammes 16-view set, and the Tammes 32-view set (each a 544 x 64 panel with 17 x 2 32 x 32 tiles; the 16- and 32-view sets use the first 16/32 slots). Each set's GI view-direction weights are approximate spherical Voronoi solid angles normalized to sum to 4pi. Press `N` to cycle 34 -> 32 -> 26 -> 16 -> 34 and reset GI; `--views26`, `--views16`, and `--views32` start with that set.
- The 16- and 32-view panels use the numerically optimized Tammes 16- and 32-point packings on the sphere.
- A graphics pipeline rasterizes the cube's exposed voxel faces into an `R8G8B8A8_UNORM` color target and an `R32_SFLOAT` depth target with a `D32_SFLOAT` hardware depth buffer. The projection accounts for Vulkan's top-left framebuffer / y-down NDC.
- A compute shader (`shaders/compress.comp`) encodes each 4 × 4 block into a BC1 color block and a BC4 depth block in storage buffers. Empty color texels use BC1's transparent cutout (alpha 0); mixed/empty blocks therefore use BC1's 3-color + transparent mode.
- Empty depth texels are not encoded as depth 0. Each is filled from the nearest valid texel in the whole 32 × 32 view tile using a shared-memory jump flood (one 8 × 8-invocation workgroup covers one tile), then BC4-encoded; the shaders use the BC1 alpha cutout to decide whether a depth is real. This keeps BC4's endpoints and 3-bit levels confined to actual surface depths instead of wasting range on zeros.
- The buffers are copied into three texture arrays (`BC1_RGBA_UNORM_BLOCK` color, `BC4_UNORM_BLOCK` depth, `BC1_RGBA_UNORM_BLOCK` normals), one 2176 × 64 layer per metacube (about 102 MiB per array for all four view sets). Empty metacube color layers are initialized to transparent cutout blocks (c0 == c1 with all indices 3), not zero BC1 blocks, since an all-zero BC1 block decodes as opaque; empty depth layers are zero.
- The same raster pass also writes world-space vertex normals (`n*0.5+0.5`, RGBA8); the compression shader encodes them with BC1 into their own texture array. This atlas is sampled only by the lit billboard debug mode.

Impostor generation is incremental during regular rendering: after filling every atlas layer with transparent defaults, each frame rasterizes and compresses at most 32 non-empty metacubes in a one-shot GPU submission. The HUD shows `GI WAIT` and `IMP ... completed/total` during this phase. GI history and slice updates stay disabled until the final batch finishes; the source vertex buffer remains resident for the process lifetime. All of the above happens at runtime on the GPU.

### 3. Software ray tracing through impostors

`shaders/common.glsl` implements the shared raytracer used by GI rays. `B` cycles four trace types when hardware ray queries are available (and switching clears GI history so the field is rebuilt):

- **J-TRACE**: the ordinary hardware raytracing path with pure deterministic per-ray probe-origin jitter. It uses trace type 1 and displaces every probe ray origin unconditionally, with no bounds check, occlusion check or fallback to the probe center. Its jittered probe rays populate the visibility moments used by the Chebyshev term.
- **Raycast**: the same hardware ray queries over the opaque triangle mesh without probe-origin jitter. The mesh is built at startup into a BLAS + single-instance TLAS with `VK_KHR_acceleration_structure`; `VK_KHR_ray_query` shaders trace it through `traceScene` for GI, shadows, and water reflections. GI uses a 32-direction equal-weight Fibonacci-sphere quadrature from the probe centre. Ray-query variants of `world.frag`, `billboard.frag`, and `gi_update.comp` are compiled separately. If the selected GPU/driver lacks the needed extension/features, these pipelines are never created and the cycle skips J-TRACE and Raycast.
- **PATH**: a probe-free, low-resolution path-traced GI mode. At one quarter of the render width and height (one sixteenth of the pixels), an opaque surface/depth pass traces 32 independent cosine-weighted paths per pixel with up to four indirect surface hits after the primary hit, with a shadow ray at each hit. An adaptive 9×9–17×17 surface-aware blur keyed by normal and camera distance widens its footprint in dark areas, then full-resolution shading samples that filtered indirect lighting bilinearly. It does not read or update the radiance probes and does not run GI sweeps. Water body samples the main opaque path field. A second quarter-res pass draws water vertices against the opaque depth, traces their mirror rays, and stores only the reflected hit's path-traced indirect lighting plus a reflected-hit normal/camera-distance buffer. A second blur pass filters that indirect lighting; full-resolution water shading traces the reflection ray and applies the high-resolution hit albedo and direct sunlight around the filtered indirect. For underwater reflections, that same pass also locally path-traces the six-step fog in-scatter along the reflection segment into a separate quarter-res buffer; full-resolution shading applies its filtered in-scatter and exact `exp(-0.11 · distance)` transmittance to the reflected hit. For water fog, a quarter-res raymarch follows the same Beer-Lambert segment as the probe reference, but at each step estimates isotropic incident radiance at that world-space point by tracing local sphere-sampled paths; its in-scatter/transmit buffer is sampled by `tonemap_path`. A dedicated fixed-trace-type-4 `tonemap_path.spv` pipeline carries the PATH water branches.
- **IX** (default): impostor views for every non-empty cube, including the origin cube. There is no intra-cell DDA in this mode, so near-surface hits and self-shadowing get the full impostor error (`--ix` headless). For a same-cell ray whose source-side view is blocked by a surface behind the origin, the tracer also checks the opposite impostor's depth at the point: if solid lies between that point and the outside along the ray, the ray is treated as immediately blocked; if the point can still access the outside, the ray continues normally. This uses the impostor atlases plus the occupancy quick-out (no voxel fill counts or DDA).

- Empty impostor depth texels are filled from the nearest actually valid texel in the whole 32×32 view tile (not just the 4×4 compression block). Non-view-aligned sampling uses that filled depth to reproject the lookup first, then tests the cutout at the displaced position so empty/populated edges move with the depth; this single-step (non-POM) mapping is shared by GI tracing and the billboard debug view. View-aligned (exact active view direction) rays are exact orthographic rays and skip the reprojection step.
- Once the ray leaves the origin cube, each metacube it crosses is tested by sampling its impostor:
- choose the active view-set view whose normal best opposes the ray (`max dot(n, -dir)`),
  - read one BC1 color texel (whose alpha is the coverage cutout) and, only for covered texels, one BC4 depth texel chosen from the ray's absolute orientation after a depth-based lookup shift,
  - decode the surface depth, reject it when it lies outside the cube's ray interval by more than the tolerance below, and reconstruct a shading normal from the depth gradient. Cut-out neighbors in the gradient fall back to the center depth.
- The lookup shift is a single basic displacement step (non-POM): the first depth sample estimates the surface position along the ray, the lookup is moved to that projected position, and the final sample is taken there.
- The usual view selection is skipped when a caller already knows the matching view: GI view-aligned rays pass their exact view index, while shadow and water-reflection rays use a precomputed 6-face by 32x32 direction-to-view table in the UBO. Both avoid repeating the active view-set search in every crossed metacube. The UBO also carries each view's opposite-view index for the IX same-cell test. Only exact GI view rays set the aligned hint; reflection and shadow hints still take the reprojected lookup path.
- Impostor sampling uses `texelFetch` directly on the BC arrays. GI compute reconstructs shading normals from four BC4 depth neighbor fetches (the alpha/color lookup at the hit is reused from the final coverage test); final-pass water reflections read the pre-rendered BC1 world-normal atlas with a single fetch instead of the depth gradient.
- All normal world draws split opaque vertices from the appended water vertices. IX uses specialized opaque/water fragment pipelines (fixed trace type) with additional fast variants for GI-on + sun+shadow; the hardware-ray-query modes have their own opaque/water variants. The opaque pass writes the world gbuffer (HDR color + depth). The water pass writes a separate water gbuffer of only normals and linear surface depth, depth-testing read-only against the world depth with no overdraw. The final tonemap pass computes every water color and the fog composite from both gbuffers; no global water height is assumed.
- Hit acceptance uses an EARLY tolerance of 0.35 world units behind the cube/ray origin and a LATE tolerance of 1.05 world units beyond the interval. The early tolerance must stay below the 0.6-world-unit normal bias: at the old 1.05 value, points just above a hillside were accepted as hits behind the ray origin, creating false grazing-sun GI shadows on the trimesh hillside. The voxel world at the original sunlight angle was visually unchanged.
- Each cube's impostor is built from its **own isolated solid occupancy**: faces on a cube boundary are kept even when the adjacent world voxel is solid. Otherwise solid-to-solid boundaries vanish from the views and rays tunnel through thick rock. (Interior solid-to-solid faces remain hidden, same as in the normal mesh.)
- Transparent sky is returned when the ray leaves the world.
- Sun-shadow rays (GI on only) start with a 0.6-world-unit normal bias. Near-vertical views showed dark slivers along a metacube boundary in sunlit grass; increasing the bias from 0.25 to 0.6 removed them. Grazing rays from ground cells were picking up false impostor hits at cell boundaries. The tighter 0.35 early window keeps the seam view and a dark-cave leak view clean while a naturally open cave still receives light.

No ray-tracing hardware or RT extensions are used.

### Sunlight mode (`M` / `--csm` / `--no-csm` / `--ambient-only`)

- Optional 4-cascade `D32_SFLOAT` shadow maps, 2048 × 2048 per cascade, rendered depth-only from the static terrain mesh with orthographic light views fitted to isotropic spheres around the camera. The shadow maps are per-frame-slot double buffered.
- Cascades are selected by radial distance from the camera, and their light-view fits depend only on camera position and sun direction — camera yaw, pitch and aspect do not affect them.
- **sun+shadow**: final direct sunlight uses the shadow maps. The shadow pass is skipped in the other two modes.
- **just sun**: final direct sunlight is unshadowed.
- **ambient only**: final direct sunlight, water sun glint, direct sun in reflected hits, and the sky sun disc are disabled. The selected GI or hemisphere indirect source is unchanged.
- CSM is not used inside GI probe computation. GI probe primary rays and their real-sun-direction visibility rays always use the selected trace type and still bake sunlight in ambient-only mode.

### 4. GI accumulation

- A 3D probe field (one probe per voxel, 128 × 48 × 128) stores incident-radiance **L1 spherical harmonics**: four RGB coefficients (`L00`, `L1x`, `L1y`, `L1z`) in four `RGBA16F` 3D storage images. The alpha channel of the first image stores the accumulated batch count.
- Two history sets are ping-ponged (8 images total, 48 MiB). Solid voxels get zero probes and are skipped during interpolation.
- Each probe also stores a 16x8 equirectangular map of first and second depth moments (RG16F) in separate ping-pong history copies. Longitude wraps horizontally; latitude clamps at the poles, because the map parameterizes a sphere rather than a torus. Shading evaluates the squared Chebyshev upper bound per moment texel and bilinearly blends those visibility values for the surface-to-probe distance. This is DDGI visibility-sensitive interpolation: the trilinear probe kernel is multiplied by the probe's orientation weight `max(dot(n, probeCentre - surfacePoint), 0)`, inverse-square proximity, and that visibility. Final shading keeps the pre-visibility denominator, floored at half its value on vertical and downward-facing surfaces, and blends back to the normal visibility-weighted denominator for upward-facing ground only where enough visibility-weighted probe coverage survives (`smoothstep(0.45, 0.95, n.y)` times `smoothstep(0.0, 0.12, wsum / baseWeightSum)`). Mostly occluded cells therefore lose energy instead of renormalizing a tiny surviving weight to full brightness, while unobscured ground shadows keep their bounce and an interior floor with nearly all probe weight suppressed keeps the floor instead of renormalizing a leaked probe. Probe updates keep the visibility-weighted normalization. If no valid weighted probe remains, the sampler uses hemisphere ambient. Depth moments are measured from the probe centre; sky misses are not inserted as 160-unit depth hits, and non-DDA probe validity is geometry-derived rather than read from the DDA voxel buffer. The static surfel-visibility prototype adds a 64 MiB sparse hash table of (quantized surfel position, normal face, probe cell) links. Probe rays from the fixed sweep cast that hit within eight world units insert a link; final Raycast/J-TRACE shading uses the link as a hard gate when a surfel is known. Unknown surfels and a known surfel with every wanted probe denied fall back to pure barycentric interpolation, and `sampleGiBounce(p, n, false)` gives dynamic geometry that same no-Chebyshev path. Probe updates keep the Chebyshev path.
- Final surface, reflection and water-fog shading use the moment visibility map in J-TRACE and Raycast. Their probe baking also uses direct occlusion traces from bounce hits to contributing probes, so the hardware-ray-traced bake does not accumulate bounce radiance through a wall; that direct-ray path is compiled only for the ray-query shader variant. J-TRACE and Raycast probe-update rays use unculled hardware intersections; if a ray hits a primitive from its back side, that ray's radiance and depth sample are rejected instead of shading the exit face as a sunlit interior emitter. IX samples without moment weighting while baking. J-TRACE's jittered probe rays populate the visibility moments used by its Chebyshev visibility term. Moment updates use triangle-weighted splatting into the four neighbouring map texels with the same longitude wrapping and pole clamping as sampling.
- In IX each view ray starts at the probe centre and keeps the selected orthographic view direction. Its destination impostor lookup gets an independent jitter of up to half a texel (`1 / VIEW_RES`), so repeated temporal samples do not all land on the same texel.
- While GI is active, not paused, and not yet converged, every frame:
  - `gi_copy.comp` copies the current history into the write set (clearing solid probes).
  - `gi_update.comp` writes 8 z-slices per frame into the next probe generation while all reads come from a frozen previous generation. The two history sets are swapped only when all 128 slices of the sweep are complete, so spreading the work across frames does not mix old and already-updated probes. In IX, each air probe shoots rays along the active view set, weighted by their precomputed spherical Voronoi solid angles; their destination impostor lookups are jittered by up to half a texel. Raycast and J-TRACE use the 32-direction equal-area Fibonacci-sphere quadrature with weight 4π/32 and an independent sweep-varying rotation per probe. J-TRACE uses deterministic per-ray probe-origin jitter, and its resulting hits populate the Chebyshev visibility moments; Raycast starts at the probe centre.
  - A ray that hits a surface evaluates:
    - direct sun with a shadow ray through the same scene, and
    - indirect light from the previous frame's probe field, sampled with the visibility-sensitive trilinear DDGI weights and projected onto the hit normal.
  - The result is projected into L1 SH (with the 4π measure factor), then blended into the probe with `alpha = 1 / (count + 1)` until the probe reaches 128 samples. Probes at 128 are skipped by `gi_update.comp`.
  - After blending, the L1 coefficients are constrained to keep the reconstructed radiance nonnegative: `|L1| <= L0 * Y0 / Y1`. An unconstrained L1 projection of a bright, localized patch develops a negative lobe (SH ringing), which shows up as a black ring around the patch and grows as the GI converges.
- GI runs for a fixed **16 sweeps** (16 frames per sweep at 8 slices per frame). The write generation is seeded from the frozen source once at the start of each sweep, not copied again over slices already completed. After the sixteenth sweep completes, the history copy and slice-update dispatches are skipped entirely. There is no convergence threshold or probe-statistics readback. A reset, lighting-mode change, or trace-type change restarts accumulation and updates.
- While any impostor/billboard debug view (`V` / `--impostor-debug` / `--impostor-lit-debug` / `--impostor-trace-debug`) is active, GI updates are paused. The plain debug mode also skips the CSM shadow pass; the lit and trace debug modes run it only in sun+shadow mode so their rendered normals receive the current sun shadows. GI state/history is frozen and resumes when the debug view is left.
- With GI on, terrain fragments add direct sunlight according to the sunlight mode plus the visibility-weighted indirect SH field. If the lookup has no valid weighted probes, it falls back to the same hemisphere ambient gradient instead of black.
- With GI off, terrain uses a hemisphere ambient gradient plus the selected sunlight mode and skips GI lookups. In ambient-only mode this leaves only the hemisphere ambient gradient and sky. Leaving GI clears both ping-pong history sets.

The GI field is progressive and temporally accumulated (DDGI-style probe grid with L1 radiance), not a per-frame direct solve.

PATH bypasses that probe field and its sweep scheduler entirely. Each frame renders a quarter-size path buffer, applies a surface-aware spatial blur, and samples the filtered result from full-resolution shading. The path buffer stores indirect radiance only; final direct sunlight still uses the selected sunlight mode and CSM.

### 5. Vulkan 1.3 renderer

- Raw `ash` Vulkan 1.3 with dynamic rendering and `synchronization2` barriers.
- Compute pipelines for impostor compression, GI history copy, and GI slice updates.
- Graphics pipelines for impostor view rasterization, sky, terrain, and debug billboards.
- A single graphics+compute queue; two frames in flight; per-frame UBO/readback synchronization.
- `winit` 0.30 event loop for the window and input.
- Screenshot readback uses `TRANSFER_SRC` on the swapchain image (windowed `F12`) or on an offscreen `R8G8B8A8_UNORM` image (headless). PNG encoding uses the `png` crate.

## Project layout

```
src/
  main.rs      CLI, window vs. headless entry points, orphan-console hiding
  app.rs       winit handlers, first-person camera, input, F12 screenshots
  vk.rs        Vulkan 1.3 renderer, impostor generation, GI, debug billboards
  lib.rs       library module exports
  noise.rs     3D Perlin noise + fBm
  world.rs     world generation
  views.rs     cube-face/edge/vertex view bases, projection constants
  blocks.rs    block table + procedural texture array
  mesh.rs      terrain and per-metacube source vertex builders
shaders/
  common.glsl      DDA, impostor sampling/tracing, displacement step, GI lookup
  impostor.*       impostor view rasterization
  compress.comp    BC1/BC4 block encoding
  gi_copy.comp     history ping-pong copy
  gi_update.comp   progressive probe GI
  sky.*            sky background
  world.*          terrain shading (sun shadow + GI)
  billboard.*      impostor billboard debug view
docs/              README screenshots
```

## Limitations / notes

- The 32 × 32, 34-view impostors are deliberately primitive. Nearest-view selection and single-texel sampling produce visible seams, blockiness, and angular error. The single displacement step reduces the angle error but does not eliminate it.
- The debug billboard view intentionally shows those impostors directly; gaps between billboards remain.
- GI is indirect-light-only in the probe field; direct sun is added analytically in the shading pass. Sky visibility comes from probes missing the world and seeing the sky dome.
- No water, transparency, entities, or physics; this is a noclip fly-through demo.
- World seed is fixed. Framebuffer images use manual gamma; the swapchain format is chosen as UNORM.
- The window path currently uses a Win32 surface (with `raw-window-handle`); Linux/macOS window support would need the corresponding surface extensions.
- The default headless frame count covers incremental impostor generation plus the fixed 16-sweep GI budget.
- The alpha channel of the first SH history image stores a continuous ray-coverage confidence: the running fraction of a probe's primary rays not rejected as back faces. `giProbeVisibility` uses it to shrink the Chebyshev visibility toward 1 when the moment map is under-sampled. This is not a probe-validity flag: no probe is skipped or reclassified, and a fully covered probe keeps the unmodified Chebyshev weight. A validity-filled vertex borrows the source probe's SH radiance and stores one-based source neighbour offsets in the unused alpha channel of the fifth SH image; the visibility lookup follows that pointer and evaluates the source's depth moments from the source probe position rather than from the filled vertex. A second valid source on the other side of the exit surface is stored above the primary code. Final Raycast shading switches to that alternate source when the primary source is outside that surface while the shading point is inside and the shading normal is not aligned with the exit-plane normal, so exterior light baked at a roof or wall source is not borrowed into the interior or into upward-facing ground.
