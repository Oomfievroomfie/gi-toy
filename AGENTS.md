# gitoy project context

gitoy is a Rust/Vulkan 1.3 voxel renderer and procedural game world using `winit`, procedural textures, BC1/BC4 impostors, and progressive probe global illumination. `README.md` is the user-facing reference for controls, CLI options, modes, and scene contents; keep it in sync with behaviour changes.

## Important code

- `src/main.rs`: CLI and headless loop. `src/app.rs`: window input/camera.
- `src/vk.rs`: renderer, Vulkan resources, pipeline creation, GI scheduling, drawing, readback. Pipelines are created eagerly at boot; do not make them lazy.
- `src/trimesh_scene.rs`: generated triangle-mesh scene and pond.
- `shaders/common.glsl`: tracing, probe positions, interpolation, probe lookup and visibility.
- `shaders/gi_update.comp`, `gi_copy.comp`, `gi_surfel.comp`: probe history, updates, and optional surfel discovery.
- PATH: `shaders/path_shared.glsl`, `world_path.frag`, `path_blur.frag`, `path_fog.frag`. Water/composition: `tonemap.frag`.
- `shaders/world.frag`: opaque shading and water G-buffer writes. Per-mode shader variants are built by `build.rs`.

## Architecture and invariants

- The voxel world is 128 × 48 × 128, split into 1536 8³ metacubes. Each has four 32×32 impostor sets (34 tilted, 26 classic, Tammes 16 and 32) in BC1 color, BC4 depth, and BC1 normal atlases. Generation is incremental, at most 32 metacubes per frame; GI waits for it to finish.
- Trace types: IX (impostor tracing, default), J-TRACE, Raycast, and PATH. IX has no DDA: it walks the metacube grid, including the origin cube, using the active view directions with solid-angle weights and destination-lookup jitter. DDA remains only for the `T` reflection debug path.
- J-TRACE and Raycast use `VK_KHR_ray_query` over the same mesh as CSM and must remain separate. J-TRACE unconditionally jitters probe-origin radiance rays (and optional surfel-discovery rays); nine extra visibility-only rays, and all Raycast rays, stay at the probe center. Do not add direction jitter or checks/fallbacks to J-TRACE origin jitter.
- GI uses a 64 × 24 × 64 half-density staggered grid. Probe cell `c` is at `c * 2 + 0.5`, with +1 in x and z on odd y layers. Keep its five-node square-pyramid and four-node tetrahedron cells; weights must be nonnegative, sum to one, reproduce probe positions, and stay continuous. Do not replace them with a smooth slab.
- Each probe stores nine L2 SH RGB coefficients in eight `RGBA16F` images. `gi0.a` is history count and `gi1.a` is coverage confidence. The history is double-buffered. A same-size `RGBA16F` map stores mean hit normal and plane offset; keep the moment and normal maps in sync through history copy and validity fill.
- Visibility moments are 16 × 8 `RG16F` per probe (16 × 8 is fixed for this half grid). It is equirectangular: wrap x, clamp y. Chebyshev visibility must use the squared bound **per texel**, then bilinear-blend the results, with coverage-confidence shrinking toward 1. Do not bilinearly interpolate raw moments across depth discontinuities. This weighting is gated to J-TRACE/Raycast lookup; IX ignores it.
- Raycast/J-TRACE shoot 32 rotated Fibonacci radiance rays per probe per sweep plus nine center-origin, visibility-only rays; across 16 sweeps the latter cover the 128 bins. IX shoots active view directions. Probe sun-shadow rays use the selected trace mode and a 0.6 normal bias; sunlight stays inside GI updates even in ambient-only mode.
- GI is a fixed 16-sweep solve, eight z-slices per frame (eight frames per sweep), generation-swapped only after a whole sweep. Do not make convergence adaptive or increase the budget. Progress is submitted from the main thread on a compute-only queue family when available, otherwise on a second queue from the graphics family; never block the render thread or collapse this back onto the graphics queue. Shared resources use concurrent sharing when families differ.
- Probe validity is geometry-derived and filled once per sweep. Invalid vertices borrow the nearest valid probe (four horizontal axial neighbors first, then the 3×3×3 neighborhood), with negative coverage so update rays skip them, and a source-cell offset in `gi5.a` so moments come from the source probe's position. A second source across an exit surface can be used by final J-TRACE/Raycast shading. Never add nearest-probe search at sampling time.
- Raycast/J-TRACE normally use unit facing weight; IX and the explicit `sampleGiBounce(p, n, false)` opt-out use `max(0.5 + 0.5 * dot(n, probeDir), 0.05)`. There is no inverse-square weight. The final Chebyshev normalization uses the visibility-weighted denominator; do not inject non-GI hemisphere ambient when GI finds no coverage.
- `L` selects Raycast/J-TRACE interpolation and resets GI: pure Chebyshev (default), surfel + Chebyshev, or Chebyshev + normal planes. Surfel mode gates known final surfels to linked probes and keeps Chebyshev weighting; unknown surfels use Chebyshev; a known surfel with all probes denied falls back to bare barycentric weights; update shading gives unknown destinations zero radiance. Surfel lookups are active only in surfel mode, although Raycast radiance rays within 3 units still insert links. Normal mode applies only to final lookup: a stored hit normal/plane offset attenuates weights, with tolerance `max(0.08, 3.0 * sqrt(depthVariance))`, and the weighted sum is the denominator. Do not reconstruct the plane from depth, use a fixed denominator, bilateral filtering, or squared cosine weights. `K` disables the final Chebyshev/surfel visibility block for J-TRACE/Raycast only; the normal factor still applies in normal mode and GI updates are unaffected.
- PATH is probe-free: quarter-resolution opaque paths (32 cosine samples per pixel, up to four indirect hits after the primary hit, shadow ray per hit, 0.05 normal bias), an adaptive normal/distance-aware 9×9–17×17 blur, and a separate water-only quarter-resolution reflection pass storing only reflected-hit indirect light and its surface normal/distance. Full resolution retraces water reflections and supplies hit albedo/direct sun. PATH never reads or updates probe sweeps. Keep sample/bounce loop bounds runtime-opaque so they do not unroll, and keep the fixed type-4 `world_path`/`tonemap_path` variants separate from Raycast.
- PATH water fog is a quarter-resolution six-step Beer-Lambert march with local uniform-sphere path samples (four rotated directions), sampled with a 3×3 filter by `tonemap_path`. Every trace mode fogs underwater reflected-hit segments: probe modes at full resolution, PATH in its separate reflection-fog target. Do not reuse primary-view path fog for reflections.
- Water renders into a normal + linear-distance G-buffer with no color/depth write. Water color, Fresnel (Schlick, `F0=0.02`), reflections, glint, and fog are composed in `tonemap.frag`.
- `SCENE_EXPOSURE = 2.0` is applied exactly once at the end of `tonemap.frag`, before Reinhard and gamma. Keep all intermediate buffers linear and unexposed. CSM is only for final direct sunlight; ambient-only disables final direct sun, glint, reflected direct sun, and the sky disc, not sunlight baking inside GI.
- Before blaming interpolation or normalization for a lighting artifact, check probe placement and enclosure: a probe inside solid geometry, or geometry that is only outward-facing, can let rays pass through the back side and accept sky or indirect light. Ensure contributing probes occupy real air and that relevant geometry is enclosed or front-facing along probe rays; regular trimesh-house foundations are one case, with a second inward-facing lining inset by `0.02`.

## Build and workflow

```powershell
$env:CARGO_HOME = Join-Path (Get-Location) '.cargo-home'
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) 'target\testbuild'
& 'C:\Users\wareya\.cargo\bin\cargo.exe' build --release --offline
& 'C:\Users\wareya\.cargo\bin\cargo.exe' test --offline --quiet
```

- Use Git as `C:\Program Files\Git\cmd\git.exe`, stay on `main`, and work from this repository without searching for unrelated information or leaving the project directory.
- Keep fixes focused. Preserve `.cargo-home`; never delete it. Generated output belongs under untracked `target\` or `renders\`; never commit generated renders or delete the user's renders.
- Commit every completed experiment or deliverable immediately. Commit messages and committed text must contain no profanity.
- Use the in-code timers rather than external timing, and do not repeat benchmarks hoping for a better sample.
- Keep probes inspectable: use `--ambient-only` and temporarily flat albedo with final direct light zeroed to isolate GI shapes, but never zero sunlight inside `gi_update.comp`. Revert every diagnostic switch before committing.
- Shader size and constant-bound loops strongly affect cold pipeline creation. Prefer closed-form scalar math and runtime-opaque loop bounds; after changing shared shader or pipeline code, check cold initialization against a known-good build, remove instrumentation, and rerun tests.
- Questions from the user are real questions, not implicit change requests. Do not overengineer or add todo lists.
