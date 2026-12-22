# gitoy project context

gitoy is a Rust/Vulkan 1.3 voxel renderer and procedural game world using `winit`, procedural textures, BC1/BC4 impostors, and progressive probe global illumination. `README.md` is the user-facing reference for controls, CLI options, modes, and scene contents; keep it in sync with behaviour changes.

## Important code

- `src/main.rs`: CLI and headless loop. `src/app.rs`: window input/camera.
- `src/vk.rs`: renderer, Vulkan resources, pipeline creation, GI scheduling, drawing, readback. Pipelines are created eagerly at boot.
- `src/trimesh_scene.rs`: generated triangle-mesh scene and pond.
- `shaders/common.glsl`: tracing, probe positions, interpolation, probe lookup and visibility.
- `shaders/gi_update.comp`, `gi_copy.comp`, `gi_surfel.comp`: probe history, updates, and optional surfel discovery.
- PATH: `shaders/path_shared.glsl`, `world_path.frag`, `path_blur.frag`, `path_fog.frag`. Water/composition: `tonemap.frag`.
- `shaders/world.frag`: opaque shading and water G-buffer writes. Per-mode shader variants are built by `build.rs`.

## Architecture and invariants

- The voxel world is 128 × 48 × 128, split into 1536 8³ metacubes. Each has four 32×32 impostor sets (34 tilted, 26 classic, Tammes 16 and 32) in BC1 color, BC4 depth, and BC1 normal atlases. Generation is incremental, at most 32 metacubes per frame; GI waits for it to finish.
- Trace types: IX (impostor tracing, default), J-TRACE, Raycast, and PATH. IX has no DDA: it walks the metacube grid, including the origin cube, using the active view directions with solid-angle weights and destination-lookup jitter. DDA remains only for the `T` reflection debug path.
- J-TRACE and Raycast are separate `VK_KHR_ray_query` modes over the same mesh as CSM. J-TRACE applies unconditional origin jitter to probe radiance rays (and optional surfel-discovery rays); the nine extra visibility-only rays and all Raycast probe rays start at the probe center. Direction jitter and origin checks/fallbacks are not part of either mode.
- The opaque and water world variants for J-TRACE and Raycast share a fixed-trace-type, non-ray-query final-shading shader. The world pass gathers the probe field and uses CSM for sunlight; only GI updates and the tonemap water-reflection path need ray queries. PATH reuses these variants, so the world indirect lookup keeps one runtime check selecting its path-GI texture without retaining the ray-mode probe/visibility branches.
- GI uses a 64 × 24 × 64 half-density cubic grid. Probe cell `c` is at `c * 2 + 0.5`. Interior cells interpolate trilinearly from their eight corner probes; weights are nonnegative, sum to one, reproduce probe positions, and stay continuous. Outside the y extent the endpoint layer is sampled bilinearly. A smooth two-layer slab is a different interpolation model.
- Each probe stores nine L2 SH RGB coefficients in eight `RGBA16F` images. `gi0.a` is history count and `gi1.a` is coverage confidence. The history is double-buffered. A same-size `RGBA16F` map stores mean hit normal and plane offset. History copy and validity fill carry the moment and normal maps together, so both stay in sync with the history generation.
- Visibility moments are 16 × 8 `RG16F` per probe (16 × 8 is fixed for this half grid). It is equirectangular: wrap x, clamp y. `giProbeVisibility` evaluates the squared bound **per texel**, then bilinearly blends those per-texel results, with coverage-confidence shrinking toward 1. Interpolating raw moments is a different filter and can mix depth discontinuities. This weighting is gated to J-TRACE/Raycast lookup; IX ignores it.
- Raycast/J-TRACE shoot 32 rotated Fibonacci radiance rays per probe per sweep plus nine center-origin, visibility-only rays; across 16 sweeps the latter cover the 128 bins. IX shoots active view directions. Probe sun-shadow rays use the selected trace mode and a 0.6 normal bias; sunlight stays inside GI updates even in ambient-only mode.
- GI is a fixed 16-sweep solve, eight z-slices per frame (eight frames per sweep), generation-swapped only after a whole sweep. There is no adaptive convergence path. Progress is submitted from the main thread on a compute-only queue family when available, otherwise on a second queue from the graphics family; the render thread does not wait on it. Shared resources use concurrent sharing when families differ.
- Probe validity is geometry-derived and filled once per sweep. Invalid vertices borrow the nearest valid probe (four horizontal axial neighbors first, then the 3×3×3 neighborhood), with negative coverage so update rays skip them, and a source-cell offset in `gi5.a` so moments come from the source probe's position. A second source across an exit surface can be used by final J-TRACE/Raycast shading. The nearest-valid probe search exists only in this update-time fill; sampling uses the fixed interpolation cells and does not search for another probe.
- Raycast/J-TRACE normally use unit facing weight; IX and the explicit `sampleGiBounce(p, n, false)` opt-out use `max(0.5 + 0.5 * dot(n, probeDir), 0.05)`. There is no inverse-square weight. The final Chebyshev normalization uses the visibility-weighted denominator. When GI is enabled and no contributing probe has positive weight, `sampleGiBounceInternal` returns zero; `world.frag` uses `hemisphereAmbient` only in its no-GI branch.
- `L` selects the probe interpolation mode and resets GI: pure Chebyshev (default), surfel + Chebyshev, Chebyshev + normal planes, or pure probe interpolation. The surfel table is allocated only while GI is on and surfel mode is active for J-TRACE/Raycast; permission is a runtime uniform, not a shader variant. Outside that state no link is inserted or read. Surfel mode gates known final surfels to linked probes and keeps Chebyshev weighting; unknown surfels use Chebyshev; a known surfel with all probes denied falls back to bare trilinear weights; update shading gives unknown destinations zero radiance. Normal mode applies only to final lookup: a stored hit normal/plane offset attenuates weights, with tolerance `max(0.08, 3.0 * sqrt(depthVariance))`, and the weighted sum is the denominator. This factor reads the stored plane offset from `gi_update.comp`; reconstructing a plane from mean depth would compute a different quantity. Fixed-denominator attenuation, bilateral filtering, and squared-cosine weighting are separate weighting formulas, not algebraic rewrites of this factor. Pure probe mode bypasses all Chebyshev visibility, surfel gating, and normal-plane weighting in both final shading and GI bounces; it uses the existing `u.water_params.z` bypass flag rather than adding a shader variant. `K` disables the final Chebyshev/surfel visibility block for J-TRACE/Raycast only; the normal factor still applies in normal mode.
- PATH is probe-free: quarter-resolution opaque paths (32 cosine samples per pixel, up to four indirect hits after the primary hit, shadow ray per hit, 0.05 normal bias), an adaptive normal/distance-aware 9×9–17×17 blur, and a separate water-only quarter-resolution reflection pass storing only reflected-hit indirect light and its surface normal/distance. Full resolution retraces water reflections and supplies hit albedo/direct sun. PATH never reads or updates probe sweeps. Its sample/bounce loop bounds come from the UBO and stay opaque to the compiler, so the loops remain rolled; the fixed type-4 `world_path` and `tonemap_path` variants are separate from the Raycast variant.
- PATH water fog is a quarter-resolution six-step Beer-Lambert march with local uniform-sphere path samples (four rotated directions), sampled with a 3×3 filter by `tonemap_path`. Every trace mode fogs underwater reflected-hit segments: probe modes at full resolution, PATH in its separate reflection-fog target. Primary-view path fog is a different buffer for a different ray from that reflection fog target.
- Water renders into a normal + linear-distance G-buffer with no color/depth write. Water color, Fresnel (Schlick, `F0=0.02`), reflections, glint, and fog are composed in `tonemap.frag`.
- `SCENE_EXPOSURE = 2.0` is applied exactly once at the end of `tonemap.frag`, before Reinhard and gamma. All intermediate buffers are linear and unexposed. CSM is only for final direct sunlight; ambient-only disables final direct sun, glint, reflected direct sun, and the sky disc, not sunlight baking inside GI.
- Regular trimesh-house foundations include a second inward-facing stone lining inset by `0.02`. It closes the foundation shell from the inside for probes that fall in the slab.

## Evaluation reminders

- When a GI artifact could be an interpolation or normalization problem, first check probe placement and enclosure. A probe inside solid geometry, or geometry with only an outward-facing surface, can let rays pass through the back side and pick up sky or indirect light. For the contributing probe, inspect its `giProbePosition`, the hit and face orientation, and whether that side of the mesh is enclosed. The regular-house foundation lining is one concrete instance of this check.
- To isolate the GI indirect field, render with `--ambient-only` and temporarily set non-water `world.frag` albedo to 1 with final direct light zeroed. Leave the sun term in `gi_update.comp` intact: it is the energy the probe solver transports, and zeroing it changes the system being measured. Restore these edits after the comparison.
- Cold-start pipeline creation is its own evaluation: compare the per-pipeline cold timings and initialization total against a known-good build on the same machine and driver state. Instrument the pipeline creation calls, then remove the instrumentation and rerun tests.
- Performance evidence comes from the in-code timers in a stated run state; repeated runs selected for a favorable sample are not additional evidence.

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
- Use the in-code timers rather than external timing.
- Shader size and constant-bound loops strongly affect cold pipeline creation. Closed-form scalar math and runtime-opaque loop bounds keep that expansion down.
- Questions from the user are real questions, not implicit change requests. Do not overengineer or add todo lists.
