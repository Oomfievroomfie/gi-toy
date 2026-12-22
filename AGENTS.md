# gitoy project context

gitoy is a small Rust/Vulkan 1.3 voxel renderer and procedural game world using `winit`, procedural terrain/caves/trees, atlas textures, and an impostor-based global illumination system. The normal scene is 128 × 48 × 128 cubes, grouped into 8³ metacubes whose impostors are rasterized into BC1 color/normal and BC4 depth texture arrays. Trace modes are all-impostor IX (default), jittered hardware raytracing J-TRACE, hardware Raycast through Vulkan ray queries over the triangle mesh, and probe-free low-resolution PATH. Shaders are GLSL under `shaders/` and are compiled to SPIR-V by `build.rs`.

Important code:

- `src/main.rs`: window/headless CLI and run loop.
- `src/vk.rs`: renderer, Vulkan resources, pipeline creation, CPU GI scheduling, drawing and readback. Pipelines are created eagerly at boot; do not create them lazily.
- `shaders/common.glsl`: shared shading G-buffer and GI code, including probe positions, interpolation cells/weights, probe sampling, validity filling and visibility.
- `shaders/gi_update.comp`: progressive probe update; accumulates indirect and direct-sun lighting into probes. Sunlight inside probe updates is essential and is not a debug leak.
- `shaders/world.frag`: opaque scene shading. `tonemap.frag` handles water/composition/fog; `impostor_trace.frag` and billboard/compress shaders support tracing/debug views.

The current GI grid is the half-density staggered grid: 64 × 24 × 64 probes, alternating y layers horizontally offset by half a coarse cell. The staggered lattice is two square lattices; each probe sits over the center of a square in the neighboring layer. Its cells are five-node square pyramids plus the separate smaller four-node tetrahedra filling gaps. Interpolation weights must be nonnegative, sum to one, reproduce probe positions, and remain continuous across cells. Do not replace cells with a smooth-slab blend or discard one interpolation family. The full-density direct-grid experiment remains historical reference only.

GI is progressively accumulated over a fixed 16-sweep budget. The main render thread submits graphics work and GI progress is scheduled on the compute-only queue family when available; shared buffers are created for both families. Do not add blocking render waits or collapse this scheduling back onto the graphics queue.

J-TRACE uses pure deterministic per-ray 3D sub-probe origin jitter on every probe ray: the origin is displaced unconditionally with no bounds check, occlusion check, visibility nudge or fallback. Raycast is the same hardware raytracing path without probe-origin jitter. The jittered probe rays populate the visibility moments used by the Chebyshev visibility term. IX origins are not jittered; they jitter the destination impostor lookup.

## Settled GI decisions and historical boundaries

- The staggered half grid is the only current GI density. Probe origins are anchored at `(c + 0.5) * 2` coarse-relative coordinates plus the half-step horizontal offset on odd layers; do not restore the earlier origin that placed probes on integer boundaries. The accepted full-density direct-grid reference is historical commit `dd108ee`; it is useful for image comparison only, not the shipping layout.
- Per-probe visibility moments are RG16F 16×8 texels. `GI_VIS_W=16` and `GI_VIS_H=8` are exclusively for the low-density half grid and their 96 MiB footprint. Never combine the full-density grid with 16×8 moments; full-density moments stay 8×4. This restriction is documented in the shader constants and consumers.
- Chebyshev moment weighting is gated to the probe ray-query modes `TRACE_TYPE == 1` (J-TRACE) or `TRACE_TYPE == 3` (Raycast) in the radiance lookup and water-fog lookup. The 16×8 moment map is equirectangular, with longitude wrapping on x and clamped latitude on y; it is not octahedral and has no torus-style wrapping on the polar rows. The accepted visibility filter evaluates the squared bound per moment texel, bilinearly blends the per-texel results, and shrinks under-sampled moments toward 1 by `gi1.a` coverage confidence. Do not replace it with one bilinear interpolation of raw moments: mixing moments across depth discontinuities lets an open-sky texel mask a near-wall texel and produces black interpolation wedges. That Chebyshev visibility filter was the only reversion needed for the black seams; keep the rest of the unified interpolation model (unit facing weight, normalized visibility denominator, and Chebyshev weighting in Raycast/J-TRACE GI updates), and use `L` to cycle the interpolation modes documented below. The 64 MiB exact-key table (`1<<23` two-word slots) stores a 1-unit cell, a 26-class quantized normal, and the probe cell. Sweep-start all-node discovery shoots deterministic Fibonacci directions out to 5 world units; primary Raycast hits within 3 units also insert links. With surfels enabled, known surfels gate to linked probes, unknown or all-denied final surfels fall back to pure Chebyshev interpolation, and GI updates skip unknown destination surfels. Sampling never substitutes nearest probes; `giNearestValidProbe` is update-time validity filling only. `sampleGiBounce(p, n, false)` is the explicit dynamic-geometry opt-out path; do not force dynamic objects through the static index.
- The hybrid impostor I mode and its origin-cube voxel DDA are removed. The standalone DDA trace mode remains removed. DDA traversal remains only for the water-reflection DDA debug toggle; do not restore it as a GI trace mode.
- J-TRACE (trace type 1) and Raycast (trace type 3) both use the hardware ray-query geometry path and must remain separate modes. J-TRACE adds pure per-ray probe-origin jitter with no checks or fallbacks; Raycast starts probe rays at the probe center. Do not collapse J-TRACE into Raycast, remove Raycast, add direction jitter, or bypass the probe-origin jitter.
- PATH (trace type 4) is a separate probe-free ray-query mode. It renders a quarter-width/height surface and indirect buffer, traces 32 independent cosine-weighted paths per low-resolution pixel with up to four indirect surface hits after the primary hit and a shadow ray at each hit, then applies an adaptive 9×9–17×17 surface-aware blur keyed by normal and camera distance (wider in dark areas) into a filtered target sampled bilinearly by full-resolution shading. It must not run or read the GI probe sweep field. Keep its sample and bounce loop bounds runtime-opaque from the UBO so the driver does not unroll the path sampler.
- PATH's direct-sun next-event shadow origins use a 0.05 normal bias, matching its bounce rays. Do not reuse the probe updater's 0.6 bias: at door and wall corners it walks the shadow origin past the occluder and spills sunlit GI into adjacent interiors.
- `tonemap_ray.spv` stays a fixed trace-type 3 ray-query variant and `tonemap_path.spv` is the fixed 4 variant. PATH needs its own variant for the water-body, fog, and reflected-hit branches. Do not make the hot Raycast tonemap runtime (it measured 22.9 ms vs 2.6 ms), and do not ship PATH on the fixed-3 variant (it reads cleared probes and hemisphere ambient floods the fog).
- PATH reflection lighting uses its own quarter-resolution raw/surface/filtered targets and a water-only path pass against the opaque path depth. That pass traces the mirror ray and writes only the 32-sample `pathSample` indirect lighting at the reflected hit plus a hit normal/camera-distance surface buffer — never hit albedo, direct sun, or sky color. `path_reflection_blur_pipeline` blurs only that indirect lighting, and `tonemap_path` retraces the reflection ray at full resolution and combines the filtered reflected-hit indirect with high-resolution hit albedo and CSM direct sunlight (or sky on a miss). Do not blur final reflection color, project a reflected hit into the primary-view path buffer, or path-sample reflection hits per full-resolution water pixel.
- PATH water fog matches the probe reference's six-step Beer-Lambert raymarch and per-pixel branch segmentation, but `path_fog.frag` estimates the isotropic incident radiance at each world-space march point with local uniform-sphere path samples (four rotated quadrature directions, each traced through `pathSample`) rather than a screen-space surface field. It writes quarter-res RGBA in-scatter/transmit, sampled by `tonemap_path` with a 3×3 filter. Do not replace this with a constant or surface-light lookup: different depths along the view ray see different local lighting and require the raymarch.
- Underwater camera reflections that hit geometry are fogged along the reflection segment in every trace mode. Probe modes call `waterFogMarch` from the reflection origin to the hit using `rh.t`; PATH's water-only reflection pass runs `pathWaterFogMarch` locally at quarter resolution into `reflection_fog`, and full-resolution PATH shading applies its 3×3-filtered in-scatter with exact `exp(-0.11 * rh.t)` transmittance. Do not leave reflected hits fogless or reuse the primary-view `path_fog` buffer for a different ray. Both fog functions return unexposed in-scatter: attenuate the unexposed reflection term and add `inScatter * fresnel` before the single final exposure in tonemap.
- The current five-node square-pyramid coordinates are closed-form scalar barycentric weights around the pyramid centroid; the separate gap tetrahedra stay ordinary four-node barycentric. Earlier tensor-product weights, tetrahedral splits of pyramids, mean-value coordinates, quadrant coordinates, and the smooth two-layer slab were rejected experiments, not fallbacks to reintroduce.
- Facing preference is the smooth bounded term `max(0.5 + 0.5 * dot(n, probeDir), 0.05)`: a tangent probe keeps half weight instead of collapsing to the floor. The inverse-square distance weight was removed because the interpolation kernel already carries proximity; do not restore it. The accepted fallback architecture uses fixed per-vertex validity filling before interpolation, with negative coverage marking filled vertices so GI update rays still reject them. A filled vertex borrows its source's SH radiance and stores one-based source neighbour offsets in the otherwise unused `gi5.a` channel; `giProbeVisibility` resolves that pointer and evaluates the source's moments from the source probe position. A second valid source on the other side of the exit surface is packed above the primary code; final Raycast shading switches to it when the primary source is outside that surface, the shading point is inside, and the shading normal is not aligned with the exit-plane normal (`dot(n, planeNormal) < 0.25`). Do not disable Chebyshev visibility for filled vertices: that leaks light across dark ceilings and walls.
- Missing-probe neighbors prefer the four axially adjacent horizontal probes first, then the closest remaining valid probe by actual lattice position. This ordering differs between staggered and regular lattices because their physical neighbor distances differ. The current implementation checks the immediate 3×3×3 neighborhood only; the wider radius-2 search was inherited and removed.
- GI progress runs on the compute-only queue family, driven by main-thread permits with an in-flight fence and no independent worker thread or generation/permit handshake. Shared buffers/images use concurrent sharing when the graphics and GI families differ. The older same-family and worker measurements are obsolete; do not undo this scheduling to chase old timings.
- The fixed 16-sweep budget is intentional. Do not make convergence use extra sweeps, lazy pipelines, or special diagnostic-only shader variants to hide a cost.
- Raycast and J-TRACE also shoot nine visibility-only, center-origin rays per probe per sweep. Across the 16 sweeps their 144 directions cover all 128 bins of the 16×8 moment map. They update visibility moments only and never contribute to SH lighting.
- PATH never schedules probe sweeps. Switching to it clears the probe history once, then `gi_progress_wanted` and `schedule_gi_progress` keep GI updates inactive. The quarter-size target has an opaque-only primary path pass (its raw/surface/filtered triplet feeds world shading, water body, and fog) followed by a water-only reflection path pass sharing the opaque path depth (its raw/surface/filtered triplet carries reflected-hit indirect lighting only). Both use the adaptive surface-aware blur; full-resolution world/tonemap shading supplies direct sunlight, albedo, and sky hits.
- Scene linear exposure is `SCENE_EXPOSURE = 2.0`, written to `u.gi_params.x` and applied exactly once at the very end of `tonemap.frag`, immediately before Reinhard `c / (1 + c)`. All world, sky, billboard, impostor-trace, water, reflection, fog and path shading stays unexposed through all intermediate buffers and composition. Do not fold exposure into intermediate shading, GI, fog or reflection terms, and do not fold it into the tonemap curve or gamma step.
- `K` toggles IX-style final GI lookup for Raycast and J-TRACE. While enabled, final shading keeps the normal kernel and facing weights but skips Chebyshev distance-moment weighting. GI probe updates keep their exact visibility masking and are unaffected.
- `L` cycles Raycast/J-TRACE GI interpolation: pure Chebyshev (default) -> surfel+Chebyshev -> renormalized opposite-normal weighting, and resets GI accumulation. GI bounce shading follows pure Chebyshev or surfel+Chebyshev; the normal mode applies only to final lookup, using a same-resolution RGBA16F world-normal history accumulated from the same front-surface hits as the moment map. Only strongly opposite normals are downweighted: `smoothstep(-0.95, -0.35, dot(normalizedRecordedNormal, shadingNormal))` multiplies the probe weight, and the normal-weighted sum is the denominator (visibility-style renormalization). Do not use fixed-denominator agreement attenuation, plane tests, bilateral texel filtering, squared cosine weights, or hard agreement: those produced torn grass/tree shading, dark pinches, wall streaks, or bright redistribution patches from coarse 16x8 normal bins. GI probe history, ping-pong copy, and fillInvalidProbe must keep the normal map in sync with the visibility moments.
- `P` cycles probe debug: off -> unlit, depth-tested wireframe spheres at every GI probe center -> spheres plus lines from each probe to every linked surfel. Both overlays are rendered through procedural line-list pipelines after the opaque world pass.
- **Foundation GI-leak lesson:** the bright triangle on the regular-house floor originally came from a GI probe embedded in the solid foundation slab, not from interpolation weights or normalization. The outward-only foundation shell was hit from behind, so rays from the embedded probe leaked sky/indirect energy through it. `push_house` now emits a second inward-facing foundation shell inset by `0.02` for regular houses; exterior rays still hit the original shell first, while interior rays hit a front-facing lining. Keep this duplication when touching house geometry. Do not spend another debugging cycle treating that triangle as a denominator/Chebyshev artifact before checking whether the probe is inside solid geometry.
- `M` cycles the final direct-sunlight mode: sun+shadow (CSM), just sun (unshadowed), and ambient only (no direct sun, glint, reflected direct sun, or sky sun disc). It is independent of `G`: ambient only leaves the selected GI or hemisphere indirect source and GI probe sunlight baking unchanged. `shadow_params.x` encodes the three modes as 1, 0.5, and 0.

Useful historical measurements, not repeated-benchmark targets: the accepted full-density reference was roughly 1.8 ms post-convergence and about 12.5 s to converge in the old benchmark; staggered half grid cut probe count and post tick time. After the compute-only queue fix, a 2500-frame Raycast trial measured about 3.37 ms active frames and 13.26 s convergence. Cold pipeline creation had been reduced from about 30 s to 7.5 s by rolling loops and restoring eager generic update pipelines. The barycentric candidate's measured baseline in the same session was about 10.8–11.4 s initialization versus the untouched `9dd07b8` reference at 11.41 s; use fresh cold measurements each time, not these numbers as a substitute.

## Build and run

From the repository root on Windows:

```powershell
$env:CARGO_HOME = Join-Path (Get-Location) '.cargo-home'
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) 'target\testbuild'
& 'C:\Users\wareya\.cargo\bin\cargo.exe' build --release --offline
& 'C:\Users\wareya\.cargo\bin\cargo.exe' test --offline --quiet
```

Use Git explicitly as `C:\Program Files\Git\cmd\git.exe`. Hardware Raycast diagnostics use:

```powershell
& target\testbuild\release\gitoy.exe --headless --trimesh --raycast --frames 1600 `
  --camera 81.80,15.93,18.20,-0.667,-0.183 --out target\output.png
```

Other regression cameras include door `70.64,21.13,82.01,-1.978,0.372`, thick foliage `77.33,15.20,108.56,4.910,0.323`, wall `78.50,25.57,51.17,-10.411,-0.378`, and cave `120.04,18.06,61.67,-0.959,-0.073`.

## Working conventions

- **IMPORTANT: Do not search for unrelated information, and do not leave the project directory.** Work from the repository and the context already available in it.
- Keep fixes focused; do not mix diagnostic edits or unrelated cleanup into a candidate. Preserve experiments as commits and keep generated renders/output binaries under untracked `target/` or `renders/`. Never delete `.cargo-home`.
- Commit every completed experiment and deliverable immediately. Do not leave finished source or instruction changes uncommitted, and do not commit generated renders. Commit messages and committed text must contain no profanity.
- Use the in-code timers (`headless: initialization`, `GI convergence reached`, `convergence-active`, `post-convergence`, `headless: done`); wall-clock timing outside the program is not useful. Do not repeat benchmark trials hoping for a favorable sample.
- Read shader changes against `git diff` before judging them. Track every temporary diagnostic switch and restore it before shipping. Do not revert a candidate merely because the user rejects an explanation of an experiment; discard only the specific invalid experiment.
- Shader code size and constant-bound loops strongly affect cold pipeline compilation. After changing `common.glsl`, check the cold-boot gate below before calling the work finished.
- Do not add todo lists, overengineer, or repeat benchmark trials. Questions from the user are real questions: answer them directly and do not treat them as implicit change requests.

## GI indirect-lighting diagnostics

Pixelated albedo and direct sun shadows can hide or imitate indirect-light artifacts. Do not judge GI interpolation, visibility, or weighting changes from the normal textured image alone.

To isolate the GI indirect field, keep sunlight **inside GI probe updates** (it is what GI transports), but remove it from final shading:

1. Preserve the current executable, output image, and `git diff` before diagnostic edits.
2. Pass `--ambient-only` so final direct sunlight is disabled.
3. In `shaders/world.frag`, temporarily set the non-water `albedo` to `vec3(1.0)` after the atlas lookup, and after final-pass direct light is computed set `direct = vec3(0.0);`.
4. Do **not** zero direct sun in `shaders/gi_update.comp`. The sun baked into probes is required for GI to do anything.
5. Leave probe updates, traversal, validity filling, facing weights, and visibility moments at shipping settings unless isolating those layers.

Render a fixed camera with `--headless --trimesh --raycast`, preserve that flat GI-only image as the baseline, and inspect indirect-light shapes rather than texture pixels or CSM shadows.

To isolate the source of a GI shape, save one output per step:

1. **Pure interpolation baseline:** in `sampleGiBounceInternal`, temporarily use `if (false && g0.a <= 0.0)`, `float normalWeight = 1.0;`, `exactBake = false;`, and `} else if (false && (TRACE_TYPE == 1 || TRACE_TYPE == 3)) {`. Do not alter the interpolation weights themselves. Black missing-probe holes are expected and are the point of this baseline; do not fill them.
2. Re-enable invalid-probe validity coverage. Compare plain skipping/renormalization with fixed per-vertex filling; plain skipping can change the interpolation basis and reintroduce angular bands.
3. Re-enable only the facing `normalWeight`.
4. Re-enable only `exactBake = TRACE_TYPE == 1 || TRACE_TYPE == 3`.
5. Re-enable only the Chebyshev visibility-moment multiplier.
6. Restore full shading (atlas albedo, final direct sun, CSM) only afterward as a separate step.

Every diagnostic edit must be reverted before shipping. Keep baseline images and executables distinct from shipping artifacts.

## Cold-boot regression gate

This is independent of GI debugging and applies to every shader or renderer change.

- Establish the most recent known-good revision and build it untouched in a separate worktree/target on the same machine, driver, and power state.
- Instrument every `create_compute_pipelines` and `create_graphics_pipelines` call with an in-code `Instant`; record SPIR-V byte sizes and elapsed time for every pipeline. Also use the existing `headless: initialization` timer.
- Use a genuinely cold run without a warm driver pipeline cache. Warm reruns are attribution tools, not release measurements.
- Compare every pipeline row, not only total initialization. No accepted change may regress cold initialization beyond the reference, and no material per-pipeline regression is allowed even if a faster pipeline hides it in the total. Investigate small increases beyond measurement noise too.
- When regressed, compile isolated variants to attribute the cost. Generic indexed arrays, constant-bound nested loops, and cross-product/matrix helpers can be expanded into every containing shader. Prefer closed-form scalar expressions and runtime-opaque loop bounds.
- Remove boot instrumentation before delivery, rebuild, run tests, and record the final uninstrumented cold initialization time against the reference. A change is not finished until this gate passes.
