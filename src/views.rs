//! Impostor view directions used by the GI metacubes.
//!
//! Instead of the 20 face normals of an icosahedron, each cube uses the cube's
//! faces, edges and vertices, with each horizontal face/edge direction split
//! into two directions tilted +/-15 degrees up/down. That gives 34 views.
//!
//! Every view is orthographic from direction `n` (the direction from the cube
//! toward its view camera). `u` and `v` are the image right and up axes. The
//! bases are uploaded to the scene UBO so the CPU rasterizer and the GPU
//! raytracer agree on view selection and projection.

use glam::Vec3;
use std::f32::consts::TAU;

pub const VIEW_COUNT: usize = 34;
/// Number of views in the original cube-direction set (also stored at runtime).
pub const CLASSIC_VIEW_COUNT: usize = 26;
/// Each view set is tiled 17 by 2 in a 544 x 64 half-layer. The classic and
/// 34-view sets live side by side in one 1088 x 64 layer per cube.
pub const VIEW_COLS: usize = 17;
pub const VIEW_ROWS: usize = 2;
pub const VIEW_RES: u32 = 32;
pub const ATLAS_W: u32 = VIEW_COLS as u32 * VIEW_RES * 2;
pub const ATLAS_H: u32 = VIEW_ROWS as u32 * VIEW_RES;
/// Half the diagonal of an 8x8x8 cube. Every point of the cube projects into
/// [-R, R] along any unit direction.
pub const BOUND_RADIUS: f32 = 4.0 * 1.732_050_8;

#[derive(Clone, Copy, Debug)]
pub struct ViewBasis {
    /// Direction from the cube toward the view camera.
    pub n: Vec3,
    /// Image +X axis.
    pub u: Vec3,
    /// Image +Y (up) axis.
    pub v: Vec3,
    /// Approximate spherical Voronoi weight (solid angle in steradians).
    pub weight: f32,
}

/// Returns the 34 orthonormal view bases. The horizontal cube-face and
/// horizontal edge directions are each split into up/down 15-degree tilts;
/// the remaining 18 vertical face/edge/vertex directions are unchanged.
pub fn view_bases() -> [ViewBasis; VIEW_COUNT] {
    let mut dirs = Vec::with_capacity(VIEW_COUNT);
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                if x == 0 && y == 0 && z == 0 {
                    continue;
                }
                if y == 0 {
                    let h = Vec3::new(x as f32, 0.0, z as f32).normalize();
                    let tilt = 15.0f32.to_radians();
                    dirs.push((h * tilt.cos() + Vec3::Y * tilt.sin()).normalize());
                    dirs.push((h * tilt.cos() - Vec3::Y * tilt.sin()).normalize());
                } else {
                    dirs.push(Vec3::new(x as f32, y as f32, z as f32).normalize());
                }
            }
        }
    }
    debug_assert_eq!(dirs.len(), VIEW_COUNT);
    build_views(dirs)
}

/// Returns the original 26 cube-face/edge/vertex view bases packed into the
/// first 26 slots of the shared view array.
pub fn view_bases_26() -> [ViewBasis; VIEW_COUNT] {
    let mut dirs = Vec::with_capacity(CLASSIC_VIEW_COUNT);
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                if x == 0 && y == 0 && z == 0 {
                    continue;
                }
                dirs.push(Vec3::new(x as f32, y as f32, z as f32).normalize());
            }
        }
    }
    debug_assert_eq!(dirs.len(), CLASSIC_VIEW_COUNT);
    build_views(dirs)
}

fn build_views(dirs: Vec<Vec3>) -> [ViewBasis; VIEW_COUNT] {
    let count = dirs.len();
    debug_assert!(count <= VIEW_COUNT);

    let mut views: [ViewBasis; VIEW_COUNT] = [ViewBasis {
        n: Vec3::X,
        u: Vec3::Y,
        v: Vec3::Z,
        weight: 0.0,
    }; VIEW_COUNT];

    for (i, n) in dirs.into_iter().enumerate() {
        let up = if n.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
        // Camera sits at +n and looks along f = -n, so the image right axis is
        // s = normalize(f x up), and image up is v = s x f.
        let f = -n;
        let s = f.cross(up).normalize();
        let v = s.cross(f).normalize();
        views[i] = ViewBasis {
            n,
            u: s,
            v,
            weight: 0.0,
        };
    }
    let placeholder = views[0];
    for view in views.iter_mut().skip(count) {
        *view = placeholder;
        view.weight = 0.0;
    }
    let weights = view_weights(&views, count);
    for (view, weight) in views.iter_mut().take(count).zip(weights) {
        view.weight = weight;
    }
    views
}

fn view_weights(views: &[ViewBasis; VIEW_COUNT], count: usize) -> [f32; VIEW_COUNT] {
    // Approximate the spherical Voronoi solid angle of each view direction by
    // deterministic uniform-sphere sampling, then normalize the total to 4π.
    // Use f64 here: advancing the golden-angle phase in f32 loses precision
    // badly by the end of the sample sequence and skews the weights.
    const SAMPLES: usize = 65536;
    let mut counts = [0u32; VIEW_COUNT];
    let golden = std::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    for i in 0..SAMPLES {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / SAMPLES as f64;
        let r = (1.0 - y * y).sqrt();
        let phi = i as f64 * golden;
        let (dx, dy, dz) = (r * phi.cos(), y, r * phi.sin());
        let mut best = 0usize;
        let mut best_dot = f64::NEG_INFINITY;
        for (j, view) in views.iter().take(count).enumerate() {
            let dot = view.n.x as f64 * dx + view.n.y as f64 * dy + view.n.z as f64 * dz;
            if dot > best_dot {
                best_dot = dot;
                best = j;
            }
        }
        counts[best] += 1;
    }
    let total: u32 = counts.iter().sum();
    let mut weights = [0f32; VIEW_COUNT];
    for (weight, count) in weights.iter_mut().zip(counts) {
        // TAU is 2π; a full sphere has 4π steradians.
        *weight = count as f32 * (2.0 * TAU) / total as f32;
    }
    weights
}

/// Select the view whose outward normal best opposes a ray direction, i.e.
/// the view looking at the face the ray enters through. Pass only the active
/// view-set slice (26 or 34 entries).
pub fn select_view_basis(views: &[ViewBasis], dir: Vec3) -> usize {
    let mut best = 0usize;
    let mut best_dot = f32::NEG_INFINITY;
    for (i, view) in views.iter().enumerate() {
        let d = view.n.dot(-dir);
        if d > best_dot {
            best_dot = d;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thirty_four_distinct_and_well_distributed_views() {
        let views = view_bases();
        assert_eq!(views.len(), VIEW_COUNT);
        for (i, v) in views.iter().enumerate() {
            assert!((v.n.length() - 1.0).abs() < 1e-5);
            assert!(v.n.dot(v.u).abs() < 1e-5);
            assert!(v.n.dot(v.v).abs() < 1e-5);
            assert!(v.u.dot(v.v).abs() < 1e-5);
            for (j, w) in views.iter().enumerate().skip(i + 1) {
                assert!(v.n.dot(w.n) < 0.99, "views {i} and {j} overlap");
            }
        }

        // The split horizontal views should keep worst-case coverage at least
        // as tight as the old 26-view set.
        let mut worst = 1.0f32;
        for i in 0..4000 {
            let y = 1.0 - 2.0 * (i as f32 + 0.5) / 4000.0;
            let r = (1.0 - y * y).sqrt();
            let a = i as f32 * 2.399_963;
            let d = Vec3::new(r * a.cos(), y, r * a.sin());
            let mut m = 0.0f32;
            for v in &views {
                m = m.max(v.n.dot(d).abs());
            }
            worst = worst.min(m);
        }
        assert!(worst > 0.88, "worst view dot {worst}");
    }

    #[test]
    fn both_view_sets_have_weights_and_opposites() {
        for (views, count) in [
            (view_bases(), VIEW_COUNT),
            (view_bases_26(), CLASSIC_VIEW_COUNT),
        ] {
            let active = &views[..count];
            let mut total = 0.0f32;
            for (i, v) in active.iter().enumerate() {
                assert!(
                    v.weight > 0.25 && v.weight < 0.7,
                    "bad weight {i}: {}",
                    v.weight
                );
                total += v.weight;
                assert!(
                    active.iter().any(|w| (v.n + w.n).length() < 1e-5),
                    "view {i} has no opposite"
                );
                assert!(views[count..].iter().all(|w| w.weight == 0.0));
            }
            assert!((total - 2.0 * TAU).abs() < 1e-4, "weights sum to {total}");
        }
    }
}
