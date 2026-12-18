//! Impostor view directions used by the GI metacubes.
//!
//! Instead of the 20 face normals of an icosahedron, each cube uses the 26
//! directions of a cube's faces, edges and vertices: every nonzero vector in
//! {-1, 0, 1}^3, normalized. Compared with the icosahedron set this lowers the
//! worst-case angular error from about 37.3 degrees to 27.6 degrees (and the
//! mean nearest-view error from about 18.0 to 15.5 degrees) for 30% more view
//! storage.
//!
//! Every view is orthographic from direction `n` (the direction from the cube
//! toward its view camera). `u` and `v` are the image right and up axes. The
//! bases are uploaded to the scene UBO so the CPU rasterizer and the GPU
//! raytracer agree on view selection and projection.

use glam::Vec3;

pub const VIEW_COUNT: usize = 26;
/// The views are tiled 13 by 2 in each cube's atlas layer (416 x 64 pixels).
pub const VIEW_COLS: usize = 13;
pub const VIEW_ROWS: usize = 2;
pub const VIEW_RES: u32 = 32;
pub const ATLAS_W: u32 = VIEW_COLS as u32 * VIEW_RES;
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
}

/// Returns the 26 orthonormal view bases, ordered by their integer direction
/// (x, y, z nested from -1 to 1, skipping zero).
pub fn view_bases() -> [ViewBasis; VIEW_COUNT] {
    let mut dirs = Vec::with_capacity(VIEW_COUNT);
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
    debug_assert_eq!(dirs.len(), VIEW_COUNT);

    let mut views: [ViewBasis; VIEW_COUNT] = [ViewBasis {
        n: Vec3::X,
        u: Vec3::Y,
        v: Vec3::Z,
    }; VIEW_COUNT];

    for (i, n) in dirs.into_iter().enumerate() {
        let up = if n.y.abs() > 0.92 { Vec3::X } else { Vec3::Y };
        // Camera sits at +n and looks along f = -n, so the image right axis is
        // s = normalize(f x up), and image up is v = s x f.
        let f = -n;
        let s = f.cross(up).normalize();
        let v = s.cross(f).normalize();
        views[i] = ViewBasis { n, u: s, v };
    }
    views
}

/// Select the view whose outward normal best opposes a ray direction, i.e.
/// the view looking at the cube face the ray enters through.
pub fn select_view_basis(views: &[ViewBasis; VIEW_COUNT], dir: Vec3) -> usize {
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
    fn twenty_six_distinct_and_well_distributed_views() {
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

        // Every direction should have a view within about 27.6 degrees. This
        // is the main improvement over the old 20-view icosahedron set (~37.3).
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
}
