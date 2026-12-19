//! Impostor view directions used by the GI metacubes.
//!
//! Instead of the 20 face normals of an icosahedron, each cube uses the cube's
//! faces, edges and vertices, with each horizontal face/edge direction split
//! into two directions tilted +/-15 degrees up/down. That gives 34 views.
//! Classic 26-view, Tammes 16-view, and Tammes 32-view sets are also stored.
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
/// Number of views in the Tammes 16-point orientation set.
pub const TAMMES_VIEW_COUNT: usize = 16;
/// Number of views in the Tammes 32-point orientation set.
pub const TAMMES32_VIEW_COUNT: usize = 32;
/// Each view set is tiled 17 by 2 in a 544 x 64 panel. The 34-view, classic
/// 26-view, Tammes 16-view, and Tammes 32-view sets live side by side in one
/// 2176 x 64 layer.
pub const VIEW_COLS: usize = 17;
pub const VIEW_ROWS: usize = 2;
pub const VIEW_RES: u32 = 32;
pub const ATLAS_W: u32 = VIEW_COLS as u32 * VIEW_RES * 4;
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

/// Returns the 16-point Tammes packing as orientation bases, stored in the
/// first 16 slots of the shared view array.
pub fn view_bases_16() -> [ViewBasis; VIEW_COUNT] {
    let dirs = [
        [-0.23060326872465742, 0.6620277974300613, 0.7131208368035569],
        [0.9456321914229032, 0.07152107545585346, 0.31727668415809535],
        [0.5004989022619666, 0.8284387018996222, 0.2513765423213458],
        [
            0.8296103806983675,
            -0.28925225205915195,
            -0.4775769581085532,
        ],
        [0.5399090317005211, -0.6935203303695875, 0.47699873045141744],
        [
            0.2348306476127611,
            -0.9186259082001602,
            -0.31777508984374797,
        ],
        [-0.315008998234722, -0.8745764858573959, 0.3686262353882115],
        [-0.6115364389029385, 0.29796650287763193, -0.732965993110722],
        [
            0.1420851403290255,
            -0.08037492912227061,
            -0.9865858724238206,
        ],
        [
            -0.9414048125347995,
            -0.32811918622595226,
            0.07806906280171333,
        ],
        [
            -0.5047262811500701,
            -0.5718405911295233,
            -0.6467222892811548,
        ],
        [
            -0.5258728265463524,
            -0.15846474602766636,
            0.8356714034634292,
        ],
        [
            -0.15612134548319428,
            0.9323600055195254,
            -0.32608426149102604,
        ],
        [-0.8338377595864712, 0.5458503628292509, 0.08223121114874413],
        [0.5975002337487693, 0.5540185735196228, -0.5797041408041247],
        [0.3290452033888906, 0.02259140946014155, 0.9440438985266352],
    ];
    build_views(
        dirs.iter()
            .map(|d| Vec3::from_array(*d).normalize())
            .collect(),
    )
}

/// Returns the 32-point Tammes packing as orientation bases, stored in the
/// first 32 slots of the shared view array.
pub fn view_bases_32() -> [ViewBasis; VIEW_COUNT] {
    let dirs = [
        [-0.6989969162100779, -0.6271212627278635, 0.3436891516522039],
        [0.49094980406068534, 0.7890158970065776, 0.3693537656010571],
        [
            -0.6313596063525844,
            -0.14417871881733418,
            0.7619695167829891,
        ],
        [0.7541356596265822, -0.635005629881686, -0.1674731527682662],
        [0.749086144459835, 0.5701674207277411, -0.3373115185091881],
        [-0.8689281351788155, 0.2535648424485949, -0.4250514869620921],
        [
            -0.6194268614158602,
            -0.24557962515156076,
            -0.7456547532651526,
        ],
        [
            -0.13458758780285052,
            -0.6669276017952992,
            -0.7328668058883422,
        ],
        [
            -0.1457890421105444,
            -0.9480679000251371,
            0.28268854264440335,
        ],
        [-0.06059938137375628, 0.03322932689683355, 0.997608904737273],
        [
            -0.5070170397229589,
            -0.8292384594192634,
            -0.2351537770279996,
        ],
        [0.4816656333173228, -0.4852994148791805, -0.7297141190897621],
        [-0.7395108435400934, 0.6716172530742219, 0.04532083030634095],
        [
            -0.9214543199986693,
            -0.3407150685784547,
            -0.18664184471701117,
        ],
        [
            -0.15515786157827297,
            -0.5733539228784471,
            0.8044820178912349,
        ],
        [0.4693593995118806, -0.7941680802427097, 0.3860036455960694],
        [0.8804454134574626, -0.3008174970204567, 0.36650335251954413],
        [0.4403531932574617, -0.3339848890011027, 0.8333925600261126],
        [-0.3424557898200864, 0.8337959911555409, -0.4330222594182083],
        [-0.5925020073468433, 0.485894066379035, 0.6425327443388448],
        [-0.39616239322083785, 0.3477842528747648, -0.849765539222367],
        [0.198987361922457, -0.945041173760838, -0.2594247669207374],
        [0.5655531894174745, 0.29305952726083395, 0.7708863103087115],
        [
            0.0360859098501853,
            -0.10518700980165163,
            -0.9937975146272361,
        ],
        [
            0.24667519452324785,
            0.9475266327527994,
            -0.20333378625073467,
        ],
        [0.5927637929362558, 0.14438579035442706, -0.792328107116964],
        [-0.9566187958777783, 0.11012578794316782, 0.2697272515027838],
        [0.9158593333783732, 0.32670863316770044, 0.2333734142472419],
        [-0.19898736192245597, 0.9450411737608384, 0.2594247669207364],
        [0.17353119936273367, 0.6299404543459711, -0.7570085513560085],
        [0.01907661930365872, 0.6308572458751018, 0.7756643719565985],
        [
            0.9550260950868671,
            -0.03802804204316095,
            -0.29407316389207283,
        ],
    ];
    build_views(
        dirs.iter()
            .map(|d| Vec3::from_array(*d).normalize())
            .collect(),
    )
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
/// view-set slice.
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
    fn all_view_sets_have_weights_and_opposites() {
        for (views, count) in [
            (view_bases(), VIEW_COUNT),
            (view_bases_26(), CLASSIC_VIEW_COUNT),
            (view_bases_16(), TAMMES_VIEW_COUNT),
            (view_bases_32(), TAMMES32_VIEW_COUNT),
        ] {
            let active = &views[..count];
            let mut total = 0.0f32;
            for (i, v) in active.iter().enumerate() {
                let (weight_min, weight_max) = if count == TAMMES_VIEW_COUNT {
                    (0.5, 1.2)
                } else {
                    (0.25, 0.7)
                };
                assert!(
                    v.weight > weight_min && v.weight < weight_max,
                    "bad weight {i}: {}",
                    v.weight
                );
                total += v.weight;
                if count != TAMMES_VIEW_COUNT && count != TAMMES32_VIEW_COUNT {
                    assert!(
                        active.iter().any(|w| (v.n + w.n).length() < 1e-5),
                        "view {i} has no opposite"
                    );
                }
                assert!(views[count..].iter().all(|w| w.weight == 0.0));
            }
            assert!((total - 2.0 * TAU).abs() < 1e-4, "weights sum to {total}");
        }
    }
}
