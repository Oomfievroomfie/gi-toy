//! Large procedural triangle-mesh scene for exercising the impostor GI path
//! without voxel geometry.
//!
//! The visible world is a dense heightfield with a settlement of hollow
//! houses (plus an outlying thick-walled variant), watchtowers, trees, rocks,
//! fences, a gatehouse wall, an over-ground
//! tunnel, a painted market canopy, a blue cistern, colored banners and a
//! quarry pond, plus a few abstract tori.
//! Every source triangle is clipped against the 8x8x8 metacube bounds it
//! overlaps; those clipped pieces become the impostor source geometry,
//! ordered by cube. A coarse voxel occupancy grid is built only to tell GI
//! which probe cells are solid. Metacube existence is separate chunk-lattice
//! metadata, true when a chunk contains voxels or any non-empty impostor
//! sheet.

use crate::blocks::{self, block_layer};
use crate::mesh::{ImpostorRange, ImpostorVertex, WorldVertex};
use crate::noise::{splitmix64, Perlin};
use crate::world::{index, World, CUBE, CUBE_COUNT, NCX, NCY, NCZ, WX, WY, WZ};
use glam::Vec3;

pub struct TrimeshData {
    pub world: World,
    pub world_mesh: Vec<WorldVertex>,
    pub impostor_mesh: Vec<ImpostorVertex>,
    pub ranges: Vec<ImpostorRange>,

    pub water_volume: WaterVolume,
    pub triangles: usize,
    pub tori: usize,
    pub houses: usize,
    pub trees: usize,
    pub rocks: usize,
    pub props: usize,
}

/// One occupied water column of the quarry pond. The surface is at `top`;
/// the terrain bottom closes the volume so a camera inside the ground is not
/// classified as underwater.
#[derive(Clone, Copy)]
pub struct WaterVolumeCell {
    x0: f32,
    x1: f32,
    z0: f32,
    z1: f32,
    bottom: f32,
    top: f32,
}

#[derive(Clone)]
pub struct WaterVolume {
    cells: Vec<WaterVolumeCell>,
}

impl WaterVolume {
    pub fn contains(&self, p: Vec3) -> bool {
        self.cells.iter().any(|c| {
            p.x >= c.x0 && p.x < c.x1 && p.z >= c.z0 && p.z < c.z1 && p.y > c.bottom && p.y < c.top
        })
    }
}

#[derive(Clone, Copy)]
struct ClipVertex {
    p: Vec3,
    uv: [f32; 2],
    n: Vec3,
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn terrain_height(terrain: &Perlin, detail: &Perlin, mountain: &Perlin, x: f32, z: f32) -> f32 {
    let continental = terrain.fbm(x * 0.010, 3.17, z * 0.010, 4, 2.0, 0.5);
    let hills = detail.fbm(x * 0.041, 9.31, z * 0.041, 3, 2.0, 0.5);
    let mask = smoothstep(
        0.02,
        0.40,
        mountain.fbm(x * 0.014, 1.23, z * 0.014, 3, 2.0, 0.5),
    );
    let ridge = 1.0 - mountain.fbm(x * 0.028, 7.71, z * 0.028, 4, 2.0, 0.5).abs();
    let peaks = smoothstep(0.25, 0.85, ridge);
    let raw = 14.0 + continental * 8.0 + hills * 2.7 + mask * (1.0 + peaks * 13.0);
    // A small flatter village clearing makes the non-heightfield structures
    // read as an inhabited game-world settlement rather than noise + props.
    let d = ((x - 64.0).powi(2) + (z - 70.0).powi(2)).sqrt();
    let town = 1.0 - smoothstep(18.0, 34.0, d);
    let mut h = raw * (1.0 - town) + 20.5 * town;
    // A quarry pond inside the clearing, with its water surface near the rim.
    let pond_d = ((x - 57.0).powi(2) + (z - 73.0).powi(2)).sqrt();
    let pond = 1.0 - smoothstep(2.8, 6.5, pond_d);
    h = h * (1.0 - pond) + 10.8 * pond;
    h
}

fn clip_plane(poly: &mut Vec<ClipVertex>, axis: usize, plane: f32, keep_above: bool) {
    if poly.is_empty() {
        return;
    }
    let distance = |v: &ClipVertex| {
        if keep_above {
            v.p[axis] - plane
        } else {
            plane - v.p[axis]
        }
    };
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = *poly.last().unwrap();
    let mut prev_d = distance(&prev);
    let mut prev_in = prev_d >= 0.0;
    for &cur in poly.iter() {
        let cur_d = distance(&cur);
        let cur_in = cur_d >= 0.0;
        if cur_in != prev_in {
            let t = prev_d / (prev_d - cur_d);
            out.push(ClipVertex {
                p: prev.p.lerp(cur.p, t),
                uv: [
                    prev.uv[0] + (cur.uv[0] - prev.uv[0]) * t,
                    prev.uv[1] + (cur.uv[1] - prev.uv[1]) * t,
                ],
                n: prev.n.lerp(cur.n, t),
            });
        }
        if cur_in {
            out.push(cur);
        }
        prev = cur;
        prev_d = cur_d;
        prev_in = cur_in;
    }
    *poly = out;
}

#[allow(clippy::too_many_arguments)]
fn push_triangle_with_normals(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    mut p: [Vec3; 3],
    mut uv: [[f32; 2]; 3],
    mut normals: [Vec3; 3],
    layer: u32,
) {
    if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() < 1e-16 {
        return;
    }
    // Keep triangle winding consistent with the supplied shading normals.
    // Normal-bearing primitives are built with their own natural vertex
    // order, which is not always counter-clockwise.
    if (p[1] - p[0])
        .cross(p[2] - p[0])
        .dot(normals[0] + normals[1] + normals[2])
        < 0.0
    {
        p.swap(1, 2);
        uv.swap(1, 2);
        normals.swap(1, 2);
    }
    for i in 0..3 {
        world_mesh.push(WorldVertex {
            pos: p[i].to_array(),
            normal: normals[i].to_array(),
            uv: uv[i],
            layer: layer as f32,
        });
    }

    let mn = p[0].min(p[1]).min(p[2]);
    let mx = p[0].max(p[1]).max(p[2]);
    let lo = |v: f32, n: i32| ((v / CUBE as f32).floor() as i32).clamp(0, n - 1);
    let cx0 = lo(mn.x, NCX);
    let cy0 = lo(mn.y, NCY);
    let cz0 = lo(mn.z, NCZ);
    let cx1 = lo(mx.x - 1e-4, NCX);
    let cy1 = lo(mx.y - 1e-4, NCY);
    let cz1 = lo(mx.z - 1e-4, NCZ);

    for cz in cz0..=cz1 {
        for cy in cy0..=cy1 {
            for cx in cx0..=cx1 {
                let origin = Vec3::new((cx * CUBE) as f32, (cy * CUBE) as f32, (cz * CUBE) as f32);
                let mut poly = vec![
                    ClipVertex {
                        p: p[0] - origin,
                        uv: uv[0],
                        n: normals[0],
                    },
                    ClipVertex {
                        p: p[1] - origin,
                        uv: uv[1],
                        n: normals[1],
                    },
                    ClipVertex {
                        p: p[2] - origin,
                        uv: uv[2],
                        n: normals[2],
                    },
                ];
                clip_plane(&mut poly, 0, 0.0, true);
                clip_plane(&mut poly, 0, 8.0, false);
                clip_plane(&mut poly, 1, 0.0, true);
                clip_plane(&mut poly, 1, 8.0, false);
                clip_plane(&mut poly, 2, 0.0, true);
                clip_plane(&mut poly, 2, 8.0, false);
                if poly.len() < 3 {
                    continue;
                }
                let cube = (cx + NCX * (cy + NCY * cz)) as usize;
                let out = &mut cube_verts[cube];
                for i in 1..poly.len() - 1 {
                    for v in [poly[0], poly[i], poly[i + 1]] {
                        out.push(ImpostorVertex {
                            pos: v.p.to_array(),
                            uv: v.uv,
                            layer: layer as f32,
                            normal: v.n.to_array(),
                        });
                    }
                }
            }
        }
    }
}

fn push_triangle(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    p: [Vec3; 3],
    uv: [[f32; 2]; 3],
    layer: u32,
) {
    let normal = (p[1] - p[0]).cross(p[2] - p[0]);
    if normal.length_squared() < 1e-16 {
        return;
    }
    let normal = normal.normalize();
    push_triangle_with_normals(
        world_mesh,
        cube_verts,
        p,
        uv,
        [normal, normal, normal],
        layer,
    );
}

fn push_terrain_triangle(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    p: [Vec3; 3],
    normal: [Vec3; 3],
) {
    let h = (p[0].y + p[1].y + p[2].y) / 3.0;
    let flat = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
    let layer = if flat.y < 0.70 {
        block_layer(blocks::STONE, 0).unwrap()
    } else if h > 33.0 {
        block_layer(blocks::SNOW, 2).unwrap()
    } else if h < 9.0 {
        block_layer(blocks::SAND, 2).unwrap()
    } else {
        block_layer(blocks::GRASS, 2).unwrap()
    };
    let uv = [
        [p[0].x * 0.35, p[0].z * 0.35],
        [p[1].x * 0.35, p[1].z * 0.35],
        [p[2].x * 0.35, p[2].z * 0.35],
    ];
    push_triangle_with_normals(world_mesh, cube_verts, p, uv, normal, layer);
}

fn push_torus(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center: Vec3,
    radius: f32,
    tube: f32,
    layer: u32,
) {
    const SEG_U: usize = 32;
    const SEG_V: usize = 10;
    let point = |i: usize, j: usize| {
        let u = i as f32 * std::f32::consts::TAU / SEG_U as f32;
        let v = j as f32 * std::f32::consts::TAU / SEG_V as f32;
        center
            + Vec3::new(
                (radius + tube * v.cos()) * u.cos(),
                tube * v.sin(),
                (radius + tube * v.cos()) * u.sin(),
            )
    };
    let normal_of = |i: usize, j: usize| {
        let u = i as f32 * std::f32::consts::TAU / SEG_U as f32;
        let v = j as f32 * std::f32::consts::TAU / SEG_V as f32;
        Vec3::new(u.cos(), 0.0, u.sin()) * v.cos() + Vec3::Y * v.sin()
    };
    let uv_of = |i: usize, j: usize| [i as f32 / SEG_U as f32 * 3.0, j as f32 / SEG_V as f32];
    for i in 0..SEG_U {
        for j in 0..SEG_V {
            let p00 = point(i, j);
            let p10 = point(i + 1, j);
            let p01 = point(i, j + 1);
            let p11 = point(i + 1, j + 1);
            let u00 = uv_of(i, j);
            let u10 = uv_of(i + 1, j);
            let u01 = uv_of(i, j + 1);
            let u11 = uv_of(i + 1, j + 1);
            let n00 = normal_of(i, j);
            let n10 = normal_of(i + 1, j);
            let n01 = normal_of(i, j + 1);
            let n11 = normal_of(i + 1, j + 1);
            push_triangle_with_normals(
                world_mesh,
                cube_verts,
                [p00, p01, p10],
                [u00, u01, u10],
                [n00, n01, n10],
                layer,
            );
            push_triangle_with_normals(
                world_mesh,
                cube_verts,
                [p10, p01, p11],
                [u10, u01, u11],
                [n10, n01, n11],
                layer,
            );
        }
    }
}

fn rot_y(p: Vec3, yaw: f32) -> Vec3 {
    let (s, c) = yaw.sin_cos();
    Vec3::new(c * p.x + s * p.z, p.y, -s * p.x + c * p.z)
}

fn push_triangle_hinted(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    mut p: [Vec3; 3],
    mut uv: [[f32; 2]; 3],
    layer: u32,
    hint: Vec3,
) {
    if (p[1] - p[0]).cross(p[2] - p[0]).dot(hint) < 0.0 {
        p.swap(1, 2);
        uv.swap(1, 2);
    }
    push_triangle(world_mesh, cube_verts, p, uv, layer);
}

fn push_quad_hinted(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    p: [Vec3; 4],
    uv: [[f32; 2]; 4],
    layer: u32,
    hint: Vec3,
) {
    push_triangle_hinted(
        world_mesh,
        cube_verts,
        [p[0], p[1], p[2]],
        [uv[0], uv[1], uv[2]],
        layer,
        hint,
    );
    push_triangle_hinted(
        world_mesh,
        cube_verts,
        [p[0], p[2], p[3]],
        [uv[0], uv[2], uv[3]],
        layer,
        hint,
    );
}

fn push_quad_normals(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    p: [Vec3; 4],
    uv: [[f32; 2]; 4],
    normals: [Vec3; 4],
    layer: u32,
) {
    push_triangle_with_normals(
        world_mesh,
        cube_verts,
        [p[0], p[1], p[2]],
        [uv[0], uv[1], uv[2]],
        [normals[0], normals[1], normals[2]],
        layer,
    );
    push_triangle_with_normals(
        world_mesh,
        cube_verts,
        [p[0], p[2], p[3]],
        [uv[0], uv[2], uv[3]],
        [normals[0], normals[2], normals[3]],
        layer,
    );
}

fn push_box(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center: Vec3,
    half: Vec3,
    yaw: f32,
    side_layer: u32,
    top_layer: u32,
) {
    let local = [
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, 1.0, 1.0),
    ];
    let faces: [([usize; 4], [f32; 3]); 6] = [
        ([0, 1, 2, 3], [0.0, 0.0, -1.0]),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0]),
        ([0, 3, 7, 4], [-1.0, 0.0, 0.0]),
        ([1, 5, 6, 2], [1.0, 0.0, 0.0]),
        ([0, 4, 5, 1], [0.0, -1.0, 0.0]),
        ([3, 2, 6, 7], [0.0, 1.0, 0.0]),
    ];
    for (fi, (indices, hint)) in faces.iter().enumerate() {
        let mut p = [Vec3::ZERO; 4];
        let mut uv = [[0.0f32; 2]; 4];
        for (j, &i) in indices.iter().enumerate() {
            let q = local[i] * half;
            p[j] = center + rot_y(q, yaw);
            uv[j] = [(q.x + q.z) * 0.35, q.y * 0.35];
        }
        push_quad_hinted(
            world_mesh,
            cube_verts,
            p,
            uv,
            if fi == 5 { top_layer } else { side_layer },
            rot_y(Vec3::from_array(*hint), yaw),
        );
    }
}

/// Duplicate a box with inward-facing normals and winding. Used for the
/// regular-house foundation so a probe embedded in the slab hits a front-facing
/// lining instead of a backface. The lining is slightly inset so exterior
/// tracing still hits the original outer shell first.
fn push_inward_box(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center: Vec3,
    half: Vec3,
    yaw: f32,
    layer: u32,
) {
    let local = [
        Vec3::new(-1.0, -1.0, -1.0),
        Vec3::new(1.0, -1.0, -1.0),
        Vec3::new(1.0, 1.0, -1.0),
        Vec3::new(-1.0, 1.0, -1.0),
        Vec3::new(-1.0, -1.0, 1.0),
        Vec3::new(1.0, -1.0, 1.0),
        Vec3::new(1.0, 1.0, 1.0),
        Vec3::new(-1.0, 1.0, 1.0),
    ];
    let faces: [([usize; 4], [f32; 3]); 6] = [
        ([0, 1, 2, 3], [0.0, 0.0, -1.0]),
        ([4, 5, 6, 7], [0.0, 0.0, 1.0]),
        ([0, 3, 7, 4], [-1.0, 0.0, 0.0]),
        ([1, 5, 6, 2], [1.0, 0.0, 0.0]),
        ([0, 4, 5, 1], [0.0, -1.0, 0.0]),
        ([3, 2, 6, 7], [0.0, 1.0, 0.0]),
    ];
    for (indices, hint) in faces.iter() {
        let mut p = [Vec3::ZERO; 4];
        let mut uv = [[0.0f32; 2]; 4];
        for (j, &i) in indices.iter().enumerate() {
            let q = local[i] * half;
            p[j] = center + rot_y(q, yaw);
            uv[j] = [(q.x + q.z) * 0.35, q.y * 0.35];
        }
        let n = -rot_y(Vec3::from_array(*hint), yaw);
        push_quad_normals(world_mesh, cube_verts, p, uv, [n, n, n, n], layer);
    }
}

// A segmented curtain wall with a cap and crenellations. The horizontal
// direction need not be axis-aligned; every segment, cap and merlon shares its
// yaw so the run can follow an oblique line.
fn push_curtain_wall_run(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    height_at: &dyn Fn(f32, f32) -> f32,
    start: (f32, f32),
    direction: (f32, f32),
    length: f32,
    layer: u32,
) {
    let dir = Vec3::new(direction.0, 0.0, direction.1).normalize();
    let mut yaw = (-dir.z).atan2(dir.x);
    if yaw > std::f32::consts::FRAC_PI_2 {
        yaw -= std::f32::consts::PI;
    } else if yaw < -std::f32::consts::FRAC_PI_2 {
        yaw += std::f32::consts::PI;
    }
    let mut x = 0.0f32;
    while x < length - 0.05 {
        let len = (length - x).min(3.8);
        let mid = x + len * 0.5;
        let cx = start.0 + dir.x * mid;
        let cz = start.1 + dir.z * mid;
        let g = height_at(cx, cz);
        push_box(
            world_mesh,
            cube_verts,
            Vec3::new(cx, g + 2.2, cz),
            Vec3::new(len * 0.5, 2.8, 0.5),
            yaw,
            layer,
            layer,
        );
        push_box(
            world_mesh,
            cube_verts,
            Vec3::new(cx, g + 5.10, cz),
            Vec3::new(len * 0.5, 0.18, 0.66),
            yaw,
            layer,
            layer,
        );
        let battens = (len / 1.45).floor().max(1.0) as usize;
        for k in 0..battens {
            let m = x + (k as f32 + 0.5) * len / battens as f32;
            push_box(
                world_mesh,
                cube_verts,
                Vec3::new(start.0 + dir.x * m, g + 5.66, start.1 + dir.z * m),
                Vec3::new(0.31, 0.38, 0.48),
                yaw,
                layer,
                layer,
            );
        }
        x += len;
    }
}

#[allow(clippy::too_many_arguments)]
fn push_gable_roof(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center_xz: Vec3,
    base_y: f32,
    half_w: f32,
    half_d: f32,
    ridge_h: f32,
    yaw: f32,
    roof_layer: u32,
    gable_layer: u32,
) {
    let t = |x: f32, y: f32, z: f32| {
        center_xz + Vec3::new(0.0, base_y, 0.0) + rot_y(Vec3::new(x, y, z), yaw)
    };
    let l0 = t(-half_w, 0.0, -half_d);
    let l1 = t(-half_w, 0.0, half_d);
    let r0 = t(half_w, 0.0, -half_d);
    let r1 = t(half_w, 0.0, half_d);
    let b0 = t(0.0, ridge_h, -half_d);
    let b1 = t(0.0, ridge_h, half_d);
    let uv = |p: Vec3| [p.x * 0.3, p.z * 0.3];
    let left_hint = rot_y(Vec3::new(-ridge_h, half_w, 0.0), yaw);
    let right_hint = rot_y(Vec3::new(ridge_h, half_w, 0.0), yaw);
    push_quad_hinted(
        world_mesh,
        cube_verts,
        [l0, l1, b1, b0],
        [uv(l0), uv(l1), uv(b1), uv(b0)],
        roof_layer,
        left_hint,
    );
    push_quad_hinted(
        world_mesh,
        cube_verts,
        [r0, b0, b1, r1],
        [uv(r0), uv(b0), uv(b1), uv(r1)],
        roof_layer,
        right_hint,
    );
    // Close the triangular prism with a flat eave-level ceiling. Without this
    // the single top slopes let sun/GI rays enter from below and make the roof
    // behave like a translucent green filter.
    push_quad_hinted(
        world_mesh,
        cube_verts,
        [l0, r0, r1, l1],
        [uv(l0), uv(r0), uv(r1), uv(l1)],
        gable_layer,
        rot_y(Vec3::new(0.0, -1.0, 0.0), yaw),
    );
    push_triangle_hinted(
        world_mesh,
        cube_verts,
        [l0, b0, r0],
        [uv(l0), uv(b0), uv(r0)],
        gable_layer,
        rot_y(Vec3::new(0.0, 0.0, -1.0), yaw),
    );
    push_triangle_hinted(
        world_mesh,
        cube_verts,
        [l1, r1, b1],
        [uv(l1), uv(r1), uv(b1)],
        gable_layer,
        rot_y(Vec3::new(0.0, 0.0, 1.0), yaw),
    );
}

#[allow(clippy::too_many_arguments)]
fn push_striped_gable_roof(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center_xz: Vec3,
    base_y: f32,
    half_w: f32,
    half_d: f32,
    ridge_h: f32,
    yaw: f32,
    stripes: usize,
    roof_a: u32,
    roof_b: u32,
    gable_layer: u32,
) {
    let t = |x: f32, y: f32, z: f32| {
        center_xz + Vec3::new(0.0, base_y, 0.0) + rot_y(Vec3::new(x, y, z), yaw)
    };
    let uv = |p: Vec3| [p.x * 0.3, p.z * 0.3];
    let left_hint = rot_y(Vec3::new(-ridge_h, half_w, 0.0), yaw);
    let right_hint = rot_y(Vec3::new(ridge_h, half_w, 0.0), yaw);
    let left_y = |x: f32| ridge_h * (x + half_w) / half_w;
    let right_y = |x: f32| ridge_h * (1.0 - x / half_w);
    for s in 0..stripes {
        let xa = -half_w + 2.0 * half_w * s as f32 / stripes as f32;
        let xb = -half_w + 2.0 * half_w * (s + 1) as f32 / stripes as f32;
        let layer = if s % 2 == 0 { roof_a } else { roof_b };
        // Each slope ends at the ridge (x = 0). A stripe straddling the ridge
        // is split there rather than drawing either slope past the apex.
        if xa < 0.0 {
            let xe = xb.min(0.0);
            let left_p = [
                t(xa, left_y(xa), -half_d),
                t(xa, left_y(xa), half_d),
                t(xe, left_y(xe), half_d),
                t(xe, left_y(xe), -half_d),
            ];
            push_quad_hinted(
                world_mesh,
                cube_verts,
                left_p,
                left_p.map(uv),
                layer,
                left_hint,
            );
        }
        if xb > 0.0 {
            let xs = xa.max(0.0);
            let right_p = [
                t(xs, right_y(xs), -half_d),
                t(xb, right_y(xb), -half_d),
                t(xb, right_y(xb), half_d),
                t(xs, right_y(xs), half_d),
            ];
            push_quad_hinted(
                world_mesh,
                cube_verts,
                right_p,
                right_p.map(uv),
                layer,
                right_hint,
            );
        }
    }
    let l0 = t(-half_w, 0.0, -half_d);
    let l1 = t(-half_w, 0.0, half_d);
    let r0 = t(half_w, 0.0, -half_d);
    let r1 = t(half_w, 0.0, half_d);
    let b0 = t(0.0, ridge_h, -half_d);
    let b1 = t(0.0, ridge_h, half_d);
    push_quad_hinted(
        world_mesh,
        cube_verts,
        [l0, r0, r1, l1],
        [uv(l0), uv(r0), uv(r1), uv(l1)],
        gable_layer,
        rot_y(Vec3::new(0.0, -1.0, 0.0), yaw),
    );
    push_triangle_hinted(
        world_mesh,
        cube_verts,
        [l0, b0, r0],
        [uv(l0), uv(b0), uv(r0)],
        gable_layer,
        rot_y(Vec3::new(0.0, 0.0, -1.0), yaw),
    );
    push_triangle_hinted(
        world_mesh,
        cube_verts,
        [l1, r1, b1],
        [uv(l1), uv(r1), uv(b1)],
        gable_layer,
        rot_y(Vec3::new(0.0, 0.0, 1.0), yaw),
    );
}

/// A free-standing barrel-vaulted tunnel sitting on the terrain: a hollow
/// masonry shell with open portals, smooth inner/outer arch normals, and a
/// low plinth along each foot.
#[allow(clippy::too_many_arguments)]
fn push_over_ground_tunnel(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center_xz: Vec3,
    base_y: f32,
    yaw: f32,
    half_len: f32,
    inner_radius: f32,
    spring_height: f32,
    thickness: f32,
    segments: usize,
    layer: u32,
) {
    let origin = Vec3::new(center_xz.x, base_y, center_xz.z);
    let local = |x: f32, y: f32, z: f32| origin + rot_y(Vec3::new(x, y, z), yaw);
    let local_normal = |x: f32, y: f32, z: f32| rot_y(Vec3::new(x, y, z), yaw);
    let outer_radius = inner_radius + thickness;
    let z0 = -half_len;
    let z1 = half_len;

    for i in 0..segments {
        let a0 = std::f32::consts::PI * i as f32 / segments as f32;
        let a1 = std::f32::consts::PI * (i + 1) as f32 / segments as f32;
        let (s0, c0) = a0.sin_cos();
        let (s1, c1) = a1.sin_cos();
        let inner_n0 = local_normal(-c0, -s0, 0.0);
        let inner_n1 = local_normal(-c1, -s1, 0.0);
        let outer_n0 = local_normal(c0, s0, 0.0);
        let outer_n1 = local_normal(c1, s1, 0.0);
        let inner_p = [
            local(inner_radius * c0, spring_height + inner_radius * s0, z0),
            local(inner_radius * c0, spring_height + inner_radius * s0, z1),
            local(inner_radius * c1, spring_height + inner_radius * s1, z1),
            local(inner_radius * c1, spring_height + inner_radius * s1, z0),
        ];
        let inner_uv = [
            [z0 * 0.35, (spring_height + inner_radius * a0) * 0.35],
            [z1 * 0.35, (spring_height + inner_radius * a0) * 0.35],
            [z1 * 0.35, (spring_height + inner_radius * a1) * 0.35],
            [z0 * 0.35, (spring_height + inner_radius * a1) * 0.35],
        ];
        push_quad_normals(
            world_mesh,
            cube_verts,
            inner_p,
            inner_uv,
            [inner_n0, inner_n0, inner_n1, inner_n1],
            layer,
        );

        let outer_p = [
            local(outer_radius * c0, spring_height + outer_radius * s0, z0),
            local(outer_radius * c0, spring_height + outer_radius * s0, z1),
            local(outer_radius * c1, spring_height + outer_radius * s1, z1),
            local(outer_radius * c1, spring_height + outer_radius * s1, z0),
        ];
        let outer_uv = [
            [z0 * 0.35, (spring_height + outer_radius * a0) * 0.35],
            [z1 * 0.35, (spring_height + outer_radius * a0) * 0.35],
            [z1 * 0.35, (spring_height + outer_radius * a1) * 0.35],
            [z0 * 0.35, (spring_height + outer_radius * a1) * 0.35],
        ];
        push_quad_normals(
            world_mesh,
            cube_verts,
            outer_p,
            outer_uv,
            [outer_n0, outer_n0, outer_n1, outer_n1],
            layer,
        );

        // The arch thickness shows as a flat ring on each portal.
        for (z, z_sign) in [(z0, -1.0f32), (z1, 1.0f32)] {
            let cap_p = [
                local(inner_radius * c0, spring_height + inner_radius * s0, z),
                local(inner_radius * c1, spring_height + inner_radius * s1, z),
                local(outer_radius * c1, spring_height + outer_radius * s1, z),
                local(outer_radius * c0, spring_height + outer_radius * s0, z),
            ];
            let cap_uv = [
                [
                    inner_radius * c0 * 0.35,
                    (spring_height + inner_radius * s0) * 0.35,
                ],
                [
                    inner_radius * c1 * 0.35,
                    (spring_height + inner_radius * s1) * 0.35,
                ],
                [
                    outer_radius * c1 * 0.35,
                    (spring_height + outer_radius * s1) * 0.35,
                ],
                [
                    outer_radius * c0 * 0.35,
                    (spring_height + outer_radius * s0) * 0.35,
                ],
            ];
            push_quad_hinted(
                world_mesh,
                cube_verts,
                cap_p,
                cap_uv,
                layer,
                local_normal(0.0, 0.0, z_sign),
            );
        }
    }

    for side in [-1.0f32, 1.0] {
        let inner_x = inner_radius * side;
        let outer_x = outer_radius * side;
        let inner_n = local_normal(-side, 0.0, 0.0);
        let outer_n = local_normal(side, 0.0, 0.0);
        let inner_p = [
            local(inner_x, 0.0, z0),
            local(inner_x, 0.0, z1),
            local(inner_x, spring_height, z1),
            local(inner_x, spring_height, z0),
        ];
        let outer_p = [
            local(outer_x, 0.0, z0),
            local(outer_x, 0.0, z1),
            local(outer_x, spring_height, z1),
            local(outer_x, spring_height, z0),
        ];
        let wall_uv = [
            [z0 * 0.35, 0.0],
            [z1 * 0.35, 0.0],
            [z1 * 0.35, spring_height * 0.35],
            [z0 * 0.35, spring_height * 0.35],
        ];
        push_quad_normals(
            world_mesh,
            cube_verts,
            inner_p,
            wall_uv,
            [inner_n; 4],
            layer,
        );
        push_quad_normals(
            world_mesh,
            cube_verts,
            outer_p,
            wall_uv,
            [outer_n; 4],
            layer,
        );
        let bottom_p = [
            local(inner_x, 0.0, z0),
            local(outer_x, 0.0, z0),
            local(outer_x, 0.0, z1),
            local(inner_x, 0.0, z1),
        ];
        let bottom_uv = [
            [inner_x * 0.35, z0 * 0.35],
            [outer_x * 0.35, z0 * 0.35],
            [outer_x * 0.35, z1 * 0.35],
            [inner_x * 0.35, z1 * 0.35],
        ];
        push_quad_hinted(
            world_mesh,
            cube_verts,
            bottom_p,
            bottom_uv,
            layer,
            local_normal(0.0, -1.0, 0.0),
        );

        for (z, z_sign) in [(z0, -1.0f32), (z1, 1.0f32)] {
            let cap_p = [
                local(inner_x, 0.0, z),
                local(inner_x, spring_height, z),
                local(outer_x, spring_height, z),
                local(outer_x, 0.0, z),
            ];
            let cap_uv = [
                [inner_x * 0.35, 0.0],
                [inner_x * 0.35, spring_height * 0.35],
                [outer_x * 0.35, spring_height * 0.35],
                [outer_x * 0.35, 0.0],
            ];
            push_quad_hinted(
                world_mesh,
                cube_verts,
                cap_p,
                cap_uv,
                layer,
                local_normal(0.0, 0.0, z_sign),
            );
        }

        // Low stone foot along each side, projecting slightly past the portals.
        let foot_center = local(side * (outer_radius + 0.16), 0.20, 0.0);
        push_box(
            world_mesh,
            cube_verts,
            foot_center,
            Vec3::new(0.22, 0.28, half_len + 0.30),
            yaw,
            layer,
            layer,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn push_well(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    x: f32,
    z: f32,
    ground: f32,
    stone_layer: u32,
    log_layer: u32,
    bedrock_layer: u32,
) {
    let center = Vec3::new(x, 0.0, z);
    // The dark central shaft is visible below the raised stone curb.
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.58,
        ground - 0.08,
        ground + 0.38,
        10,
        bedrock_layer,
    );
    for k in 0..10 {
        let a = std::f32::consts::TAU * k as f32 / 10.0;
        let cx = x + 0.82 * a.cos();
        let cz = z + 0.82 * a.sin();
        let height_extra = if k % 2 == 0 { 0.0 } else { 0.035 };
        push_box(
            world_mesh,
            cube_verts,
            Vec3::new(cx, ground + 0.54 + height_extra * 0.5, cz),
            Vec3::new(0.23, 0.54 + height_extra * 0.5, 0.32),
            a,
            stone_layer,
            stone_layer,
        );
    }
    for side in [-1.0f32, 1.0] {
        push_box(
            world_mesh,
            cube_verts,
            Vec3::new(x + side * 0.98, ground + 1.55, z),
            Vec3::new(0.09, 1.0, 0.09),
            0.0,
            log_layer,
            log_layer,
        );
    }
    push_box(
        world_mesh,
        cube_verts,
        Vec3::new(x, ground + 2.28, z),
        Vec3::new(1.05, 0.08, 0.10),
        0.0,
        log_layer,
        log_layer,
    );
    push_gable_roof(
        world_mesh,
        cube_verts,
        Vec3::new(x, 0.0, z),
        ground + 2.35,
        1.25,
        0.88,
        0.55,
        0.0,
        log_layer,
        log_layer,
    );
}

fn push_barrel(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    x: f32,
    z: f32,
    ground: f32,
    log_layer: u32,
    hoop_layer: u32,
) {
    let center = Vec3::new(x, 0.0, z);
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.34,
        ground - 0.04,
        ground + 0.78,
        10,
        log_layer,
    );
    for y in [ground + 0.12, ground + 0.58] {
        push_cylinder(
            world_mesh,
            cube_verts,
            center,
            0.36,
            y,
            y + 0.08,
            10,
            hoop_layer,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn push_sled(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    x: f32,
    z: f32,
    ground: f32,
    yaw: f32,
    log_layer: u32,
    dirt_layer: u32,
    snow_layer: u32,
) {
    let origin = Vec3::new(x, ground, z);
    let local = |lx: f32, ly: f32, lz: f32| origin + rot_y(Vec3::new(lx, ly, lz), yaw);
    for side in [-1.0f32, 1.0] {
        push_box(
            world_mesh,
            cube_verts,
            local(side * 0.53, 0.12, 0.0),
            Vec3::new(0.085, 0.10, 1.30),
            yaw,
            log_layer,
            log_layer,
        );
        push_box(
            world_mesh,
            cube_verts,
            local(side * 0.60, 0.77, 0.0),
            Vec3::new(0.055, 0.15, 0.98),
            yaw,
            log_layer,
            log_layer,
        );
        push_box(
            world_mesh,
            cube_verts,
            local(side * 0.42, 0.75, 1.42),
            Vec3::new(0.055, 0.07, 0.48),
            yaw,
            log_layer,
            log_layer,
        );
    }
    push_box(
        world_mesh,
        cube_verts,
        local(0.0, 0.52, 0.0),
        Vec3::new(0.62, 0.12, 1.02),
        yaw,
        log_layer,
        dirt_layer,
    );
    for side in [-1.0f32, 1.0] {
        push_box(
            world_mesh,
            cube_verts,
            local(0.0, 0.77, side * 0.97),
            Vec3::new(0.59, 0.15, 0.055),
            yaw,
            log_layer,
            log_layer,
        );
    }
    // A small mixed load of crates/sacks on the sled.
    push_box(
        world_mesh,
        cube_verts,
        local(-0.27, 0.86, -0.30),
        Vec3::new(0.25, 0.22, 0.25),
        yaw,
        dirt_layer,
        dirt_layer,
    );
    push_box(
        world_mesh,
        cube_verts,
        local(0.25, 0.86, 0.26),
        Vec3::new(0.23, 0.22, 0.27),
        yaw,
        snow_layer,
        snow_layer,
    );
    push_box(
        world_mesh,
        cube_verts,
        local(0.02, 1.25, 0.0),
        Vec3::new(0.19, 0.17, 0.19),
        yaw + 0.3,
        dirt_layer,
        dirt_layer,
    );
}

fn push_amphora(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    x: f32,
    z: f32,
    ground: f32,
    body_layer: u32,
    band_layer: u32,
) {
    let center = Vec3::new(x, 0.0, z);
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.38,
        ground - 0.02,
        ground + 0.82,
        12,
        body_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.55,
        ground + 0.36,
        ground + 1.06,
        12,
        body_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.57,
        ground + 0.93,
        ground + 0.99,
        12,
        band_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.30,
        ground + 1.05,
        ground + 1.38,
        12,
        body_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.40,
        ground + 1.38,
        ground + 1.46,
        12,
        band_layer,
    );
}

#[allow(clippy::too_many_arguments)]
fn push_painted_cistern(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    x: f32,
    z: f32,
    ground: f32,
    stone_layer: u32,
    azure_layer: u32,
    terracotta_layer: u32,
    ochre_layer: u32,
    snow_layer: u32,
) {
    let center = Vec3::new(x, 0.0, z);
    for k in 0..4 {
        let a = std::f32::consts::FRAC_PI_2 * k as f32;
        let cx = x + 1.05 * a.cos();
        let cz = z + 1.05 * a.sin();
        push_box(
            world_mesh,
            cube_verts,
            Vec3::new(cx, ground + 1.0, cz),
            Vec3::new(0.25, 1.08, 0.25),
            a,
            stone_layer,
            stone_layer,
        );
    }
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        1.62,
        ground + 1.78,
        ground + 1.92,
        16,
        terracotta_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        1.5,
        ground + 1.9,
        ground + 4.2,
        16,
        azure_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        1.56,
        ground + 2.2,
        ground + 2.33,
        16,
        ochre_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        1.56,
        ground + 3.55,
        ground + 3.68,
        16,
        ochre_layer,
    );
    push_cone(
        world_mesh,
        cube_verts,
        center,
        1.85,
        ground + 4.2,
        ground + 5.05,
        16,
        terracotta_layer,
    );
    push_cylinder(
        world_mesh,
        cube_verts,
        center,
        0.11,
        ground + 5.0,
        ground + 5.55,
        6,
        ochre_layer,
    );
    push_octahedron(
        world_mesh,
        cube_verts,
        Vec3::new(x, ground + 5.72, z),
        Vec3::new(0.22, 0.28, 0.22),
        0.0,
        snow_layer,
    );
}

fn push_beam(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    a: Vec3,
    b: Vec3,
    radius: f32,
    layer: u32,
) {
    let d = b - a;
    let len = d.length();
    if len < 1e-5 {
        return;
    }
    let axis = d / len;
    let mut side = axis.cross(Vec3::Y);
    if side.length_squared() < 1e-8 {
        side = axis.cross(Vec3::X);
    }
    let side = side.normalize();
    let up = side.cross(axis).normalize();
    let corner = |s: f32, u: f32| side * (s * radius) + up * (u * radius);
    let offs = [
        corner(1.0, 1.0),
        corner(-1.0, 1.0),
        corner(-1.0, -1.0),
        corner(1.0, -1.0),
    ];
    for i in 0..4 {
        let j = (i + 1) % 4;
        let p = [a + offs[i], a + offs[j], b + offs[j], b + offs[i]];
        let mid = (offs[i] + offs[j]).normalize();
        push_quad_hinted(
            world_mesh,
            cube_verts,
            p,
            [
                [p[0].x * 0.35, p[0].y * 0.35],
                [p[1].x * 0.35, p[1].y * 0.35],
                [p[2].x * 0.35, p[2].y * 0.35],
                [p[3].x * 0.35, p[3].y * 0.35],
            ],
            layer,
            mid,
        );
    }
    for (end, hint) in [(a, -axis), (b, axis)] {
        let p = [end + offs[0], end + offs[1], end + offs[2], end + offs[3]];
        push_quad_hinted(
            world_mesh,
            cube_verts,
            p,
            [
                [p[0].x * 0.35, p[0].y * 0.35],
                [p[1].x * 0.35, p[1].y * 0.35],
                [p[2].x * 0.35, p[2].y * 0.35],
                [p[3].x * 0.35, p[3].y * 0.35],
            ],
            layer,
            hint,
        );
    }
}

fn push_octahedron(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center: Vec3,
    radii: Vec3,
    yaw: f32,
    layer: u32,
) {
    let local = [
        Vec3::new(0.0, radii.y, 0.0),
        Vec3::new(radii.x, 0.0, 0.0),
        Vec3::new(0.0, 0.0, radii.z),
        Vec3::new(-radii.x, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -radii.z),
        Vec3::new(0.0, -radii.y, 0.0),
    ];
    let faces = [
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        [5, 2, 1],
        [5, 3, 2],
        [5, 4, 3],
        [5, 1, 4],
    ];
    let inv = Vec3::new(
        1.0 / (radii.x * radii.x),
        1.0 / (radii.y * radii.y),
        1.0 / (radii.z * radii.z),
    );
    for face in faces {
        let p = face.map(|i| center + rot_y(local[i], yaw));
        let uv = p.map(|v| [v.x * 0.35, v.z * 0.35]);
        let n = face.map(|i| rot_y((local[i] * inv).normalize(), yaw));
        push_triangle_with_normals(world_mesh, cube_verts, p, uv, n, layer);
    }
}

fn push_cylinder(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center_xz: Vec3,
    radius: f32,
    y0: f32,
    y1: f32,
    sides: usize,
    layer: u32,
) {
    for i in 0..sides {
        let a0 = i as f32 * std::f32::consts::TAU / sides as f32;
        let a1 = (i + 1) as f32 * std::f32::consts::TAU / sides as f32;
        let p0 = Vec3::new(
            center_xz.x + radius * a0.cos(),
            y0,
            center_xz.z + radius * a0.sin(),
        );
        let p1 = Vec3::new(
            center_xz.x + radius * a1.cos(),
            y0,
            center_xz.z + radius * a1.sin(),
        );
        let q0 = Vec3::new(p0.x, y1, p0.z);
        let q1 = Vec3::new(p1.x, y1, p1.z);
        let uv = |p: Vec3| [p.x * 0.35 + p.z * 0.35, p.y * 0.35];
        let n0 = Vec3::new(a0.cos(), 0.0, a0.sin());
        let n1 = Vec3::new(a1.cos(), 0.0, a1.sin());
        push_quad_normals(
            world_mesh,
            cube_verts,
            [p0, p1, q1, q0],
            [uv(p0), uv(p1), uv(q1), uv(q0)],
            [n0, n1, n1, n0],
            layer,
        );
    }
    let cap_uv = |p: Vec3| [p.x * 0.35 + p.z * 0.35, p.z * 0.35];
    for i in 0..sides {
        let a0 = i as f32 * std::f32::consts::TAU / sides as f32;
        let a1 = (i + 1) as f32 * std::f32::consts::TAU / sides as f32;
        let b0 = Vec3::new(
            center_xz.x + radius * a0.cos(),
            y0,
            center_xz.z + radius * a0.sin(),
        );
        let b1 = Vec3::new(
            center_xz.x + radius * a1.cos(),
            y0,
            center_xz.z + radius * a1.sin(),
        );
        let t0 = Vec3::new(b0.x, y1, b0.z);
        let t1 = Vec3::new(b1.x, y1, b1.z);
        let bc = Vec3::new(center_xz.x, y0, center_xz.z);
        let tc = Vec3::new(center_xz.x, y1, center_xz.z);
        push_triangle_hinted(
            world_mesh,
            cube_verts,
            [bc, b0, b1],
            [cap_uv(bc), cap_uv(b0), cap_uv(b1)],
            layer,
            Vec3::new(0.0, -1.0, 0.0),
        );
        push_triangle_hinted(
            world_mesh,
            cube_verts,
            [tc, t0, t1],
            [cap_uv(tc), cap_uv(t0), cap_uv(t1)],
            layer,
            Vec3::Y,
        );
    }
}

fn push_cone(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    center_xz: Vec3,
    radius: f32,
    y0: f32,
    y1: f32,
    sides: usize,
    layer: u32,
) {
    for i in 0..sides {
        let a0 = i as f32 * std::f32::consts::TAU / sides as f32;
        let a1 = (i + 1) as f32 * std::f32::consts::TAU / sides as f32;
        let p0 = Vec3::new(
            center_xz.x + radius * a0.cos(),
            y0,
            center_xz.z + radius * a0.sin(),
        );
        let p1 = Vec3::new(
            center_xz.x + radius * a1.cos(),
            y0,
            center_xz.z + radius * a1.sin(),
        );
        let apex = Vec3::new(center_xz.x, y1, center_xz.z);
        let uv = |p: Vec3| [p.x * 0.3 + p.z * 0.3, p.y * 0.3];
        let h = y1 - y0;
        let n0 = Vec3::new(a0.cos() * h, radius, a0.sin() * h).normalize();
        let n1 = Vec3::new(a1.cos() * h, radius, a1.sin() * h).normalize();
        push_triangle_with_normals(
            world_mesh,
            cube_verts,
            [p0, p1, apex],
            [uv(p0), uv(p1), uv(apex)],
            [n0, n1, Vec3::Y],
            layer,
        );
    }
    let center_base = Vec3::new(center_xz.x, y0, center_xz.z);
    let base_uv = |p: Vec3| [p.x * 0.35 + p.z * 0.35, p.z * 0.35];
    for i in 0..sides {
        let a0 = i as f32 * std::f32::consts::TAU / sides as f32;
        let a1 = (i + 1) as f32 * std::f32::consts::TAU / sides as f32;
        let p0 = Vec3::new(
            center_xz.x + radius * a0.cos(),
            y0,
            center_xz.z + radius * a0.sin(),
        );
        let p1 = Vec3::new(
            center_xz.x + radius * a1.cos(),
            y0,
            center_xz.z + radius * a1.sin(),
        );
        push_triangle_hinted(
            world_mesh,
            cube_verts,
            [center_base, p0, p1],
            [base_uv(center_base), base_uv(p0), base_uv(p1)],
            layer,
            Vec3::new(0.0, -1.0, 0.0),
        );
    }
}

const HOUSE_WALL_THICKNESS: f32 = 0.26;

fn push_house(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    cx: f32,
    cz: f32,
    ground: f32,
    width: f32,
    depth: f32,
    wall_h: f32,
    roof_h: f32,
    yaw: f32,
    roof_layer: u32,
    wall_layer: u32,
    wall_thickness: f32,
) {
    let stone = block_layer(blocks::STONE, 0).unwrap();
    let log = block_layer(blocks::LOG, 0).unwrap();
    let window = block_layer(blocks::SNOW, 2).unwrap();
    let center = Vec3::new(cx, 0.0, cz);
    let base = ground + 0.25;
    // Keep the original interior cavity. Extra wall thickness grows only
    // outward: the inner wall faces stay where the thin-walled house puts
    // them, while the exterior footprint, foundation and roof grow to cover
    // the thicker shell.
    let inner_half_x = width * 0.5 - HOUSE_WALL_THICKNESS;
    let inner_half_z = depth * 0.5 - HOUSE_WALL_THICKNESS;
    let half_t = wall_thickness * 0.5;
    let outer_half_x = inner_half_x + wall_thickness;
    let outer_half_z = inner_half_z + wall_thickness;
    // The thick-house floor is also a thick slab. Its top stays at the
    // original interior floor height, so the added floor thickness grows
    // outward (downward) and deeper into sloped terrain.
    let floor_thickness = 0.5f32.max(wall_thickness);
    let foundation_half_y = floor_thickness * 0.5;
    let foundation_center_y = ground + 0.35 - foundation_half_y;
    push_box(
        world_mesh,
        cube_verts,
        Vec3::new(cx, foundation_center_y, cz),
        Vec3::new(outer_half_x + 0.2, foundation_half_y, outer_half_z + 0.2),
        yaw,
        stone,
        stone,
    );
    if wall_thickness <= HOUSE_WALL_THICKNESS + 1e-4 {
        let inset = 0.02;
        push_inward_box(
            world_mesh,
            cube_verts,
            Vec3::new(cx, foundation_center_y, cz),
            Vec3::new(
                outer_half_x + 0.2 - inset,
                foundation_half_y - inset,
                outer_half_z + 0.2 - inset,
            ),
            yaw,
            stone,
        );
    }
    // Hollow walls. The front wall is split around an open doorway so the
    // houses have real interiors that GI and shadows can reach and occlude.
    let wall_center_y = base + wall_h * 0.5;
    let wall_half = Vec3::new(outer_half_x, wall_h * 0.5, half_t);
    // The front and back walls already occupy the corners. Side walls stop at
    // their inner faces so the overlapping corner surfaces are not coplanar.
    let side_half = Vec3::new(half_t, wall_h * 0.5, inner_half_z);
    let back_front = outer_half_z - half_t;
    for (lx, lz, half) in [
        (0.0, -back_front, wall_half),
        (-(outer_half_x - half_t), 0.0, side_half),
        (outer_half_x - half_t, 0.0, side_half),
    ] {
        let p = center + rot_y(Vec3::new(lx, wall_center_y, lz), yaw);
        push_box(world_mesh, cube_verts, p, half, yaw, wall_layer, wall_layer);
    }
    let door_w = 1.15f32;
    let door_h = 1.9f32.min(wall_h - 0.55);
    let side_half_x = (outer_half_x * 2.0 - door_w) * 0.25;
    let side_center_x = -(door_w * 0.5 + side_half_x);
    for lx in [side_center_x, -side_center_x] {
        let p = center + rot_y(Vec3::new(lx, wall_center_y, back_front), yaw);
        push_box(
            world_mesh,
            cube_verts,
            p,
            Vec3::new(side_half_x, wall_h * 0.5, half_t),
            yaw,
            wall_layer,
            wall_layer,
        );
    }
    let above = wall_h - door_h;
    if above > 0.05 {
        let p = center + rot_y(Vec3::new(0.0, base + door_h + above * 0.5, back_front), yaw);
        push_box(
            world_mesh,
            cube_verts,
            p,
            Vec3::new(door_w * 0.5, above * 0.5, half_t),
            yaw,
            wall_layer,
            wall_layer,
        );
    }
    // Timber corner posts.
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            let p = center
                + rot_y(
                    Vec3::new(sx * outer_half_x, base + wall_h * 0.5, sz * outer_half_z),
                    yaw,
                );
            push_box(
                world_mesh,
                cube_verts,
                p,
                Vec3::new(0.14, wall_h * 0.5 + 0.05, 0.14),
                yaw,
                log,
                log,
            );
        }
    }
    // Two front windows and a timber lintel over the open doorway.
    let front_z = outer_half_z + 0.04;
    for (lx, ly, hx, hy, layer) in [
        (-width * 0.27, base + wall_h * 0.58, 0.38, 0.36, window),
        (width * 0.27, base + wall_h * 0.58, 0.38, 0.36, window),
    ] {
        let p = center + rot_y(Vec3::new(lx, 0.0, front_z), yaw);
        push_box(
            world_mesh,
            cube_verts,
            Vec3::new(p.x, ly, p.z),
            Vec3::new(hx, hy, 0.055),
            yaw,
            layer,
            layer,
        );
    }
    let lintel = center
        + rot_y(
            Vec3::new(0.0, base + door_h + 0.08, outer_half_z + 0.02),
            yaw,
        );
    push_box(
        world_mesh,
        cube_verts,
        lintel,
        Vec3::new(door_w * 0.5 + 0.12, 0.09, 0.08),
        yaw,
        log,
        log,
    );
    // Gabled roof with overhang and a stone chimney. The thick variant adds
    // a solid eave slab underneath the outer gable. Its vertical thickness
    // is wall_thickness / cos(slope), so even the normal thickness of the
    // shallow roof is at least the required probe-diagonal thickness.
    let roof_base = base + wall_h;
    let roof_half_x = outer_half_x + 0.32;
    let roof_half_z = outer_half_z + 0.32;
    let roof_base_outer = if wall_thickness > HOUSE_WALL_THICKNESS + 1e-4 {
        let slope_len = (roof_half_x * roof_half_x + roof_h * roof_h).sqrt();
        let roof_lift = wall_thickness * slope_len / roof_half_x;
        push_box(
            world_mesh,
            cube_verts,
            Vec3::new(cx, roof_base + roof_lift * 0.5, cz),
            Vec3::new(roof_half_x, roof_lift * 0.5, roof_half_z),
            yaw,
            roof_layer,
            roof_layer,
        );
        roof_base + roof_lift
    } else {
        roof_base
    };
    push_gable_roof(
        world_mesh,
        cube_verts,
        center,
        roof_base_outer,
        roof_half_x,
        roof_half_z,
        roof_h,
        yaw,
        roof_layer,
        wall_layer,
    );
    let chimney = center
        + rot_y(
            Vec3::new(width * 0.24, roof_base_outer + roof_h * 0.45, depth * 0.18),
            yaw,
        );
    push_box(
        world_mesh,
        cube_verts,
        chimney,
        Vec3::new(0.24, roof_h * 0.55 + 0.3, 0.24),
        yaw,
        stone,
        stone,
    );
}

fn push_tree(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    x: f32,
    z: f32,
    ground: f32,
    height: f32,
    yaw: f32,
    leaf_layer: u32,
) {
    let log = block_layer(blocks::LOG, 0).unwrap();
    let bottom = Vec3::new(x, ground - 0.2, z);
    let top = Vec3::new(x, ground + height * 0.62, z);
    push_beam(world_mesh, cube_verts, bottom, top, 0.22, log);
    let c1 = Vec3::new(x, ground + height * 0.62, z);
    push_octahedron(
        world_mesh,
        cube_verts,
        c1,
        Vec3::new(height * 0.42, height * 0.34, height * 0.42),
        yaw,
        leaf_layer,
    );
    let c2 = Vec3::new(x, ground + height * 0.88, z);
    push_octahedron(
        world_mesh,
        cube_verts,
        c2,
        Vec3::new(height * 0.30, height * 0.27, height * 0.30),
        yaw + 0.6,
        leaf_layer,
    );
}

fn push_rock(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    x: f32,
    z: f32,
    ground: f32,
    radius: f32,
    height: f32,
    yaw: f32,
    layer: u32,
) {
    push_octahedron(
        world_mesh,
        cube_verts,
        Vec3::new(x, ground + height * 0.55, z),
        Vec3::new(radius, height * 0.65, radius * 0.8),
        yaw,
        layer,
    );
}

fn push_road<F>(
    world_mesh: &mut Vec<WorldVertex>,
    cube_verts: &mut [Vec<ImpostorVertex>],
    height_at: &F,
    x_at: &dyn Fn(f32) -> f32,
    z0: f32,
    z1: f32,
    width: f32,
    layer: u32,
) where
    F: Fn(f32, f32) -> f32,
{
    const STEP: f32 = 0.75;
    let mut z = z0;
    while z < z1 - 1e-4 {
        let zn = (z + STEP).min(z1);
        let x0 = x_at(z);
        let x1 = x_at(zn);
        let dx = x1 - x0;
        let dz = zn - z;
        let perp_len = (dx * dx + dz * dz).sqrt().max(1e-5);
        let px = -dz / perp_len * width * 0.5;
        let pz = dx / perp_len * width * 0.5;
        let points = [
            (x0 - px, z - pz),
            (x0 + px, z + pz),
            (x1 + px, zn + pz),
            (x1 - px, zn - pz),
        ];
        let p = points.map(|(x, z)| Vec3::new(x, height_at(x, z) + 0.055, z));
        let uv = p.map(|v| [v.x * 0.4, v.z * 0.4]);
        push_quad_hinted(world_mesh, cube_verts, p, uv, layer, Vec3::Y);
        z = zn;
    }
}

/// Generates the large triangle scene and its per-metacube clipped impostor
/// geometry. The voxel buffer is only probe occupancy data for the DDA path;
/// the visible and rasterized geometry comes entirely from the triangle mesh.
pub fn generate(seed: u64) -> TrimeshData {
    let terrain = Perlin::new(seed);
    let detail = Perlin::new(seed.wrapping_add(0x1111_2222_3333_4444));
    let mountain = Perlin::new(seed.wrapping_add(0x5555_6666_7777_8888));
    let height_at = |x: f32, z: f32| terrain_height(&terrain, &detail, &mountain, x, z);

    // Probe occupancy: an analytic heightfield matching the mesh surface.
    let mut voxels = vec![0u8; (WX * WY * WZ) as usize];
    let mut columns = vec![0i32; (WX * WZ) as usize];
    for z in 0..WZ {
        for x in 0..WX {
            let top = height_at(x as f32 + 0.5, z as f32 + 0.5).floor() as i32;
            let top = top.clamp(0, WY - 1);
            columns[(x + WX * z) as usize] = top;
            for y in 0..=top {
                voxels[index(x, y, z)] = blocks::STONE;
            }
        }
    }
    let world = World {
        voxels,
        seed,
        spawn: [
            WX as f32 * 0.5,
            height_at(WX as f32 * 0.5, WZ as f32 * 0.5) + 2.0,
            WZ as f32 * 0.5,
        ],
        columns,
        outdoor_air: Vec::new(),
        water: Vec::new(),
    };

    let mut world_mesh = Vec::new();
    let mut cube_verts: Vec<Vec<ImpostorVertex>> = (0..CUBE_COUNT).map(|_| Vec::new()).collect();

    // 0.2-unit heightfield: 640x640 cells, two triangles each.
    const CELLS: usize = 640;
    let step = WX as f32 / CELLS as f32;
    let side = CELLS + 1;
    let mut heights = vec![0f32; side * side];
    for iz in 0..side {
        for ix in 0..side {
            heights[iz * side + ix] = height_at(ix as f32 * step, iz as f32 * step);
        }
    }
    let mut terrain_normals = vec![Vec3::Y; side * side];
    for iz in 0..side {
        for ix in 0..side {
            let il = ix.saturating_sub(1);
            let ir = (ix + 1).min(side - 1);
            let jb = iz.saturating_sub(1);
            let jt = (iz + 1).min(side - 1);
            let dx =
                (heights[iz * side + ir] - heights[iz * side + il]) / ((ir - il) as f32 * step);
            let dz =
                (heights[jt * side + ix] - heights[jb * side + ix]) / ((jt - jb) as f32 * step);
            terrain_normals[iz * side + ix] = Vec3::new(-dx, 1.0, -dz).normalize();
        }
    }
    for iz in 0..CELLS {
        for ix in 0..CELLS {
            let x0 = ix as f32 * step;
            let z0 = iz as f32 * step;
            let x1 = x0 + step;
            let z1 = z0 + step;
            let h00 = heights[iz * side + ix];
            let h10 = heights[iz * side + ix + 1];
            let h01 = heights[(iz + 1) * side + ix];
            let h11 = heights[(iz + 1) * side + ix + 1];
            let p00 = Vec3::new(x0, h00, z0);
            let p10 = Vec3::new(x1, h10, z0);
            let p01 = Vec3::new(x0, h01, z1);
            let p11 = Vec3::new(x1, h11, z1);
            let n00 = terrain_normals[iz * side + ix];
            let n10 = terrain_normals[iz * side + ix + 1];
            let n01 = terrain_normals[(iz + 1) * side + ix];
            let n11 = terrain_normals[(iz + 1) * side + ix + 1];
            push_terrain_triangle(
                &mut world_mesh,
                &mut cube_verts,
                [p00, p01, p10],
                [n00, n01, n10],
            );
            push_terrain_triangle(
                &mut world_mesh,
                &mut cube_verts,
                [p10, p01, p11],
                [n10, n01, n11],
            );
        }
    }

    // An inhabited clearing: timber-and-stone houses around a winding dirt
    // road, with watchtowers, a fenced field, trees, rocks and a few of the
    // old abstract floating rings out in the hills.
    let stone_layer = block_layer(blocks::STONE, 0).unwrap();
    let log_layer = block_layer(blocks::LOG, 0).unwrap();
    let snow_layer = block_layer(blocks::SNOW, 2).unwrap();
    let leaves_layer = block_layer(blocks::LEAVES, 0).unwrap();
    let dirt_layer = block_layer(blocks::DIRT, 0).unwrap();
    let bedrock_layer = block_layer(blocks::BEDROCK, 0).unwrap();
    let vermilion_layer = block_layer(blocks::VERMILION, 0).unwrap();
    let ochre_layer = block_layer(blocks::OCHRE, 0).unwrap();
    let azure_layer = block_layer(blocks::AZURE, 0).unwrap();
    let cream_layer = block_layer(blocks::CREAM, 0).unwrap();
    let terracotta_layer = block_layer(blocks::TERRACOTTA, 0).unwrap();

    // The outlying thick-walled house variant is placed on open ground north
    // of the clearing. Its door points along the renderer's sun azimuth.
    // One GI probe per voxel gives an axial probe spacing of one world unit.
    // Use 1.5 * sqrt(3) spacings: 1.5 times the probe-diagonal thickness so
    // the wall, roof and floor all exceed the requested minimum.
    const GI_AXIAL_PROBE_DISTANCE: f32 = 1.0;
    const THICK_HOUSE_WALL_THICKNESS: f32 = 1.5 * 1.7320508075688772 * GI_AXIAL_PROBE_DISTANCE;
    let thick_house = (80.0f32, 108.0f32);
    let thick_sun = Vec3::new(0.45, 0.0, 0.35).normalize();
    let thick_door_yaw = 0.45f32.atan2(0.35);

    let houses: [(f32, f32); 8] = [
        (48.0, 62.0),
        (46.0, 74.0),
        (54.0, 85.0),
        (70.0, 50.0),
        (79.0, 60.0),
        (82.0, 72.0),
        (74.0, 85.0),
        (64.0, 88.0),
    ];
    for (k, &(cx, cz)) in houses.iter().enumerate() {
        let r = splitmix64(seed ^ (k as u64 + 17).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let width = 4.2 + ((r & 0xff) as f32 / 255.0) * 1.8;
        let depth = 3.8 + (((r >> 8) & 0xff) as f32 / 255.0) * 1.7;
        let wall_h = 2.7 + (((r >> 16) & 0xff) as f32 / 255.0) * 0.8;
        let roof_h = 1.3 + (((r >> 24) & 0xff) as f32 / 255.0) * 0.8;
        let yaw = (64.0 - cx).atan2(70.0 - cz);
        let roof_layer = match k % 3 {
            0 => snow_layer,
            1 => terracotta_layer,
            _ => ochre_layer,
        };
        let wall_layer = if k % 4 == 0 { log_layer } else { stone_layer };
        push_house(
            &mut world_mesh,
            &mut cube_verts,
            cx,
            cz,
            height_at(cx, cz),
            width,
            depth,
            wall_h,
            roof_h,
            yaw,
            roof_layer,
            wall_layer,
            HOUSE_WALL_THICKNESS,
        );
    }

    // An outlying thick-walled variant near the northern edge of the world.
    // The extra thickness grows entirely outward from the same interior
    // dimensions as the regular houses. Its doorway faces the sun azimuth
    // (+X, +Z), and the site is on open, gently descending ground in that
    // direction, so direct sun reaches the door without village obstruction.
    push_house(
        &mut world_mesh,
        &mut cube_verts,
        thick_house.0,
        thick_house.1,
        height_at(thick_house.0, thick_house.1),
        5.0,
        4.3,
        3.0,
        1.7,
        thick_door_yaw,
        terracotta_layer,
        stone_layer,
        THICK_HOUSE_WALL_THICKNESS,
    );
    let house_count = houses.len() + 1;

    // Fortified wall with a walk-through gatehouse and crenellated parapet.
    let gate_z = 55.0f32;
    let gate_x = 64.0 + 4.0 * (gate_z * 0.09).sin();
    let gate_ground = height_at(gate_x, gate_z);
    for side in [-1.0f32, 1.0] {
        let px = gate_x + side * 2.55;
        let g = height_at(px, gate_z);
        push_box(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(px, g + 2.2, gate_z),
            Vec3::new(0.72, 2.6, 1.05),
            0.0,
            stone_layer,
            stone_layer,
        );
        for k in 0..3 {
            let off = (k as f32 - 1.0) * 0.48;
            push_box(
                &mut world_mesh,
                &mut cube_verts,
                Vec3::new(px + off, g + 5.12, gate_z),
                Vec3::new(0.22, 0.35, 1.05),
                0.0,
                stone_layer,
                stone_layer,
            );
        }
    }
    push_box(
        &mut world_mesh,
        &mut cube_verts,
        Vec3::new(gate_x, gate_ground + 5.55, gate_z),
        Vec3::new(3.30, 0.35, 1.15),
        0.0,
        stone_layer,
        stone_layer,
    );
    for off in [-2.4f32, 0.0, 2.4] {
        push_box(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(gate_x + off, gate_ground + 6.25, gate_z),
            Vec3::new(0.45, 0.38, 1.05),
            0.0,
            stone_layer,
            stone_layer,
        );
    }
    let wall_min_x = 34.0f32;
    let wall_max_x = 94.0f32;
    for side in [-1.0f32, 1.0] {
        let (start, end) = if side < 0.0 {
            (wall_min_x, gate_x - 3.45)
        } else {
            (gate_x + 3.45, wall_max_x)
        };
        push_curtain_wall_run(
            &mut world_mesh,
            &mut cube_verts,
            &height_at,
            (start, gate_z),
            (1.0, 0.0),
            end - start,
            stone_layer,
        );
    }

    // The west end continues as an oblique section of the outer wall. Slightly
    // overlap the existing end so the 10-degree turn closes without a gap.
    let west_turn = 10.0f32.to_radians();
    let west_dir = (-west_turn.cos(), west_turn.sin());
    let overlap = 0.15;
    push_curtain_wall_run(
        &mut world_mesh,
        &mut cube_verts,
        &height_at,
        (
            wall_min_x - west_dir.0 * overlap,
            gate_z - west_dir.1 * overlap,
        ),
        west_dir,
        18.0,
        stone_layer,
    );

    // Open-sided market pavilion: overhanging roof on four posts with a table.
    let pav_x = 75.0f32;
    let pav_z = 68.0f32;
    let pav_g = height_at(pav_x, pav_z);
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            push_box(
                &mut world_mesh,
                &mut cube_verts,
                Vec3::new(pav_x + sx * 1.8, pav_g + 1.6, pav_z + sz * 1.55),
                Vec3::new(0.12, 1.6, 0.12),
                0.0,
                log_layer,
                log_layer,
            );
        }
    }
    push_gable_roof(
        &mut world_mesh,
        &mut cube_verts,
        Vec3::new(pav_x, 0.0, pav_z),
        pav_g + 3.2,
        2.45,
        2.05,
        1.1,
        0.0,
        terracotta_layer,
        ochre_layer,
    );
    push_box(
        &mut world_mesh,
        &mut cube_verts,
        Vec3::new(pav_x, pav_g + 0.42, pav_z),
        Vec3::new(0.85, 0.38, 0.55),
        0.2,
        log_layer,
        log_layer,
    );

    // Split-rail fences flanking the foreground approach road.
    for side in [-1.0f32, 1.0] {
        let mut z = 24.0f32;
        let mut prev: Option<Vec3> = None;
        while z <= 50.0 {
            let x = 64.0 + 4.0 * (z * 0.09).sin() + side * 2.6;
            let g = height_at(x, z);
            push_box(
                &mut world_mesh,
                &mut cube_verts,
                Vec3::new(x, g + 0.65, z),
                Vec3::new(0.11, 0.75, 0.11),
                0.0,
                log_layer,
                log_layer,
            );
            if let Some(p) = prev {
                for h in [0.42f32, 0.95f32] {
                    push_beam(
                        &mut world_mesh,
                        &mut cube_verts,
                        Vec3::new(p.x, p.y + h, p.z),
                        Vec3::new(x, g + h, z),
                        0.055,
                        log_layer,
                    );
                }
            }
            prev = Some(Vec3::new(x, g, z));
            z += 2.0;
        }
    }

    // Four stone watchtowers mark the corners of the settlement.
    for &(tx, tz) in &[(40.0, 82.0), (88.0, 84.0), (88.0, 51.0), (40.0, 49.0)] {
        let g = height_at(tx, tz);
        push_cylinder(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(tx, 0.0, tz),
            1.55,
            g - 0.6,
            g + 7.2,
            12,
            stone_layer,
        );
        push_cone(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(tx, 0.0, tz),
            2.05,
            g + 7.2,
            g + 10.3,
            12,
            snow_layer,
        );
    }

    // Winding road through the clearing.
    push_road(
        &mut world_mesh,
        &mut cube_verts,
        &height_at,
        &|z| 64.0 + 4.0 * (z * 0.09).sin(),
        5.0,
        123.0,
        1.45,
        dirt_layer,
    );

    // An over-ground barrel-vault tunnel carries the road just north of the
    // gatehouse. It is a hollow masonry shell sitting on the terrain rather
    // than a cut into it; its axis follows the road tangent so the road runs
    // through the open portals.
    let tunnel_z = 66.7f32;
    let tunnel_x = 64.0 + 4.0 * (tunnel_z * 0.09).sin();
    let tunnel_yaw = (4.0 * 0.09 * (tunnel_z * 0.09).cos()).atan2(1.0);
    push_over_ground_tunnel(
        &mut world_mesh,
        &mut cube_verts,
        Vec3::new(tunnel_x, 0.0, tunnel_z),
        height_at(tunnel_x, tunnel_z) - 0.05,
        tunnel_yaw,
        3.8,
        1.55,
        1.35,
        0.34,
        14,
        stone_layer,
    );

    // Non-green village props: a stone-and-timber well, a loaded wooden sled,
    // snow-capped stone waymarkers at the tunnel approach, and crates/barrels
    // clustered by the market and the tunnel's east portal.
    let mut props = 0usize;
    let well_x = 69.0f32;
    let well_z = 76.5f32;
    push_well(
        &mut world_mesh,
        &mut cube_verts,
        well_x,
        well_z,
        height_at(well_x, well_z),
        stone_layer,
        log_layer,
        bedrock_layer,
    );
    props += 1;

    let sled_x = 67.4f32;
    let sled_z = 60.6f32;
    push_sled(
        &mut world_mesh,
        &mut cube_verts,
        sled_x,
        sled_z,
        height_at(sled_x, sled_z),
        0.35,
        log_layer,
        dirt_layer,
        snow_layer,
    );
    props += 1;

    for &(marker_x, marker_z) in &[(59.2f32, 61.6f32), (63.9, 61.6)] {
        let g = height_at(marker_x, marker_z);
        push_box(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(marker_x, g + 0.65, marker_z),
            Vec3::new(0.22, 0.68, 0.22),
            0.15,
            stone_layer,
            stone_layer,
        );
        push_cone(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(marker_x, 0.0, marker_z),
            0.31,
            g + 1.33,
            g + 1.82,
            4,
            snow_layer,
        );
        props += 1;
    }

    for &(cx, cz, half, yaw, lift, layer) in &[
        (77.25f32, 64.55f32, 0.42f32, 0.18f32, 0.0f32, log_layer),
        (78.15, 64.85, 0.32, -0.20, 0.0, log_layer),
        (77.30, 64.60, 0.28, 0.40, 0.84, snow_layer),
        (65.45, 63.85, 0.34, 0.30, 0.0, log_layer),
        (66.05, 64.25, 0.26, -0.25, 0.0, log_layer),
    ] {
        let g = height_at(cx, cz);
        push_box(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(cx, g + lift + half, cz),
            Vec3::new(half, half, half),
            yaw,
            layer,
            layer,
        );
        props += 1;
    }

    for &(bx, bz) in &[
        (65.25f32, 65.25f32),
        (65.65, 65.85),
        (79.35, 66.95),
        (79.95, 67.45),
    ] {
        push_barrel(
            &mut world_mesh,
            &mut cube_verts,
            bx,
            bz,
            height_at(bx, bz),
            log_layer,
            stone_layer,
        );
        props += 1;
    }

    // Large colored, non-green landmarks: a red/cream striped market canopy
    // with terracotta amphorae, a tall azure-painted cistern, and painted
    // banners along the curtain wall. The pavilion roof was recolored to
    // terracotta above as well, so the clearing has broad warm/cool albedo
    // surfaces for GI to bounce instead of mostly green foliage.
    let tent_x = 69.2f32;
    let tent_z = 71.9f32;
    let tent_yaw = 0.12f32;
    let tent_g = height_at(tent_x, tent_z);
    let tent_origin = Vec3::new(tent_x, 0.0, tent_z);
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            let pxz = tent_origin + rot_y(Vec3::new(sx * 2.75, 0.0, sz * 1.8), tent_yaw);
            push_box(
                &mut world_mesh,
                &mut cube_verts,
                Vec3::new(pxz.x, tent_g + 1.35, pxz.z),
                Vec3::new(0.10, 1.45, 0.10),
                tent_yaw,
                log_layer,
                log_layer,
            );
        }
    }
    push_striped_gable_roof(
        &mut world_mesh,
        &mut cube_verts,
        tent_origin,
        tent_g + 2.65,
        2.95,
        2.0,
        1.25,
        tent_yaw,
        8,
        vermilion_layer,
        cream_layer,
        ochre_layer,
    );
    push_box(
        &mut world_mesh,
        &mut cube_verts,
        Vec3::new(tent_x, tent_g + 0.55, tent_z),
        Vec3::new(1.2, 0.45, 0.5),
        tent_yaw,
        log_layer,
        log_layer,
    );
    for &(lx, lz, body_layer, band_layer) in &[
        (-2.25f32, 1.15f32, terracotta_layer, ochre_layer),
        (2.15, 1.1, terracotta_layer, cream_layer),
    ] {
        let pos = tent_origin + rot_y(Vec3::new(lx, 0.0, lz), tent_yaw);
        push_amphora(
            &mut world_mesh,
            &mut cube_verts,
            pos.x,
            pos.z,
            height_at(pos.x, pos.z),
            body_layer,
            band_layer,
        );
        props += 1;
    }
    props += 1; // striped canopy

    let cistern_x = 81.5f32;
    let cistern_z = 64.8f32;
    push_painted_cistern(
        &mut world_mesh,
        &mut cube_verts,
        cistern_x,
        cistern_z,
        height_at(cistern_x, cistern_z),
        stone_layer,
        azure_layer,
        terracotta_layer,
        ochre_layer,
        snow_layer,
    );
    props += 1;

    for &(bx, main_layer, band_layer) in &[
        (44.0f32, vermilion_layer, ochre_layer),
        (51.0, azure_layer, cream_layer),
        (69.0, azure_layer, ochre_layer),
        (77.0, vermilion_layer, cream_layer),
    ] {
        let g = height_at(bx, 55.0);
        push_box(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(bx, g + 3.75, 54.44),
            Vec3::new(0.58, 1.15, 0.035),
            0.0,
            main_layer,
            main_layer,
        );
        push_box(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(bx, g + 4.35, 54.39),
            Vec3::new(0.62, 0.18, 0.035),
            0.0,
            band_layer,
            band_layer,
        );
        push_box(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(bx, g + 3.35, 54.39),
            Vec3::new(0.20, 0.20, 0.035),
            0.0,
            band_layer,
            band_layer,
        );
        props += 1;
    }

    // A fenced paddock east of the village.
    let fence: [(f32, f32); 4] = [(84.0, 56.0), (97.0, 56.0), (97.0, 69.0), (84.0, 69.0)];
    for edge in 0..4 {
        let a = fence[edge];
        let b = fence[(edge + 1) % 4];
        let steps = ((b.0 - a.0).hypot(b.1 - a.1) / 2.0).ceil() as usize;
        let mut prev: Option<Vec3> = None;
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let x = a.0 + (b.0 - a.0) * t;
            let z = a.1 + (b.1 - a.1) * t;
            let g = height_at(x, z);
            // Each corner is shared with the next edge. The rail loop still
            // visits the endpoint, but the post is emitted only by the edge
            // that starts there.
            if i < steps {
                push_box(
                    &mut world_mesh,
                    &mut cube_verts,
                    Vec3::new(x, g + 0.65, z),
                    Vec3::new(0.12, 0.75, 0.12),
                    0.0,
                    log_layer,
                    log_layer,
                );
            }
            if let Some(p) = prev {
                for h in [0.42f32, 0.95f32] {
                    push_beam(
                        &mut world_mesh,
                        &mut cube_verts,
                        Vec3::new(p.x, p.y + h, p.z),
                        Vec3::new(x, g + h, z),
                        0.06,
                        log_layer,
                    );
                }
            }
            prev = Some(Vec3::new(x, g, z));
        }
    }

    // Keep the thick-walled outlying house and its sunward approach clear of
    // scattered forest, boulders and floating rings so the sun reaches the
    // doorway unobstructed.
    let thick_house_clear = |x: f32, z: f32| {
        let dx = x - thick_house.0;
        let dz = z - thick_house.1;
        if dx.hypot(dz) < 11.0 {
            return true;
        }
        let along = dx * thick_sun.x + dz * thick_sun.z;
        let across = (dx * thick_sun.z - dz * thick_sun.x).abs();
        along >= 0.0 && along <= 16.0 && across <= 7.0
    };

    // Forest outside the clearing.
    let tree_count = 420usize;
    let mut trees = 0usize;
    for k in 0..tree_count {
        let r = splitmix64(seed ^ (k as u64 + 101).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let x = 4.0 + ((r & 0xffff) as f32 / 65535.0) * (WX as f32 - 8.0);
        let z = 4.0 + (((r >> 16) & 0xffff) as f32 / 65535.0) * (WZ as f32 - 8.0);
        if (x - 64.0).hypot(z - 70.0) < 20.0 {
            continue;
        }
        if thick_house_clear(x, z) {
            continue;
        }
        let g = height_at(x, z);
        let height = 3.1 + (((r >> 32) & 0xff) as f32 / 255.0) * 3.0;
        let yaw = (((r >> 40) & 0xff) as f32 / 255.0) * std::f32::consts::TAU;
        let leaf = if g > 31.0 && (k % 3) == 0 {
            snow_layer
        } else {
            leaves_layer
        };
        push_tree(&mut world_mesh, &mut cube_verts, x, z, g, height, yaw, leaf);
        trees += 1;
    }

    // Boulders and outcrops scattered outside the built-up clearing.
    let mut rocks = 0usize;
    for k in 0..130usize {
        let r = splitmix64(seed ^ (k as u64 + 1009).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let x = 4.0 + ((r & 0xffff) as f32 / 65535.0) * (WX as f32 - 8.0);
        let z = 4.0 + (((r >> 16) & 0xffff) as f32 / 65535.0) * (WZ as f32 - 8.0);
        if (x - 64.0).hypot(z - 70.0) < 21.0 {
            continue;
        }
        if thick_house_clear(x, z) {
            continue;
        }
        let g = height_at(x, z);
        let radius = 0.55 + (((r >> 32) & 0xff) as f32 / 255.0) * 1.5;
        let height = 0.45 + (((r >> 40) & 0xff) as f32 / 255.0) * 1.3;
        let yaw = (((r >> 48) & 0xff) as f32 / 255.0) * std::f32::consts::TAU;
        push_rock(
            &mut world_mesh,
            &mut cube_verts,
            x,
            z,
            g,
            radius,
            height,
            yaw,
            if g > 33.0 { snow_layer } else { stone_layer },
        );
        rocks += 1;
    }

    // Keep a small amount of the original abstract test geometry in the hills.
    let torus_count = 16usize;
    let mut tori = 0usize;
    for k in 0..torus_count * 3 {
        let r = splitmix64(seed ^ (k as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let x = 10.0 + ((r & 0xffff) as f32 / 65535.0) * (WX as f32 - 20.0);
        let z = 10.0 + (((r >> 16) & 0xffff) as f32 / 65535.0) * (WZ as f32 - 20.0);
        if (x - 64.0).hypot(z - 70.0) < 28.0 {
            continue;
        }
        if thick_house_clear(x, z) {
            continue;
        }
        if tori >= torus_count {
            break;
        }
        let radius = 2.2 + (((r >> 32) & 0xff) as f32 / 255.0) * 4.3;
        let tube = 0.40 + (((r >> 40) & 0xff) as f32 / 255.0) * 0.75;
        let y = height_at(x, z) + 3.0 + (((r >> 48) & 0xff) as f32 / 255.0) * 11.0;
        let layer = if k % 3 == 0 {
            snow_layer
        } else if k % 3 == 1 {
            leaves_layer
        } else {
            stone_layer
        };
        push_torus(
            &mut world_mesh,
            &mut cube_verts,
            Vec3::new(x, y, z),
            radius,
            tube,
            layer,
        );
        tori += 1;
    }

    // Quarry-pond water surface just below the clearing's y=20.5 rim. The
    // rectangular plane spans the whole depression, so terrain hides its edge
    // all the way around; the shoreline is the terrain/plane intersection, not
    // a grid-cell boundary. Water is appended last so the CSM shadow pass can
    // exclude it by stopping before the first WATER_LAYER vertex.
    let water_top = 20.0f32;
    let water_layer = blocks::WATER_LAYER as f32;
    let water_x0 = 49.5f32;
    let water_z0 = 65.5f32;
    let water_x1 = 64.5f32;
    let water_z1 = 80.5f32;
    let water_step = 0.5f32;
    let water_nx = ((water_x1 - water_x0) / water_step).ceil() as usize;
    let water_nz = ((water_z1 - water_z0) / water_step).ceil() as usize;
    let mut water_volume_cells = Vec::new();
    for iz in 0..water_nz {
        for ix in 0..water_nx {
            let x = water_x0 + ix as f32 * water_step;
            let z = water_z0 + iz as f32 * water_step;
            if height_at(x + water_step * 0.5, z + water_step * 0.5) >= water_top {
                continue;
            }
            let bottom = height_at(x + water_step * 0.5, z + water_step * 0.5).min(water_top);
            water_volume_cells.push(WaterVolumeCell {
                x0: x,
                x1: x + water_step,
                z0: z,
                z1: z + water_step,
                bottom,
                top: water_top,
            });
        }
    }
    let p00 = [water_x0, water_top, water_z0];
    let p10 = [water_x1, water_top, water_z0];
    let p01 = [water_x0, water_top, water_z1];
    let p11 = [water_x1, water_top, water_z1];
    let water_uv = |px: f32, pz: f32| [px * 0.4, pz * 0.4];
    for pos in [p00, p01, p10, p10, p01, p11] {
        world_mesh.push(WorldVertex {
            pos,
            normal: [0.0, 1.0, 0.0],
            uv: water_uv(pos[0], pos[2]),
            layer: water_layer,
        });
    }

    let mut impostor_mesh = Vec::new();
    let mut ranges = Vec::with_capacity(CUBE_COUNT);
    for verts in cube_verts {
        ranges.push(ImpostorRange {
            start: impostor_mesh.len() as u32,
            count: verts.len() as u32,
        });
        impostor_mesh.extend(verts);
    }

    let triangles = world_mesh.len() / 3;
    TrimeshData {
        world,
        world_mesh,
        impostor_mesh,
        ranges,

        water_volume: WaterVolume {
            cells: water_volume_cells,
        },
        triangles,
        tori,
        houses: house_count,
        trees,
        rocks,
        props,
    }
}
