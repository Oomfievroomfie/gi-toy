//! Large procedural triangle-mesh scene for exercising the impostor GI path
//! without voxel geometry.
//!
//! The visible world is a dense heightfield with a settlement of hollow
//! houses, watchtowers, trees, rocks, fences, a gatehouse wall, a pavilion,
//! a road and a quarry pond, plus a few abstract tori.
//! Every source triangle is clipped against the 8x8x8 metacube bounds it
//! overlaps; those clipped pieces become the impostor source geometry,
//! ordered by cube. A coarse voxel occupancy grid is built only to tell GI
//! which probe cells are solid and to provide the per-metacube empty
//! quick-out flag.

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
    pub triangles: usize,
    pub tori: usize,
    pub houses: usize,
    pub trees: usize,
    pub rocks: usize,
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
    p: [Vec3; 3],
    uv: [[f32; 2]; 3],
    normals: [Vec3; 3],
    layer: u32,
) {
    if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() < 1e-16 {
        return;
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
}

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
) {
    let stone = block_layer(blocks::STONE, 0).unwrap();
    let log = block_layer(blocks::LOG, 0).unwrap();
    let window = block_layer(blocks::SNOW, 2).unwrap();
    let center = Vec3::new(cx, 0.0, cz);
    let base = ground + 0.25;
    // Foundation and walls.
    push_box(
        world_mesh,
        cube_verts,
        Vec3::new(cx, ground + 0.1, cz),
        Vec3::new(width * 0.5 + 0.2, 0.25, depth * 0.5 + 0.2),
        yaw,
        stone,
        stone,
    );
    // Hollow walls. The front wall is split around an open doorway so the
    // houses have real interiors that GI and shadows can reach and occlude.
    let thickness = 0.26;
    let half_t = thickness * 0.5;
    let wall_center_y = base + wall_h * 0.5;
    let wall_half = Vec3::new(width * 0.5, wall_h * 0.5, half_t);
    let side_half = Vec3::new(half_t, wall_h * 0.5, depth * 0.5);
    let back_front = depth * 0.5 - half_t;
    for (lx, lz, half) in [
        (0.0, -back_front, wall_half),
        (-(width * 0.5 - half_t), 0.0, side_half),
        (width * 0.5 - half_t, 0.0, side_half),
    ] {
        let p = center + rot_y(Vec3::new(lx, wall_center_y, lz), yaw);
        push_box(world_mesh, cube_verts, p, half, yaw, wall_layer, wall_layer);
    }
    let door_w = 1.15f32;
    let door_h = 1.9f32.min(wall_h - 0.55);
    let side_half_x = (width - door_w) * 0.25;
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
                    Vec3::new(sx * width * 0.5, base + wall_h * 0.5, sz * depth * 0.5),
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
    let front_z = depth * 0.5 + 0.04;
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
            Vec3::new(0.0, base + door_h + 0.08, depth * 0.5 + 0.02),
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
    // Gabled roof with overhang and a stone chimney.
    let roof_base = base + wall_h;
    push_gable_roof(
        world_mesh,
        cube_verts,
        center,
        roof_base,
        width * 0.5 + 0.32,
        depth * 0.5 + 0.32,
        roof_h,
        yaw,
        roof_layer,
        wall_layer,
    );
    let chimney = center
        + rot_y(
            Vec3::new(width * 0.24, roof_base + roof_h * 0.45, depth * 0.18),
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
/// geometry. The voxel buffer is only probe occupancy / chunk-existence data;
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
    let mut world = World {
        voxels,
        seed,
        spawn: [
            WX as f32 * 0.5,
            height_at(WX as f32 * 0.5, WZ as f32 * 0.5) + 2.0,
            WZ as f32 * 0.5,
        ],
        columns,
        outdoor_air: Vec::new(),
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
            1 => leaves_layer,
            _ => log_layer,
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
        );
    }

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
        Vec3::new(3.25, 0.35, 1.15),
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
    for side in [-1.0f32, 1.0] {
        let (start, end) = if side < 0.0 {
            (34.0, gate_x - 3.45)
        } else {
            (gate_x + 3.45, 94.0)
        };
        let mut x = start;
        while x < end - 0.05 {
            let len = (end - x).min(3.8);
            let cx = x + len * 0.5;
            let g = height_at(cx, gate_z);
            push_box(
                &mut world_mesh,
                &mut cube_verts,
                Vec3::new(cx, g + 2.2, gate_z),
                Vec3::new(len * 0.5, 2.8, 0.5),
                0.0,
                stone_layer,
                stone_layer,
            );
            push_box(
                &mut world_mesh,
                &mut cube_verts,
                Vec3::new(cx, g + 5.10, gate_z),
                Vec3::new(len * 0.5 + 0.16, 0.18, 0.66),
                0.0,
                stone_layer,
                stone_layer,
            );
            let battens = (len / 1.45).floor().max(1.0) as usize;
            for k in 0..battens {
                let mx = x + (k as f32 + 0.5) * len / battens as f32;
                push_box(
                    &mut world_mesh,
                    &mut cube_verts,
                    Vec3::new(mx, g + 5.66, gate_z),
                    Vec3::new(0.31, 0.38, 0.48),
                    0.0,
                    stone_layer,
                    stone_layer,
                );
            }
            x += len;
        }
    }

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
        leaves_layer,
        log_layer,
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
            push_box(
                &mut world_mesh,
                &mut cube_verts,
                Vec3::new(x, g + 0.65, z),
                Vec3::new(0.12, 0.75, 0.12),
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
                        0.06,
                        log_layer,
                    );
                }
            }
            prev = Some(Vec3::new(x, g, z));
        }
    }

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

    // Quarry-pond water surface just below the clearing's y=20.5 rim. Water
    // is appended last so the CSM shadow pass can exclude it by stopping
    // before the first WATER_LAYER vertex.
    let water_top = 20.0f32;
    let water_layer = blocks::WATER_LAYER as f32;
    let water_x0 = 49.5f32;
    let water_z0 = 65.5f32;
    let water_x1 = 64.5f32;
    let water_z1 = 80.5f32;
    let water_step = 0.5f32;
    let water_nx = ((water_x1 - water_x0) / water_step).ceil() as usize;
    let water_nz = ((water_z1 - water_z0) / water_step).ceil() as usize;
    for iz in 0..water_nz {
        for ix in 0..water_nx {
            let x = water_x0 + ix as f32 * water_step;
            let z = water_z0 + iz as f32 * water_step;
            if height_at(x + water_step * 0.5, z + water_step * 0.5) >= water_top {
                continue;
            }
            let x1 = x + water_step;
            let z1 = z + water_step;
            let p00 = [x, water_top, z];
            let p10 = [x1, water_top, z];
            let p01 = [x, water_top, z1];
            let p11 = [x1, water_top, z1];
            let uv = |px: f32, pz: f32| [px * 0.4, pz * 0.4];
            for pos in [p00, p01, p10, p10, p01, p11] {
                world_mesh.push(WorldVertex {
                    pos,
                    normal: [0.0, 1.0, 0.0],
                    uv: uv(pos[0], pos[2]),
                    layer: water_layer,
                });
            }
        }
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

    // Some floating rings occupy voxel chunks whose terrain is lower. Make
    // sure every chunk that produced geometry has a non-empty occupancy flag.
    for (ci, range) in ranges.iter().enumerate() {
        if range.count == 0 {
            continue;
        }
        let cx = (ci % NCX as usize) as i32;
        let cy = ((ci / NCX as usize) % NCY as usize) as i32;
        let cz = (ci / (NCX * NCY) as usize) as i32;
        let mut occupied = false;
        'scan: for lz in 0..CUBE {
            for ly in 0..CUBE {
                for lx in 0..CUBE {
                    if world.voxels[index(cx * CUBE + lx, cy * CUBE + ly, cz * CUBE + lz)] != 0 {
                        occupied = true;
                        break 'scan;
                    }
                }
            }
        }
        if !occupied {
            world.voxels[index(cx * CUBE, cy * CUBE, cz * CUBE)] = blocks::STONE;
        }
    }

    let triangles = world_mesh.len() / 3;
    TrimeshData {
        world,
        world_mesh,
        impostor_mesh,
        ranges,
        triangles,
        tori,
        houses: houses.len(),
        trees,
        rocks,
    }
}
