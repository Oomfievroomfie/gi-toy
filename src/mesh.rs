//! CPU mesh builders for the visible terrain and for the per-cube impostor
//! source geometry.

use crate::blocks::{block_layer, is_solid, WATER_LAYER};
use crate::world::{index, World, CUBE, CUBE_COUNT, NCX, NCY, NCZ, SEA_LEVEL, WX, WZ};

/// Face order: +X, -X, +Y, -Y, +Z, -Z.
pub const FACE_DIRS: [[i32; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

pub const FACE_NORMALS: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
];

/// Four corners per face (position offset within the voxel, UV).
/// Corner order makes the geometric normal match the outward `FACE_NORMALS`
/// under the renderer's front-face convention, so the geometry passes can
/// back-face cull while water stays double-sided.
pub const FACE_CORNERS: [[([f32; 3], [f32; 2]); 4]; 6] = [
    // +X
    [
        ([1.0, 0.0, 0.0], [0.0, 1.0]),
        ([1.0, 1.0, 0.0], [0.0, 0.0]),
        ([1.0, 1.0, 1.0], [1.0, 0.0]),
        ([1.0, 0.0, 1.0], [1.0, 1.0]),
    ],
    // -X
    [
        ([0.0, 0.0, 1.0], [0.0, 1.0]),
        ([0.0, 1.0, 1.0], [0.0, 0.0]),
        ([0.0, 1.0, 0.0], [1.0, 0.0]),
        ([0.0, 0.0, 0.0], [1.0, 1.0]),
    ],
    // +Y
    [
        ([0.0, 1.0, 1.0], [0.0, 0.0]),
        ([1.0, 1.0, 1.0], [1.0, 0.0]),
        ([1.0, 1.0, 0.0], [1.0, 1.0]),
        ([0.0, 1.0, 0.0], [0.0, 1.0]),
    ],
    // -Y
    [
        ([0.0, 0.0, 0.0], [0.0, 0.0]),
        ([1.0, 0.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.0, 1.0], [1.0, 1.0]),
        ([0.0, 0.0, 1.0], [0.0, 1.0]),
    ],
    // +Z
    [
        ([1.0, 0.0, 1.0], [0.0, 1.0]),
        ([1.0, 1.0, 1.0], [0.0, 0.0]),
        ([0.0, 1.0, 1.0], [1.0, 0.0]),
        ([0.0, 0.0, 1.0], [1.0, 1.0]),
    ],
    // -Z
    [
        ([0.0, 0.0, 0.0], [0.0, 1.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0]),
        ([1.0, 1.0, 0.0], [1.0, 0.0]),
        ([1.0, 0.0, 0.0], [1.0, 1.0]),
    ],
];

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub layer: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ImpostorVertex {
    /// Position relative to the cube origin, 0..8.
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub layer: f32,
    pub normal: [f32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ImpostorRange {
    pub start: u32,
    pub count: u32,
}

/// Builds the normal terrain mesh. Only faces exposed to non-solid voxels are
/// emitted. The vertex buffer is static for the lifetime of the world.
pub fn build_world_mesh(world: &World) -> Vec<WorldVertex> {
    let mut verts = Vec::new();
    for z in 0..crate::world::WZ {
        for y in 0..crate::world::WY {
            for x in 0..crate::world::WX {
                let block = world.get(x, y, z);
                if !is_solid(block) {
                    continue;
                }
                for face in 0..6 {
                    let d = FACE_DIRS[face];
                    if world.is_solid(x + d[0], y + d[1], z + d[2]) {
                        continue;
                    }
                    let Some(layer) = block_layer(block, face) else {
                        continue;
                    };
                    let corners = &FACE_CORNERS[face];
                    let n = FACE_NORMALS[face];
                    let order = [0usize, 1, 2, 0, 2, 3];
                    for &ci in &order {
                        let (off, uv) = corners[ci];
                        verts.push(WorldVertex {
                            pos: [x as f32 + off[0], y as f32 + off[1], z as f32 + off[2]],
                            normal: n,
                            uv,
                            layer: layer as f32,
                        });
                    }
                }
            }
        }
    }

    // Flooded voxel water volume: emit every exposed water/air boundary face.
    // The water mask is flood-filled sideways and down from sea-level outdoor
    // air, so cave pools and flooded tunnels get their own surfaces instead of
    // inheriting a per-column sea-level top.
    let order = [0usize, 1, 2, 0, 2, 3];
    for z in 0..WZ {
        for x in 0..WX {
            for y in 0..=SEA_LEVEL {
                if !world.water[index(x, y, z)] {
                    continue;
                }
                for face in 0..6 {
                    let d = FACE_DIRS[face];
                    let (nx, ny, nz) = (x + d[0], y + d[1], z + d[2]);
                    if nx < 0 || ny < 0 || nz < 0 || nx >= WX || ny >= crate::world::WY || nz >= WZ
                    {
                        continue;
                    }
                    if world.water[index(nx, ny, nz)] || world.is_solid(nx, ny, nz) {
                        continue;
                    }
                    let corners = &FACE_CORNERS[face];
                    let normal = FACE_NORMALS[face];
                    for &ci in &order {
                        let (off, uv) = corners[ci];
                        verts.push(WorldVertex {
                            pos: [
                                x as f32 + off[0],
                                y as f32 + off[1] + 0.001,
                                z as f32 + off[2],
                            ],
                            normal,
                            uv,
                            layer: WATER_LAYER as f32,
                        });
                    }
                }
            }
        }
    }
    verts
}

/// Builds one impostor source vertex range per metacube, ordered by
/// `cube_index(cx, cy, cz)` (X fastest, then Y, then Z).
pub fn build_impostor_mesh(world: &World) -> (Vec<ImpostorVertex>, Vec<ImpostorRange>) {
    let mut verts = Vec::new();
    let mut ranges = vec![ImpostorRange::default(); CUBE_COUNT];

    for cz in 0..NCZ {
        for cy in 0..NCY {
            for cx in 0..NCX {
                let ci = (cx + NCX * (cy + NCY * cz)) as usize;
                let start = verts.len() as u32;
                let bx = cx * CUBE;
                let by = cy * CUBE;
                let bz = cz * CUBE;

                for lz in 0..CUBE {
                    for ly in 0..CUBE {
                        for lx in 0..CUBE {
                            let (wx, wy, wz) = (bx + lx, by + ly, bz + lz);
                            let block = world.get(wx, wy, wz);
                            if !is_solid(block) {
                                continue;
                            }
                            for face in 0..6 {
                                let d = FACE_DIRS[face];
                                let nlx = lx + d[0];
                                let nly = ly + d[1];
                                let nlz = lz + d[2];
                                let neighbor_outside_cube = nlx < 0
                                    || nly < 0
                                    || nlz < 0
                                    || nlx >= CUBE
                                    || nly >= CUBE
                                    || nlz >= CUBE;
                                // Each impostor must represent the cube's own solid
                                // occupancy in isolation. Faces on the cube boundary
                                // are therefore kept even when the adjacent world
                                // voxel is solid; otherwise solid-to-solid boundaries
                                // disappear from the views and rays tunnel through
                                // thick rock (causing cave light leaks). Interior
                                // solid-to-solid faces stay hidden as usual.
                                if !neighbor_outside_cube
                                    && world.is_solid(wx + d[0], wy + d[1], wz + d[2])
                                {
                                    continue;
                                }
                                let Some(layer) = block_layer(block, face) else {
                                    continue;
                                };
                                let corners = &FACE_CORNERS[face];
                                let order = [0usize, 1, 2, 0, 2, 3];
                                for &k in &order {
                                    let (off, uv) = corners[k];
                                    verts.push(ImpostorVertex {
                                        pos: [
                                            lx as f32 + off[0],
                                            ly as f32 + off[1],
                                            lz as f32 + off[2],
                                        ],
                                        uv,
                                        layer: layer as f32,
                                        normal: FACE_NORMALS[face],
                                    });
                                }
                            }
                        }
                    }
                }
                ranges[ci] = ImpostorRange {
                    start,
                    count: verts.len() as u32 - start,
                };
            }
        }
    }
    (verts, ranges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::generate;

    #[test]
    fn meshes_are_nonempty_and_consistent() {
        let w = generate(0x5EED);
        let world_mesh = build_world_mesh(&w);
        assert!(!world_mesh.is_empty());
        assert_eq!(world_mesh.len() % 6, 0);
        let (imp, ranges) = build_impostor_mesh(&w);
        assert_eq!(ranges.len(), CUBE_COUNT);
        assert!(!imp.is_empty());
        assert_eq!(imp.len() % 6, 0);
        let mut accounted = 0u32;
        for r in &ranges {
            assert_eq!(r.count % 6, 0);
            assert!((r.start as usize) <= imp.len());
            accounted += r.count;
        }
        assert_eq!(accounted as usize, imp.len());
        // Local positions always fit inside the 8x8x8 cube.
        assert!(imp
            .iter()
            .all(|v| v.pos.iter().all(|&p| (0.0..=8.0).contains(&p))));
    }

    #[test]
    fn water_surface_covers_lowland_columns() {
        let w = generate(0x5EED);
        let mesh = build_world_mesh(&w);
        let water: Vec<_> = mesh
            .iter()
            .filter(|v| v.layer == WATER_LAYER as f32)
            .collect();
        assert!(!water.is_empty());
        assert_eq!(water.len() % 6, 0);
        let expected_y = SEA_LEVEL as f32 + 1.0 + 0.001;
        let water_columns: std::collections::HashSet<(i32, i32)> = water
            .chunks(6)
            .filter(|quad| quad[0].normal == [0.0, 1.0, 0.0] && quad[0].pos[1] == expected_y)
            .map(|quad| {
                let x = quad.iter().map(|v| v.pos[0]).fold(f32::INFINITY, f32::min);
                let z = quad.iter().map(|v| v.pos[2]).fold(f32::INFINITY, f32::min);
                (x as i32, z as i32)
            })
            .collect();
        let expected: std::collections::HashSet<(i32, i32)> = (0..WZ)
            .flat_map(|z| (0..WX).map(move |x| (x, z)))
            .filter(|&(x, z)| w.water[index(x, SEA_LEVEL, z)] && !w.is_solid(x, SEA_LEVEL + 1, z))
            .collect();
        assert_eq!(water_columns, expected);
        assert!((0..SEA_LEVEL).any(|y| (0..WZ).any(|z| (0..WX).any(|x| w.water[index(x, y, z)]))));
        assert!(
            water_columns
                .iter()
                .any(|&(x, z)| w.top_at(x, z) >= SEA_LEVEL),
            "outdoor air under overhangs should carry water"
        );
    }
}
