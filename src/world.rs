//! Voxel world generation with genuinely 3D Perlin noise.
//!
//! The world is 128 x 48 x 128 blocks, which is 16 x 6 x 16 GI metacubes of
//! 8 x 8 x 8 voxels each.

use crate::blocks::*;
use crate::noise::{splitmix64, Perlin};
use std::collections::VecDeque;

pub const WX: i32 = 128;
pub const WY: i32 = 48;
pub const WZ: i32 = 128;
pub const CUBE: i32 = 8;
pub const NCX: i32 = WX / CUBE;
pub const NCY: i32 = WY / CUBE;
pub const NCZ: i32 = WZ / CUBE;
pub const CUBE_COUNT: usize = (NCX * NCY * NCZ) as usize;
/// Lowlands at or below this terrain top become sandy beaches; water covers
/// sea-level cells connected to outdoor air, up to the surface at SEA_LEVEL + 1.
pub const SEA_LEVEL: i32 = 15;
/// High terrain at or above this top is snow-capped.
pub const SNOW_LINE: i32 = 29;

#[inline]
pub fn index(x: i32, y: i32, z: i32) -> usize {
    (x + WX * (y + WY * z)) as usize
}

#[inline]
pub fn in_bounds(x: i32, y: i32, z: i32) -> bool {
    x >= 0 && y >= 0 && z >= 0 && x < WX && y < WY && z < WZ
}

#[inline]
pub fn cube_index(cx: i32, cy: i32, cz: i32) -> usize {
    (cx + NCX * (cy + NCY * cz)) as usize
}

pub struct World {
    pub voxels: Vec<u8>,
    pub seed: u64,
    pub spawn: [f32; 3],
    /// Highest solid block per column, for debugging / stats.
    pub columns: Vec<i32>,
    /// Air cells reachable from the sky or the outer boundary through air.
    /// Water may only occupy columns whose sea-level cell is in this set.
    pub outdoor_air: Vec<bool>,
    /// Flood-filled voxel water volume: sea-level outdoor air spreads sideways
    /// and down through air cells. This is the authoritative underwater test.
    pub water: Vec<bool>,
}

impl World {
    #[inline]
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        if in_bounds(x, y, z) {
            self.voxels[index(x, y, z)]
        } else {
            AIR
        }
    }

    #[inline]
    pub fn is_solid(&self, x: i32, y: i32, z: i32) -> bool {
        is_solid(self.get(x, y, z))
    }

    /// Game-state water-volume lookup: air cells below the sea-level water
    /// surface in columns connected to the outdoor airspace are underwater.
    pub fn is_underwater(&self, p: [f32; 3]) -> bool {
        let x = p[0].floor() as i32;
        let z = p[2].floor() as i32;
        if !in_bounds(x, 0, z) || p[1] < 0.0 || p[1] >= SEA_LEVEL as f32 + 1.0 + 0.001 {
            return false;
        }
        let y = (p[1].floor() as i32).min(SEA_LEVEL);
        self.water[index(x, y, z)]
    }

    pub fn top_at(&self, x: i32, z: i32) -> i32 {
        self.columns[(x + WX * z) as usize]
    }

    pub fn count_solid(&self) -> usize {
        self.voxels.iter().filter(|&&b| b != AIR).count()
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn hash_u64(x: i32, z: i32, seed: u64) -> u64 {
    splitmix64(
        seed ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (z as u64).wrapping_mul(0xD1B5_4A32_D192_ED03),
    )
}

/// Generates the world. Terrain height, mountain mask, ridge detail and cave
/// carving all sample 3D Perlin noise.
pub fn generate(seed: u64) -> World {
    let terrain = Perlin::new(seed);
    let detail = Perlin::new(seed.wrapping_add(0x1111_2222_3333_4444));
    let mountain = Perlin::new(seed.wrapping_add(0x5555_6666_7777_8888));
    let cave_a = Perlin::new(seed.wrapping_add(0xA5A5_5A5A_1234_5678));
    let cave_b = Perlin::new(seed.wrapping_add(0x0F0F_F0F0_8765_4321));

    let mut voxels = vec![AIR; (WX * WY * WZ) as usize];
    let mut heights = vec![0i32; (WX * WZ) as usize];
    let max_top = WY - 10; // leave room for tree crowns

    // ---- Base terrain: 3D noise sampled over the XZ plane plus 3D detail. ----
    for z in 0..WZ {
        for x in 0..WX {
            let wx = x as f32;
            let wz = z as f32;

            let continental = terrain.fbm(wx * 0.0080, 3.17, wz * 0.0080, 4, 2.0, 0.5);
            let hills = detail.fbm(wx * 0.0310, 9.31, wz * 0.0310, 3, 2.0, 0.5);
            let mountain_mask_raw = mountain.fbm(wx * 0.0110, 1.23, wz * 0.0110, 3, 2.0, 0.5);
            let mountain_mask = smoothstep(0.02, 0.40, mountain_mask_raw);
            let ridge_n = mountain.fbm(wx * 0.0220, 7.71, wz * 0.0220, 4, 2.0, 0.5);
            let ridge = 1.0 - ridge_n.abs();
            let peaks = smoothstep(0.25, 0.85, ridge);

            let h = 15.0 + continental * 7.0 + hills * 2.2 + mountain_mask * (1.0 + peaks * 13.0);
            let h = (h.round() as i32).clamp(5, max_top);
            heights[(x + WX * z) as usize] = h;

            let top_block = if h <= SEA_LEVEL {
                SAND
            } else if h >= SNOW_LINE {
                SNOW
            } else {
                GRASS
            };

            for y in 0..=h {
                let b = if y == 0 {
                    BEDROCK
                } else if y == h {
                    top_block
                } else if y >= h - 3 {
                    if h <= SEA_LEVEL {
                        SAND
                    } else {
                        DIRT
                    }
                } else {
                    STONE
                };
                voxels[index(x, y, z)] = b;
            }
        }
    }

    // ---- 3D cave carving. Two noise fields form winding tunnels. ----
    // Carve through the top of the terrain as well, so a few tunnels break
    // through as natural cave mouths/skylights instead of every cave being a
    // sealed underground pocket.
    for z in 1..WZ - 1 {
        for x in 1..WX - 1 {
            let h = heights[(x + WX * z) as usize];
            let wx = x as f32;
            let wz = z as f32;
            for y in 3..=h {
                let n1 = cave_a.fbm(wx * 0.038, y as f32 * 0.055, wz * 0.038, 2, 2.0, 0.5);
                let n2 = cave_b.fbm(
                    wx * 0.038 + 13.7,
                    y as f32 * 0.055 + 4.1,
                    wz * 0.038 + 7.3,
                    2,
                    2.0,
                    0.5,
                );
                if n1 * n1 + n2 * n2 < 0.0105 {
                    voxels[index(x, y, z)] = AIR;
                }
            }
        }
    }

    // ---- A few 3D-noise-flavored stone pockets / overhangs near mountains ----
    // (Sparse surface boulders made from a 3D noise threshold; mostly visual.)
    for z in 4..WZ - 4 {
        for x in 4..WX - 4 {
            let h = heights[(x + WX * z) as usize];
            if h < 22 {
                continue;
            }
            let n = detail.fbm(
                x as f32 * 0.11,
                h as f32 * 0.09,
                z as f32 * 0.11,
                2,
                2.0,
                0.5,
            );
            if n > 0.55 && voxels[index(x, h, z)] != AIR {
                let b = if h >= 29 { SNOW } else { STONE };
                for dx in -1..=1 {
                    for dz in -1..=1 {
                        for dy in 0..=1 {
                            let (xx, yy, zz) = (x + dx, h + dy, z + dz);
                            if in_bounds(xx, yy, zz) && voxels[index(xx, yy, zz)] == AIR {
                                voxels[index(xx, yy, zz)] = b;
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- Trees. ----
    for z in 3..WZ - 3 {
        for x in 3..WX - 3 {
            let r = hash_u64(x, z, seed.wrapping_add(0xABCD_EF01_2345_6789));
            let chance = (r & 0xFFFF) as f32 / 65536.0;
            let density = 0.0115f32;
            if chance >= density {
                continue;
            }
            let h = heights[(x + WX * z) as usize];
            if h <= SEA_LEVEL || h >= SNOW_LINE {
                continue;
            }
            if voxels[index(x, h, z)] != GRASS {
                continue;
            }
            // Skip the occasional tree on a steep spot (neighbor much lower).
            let mut steep = false;
            for (dx, dz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let nh = heights[((x + dx) + WX * (z + dz)) as usize];
                if nh + 2 < h {
                    steep = true;
                    break;
                }
            }
            if steep {
                continue;
            }

            let r2 = splitmix64(r);
            let trunk = 4 + (r2 % 3) as i32; // 4..6
            let top = h + trunk;
            if top + 3 >= WY {
                continue;
            }
            for i in 1..=trunk {
                let yy = h + i;
                let cur = voxels[index(x, yy, z)];
                if cur == AIR || cur == LEAVES {
                    voxels[index(x, yy, z)] = LOG;
                }
            }
            for dy in -2..=2 {
                let radius = if dy == -2 || dy == 2 { 1.7 } else { 2.7 };
                for dx in -2i32..=2 {
                    for dz in -2i32..=2 {
                        let d2 = (dx * dx + dz * dz) as f32;
                        if d2 > radius * radius {
                            continue;
                        }
                        // Trim the corners of the lower layer a little more.
                        if dy == -2 && dx != 0 && dz != 0 && dx.abs() + dz.abs() > 1 {
                            continue;
                        }
                        let (xx, yy, zz) = (x + dx, top + dy, z + dz);
                        if in_bounds(xx, yy, zz) && voxels[index(xx, yy, zz)] == AIR {
                            voxels[index(xx, yy, zz)] = LEAVES;
                        }
                    }
                }
            }
            // Crown.
            for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (xx, yy, zz) = (x + dx, top + 3, z + dz);
                if in_bounds(xx, yy, zz) && voxels[index(xx, yy, zz)] == AIR {
                    voxels[index(xx, yy, zz)] = LEAVES;
                }
            }
        }
    }

    // ---- Recompute final column tops (trees included). ----
    let mut columns = vec![0i32; (WX * WZ) as usize];
    for z in 0..WZ {
        for x in 0..WX {
            let mut top = 0;
            for y in (0..WY).rev() {
                if voxels[index(x, y, z)] != AIR {
                    top = y;
                    break;
                }
            }
            columns[(x + WX * z) as usize] = top;
        }
    }

    // ---- Air connectivity to the outdoors (for overhang-aware water) ----
    // Seed every non-solid boundary cell and flood through six-connected air.
    // This is the actual outdoor airspace, including covered cave mouths and
    // overhangs; sealed underground pockets stay unreachable.
    let mut outdoor_air = vec![false; voxels.len()];
    let mut air_queue = VecDeque::new();
    let seed_air =
        |x: i32, y: i32, z: i32, outdoor: &mut Vec<bool>, queue: &mut VecDeque<usize>| {
            if !is_solid(voxels[index(x, y, z)]) {
                let i = index(x, y, z);
                if !outdoor[i] {
                    outdoor[i] = true;
                    queue.push_back(i);
                }
            }
        };
    for z in 0..WZ {
        for x in 0..WX {
            seed_air(x, WY - 1, z, &mut outdoor_air, &mut air_queue);
        }
    }
    for y in 0..WY {
        for z in 0..WZ {
            seed_air(0, y, z, &mut outdoor_air, &mut air_queue);
            seed_air(WX - 1, y, z, &mut outdoor_air, &mut air_queue);
        }
        for x in 0..WX {
            seed_air(x, y, 0, &mut outdoor_air, &mut air_queue);
            seed_air(x, y, WZ - 1, &mut outdoor_air, &mut air_queue);
        }
    }
    while let Some(i) = air_queue.pop_front() {
        let x = (i % WX as usize) as i32;
        let y = ((i / WX as usize) % WY as usize) as i32;
        let z = (i / (WX * WY) as usize) as i32;
        for (dx, dy, dz) in [
            (1, 0, 0),
            (-1, 0, 0),
            (0, 1, 0),
            (0, -1, 0),
            (0, 0, 1),
            (0, 0, -1),
        ] {
            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
            if !in_bounds(nx, ny, nz) {
                continue;
            }
            let ni = index(nx, ny, nz);
            if !outdoor_air[ni] && !is_solid(voxels[ni]) {
                outdoor_air[ni] = true;
                air_queue.push_back(ni);
            }
        }
    }

    // ---- Voxel water volume ----
    // Outdoor air at sea level is the water source. Water then spreads only
    // sideways and downward through air; it never climbs back above sea level.
    // This floods connected caves and pockets instead of assuming a flat
    // per-column water slab.
    let mut water = vec![false; voxels.len()];
    let mut water_queue = VecDeque::new();
    for z in 0..WZ {
        for x in 0..WX {
            let i = index(x, SEA_LEVEL, z);
            if outdoor_air[i] && !is_solid(voxels[i]) {
                water[i] = true;
                water_queue.push_back(i);
            }
        }
    }
    while let Some(i) = water_queue.pop_front() {
        let x = (i % WX as usize) as i32;
        let y = ((i / WX as usize) % WY as usize) as i32;
        let z = (i / (WX * WY) as usize) as i32;
        for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
            if !in_bounds(nx, ny, nz) {
                continue;
            }
            let ni = index(nx, ny, nz);
            if !water[ni] && !is_solid(voxels[ni]) {
                water[ni] = true;
                water_queue.push_back(ni);
            }
        }
    }

    // Spawn above the center of the map.
    let sx = WX / 2;
    let sz = WZ * 3 / 4;
    let sy = columns[(sx + WX * sz) as usize] + 2;
    let spawn = [sx as f32 + 0.5, sy as f32 + 0.2, sz as f32 + 0.5];

    World {
        voxels,
        seed,
        spawn,
        columns,
        outdoor_air,
        water,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_a_varied_world() {
        let w = generate(0xC0FF_EE12_3456_789A);
        let solid = w.count_solid();
        let total = (WX * WY * WZ) as usize;
        assert!(solid > total / 5, "too little terrain: {solid}/{total}");
        assert!(solid < total * 9 / 10, "too much terrain: {solid}/{total}");
        assert!(w.voxels.iter().any(|&b| b == AIR));
        for required in [GRASS, DIRT, STONE, SAND, SNOW, LOG, LEAVES, BEDROCK] {
            assert!(
                w.voxels.iter().any(|&b| b == required),
                "block type {required} missing"
            );
        }
        // Trees have air beneath their leaves somewhere above the ground.
        let mut floating_leaves = 0;
        for z in 0..WZ {
            for x in 0..WX {
                for y in 1..WY - 1 {
                    if w.get(x, y, z) == LEAVES && w.get(x, y - 1, z) == AIR {
                        floating_leaves += 1;
                    }
                }
            }
        }
        assert!(floating_leaves > 50, "no leafy tree crowns found");
        // Caves should exist underground.
        let mut underground_air = 0;
        for z in 0..WZ {
            for x in 0..WX {
                let h = w.top_at(x, z);
                for y in 1..h.min(WY) {
                    if w.get(x, y, z) == AIR {
                        underground_air += 1;
                    }
                }
            }
        }
        assert!(underground_air > 200, "no caves carved: {underground_air}");
    }

    #[test]
    fn caves_reach_the_surface() {
        use std::collections::VecDeque;
        let w = generate(0xC0FF_EE12_3456_789A);
        let mut seen = vec![false; w.voxels.len()];
        let mut queue = VecDeque::new();
        for z in 0..WZ {
            for x in 0..WX {
                let y = WY - 1;
                let i = index(x, y, z);
                if w.voxels[i] == AIR {
                    seen[i] = true;
                    queue.push_back((x, y, z));
                }
            }
        }
        let mut sky_connected_below_y5 = 0usize;
        while let Some((x, y, z)) = queue.pop_front() {
            // Terrain is solid at y < 5 (heights clamp to >= 5) and trees never
            // reach this low, so any sky-connected air here must be a cave that
            // broke through to the surface.
            if y < 5 {
                sky_connected_below_y5 += 1;
            }
            for (dx, dy, dz) in [
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
                (0, 0, 1),
                (0, 0, -1),
            ] {
                let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                if !in_bounds(nx, ny, nz) {
                    continue;
                }
                let ni = index(nx, ny, nz);
                if !seen[ni] && w.voxels[ni] == AIR {
                    seen[ni] = true;
                    queue.push_back((nx, ny, nz));
                }
            }
        }
        assert!(
            sky_connected_below_y5 > 0,
            "no cave air is connected to the sky"
        );
    }

    #[test]
    fn spawn_is_in_air() {
        let w = generate(12345);
        let [x, y, z] = w.spawn;
        assert_eq!(w.get(x as i32, y as i32, z as i32), AIR);
    }

    #[test]
    fn deterministic() {
        let a = generate(99);
        let b = generate(99);
        assert_eq!(a.voxels, b.voxels);
        assert_eq!(a.spawn, b.spawn);
    }
}
