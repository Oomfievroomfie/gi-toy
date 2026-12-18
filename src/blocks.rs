//! Block types and the procedural block texture array.
//!
//! Face order used throughout the renderer: +X, -X, +Y, -Y, +Z, -Z.

pub const AIR: u8 = 0;
pub const GRASS: u8 = 1;
pub const DIRT: u8 = 2;
pub const STONE: u8 = 3;
pub const SAND: u8 = 4;
pub const SNOW: u8 = 5;
pub const LOG: u8 = 6;
pub const LEAVES: u8 = 7;
pub const BEDROCK: u8 = 8;
pub const VERMILION: u8 = 9;
pub const OCHRE: u8 = 10;
pub const AZURE: u8 = 11;
pub const CREAM: u8 = 12;
pub const TERRACOTTA: u8 = 13;

pub const FACE_PX: usize = 0;
pub const FACE_NX: usize = 1;
pub const FACE_PY: usize = 2;
pub const FACE_NY: usize = 3;
pub const FACE_PZ: usize = 4;
pub const FACE_NZ: usize = 5;

/// Atlas layers.
pub const L_GRASS_TOP: u32 = 0;
pub const L_GRASS_SIDE: u32 = 1;
pub const L_DIRT: u32 = 2;
pub const L_STONE: u32 = 3;
pub const L_SAND: u32 = 4;
pub const L_SNOW: u32 = 5;
pub const L_LOG_SIDE: u32 = 6;
pub const L_LOG_TOP: u32 = 7;
pub const L_LEAVES: u32 = 8;
pub const L_BEDROCK: u32 = 9;
pub const L_VERMILION: u32 = 11;
pub const L_OCHRE: u32 = 12;
pub const L_AZURE: u32 = 13;
pub const L_CREAM: u32 = 14;
pub const L_TERRACOTTA: u32 = 15;
pub const LAYER_COUNT: u32 = 16;
/// Synthetic vertex-layer id for the reflective water surface. It is not a
/// texture-atlas layer; world.frag branches on it before sampling the atlas.
pub const WATER_LAYER: u32 = 10;
pub const TEX_SIZE: usize = 16;

#[inline]
pub fn is_solid(block: u8) -> bool {
    block != AIR
}

/// Texture array layer for a block face.
pub fn block_layer(block: u8, face: usize) -> Option<u32> {
    let layer = match block {
        GRASS => match face {
            FACE_PY => L_GRASS_TOP,
            FACE_NY => L_DIRT,
            _ => L_GRASS_SIDE,
        },
        DIRT => L_DIRT,
        STONE => L_STONE,
        SAND => L_SAND,
        SNOW => L_SNOW,
        LOG => match face {
            FACE_PY | FACE_NY => L_LOG_TOP,
            _ => L_LOG_SIDE,
        },
        LEAVES => L_LEAVES,
        BEDROCK => L_BEDROCK,
        VERMILION => L_VERMILION,
        OCHRE => L_OCHRE,
        AZURE => L_AZURE,
        CREAM => L_CREAM,
        TERRACOTTA => L_TERRACOTTA,
        _ => return None,
    };
    Some(layer)
}

#[inline]
fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32)
        .wrapping_mul(0x8DA6_B343)
        .wrapping_add((y as u32).wrapping_mul(0xD816_3841))
        .wrapping_add(seed.wrapping_mul(0xCB1A_B31F));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h & 0xFF_FFFF) as f32 / 16_777_216.0
}

#[inline]
fn smooth_noise(x: i32, y: i32, seed: u32, scale: i32) -> f32 {
    let gx = x / scale;
    let gy = y / scale;
    let fx = (x % scale) as f32 / scale as f32;
    let fy = (y % scale) as f32 / scale as f32;
    let a = hash2(gx, gy, seed);
    let b = hash2(gx + 1, gy, seed);
    let c = hash2(gx, gy + 1, seed);
    let d = hash2(gx + 1, gy + 1, seed);
    let u = fx * fx * (3.0 - 2.0 * fx);
    let v = fy * fy * (3.0 - 2.0 * fy);
    let top = a + (b - a) * u;
    let bot = c + (d - c) * u;
    top + (bot - top) * v
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Procedural linear-albedo texture for one atlas layer pixel (0..255).
fn pixel(layer: u32, x: usize, y: usize) -> [u8; 4] {
    let xi = x as i32;
    let yi = y as i32;
    let r = hash2(xi, yi, 11 + layer);
    let r2 = hash2(xi, yi, 101 + layer);
    let coarse = smooth_noise(xi, yi, 301 + layer, 4);
    let fine = smooth_noise(xi, yi, 411 + layer, 2);

    let c: [f32; 3] = match layer {
        L_GRASS_TOP => {
            let base = [0.20, 0.43, 0.10];
            let light = [0.28, 0.52, 0.14];
            mix3(base, light, coarse * 0.8 + r * 0.2)
        }
        L_GRASS_SIDE => {
            let dirt = mix3(
                [0.28, 0.19, 0.10],
                [0.38, 0.26, 0.14],
                coarse * 0.7 + r * 0.3,
            );
            let fringe = 3 + (hash2(xi, 0, 77) * 2.0) as i32;
            if yi < fringe {
                let g = mix3([0.17, 0.36, 0.08], [0.29, 0.50, 0.14], fine);
                if yi == fringe - 1 {
                    scale3(g, 0.82)
                } else {
                    g
                }
            } else if yi == fringe && r > 0.55 {
                scale3(dirt, 0.75)
            } else {
                dirt
            }
        }
        L_DIRT => mix3(
            [0.26, 0.17, 0.09],
            [0.39, 0.26, 0.14],
            coarse * 0.65 + r * 0.35,
        ),
        L_STONE => {
            let mut c = mix3(
                [0.32, 0.32, 0.34],
                [0.48, 0.48, 0.50],
                coarse * 0.65 + r * 0.35,
            );
            // Occasional darker cracks.
            let crack = smooth_noise(xi * 3 + yi, yi * 2 + xi, 55 + layer, 7);
            if crack > 0.68 {
                c = scale3(c, 0.78);
            }
            c
        }
        L_SAND => scale3(
            mix3(
                [0.56, 0.48, 0.29],
                [0.70, 0.62, 0.40],
                coarse * 0.5 + r * 0.5,
            ),
            0.8,
        ),
        L_SNOW => mix3(
            [0.78, 0.83, 0.90],
            [0.92, 0.94, 0.97],
            coarse * 0.6 + r * 0.4,
        ),
        L_LOG_SIDE => {
            let stripe = hash2(xi / 2, 0, 88);
            let base = mix3([0.18, 0.11, 0.055], [0.34, 0.22, 0.11], stripe);
            if (xi + (coarse * 3.0) as i32) % 5 == 0 {
                scale3(base, 0.72)
            } else {
                scale3(base, 0.88 + fine * 0.2)
            }
        }
        L_LOG_TOP => {
            let dx = x as f32 - 7.5;
            let dy = y as f32 - 7.5;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist > 6.6 {
                mix3([0.20, 0.13, 0.06], [0.32, 0.21, 0.10], r)
            } else {
                let ring = ((dist * 1.9 + fine * 0.7) as i32) & 1;
                let a = [0.50, 0.37, 0.20];
                let b = [0.36, 0.25, 0.12];
                scale3(if ring == 0 { a } else { b }, 0.92 + r * 0.12)
            }
        }
        L_LEAVES => {
            let mut c = mix3(
                [0.07, 0.23, 0.055],
                [0.19, 0.42, 0.10],
                coarse * 0.55 + r * 0.45,
            );
            if r2 < 0.14 {
                c = scale3(c, 0.55);
            } else if r2 > 0.92 {
                c = scale3(c, 1.22);
            }
            c
        }
        L_BEDROCK => {
            let v = 0.05 + coarse * 0.10 + (r > 0.8) as i32 as f32 * 0.10;
            [v, v, v * 1.05]
        }
        L_VERMILION => {
            let weave = 0.88 + 0.12 * (((x / 2 + y / 2) & 1) as f32);
            scale3(
                mix3(
                    [0.55, 0.065, 0.035],
                    [0.80, 0.17, 0.075],
                    coarse * 0.7 + r * 0.3,
                ),
                weave,
            )
        }
        L_OCHRE => {
            let weave = 0.90 + 0.10 * (((x / 2 + y / 2) & 1) as f32);
            scale3(
                mix3(
                    [0.70, 0.43, 0.045],
                    [0.92, 0.66, 0.12],
                    coarse * 0.65 + r * 0.35,
                ),
                weave,
            )
        }
        L_AZURE => {
            let weave = 0.90 + 0.10 * (((x / 2 + y / 2) & 1) as f32);
            scale3(
                mix3(
                    [0.045, 0.23, 0.46],
                    [0.12, 0.43, 0.70],
                    coarse * 0.65 + r * 0.35,
                ),
                weave,
            )
        }
        L_CREAM => {
            let weave = 0.93 + 0.07 * (((x / 2 + y / 2) & 1) as f32);
            scale3(
                mix3(
                    [0.68, 0.62, 0.48],
                    [0.88, 0.83, 0.68],
                    coarse * 0.6 + r * 0.4,
                ),
                weave,
            )
        }
        L_TERRACOTTA => {
            let row = if (y / 4) & 1 == 0 { 0.94 } else { 1.05 };
            scale3(
                mix3(
                    [0.47, 0.17, 0.06],
                    [0.73, 0.33, 0.125],
                    coarse * 0.6 + r * 0.4,
                ),
                row * (0.93 + fine * 0.12),
            )
        }
        _ => [1.0, 0.0, 1.0],
    };

    // Subtle per-texel dither so even flat layers are not perfectly flat.
    let dither = 0.94 + r2 * 0.12;
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    [
        to_u8(c[0] * dither),
        to_u8(c[1] * dither),
        to_u8(c[2] * dither),
        255,
    ]
}

/// Builds the tightly packed linear RGBA8 texture array
/// `layer_count * 16 * 16 * 4` bytes, layer-major, then rows top-to-bottom.
pub fn generate_atlas() -> Vec<u8> {
    let mut data = vec![0u8; LAYER_COUNT as usize * TEX_SIZE * TEX_SIZE * 4];
    for layer in 0..LAYER_COUNT {
        for y in 0..TEX_SIZE {
            for x in 0..TEX_SIZE {
                let p = pixel(layer, x, y);
                let off = ((layer as usize * TEX_SIZE + y) * TEX_SIZE + x) * 4;
                data[off..off + 4].copy_from_slice(&p);
            }
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_mapping_is_sane() {
        assert_eq!(block_layer(GRASS, FACE_PY), Some(L_GRASS_TOP));
        assert_eq!(block_layer(GRASS, FACE_PX), Some(L_GRASS_SIDE));
        assert_eq!(block_layer(GRASS, FACE_NY), Some(L_DIRT));
        assert_eq!(block_layer(LOG, FACE_PY), Some(L_LOG_TOP));
        assert_eq!(block_layer(VERMILION, FACE_PX), Some(L_VERMILION));
        assert_eq!(block_layer(TERRACOTTA, FACE_PY), Some(L_TERRACOTTA));
        assert_eq!(block_layer(AIR, FACE_PY), None);
    }

    #[test]
    fn atlas_is_opaque_and_sized() {
        let atlas = generate_atlas();
        assert_eq!(atlas.len(), LAYER_COUNT as usize * TEX_SIZE * TEX_SIZE * 4);
        assert!(atlas.chunks_exact(4).all(|p| p[3] == 255));
    }
}
