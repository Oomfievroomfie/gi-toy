//! A compact, dependency-free 3D Perlin noise implementation.

#[derive(Clone)]
pub struct Perlin {
    perm: [u8; 512],
}

impl Perlin {
    pub fn new(seed: u64) -> Self {
        let mut p = [0u8; 256];
        for (i, slot) in p.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
        for i in (1..256).rev() {
            state = splitmix64(state);
            let j = (state % (i as u64 + 1)) as usize;
            p.swap(i, j);
        }
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Self { perm }
    }

    #[inline]
    fn fade(t: f32) -> f32 {
        t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    }

    #[inline]
    fn lerp(a: f32, b: f32, t: f32) -> f32 {
        a + t * (b - a)
    }

    #[inline]
    fn grad(hash: u8, x: f32, y: f32, z: f32) -> f32 {
        // Perlin's improved-noise gradient set (12 cube edges + 4 repeats).
        let h = hash & 15;
        let u = if h < 8 { x } else { y };
        let v = if h < 4 {
            y
        } else if h == 12 || h == 14 {
            x
        } else {
            z
        };
        (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
    }

    /// 3D gradient noise, roughly in [-1, 1].
    pub fn noise(&self, x: f32, y: f32, z: f32) -> f32 {
        let xf = x.floor();
        let yf = y.floor();
        let zf = z.floor();
        let xi = xf as i32;
        let yi = yf as i32;
        let zi = zf as i32;
        let xf = x - xf;
        let yf = y - yf;
        let zf = z - zf;

        let x0 = (xi & 255) as usize;
        let y0 = (yi & 255) as usize;
        let z0 = (zi & 255) as usize;
        let x1 = (x0 + 1) & 255;
        let z1 = (z0 + 1) & 255;

        let u = Self::fade(xf);
        let v = Self::fade(yf);
        let w = Self::fade(zf);

        let p = &self.perm;
        let a = p[p[x0] as usize + y0] as usize;
        let aa = p[a + z0] as usize;
        let ab = p[a + z1] as usize;
        let b = p[p[x1] as usize + y0] as usize;
        let ba = p[b + z0] as usize;
        let bb = p[b + z1] as usize;

        let x00 = Self::lerp(
            Self::grad(p[aa] as u8, xf, yf, zf),
            Self::grad(p[ba] as u8, xf - 1.0, yf, zf),
            u,
        );
        let x10 = Self::lerp(
            Self::grad(p[ab] as u8, xf, yf - 1.0, zf),
            Self::grad(p[bb] as u8, xf - 1.0, yf - 1.0, zf),
            u,
        );
        let x01 = Self::lerp(
            Self::grad(p[aa + 1] as u8, xf, yf, zf - 1.0),
            Self::grad(p[ba + 1] as u8, xf - 1.0, yf, zf - 1.0),
            u,
        );
        let x11 = Self::lerp(
            Self::grad(p[ab + 1] as u8, xf, yf - 1.0, zf - 1.0),
            Self::grad(p[bb + 1] as u8, xf - 1.0, yf - 1.0, zf - 1.0),
            u,
        );
        let y0v = Self::lerp(x00, x10, v);
        let y1v = Self::lerp(x01, x11, v);
        Self::lerp(y0v, y1v, w)
    }

    /// Fractal Brownian motion in 3D. The result is normalized by total
    /// amplitude, keeping it roughly in [-1, 1].
    pub fn fbm(&self, x: f32, y: f32, z: f32, octaves: u32, lacunarity: f32, gain: f32) -> f32 {
        let mut amplitude = 1.0;
        let mut frequency = 1.0;
        let mut sum = 0.0;
        let mut norm = 0.0;
        for _ in 0..octaves {
            sum += amplitude * self.noise(x * frequency, y * frequency, z * frequency);
            norm += amplitude;
            amplitude *= gain;
            frequency *= lacunarity;
        }
        if norm > 0.0 {
            sum / norm
        } else {
            0.0
        }
    }
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        let p = Perlin::new(42);
        let q = Perlin::new(42);
        let mut max_abs: f32 = 0.0;
        for i in 0..2000 {
            let x = i as f32 * 0.137 - 4.0;
            let y = i as f32 * 0.071 + 1.7;
            let z = i as f32 * 0.193 - 2.3;
            let a = p.noise(x, y, z);
            let b = q.noise(x, y, z);
            assert_eq!(a, b);
            assert!(a.is_finite());
            assert!(a.abs() <= 1.5, "noise out of range: {a}");
            max_abs = max_abs.max(a.abs());
        }
        assert!(max_abs > 0.2, "noise is suspiciously flat");
    }

    #[test]
    fn integer_lattice_is_zero() {
        let p = Perlin::new(7);
        for i in -3..4 {
            for j in -3..4 {
                for k in -3..4 {
                    assert!(p.noise(i as f32, j as f32, k as f32).abs() < 1e-5);
                }
            }
        }
    }
}
