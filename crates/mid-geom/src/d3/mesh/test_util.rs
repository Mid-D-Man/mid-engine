// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/test_util.rs"
// ============================================================================
//! Test helpers shared by the mesh modules (compiled for tests only).

/// A small deterministic generator, so randomised tests reproduce from their seed.
pub(crate) struct Lcg(pub u64);

impl Lcg {
    pub fn next_u32(&mut self) -> u32 {
        // Knuth's MMIX constants; the high half is the better-mixed one.
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }

    /// Uniform integer in `[lo, hi]`.
    pub fn int(&mut self, lo: u32, hi: u32) -> u32 {
        lo + self.next_u32() % (hi - lo + 1)
    }
}

/// Length of a 3-vector.
pub(crate) fn len3(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Cross product.
pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Dot product.
pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a - b`.
pub(crate) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Scales to unit length.
pub(crate) fn unit3(a: [f32; 3]) -> [f32; 3] {
    let l = len3(a);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// A random orthonormal frame `(u, v, n)` for placing flat polygons in 3D.
pub(crate) fn random_frame(rng: &mut Lcg) -> ([f32; 3], [f32; 3], [f32; 3]) {
    loop {
        let a = [
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ];
        let b = [
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        ];
        let n = cross3(a, b);
        if len3(n) < 0.2 {
            continue;
        }
        let n = unit3(n);
        let u = unit3(sub3(
            a,
            [n[0] * dot3(a, n), n[1] * dot3(a, n), n[2] * dot3(a, n)],
        ));
        let v = cross3(n, u);
        return (u, v, n);
    }
}

/// Area of the triangle `a b c` in 3D.
pub(crate) fn tri_area(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    0.5 * len3(cross3(sub3(b, a), sub3(c, a)))
}
