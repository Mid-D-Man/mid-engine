// crates/mid-math/src/f32/eigen.rs
//! Symmetric 2×2 (closed-form) and 3×3 (cyclic Jacobi) eigendecomposition (`f32`).

use crate::{Mat2, Mat3, Vec2, Vec3};

/// Closed-form eigendecomposition of a symmetric 2×2 matrix (`f32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetricEigen2 {
    pub eigenvalues: Vec2,
    pub eigenvectors: Mat2,
}

impl SymmetricEigen2 {
    /// Decomposes the symmetric part of `m` using the closed-form 2×2 formula.
    pub fn new(m: Mat2) -> Self {
        let a = m.x_axis.x;
        let d = m.y_axis.y;
        let b = 0.5 * (m.x_axis.y + m.y_axis.x);
        let half_diff = 0.5 * (a - d);
        let half_sum = 0.5 * (a + d);
        let disc = (half_diff * half_diff + b * b).sqrt();
        let l1 = half_sum + disc;
        let l2 = half_sum - disc;
        let (c, s) = if b.abs() > 1e-12 {
            let theta = 0.5 * (2.0 * b).atan2(a - d);
            (theta.cos(), theta.sin())
        } else if a >= d {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        let e0 = Vec2::new(c, s);
        let e1 = Vec2::new(-s, c);
        Self {
            eigenvalues: Vec2::new(l1, l2),
            eigenvectors: Mat2::from_cols(e0, e1),
        }
    }
}

/// Cyclic Jacobi eigendecomposition of a symmetric 3×3 matrix (`f32`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetricEigen3 {
    pub eigenvalues: Vec3,
    pub eigenvectors: Mat3,
}

impl SymmetricEigen3 {
    /// Decomposes the symmetric part of `m` via cyclic Jacobi rotations.
    pub fn new(m: Mat3) -> Self {
        let mut a = [
            [m.cols[0][0], 0.5 * (m.cols[0][1] + m.cols[1][0]), 0.5 * (m.cols[0][2] + m.cols[2][0])],
            [0.5 * (m.cols[0][1] + m.cols[1][0]), m.cols[1][1], 0.5 * (m.cols[1][2] + m.cols[2][1])],
            [0.5 * (m.cols[0][2] + m.cols[2][0]), 0.5 * (m.cols[1][2] + m.cols[2][1]), m.cols[2][2]],
        ];
        // Column-major eigenvector matrix v[col][row]
        let mut v = [
            [1.0f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        const MAX_SWEEPS: usize = 32;
        for _ in 0..MAX_SWEEPS {
            let mut p = 0;
            let mut q = 1;
            let mut max_val = a[0][1].abs();
            if a[0][2].abs() > max_val {
                max_val = a[0][2].abs();
                p = 0;
                q = 2;
            }
            if a[1][2].abs() > max_val {
                max_val = a[1][2].abs();
                p = 1;
                q = 2;
            }
            if max_val <= 1e-7 {
                break;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let apq = a[p][q];
            let phi = 0.5 * (2.0 * apq).atan2(aqq - app);
            let (s, c) = phi.sin_cos();

            for i in 0..3 {
                if i != p && i != q {
                    let aip = a[i][p];
                    let aiq = a[i][q];
                    let nip = c * aip - s * aiq;
                    let niq = s * aip + c * aiq;
                    a[i][p] = nip;
                    a[p][i] = nip;
                    a[i][q] = niq;
                    a[q][i] = niq;
                }
            }
            a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
            a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            for r in 0..3 {
                let vrp = v[p][r];
                let vrq = v[q][r];
                v[p][r] = c * vrp - s * vrq;
                v[q][r] = s * vrp + c * vrq;
            }
        }
        // Sort eigenvalues ascending (λ₀ <= λ₁ <= λ₂) for canonical principal-axis ordering.
        let mut vals = [a[0][0], a[1][1], a[2][2]];
        for i in 0..3 {
            let mut min_idx = i;
            for j in (i + 1)..3 {
                if vals[j] < vals[min_idx] {
                    min_idx = j;
                }
            }
            if min_idx != i {
                vals.swap(i, min_idx);
                v.swap(i, min_idx);
            }
        }
        Self {
            eigenvalues: Vec3::new(vals[0], vals[1], vals[2]),
            eigenvectors: Mat3::from_cols_array_2d(&v),
        }
    }
}

impl Mat2 {
    /// Eigendecomposition of the symmetric part of this 2×2 matrix.
    #[inline]
    pub fn symmetric_eigen(self) -> SymmetricEigen2 {
        SymmetricEigen2::new(self)
    }

    /// Eigenvalues of the symmetric part of this 2×2 matrix.
    #[inline]
    pub fn symmetric_eigenvalues(self) -> Vec2 {
        SymmetricEigen2::new(self).eigenvalues
    }
}

impl Mat3 {
    /// Eigendecomposition of the symmetric part of this 3×3 matrix.
    #[inline]
    pub fn symmetric_eigen(self) -> SymmetricEigen3 {
        SymmetricEigen3::new(self)
    }

    /// Eigenvalues of the symmetric part of this 3×3 matrix.
    #[inline]
    pub fn symmetric_eigenvalues(self) -> Vec3 {
        SymmetricEigen3::new(self).eigenvalues
    }
}
