// crates/mid-math/src/f64/deigen.rs
//! Symmetric 2×2 (closed-form) and 3×3 (cyclic Jacobi) eigendecomposition (`f64`).

use crate::{DMat2, DMat3, DVec2, DVec3};

/// Closed-form eigendecomposition of a symmetric 2×2 matrix (`f64`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DSymmetricEigen2 {
    pub eigenvalues: DVec2,
    pub eigenvectors: DMat2,
}

impl DSymmetricEigen2 {
    pub fn new(m: DMat2) -> Self {
        let a = m.x_axis.x;
        let d = m.y_axis.y;
        let b = 0.5 * (m.x_axis.y + m.y_axis.x);
        let half_diff = 0.5 * (a - d);
        let half_sum = 0.5 * (a + d);
        let disc = (half_diff * half_diff + b * b).sqrt();
        let l1 = half_sum + disc;
        let l2 = half_sum - disc;
        let (c, s) = if b.abs() > 1e-15 {
            let theta = 0.5 * (2.0 * b).atan2(a - d);
            (theta.cos(), theta.sin())
        } else if a >= d {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        Self {
            eigenvalues: DVec2::new(l1, l2),
            eigenvectors: DMat2::from_cols(DVec2::new(c, s), DVec2::new(-s, c)),
        }
    }
}

/// Cyclic Jacobi eigendecomposition of a symmetric 3×3 matrix (`f64`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DSymmetricEigen3 {
    pub eigenvalues: DVec3,
    pub eigenvectors: DMat3,
}

impl DSymmetricEigen3 {
    pub fn new(m: DMat3) -> Self {
        let mut a = [
            [m.cols[0][0], 0.5 * (m.cols[0][1] + m.cols[1][0]), 0.5 * (m.cols[0][2] + m.cols[2][0])],
            [0.5 * (m.cols[0][1] + m.cols[1][0]), m.cols[1][1], 0.5 * (m.cols[1][2] + m.cols[2][1])],
            [0.5 * (m.cols[0][2] + m.cols[2][0]), 0.5 * (m.cols[1][2] + m.cols[2][1]), m.cols[2][2]],
        ];
        let mut v = [
            [1.0f64, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        const MAX_SWEEPS: usize = 50;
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
            if max_val <= 1e-14 {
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
            eigenvalues: DVec3::new(vals[0], vals[1], vals[2]),
            eigenvectors: DMat3::from_cols(v[0], v[1], v[2]),
        }
    }
}

impl DMat2 {
    /// Eigendecomposition of the symmetric part of this 2×2 matrix.
    #[inline]
    pub fn symmetric_eigen(self) -> DSymmetricEigen2 {
        DSymmetricEigen2::new(self)
    }

    /// Eigenvalues of the symmetric part of this 2×2 matrix.
    #[inline]
    pub fn symmetric_eigenvalues(self) -> DVec2 {
        DSymmetricEigen2::new(self).eigenvalues
    }
}

impl DMat3 {
    /// Eigendecomposition of the symmetric part of this 3×3 matrix.
    #[inline]
    pub fn symmetric_eigen(self) -> DSymmetricEigen3 {
        DSymmetricEigen3::new(self)
    }

    /// Eigenvalues of the symmetric part of this 3×3 matrix.
    #[inline]
    pub fn symmetric_eigenvalues(self) -> DVec3 {
        DSymmetricEigen3::new(self).eigenvalues
    }
}
