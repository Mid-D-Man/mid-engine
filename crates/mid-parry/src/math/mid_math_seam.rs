// Modified by Mid Engine (Apache-2.0): added Pose3/Rot2 parity methods and tests for mid-math Math Step 2.
// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-parry.md, section "crates/mid-parry/src/math/mid_math_seam.rs"
// ============================================================================
//! `mid-math` compatibility seam replacing `glamx`'s `Rot2`, `Pose2`, `Pose3`,
//! and `SymmetricEigen{2,3}` types during the incremental `glamx` -> `mid-math`
//! refactor.
//!
//! Staged in Step 1 (not yet declared in `src/math/mod.rs` until
//! `crates/mid-parry` joins the root workspace in Step 2 so `mid-math`'s
//! workspace-inherited lints resolve cleanly).

use core::ops::Mul;
use mid_math::{DMat2, DMat3, DQuat, DVec2, DVec3, Mat2, Mat3, Quat, Vec2, Vec3};

// ── 2D Rotations ─────────────────────────────────────────────────────────────

/// Unit-complex 2D rotation (`cos`, `sin`), mirroring `glamx::Rot2`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct Rot2 {
    pub cos: f32,
    pub sin: f32,
}

impl Rot2 {
    pub const IDENTITY: Self = Self { cos: 1.0, sin: 0.0 };

    #[inline]
    pub fn from_angle(angle: f32) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self { cos, sin }
    }

    #[inline]
    pub fn angle(self) -> f32 {
        self.sin.atan2(self.cos)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        Self { cos: self.cos, sin: -self.sin }
    }

    #[inline]
    pub fn mul_vec2(self, v: Vec2) -> Vec2 {
        Vec2::new(self.cos * v.x - self.sin * v.y, self.sin * v.x + self.cos * v.y)
    }

    #[inline]
    pub fn mul_rot(self, rhs: Self) -> Self {
        Self {
            cos: self.cos * rhs.cos - self.sin * rhs.sin,
            sin: self.sin * rhs.cos + self.cos * rhs.sin,
        }
    }

    #[inline]
    pub fn to_mat2(self) -> Mat2 {
        Mat2::from_cols(Vec2::new(self.cos, self.sin), Vec2::new(-self.sin, self.cos))
    }

    /// Build a 2D rotation from the first column of a 2×2 rotation matrix.
    #[inline]
    pub fn from_matrix_unchecked(m: Mat2) -> Self {
        Self { cos: m.x_axis.x, sin: m.x_axis.y }.normalize()
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let len = (self.cos * self.cos + self.sin * self.sin).sqrt();
        if len > 0.0 {
            Self { cos: self.cos / len, sin: self.sin / len }
        } else {
            Self::IDENTITY
        }
    }
}

impl Default for Rot2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Double-precision unit-complex 2D rotation, mirroring `glamx::DRot2`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct DRot2 {
    pub cos: f64,
    pub sin: f64,
}

impl DRot2 {
    pub const IDENTITY: Self = Self { cos: 1.0, sin: 0.0 };

    #[inline]
    pub fn from_angle(angle: f64) -> Self {
        let (sin, cos) = angle.sin_cos();
        Self { cos, sin }
    }

    #[inline]
    pub fn angle(self) -> f64 {
        self.sin.atan2(self.cos)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        Self { cos: self.cos, sin: -self.sin }
    }

    #[inline]
    pub fn mul_vec2(self, v: DVec2) -> DVec2 {
        DVec2::new(self.cos * v.x - self.sin * v.y, self.sin * v.x + self.cos * v.y)
    }

    #[inline]
    pub fn mul_rot(self, rhs: Self) -> Self {
        Self {
            cos: self.cos * rhs.cos - self.sin * rhs.sin,
            sin: self.sin * rhs.cos + self.cos * rhs.sin,
        }
    }

    #[inline]
    pub fn to_mat2(self) -> DMat2 {
        DMat2::from_cols(DVec2::new(self.cos, self.sin), DVec2::new(-self.sin, self.cos))
    }

    #[inline]
    pub fn normalize(self) -> Self {
        let len = (self.cos * self.cos + self.sin * self.sin).sqrt();
        if len > 0.0 {
            Self { cos: self.cos / len, sin: self.sin / len }
        } else {
            Self::IDENTITY
        }
    }
}

impl Default for DRot2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

// ── Rigid Isometries (Pose2 / Pose3) ─────────────────────────────────────────

/// 2D rigid isometry (`translation` + `rotation`), mirroring `glamx::Pose2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose2 {
    pub translation: Vec2,
    pub rotation: Rot2,
}

impl Pose2 {
    pub const IDENTITY: Self = Self {
        translation: Vec2::ZERO,
        rotation: Rot2::IDENTITY,
    };

    #[inline]
    pub fn from_parts(translation: Vec2, rotation: Rot2) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub fn from_translation(translation: Vec2) -> Self {
        Self { translation, rotation: Rot2::IDENTITY }
    }

    #[inline]
    pub fn transform_point(self, p: Vec2) -> Vec2 {
        self.rotation.mul_vec2(p) + self.translation
    }

    #[inline]
    pub fn transform_vector(self, v: Vec2) -> Vec2 {
        self.rotation.mul_vec2(v)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let inv_r = self.rotation.inverse();
        Self {
            translation: inv_r.mul_vec2(-self.translation),
            rotation: inv_r,
        }
    }

    #[inline]
    pub fn inverse_transform_point(self, p: Vec2) -> Vec2 {
        self.rotation.inverse().mul_vec2(p - self.translation)
    }

    #[inline]
    pub fn mul_pose(self, rhs: Self) -> Self {
        Self {
            translation: self.transform_point(rhs.translation),
            rotation: self.rotation.mul_rot(rhs.rotation),
        }
    }
}

impl Default for Pose2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Double-precision 2D rigid isometry, mirroring `glamx::DPose2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DPose2 {
    pub translation: DVec2,
    pub rotation: DRot2,
}

impl DPose2 {
    pub const IDENTITY: Self = Self {
        translation: DVec2::ZERO,
        rotation: DRot2::IDENTITY,
    };

    #[inline]
    pub fn from_parts(translation: DVec2, rotation: DRot2) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub fn transform_point(self, p: DVec2) -> DVec2 {
        self.rotation.mul_vec2(p) + self.translation
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let inv_r = self.rotation.inverse();
        Self {
            translation: inv_r.mul_vec2(-self.translation),
            rotation: inv_r,
        }
    }

    #[inline]
    pub fn mul_pose(self, rhs: Self) -> Self {
        Self {
            translation: self.transform_point(rhs.translation),
            rotation: self.rotation.mul_rot(rhs.rotation),
        }
    }
}

impl Default for DPose2 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// 3D rigid isometry (`translation` + `Quat`), mirroring `glamx::Pose3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pose3 {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Pose3 {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    #[inline]
    pub fn from_parts(translation: Vec3, rotation: Quat) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub fn new(translation: Vec3, scaled_axis: Vec3) -> Self {
        Self { translation, rotation: Quat::from_scaled_axis(scaled_axis) }
    }

    #[inline]
    pub fn rotation(&self) -> Quat {
        self.rotation
    }

    #[inline]
    pub fn translation(&self) -> Vec3 {
        self.translation
    }

    #[inline]
    pub fn from_translation(translation: Vec3) -> Self {
        Self { translation, rotation: Quat::IDENTITY }
    }

    #[inline]
    pub fn transform_point(self, p: Vec3) -> Vec3 {
        self.rotation.rotate(p) + self.translation
    }

    #[inline]
    pub fn transform_vector(self, v: Vec3) -> Vec3 {
        self.rotation.rotate(v)
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let inv_r = self.rotation.conjugate();
        Self {
            translation: inv_r.rotate(-self.translation),
            rotation: inv_r,
        }
    }

    #[inline]
    pub fn inverse_transform_point(self, p: Vec3) -> Vec3 {
        self.rotation.conjugate().rotate(p - self.translation)
    }

    #[inline]
    pub fn mul_pose(self, rhs: Self) -> Self {
        Self {
            translation: self.transform_point(rhs.translation),
            rotation: self.rotation.mul_quat(rhs.rotation),
        }
    }
}

impl Default for Pose3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Vec3> for Pose3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, p: Vec3) -> Vec3 {
        self.transform_point(p)
    }
}

impl Mul<Vec3> for &Pose3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, p: Vec3) -> Vec3 {
        self.transform_point(p)
    }
}

impl Mul<Pose3> for Pose3 {
    type Output = Pose3;
    #[inline]
    fn mul(self, rhs: Pose3) -> Pose3 {
        self.mul_pose(rhs)
    }
}

/// Double-precision 3D rigid isometry, mirroring `glamx::DPose3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DPose3 {
    pub translation: DVec3,
    pub rotation: DQuat,
}

impl DPose3 {
    pub const IDENTITY: Self = Self {
        translation: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    #[inline]
    pub fn from_parts(translation: DVec3, rotation: DQuat) -> Self {
        Self { translation, rotation }
    }

    #[inline]
    pub fn transform_point(self, p: DVec3) -> DVec3 {
        self.rotation.rotate(p) + self.translation
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let inv_r = self.rotation.conjugate();
        Self {
            translation: inv_r.rotate(-self.translation),
            rotation: inv_r,
        }
    }

    #[inline]
    pub fn mul_pose(self, rhs: Self) -> Self {
        Self {
            translation: self.transform_point(rhs.translation),
            rotation: self.rotation.mul_quat(rhs.rotation),
        }
    }
}

impl Default for DPose3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

// ── Symmetric Eigendecomposition (2x2 closed-form, 3x3 Jacobi) ───────────────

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
            // Find largest off-diagonal entry (p < q)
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
        Self {
            eigenvalues: Vec3::new(a[0][0], a[1][1], a[2][2]),
            eigenvectors: Mat3::from_cols_array_2d(&v),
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
        Self {
            eigenvalues: DVec3::new(a[0][0], a[1][1], a[2][2]),
            eigenvectors: DMat3::from_cols(v[0], v[1], v[2]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose2_round_trip() {
        let p = Pose2::from_parts(Vec2::new(3.0, -4.0), Rot2::from_angle(0.75));
        let pt = Vec2::new(1.5, 2.5);
        let back = p.inverse_transform_point(p.transform_point(pt));
        assert!((back.x - pt.x).abs() < 1e-5);
        assert!((back.y - pt.y).abs() < 1e-5);
    }

    #[test]
    fn pose3_round_trip() {
        let q = Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), 1.1).normalize();
        let p = Pose3::from_parts(Vec3::new(2.0, 5.0, -3.0), q);
        let pt = Vec3::new(-1.0, 4.0, 2.0);
        let back = p.inverse_transform_point(p.transform_point(pt));
        assert!((back.x - pt.x).abs() < 1e-4);
        assert!((back.y - pt.y).abs() < 1e-4);
        assert!((back.z - pt.z).abs() < 1e-4);
    }

    #[test]
    fn symmetric_eigen2_reconstructs() {
        let m = Mat2::from_cols(Vec2::new(3.0, 1.0), Vec2::new(1.0, 2.0));
        let eig = SymmetricEigen2::new(m);
        let q = eig.eigenvectors;
        let d = Mat2::from_diagonal(eig.eigenvalues);
        let recon = q * d * q.transpose();
        assert!((recon.x_axis.x - m.x_axis.x).abs() < 1e-4);
        assert!((recon.x_axis.y - m.x_axis.y).abs() < 1e-4);
        assert!((recon.y_axis.y - m.y_axis.y).abs() < 1e-4);
    }

    #[test]
    fn symmetric_eigen3_reconstructs() {
        let m = Mat3::from_cols_array_2d(&[
            [4.0, 1.0, -2.0],
            [1.0, 3.0, 0.5],
            [-2.0, 0.5, 5.0],
        ]);
        let eig = SymmetricEigen3::new(m);
        let q = eig.eigenvectors;
        // Check Q^T Q ≈ I and A * q_i ≈ λ_i * q_i
        for i in 0..3 {
            let qi = Vec3::new(q.cols[i][0], q.cols[i][1], q.cols[i][2]);
            assert!((qi.length() - 1.0).abs() < 1e-4);
            let aqi = Vec3::new(
                m.cols[0][0] * qi.x + m.cols[1][0] * qi.y + m.cols[2][0] * qi.z,
                m.cols[0][1] * qi.x + m.cols[1][1] * qi.y + m.cols[2][1] * qi.z,
                m.cols[0][2] * qi.x + m.cols[1][2] * qi.y + m.cols[2][2] * qi.z,
            );
            let lam = match i {
                0 => eig.eigenvalues.x,
                1 => eig.eigenvalues.y,
                _ => eig.eigenvalues.z,
            };
            assert!((aqi.x - lam * qi.x).abs() < 1e-4);
            assert!((aqi.y - lam * qi.y).abs() < 1e-4);
            assert!((aqi.z - lam * qi.z).abs() < 1e-4);
        }
    }

    #[test]
    fn mid_math_vec_index_and_conversions() {
        let mut v = Vec3::new(1.5, -2.5, 3.5);
        v[1] = 4.0;
        assert_eq!(v[0], 1.5);
        assert_eq!(v[1], 4.0);
        assert_eq!(v[2], 3.5);
        let arr: &mut [f32; 3] = v.as_mut();
        arr.swap(1, 2);
        assert_eq!(v.y, 3.5);
        assert_eq!(v.z, 4.0);
        let iv = v.as_ivec3();
        assert_eq!(iv.x, 1);
        assert_eq!(iv.y, 3);
        assert_eq!(iv.z, 4);

        let mut v2 = Vec2::new(2.2, -3.9);
        v2[0] = 5.1;
        assert_eq!(v2[0], 5.1);
        assert_eq!(v2[1], -3.9);
        let iv2 = v2.as_ivec2();
        assert_eq!(iv2.x, 5);
        assert_eq!(iv2.y, -3);
    }

    #[test]
    fn mid_math_mat3_swap_cols_and_quat_parity() {
        use core::f32::consts::FRAC_PI_2;

        let mut m = Mat3::from_cols(Vec3::X, Vec3::Y, Vec3::Z);
        m.swap_cols(1, 2);
        assert_eq!(m.col(1), Vec3::Z);
        assert_eq!(m.col(2), Vec3::Y);

        let qz = Quat::from_rotation_z(FRAC_PI_2);
        let rx = qz * Vec3::X;
        assert!(rx.x.abs() < 1e-4);
        assert!((rx.y - 1.0).abs() < 1e-4);

        let qm = Quat::from_mat3(&Mat3::from_quat(qz));
        let rx2 = qm.mul_vec3(Vec3::X);
        assert!(rx2.x.abs() < 1e-4);
        assert!((rx2.y - 1.0).abs() < 1e-4);

        let qa = Quat::from_rotation_arc(Vec3::X, Vec3::Y);
        let ra = qa * Vec3::X;
        assert!(ra.x.abs() < 1e-4);
        assert!((ra.y - 1.0).abs() < 1e-4);

        let q_opp = Quat::from_rotation_arc(Vec3::X, Vec3::NEG_X);
        assert!(((q_opp * Vec3::X) - Vec3::NEG_X).length() < 1e-4);

        let q_same = Quat::from_rotation_arc(Vec3::Z, Vec3::Z);
        assert!(((q_same * Vec3::Z) - Vec3::Z).length() < 1e-4);

        let q_scaled = Quat::from_scaled_axis(Vec3::Z * FRAC_PI_2);
        assert!(((q_scaled * Vec3::X) - Vec3::Y).length() < 1e-4);

        let p = Pose3::new(Vec3::new(1.0, 2.0, 3.0), Vec3::Z * FRAC_PI_2);
        let tp = p * Vec3::X;
        assert!((tp - Vec3::new(1.0, 3.0, 3.0)).length() < 1e-4);

        let r2 = Rot2::from_matrix_unchecked(Rot2::from_angle(0.6).to_mat2());
        assert!((r2.angle() - 0.6).abs() < 1e-4);
    }
}
