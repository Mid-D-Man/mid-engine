// Modified by Mid Engine (Apache-2.0): promoted Rot2/Pose2/Pose3/SymmetricEigen{2,3} into `mid-math` (Math Step 3).
//! Re-exports the canonical `mid-math` rotation, pose, and eigendecomposition
//! types used during the incremental `glamx` -> `mid-math` migration.

pub use mid_math::{
    DPose2, DPose3, DRot2, DSymmetricEigen2, DSymmetricEigen3, Pose2, Pose3, Rot2,
    SymmetricEigen2, SymmetricEigen3,
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::FRAC_PI_2;
    use mid_math::{Mat2, Mat3, Quat, Vec2, Vec3};

    #[test]
    fn pose2_round_trip() {
        let p = Pose2::from_parts(Vec2::new(3.0, -4.0), Rot2::from_angle(0.75));
        let pt = Vec2::new(1.5, 2.5);
        let back = p.inverse_transform_point(p.transform_point(pt));
        assert!((back.x - pt.x).abs() < 1e-5);
        assert!((back.y - pt.y).abs() < 1e-5);
        let v = Vec2::new(1.0, -2.0);
        let vback = p.inverse_transform_vector(p.transform_vector(v));
        assert!((vback.x - v.x).abs() < 1e-5);
        assert!((vback.y - v.y).abs() < 1e-5);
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
        let v = Vec3::new(0.5, -1.5, 2.5);
        let vback = p.inverse_transform_vector(p.transform_vector(v));
        assert!((vback - v).length() < 1e-4);
        assert!((q.inverse_transform_vector(q * v) - v).length() < 1e-4);
    }

    #[test]
    fn symmetric_eigen2_reconstructs() {
        let m = Mat2::from_cols(Vec2::new(3.0, 1.0), Vec2::new(1.0, 2.0));
        let eig = m.symmetric_eigen();
        let q = eig.eigenvectors;
        let d = Mat2::from_diagonal(eig.eigenvalues);
        let recon = q * d * q.transpose();
        assert!((recon.x_axis.x - m.x_axis.x).abs() < 1e-4);
        assert!((recon.x_axis.y - m.x_axis.y).abs() < 1e-4);
        assert!((recon.y_axis.y - m.y_axis.y).abs() < 1e-4);
        assert_eq!(m.symmetric_eigenvalues(), eig.eigenvalues);
    }

    #[test]
    fn symmetric_eigen3_reconstructs() {
        let m = Mat3::from_cols_array_2d(&[
            [4.0, 1.0, -2.0],
            [1.0, 3.0, 0.5],
            [-2.0, 0.5, 5.0],
        ]);
        let eig = m.symmetric_eigen();
        let q = eig.eigenvectors;
        for i in 0..3 {
            let qi = Vec3::new(q.cols[i][0], q.cols[i][1], q.cols[i][2]);
            assert!((qi.length() - 1.0).abs() < 1e-4);
            let aqi = m * qi;
            let lam = eig.eigenvalues[i];
            assert!((aqi - qi * lam).length() < 1e-4);
        }
        assert_eq!(m.symmetric_eigenvalues(), eig.eigenvalues);
    }

    #[test]
    fn mid_math_vec_index_and_conversions() {
        let mut v = Vec3::new(1.5, -2.5, 3.5);
        v[1] = 4.0;
        assert_eq!(v[0], 1.5);
        assert_eq!(v[1], 4.0);
        assert_eq!(v[2], 3.5);
        assert!((v.length_squared() - v.length_sq()).abs() < 1e-6);
        assert!((v.distance_squared(Vec3::X) - v.distance_sq(Vec3::X)).abs() < 1e-6);
        let mut v_ops = Vec3::new(6.0, 8.0, 10.0) / Vec3::new(2.0, 4.0, 5.0);
        v_ops *= Vec3::new(2.0, 3.0, 4.0);
        v_ops /= Vec3::new(3.0, 2.0, 2.0);
        assert!((v_ops - Vec3::new(2.0, 3.0, 4.0)).length() < 1e-5);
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
        assert!(((qa * Vec3::X) - Vec3::Y).length() < 1e-4);

        let q_opp = Quat::from_rotation_arc(Vec3::X, Vec3::NEG_X);
        assert!(((q_opp * Vec3::X) - Vec3::NEG_X).length() < 1e-4);

        let q_same = Quat::from_rotation_arc(Vec3::Z, Vec3::Z);
        assert!(((q_same * Vec3::Z) - Vec3::Z).length() < 1e-4);

        let axis = Vec3::Z * FRAC_PI_2;
        let q_scaled = Quat::from_scaled_axis(axis);
        assert!(((q_scaled * Vec3::X) - Vec3::Y).length() < 1e-4);
        assert!((q_scaled.to_scaled_axis() - axis).length() < 1e-4);

        let p = Pose3::new(Vec3::new(1.0, 2.0, 3.0), axis);
        assert!(((p * Vec3::X) - Vec3::new(1.0, 3.0, 3.0)).length() < 1e-4);

        let r2 = Rot2::from_matrix_unchecked(Rot2::from_angle(0.6).to_mat2());
        assert!((r2.angle() - 0.6).abs() < 1e-4);
    }
}
