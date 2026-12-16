// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/instances.rs"
// ============================================================================
//! A list of transforms with per-instance attribute columns: the data behind drawing one
//! mesh many times.
//!
//! This is plain CPU data. It says where each copy of a mesh goes and carries any per-copy
//! values (colour, a wind phase, an index into a texture array). Turning it into draw calls
//! (a `DrawMeshInstanced` equivalent) belongs to a render crate.

use std::collections::BTreeMap;
use std::fmt;

use mid_math::{Mat4, Vec3};

use super::attribute::AttrData;
use super::mesh::GeomId;
use super::shared::Shared;
use crate::d3::planes::Frustum;
use crate::d3::shapes::AABB;

/// Why an instance attribute was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstancesError {
    /// An attribute with this name already exists.
    AttributeExists(String),
    /// The column does not have one value per instance.
    LengthMismatch {
        /// The number of instances.
        expected: usize,
        /// The number of values given.
        got: usize,
    },
}

impl fmt::Display for InstancesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            InstancesError::AttributeExists(n) => {
                write!(f, "instance attribute \"{n}\" already exists")
            }
            InstancesError::LengthMismatch { expected, got } => {
                write!(f, "instance attribute has {got} values, needs {expected}")
            }
        }
    }
}

impl std::error::Error for InstancesError {}

/// Transforms plus per-instance attribute columns, copy-on-write like [`super::Mesh`].
///
/// Cloning gives the clone a new id (the two can diverge from then on) and shares the columns
/// until one of them is edited.
pub struct Instances {
    id: GeomId,
    version: u64,
    transforms: Shared<Mat4>,
    attributes: BTreeMap<String, AttrData>,
}

// Not derived: the clone needs its own id, as `Mesh::clone` does.
impl Clone for Instances {
    fn clone(&self) -> Self {
        Instances {
            id: GeomId::next(),
            version: self.version,
            transforms: self.transforms.clone(),
            attributes: self.attributes.clone(),
        }
    }
}

impl fmt::Debug for Instances {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Instances")
            .field("id", &self.id)
            .field("version", &self.version)
            .field("len", &self.transforms.len())
            .field("attributes", &self.attributes.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Default for Instances {
    fn default() -> Self {
        Instances::new()
    }
}

impl Instances {
    /// An empty list.
    pub fn new() -> Self {
        Instances {
            id: GeomId::next(),
            version: 1,
            transforms: Shared::default(),
            attributes: BTreeMap::new(),
        }
    }

    /// A list with these transforms and no attributes.
    pub fn from_transforms(transforms: Vec<Mat4>) -> Self {
        Instances {
            id: GeomId::next(),
            version: 1,
            transforms: Shared::new(transforms),
            attributes: BTreeMap::new(),
        }
    }

    /// This list's id. A renderer keys its instance buffer by it. A clone gets a new id.
    pub fn id(&self) -> GeomId {
        self.id
    }

    /// Bumped by every change; a renderer re-uploads when it changes.
    pub fn version(&self) -> u64 {
        self.version
    }

    fn touch(&mut self) {
        self.version += 1;
    }

    /// Number of instances.
    pub fn len(&self) -> usize {
        self.transforms.len()
    }

    /// True when there are no instances.
    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    /// All transforms.
    pub fn transforms(&self) -> &[Mat4] {
        &self.transforms
    }

    /// Unique access to the transforms (copied first if shared). The length cannot change.
    pub fn transforms_mut(&mut self) -> &mut [Mat4] {
        self.touch();
        self.transforms.make_mut_slice()
    }

    /// Sets one transform.
    pub fn set_transform(&mut self, index: usize, m: Mat4) {
        self.transforms_mut()[index] = m;
    }

    /// Appends an instance; every attribute column gets a zero (or `false`) value for it.
    /// Returns the new instance's index.
    pub fn push(&mut self, m: Mat4) -> usize {
        self.transforms.make_mut().push(m);
        for col in self.attributes.values_mut() {
            col.push_zero();
        }
        self.touch();
        self.transforms.len() - 1
    }

    /// Removes every instance and every attribute value (the columns stay, empty).
    pub fn clear(&mut self) {
        self.transforms = Shared::default();
        for col in self.attributes.values_mut() {
            let ty = col.ty();
            *col = AttrData::zeroed(ty, 0);
        }
        self.touch();
    }

    /// Adds a per-instance attribute; it needs exactly one value per instance.
    pub fn add_attribute(&mut self, name: &str, data: AttrData) -> Result<(), InstancesError> {
        if self.attributes.contains_key(name) {
            return Err(InstancesError::AttributeExists(name.to_string()));
        }
        if data.len() != self.len() {
            return Err(InstancesError::LengthMismatch {
                expected: self.len(),
                got: data.len(),
            });
        }
        self.attributes.insert(name.to_string(), data);
        self.touch();
        Ok(())
    }

    /// Looks an attribute up by name.
    pub fn attribute(&self, name: &str) -> Option<&AttrData> {
        self.attributes.get(name)
    }

    /// All attributes in name order.
    pub fn attributes(&self) -> impl Iterator<Item = (&str, &AttrData)> {
        self.attributes.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Unique access to an attribute's data (copied first if shared). The length cannot change.
    pub fn attribute_data_mut(&mut self, name: &str) -> Option<&mut AttrData> {
        if self.attributes.contains_key(name) {
            self.touch();
        }
        self.attributes.get_mut(name)
    }

    /// Removes and returns an attribute.
    pub fn remove_attribute(&mut self, name: &str) -> Option<AttrData> {
        let removed = self.attributes.remove(name);
        if removed.is_some() {
            self.touch();
        }
        removed
    }

    /// The box around every instance of a mesh whose own box is `local`, or `None` when there
    /// are no instances. Each instance's box is `local` carried through its transform.
    pub fn bounds(&self, local: &AABB) -> Option<AABB> {
        let mut it = self.transforms.iter();
        let first = local.transform(it.next()?);
        let (mut lo, mut hi) = (first.min, first.max);
        for m in it {
            let b = local.transform(m);
            lo = lo.min(b.min);
            hi = hi.max(b.max);
        }
        Some(AABB::new(lo, hi))
    }

    /// Appends to `out` the index of every instance whose box (`local` through its transform) may
    /// be inside `frustum`. Conservative like [`Frustum::intersects_aabb`]: it can keep an
    /// instance just outside a corner, never drop a visible one.
    pub fn visible_into(&self, local: &AABB, frustum: &Frustum, out: &mut Vec<u32>) {
        for (i, m) in self.transforms.iter().enumerate() {
            if frustum.intersects_aabb(&local.transform(m)) {
                out.push(i as u32);
            }
        }
    }

    /// The indices of the visible instances; see [`Instances::visible_into`].
    pub fn visible(&self, local: &AABB, frustum: &Frustum) -> Vec<u32> {
        let mut out = Vec::new();
        self.visible_into(local, frustum, &mut out);
        out
    }

    /// The transforms as 16 `f32` each, column-major (x axis first), ready for an instance buffer.
    pub fn matrices_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.transforms.len() * 16);
        for m in self.transforms.iter() {
            for c in [m.x_axis, m.y_axis, m.z_axis, m.w_axis] {
                out.extend_from_slice(&[c.x, c.y, c.z, c.w]);
            }
        }
        out
    }

    /// The translation of every instance (the `w` column's xyz), handy for sorting by distance.
    pub fn positions(&self) -> Vec<Vec3> {
        self.transforms
            .iter()
            .map(|m| Vec3::new(m.w_axis.x, m.w_axis.y, m.w_axis.z))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_util::*;
    use super::*;

    fn at(x: f32, y: f32, z: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(x, y, z))
    }

    fn unit_box() -> AABB {
        AABB::new(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.5, 0.5))
    }

    /// An OpenGL-style perspective view-projection looking down -Z.
    fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = 1.0 / (fov_y * 0.5).tan();
        Mat4::from_cols(
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) / (near - far), -1.0],
            [0.0, 0.0, 2.0 * far * near / (near - far), 0.0],
        )
    }

    #[test]
    fn push_returns_the_index_and_grows_every_attribute() {
        let mut inst = Instances::from_transforms(vec![at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0)]);
        inst.add_attribute("tint", AttrData::from_f32x4(vec![[1.0; 4]; 2]))
            .unwrap();
        inst.add_attribute("phase", AttrData::from_f32(vec![0.5, 0.25]))
            .unwrap();
        let i = inst.push(at(2.0, 0.0, 0.0));
        assert_eq!(i, 2);
        assert_eq!(inst.len(), 3);
        assert_eq!(
            inst.attribute("tint").unwrap().as_f32x4().unwrap()[2],
            [0.0; 4]
        );
        assert_eq!(
            inst.attribute("phase").unwrap().as_f32().unwrap(),
            &[0.5, 0.25, 0.0]
        );
    }

    #[test]
    fn attributes_need_one_value_per_instance_and_a_fresh_name() {
        let mut inst = Instances::from_transforms(vec![at(0.0, 0.0, 0.0); 3]);
        assert_eq!(
            inst.add_attribute("a", AttrData::from_f32(vec![0.0; 2]))
                .unwrap_err(),
            InstancesError::LengthMismatch {
                expected: 3,
                got: 2
            }
        );
        inst.add_attribute("a", AttrData::from_f32(vec![0.0; 3]))
            .unwrap();
        assert_eq!(
            inst.add_attribute("a", AttrData::from_f32(vec![0.0; 3]))
                .unwrap_err(),
            InstancesError::AttributeExists("a".into())
        );
        assert!(inst.remove_attribute("a").is_some());
        assert!(inst.remove_attribute("a").is_none());
    }

    #[test]
    fn clear_empties_transforms_and_columns_but_keeps_the_columns() {
        let mut inst = Instances::from_transforms(vec![at(0.0, 0.0, 0.0); 3]);
        inst.add_attribute("a", AttrData::from_u32(vec![1, 2, 3]))
            .unwrap();
        inst.clear();
        assert!(inst.is_empty());
        assert_eq!(inst.attribute("a").unwrap().len(), 0);
        // A push after clear still works and keeps the column in step.
        inst.push(at(0.0, 0.0, 0.0));
        assert_eq!(inst.attribute("a").unwrap().as_u32().unwrap(), &[0]);
    }

    #[test]
    fn clone_shares_until_edited_and_gets_a_new_id() {
        let a = Instances::from_transforms(vec![at(0.0, 0.0, 0.0), at(1.0, 0.0, 0.0)]);
        let mut b = a.clone();
        assert_ne!(a.id(), b.id());
        assert!(Shared::ptr_eq(&a.transforms, &b.transforms));
        b.set_transform(1, at(9.0, 0.0, 0.0));
        assert!(!Shared::ptr_eq(&a.transforms, &b.transforms));
        assert_eq!(a.matrices_flat()[12 + 16], 1.0);
        assert_eq!(b.matrices_flat()[12 + 16], 9.0);
    }

    #[test]
    fn every_write_bumps_the_version_and_reads_do_not() {
        let mut inst = Instances::from_transforms(vec![at(0.0, 0.0, 0.0)]);
        let mut v = inst.version();
        let mut bumped = |inst: &Instances| {
            let ok = inst.version() > v;
            v = inst.version();
            ok
        };
        inst.transforms_mut();
        assert!(bumped(&inst));
        inst.set_transform(0, at(1.0, 0.0, 0.0));
        assert!(bumped(&inst));
        inst.push(at(2.0, 0.0, 0.0));
        assert!(bumped(&inst));
        inst.add_attribute("a", AttrData::from_f32(vec![0.0; 2]))
            .unwrap();
        assert!(bumped(&inst));
        inst.attribute_data_mut("a").unwrap();
        assert!(bumped(&inst));
        inst.remove_attribute("a");
        assert!(bumped(&inst));
        inst.clear();
        assert!(bumped(&inst));
        // Reads and misses leave it alone.
        let before = inst.version();
        let _ = (
            inst.len(),
            inst.transforms(),
            inst.matrices_flat(),
            inst.positions(),
        );
        assert!(inst.attribute_data_mut("nope").is_none());
        assert!(inst.remove_attribute("nope").is_none());
        assert_eq!(inst.version(), before);
    }

    #[test]
    fn matrices_flat_is_16_floats_per_instance_column_major() {
        let inst = Instances::from_transforms(vec![at(1.0, 2.0, 3.0)]);
        assert_eq!(
            inst.matrices_flat(),
            vec![
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                1.0, 2.0, 3.0, 1.0,
            ]
        );
        assert_eq!(inst.positions()[0].to_array(), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn bounds_cover_every_instance() {
        assert!(Instances::new().bounds(&unit_box()).is_none());
        let inst = Instances::from_transforms(vec![at(0.0, 0.0, 0.0), at(10.0, -4.0, 2.0)]);
        let b = inst.bounds(&unit_box()).unwrap();
        assert_eq!(b.min.to_array(), [-0.5, -4.5, -0.5]);
        assert_eq!(b.max.to_array(), [10.5, 0.5, 2.5]);
    }

    #[test]
    fn visibility_against_a_box_frustum() {
        // Identity view-projection: the clip cube [-1, 1] on every axis.
        let f = Frustum::from_mat4(&Mat4::IDENTITY);
        let inst = Instances::from_transforms(vec![
            at(0.0, 0.0, 0.0),  // inside
            at(0.9, 0.0, 0.0),  // box straddles the +x plane
            at(3.0, 0.0, 0.0),  // outside
            at(0.0, -3.0, 0.0), // outside
            at(0.0, 0.0, 1.6),  // beyond the far plane
        ]);
        assert_eq!(inst.visible(&unit_box(), &f), vec![0, 1]);
        // visible_into appends.
        let mut out = vec![99];
        inst.visible_into(&unit_box(), &f, &mut out);
        assert_eq!(out, vec![99, 0, 1]);
    }

    #[test]
    fn visibility_agrees_with_point_containment_for_tiny_boxes() {
        let proj = perspective(1.0, 1.5, 0.5, 50.0);
        let f = Frustum::from_mat4(&proj);
        let tiny = AABB::new(Vec3::splat(-1e-4), Vec3::splat(1e-4));
        let mut rng = Lcg(0xF00D);
        let mut pts = Vec::new();
        let mut transforms = Vec::new();
        while pts.len() < 3000 {
            let p = Vec3::new(
                rng.range(-30.0, 30.0),
                rng.range(-30.0, 30.0),
                rng.range(-60.0, 5.0),
            );
            // Keep points that are robustly inside or outside: a nudge in any axis direction
            // does not change the answer.
            let a = f.contains_point(p);
            let stable = [
                Vec3::new(0.02, 0.0, 0.0),
                Vec3::new(-0.02, 0.0, 0.0),
                Vec3::new(0.0, 0.02, 0.0),
                Vec3::new(0.0, -0.02, 0.0),
                Vec3::new(0.0, 0.0, 0.02),
                Vec3::new(0.0, 0.0, -0.02),
            ]
            .iter()
            .all(|n| f.contains_point(p + *n) == a);
            if stable {
                pts.push((p, a));
                transforms.push(Mat4::from_translation(p));
            }
        }
        let inst = Instances::from_transforms(transforms);
        let visible: std::collections::HashSet<u32> = inst.visible(&tiny, &f).into_iter().collect();
        let inside = pts.iter().filter(|(_, a)| *a).count();
        assert!(
            inside > 100 && inside < 2900,
            "weak coverage: {inside} of 3000 inside"
        );
        for (i, (p, a)) in pts.iter().enumerate() {
            assert_eq!(
                visible.contains(&(i as u32)),
                *a,
                "instance {i} at {:?}",
                p.to_array()
            );
        }
    }

    #[test]
    fn a_big_box_is_kept_while_any_part_is_inside_and_dropped_when_wholly_out() {
        let f = Frustum::from_mat4(&Mat4::IDENTITY);
        let big = AABB::new(Vec3::splat(-5.0), Vec3::splat(5.0));
        let inst = Instances::from_transforms(vec![
            at(0.0, 0.0, 0.0),
            at(5.5, 0.0, 0.0),
            at(7.0, 0.0, 0.0),
        ]);
        // Instance 1's box spans x in [0.5, 10.5]: overlaps the cube. Instance 2: [2, 12]: out.
        assert_eq!(inst.visible(&big, &f), vec![0, 1]);
    }

    #[test]
    fn errors_say_what_went_wrong() {
        let a = InstancesError::AttributeExists("x".into()).to_string();
        assert!(a.contains("\"x\"") && a.contains("already exists"), "{a}");
        let l = InstancesError::LengthMismatch {
            expected: 3,
            got: 2,
        }
        .to_string();
        assert!(l.contains('2') && l.contains('3'), "{l}");
    }
}
