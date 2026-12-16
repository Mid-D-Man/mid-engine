// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/attribute.rs"
// ============================================================================
//! Attribute domains and typed attribute columns.
//!
//! A mesh keeps its topology in flat index arrays and everything else (UVs,
//! colours, material indices, sharp flags, anything a tool adds) as named
//! attribute columns, each on one [`Domain`]. [`super::Instances`] reuses
//! [`AttrData`] for its per-instance columns.

use super::shared::Shared;

/// Reserved attribute name: texture coordinates. Corner domain, [`AttrType::F32x2`].
pub const UV_MAP: &str = "uv_map";
/// Reserved attribute name: colour. Vertex or corner domain, [`AttrType::F32x4`].
pub const COLOR: &str = "color";
/// Reserved attribute name: true on a face that is shaded flat. Face domain, [`AttrType::Bool`].
pub const SHARP_FACE: &str = "sharp_face";
/// Reserved attribute name: index into a material list. Face domain, [`AttrType::I32`].
pub const MATERIAL_INDEX: &str = "material_index";

/// The element kind an attribute has one value per.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Domain {
    /// One value per vertex.
    Vertex,
    /// One value per edge.
    Edge,
    /// One value per face.
    Face,
    /// One value per face corner (a vertex as seen from one face).
    Corner,
}

/// The element type of an attribute column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttrType {
    /// One `f32`.
    F32,
    /// Two `f32`.
    F32x2,
    /// Three `f32`.
    F32x3,
    /// Four `f32`.
    F32x4,
    /// One `i32`.
    I32,
    /// One `u32`.
    U32,
    /// One `bool`.
    Bool,
}

impl AttrType {
    /// How many `f32` values one element flattens to, or `None` for types that are not floats.
    pub fn float_components(self) -> Option<usize> {
        match self {
            AttrType::F32 => Some(1),
            AttrType::F32x2 => Some(2),
            AttrType::F32x3 => Some(3),
            AttrType::F32x4 => Some(4),
            AttrType::I32 | AttrType::U32 | AttrType::Bool => None,
        }
    }
}

/// A typed, copy-on-write attribute column.
#[derive(Debug, Clone, PartialEq)]
pub enum AttrData {
    /// `f32` values.
    F32(Shared<f32>),
    /// `[f32; 2]` values.
    F32x2(Shared<[f32; 2]>),
    /// `[f32; 3]` values.
    F32x3(Shared<[f32; 3]>),
    /// `[f32; 4]` values.
    F32x4(Shared<[f32; 4]>),
    /// `i32` values.
    I32(Shared<i32>),
    /// `u32` values.
    U32(Shared<u32>),
    /// `bool` values.
    Bool(Shared<bool>),
}

macro_rules! accessors {
    ($($variant:ident, $ty:ty, $get:ident, $get_mut:ident, $from:ident;)*) => {
        impl AttrData {
            $(
                #[doc = concat!("The column as `", stringify!($ty), "` values, or `None` if it has another type.")]
                pub fn $get(&self) -> Option<&[$ty]> {
                    match self { AttrData::$variant(s) => Some(s.as_slice()), _ => None }
                }

                #[doc = concat!("Unique access to the column as `", stringify!($ty), "` values (copying it first if it is shared), or `None` if it has another type. The length cannot change.")]
                pub fn $get_mut(&mut self) -> Option<&mut [$ty]> {
                    match self { AttrData::$variant(s) => Some(s.make_mut_slice()), _ => None }
                }

                #[doc = concat!("A column of `", stringify!($ty), "` values taken from a vector.")]
                pub fn $from(v: Vec<$ty>) -> Self { AttrData::$variant(Shared::new(v)) }
            )*
        }
    };
}

accessors! {
    F32,   f32,      as_f32,   as_f32_mut,   from_f32;
    F32x2, [f32; 2], as_f32x2, as_f32x2_mut, from_f32x2;
    F32x3, [f32; 3], as_f32x3, as_f32x3_mut, from_f32x3;
    F32x4, [f32; 4], as_f32x4, as_f32x4_mut, from_f32x4;
    I32,   i32,      as_i32,   as_i32_mut,   from_i32;
    U32,   u32,      as_u32,   as_u32_mut,   from_u32;
    Bool,  bool,     as_bool,  as_bool_mut,  from_bool;
}

impl AttrData {
    /// A column of `len` zero (or `false`) values.
    pub fn zeroed(ty: AttrType, len: usize) -> Self {
        match ty {
            AttrType::F32 => AttrData::F32(Shared::new(vec![0.0; len])),
            AttrType::F32x2 => AttrData::F32x2(Shared::new(vec![[0.0; 2]; len])),
            AttrType::F32x3 => AttrData::F32x3(Shared::new(vec![[0.0; 3]; len])),
            AttrType::F32x4 => AttrData::F32x4(Shared::new(vec![[0.0; 4]; len])),
            AttrType::I32 => AttrData::I32(Shared::new(vec![0; len])),
            AttrType::U32 => AttrData::U32(Shared::new(vec![0; len])),
            AttrType::Bool => AttrData::Bool(Shared::new(vec![false; len])),
        }
    }

    /// The element type.
    pub fn ty(&self) -> AttrType {
        match self {
            AttrData::F32(_) => AttrType::F32,
            AttrData::F32x2(_) => AttrType::F32x2,
            AttrData::F32x3(_) => AttrType::F32x3,
            AttrData::F32x4(_) => AttrType::F32x4,
            AttrData::I32(_) => AttrType::I32,
            AttrData::U32(_) => AttrType::U32,
            AttrData::Bool(_) => AttrType::Bool,
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        match self {
            AttrData::F32(s) => s.len(),
            AttrData::F32x2(s) => s.len(),
            AttrData::F32x3(s) => s.len(),
            AttrData::F32x4(s) => s.len(),
            AttrData::I32(s) => s.len(),
            AttrData::U32(s) => s.len(),
            AttrData::Bool(s) => s.len(),
        }
    }

    /// True when the column has no elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends one zero (or `false`) element. Used by [`super::Instances::push`].
    pub(crate) fn push_zero(&mut self) {
        match self {
            AttrData::F32(s) => s.make_mut().push(0.0),
            AttrData::F32x2(s) => s.make_mut().push([0.0; 2]),
            AttrData::F32x3(s) => s.make_mut().push([0.0; 3]),
            AttrData::F32x4(s) => s.make_mut().push([0.0; 4]),
            AttrData::I32(s) => s.make_mut().push(0),
            AttrData::U32(s) => s.make_mut().push(0),
            AttrData::Bool(s) => s.make_mut().push(false),
        }
    }

    /// The column flattened to `f32` values (`components * len` of them), or `None`
    /// for integer and bool columns. This is the shape a GPU vertex or instance buffer wants.
    pub fn to_f32_flat(&self) -> Option<Vec<f32>> {
        match self {
            AttrData::F32(s) => Some(s.to_vec()),
            AttrData::F32x2(s) => Some(s.iter().flatten().copied().collect()),
            AttrData::F32x3(s) => Some(s.iter().flatten().copied().collect()),
            AttrData::F32x4(s) => Some(s.iter().flatten().copied().collect()),
            AttrData::I32(_) | AttrData::U32(_) | AttrData::Bool(_) => None,
        }
    }

    /// True when both columns are the same allocation (neither has been edited since a clone).
    pub fn shares_storage_with(&self, other: &AttrData) -> bool {
        match (self, other) {
            (AttrData::F32(a), AttrData::F32(b)) => Shared::ptr_eq(a, b),
            (AttrData::F32x2(a), AttrData::F32x2(b)) => Shared::ptr_eq(a, b),
            (AttrData::F32x3(a), AttrData::F32x3(b)) => Shared::ptr_eq(a, b),
            (AttrData::F32x4(a), AttrData::F32x4(b)) => Shared::ptr_eq(a, b),
            (AttrData::I32(a), AttrData::I32(b)) => Shared::ptr_eq(a, b),
            (AttrData::U32(a), AttrData::U32(b)) => Shared::ptr_eq(a, b),
            (AttrData::Bool(a), AttrData::Bool(b)) => Shared::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// A named attribute column on a mesh: its [`Domain`] and its data.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    /// Which element kind has one value each.
    pub domain: Domain,
    /// The values.
    pub data: AttrData,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeroed_has_the_asked_type_and_length() {
        for ty in [
            AttrType::F32,
            AttrType::F32x2,
            AttrType::F32x3,
            AttrType::F32x4,
            AttrType::I32,
            AttrType::U32,
            AttrType::Bool,
        ] {
            let d = AttrData::zeroed(ty, 5);
            assert_eq!(d.ty(), ty);
            assert_eq!(d.len(), 5);
            assert!(!d.is_empty());
        }
        assert!(AttrData::zeroed(AttrType::F32, 0).is_empty());
    }

    #[test]
    fn typed_accessors_only_answer_for_their_type() {
        let d = AttrData::from_f32x2(vec![[1.0, 2.0], [3.0, 4.0]]);
        assert_eq!(d.as_f32x2().unwrap()[1], [3.0, 4.0]);
        assert!(d.as_f32().is_none());
        assert!(d.as_f32x3().is_none());
        assert!(d.as_bool().is_none());
        let mut d = d;
        assert!(d.as_i32_mut().is_none());
        d.as_f32x2_mut().unwrap()[0] = [9.0, 9.0];
        assert_eq!(d.as_f32x2().unwrap()[0], [9.0, 9.0]);
    }

    #[test]
    fn editing_a_clone_leaves_the_original_alone() {
        let a = AttrData::from_u32(vec![1, 2, 3]);
        let mut b = a.clone();
        assert!(a.shares_storage_with(&b));
        b.as_u32_mut().unwrap()[0] = 99;
        assert!(!a.shares_storage_with(&b));
        assert_eq!(a.as_u32().unwrap(), &[1, 2, 3]);
        assert_eq!(b.as_u32().unwrap(), &[99, 2, 3]);
        // Different types never share.
        assert!(!a.shares_storage_with(&AttrData::from_i32(vec![1, 2, 3])));
    }

    #[test]
    fn push_zero_grows_every_type_by_one() {
        for ty in [
            AttrType::F32,
            AttrType::F32x2,
            AttrType::F32x3,
            AttrType::F32x4,
            AttrType::I32,
            AttrType::U32,
            AttrType::Bool,
        ] {
            let mut d = AttrData::zeroed(ty, 2);
            d.push_zero();
            assert_eq!(d.len(), 3);
            assert_eq!(d.ty(), ty);
        }
    }

    #[test]
    fn flatten_matches_component_count() {
        let d = AttrData::from_f32x3(vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        assert_eq!(d.to_f32_flat().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(AttrType::F32x3.float_components(), Some(3));
        assert_eq!(AttrType::F32.float_components(), Some(1));
        assert_eq!(AttrType::Bool.float_components(), None);
        assert!(AttrData::from_bool(vec![true]).to_f32_flat().is_none());
        assert!(AttrData::from_i32(vec![1]).to_f32_flat().is_none());
        assert!(AttrData::from_u32(vec![1]).to_f32_flat().is_none());
        assert_eq!(
            AttrData::from_f32(vec![0.5, 1.5]).to_f32_flat().unwrap(),
            vec![0.5, 1.5]
        );
        assert_eq!(
            AttrData::from_f32x4(vec![[1.0, 2.0, 3.0, 4.0]])
                .to_f32_flat()
                .unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            AttrData::from_f32x2(vec![[1.0, 2.0]])
                .to_f32_flat()
                .unwrap(),
            vec![1.0, 2.0]
        );
    }
}
