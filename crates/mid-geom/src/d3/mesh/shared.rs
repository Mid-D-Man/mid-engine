// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-geom.md, section "d3/mesh/shared.rs"
// ============================================================================
//! Copy-on-write column storage used by [`super::Mesh`] and [`super::Instances`].

use std::ops::Deref;
use std::sync::Arc;

/// A column of values that is shared between clones until one of them is edited.
///
/// Cloning is a reference-count bump. [`Shared::make_mut`] copies the column
/// first only when another clone still holds it, so editing one mesh never
/// shows up in another and an unedited column is never copied.
#[derive(Debug)]
pub struct Shared<T>(Arc<Vec<T>>);

// Not derived: a derive would demand `T: Clone`, and sharing a column does not.
impl<T> Clone for Shared<T> {
    #[inline]
    fn clone(&self) -> Self {
        Shared(Arc::clone(&self.0))
    }
}

impl<T> Default for Shared<T> {
    #[inline]
    fn default() -> Self {
        Shared(Arc::new(Vec::new()))
    }
}

impl<T> From<Vec<T>> for Shared<T> {
    #[inline]
    fn from(v: Vec<T>) -> Self {
        Shared(Arc::new(v))
    }
}

impl<T> Deref for Shared<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.0.as_slice()
    }
}

impl<T: PartialEq> PartialEq for Shared<T> {
    fn eq(&self, other: &Self) -> bool {
        // Same allocation is equal without looking at the values.
        Arc::ptr_eq(&self.0, &other.0) || self.0 == other.0
    }
}

impl<T> Shared<T> {
    /// Wraps an owned vector.
    #[inline]
    pub fn new(v: Vec<T>) -> Self {
        Shared(Arc::new(v))
    }

    /// The values as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.0.as_slice()
    }

    /// True when both handles point at the same allocation.
    #[inline]
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        Arc::ptr_eq(&a.0, &b.0)
    }

    /// How many handles currently share this column (including this one).
    #[inline]
    pub fn share_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }
}

impl<T: Clone> Shared<T> {
    /// Unique access to the values, copying the column first if it is shared.
    #[inline]
    pub fn make_mut(&mut self) -> &mut Vec<T> {
        Arc::make_mut(&mut self.0)
    }

    /// Unique access to the values as a fixed-length slice.
    #[inline]
    pub fn make_mut_slice(&mut self) -> &mut [T] {
        Arc::make_mut(&mut self.0).as_mut_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clone_shares_and_does_not_copy() {
        let a = Shared::new(vec![1, 2, 3]);
        let b = a.clone();
        assert!(Shared::ptr_eq(&a, &b));
        assert_eq!(a.share_count(), 2);
        assert_eq!(&*b, &[1, 2, 3]);
    }

    #[test]
    fn make_mut_copies_only_when_shared() {
        let mut a = Shared::new(vec![1, 2, 3]);
        let b = a.clone();
        a.make_mut()[0] = 9;
        assert!(!Shared::ptr_eq(&a, &b));
        assert_eq!(&*a, &[9, 2, 3]);
        assert_eq!(&*b, &[1, 2, 3]);
        assert_eq!(a.share_count(), 1);
        assert_eq!(b.share_count(), 1);

        // A column nobody else holds is edited in place: same allocation.
        let before = a.0.as_ptr();
        a.make_mut()[1] = 7;
        assert_eq!(before, a.0.as_ptr());
    }

    #[test]
    fn make_mut_slice_keeps_the_length() {
        let mut a = Shared::new(vec![1u8, 2, 3]);
        let s = a.make_mut_slice();
        s[2] = 5;
        assert_eq!(a.len(), 3);
        assert_eq!(a[2], 5);
    }

    #[test]
    fn eq_compares_values_and_short_circuits_on_the_same_allocation() {
        let a = Shared::new(vec![1.0f32, 2.0]);
        let b = a.clone();
        let c = Shared::new(vec![1.0f32, 2.0]);
        assert_eq!(a, b);
        assert_eq!(a, c);
        // NaN != NaN by value, but the same allocation is reported equal.
        let n = Shared::new(vec![f32::NAN]);
        let m = n.clone();
        assert_eq!(n, m);
        assert_ne!(n, Shared::new(vec![f32::NAN]));
    }

    #[test]
    fn default_is_empty() {
        let d: Shared<u32> = Shared::default();
        assert!(d.is_empty());
    }

    #[test]
    fn clone_does_not_need_t_clone() {
        struct NoClone(#[allow(dead_code)] u8);
        let a = Shared::new(vec![NoClone(1)]);
        let b = a.clone();
        assert!(Shared::ptr_eq(&a, &b));
    }
}
