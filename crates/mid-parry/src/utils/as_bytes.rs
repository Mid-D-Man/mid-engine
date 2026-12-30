// Modified by Mid Engine (Apache-2.0): scoped `#[allow(unsafe_code)]`, `// SAFETY:` comment, and layout assertion in `AsBytes` (Unsafe Step 5).
use core::slice;

use crate::math::{Real, Vector2, Vector3};

/// Trait that transforms thing to a slice of u8.
pub trait AsBytes {
    /// Converts `self` to a slice of bytes.
    fn as_bytes(&self) -> &[u8];
}

macro_rules! as_bytes_impl(
    ($T: ty, $dimension: expr) => (
        impl AsBytes for $T {
            #[inline(always)]
            #[allow(unsafe_code)]
            fn as_bytes(&self) -> &[u8] {
                const _: () = assert!(size_of::<$T>() >= size_of::<Real>() * $dimension);
                // SAFETY: `Vector2`/`Vector3` store `$dimension` contiguous `Real`
                // lanes starting at byte offset 0 (with trailing padding ignored on SIMD `Vec3`).
                unsafe {
                    slice::from_raw_parts(self as *const $T as *const u8, size_of::<Real>() * $dimension)
                }
            }
        }
    )
);

as_bytes_impl!(Vector2, 2);
as_bytes_impl!(Vector3, 3);

// TODO: implement for all `T: Copy` instead?
