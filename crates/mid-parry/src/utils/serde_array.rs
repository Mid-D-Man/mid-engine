// Modified by Mid Engine (Apache-2.0): zero-dependency replacement for `serde_arrays` (Deps Step 6).
//! Minimal `serde` serializer/deserializer for fixed-size arrays `[T; N]`.

use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;
use serde::de::{Error, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Serializes `[T; N]` as a fixed-length tuple sequence.
pub fn serialize<T, S, const N: usize>(value: &[T; N], serializer: S) -> Result<S::Ok, S::Error>
where
    T: Serialize,
    S: Serializer,
{
    let mut tuple = serializer.serialize_tuple(N)?;
    for item in value {
        tuple.serialize_element(item)?;
    }
    tuple.end()
}

/// Deserializes `[T; N]` from a fixed-length tuple sequence.
pub fn deserialize<'de, T, D, const N: usize>(deserializer: D) -> Result<[T; N], D::Error>
where
    T: Deserialize<'de>,
    D: Deserializer<'de>,
{
    struct ArrayVisitor<T, const N: usize>(PhantomData<T>);

    impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for ArrayVisitor<T, N> {
        type Value = [T; N];

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "an array of length {N}")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let mut items = Vec::with_capacity(N);
            for i in 0..N {
                let value = seq
                    .next_element()?
                    .ok_or_else(|| Error::invalid_length(i, &self))?;
                items.push(value);
            }
            items
                .try_into()
                .map_err(|_| Error::custom("unexpected array length"))
        }
    }

    deserializer.deserialize_tuple(N, ArrayVisitor(PhantomData))
}
