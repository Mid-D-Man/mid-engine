// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "id.rs"
// ============================================================================
//! [`AssetId`].

use std::fmt;
use std::num::NonZeroU128;
use std::str::FromStr;

/// A 128-bit name for an asset, written as 32 lowercase hex characters. Zero is
/// not an ID, so `Option<AssetId>` costs nothing and zero can mean "none".
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssetId(NonZeroU128);

/// Why text is not an [`AssetId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseAssetIdError {
    /// Not 32 characters long; holds the length found.
    Length(usize),
    /// A character that is not a hex digit.
    NotHex,
    /// All zeros.
    Zero,
}

impl fmt::Display for ParseAssetIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseAssetIdError::Length(found) => {
                write!(f, "an asset ID is 32 hex characters, found {found}")
            }
            ParseAssetIdError::NotHex => write!(f, "an asset ID holds only hex characters"),
            ParseAssetIdError::Zero => write!(f, "an asset ID cannot be all zeros"),
        }
    }
}

impl std::error::Error for ParseAssetIdError {}

impl AssetId {
    /// The ID with this value; `None` for zero.
    #[must_use]
    pub const fn from_u128(value: u128) -> Option<Self> {
        match NonZeroU128::new(value) {
            Some(value) => Some(AssetId(value)),
            None => None,
        }
    }

    /// The value.
    #[must_use]
    pub const fn as_u128(self) -> u128 {
        self.0.get()
    }

    /// The ID whose bytes, first to last as the text writes them, are `bytes`;
    /// `None` for all zeros.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Option<Self> {
        Self::from_u128(u128::from_be_bytes(bytes))
    }

    /// The bytes, in the order the text writes them.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.0.get().to_be_bytes()
    }

    /// A new ID, random enough that two made anywhere are not the same. It is
    /// a name, not a secret: do not use it as a password or a token.
    ///
    /// On `wasm32-unknown-unknown` the loader must supply the import
    /// `env.mid_storage_random_u64`.
    #[must_use]
    pub fn new_random() -> Self {
        loop {
            if let Some(id) = Self::from_u128(random::bits()) {
                return id;
            }
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
mod random {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    /// `std` seeds `RandomState` from the operating system; the time and a
    /// counter keep two calls apart even so.
    pub fn bits() -> u128 {
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let count = COUNTER.fetch_add(1, Ordering::Relaxed);
        let half = |which: u64| {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u64(count);
            hasher.write_u128(time);
            hasher.write_u64(which);
            hasher.finish()
        };
        (u128::from(half(0)) << 64) | u128::from(half(1))
    }
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
mod random {
    #[allow(unsafe_code)]
    mod host {
        #[link(wasm_import_module = "env")]
        extern "C" {
            fn mid_storage_random_u64() -> u64;
        }

        pub fn random_u64() -> u64 {
            // SAFETY: the import takes nothing and returns a plain number.
            unsafe { mid_storage_random_u64() }
        }
    }

    pub fn bits() -> u128 {
        (u128::from(host::random_u64()) << 64) | u128::from(host::random_u64())
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0.get())
    }
}

impl fmt::Debug for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AssetId({self})")
    }
}

impl FromStr for AssetId {
    type Err = ParseAssetIdError;

    /// 32 hex characters, either case, and nothing else.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text.len() != 32 {
            return Err(ParseAssetIdError::Length(text.len()));
        }
        // `from_str_radix` alone would take a leading `+`.
        if !text.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ParseAssetIdError::NotHex);
        }
        let value = u128::from_str_radix(text, 16).map_err(|_| ParseAssetIdError::NotHex)?;
        Self::from_u128(value).ok_or(ParseAssetIdError::Zero)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn text_is_32_lowercase_hex_and_reads_back() {
        for value in [
            1,
            0xABCD,
            u128::MAX,
            0x0123_4567_89AB_CDEF_0123_4567_89AB_CDEF,
        ] {
            let id = AssetId::from_u128(value).unwrap();
            let text = id.to_string();
            assert_eq!(text.len(), 32);
            assert_eq!(text, text.to_lowercase());
            assert_eq!(text.parse(), Ok(id));
            assert_eq!(text.to_uppercase().parse(), Ok(id));
        }
        assert_eq!(
            AssetId::from_u128(1).unwrap().to_string(),
            "00000000000000000000000000000001"
        );
    }

    #[test]
    fn what_is_not_an_id_is_refused() {
        use ParseAssetIdError::{Length, NotHex, Zero};
        let parse = |text: &str| text.parse::<AssetId>();
        assert_eq!(parse(""), Err(Length(0)));
        assert_eq!(parse("abc"), Err(Length(3)));
        assert_eq!(parse(&"1".repeat(33)), Err(Length(33)));
        assert_eq!(parse(&"g".repeat(32)), Err(NotHex));
        assert_eq!(parse(&format!("+{}", "1".repeat(31))), Err(NotHex));
        assert_eq!(parse(&format!(" {}", "1".repeat(31))), Err(NotHex));
        assert_eq!(parse(&"é".repeat(16)), Err(NotHex));
        assert_eq!(parse(&"0".repeat(32)), Err(Zero));
        assert_eq!(AssetId::from_u128(0), None);
        assert_eq!(AssetId::from_bytes([0; 16]), None);
    }

    #[test]
    fn bytes_are_in_text_order() {
        let id: AssetId = "000102030405060708090a0b0c0d0e0f".parse().unwrap();
        let bytes: [u8; 16] = std::array::from_fn(|i| i as u8);
        assert_eq!(id.to_bytes(), bytes);
        assert_eq!(AssetId::from_bytes(bytes), Some(id));
    }

    #[test]
    fn random_ids_differ_in_every_half_and_across_threads() {
        let mut here: Vec<AssetId> = (0..5_000).map(|_| AssetId::new_random()).collect();
        let there: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| {
                    (0..1_000)
                        .map(|_| AssetId::new_random())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for thread in there {
            here.extend(thread.join().unwrap());
        }
        let count = here.len();
        let whole: HashSet<_> = here.iter().copied().collect();
        assert_eq!(whole.len(), count);
        let high: HashSet<u64> = here.iter().map(|id| (id.as_u128() >> 64) as u64).collect();
        let low: HashSet<u64> = here.iter().map(|id| id.as_u128() as u64).collect();
        assert_eq!(high.len(), count);
        assert_eq!(low.len(), count);
    }
}
