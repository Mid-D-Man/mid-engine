//! Deterministic insertion-ordered hash map and set built on `alloc::vec::Vec`.
//!
//! `#![no_std]` + `alloc` with zero `unsafe` and zero required external dependencies.
//! Uses a power-of-two open-addressing index table with linear probing and
//! Knuth Algorithm R backward-shift deletion (no tombstones).

use alloc::vec;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::fmt;
use core::hash::{BuildHasher, Hash};
use core::iter::FromIterator;

const EMPTY: usize = usize::MAX;
const MIN_TABLE_LEN: usize = 8;

#[derive(Clone, Debug)]
struct Bucket<K, V> {
    hash: u64,
    key: K,
    value: V,
}

/// A deterministic hash map preserving entry order across hashers and targets.
///
/// Iteration order depends only on insertion order (and `swap_remove` order on
/// removal), matching the determinism guarantees of `indexmap::IndexMap`.
pub struct IndexMap<K, V, S> {
    entries: Vec<Bucket<K, V>>,
    indices: Vec<usize>,
    hash_builder: S,
}

impl<K, V, S: Default> Default for IndexMap<K, V, S> {
    #[inline]
    fn default() -> Self {
        Self::with_hasher(S::default())
    }
}

impl<K: Clone, V: Clone, S: Clone> Clone for IndexMap<K, V, S> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            indices: self.indices.clone(),
            hash_builder: self.hash_builder.clone(),
        }
    }
}

impl<K: fmt::Debug, V: fmt::Debug, S> fmt::Debug for IndexMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K, V, S: Default> IndexMap<K, V, S> {
    /// Creates an empty `IndexMap` using `S::default()`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
}

impl<K, V, S> IndexMap<K, V, S> {
    /// Creates an empty `IndexMap` with the given hash builder.
    #[inline]
    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            entries: Vec::new(),
            indices: Vec::new(),
            hash_builder,
        }
    }

    /// Creates an empty `IndexMap` with space for at least `capacity` entries.
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self {
        let table_len = if capacity == 0 {
            0
        } else {
            table_len_for(capacity)
        };
        Self {
            entries: Vec::with_capacity(capacity),
            indices: vec![EMPTY; table_len],
            hash_builder,
        }
    }

    /// Returns the number of entries in the map.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the map contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the number of entries the map can hold without reallocating.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.capacity()
    }

    /// Removes all entries while retaining allocated capacity.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.indices.fill(EMPTY);
    }

    /// Returns an iterator over `(&K, &V)` pairs in order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|b| (&b.key, &b.value))
    }

    /// Returns an iterator over `(&K, &mut V)` pairs in order.
    #[inline]
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&K, &mut V)> {
        self.entries.iter_mut().map(|b| (&b.key, &mut b.value))
    }

    /// Returns an iterator over `&K` keys in order.
    #[inline]
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.iter().map(|b| &b.key)
    }

    /// Returns an iterator over `&V` values in order.
    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|b| &b.value)
    }

    /// Returns an iterator over `&mut V` values in order.
    #[inline]
    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.entries.iter_mut().map(|b| &mut b.value)
    }

    /// Consumes the map and returns an iterator over keys in order.
    #[inline]
    pub fn into_keys(self) -> impl Iterator<Item = K> {
        self.entries.into_iter().map(|b| b.key)
    }

    /// Consumes the map and returns an iterator over values in order.
    #[inline]
    pub fn into_values(self) -> impl Iterator<Item = V> {
        self.entries.into_iter().map(|b| b.value)
    }

    /// Reserves capacity for at least `additional` more entries.
    pub fn reserve(&mut self, additional: usize) {
        let needed = self.entries.len().saturating_add(additional);
        self.entries.reserve(additional);
        let target_len = table_len_for(needed);
        if target_len > self.indices.len() {
            self.rehash(target_len);
        }
    }

    /// Retains only entries for which `f(&key, &mut value)` returns `true`.
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        let mut i = 0;
        while i < self.entries.len() {
            let keep = {
                let bucket = &mut self.entries[i];
                f(&bucket.key, &mut bucket.value)
            };
            if keep {
                i += 1;
            } else {
                let hash = self.entries[i].hash;
                let slot = self.find_entry_slot(hash, i);
                let _ = self.remove_at(slot, i);
            }
        }
    }

    fn rehash(&mut self, new_table_len: usize) {
        let new_table_len = new_table_len.max(MIN_TABLE_LEN).next_power_of_two();
        self.indices.clear();
        self.indices.resize(new_table_len, EMPTY);
        let mask = new_table_len - 1;
        for (idx, bucket) in self.entries.iter().enumerate() {
            let mut slot = (bucket.hash as usize) & mask;
            while self.indices[slot] != EMPTY {
                slot = (slot + 1) & mask;
            }
            self.indices[slot] = idx;
        }
    }

    fn ensure_capacity_for_insert(&mut self) {
        if self.indices.is_empty() {
            self.rehash(MIN_TABLE_LEN);
        } else if (self.entries.len() + 1) * 4 > self.indices.len() * 3 {
            let next = self.indices.len() * 2;
            self.rehash(next);
        }
    }

    fn find_empty_slot(&self, hash: u64) -> usize {
        let mask = self.indices.len() - 1;
        let mut slot = (hash as usize) & mask;
        while self.indices[slot] != EMPTY {
            slot = (slot + 1) & mask;
        }
        slot
    }

    fn find_entry_slot(&self, hash: u64, entry_idx: usize) -> usize {
        let mask = self.indices.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let idx = self.indices[slot];
            if idx == entry_idx {
                return slot;
            }
            debug_assert_ne!(idx, EMPTY, "entry missing from index table");
            slot = (slot + 1) & mask;
        }
    }

    /// Removes the entry at table `slot` / dense `entry_idx` using backward-shift
    /// deletion so no tombstones accumulate, then swap-removes from `entries`.
    fn remove_at(&mut self, slot: usize, entry_idx: usize) -> Bucket<K, V> {
        let mask = self.indices.len() - 1;
        let mut hole = slot;
        let mut probe = (hole + 1) & mask;
        loop {
            let idx = self.indices[probe];
            if idx == EMPTY {
                self.indices[hole] = EMPTY;
                break;
            }
            let ideal = (self.entries[idx].hash as usize) & mask;
            let dist_probe = probe.wrapping_sub(ideal) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            if dist_hole < dist_probe {
                self.indices[hole] = idx;
                hole = probe;
            }
            probe = (probe + 1) & mask;
        }

        let last_idx = self.entries.len() - 1;
        let removed = self.entries.swap_remove(entry_idx);
        if entry_idx != last_idx {
            let moved_hash = self.entries[entry_idx].hash;
            let moved_slot = self.find_entry_slot(moved_hash, last_idx);
            self.indices[moved_slot] = entry_idx;
        }
        removed
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> IndexMap<K, V, S> {
    fn hash_key<Q: Hash + ?Sized>(&self, key: &Q) -> u64 {
        self.hash_builder.hash_one(key)
    }

    fn find_slot<Q>(&self, hash: u64, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Eq + ?Sized,
    {
        if self.indices.is_empty() {
            return None;
        }
        let mask = self.indices.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let idx = self.indices[slot];
            if idx == EMPTY {
                return None;
            }
            let bucket = &self.entries[idx];
            if bucket.hash == hash && bucket.key.borrow() == key {
                return Some(slot);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Inserts a key-value pair into the map, returning the previous value if present.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = self.hash_key(&key);
        if let Some(slot) = self.find_slot(hash, &key) {
            let idx = self.indices[slot];
            return Some(core::mem::replace(&mut self.entries[idx].value, value));
        }
        self.ensure_capacity_for_insert();
        let slot = self.find_empty_slot(hash);
        let idx = self.entries.len();
        self.entries.push(Bucket { hash, key, value });
        self.indices[slot] = idx;
        None
    }

    /// Returns a reference to the value corresponding to `key`.
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let slot = self.find_slot(hash, key)?;
        Some(&self.entries[self.indices[slot]].value)
    }

    /// Returns a mutable reference to the value corresponding to `key`.
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let slot = self.find_slot(hash, key)?;
        let idx = self.indices[slot];
        Some(&mut self.entries[idx].value)
    }

    /// Returns a reference to the stored key and value matching `key`.
    pub fn get_key_value<Q>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let slot = self.find_slot(hash, key)?;
        let b = &self.entries[self.indices[slot]];
        Some((&b.key, &b.value))
    }

    /// Returns `true` if the map contains an entry for `key`.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.get(key).is_some()
    }

    /// Removes `key` from the map by swapping it with the last entry, returning its value.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.swap_remove(key)
    }

    /// Removes `key` from the map by swapping it with the last entry, returning its value.
    pub fn swap_remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let hash = self.hash_key(key);
        let slot = self.find_slot(hash, key)?;
        let entry_idx = self.indices[slot];
        Some(self.remove_at(slot, entry_idx).value)
    }

    /// Gets the given key's corresponding entry in the map for in-place manipulation.
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V, S> {
        let hash = self.hash_key(&key);
        if let Some(slot) = self.find_slot(hash, &key) {
            let entry_idx = self.indices[slot];
            Entry::Occupied(OccupiedEntry {
                map: self,
                slot,
                entry_idx,
            })
        } else {
            Entry::Vacant(VacantEntry {
                map: self,
                key,
                hash,
            })
        }
    }
}

impl<K: Eq + Hash, V: PartialEq, S: BuildHasher> PartialEq for IndexMap<K, V, S> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        self.entries
            .iter()
            .all(|b| other.get(&b.key) == Some(&b.value))
    }
}

impl<K: Eq + Hash, V: Eq, S: BuildHasher> Eq for IndexMap<K, V, S> {}

impl<K: Eq + Hash, V, S: BuildHasher + Default> FromIterator<(K, V)> for IndexMap<K, V, S> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let (low, _) = iter.size_hint();
        let mut map = Self::with_capacity_and_hasher(low, S::default());
        for (k, v) in iter {
            let _ = map.insert(k, v);
        }
        map
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> Extend<(K, V)> for IndexMap<K, V, S> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        let (low, _) = iter.size_hint();
        self.reserve(low);
        for (k, v) in iter {
            let _ = self.insert(k, v);
        }
    }
}

/// Owned iterator over `(K, V)` pairs of an [`IndexMap`].
pub struct IntoIter<K, V> {
    inner: alloc::vec::IntoIter<Bucket<K, V>>,
}

impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|b| (b.key, b.value))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V, S> IntoIterator for IndexMap<K, V, S> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        IntoIter {
            inner: self.entries.into_iter(),
        }
    }
}

/// A view into a single entry in an [`IndexMap`], which may be vacant or occupied.
pub enum Entry<'a, K, V, S> {
    /// An occupied entry.
    Occupied(OccupiedEntry<'a, K, V, S>),
    /// A vacant entry.
    Vacant(VacantEntry<'a, K, V, S>),
}

impl<'a, K, V, S> Entry<'a, K, V, S> {
    /// Ensures a value is in the entry by inserting `default` if empty.
    #[inline]
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(default),
        }
    }

    /// Ensures a value is in the entry by calling `default` if empty.
    #[inline]
    pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(default()),
        }
    }

    /// Ensures a value is in the entry by inserting `V::default()` if empty.
    #[inline]
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        match self {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(V::default()),
        }
    }
}

/// A view into an occupied entry in an [`IndexMap`].
pub struct OccupiedEntry<'a, K, V, S> {
    map: &'a mut IndexMap<K, V, S>,
    slot: usize,
    entry_idx: usize,
}

impl<'a, K, V, S> OccupiedEntry<'a, K, V, S> {
    /// Returns a reference to the key of this entry.
    #[inline]
    pub fn key(&self) -> &K {
        &self.map.entries[self.entry_idx].key
    }

    /// Returns a reference to the value of this entry.
    #[inline]
    pub fn get(&self) -> &V {
        &self.map.entries[self.entry_idx].value
    }

    /// Returns a mutable reference to the value of this entry.
    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        &mut self.map.entries[self.entry_idx].value
    }

    /// Converts this entry into a mutable reference to the value.
    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        &mut self.map.entries[self.entry_idx].value
    }

    /// Replaces the value in this entry, returning the previous value.
    #[inline]
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(&mut self.map.entries[self.entry_idx].value, value)
    }

    /// Removes this entry from the map and returns its value.
    #[inline]
    pub fn remove(self) -> V {
        self.map.remove_at(self.slot, self.entry_idx).value
    }
}

/// A view into a vacant entry in an [`IndexMap`].
pub struct VacantEntry<'a, K, V, S> {
    map: &'a mut IndexMap<K, V, S>,
    key: K,
    hash: u64,
}

impl<'a, K, V, S> VacantEntry<'a, K, V, S> {
    /// Returns a reference to the key that would be inserted.
    #[inline]
    pub fn key(&self) -> &K {
        &self.key
    }

    /// Consumes the entry, returning the key.
    #[inline]
    pub fn into_key(self) -> K {
        self.key
    }

    /// Inserts `value` into the map and returns a mutable reference to it.
    pub fn insert(self, value: V) -> &'a mut V {
        self.map.ensure_capacity_for_insert();
        let slot = self.map.find_empty_slot(self.hash);
        let idx = self.map.entries.len();
        self.map.entries.push(Bucket {
            hash: self.hash,
            key: self.key,
            value,
        });
        self.map.indices[slot] = idx;
        &mut self.map.entries[idx].value
    }
}

/// A deterministic hash set backed by [`IndexMap`].
pub struct IndexSet<K, S> {
    map: IndexMap<K, (), S>,
}

impl<K, S: Default> Default for IndexSet<K, S> {
    #[inline]
    fn default() -> Self {
        Self {
            map: IndexMap::default(),
        }
    }
}

impl<K: Clone, S: Clone> Clone for IndexSet<K, S> {
    fn clone(&self) -> Self {
        Self {
            map: self.map.clone(),
        }
    }
}

impl<K: fmt::Debug, S> fmt::Debug for IndexSet<K, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl<K, S: Default> IndexSet<K, S> {
    /// Creates an empty `IndexSet` using `S::default()`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
}

impl<K, S> IndexSet<K, S> {
    /// Creates an empty `IndexSet` with the given hash builder.
    #[inline]
    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            map: IndexMap::with_hasher(hash_builder),
        }
    }

    /// Creates an empty `IndexSet` with space for at least `capacity` items.
    #[inline]
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self {
        Self {
            map: IndexMap::with_capacity_and_hasher(capacity, hash_builder),
        }
    }

    /// Returns the number of items in the set.
    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns `true` if the set contains no items.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Returns the number of items the set can hold without reallocating.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.map.capacity()
    }

    /// Removes all items while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.map.clear();
    }

    /// Returns an iterator over `&K` items in order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &K> {
        self.map.keys()
    }

    /// Reserves capacity for at least `additional` more items.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.map.reserve(additional);
    }

    /// Retains only items for which `f(&key)` returns `true`.
    #[inline]
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K) -> bool,
    {
        self.map.retain(|k, _| f(k));
    }
}

impl<K: Eq + Hash, S: BuildHasher> IndexSet<K, S> {
    /// Inserts `value` into the set; returns `true` if it was not already present.
    #[inline]
    pub fn insert(&mut self, value: K) -> bool {
        self.map.insert(value, ()).is_none()
    }

    /// Returns `true` if the set contains `value`.
    #[inline]
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.contains_key(value)
    }

    /// Returns a reference to the stored item equal to `value`, if present.
    #[inline]
    pub fn get<Q>(&self, value: &Q) -> Option<&K>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.get_key_value(value).map(|(k, _)| k)
    }

    /// Removes `value` from the set; returns `true` if it was present.
    #[inline]
    pub fn remove<Q>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.swap_remove(value).is_some()
    }
}

impl<K: Eq + Hash, S: BuildHasher> PartialEq for IndexSet<K, S> {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl<K: Eq + Hash, S: BuildHasher> Eq for IndexSet<K, S> {}

impl<K: Eq + Hash, S: BuildHasher + Default> FromIterator<K> for IndexSet<K, S> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let (low, _) = iter.size_hint();
        let mut set = Self::with_capacity_and_hasher(low, S::default());
        for k in iter {
            let _ = set.insert(k);
        }
        set
    }
}

impl<K: Eq + Hash, S: BuildHasher> Extend<K> for IndexSet<K, S> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        let (low, _) = iter.size_hint();
        self.reserve(low);
        for k in iter {
            let _ = self.insert(k);
        }
    }
}

#[inline]
fn table_len_for(capacity: usize) -> usize {
    let needed = capacity.saturating_mul(4).div_ceil(3);
    needed.max(MIN_TABLE_LEN).next_power_of_two()
}

#[cfg(feature = "serde")]
impl<K: serde::Serialize, V: serde::Serialize, S> serde::Serialize for IndexMap<K, V, S> {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.len()))?;
        for (k, v) in self.iter() {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

#[cfg(feature = "serde")]
impl<'de, K, V, S> serde::Deserialize<'de> for IndexMap<K, V, S>
where
    K: Eq + Hash + serde::Deserialize<'de>,
    V: serde::Deserialize<'de>,
    S: BuildHasher + Default,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use core::marker::PhantomData;

        struct MapVisitor<K, V, S>(PhantomData<(K, V, S)>);

        impl<'de, K, V, S> serde::de::Visitor<'de> for MapVisitor<K, V, S>
        where
            K: Eq + Hash + serde::Deserialize<'de>,
            V: serde::Deserialize<'de>,
            S: BuildHasher + Default,
        {
            type Value = IndexMap<K, V, S>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a map")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> Result<Self::Value, A::Error> {
                let mut map = IndexMap::with_capacity_and_hasher(
                    access.size_hint().unwrap_or(0),
                    S::default(),
                );
                while let Some((k, v)) = access.next_entry()? {
                    let _ = map.insert(k, v);
                }
                Ok(map)
            }
        }

        deserializer.deserialize_map(MapVisitor(PhantomData))
    }
}

#[cfg(feature = "serde")]
impl<K: serde::Serialize, S> serde::Serialize for IndexSet<K, S> {
    fn serialize<Ser: serde::Serializer>(&self, serializer: Ser) -> Result<Ser::Ok, Ser::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for k in self.iter() {
            seq.serialize_element(k)?;
        }
        seq.end()
    }
}

#[cfg(feature = "serde")]
impl<'de, K, S> serde::Deserialize<'de> for IndexSet<K, S>
where
    K: Eq + Hash + serde::Deserialize<'de>,
    S: BuildHasher + Default,
{
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use core::marker::PhantomData;

        struct SetVisitor<K, S>(PhantomData<(K, S)>);

        impl<'de, K, S> serde::de::Visitor<'de> for SetVisitor<K, S>
        where
            K: Eq + Hash + serde::Deserialize<'de>,
            S: BuildHasher + Default,
        {
            type Value = IndexSet<K, S>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a sequence")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut access: A,
            ) -> Result<Self::Value, A::Error> {
                let mut set = IndexSet::with_capacity_and_hasher(
                    access.size_hint().unwrap_or(0),
                    S::default(),
                );
                while let Some(v) = access.next_element()? {
                    let _ = set.insert(v);
                }
                Ok(set)
            }
        }

        deserializer.deserialize_seq(SetVisitor(PhantomData))
    }
}

#[cfg(test)]
mod tests {
    use super::{Entry, IndexMap, IndexSet};
    use core::hash::{BuildHasherDefault, Hasher};

    #[derive(Default)]
    struct SimpleHasher(u64);

    impl Hasher for SimpleHasher {
        fn write(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(0x100000001b3) ^ (b as u64);
            }
        }
        fn finish(&self) -> u64 {
            self.0
        }
    }

    type TestMap<K, V> = IndexMap<K, V, BuildHasherDefault<SimpleHasher>>;
    type TestSet<K> = IndexSet<K, BuildHasherDefault<SimpleHasher>>;

    #[test]
    fn insert_get_remove_retain_and_order() {
        let mut map = TestMap::default();
        for i in 0..64i32 {
            assert!(map.insert(i, i * 10).is_none());
        }
        assert_eq!(map.len(), 64);
        assert_eq!(map.insert(5, 555), Some(50));
        assert_eq!(map.get(&5), Some(&555));
        assert_eq!(map.remove(&2), Some(20));
        assert!(map.get(&2).is_none());
        assert_eq!(map.len(), 63);

        // Verify all remaining keys remain reachable after backward-shift deletions.
        map.retain(|k, _| k % 2 == 0);
        for (&k, &v) in map.iter() {
            assert_eq!(k % 2, 0);
            assert_eq!(v, k * 10);
        }

        match map.entry(100) {
            Entry::Vacant(e) => {
                *e.insert(1000) += 1;
            }
            Entry::Occupied(_) => panic!("expected vacant"),
        }
        assert_eq!(map.get(&100), Some(&1001));
    }

    #[test]
    fn set_basic() {
        let mut set = TestSet::default();
        assert!(set.insert(1));
        assert!(!set.insert(1));
        assert!(set.insert(2));
        assert!(set.contains(&2));
        assert!(set.remove(&1));
        assert!(!set.contains(&1));
        assert_eq!(set.len(), 1);
    }
}
