// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-name.md, section "ffi.rs"
// ============================================================================
//! The C API: names and paths on a `mid_ecs` world handle. Entities cross the
//! boundary as the numbers `mid_ecs` already uses; only `mid_name_resolve` and
//! `mid_name_path_of` deal in paths, and they use the text form.
//!
//! The C side cannot register types, so these functions work on [`Name`]
//! directly and need no registry. A program links this library alone: it
//! carries `mid_ecs`'s C functions with it.
#![allow(unsafe_code)]

use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use mid_ecs::ffi::{MidEcsStatus, MidEcsWorld};
use mid_ecs::Entity;

use crate::name::NameError;
use crate::path::EntityPath;
use crate::world::WorldNames;

fn guard(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(MidEcsStatus::InternalPanic as i32)
}

/// Copies `text` and a NUL into `out_buf` and returns the length without the
/// NUL. A NULL `out_buf` only measures. Nothing is written when the buffer is
/// too small.
///
/// # Safety
/// `out_buf` is NULL or valid for `capacity` bytes.
unsafe fn write_text(text: &str, out_buf: *mut c_char, capacity: usize) -> i32 {
    let bytes = text.as_bytes();
    let Ok(length) = i32::try_from(bytes.len()) else {
        return MidEcsStatus::InvalidArgument as i32;
    };
    if out_buf.is_null() {
        return length;
    }
    if bytes.len() >= capacity {
        return MidEcsStatus::BufferTooSmall as i32;
    }
    // SAFETY: `out_buf` holds `capacity` bytes, more than `bytes.len()`.
    let out = unsafe { slice::from_raw_parts_mut(out_buf.cast::<u8>(), bytes.len() + 1) };
    out[..bytes.len()].copy_from_slice(bytes);
    out[bytes.len()] = 0;
    length
}

/// Gives `entity` the name `name`, replacing any it had.
///
/// Returns `Ok` (0), or a negative `MidEcsStatus`: `NullPointer` (null `world`
/// or `name`), `InvalidArgument` (`name` is not UTF-8, or is empty), `NotAlive`.
/// Nothing changes on error.
///
/// # Safety
/// `world` must be a live handle from `mid_ecs_world_new`, and `name` a
/// NUL-terminated string. No other thread may use `world` during the call.
#[no_mangle]
pub unsafe extern "C" fn mid_name_set(
    world: *mut MidEcsWorld,
    entity: u64,
    name: *const c_char,
) -> i32 {
    if world.is_null() || name.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        // SAFETY: `name` is NUL-terminated.
        let Ok(name) = unsafe { CStr::from_ptr(name) }.to_str() else {
            return MidEcsStatus::InvalidArgument as i32;
        };
        match world.set_name(Entity::from_ffi(entity), name) {
            Ok(()) => MidEcsStatus::Ok as i32,
            Err(NameError::Empty) => MidEcsStatus::InvalidArgument as i32,
            Err(NameError::NotAlive) => MidEcsStatus::NotAlive as i32,
        }
    })
}

/// Copies the name of `entity` and a NUL into `out_buf`. A NULL `out_buf`
/// returns the length, without the NUL, so a caller can size a buffer first.
///
/// Returns the length in bytes, or a negative `MidEcsStatus`: `NullPointer`
/// (null `world`), `NotAlive`, `NotFound` (the entity has no name),
/// `BufferTooSmall` (`out_buf_capacity` is less than length + 1; nothing is
/// written). A name set from Rust may contain a NUL byte, which a C string
/// cannot tell from its end; the length is still the full one.
///
/// # Safety
/// `world` must be a live handle. If `out_buf` is non-null it must be valid
/// for `out_buf_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_name_get(
    world: *const MidEcsWorld,
    entity: u64,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    if world.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        let entity = Entity::from_ffi(entity);
        if !world.is_alive(entity) {
            return MidEcsStatus::NotAlive as i32;
        }
        let Some(name) = world.name_of(entity) else {
            return MidEcsStatus::NotFound as i32;
        };
        // SAFETY: the caller guarantees `out_buf` for `out_buf_capacity` bytes.
        unsafe { write_text(name, out_buf, out_buf_capacity) }
    })
}

/// Takes the name off `entity`.
///
/// Returns `Ok` (0), or a negative `MidEcsStatus`: `NullPointer`, `NotAlive`,
/// `NotFound` (the entity had no name).
///
/// # Safety
/// `world` must be a live handle that no other thread is using.
#[no_mangle]
pub unsafe extern "C" fn mid_name_remove(world: *mut MidEcsWorld, entity: u64) -> i32 {
    if world.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        let entity = Entity::from_ffi(entity);
        if !world.is_alive(entity) {
            return MidEcsStatus::NotAlive as i32;
        }
        if world.remove_name(entity) {
            MidEcsStatus::Ok as i32
        } else {
            MidEcsStatus::NotFound as i32
        }
    })
}

/// Finds the entity at `path` (the text form, segments joined by `/`, see
/// `EntityPath`) from the root entities and writes its number to
/// `*out_entity`.
///
/// Returns `Ok` (0), or a negative `MidEcsStatus`: `NullPointer` (null
/// `world`, `path` or `out_entity`), `InvalidArgument` (`path` is not UTF-8, is
/// empty, or has an empty segment: a leading, trailing or doubled `/`),
/// `NotFound` (nothing matches). `*out_entity` is written only on `Ok`. A name
/// that contains `/` cannot be reached this way.
///
/// # Safety
/// `world` must be a live handle. `path` must be a NUL-terminated string and
/// `out_entity` valid for one `uint64_t`.
#[no_mangle]
pub unsafe extern "C" fn mid_name_resolve(
    world: *const MidEcsWorld,
    path: *const c_char,
    out_entity: *mut u64,
) -> i32 {
    if world.is_null() || path.is_null() || out_entity.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        // SAFETY: `path` is NUL-terminated.
        let Ok(text) = unsafe { CStr::from_ptr(path) }.to_str() else {
            return MidEcsStatus::InvalidArgument as i32;
        };
        let Ok(path) = EntityPath::parse(text) else {
            return MidEcsStatus::InvalidArgument as i32;
        };
        match world.find_by_path(&path) {
            Some(entity) => {
                // SAFETY: `out_entity` is valid for one `u64`.
                unsafe { *out_entity = entity.as_ffi() };
                MidEcsStatus::Ok as i32
            }
            None => MidEcsStatus::NotFound as i32,
        }
    })
}

/// Copies the path of `entity` (the text form) and a NUL into `out_buf`. A
/// NULL `out_buf` returns the length, without the NUL.
///
/// Returns the length in bytes, or a negative `MidEcsStatus`: `NullPointer`
/// (null `world`), `NotAlive`, `NotFound` (the entity or an ancestor has no
/// name), `InvalidArgument` (a name on the path contains `/`, which the text
/// form cannot say), `BufferTooSmall` (nothing is written).
///
/// Resolving the result gives `entity` back when every name on the chain is
/// unique at its level; see `WorldNames::path_of`.
///
/// # Safety
/// `world` must be a live handle. If `out_buf` is non-null it must be valid
/// for `out_buf_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_name_path_of(
    world: *const MidEcsWorld,
    entity: u64,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    if world.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        let entity = Entity::from_ffi(entity);
        if !world.is_alive(entity) {
            return MidEcsStatus::NotAlive as i32;
        }
        let Some(path) = world.path_of(entity) else {
            return MidEcsStatus::NotFound as i32;
        };
        if !path.has_text_form() {
            return MidEcsStatus::InvalidArgument as i32;
        }
        // SAFETY: the caller guarantees `out_buf` for `out_buf_capacity` bytes.
        unsafe { write_text(&path.to_string(), out_buf, out_buf_capacity) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mid_ecs::ffi::{
        mid_ecs_world_despawn, mid_ecs_world_free, mid_ecs_world_new, mid_ecs_world_set_parent,
        mid_ecs_world_spawn,
    };
    use std::ffi::CString;
    use std::ptr;

    const OK: i32 = MidEcsStatus::Ok as i32;
    const NULL: i32 = MidEcsStatus::NullPointer as i32;
    const NOT_ALIVE: i32 = MidEcsStatus::NotAlive as i32;
    const NOT_FOUND: i32 = MidEcsStatus::NotFound as i32;
    const TOO_SMALL: i32 = MidEcsStatus::BufferTooSmall as i32;
    const INVALID: i32 = MidEcsStatus::InvalidArgument as i32;

    struct Handle(*mut MidEcsWorld);

    impl Handle {
        fn new() -> Self {
            Self(mid_ecs_world_new())
        }

        fn spawn(&self) -> u64 {
            // SAFETY: the handle is live.
            unsafe { mid_ecs_world_spawn(self.0) }
        }

        fn parent(&self, child: u64, parent: u64) {
            // SAFETY: the handle is live.
            let code = unsafe { mid_ecs_world_set_parent(self.0, child, parent) };
            assert_eq!(code, OK);
        }

        fn set(&self, entity: u64, name: &str) -> i32 {
            let name = CString::new(name).unwrap();
            // SAFETY: a live handle and a NUL-terminated string.
            unsafe { mid_name_set(self.0, entity, name.as_ptr()) }
        }

        fn get(&self, entity: u64) -> Result<String, i32> {
            // SAFETY: a live handle; NULL only measures.
            let length = unsafe { mid_name_get(self.0, entity, ptr::null_mut(), 0) };
            if length < 0 {
                return Err(length);
            }
            let mut out = vec![b'#'; length as usize + 1];
            // SAFETY: `out` holds `length + 1` bytes.
            let status =
                unsafe { mid_name_get(self.0, entity, out.as_mut_ptr().cast(), out.len()) };
            assert_eq!(status, length);
            assert_eq!(out[length as usize], 0);
            Ok(String::from_utf8(out[..length as usize].to_vec()).unwrap())
        }

        fn resolve(&self, path: &str) -> Result<u64, i32> {
            let path = CString::new(path).unwrap();
            let mut out = 0xdead_u64;
            // SAFETY: a live handle, a NUL-terminated string and a valid slot.
            let status = unsafe { mid_name_resolve(self.0, path.as_ptr(), &mut out) };
            if status == OK {
                Ok(out)
            } else {
                assert_eq!(out, 0xdead, "written only on success");
                Err(status)
            }
        }

        fn path_of(&self, entity: u64) -> Result<String, i32> {
            // SAFETY: a live handle; NULL only measures.
            let length = unsafe { mid_name_path_of(self.0, entity, ptr::null_mut(), 0) };
            if length < 0 {
                return Err(length);
            }
            let mut out = vec![b'#'; length as usize + 1];
            // SAFETY: `out` holds `length + 1` bytes.
            let status =
                unsafe { mid_name_path_of(self.0, entity, out.as_mut_ptr().cast(), out.len()) };
            assert_eq!(status, length);
            Ok(String::from_utf8(out[..length as usize].to_vec()).unwrap())
        }
    }

    impl Drop for Handle {
        fn drop(&mut self) {
            // SAFETY: freed once.
            unsafe { mid_ecs_world_free(self.0) };
        }
    }

    #[test]
    fn set_get_and_remove_round_trip() {
        let h = Handle::new();
        let e = h.spawn();
        assert_eq!(h.get(e), Err(NOT_FOUND));
        assert_eq!(h.set(e, "Arm"), OK);
        assert_eq!(h.get(e).unwrap(), "Arm");
        assert_eq!(h.set(e, "Leg"), OK);
        assert_eq!(h.get(e).unwrap(), "Leg");
        // SAFETY: a live handle.
        assert_eq!(unsafe { mid_name_remove(h.0, e) }, OK);
        // SAFETY: a live handle.
        assert_eq!(unsafe { mid_name_remove(h.0, e) }, NOT_FOUND);
        assert_eq!(h.get(e), Err(NOT_FOUND));
    }

    #[test]
    fn an_empty_name_is_refused_and_changes_nothing() {
        let h = Handle::new();
        let e = h.spawn();
        assert_eq!(h.set(e, "Arm"), OK);
        assert_eq!(h.set(e, ""), INVALID);
        assert_eq!(h.get(e).unwrap(), "Arm");
    }

    #[test]
    fn a_name_that_is_not_utf8_is_refused() {
        let h = Handle::new();
        let e = h.spawn();
        let bad = CString::new(vec![0xff, 0xfe]).unwrap();
        // SAFETY: a live handle and a NUL-terminated string.
        assert_eq!(unsafe { mid_name_set(h.0, e, bad.as_ptr()) }, INVALID);
        assert_eq!(h.get(e), Err(NOT_FOUND));
    }

    #[test]
    fn a_dead_entity_is_reported_by_every_call() {
        let h = Handle::new();
        let e = h.spawn();
        assert_eq!(h.set(e, "Arm"), OK);
        // SAFETY: a live handle.
        assert_eq!(unsafe { mid_ecs_world_despawn(h.0, e) }, OK);
        assert_eq!(h.set(e, "x"), NOT_ALIVE);
        assert_eq!(h.get(e), Err(NOT_ALIVE));
        // SAFETY: a live handle, and an entity that is gone.
        assert_eq!(unsafe { mid_name_remove(h.0, e) }, NOT_ALIVE);
        assert_eq!(h.path_of(e), Err(NOT_ALIVE));
        assert_eq!(h.resolve("Arm"), Err(NOT_FOUND), "the name went with it");
    }

    #[test]
    fn a_small_buffer_gets_nothing_and_a_null_one_measures() {
        let h = Handle::new();
        let e = h.spawn();
        assert_eq!(h.set(e, "Arm"), OK);
        let mut out = [b'#' as c_char; 4];
        // SAFETY: a live handle and `out` valid for 3 bytes.
        let code = unsafe { mid_name_get(h.0, e, out.as_mut_ptr(), 3) };
        assert_eq!(code, TOO_SMALL);
        assert!(out.iter().all(|&b| b == b'#' as c_char), "nothing written");
        // SAFETY: a live handle and `out` valid for 4 bytes.
        assert_eq!(unsafe { mid_name_get(h.0, e, out.as_mut_ptr(), 4) }, 3);
        // SAFETY: a live handle; a null buffer of length 0 only measures.
        assert_eq!(unsafe { mid_name_get(h.0, e, ptr::null_mut(), 0) }, 3);
    }

    #[test]
    fn paths_resolve_and_come_back() {
        let h = Handle::new();
        let (player, arm, hand) = (h.spawn(), h.spawn(), h.spawn());
        h.set(player, "Player");
        h.set(arm, "Arm");
        h.set(hand, "Hand");
        h.parent(arm, player);
        h.parent(hand, arm);
        assert_eq!(h.resolve("Player").unwrap(), player);
        assert_eq!(h.resolve("Player/Arm").unwrap(), arm);
        assert_eq!(h.resolve("Player/Arm/Hand").unwrap(), hand);
        assert_eq!(h.resolve("Arm"), Err(NOT_FOUND), "Arm is not a root");
        assert_eq!(h.resolve("Player/Hand"), Err(NOT_FOUND));
        assert_eq!(h.path_of(hand).unwrap(), "Player/Arm/Hand");
        assert_eq!(h.path_of(player).unwrap(), "Player");
    }

    #[test]
    fn a_bad_path_is_invalid_and_an_unnamed_ancestor_is_not_found() {
        let h = Handle::new();
        let (a, b) = (h.spawn(), h.spawn());
        h.set(b, "B");
        h.parent(b, a);
        for bad in ["", "/", "/A", "A/", "A//B"] {
            assert_eq!(h.resolve(bad), Err(INVALID), "{bad:?}");
        }
        assert_eq!(h.path_of(b), Err(NOT_FOUND), "the parent has no name");
    }

    #[test]
    fn a_slash_in_a_name_has_no_text_form() {
        let h = Handle::new();
        let e = h.spawn();
        h.set(e, "a/b");
        assert_eq!(h.get(e).unwrap(), "a/b");
        assert_eq!(h.path_of(e), Err(INVALID));
        assert_eq!(h.resolve("a/b"), Err(NOT_FOUND));
    }

    #[test]
    fn null_pointers_are_refused() {
        let h = Handle::new();
        let e = h.spawn();
        let text = CString::new("x").unwrap();
        let mut out = 0u64;
        // SAFETY: NULL is a documented input; the other pointers are live.
        unsafe {
            assert_eq!(mid_name_set(ptr::null_mut(), e, text.as_ptr()), NULL);
            assert_eq!(mid_name_set(h.0, e, ptr::null()), NULL);
            assert_eq!(mid_name_get(ptr::null(), e, ptr::null_mut(), 0), NULL);
            assert_eq!(mid_name_remove(ptr::null_mut(), e), NULL);
            assert_eq!(mid_name_resolve(ptr::null(), text.as_ptr(), &mut out), NULL);
            assert_eq!(mid_name_resolve(h.0, ptr::null(), &mut out), NULL);
            assert_eq!(mid_name_resolve(h.0, text.as_ptr(), ptr::null_mut()), NULL);
            assert_eq!(mid_name_path_of(ptr::null(), e, ptr::null_mut(), 0), NULL);
        }
    }
}
