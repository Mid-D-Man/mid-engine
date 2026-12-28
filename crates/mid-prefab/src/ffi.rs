// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "ffi.rs"
// ============================================================================
//! The C API: prefabs on a `mid_ecs` world handle, matched by
//! `ffi-smoke-test/mid_prefab.h`.
//!
//! The C side cannot register types. A world with no type registry is given one
//! with the engine's components, `Name` and [`PrefabMember`]; a registry that a
//! Rust host installed is used as it is. Prefabs live in the world's
//! [`PrefabLibrary`](crate::PrefabLibrary) and are named, not handed out as
//! pointers, so there is nothing to free.
#![allow(unsafe_code)]

use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use mid_ecs::ffi::{MidEcsStatus, MidEcsWorld};
use mid_ecs::reflect::register_core_components;
use mid_ecs::{Entity, World};
use mid_name::register_name;
use mid_reflect::TypeRegistry;

use crate::library::WorldPrefabs;
use crate::member::{register, PrefabMember};
use crate::prefab::{Prefab, PrefabError};

const OK: i32 = MidEcsStatus::Ok as i32;
const NULL_POINTER: i32 = MidEcsStatus::NullPointer as i32;
const NOT_ALIVE: i32 = MidEcsStatus::NotAlive as i32;
const NOT_FOUND: i32 = MidEcsStatus::NotFound as i32;
const BUFFER_TOO_SMALL: i32 = MidEcsStatus::BufferTooSmall as i32;
const INVALID: i32 = MidEcsStatus::InvalidArgument as i32;

fn guard(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(MidEcsStatus::InternalPanic as i32)
}

fn status(error: &PrefabError) -> i32 {
    match error {
        PrefabError::NoRegistry | PrefabError::NoSuchPrefab(_) => NOT_FOUND,
        PrefabError::NotAlive(_) => NOT_ALIVE,
        _ => INVALID,
    }
}

/// Copies `text` and a NUL into `out` and returns the length without the NUL.
/// A NULL `out` only measures. Nothing is written when it is too small.
///
/// # Safety
/// `out` is NULL or valid for `capacity` bytes.
unsafe fn write_text(text: &str, out: *mut c_char, capacity: usize) -> i32 {
    let bytes = text.as_bytes();
    let Ok(length) = i32::try_from(bytes.len()) else {
        return INVALID;
    };
    if out.is_null() {
        return length;
    }
    if bytes.len() >= capacity {
        return BUFFER_TOO_SMALL;
    }
    // SAFETY: `out` holds `capacity` bytes, more than `bytes.len()`.
    let out = unsafe { slice::from_raw_parts_mut(out.cast::<u8>(), bytes.len() + 1) };
    out[..bytes.len()].copy_from_slice(bytes);
    out[bytes.len()] = 0;
    length
}

/// Writes what `error` says into `out`, cut between characters if it does not
/// fit, and returns its status code.
///
/// # Safety
/// `out` is NULL or valid for `capacity` bytes.
unsafe fn report(error: &PrefabError, out: *mut c_char, capacity: usize) -> i32 {
    if !out.is_null() && capacity > 0 {
        let text = error.to_string();
        let mut end = text.len().min(capacity - 1);
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        // SAFETY: `out` holds `capacity` bytes, at least `end + 1`.
        let out = unsafe { slice::from_raw_parts_mut(out.cast::<u8>(), end + 1) };
        out[..end].copy_from_slice(&text.as_bytes()[..end]);
        out[end] = 0;
    }
    status(error)
}

/// # Safety
/// `text` is a NUL-terminated string that outlives the result.
unsafe fn read_text<'a>(text: *const c_char) -> Result<&'a str, i32> {
    // SAFETY: the caller's contract.
    unsafe { CStr::from_ptr(text) }
        .to_str()
        .map_err(|_| INVALID)
}

/// Gives the world the registry C callers get, if it has none.
fn ensure_types(world: &mut World) -> Result<(), PrefabError> {
    if world.type_registry().is_some() {
        return Ok(());
    }
    let mut registry = TypeRegistry::new();
    register_core_components(&mut registry)
        .and_then(|()| register_name(&mut registry))
        .and_then(|()| register(&mut registry))
        .map_err(|e| PrefabError::Invalid(e.to_string()))?;
    world.set_type_registry(registry);
    Ok(())
}

/// Reads `root` and everything below it into the prefab called `name`,
/// replacing any of that name. `*out_left_out`, if not NULL, gets the number of
/// components left out because the registry does not know them: from C, that is
/// every component C registered itself.
///
/// Returns `Ok` (0), or a negative `MidEcsStatus`: `NullPointer` (null `world`
/// or `name`), `NotAlive`, `InvalidArgument` (`name` is not UTF-8, or is
/// empty). `err` gets the reason as text.
///
/// # Safety
/// `world` must be a live handle no other thread is using, `name` a
/// NUL-terminated string, `out_left_out` NULL or writable, and `err` NULL or
/// valid for `err_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_capture(
    world: *mut MidEcsWorld,
    root: u64,
    name: *const c_char,
    out_left_out: *mut u32,
    err: *mut c_char,
    err_capacity: usize,
) -> i32 {
    if world.is_null() || name.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        // SAFETY: `name` is NUL-terminated.
        let name = match unsafe { read_text(name) } {
            Ok(name) => name,
            Err(code) => return code,
        };
        let captured =
            ensure_types(world).and_then(|()| world.capture_prefab(Entity::from_ffi(root), name));
        match captured {
            Ok(left_out) => {
                if !out_left_out.is_null() {
                    // SAFETY: not NULL, and writable by contract.
                    unsafe { *out_left_out = u32::try_from(left_out).unwrap_or(u32::MAX) };
                }
                OK
            }
            // SAFETY: `err` is as the caller promised.
            Err(error) => unsafe { report(&error, err, err_capacity) },
        }
    })
}

/// Spawns the prefab called `name`, its root as a child of `parent`, or with no
/// parent if `parent` is 0, and writes the root to `*out_root`.
///
/// Returns `Ok` (0), or a negative `MidEcsStatus`: `NullPointer` (null `world`,
/// `name` or `out_root`), `NotFound` (no such prefab), `NotAlive` (`parent`),
/// `InvalidArgument` (the prefab names a component or holds a value the
/// registry refuses). Nothing is spawned on an error, and `err` says why.
///
/// # Safety
/// As [`mid_prefab_capture`]; `out_root` must be writable.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_spawn(
    world: *mut MidEcsWorld,
    name: *const c_char,
    parent: u64,
    out_root: *mut u64,
    err: *mut c_char,
    err_capacity: usize,
) -> i32 {
    if world.is_null() || name.is_null() || out_root.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        // SAFETY: `name` is NUL-terminated.
        let name = match unsafe { read_text(name) } {
            Ok(name) => name,
            Err(code) => return code,
        };
        let parent = (parent != 0).then(|| Entity::from_ffi(parent));
        let spawned = ensure_types(world).and_then(|()| world.spawn_prefab(name, parent));
        match spawned {
            Ok(spawned) => {
                // SAFETY: not NULL, and writable by contract.
                unsafe { *out_root = spawned.root.as_ffi() };
                OK
            }
            // SAFETY: `err` is as the caller promised.
            Err(error) => unsafe { report(&error, err, err_capacity) },
        }
    })
}

/// Finds, in `root` and below, the entity spawned for the node `id`, and writes
/// it to `*out_entity`.
///
/// Returns `Ok` (0), or a negative `MidEcsStatus`: `NullPointer`,
/// `InvalidArgument` (`id` is not UTF-8), `NotAlive` (`root`), `NotFound`.
///
/// # Safety
/// `world` must be a live handle, `id` a NUL-terminated string and
/// `out_entity` writable.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_node(
    world: *const MidEcsWorld,
    root: u64,
    id: *const c_char,
    out_entity: *mut u64,
) -> i32 {
    if world.is_null() || id.is_null() || out_entity.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        // SAFETY: `id` is NUL-terminated.
        let id = match unsafe { read_text(id) } {
            Ok(id) => id,
            Err(code) => return code,
        };
        let root = Entity::from_ffi(root);
        if !world.is_alive(root) {
            return NOT_ALIVE;
        }
        let is_it = |&entity: &Entity| {
            world
                .get::<PrefabMember>(entity)
                .is_some_and(|member| member.node == id)
        };
        let found = std::iter::once(root)
            .chain(world.descendants(root))
            .find(is_it);
        match found {
            Some(entity) => {
                // SAFETY: not NULL, and writable by contract.
                unsafe { *out_entity = entity.as_ffi() };
                OK
            }
            None => NOT_FOUND,
        }
    })
}

/// Removes the prefab called `name`. Entities spawned from it stay.
///
/// Returns `Ok` (0), `NullPointer`, `InvalidArgument` (`name` is not UTF-8) or
/// `NotFound`.
///
/// # Safety
/// `world` must be a live handle no other thread is using, and `name` a
/// NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_remove(world: *mut MidEcsWorld, name: *const c_char) -> i32 {
    if world.is_null() || name.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        // SAFETY: `name` is NUL-terminated.
        let name = match unsafe { read_text(name) } {
            Ok(name) => name,
            Err(code) => return code,
        };
        if world.remove_prefab(name) {
            OK
        } else {
            NOT_FOUND
        }
    })
}

/// How many prefabs the world holds, or `NullPointer`.
///
/// # Safety
/// `world` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_count(world: *const MidEcsWorld) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        let count = world.prefabs().map_or(0, |library| library.len());
        i32::try_from(count).unwrap_or(i32::MAX)
    })
}

/// Copies the name of the prefab at `index`, in sorted order, and a NUL into
/// `out_buf`; a NULL `out_buf` returns the length.
///
/// Returns the length, or `NullPointer`, `NotFound` (`index` is past the end)
/// or `BufferTooSmall` (nothing is written).
///
/// # Safety
/// `world` must be a live handle, and `out_buf` NULL or valid for
/// `out_buf_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_name_at(
    world: *const MidEcsWorld,
    index: u32,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        let name = world
            .prefabs()
            .and_then(|library| library.names().nth(index as usize));
        match name {
            // SAFETY: the caller guarantees `out_buf`.
            Some(name) => unsafe { write_text(name, out_buf, out_buf_capacity) },
            None => NOT_FOUND,
        }
    })
}

/// The two text forms.
///
/// # Safety
/// As [`mid_prefab_to_mdix`].
unsafe fn text_of(
    world: *const MidEcsWorld,
    name: *const c_char,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
    form: fn(&Prefab) -> String,
) -> i32 {
    if world.is_null() || name.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        // SAFETY: `name` is NUL-terminated.
        let name = match unsafe { read_text(name) } {
            Ok(name) => name,
            Err(code) => return code,
        };
        match world.prefabs().and_then(|library| library.get(name)) {
            // SAFETY: the caller guarantees `out_buf`.
            Some(prefab) => unsafe { write_text(&form(prefab), out_buf, out_buf_capacity) },
            None => NOT_FOUND,
        }
    })
}

/// Copies the prefab called `name` as `.mdix` text, and a NUL, into `out_buf`;
/// a NULL `out_buf` returns the length. Needs no feature.
///
/// Returns the length, or `NullPointer`, `InvalidArgument` (`name` is not
/// UTF-8), `NotFound` or `BufferTooSmall` (nothing is written).
///
/// # Safety
/// `world` must be a live handle, `name` a NUL-terminated string and `out_buf`
/// NULL or valid for `out_buf_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_to_mdix(
    world: *const MidEcsWorld,
    name: *const c_char,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    // SAFETY: the same contract.
    unsafe { text_of(world, name, out_buf, out_buf_capacity, Prefab::to_mdix) }
}

/// [`mid_prefab_to_mdix`] as JSON.
///
/// # Safety
/// As [`mid_prefab_to_mdix`].
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_to_json(
    world: *const MidEcsWorld,
    name: *const c_char,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    // SAFETY: the same contract.
    unsafe { text_of(world, name, out_buf, out_buf_capacity, Prefab::to_json) }
}

/// Reading either form into the library.
///
/// # Safety
/// As [`mid_prefab_load_json`].
unsafe fn load(
    world: *mut MidEcsWorld,
    text: *const c_char,
    err: *mut c_char,
    err_capacity: usize,
    read: fn(&str) -> Result<Prefab, PrefabError>,
) -> i32 {
    if world.is_null() || text.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        // SAFETY: `text` is NUL-terminated.
        let text = match unsafe { read_text(text) } {
            Ok(text) => text,
            Err(code) => return code,
        };
        match read(text).and_then(|prefab| world.add_prefab(prefab)) {
            Ok(()) => OK,
            // SAFETY: `err` is as the caller promised.
            Err(error) => unsafe { report(&error, err, err_capacity) },
        }
    })
}

/// Reads a prefab from JSON into the library, replacing one of the same name.
///
/// Returns `Ok` (0), or `NullPointer`, or `InvalidArgument` with the reason in
/// `err`. Component names and values are checked when the prefab is spawned.
///
/// # Safety
/// `world` must be a live handle no other thread is using, `text` a
/// NUL-terminated string and `err` NULL or valid for `err_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_load_json(
    world: *mut MidEcsWorld,
    text: *const c_char,
    err: *mut c_char,
    err_capacity: usize,
) -> i32 {
    // SAFETY: the same contract.
    unsafe { load(world, text, err, err_capacity, Prefab::from_json) }
}

#[cfg(feature = "dixscript")]
fn read_mdix(text: &str) -> Result<Prefab, PrefabError> {
    Prefab::from_mdix(text)
}

#[cfg(not(feature = "dixscript"))]
fn read_mdix(_: &str) -> Result<Prefab, PrefabError> {
    Err(PrefabError::NotSupported(
        "reading .mdix without the `dixscript` feature",
    ))
}

/// [`mid_prefab_load_json`] for `.mdix` text. Always present; without the
/// `dixscript` feature it returns `InvalidArgument` and says so in `err`. Do
/// not give it text from a source you do not trust: DixScript follows
/// `@IMPORTS`.
///
/// # Safety
/// As [`mid_prefab_load_json`].
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_load_mdix(
    world: *mut MidEcsWorld,
    text: *const c_char,
    err: *mut c_char,
    err_capacity: usize,
) -> i32 {
    // SAFETY: the same contract.
    unsafe { load(world, text, err, err_capacity, read_mdix) }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;
    use std::ptr;

    use mid_name::WorldNames;

    use super::*;

    fn c(text: &str) -> CString {
        CString::new(text).unwrap()
    }

    /// A buffer as C would hand one in, read back as text.
    fn text(read: impl Fn(*mut c_char, usize) -> i32) -> Result<String, i32> {
        let length = read(ptr::null_mut(), 0);
        if length < 0 {
            return Err(length);
        }
        let mut buf = vec![0u8; length as usize + 1];
        assert_eq!(
            read(buf.as_mut_ptr().cast(), length as usize),
            BUFFER_TOO_SMALL
        );
        assert!(
            buf.iter().all(|&b| b == 0),
            "nothing written when too small"
        );
        assert_eq!(read(buf.as_mut_ptr().cast(), buf.len()), length);
        buf.pop();
        Ok(String::from_utf8(buf).unwrap())
    }

    #[test]
    fn capture_text_and_spawn_through_c() {
        let mut inner = World::new();
        let root = inner.spawn_named("Tank").unwrap();
        let gun = inner.spawn_named("Gun").unwrap();
        inner.set_parent(gun, root).unwrap();
        inner.insert(root, 5u8);
        let world = MidEcsWorld::from_world(inner);
        let (name, gun_id, none) = (c("tank"), c("Gun"), c("none"));
        // SAFETY: `world` is live until the free at the end, and every pointer
        // is to a value on this stack.
        unsafe {
            assert_eq!(mid_prefab_count(world), 0);
            let mut left_out = 9;
            let code = mid_prefab_capture(
                world,
                root.as_ffi(),
                name.as_ptr(),
                &mut left_out,
                ptr::null_mut(),
                0,
            );
            assert_eq!((code, left_out), (OK, 1));
            assert_eq!(mid_prefab_count(world), 1);
            let listed = text(|b, n| mid_prefab_name_at(world, 0, b, n));
            assert_eq!(listed.as_deref(), Ok("tank"));
            assert_eq!(mid_prefab_name_at(world, 1, ptr::null_mut(), 0), NOT_FOUND);

            let json = text(|b, n| mid_prefab_to_json(world, name.as_ptr(), b, n)).unwrap();
            let mdix = text(|b, n| mid_prefab_to_mdix(world, name.as_ptr(), b, n)).unwrap();
            assert!(mdix.contains("name = \"tank\""), "{mdix}");
            assert_eq!(
                text(|b, n| mid_prefab_to_json(world, none.as_ptr(), b, n)),
                Err(NOT_FOUND)
            );

            let mut spawned = 0;
            let mut err = [0 as c_char; 128];
            let code =
                mid_prefab_spawn(world, name.as_ptr(), 0, &mut spawned, err.as_mut_ptr(), 128);
            assert_eq!(code, OK);
            let mut barrel = 0;
            assert_eq!(
                mid_prefab_node(world, spawned, gun_id.as_ptr(), &mut barrel),
                OK
            );
            assert_ne!(barrel, gun.as_ffi());
            assert_eq!(
                mid_prefab_node(world, spawned, none.as_ptr(), &mut barrel),
                NOT_FOUND
            );
            assert_eq!(
                mid_prefab_node(world, 0, gun_id.as_ptr(), &mut barrel),
                NOT_ALIVE
            );

            assert_eq!(mid_prefab_remove(world, name.as_ptr()), OK);
            assert_eq!(mid_prefab_remove(world, name.as_ptr()), NOT_FOUND);
            assert_eq!(
                mid_prefab_spawn(world, name.as_ptr(), 0, &mut spawned, ptr::null_mut(), 0),
                NOT_FOUND
            );

            let json = c(&json);
            assert_eq!(
                mid_prefab_load_json(world, json.as_ptr(), ptr::null_mut(), 0),
                OK
            );
            let mdix = c(&mdix);
            let loaded = mid_prefab_load_mdix(world, mdix.as_ptr(), err.as_mut_ptr(), 128);
            if cfg!(feature = "dixscript") {
                assert_eq!(loaded, OK);
            } else {
                assert_eq!(loaded, INVALID);
                let why = CStr::from_ptr(err.as_ptr()).to_str().unwrap();
                assert!(why.contains("dixscript"), "{why}");
            }

            mid_ecs::ffi::mid_ecs_world_free(world);
        }
    }

    #[test]
    fn errors_are_codes_and_text_cut_to_fit() {
        let world = MidEcsWorld::from_world(World::new());
        let bad = c(r#"{"name":"é","nodes":[{"id":"a","components":[{"type":"é::é"}]}]}"#);
        let (name, empty, not_utf8) = (c("é"), c(""), CString::new(vec![0xff]).unwrap());
        // SAFETY: as above.
        unsafe {
            assert_eq!(
                mid_prefab_load_json(world, bad.as_ptr(), ptr::null_mut(), 0),
                OK
            );
            let mut root = 7;
            // Every capacity leaves valid UTF-8, a NUL, and the guard intact.
            for capacity in 1..80 {
                let mut err = [1u8; 81];
                let code = mid_prefab_spawn(
                    world,
                    name.as_ptr(),
                    0,
                    &mut root,
                    err.as_mut_ptr().cast(),
                    capacity,
                );
                assert_eq!(code, INVALID);
                let end = err.iter().position(|&b| b == 0).unwrap();
                assert!(end < capacity);
                std::str::from_utf8(&err[..end]).unwrap();
                assert!(err[capacity..].iter().all(|&b| b == 1), "{capacity}");
            }
            assert_eq!(root, 7, "nothing written on failure");

            let capture = |name: *const c_char, root| {
                mid_prefab_capture(world, root, name, ptr::null_mut(), ptr::null_mut(), 0)
            };
            assert_eq!(capture(name.as_ptr(), 0), NOT_ALIVE);
            assert_eq!(capture(not_utf8.as_ptr(), 0), INVALID);
            assert_eq!(capture(ptr::null(), 0), NULL_POINTER);
            let live = mid_ecs::ffi::mid_ecs_world_spawn(world);
            assert_eq!(capture(empty.as_ptr(), live), INVALID);

            assert_eq!(mid_prefab_count(ptr::null()), NULL_POINTER);
            assert_eq!(
                mid_prefab_remove(ptr::null_mut(), name.as_ptr()),
                NULL_POINTER
            );
            assert_eq!(
                mid_prefab_spawn(world, name.as_ptr(), 0, ptr::null_mut(), ptr::null_mut(), 0),
                NULL_POINTER
            );
            assert_eq!(
                mid_prefab_load_json(world, ptr::null(), ptr::null_mut(), 0),
                NULL_POINTER
            );

            mid_ecs::ffi::mid_ecs_world_free(world);
        }
    }
}
