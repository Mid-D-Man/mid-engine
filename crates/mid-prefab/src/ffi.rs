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
//! pointers, so there is nothing to free. A function that works on an instance
//! takes any entity of it.
#![allow(unsafe_code)]

use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use mid_ecs::ffi::{MidEcsStatus, MidEcsWorld};
use mid_ecs::reflect::register_core_components;
use mid_ecs::{Entity, World};
use mid_name::register_name;
use mid_reflect::{TypeRegistry, Value};

use crate::apply::ApplyTo;
use crate::instance::Scope;
use crate::library::WorldPrefabs;
use crate::member::{register, PrefabMember};
use crate::prefab::{Prefab, PrefabError};
use crate::resolve::Stale;
use crate::unpack::Unpack;

const OK: i32 = MidEcsStatus::Ok as i32;
const NULL_POINTER: i32 = MidEcsStatus::NullPointer as i32;
const NOT_ALIVE: i32 = MidEcsStatus::NotAlive as i32;
const NOT_FOUND: i32 = MidEcsStatus::NotFound as i32;
const BUFFER_TOO_SMALL: i32 = MidEcsStatus::BufferTooSmall as i32;
const INVALID: i32 = MidEcsStatus::InvalidArgument as i32;

/// The flag of [`mid_prefab_capture_with`].
const KEEP_LINKS: u32 = 1;
/// What an instance operation is about.
const SCOPE_INSTANCE: u32 = 0;
const SCOPE_ENTITY: u32 = 1;
const SCOPE_COMPONENT: u32 = 2;
/// Where [`mid_prefab_apply`] writes.
const APPLY_OWN: u32 = 0;
const APPLY_BASE: u32 = 1;
const APPLY_NESTED: u32 = 2;
/// How far [`mid_prefab_unpack`] goes.
const UNPACK_ONE_LEVEL: u32 = 0;
const UNPACK_COMPLETELY: u32 = 1;

fn guard(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(MidEcsStatus::InternalPanic as i32)
}

fn status(error: &PrefabError) -> i32 {
    match error {
        PrefabError::NoRegistry | PrefabError::NoSuchPrefab(_) | PrefabError::NotAnInstance(_) => {
            NOT_FOUND
        }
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
/// replacing any of that name. Placed prefabs are copied in. `*out_left_out`,
/// if not NULL, gets the number of components left out because the registry
/// does not know them: from C, that is every component C registered itself.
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
    // SAFETY: the same contract.
    unsafe { mid_prefab_capture_with(world, root, name, 0, out_left_out, err, err_capacity) }
}

/// [`mid_prefab_capture`] with `flags`. With `MID_PREFAB_KEEP_LINKS` a placed
/// prefab stays a link, and an instance as `root` makes a variant of its
/// prefab.
///
/// Returns as [`mid_prefab_capture`], with `InvalidArgument` also for a flag
/// that is not known or a prefab that would contain itself, and `NotFound` for
/// a placed prefab the world does not hold.
///
/// # Safety
/// As [`mid_prefab_capture`].
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_capture_with(
    world: *mut MidEcsWorld,
    root: u64,
    name: *const c_char,
    flags: u32,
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
        if flags & !KEEP_LINKS != 0 {
            return INVALID;
        }
        let root = Entity::from_ffi(root);
        let captured = ensure_types(world).and_then(|()| {
            if flags & KEEP_LINKS != 0 {
                world.capture_prefab_linked(root, name)
            } else {
                world.capture_prefab(root, name)
            }
        });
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

/// Turns on or off keeping, on each instance's root, what was spawned. It is off
/// until turned on. Only an instance spawned while it was on can be reverted,
/// applied, saved as a variant or compared with what was spawned.
///
/// Returns `Ok` (0) or `NullPointer`.
///
/// # Safety
/// `world` must be a live handle no other thread is using.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_set_recording(world: *mut MidEcsWorld, on: bool) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        world.set_prefab_recording(on);
        OK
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

/// The scope of an instance operation, from what C passes.
///
/// # Safety
/// `component` is NULL or a NUL-terminated string.
unsafe fn read_scope(
    world: &World,
    entity: u64,
    scope: u32,
    component: *const c_char,
) -> Result<(Entity, Scope), i32> {
    let entity = Entity::from_ffi(entity);
    if !world.is_alive(entity) {
        return Err(NOT_ALIVE);
    }
    let scope = match scope {
        SCOPE_INSTANCE => Scope::Instance,
        SCOPE_ENTITY => Scope::Entity(entity),
        SCOPE_COMPONENT => {
            if component.is_null() {
                return Err(NULL_POINTER);
            }
            // SAFETY: not NULL, so NUL-terminated by contract.
            Scope::Component(entity, unsafe { read_text(component) }?.to_string())
        }
        _ => return Err(INVALID),
    };
    Ok((entity, scope))
}

/// A count or an error, as an `i32`.
///
/// # Safety
/// As [`report`].
unsafe fn counted(count: Result<usize, PrefabError>, err: *mut c_char, err_capacity: usize) -> i32 {
    match count {
        Ok(count) => i32::try_from(count).unwrap_or(i32::MAX),
        // SAFETY: the same contract.
        Err(error) => unsafe { report(&error, err, err_capacity) },
    }
}

/// Copies what changed on the instance `entity` is part of as JSON, and a NUL,
/// into `out_buf`; a NULL `out_buf` returns the length. The form is
/// `{root, prefab, overrides, added, nodes: [{node, entity}]}`.
///
/// Returns the length, or `NullPointer`, `NotAlive`, `NotFound` (not part of an
/// instance) or `BufferTooSmall` (nothing is written).
///
/// # Safety
/// `world` must be a live handle, and `out_buf` NULL or valid for
/// `out_buf_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_changes(
    world: *const MidEcsWorld,
    entity: u64,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        let entity = Entity::from_ffi(entity);
        if !world.is_alive(entity) {
            return NOT_ALIVE;
        }
        match world.prefab_changes(entity) {
            // SAFETY: the caller guarantees `out_buf`.
            Ok(changes) => unsafe {
                write_text(&changes.to_value().to_json(), out_buf, out_buf_capacity)
            },
            Err(error) => status(&error),
        }
    })
}

/// Puts back what `scope` chooses of the instance `entity` is part of, the way
/// it was spawned, and returns how many changes and added entities that was.
/// `component` is read only with `MID_PREFAB_SCOPE_COMPONENT`.
///
/// Returns the count, or `NullPointer`, `NotAlive`, `NotFound` (not part of an
/// instance) or `InvalidArgument`, with the reason in `err`.
///
/// # Safety
/// `world` must be a live handle no other thread is using, `component` NULL or
/// a NUL-terminated string, and `err` NULL or valid for `err_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_revert(
    world: *mut MidEcsWorld,
    entity: u64,
    scope: u32,
    component: *const c_char,
    err: *mut c_char,
    err_capacity: usize,
) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        // SAFETY: `component` is as the caller promised.
        let (entity, scope) = match unsafe { read_scope(world, entity, scope, component) } {
            Ok(read) => read,
            Err(code) => return code,
        };
        // SAFETY: `err` is as the caller promised.
        unsafe { counted(world.revert_prefab(entity, &scope), err, err_capacity) }
    })
}

/// Copies, as a JSON list, the places [`mid_prefab_apply`] can write what
/// `scope` chooses: `{"to":"own"}`, `{"to":"base"}` or
/// `{"to":"nested","at":"..."}`. It is empty when nothing is to be written.
///
/// Returns as [`mid_prefab_changes`], with `InvalidArgument` for a scope that
/// does not fit.
///
/// # Safety
/// As [`mid_prefab_changes`]; `component` is NULL or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_apply_targets(
    world: *const MidEcsWorld,
    entity: u64,
    scope: u32,
    component: *const c_char,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &*world }.world();
        // SAFETY: `component` is as the caller promised.
        let (entity, scope) = match unsafe { read_scope(world, entity, scope, component) } {
            Ok(read) => read,
            Err(code) => return code,
        };
        match world.prefab_apply_targets(entity, &scope) {
            Ok(targets) => {
                let list = Value::List(targets.iter().map(ApplyTo::to_value).collect());
                // SAFETY: the caller guarantees `out_buf`.
                unsafe { write_text(&list.to_json(), out_buf, out_buf_capacity) }
            }
            Err(error) => status(&error),
        }
    })
}

/// Writes what `scope` chooses of the instance `entity` is part of into a
/// prefab, and returns how many changes and added nodes that was. `to` is a
/// `MID_PREFAB_APPLY_*` value, and `at`, read only with
/// `MID_PREFAB_APPLY_NESTED`, is the address of the nested prefab.
///
/// Returns the count, or `NullPointer`, `NotAlive`, `NotFound` (not part of an
/// instance, or its prefab is gone) or `InvalidArgument`, with the reason in
/// `err`. Nothing changes on an error.
///
/// # Safety
/// As [`mid_prefab_revert`]; `at` is NULL or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_apply(
    world: *mut MidEcsWorld,
    entity: u64,
    scope: u32,
    component: *const c_char,
    to: u32,
    at: *const c_char,
    err: *mut c_char,
    err_capacity: usize,
) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        // SAFETY: `component` is as the caller promised.
        let (entity, scope) = match unsafe { read_scope(world, entity, scope, component) } {
            Ok(read) => read,
            Err(code) => return code,
        };
        let to = match to {
            APPLY_OWN => ApplyTo::Own,
            APPLY_BASE => ApplyTo::Base,
            APPLY_NESTED if at.is_null() => return NULL_POINTER,
            // SAFETY: not NULL, so NUL-terminated by contract.
            APPLY_NESTED => match unsafe { read_text(at) } {
                Ok(at) => ApplyTo::Nested(at.to_string()),
                Err(code) => return code,
            },
            _ => return INVALID,
        };
        // SAFETY: `err` is as the caller promised.
        unsafe { counted(world.apply_prefab(entity, &scope, &to), err, err_capacity) }
    })
}

/// Turns the instance `entity` is part of into ordinary entities, one level or
/// completely (`MID_PREFAB_UNPACK_*`).
///
/// Returns `Ok` (0), or `NullPointer`, `NotAlive`, `NotFound` (not part of an
/// instance) or `InvalidArgument`, with the reason in `err`.
///
/// # Safety
/// `world` must be a live handle no other thread is using, and `err` NULL or
/// valid for `err_capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_unpack(
    world: *mut MidEcsWorld,
    entity: u64,
    how: u32,
    err: *mut c_char,
    err_capacity: usize,
) -> i32 {
    if world.is_null() {
        return NULL_POINTER;
    }
    guard(|| {
        // SAFETY: `world` is live and not shared during the call.
        let world = unsafe { &mut *world }.world_mut();
        let entity = Entity::from_ffi(entity);
        if !world.is_alive(entity) {
            return NOT_ALIVE;
        }
        let how = match how {
            UNPACK_ONE_LEVEL => Unpack::OneLevel,
            UNPACK_COMPLETELY => Unpack::Completely,
            _ => return INVALID,
        };
        match world.unpack_prefab(entity, how) {
            Ok(()) => OK,
            // SAFETY: `err` is as the caller promised.
            Err(error) => unsafe { report(&error, err, err_capacity) },
        }
    })
}

/// Saves the instance `entity` is part of as a variant of its prefab called
/// `name`, and makes the instance one of the variant.
///
/// Returns `Ok` (0), or `NullPointer`, `NotAlive`, `NotFound` (not part of an
/// instance, or its prefab is gone) or `InvalidArgument`, with the reason in
/// `err`. Nothing changes on an error.
///
/// # Safety
/// As [`mid_prefab_capture`].
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_save_variant(
    world: *mut MidEcsWorld,
    entity: u64,
    name: *const c_char,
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
        let entity = Entity::from_ffi(entity);
        if !world.is_alive(entity) {
            return NOT_ALIVE;
        }
        match world.save_prefab_variant(entity, name) {
            Ok(()) => OK,
            // SAFETY: `err` is as the caller promised.
            Err(error) => unsafe { report(&error, err, err_capacity) },
        }
    })
}

/// Copies, as a JSON list of `{node, message}`, what the prefab called `name`
/// changes that is no longer there. Spawning skips those and keeps them in the
/// prefab.
///
/// Returns the length, or `NullPointer`, `InvalidArgument`, `NotFound` (this
/// prefab, or one it is built from) or `BufferTooSmall` (nothing is written).
///
/// # Safety
/// `world` must be a live handle no other thread is using, `name` a
/// NUL-terminated string and `out_buf` NULL or valid for `out_buf_capacity`
/// bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_stale(
    world: *mut MidEcsWorld,
    name: *const c_char,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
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
        if let Err(error) = ensure_types(world) {
            return status(&error);
        }
        let found = world
            .prefabs()
            .and_then(|library| library.get(name).map(|prefab| (library, prefab)));
        let Some((library, prefab)) = found else {
            return NOT_FOUND;
        };
        match prefab.flatten(world, Some(library)) {
            Ok(flat) => {
                let list = Value::List(flat.stale.iter().map(Stale::to_value).collect());
                // SAFETY: the caller guarantees `out_buf`.
                unsafe { write_text(&list.to_json(), out_buf, out_buf_capacity) }
            }
            Err(error) => status(&error),
        }
    })
}

/// Copies the asset ID of the prefab called `name`, 32 hex digits, and a NUL
/// into `out_buf`; a NULL `out_buf` returns the length. The ID stays with the
/// prefab when it is renamed.
///
/// Returns the length, or `NullPointer`, `InvalidArgument`, `NotFound` or
/// `BufferTooSmall` (nothing is written).
///
/// # Safety
/// As [`mid_prefab_to_mdix`].
#[no_mangle]
pub unsafe extern "C" fn mid_prefab_id(
    world: *const MidEcsWorld,
    name: *const c_char,
    out_buf: *mut c_char,
    out_buf_capacity: usize,
) -> i32 {
    fn id(prefab: &Prefab) -> String {
        prefab.id.map(|id| id.to_string()).unwrap_or_default()
    }
    // SAFETY: the same contract.
    unsafe { text_of(world, name, out_buf, out_buf_capacity, id) }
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

    /// The JSON a length-then-copy function gives.
    fn json(read: impl Fn(*mut c_char, usize) -> i32) -> Value {
        Value::from_json(&text(read).unwrap()).unwrap()
    }

    fn list(value: &Value) -> &[Value] {
        match value {
            Value::List(items) => items,
            other => panic!("not a list: {other:?}"),
        }
    }

    fn keys(value: &Value, key: &str) -> Vec<String> {
        list(value.get(key).unwrap())
            .iter()
            .map(|v| v.get("node").unwrap().as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn an_instance_is_changed_reverted_applied_and_unpacked_through_c() {
        let mut inner = World::new();
        let gun = inner.spawn_named("Gun").unwrap();
        let barrel = inner.spawn_named("Barrel").unwrap();
        inner.set_parent(barrel, gun).unwrap();
        let tank = inner.spawn_named("Tank").unwrap();
        let world = MidEcsWorld::from_world(inner);
        let (gun_name, tank_name, heavy, none) = (c("gun"), c("tank"), c("heavy"), c("none"));
        let (gun_node, barrel_node) = (c("Gun"), c("Gun/Barrel"));
        let name_type = c("mid_name::Name");
        let mut err = [0 as c_char; 256];
        let err = err.as_mut_ptr();
        // SAFETY: `world` is live until the free at the end, and every pointer
        // is to a value that outlives the call.
        unsafe {
            let capture = |root: u64, name: &CString, flags| {
                mid_prefab_capture_with(
                    world,
                    root,
                    name.as_ptr(),
                    flags,
                    ptr::null_mut(),
                    err,
                    256,
                )
            };
            let spawn = |name: &CString, parent: u64| {
                let mut root = 0;
                let code = mid_prefab_spawn(world, name.as_ptr(), parent, &mut root, err, 256);
                assert_eq!(code, OK);
                root
            };
            let node = |root: u64, id: &CString| {
                let mut entity = 0;
                assert_eq!(mid_prefab_node(world, root, id.as_ptr(), &mut entity), OK);
                entity
            };
            let changes = |entity: u64| json(|b, n| mid_prefab_changes(world, entity, b, n));
            let id_of = |name: &CString| text(|b, n| mid_prefab_id(world, name.as_ptr(), b, n));
            let mdix_of = |name: &CString| {
                text(|b, n| mid_prefab_to_mdix(world, name.as_ptr(), b, n)).unwrap()
            };
            let rename = |entity: u64, name: &str| {
                let world = &mut *world;
                world
                    .world_mut()
                    .set_name(Entity::from_ffi(entity), name)
                    .unwrap();
            };
            let named = |entity: u64| {
                let world = &*world;
                world
                    .world()
                    .name_of(Entity::from_ffi(entity))
                    .map(str::to_string)
            };

            assert_eq!(capture(gun.as_ffi(), &gun_name, 0), OK);
            assert_eq!(mid_prefab_set_recording(world, true), OK);
            spawn(&gun_name, tank.as_ffi());
            assert_eq!(capture(tank.as_ffi(), &tank_name, KEEP_LINKS), OK);
            assert!(mdix_of(&tank_name).contains("prefab"), "a link");
            assert!(!mdix_of(&tank_name).contains("Barrel"), "not a copy");
            let gun_id = id_of(&gun_name).unwrap();
            assert_eq!(gun_id.len(), 32);
            assert!(mdix_of(&tank_name).contains(&gun_id), "named by ID");
            assert_eq!(id_of(&none), Err(NOT_FOUND));

            let root = spawn(&tank_name, 0);
            let gun = node(root, &gun_node);
            let barrel = node(root, &barrel_node);
            let now = changes(barrel);
            assert_eq!(now.get("root"), Some(&Value::from_u64(root)));
            assert_eq!(now.get("prefab"), Some(&Value::Str("tank".into())));
            assert!(list(now.get("overrides").unwrap()).is_empty());
            assert_eq!(list(now.get("nodes").unwrap()).len(), 3);

            // A rename inside the nested prefab, and what can be done with it.
            rename(barrel, "Muzzle");
            assert_eq!(keys(&changes(root), "overrides"), ["Gun/Barrel"]);
            let targets = json(|b, n| {
                mid_prefab_apply_targets(world, barrel, SCOPE_COMPONENT, name_type.as_ptr(), b, n)
            });
            let want = r#"[{"to":"own"},{"to":"nested","at":"Gun"}]"#;
            assert_eq!(targets, Value::from_json(want).unwrap());
            let nothing =
                json(|b, n| mid_prefab_apply_targets(world, gun, SCOPE_ENTITY, ptr::null(), b, n));
            assert!(list(&nothing).is_empty());

            let reverted = mid_prefab_revert(world, barrel, SCOPE_ENTITY, ptr::null(), err, 256);
            assert_eq!(reverted, 1);
            assert_eq!(named(barrel).as_deref(), Some("Barrel"));

            rename(barrel, "Muzzle");
            let applied = mid_prefab_apply(
                world,
                root,
                SCOPE_INSTANCE,
                ptr::null(),
                APPLY_NESTED,
                gun_node.as_ptr(),
                err,
                256,
            );
            assert_eq!(applied, 1);
            assert!(mdix_of(&gun_name).contains("Muzzle"));
            assert!(!mdix_of(&tank_name).contains("Muzzle"));
            assert!(list(changes(root).get("overrides").unwrap()).is_empty());

            // A removed node, saved as a variant.
            assert_eq!(mid_ecs::ffi::mid_ecs_world_despawn(world, barrel), OK);
            assert_eq!(
                mid_prefab_save_variant(world, root, heavy.as_ptr(), err, 256),
                OK
            );
            assert_ne!(id_of(&heavy), id_of(&tank_name));
            assert_eq!(
                changes(root).get("prefab"),
                Some(&Value::Str("heavy".into()))
            );
            let light = spawn(&heavy, 0);
            let mut found = 0;
            assert_eq!(
                mid_prefab_node(world, light, barrel_node.as_ptr(), &mut found),
                NOT_FOUND
            );

            assert_eq!(
                mid_prefab_unpack(world, root, UNPACK_ONE_LEVEL, err, 256),
                OK
            );
            assert_eq!(
                changes(root).get("prefab"),
                Some(&Value::Str("tank".into()))
            );
            assert_eq!(
                mid_prefab_unpack(world, root, UNPACK_COMPLETELY, err, 256),
                OK
            );
            assert_eq!(
                mid_prefab_changes(world, root, ptr::null_mut(), 0),
                NOT_FOUND
            );
            assert_eq!(
                mid_prefab_unpack(world, root, UNPACK_COMPLETELY, err, 256),
                NOT_FOUND
            );

            mid_ecs::ffi::mid_ecs_world_free(world);
        }
    }

    #[test]
    fn stale_overrides_are_listed_through_c() {
        let world = MidEcsWorld::from_world(World::new());
        let base = c(r#"{"name":"base","nodes":[{"id":"a","components":[]}]}"#);
        let variant =
            c(r#"{"name":"v","base":"base","overrides":[{"node":"gone","remove":true}]}"#);
        let orphan = c(r#"{"name":"orphan","base":"missing"}"#);
        let (v, plain, lost, none) = (c("v"), c("base"), c("orphan"), c("none"));
        // SAFETY: as above.
        unsafe {
            for prefab in [&base, &variant, &orphan] {
                let code = mid_prefab_load_json(world, prefab.as_ptr(), ptr::null_mut(), 0);
                assert_eq!(code, OK);
            }
            let stale = |name: &CString| text(|b, n| mid_prefab_stale(world, name.as_ptr(), b, n));
            let listed = Value::from_json(&stale(&v).unwrap()).unwrap();
            assert_eq!(list(&listed).len(), 1);
            assert_eq!(listed.to_json().matches("gone").count(), 2, "{listed:?}");
            assert_eq!(stale(&plain).as_deref(), Ok("[]"));
            assert_eq!(stale(&lost), Err(NOT_FOUND));
            assert_eq!(stale(&none), Err(NOT_FOUND));
            // It still spawns.
            let mut root = 0;
            assert_eq!(
                mid_prefab_spawn(world, v.as_ptr(), 0, &mut root, ptr::null_mut(), 0),
                OK
            );
            mid_ecs::ffi::mid_ecs_world_free(world);
        }
    }

    #[test]
    fn instance_functions_refuse_what_they_cannot_read() {
        let mut inner = World::new();
        let plain = inner.spawn();
        let world = MidEcsWorld::from_world(inner);
        let (name, component, not_utf8) = (c("p"), c("mid_name::Name"), CString::new(vec![0xff]));
        let not_utf8 = not_utf8.unwrap();
        let plain = plain.as_ffi();
        let null = ptr::null::<c_char>();
        // A second copy of the handle, to reach the world between calls.
        let handle = world;
        // SAFETY: as above.
        unsafe {
            let revert = |entity, scope, component| {
                mid_prefab_revert(world, entity, scope, component, ptr::null_mut(), 0)
            };
            let apply = |entity, scope, to, at| {
                mid_prefab_apply(world, entity, scope, null, to, at, ptr::null_mut(), 0)
            };
            // Without a registry there is no instance yet.
            assert_eq!(revert(plain, SCOPE_INSTANCE, null), NOT_FOUND);
            assert_eq!(
                mid_prefab_capture(
                    world,
                    plain,
                    name.as_ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0
                ),
                OK
            );
            let mut root = 0;
            assert_eq!(
                mid_prefab_spawn(world, name.as_ptr(), 0, &mut root, ptr::null_mut(), 0),
                OK
            );
            // Nothing was kept of one spawned before recording was turned on.
            assert_eq!(revert(root, SCOPE_INSTANCE, null), NOT_FOUND);
            assert_eq!(
                mid_prefab_set_recording(ptr::null_mut(), true),
                NULL_POINTER
            );
            assert_eq!(mid_prefab_set_recording(world, true), OK);
            assert_eq!(
                mid_prefab_spawn(world, name.as_ptr(), 0, &mut root, ptr::null_mut(), 0),
                OK
            );

            assert_eq!(revert(plain, SCOPE_INSTANCE, null), NOT_FOUND);
            assert_eq!(revert(0, SCOPE_INSTANCE, null), NOT_ALIVE);
            assert_eq!(revert(root, 3, null), INVALID);
            assert_eq!(revert(root, SCOPE_COMPONENT, null), NULL_POINTER);
            assert_eq!(revert(root, SCOPE_COMPONENT, not_utf8.as_ptr()), INVALID);
            assert_eq!(revert(root, SCOPE_COMPONENT, component.as_ptr()), 0);
            assert_eq!(revert(root, SCOPE_INSTANCE, null), 0);

            assert_eq!(apply(root, SCOPE_INSTANCE, 3, null), INVALID);
            assert_eq!(
                apply(root, SCOPE_INSTANCE, APPLY_NESTED, null),
                NULL_POINTER
            );
            assert_eq!(
                apply(root, SCOPE_INSTANCE, APPLY_NESTED, not_utf8.as_ptr()),
                INVALID
            );
            assert_eq!(apply(root, SCOPE_INSTANCE, APPLY_OWN, null), 0);
            assert_eq!(apply(0, SCOPE_INSTANCE, APPLY_OWN, null), NOT_ALIVE);

            let unpack = |entity, how| mid_prefab_unpack(world, entity, how, ptr::null_mut(), 0);
            assert_eq!(unpack(root, 2), INVALID);
            assert_eq!(unpack(0, UNPACK_ONE_LEVEL), NOT_ALIVE);
            assert_eq!(unpack(plain, UNPACK_ONE_LEVEL), NOT_FOUND);

            let save = |entity, name: *const c_char| {
                mid_prefab_save_variant(world, entity, name, ptr::null_mut(), 0)
            };
            assert_eq!(save(root, null), NULL_POINTER);
            assert_eq!(save(root, not_utf8.as_ptr()), INVALID);
            assert_eq!(save(0, name.as_ptr()), NOT_ALIVE);
            assert_eq!(save(plain, name.as_ptr()), NOT_FOUND);
            // Over its own prefab it would contain itself.
            assert_eq!(save(root, name.as_ptr()), INVALID);
            assert_eq!(mid_prefab_count(world), 1);
            // The root's name is where it was put, not a change to apply.
            (&mut *handle)
                .world_mut()
                .set_name(Entity::from_ffi(root), "placed")
                .unwrap();
            assert_eq!(apply(root, SCOPE_INSTANCE, APPLY_OWN, null), 0);

            let capture = |flags| {
                mid_prefab_capture_with(
                    world,
                    plain,
                    name.as_ptr(),
                    flags,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(capture(2), INVALID);
            assert_eq!(capture(KEEP_LINKS), OK);

            assert_eq!(
                mid_prefab_changes(ptr::null(), root, ptr::null_mut(), 0),
                NULL_POINTER
            );
            assert_eq!(mid_prefab_changes(world, 0, ptr::null_mut(), 0), NOT_ALIVE);
            assert_eq!(
                mid_prefab_apply_targets(world, root, 7, null, ptr::null_mut(), 0),
                INVALID
            );
            assert_eq!(
                mid_prefab_apply_targets(world, plain, SCOPE_INSTANCE, null, ptr::null_mut(), 0),
                NOT_FOUND
            );

            // Its prefab gone, an instance can still be reverted, not applied.
            assert_eq!(mid_prefab_remove(world, name.as_ptr()), OK);
            assert_eq!(revert(root, SCOPE_INSTANCE, null), 0);
            (&mut *handle)
                .world_mut()
                .set_name(Entity::from_ffi(root), "changed")
                .unwrap();
            assert_eq!(apply(root, SCOPE_INSTANCE, APPLY_OWN, null), NOT_FOUND);
            assert_eq!(save(root, name.as_ptr()), NOT_FOUND);
            mid_ecs::ffi::mid_ecs_world_free(world);
        }
    }
}
