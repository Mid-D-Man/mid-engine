// crates/mid-prefab/ffi-smoke-test/mid_prefab.h
//
// Hand-written to match crates/mid-prefab/src/ffi.rs, like mid_ecs.h matches
// mid-ecs's. If a signature changes there, change it here.
//
// Link libmid_prefab alone: it carries mid_ecs's and mid_name's C functions
// too. The status codes are mid_ecs.h's MID_ECS_* values. Entities are the
// uint64_t numbers mid_ecs_world_spawn returns.
//
// A prefab is a subtree of entities kept as data: capture one from an entity,
// read it as text, load text, spawn copies. Prefabs live in the world and are
// named, so there is nothing to free. A spawned entity remembers its node id,
// which mid_prefab_node looks up. A node inside a nested prefab is addressed
// as LeftGun/Barrel.
//
// A prefab may be a variant of another or have others nested in it. An
// instance (what a spawn made) can be compared with what was spawned, put back,
// written into a prefab, saved as a variant or turned into ordinary entities.
// The functions for that take any entity of the instance.
//
// C cannot register component types, so a prefab made from C keeps the
// hierarchy, names and transforms; components C registered itself are counted
// as left out.
//
// Functions that take err write the reason for a failure there as text, cut to
// err_capacity and NUL-terminated. err may be NULL.
#ifndef MID_PREFAB_H
#define MID_PREFAB_H

#include <stddef.h>
#include <stdint.h>

#include "mid_ecs.h"

#ifdef __cplusplus
extern "C" {
#endif

// A flag of mid_prefab_capture_with.
#define MID_PREFAB_KEEP_LINKS 1u

// What an operation on an instance is about.
#define MID_PREFAB_SCOPE_INSTANCE 0u  // all of it
#define MID_PREFAB_SCOPE_ENTITY 1u    // one entity
#define MID_PREFAB_SCOPE_COMPONENT 2u // one component of one entity

// Where mid_prefab_apply writes.
#define MID_PREFAB_APPLY_OWN 0u    // the instance's own prefab
#define MID_PREFAB_APPLY_BASE 1u   // the base of a variant
#define MID_PREFAB_APPLY_NESTED 2u // the prefab nested at an address

// How far mid_prefab_unpack goes.
#define MID_PREFAB_UNPACK_ONE_LEVEL 0u
#define MID_PREFAB_UNPACK_COMPLETELY 1u

// Reads root and everything below it into the prefab called name, replacing any
// of that name. Placed prefabs are copied in. *out_left_out (may be NULL) gets
// the number of components left out. Returns MID_ECS_OK, MID_ECS_NULL_POINTER,
// MID_ECS_NOT_ALIVE or MID_ECS_INVALID_ARGUMENT (name is not UTF-8, or empty).
int32_t mid_prefab_capture(MidEcsWorld *world, uint64_t root, const char *name,
                           uint32_t *out_left_out, char *err, size_t err_capacity);

// mid_prefab_capture with flags. With MID_PREFAB_KEEP_LINKS a placed prefab
// stays a link, and an instance as root makes a variant of its prefab. Also
// returns MID_ECS_NOT_FOUND (a placed prefab that is gone), and
// MID_ECS_INVALID_ARGUMENT for an unknown flag or a prefab that would contain
// itself.
int32_t mid_prefab_capture_with(MidEcsWorld *world, uint64_t root, const char *name,
                                uint32_t flags, uint32_t *out_left_out, char *err,
                                size_t err_capacity);

// Spawns the prefab, its root under parent (0 for none), and writes the root to
// *out_root. Returns MID_ECS_OK, MID_ECS_NULL_POINTER, MID_ECS_NOT_FOUND (no
// such prefab), MID_ECS_NOT_ALIVE (parent) or MID_ECS_INVALID_ARGUMENT (it
// holds something the registry refuses). Nothing is spawned on an error.
int32_t mid_prefab_spawn(MidEcsWorld *world, const char *name, uint64_t parent,
                         uint64_t *out_root, char *err, size_t err_capacity);

// Turns on or off keeping, on each instance's root, what was spawned. Off until
// turned on. Only an instance spawned while it was on can be reverted, applied,
// saved as a variant or compared with what was spawned. Returns MID_ECS_OK or
// MID_ECS_NULL_POINTER.
int32_t mid_prefab_set_recording(MidEcsWorld *world, bool on);

// Finds, in root and below, the entity spawned for the node id. Returns
// MID_ECS_OK, MID_ECS_NULL_POINTER, MID_ECS_INVALID_ARGUMENT,
// MID_ECS_NOT_ALIVE (root) or MID_ECS_NOT_FOUND.
int32_t mid_prefab_node(const MidEcsWorld *world, uint64_t root, const char *id,
                        uint64_t *out_entity);

// Removes a prefab; entities spawned from it stay. Returns MID_ECS_OK,
// MID_ECS_NULL_POINTER, MID_ECS_INVALID_ARGUMENT or MID_ECS_NOT_FOUND.
int32_t mid_prefab_remove(MidEcsWorld *world, const char *name);

// How many prefabs there are, or MID_ECS_NULL_POINTER.
int32_t mid_prefab_count(const MidEcsWorld *world);

// The name of the prefab at index, in sorted order. A NULL out_buf returns the
// length without the NUL. Returns the length, or MID_ECS_NULL_POINTER,
// MID_ECS_NOT_FOUND (past the end) or MID_ECS_BUFFER_TOO_SMALL.
int32_t mid_prefab_name_at(const MidEcsWorld *world, uint32_t index, char *out_buf,
                           size_t out_buf_capacity);

// The prefab as .mdix or JSON text. A NULL out_buf returns the length without
// the NUL. Returns the length, or MID_ECS_NULL_POINTER,
// MID_ECS_INVALID_ARGUMENT, MID_ECS_NOT_FOUND or MID_ECS_BUFFER_TOO_SMALL
// (nothing is written).
int32_t mid_prefab_to_mdix(const MidEcsWorld *world, const char *name, char *out_buf,
                           size_t out_buf_capacity);
int32_t mid_prefab_to_json(const MidEcsWorld *world, const char *name, char *out_buf,
                           size_t out_buf_capacity);

// Reads a prefab from text into the world, replacing one of the same name.
// Returns MID_ECS_OK, MID_ECS_NULL_POINTER or MID_ECS_INVALID_ARGUMENT.
// mid_prefab_load_mdix needs a library built with the dixscript feature, and
// must not be given text from a source you do not trust.
int32_t mid_prefab_load_json(MidEcsWorld *world, const char *text, char *err,
                             size_t err_capacity);
int32_t mid_prefab_load_mdix(MidEcsWorld *world, const char *text, char *err,
                             size_t err_capacity);

// What changed on the instance since it was spawned, as JSON:
// {root, prefab, overrides, added, nodes: [{node, entity}]}. A NULL out_buf
// returns the length. Returns the length, or MID_ECS_NULL_POINTER,
// MID_ECS_NOT_ALIVE, MID_ECS_NOT_FOUND (not part of an instance) or
// MID_ECS_BUFFER_TOO_SMALL (nothing is written).
int32_t mid_prefab_changes(const MidEcsWorld *world, uint64_t entity, char *out_buf,
                           size_t out_buf_capacity);

// Puts what scope chooses back the way it was spawned. component (a type name
// such as "mid_name::Name") is read only with MID_PREFAB_SCOPE_COMPONENT. The
// root's transform and name are left alone. Returns the number of changes, or
// MID_ECS_NULL_POINTER, MID_ECS_NOT_ALIVE, MID_ECS_NOT_FOUND or
// MID_ECS_INVALID_ARGUMENT.
int32_t mid_prefab_revert(MidEcsWorld *world, uint64_t entity, uint32_t scope,
                          const char *component, char *err, size_t err_capacity);

// Where mid_prefab_apply can write what scope chooses, as a JSON list of
// {"to":"own"}, {"to":"base"} and {"to":"nested","at":"..."}; [] if there is
// nothing to write. Returns as mid_prefab_changes, or
// MID_ECS_INVALID_ARGUMENT.
int32_t mid_prefab_apply_targets(const MidEcsWorld *world, uint64_t entity,
                                 uint32_t scope, const char *component,
                                 char *out_buf, size_t out_buf_capacity);

// Writes what scope chooses into a prefab: to is MID_PREFAB_APPLY_*, and at,
// read only with MID_PREFAB_APPLY_NESTED, is the nested prefab's address.
// Returns the number of changes, or MID_ECS_NULL_POINTER, MID_ECS_NOT_ALIVE,
// MID_ECS_NOT_FOUND or MID_ECS_INVALID_ARGUMENT. Nothing changes on an error.
int32_t mid_prefab_apply(MidEcsWorld *world, uint64_t entity, uint32_t scope,
                         const char *component, uint32_t to, const char *at,
                         char *err, size_t err_capacity);

// Turns the instance into ordinary entities (MID_PREFAB_UNPACK_*). Returns
// MID_ECS_OK, MID_ECS_NULL_POINTER, MID_ECS_NOT_ALIVE, MID_ECS_NOT_FOUND or
// MID_ECS_INVALID_ARGUMENT.
int32_t mid_prefab_unpack(MidEcsWorld *world, uint64_t entity, uint32_t how,
                          char *err, size_t err_capacity);

// Saves the instance as a variant of its prefab called name; the instance
// becomes one of the variant. Returns MID_ECS_OK, MID_ECS_NULL_POINTER,
// MID_ECS_NOT_ALIVE, MID_ECS_NOT_FOUND or MID_ECS_INVALID_ARGUMENT.
int32_t mid_prefab_save_variant(MidEcsWorld *world, uint64_t entity, const char *name,
                                char *err, size_t err_capacity);

// What the prefab changes that is no longer there, as a JSON list of
// {node, message}. Spawning skips those and keeps them. A NULL out_buf returns
// the length. Returns the length, or MID_ECS_NULL_POINTER,
// MID_ECS_INVALID_ARGUMENT, MID_ECS_NOT_FOUND (this prefab, or one it is built
// from) or MID_ECS_BUFFER_TOO_SMALL.
int32_t mid_prefab_stale(MidEcsWorld *world, const char *name, char *out_buf,
                         size_t out_buf_capacity);

// The prefab's asset ID, 32 hex digits, which it keeps when renamed. Returns as
// mid_prefab_to_mdix.
int32_t mid_prefab_id(const MidEcsWorld *world, const char *name, char *out_buf,
                      size_t out_buf_capacity);

#ifdef __cplusplus
}
#endif

#endif // MID_PREFAB_H
