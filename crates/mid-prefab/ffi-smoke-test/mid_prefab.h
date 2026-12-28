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
// which mid_prefab_node looks up.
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

// Reads root and everything below it into the prefab called name, replacing any
// of that name. *out_left_out (may be NULL) gets the number of components left
// out. Returns MID_ECS_OK, MID_ECS_NULL_POINTER, MID_ECS_NOT_ALIVE or
// MID_ECS_INVALID_ARGUMENT (name is not UTF-8, or empty).
int32_t mid_prefab_capture(MidEcsWorld *world, uint64_t root, const char *name,
                           uint32_t *out_left_out, char *err, size_t err_capacity);

// Spawns the prefab, its root under parent (0 for none), and writes the root to
// *out_root. Returns MID_ECS_OK, MID_ECS_NULL_POINTER, MID_ECS_NOT_FOUND (no
// such prefab), MID_ECS_NOT_ALIVE (parent) or MID_ECS_INVALID_ARGUMENT (it
// holds something the registry refuses). Nothing is spawned on an error.
int32_t mid_prefab_spawn(MidEcsWorld *world, const char *name, uint64_t parent,
                         uint64_t *out_root, char *err, size_t err_capacity);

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

#ifdef __cplusplus
}
#endif

#endif // MID_PREFAB_H
