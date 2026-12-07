// crates/mid-name/ffi-smoke-test/mid_name.h
//
// Hand-written to match crates/mid-name/src/ffi.rs, like mid_ecs.h matches
// mid-ecs's. If a signature changes there, change it here.
//
// Link libmid_name alone: it carries mid_ecs's C functions too. The status
// codes are mid_ecs.h's MID_ECS_* values. Entities are the uint64_t numbers
// mid_ecs_world_spawn returns.
//
// A name is a non-empty UTF-8 string. A path is names joined by '/', looked up
// from the root entities (those with no parent): "Player/Arm" is the entity
// named Arm that is a child of the root named Player. A path has no leading or
// trailing '/' and no empty segment. A name that contains '/' cannot be reached
// by a path string. Equal names are allowed: among roots the lowest entity
// index wins, among children the first in child order wins.
#ifndef MID_NAME_H
#define MID_NAME_H

#include <stddef.h>
#include <stdint.h>

#include "mid_ecs.h"

#ifdef __cplusplus
extern "C" {
#endif

// Gives entity the name, replacing any it had. Returns MID_ECS_OK,
// MID_ECS_NULL_POINTER, MID_ECS_INVALID_ARGUMENT (not UTF-8, or empty) or
// MID_ECS_NOT_ALIVE. Nothing changes on an error.
int32_t mid_name_set(MidEcsWorld *world, uint64_t entity, const char *name);

// Copies the entity's name and a NUL into out_buf. A NULL out_buf returns the
// length without the NUL, so a caller can size a buffer first. Returns the
// length in bytes, or MID_ECS_NULL_POINTER, MID_ECS_NOT_ALIVE,
// MID_ECS_NOT_FOUND (no name) or MID_ECS_BUFFER_TOO_SMALL (capacity is less
// than length + 1; nothing is written).
int32_t mid_name_get(const MidEcsWorld *world, uint64_t entity, char *out_buf, size_t out_buf_capacity);

// Takes the name off the entity. Returns MID_ECS_OK, MID_ECS_NULL_POINTER,
// MID_ECS_NOT_ALIVE or MID_ECS_NOT_FOUND (it had none).
int32_t mid_name_remove(MidEcsWorld *world, uint64_t entity);

// Finds the entity at path and writes its number to *out_entity. Returns
// MID_ECS_OK, MID_ECS_NULL_POINTER, MID_ECS_INVALID_ARGUMENT (not UTF-8, empty,
// or an empty segment) or MID_ECS_NOT_FOUND. *out_entity is written only on
// MID_ECS_OK.
int32_t mid_name_resolve(const MidEcsWorld *world, const char *path, uint64_t *out_entity);

// Copies the entity's path and a NUL into out_buf; a NULL out_buf returns the
// length without the NUL. Returns the length, or MID_ECS_NULL_POINTER,
// MID_ECS_NOT_ALIVE, MID_ECS_NOT_FOUND (the entity or an ancestor has no name),
// MID_ECS_INVALID_ARGUMENT (a name on the path contains '/') or
// MID_ECS_BUFFER_TOO_SMALL (nothing is written).
int32_t mid_name_path_of(const MidEcsWorld *world, uint64_t entity, char *out_buf, size_t out_buf_capacity);

#ifdef __cplusplus
}
#endif

#endif // MID_NAME_H
