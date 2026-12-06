// crates/mid-remote/ffi-smoke-test/mid_remote.h
//
// Hand-written to match crates/mid-remote/src/ffi.rs, like mid_ecs.h matches
// mid-ecs's. If a signature changes there, change it here.
//
// Link libmid_remote alone: it carries mid_ecs's C functions too. The status
// codes are mid_ecs.h's MID_ECS_* values.
#ifndef MID_REMOTE_H
#define MID_REMOTE_H

#include <stddef.h>
#include <stdint.h>

#include "mid_ecs.h"

#ifdef __cplusplus
extern "C" {
#endif

// One client's conversation with a world. Free each handle once with
// mid_remote_session_free. Not thread safe.
typedef struct MidRemoteSession MidRemoteSession;

MidRemoteSession *mid_remote_session_new(void);

// NULL is a no-op.
void mid_remote_session_free(MidRemoteSession *session);

// Runs one JSON-RPC 2.0 message (request, notification or batch) against the
// world and keeps the reply in the session. Returns the reply's length without
// a NUL, 0 when there is nothing to send, or a negative status:
// MID_ECS_NULL_POINTER, MID_ECS_INTERNAL_PANIC, or MID_ECS_INVALID_ARGUMENT
// for a reply over 2 GiB (the message did run).
//
// Methods that name types need a type registry in the world, which only Rust
// can fill; without one they answer with error -32007.
int32_t mid_remote_session_handle(MidRemoteSession *session, MidEcsWorld *world, const char *request);

// Keeps the notifications owed to the session's watches as the reply, one JSON
// object per line, each ending in '\n'. Returns the length, 0 when nothing
// changed, or a negative status as above.
int32_t mid_remote_session_poll(MidRemoteSession *session, const MidEcsWorld *world);

// Copies the kept reply into out with a NUL and returns its length without the
// NUL, or MID_ECS_NULL_POINTER, or MID_ECS_BUFFER_TOO_SMALL when capacity is
// less than length + 1 (nothing is written). Does not run anything again.
int32_t mid_remote_session_reply(const MidRemoteSession *session, char *out, size_t capacity);

#ifdef __cplusplus
}
#endif

#endif // MID_REMOTE_H
