# ffi

The protocol from C.

## What it does

A `MidRemoteSession` runs messages against a `MidEcsWorld`.
`mid_remote_session_handle` returns the length of the reply, `0` when none is owed,
or a negative `MidEcsStatus`; `mid_remote_session_poll` does the same for watch
events; `mid_remote_session_reply` copies the text out. Running and copying are
separate calls, so a buffer that is too small never runs a request twice. The C
program supplies the transport. The header is
`crates/mid-remote/ffi-smoke-test/mid_remote.h`, and `libmid_remote` also carries
the `mid_ecs` functions.

Type names are registered from Rust, so a world made purely from C has none, and
only the methods that name no type are useful in it.

## Example usage

```c
#include <stdio.h>
#include <stdlib.h>
#include "mid_remote.h"

static void run(MidEcsWorld *world) {
    MidRemoteSession *session = mid_remote_session_new();
    int32_t length = mid_remote_session_handle(
        session, world, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"world.stats\"}");
    if (length > 0) {
        char *reply = malloc((size_t)length + 1);
        mid_remote_session_reply(session, reply, (size_t)length + 1);
        puts(reply);
        free(reply);
    }
    mid_remote_session_free(session);
}
```

## Status

Done. Design write-up: `docs/mid-remote.md`, "`ffi.rs`".
