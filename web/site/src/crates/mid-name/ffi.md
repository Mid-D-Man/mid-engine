# ffi

Names and paths from C.

## What it does

Five functions on the `MidEcsWorld` handle of `mid-ecs`, declared in
`crates/mid-name/ffi-smoke-test/mid_name.h`. `mid_name_set`, `mid_name_get` and
`mid_name_remove` work on an entity number. `mid_name_resolve` turns a text-form path
into an entity number, and `mid_name_path_of` writes the path of an entity. The two
that return text copy it and a NUL into a buffer; a null buffer measures, and a buffer
that is too small gets nothing. Results are `mid_ecs` status codes. A name that
contains `/` cannot be reached by `mid_name_resolve`, and `mid_name_path_of` reports
it as an invalid argument.

## Example usage

```c
#include <stdio.h>
#include "mid_name.h"

static void show(MidEcsWorld *world, uint64_t entity) {
    mid_name_set(world, entity, "Player");

    char buffer[64];
    int32_t length = mid_name_path_of(world, entity, buffer, sizeof buffer);
    if (length >= 0) {
        printf("%s\n", buffer);
    }

    uint64_t found = 0;
    if (mid_name_resolve(world, "Player", &found) == MID_ECS_OK) {
        printf("%llu\n", (unsigned long long)found);
    }
}
```

## Status

Done: a C program with 56 checks passes against the shared and static libraries and
under valgrind. Design write-up: `docs/mid-name.md`, "`ffi.rs`".
