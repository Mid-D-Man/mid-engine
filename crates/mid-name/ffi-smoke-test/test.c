// A real C program driving names and paths through the C API, against a plain
// mid_ecs world: entities and parents come from mid_ecs's own functions.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mid_name.h"

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
    else { printf("ok:   %s\n", msg); } \
} while (0)

// The name of `entity` into `out`, or a negative status.
static int32_t name_of(const MidEcsWorld *world, uint64_t entity, char *out, size_t capacity) {
    return mid_name_get(world, entity, out, capacity);
}

// The path of `entity` into `out`, or a negative status.
static int32_t path_of(const MidEcsWorld *world, uint64_t entity, char *out, size_t capacity) {
    return mid_name_path_of(world, entity, out, capacity);
}

int main(void) {
    printf("=== mid-name FFI: real C program against libmid_name ===\n\n");

    MidEcsWorld *world = mid_ecs_world_new();
    CHECK(world != NULL, "a world is created");

    uint64_t player = mid_ecs_world_spawn(world);
    uint64_t arm = mid_ecs_world_spawn(world);
    uint64_t hand = mid_ecs_world_spawn(world);
    CHECK(mid_ecs_world_set_parent(world, arm, player) == MID_ECS_OK, "Arm is made a child of the player");
    CHECK(mid_ecs_world_set_parent(world, hand, arm) == MID_ECS_OK, "Hand is made a child of Arm");

    char buf[64];

    // Set, get, measure.
    CHECK(name_of(world, player, buf, sizeof buf) == MID_ECS_NOT_FOUND, "an unnamed entity has no name");
    CHECK(mid_name_set(world, player, "Player") == MID_ECS_OK, "set Player");
    CHECK(mid_name_set(world, arm, "Arm") == MID_ECS_OK, "set Arm");
    CHECK(mid_name_set(world, hand, "Hand") == MID_ECS_OK, "set Hand");
    CHECK(name_of(world, arm, buf, sizeof buf) == 3 && strcmp(buf, "Arm") == 0, "get returns Arm");
    CHECK(name_of(world, arm, NULL, 0) == 3, "a NULL buffer measures the name");
    CHECK(mid_name_set(world, arm, "Forearm") == MID_ECS_OK, "a rename succeeds");
    CHECK(name_of(world, arm, buf, sizeof buf) == 7 && strcmp(buf, "Forearm") == 0, "get returns the new name");
    CHECK(mid_name_set(world, arm, "Arm") == MID_ECS_OK, "set Arm again");

    // Buffer rules: nothing is written when it is too small.
    memset(buf, '#', sizeof buf);
    CHECK(name_of(world, arm, buf, 3) == MID_ECS_BUFFER_TOO_SMALL, "a buffer of length leaves no room for the NUL");
    CHECK(buf[0] == '#' && buf[1] == '#' && buf[2] == '#', "nothing was written to a small buffer");
    CHECK(name_of(world, arm, buf, 4) == 3 && strcmp(buf, "Arm") == 0, "a buffer of length + 1 is enough");

    // Refusals.
    CHECK(mid_name_set(world, arm, "") == MID_ECS_INVALID_ARGUMENT, "an empty name is refused");
    CHECK(name_of(world, arm, buf, sizeof buf) == 3, "the refused name changed nothing");
    CHECK(mid_name_set(world, arm, "\xff\xfe") == MID_ECS_INVALID_ARGUMENT, "a name that is not UTF-8 is refused");
    CHECK(mid_name_set(NULL, arm, "x") == MID_ECS_NULL_POINTER, "set: NULL world");
    CHECK(mid_name_set(world, arm, NULL) == MID_ECS_NULL_POINTER, "set: NULL name");
    CHECK(mid_name_get(NULL, arm, buf, sizeof buf) == MID_ECS_NULL_POINTER, "get: NULL world");

    // Paths.
    uint64_t found = 0;
    CHECK(mid_name_resolve(world, "Player", &found) == MID_ECS_OK && found == player, "resolve Player");
    CHECK(mid_name_resolve(world, "Player/Arm", &found) == MID_ECS_OK && found == arm, "resolve Player/Arm");
    CHECK(mid_name_resolve(world, "Player/Arm/Hand", &found) == MID_ECS_OK && found == hand, "resolve Player/Arm/Hand");
    found = 12345;
    CHECK(mid_name_resolve(world, "Arm", &found) == MID_ECS_NOT_FOUND, "Arm is not a root");
    CHECK(found == 12345, "*out_entity is left alone on failure");
    CHECK(mid_name_resolve(world, "Player/Hand", &found) == MID_ECS_NOT_FOUND, "Hand is not a child of the player");
    const char *bad[] = { "", "/", "/Player", "Player/", "Player//Arm" };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        CHECK(mid_name_resolve(world, bad[i], &found) == MID_ECS_INVALID_ARGUMENT, "a malformed path is invalid");
    }
    CHECK(mid_name_resolve(NULL, "Player", &found) == MID_ECS_NULL_POINTER, "resolve: NULL world");
    CHECK(mid_name_resolve(world, NULL, &found) == MID_ECS_NULL_POINTER, "resolve: NULL path");
    CHECK(mid_name_resolve(world, "Player", NULL) == MID_ECS_NULL_POINTER, "resolve: NULL out_entity");

    CHECK(path_of(world, hand, buf, sizeof buf) == 15 && strcmp(buf, "Player/Arm/Hand") == 0, "path_of Hand");
    CHECK(path_of(world, hand, NULL, 0) == 15, "a NULL buffer measures the path");
    CHECK(path_of(world, player, buf, sizeof buf) == 6 && strcmp(buf, "Player") == 0, "path_of a root is its name");

    // Twins: among roots the lowest index wins.
    uint64_t twin_a = mid_ecs_world_spawn(world);
    uint64_t twin_b = mid_ecs_world_spawn(world);
    CHECK(mid_name_set(world, twin_b, "Twin") == MID_ECS_OK, "name the later twin first");
    CHECK(mid_name_set(world, twin_a, "Twin") == MID_ECS_OK, "name the earlier twin second");
    CHECK(mid_name_resolve(world, "Twin", &found) == MID_ECS_OK && found == twin_a, "the lowest index wins among roots");

    // An unnamed ancestor and a '/' inside a name.
    uint64_t anon = mid_ecs_world_spawn(world);
    uint64_t kid = mid_ecs_world_spawn(world);
    CHECK(mid_ecs_world_set_parent(world, kid, anon) == MID_ECS_OK, "a child of an unnamed entity");
    CHECK(mid_name_set(world, kid, "Kid") == MID_ECS_OK, "name the child");
    CHECK(path_of(world, kid, buf, sizeof buf) == MID_ECS_NOT_FOUND, "path_of: an unnamed ancestor");
    CHECK(mid_name_set(world, anon, "a/b") == MID_ECS_OK, "a name may contain a slash");
    CHECK(path_of(world, kid, buf, sizeof buf) == MID_ECS_INVALID_ARGUMENT, "path_of: a slash has no text form");
    CHECK(mid_name_resolve(world, "a/b", &found) == MID_ECS_NOT_FOUND, "a name with a slash is not reachable by text");

    // Remove, and a dead entity.
    CHECK(mid_name_remove(world, hand) == MID_ECS_OK, "remove Hand's name");
    CHECK(mid_name_remove(world, hand) == MID_ECS_NOT_FOUND, "removing it again finds nothing");
    CHECK(mid_name_resolve(world, "Player/Arm/Hand", &found) == MID_ECS_NOT_FOUND, "the removed name no longer resolves");
    CHECK(mid_ecs_world_despawn(world, player) == MID_ECS_OK, "despawn the player (its children go too)");
    CHECK(mid_name_set(world, player, "x") == MID_ECS_NOT_ALIVE, "set: dead entity");
    CHECK(name_of(world, arm, buf, sizeof buf) == MID_ECS_NOT_ALIVE, "get: the child died with its parent");
    CHECK(mid_name_remove(world, player) == MID_ECS_NOT_ALIVE, "remove: dead entity");
    CHECK(path_of(world, player, buf, sizeof buf) == MID_ECS_NOT_ALIVE, "path_of: dead entity");
    CHECK(mid_name_resolve(world, "Player", &found) == MID_ECS_NOT_FOUND, "a dead root no longer resolves");

    mid_ecs_world_free(world);

    printf("\n=== %d check(s) failed ===\n", failures);
    return failures == 0 ? 0 : 1;
}
