// A real C program driving prefabs through the C API: entities, parents,
// transforms and names come from mid_ecs's and mid_name's own functions.
// Built against a library with the dixscript feature.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mid_name.h"
#include "mid_prefab.h"

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
    else { printf("ok:   %s\n", msg); } \
} while (0)

// The .mdix text of a prefab in a buffer of its own, or NULL.
static char *mdix_of(const MidEcsWorld *world, const char *name) {
    int32_t length = mid_prefab_to_mdix(world, name, NULL, 0);
    if (length < 0) return NULL;
    char *text = malloc((size_t)length + 1);
    if (mid_prefab_to_mdix(world, name, text, (size_t)length + 1) != length) {
        free(text);
        return NULL;
    }
    return text;
}

int main(void) {
    printf("=== mid-prefab FFI: real C program against libmid_prefab ===\n\n");

    char err[256] = "";
    MidEcsWorld *world = mid_ecs_world_new();
    CHECK(world != NULL, "a world is created");

    uint64_t tank = mid_ecs_world_spawn(world);
    uint64_t gun = mid_ecs_world_spawn(world);
    CHECK(mid_ecs_world_set_parent(world, gun, tank) == MID_ECS_OK, "Gun is a child of Tank");
    CHECK(mid_name_set(world, tank, "Tank") == MID_ECS_OK, "set Tank");
    CHECK(mid_name_set(world, gun, "Gun") == MID_ECS_OK, "set Gun");

    uint32_t left_out = 99;
    CHECK(mid_prefab_capture(world, tank, "tank", &left_out, err, sizeof err) == MID_ECS_OK, "capture");
    CHECK(left_out == 0, "nothing was left out");
    CHECK(mid_prefab_count(world) == 1, "one prefab");

    char buf[64];
    CHECK(mid_prefab_name_at(world, 0, buf, sizeof buf) == 4 && strcmp(buf, "tank") == 0, "it is called tank");
    CHECK(mid_prefab_name_at(world, 1, buf, sizeof buf) == MID_ECS_NOT_FOUND, "there is no second");

    char *text = mdix_of(world, "tank");
    CHECK(text != NULL, "to .mdix");
    CHECK(text != NULL && strstr(text, "@DATA(") != NULL, "it looks like .mdix");
    CHECK(mid_prefab_to_mdix(world, "tank", buf, 4) == MID_ECS_BUFFER_TOO_SMALL, "a small buffer is refused");
    CHECK(mid_prefab_to_json(world, "tank", NULL, 0) > 0, "to JSON measures");

    // Spawn twice, under nothing and under an entity.
    uint64_t a = 0, b = 0, found = 0;
    CHECK(mid_prefab_spawn(world, "tank", 0, &a, err, sizeof err) == MID_ECS_OK, "spawn");
    uint64_t holder = mid_ecs_world_spawn(world);
    CHECK(mid_prefab_spawn(world, "tank", holder, &b, err, sizeof err) == MID_ECS_OK, "spawn under a parent");
    CHECK(a != b && a != tank, "each spawn is new");
    CHECK(mid_prefab_node(world, a, "Gun", &found) == MID_ECS_OK && found != gun, "find the new Gun");
    uint64_t parent = 0;
    CHECK(mid_ecs_world_parent(world, found, &parent) == MID_ECS_OK && parent == a, "its parent is the new Tank");
    CHECK(mid_ecs_world_parent(world, b, &parent) == MID_ECS_OK && parent == holder, "the second root is under the holder");
    CHECK(mid_name_get(world, found, buf, sizeof buf) == 3 && strcmp(buf, "Gun") == 0, "it is named Gun");
    CHECK(mid_prefab_node(world, a, "Nope", &found) == MID_ECS_NOT_FOUND, "no node called Nope");

    // Load the text into a second world and spawn there.
    MidEcsWorld *other = mid_ecs_world_new();
    int32_t loaded = mid_prefab_load_mdix(other, text, err, sizeof err);
    CHECK(loaded == MID_ECS_OK, "another world loads the .mdix");
    if (loaded != MID_ECS_OK) printf("      %s\n", err);
    uint64_t c = 0;
    CHECK(mid_prefab_spawn(other, "tank", 0, &c, err, sizeof err) == MID_ECS_OK, "and spawns it");
    CHECK(mid_prefab_node(other, c, "Gun", &found) == MID_ECS_OK, "with its Gun");
    CHECK(mid_ecs_world_entity_count(other) == 2, "two entities there");

    // Refusals.
    CHECK(mid_prefab_load_json(other, "{", err, sizeof err) == MID_ECS_INVALID_ARGUMENT, "broken JSON is refused");
    CHECK(err[0] != '\0', "with a reason");
    CHECK(mid_prefab_load_json(other, "{\"name\":\"bad\",\"nodes\":[{\"id\":\"a\",\"components\":[{\"type\":\"no::Such\"}]}]}", NULL, 0) == MID_ECS_OK, "an unknown component loads");
    CHECK(mid_prefab_spawn(other, "bad", 0, &c, err, sizeof err) == MID_ECS_INVALID_ARGUMENT, "and is refused at spawn");
    CHECK(strstr(err, "no::Such") != NULL, "the reason names it");
    CHECK(mid_ecs_world_entity_count(other) == 2, "nothing was spawned");
    CHECK(mid_prefab_spawn(world, "none", 0, &c, NULL, 0) == MID_ECS_NOT_FOUND, "no such prefab");
    CHECK(mid_prefab_spawn(world, "tank", 0, NULL, NULL, 0) == MID_ECS_NULL_POINTER, "spawn: NULL out_root");
    CHECK(mid_prefab_capture(NULL, tank, "x", NULL, NULL, 0) == MID_ECS_NULL_POINTER, "capture: NULL world");
    CHECK(mid_prefab_count(NULL) == MID_ECS_NULL_POINTER, "count: NULL world");

    CHECK(mid_prefab_remove(world, "tank") == MID_ECS_OK, "remove");
    CHECK(mid_prefab_remove(world, "tank") == MID_ECS_NOT_FOUND, "only once");
    CHECK(mid_ecs_world_is_alive(world, a), "what was spawned stays");

    free(text);
    mid_ecs_world_free(other);
    mid_ecs_world_free(world);

    printf("\n=== %d check(s) failed ===\n", failures);
    return failures == 0 ? 0 : 1;
}
