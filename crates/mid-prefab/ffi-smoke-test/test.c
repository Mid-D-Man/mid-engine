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

// A prefab nested in another, then an instance changed, applied, reverted,
// saved as a variant and unpacked.
static void linked_prefabs(void) {
    char err[256] = "";
    char buf[1024];
    char id[33];
    MidEcsWorld *world = mid_ecs_world_new();
    uint64_t gun = mid_ecs_world_spawn(world);
    uint64_t barrel = mid_ecs_world_spawn(world);
    uint64_t tank = mid_ecs_world_spawn(world);
    mid_ecs_world_set_parent(world, barrel, gun);
    mid_name_set(world, gun, "Gun");
    mid_name_set(world, barrel, "Barrel");
    mid_name_set(world, tank, "Tank");

    uint64_t placed = 0, root = 0, muzzle = 0;
    CHECK(mid_prefab_capture(world, gun, "gun", NULL, err, sizeof err) == MID_ECS_OK, "capture the gun");
    uint64_t unrecorded = 0;
    CHECK(mid_prefab_spawn(world, "gun", 0, &unrecorded, err, sizeof err) == MID_ECS_OK, "spawn before recording");
    CHECK(mid_prefab_changes(world, unrecorded, buf, sizeof buf) == MID_ECS_NOT_FOUND, "nothing was kept of it");
    CHECK(mid_prefab_set_recording(NULL, true) == MID_ECS_NULL_POINTER, "recording: NULL world");
    CHECK(mid_prefab_set_recording(world, true) == MID_ECS_OK, "turn recording on");
    CHECK(mid_prefab_spawn(world, "gun", tank, &placed, err, sizeof err) == MID_ECS_OK, "place it on the tank");
    CHECK(mid_prefab_capture_with(world, tank, "tank", MID_PREFAB_KEEP_LINKS, NULL, err, sizeof err) == MID_ECS_OK, "capture the tank, keeping the link");
    CHECK(mid_prefab_id(world, "gun", id, sizeof id) == 32, "the gun has an ID");
    CHECK(mid_prefab_to_json(world, "tank", buf, sizeof buf) > 0 && strstr(buf, id) != NULL, "the tank names it");
    CHECK(strstr(buf, "Barrel") == NULL, "and holds no copy of it");

    CHECK(mid_prefab_spawn(world, "tank", 0, &root, err, sizeof err) == MID_ECS_OK, "spawn the tank");
    CHECK(mid_prefab_node(world, root, "Gun/Barrel", &muzzle) == MID_ECS_OK, "the nested barrel is addressed");
    CHECK(mid_prefab_changes(world, root, buf, sizeof buf) > 0 && strstr(buf, "\"overrides\":[]") != NULL, "nothing changed yet");

    mid_name_set(world, muzzle, "Muzzle");
    CHECK(mid_prefab_changes(world, muzzle, buf, sizeof buf) > 0 && strstr(buf, "Muzzle") != NULL, "the rename is a change");
    CHECK(mid_prefab_apply_targets(world, muzzle, MID_PREFAB_SCOPE_ENTITY, NULL, buf, sizeof buf) > 0 && strcmp(buf, "[{\"to\":\"own\"},{\"to\":\"nested\",\"at\":\"Gun\"}]") == 0, "it fits the tank or the gun");
    CHECK(mid_prefab_revert(world, muzzle, MID_PREFAB_SCOPE_COMPONENT, "mid_name::Name", err, sizeof err) == 1, "revert it");
    CHECK(mid_name_get(world, muzzle, buf, sizeof buf) == 6 && strcmp(buf, "Barrel") == 0, "Barrel again");

    mid_name_set(world, muzzle, "Muzzle");
    CHECK(mid_prefab_apply(world, root, MID_PREFAB_SCOPE_INSTANCE, NULL, MID_PREFAB_APPLY_NESTED, "Gun", err, sizeof err) == 1, "apply into the gun");
    CHECK(mid_prefab_to_json(world, "gun", buf, sizeof buf) > 0 && strstr(buf, "Muzzle") != NULL, "the gun has the new name");
    CHECK(mid_prefab_apply(world, root, MID_PREFAB_SCOPE_INSTANCE, NULL, 9, NULL, err, sizeof err) == MID_ECS_INVALID_ARGUMENT, "an unknown target is refused");

    CHECK(mid_prefab_stale(world, "tank", buf, sizeof buf) == 2 && strcmp(buf, "[]") == 0, "nothing is stale");

    CHECK(mid_ecs_world_despawn(world, muzzle) == MID_ECS_OK, "take the muzzle off");
    CHECK(mid_prefab_save_variant(world, root, "stubby", err, sizeof err) == MID_ECS_OK, "save as a variant");
    CHECK(mid_prefab_count(world) == 3, "three prefabs");
    uint64_t stubby = 0, gone = 0;
    CHECK(mid_prefab_spawn(world, "stubby", 0, &stubby, err, sizeof err) == MID_ECS_OK, "spawn the variant");
    CHECK(mid_prefab_node(world, stubby, "Gun/Barrel", &gone) == MID_ECS_NOT_FOUND, "it has no barrel");

    CHECK(mid_prefab_unpack(world, root, MID_PREFAB_UNPACK_COMPLETELY, err, sizeof err) == MID_ECS_OK, "unpack");
    CHECK(mid_prefab_changes(world, root, buf, sizeof buf) == MID_ECS_NOT_FOUND, "no longer an instance");
    mid_ecs_world_free(world);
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

    linked_prefabs();

    printf("\n=== %d check(s) failed ===\n", failures);
    return failures == 0 ? 0 : 1;
}
