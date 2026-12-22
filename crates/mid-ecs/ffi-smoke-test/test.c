// Real end-to-end FFI verification -- not a Rust unit test, an actual C
// program compiled with gcc and linked against libmid_ecs.so.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mid_ecs.h"

// Mirrors FfiHealth (mid-ecs/src/ffi.rs's own test type) exactly --
// #[repr(C)] { hp: u32 } on the Rust side. This is what a real C
// caller has to do: hand-write a matching struct for each component
// type it wants to read, the same way this whole file hand-writes
// mid_ecs.h to match ffi.rs.
typedef struct {
    uint32_t hp;
} FfiHealthC;

// Mirrors the filter fixture's FfiFlagA / FfiFlagB: #[repr(C)] { v: u32 }.
typedef struct {
    uint32_t v;
} FfiFlagC;

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
    else { printf("ok:   %s\n", msg); } \
} while (0)

// The first 4 bytes (a uint32_t) of `component`'s value for `entity`, found
// the way any C caller finds it: through the archetypes that hold the
// component. Returns 1 and sets *out if the entity has it, else 0.
static int u32_of(const MidEcsWorld *world, uint32_t component, uint64_t entity, uint32_t *out) {
    uint32_t archetypes[8];
    int32_t n = mid_ecs_world_archetypes_matching_static(world, &component, 1, NULL, 0, NULL, 0, archetypes, 8);
    for (int32_t i = 0; i < n; i++) {
        uint64_t ids[8];
        MidEcsFfiSpan span;
        int32_t count = mid_ecs_world_static_component_entity_ids(world, archetypes[i], component, ids, 8);
        if (count < 0 || mid_ecs_world_static_component_raw_span(world, archetypes[i], component, &span) != MID_ECS_OK) {
            continue;
        }
        for (int32_t r = 0; r < count; r++) {
            if (ids[r] == entity) {
                *out = *(const uint32_t *)((const uint8_t *)span.ptr + (size_t)r * span.stride);
                return 1;
            }
        }
    }
    return 0;
}

// The entity whose `component` value (its first 4 bytes, a uint32_t) is
// `value`, found through the archetypes that hold the component. Returns 1 and
// sets *out if there is one, else 0.
static int entity_with_u32(const MidEcsWorld *world, uint32_t component, uint32_t value, uint64_t *out) {
    uint32_t archetypes[8];
    int32_t n = mid_ecs_world_archetypes_matching_static(world, &component, 1, NULL, 0, NULL, 0, archetypes, 8);
    for (int32_t i = 0; i < n; i++) {
        uint64_t ids[8];
        MidEcsFfiSpan span;
        int32_t count = mid_ecs_world_static_component_entity_ids(world, archetypes[i], component, ids, 8);
        if (count < 0 || mid_ecs_world_static_component_raw_span(world, archetypes[i], component, &span) != MID_ECS_OK) {
            continue;
        }
        for (int32_t r = 0; r < count; r++) {
            if (*(const uint32_t *)((const uint8_t *)span.ptr + (size_t)r * span.stride) == value) {
                *out = ids[r];
                return 1;
            }
        }
    }
    return 0;
}

#ifdef MID_ECS_REFLECT
// The n-th (from 0) `"entity":<digits>` in a query reply, as a number.
static uint64_t nth_entity(const char *json, int n) {
    const char *p = json;
    for (int i = 0; i <= n; i++) {
        p = strstr(p, "\"entity\":");
        if (p == NULL) {
            return 0;
        }
        p += strlen("\"entity\":");
    }
    return strtoull(p, NULL, 10);
}
#endif

int main(void) {
    printf("=== mid-ecs FFI: real C program, real gcc, real link against libmid_ecs.so ===\n\n");

    // --- World lifecycle ---
    MidEcsWorld *world = mid_ecs_world_new();
    CHECK(world != NULL, "world_new returns non-null handle");
    CHECK(mid_ecs_world_entity_count(world) == 0, "fresh world has zero entities");

    // --- spawn / is_alive / entity_count ---
    uint64_t e1 = mid_ecs_world_spawn(world);
    CHECK(mid_ecs_world_is_alive(world, e1), "freshly spawned entity is alive");
    CHECK(mid_ecs_world_entity_count(world) == 1, "entity_count is 1 after one spawn");

    uint64_t e2 = mid_ecs_world_spawn(world);
    CHECK(e1 != e2, "two spawns return distinct packed entity values");
    CHECK(mid_ecs_world_entity_count(world) == 2, "entity_count is 2 after two spawns");

    // --- despawn ---
    int32_t status = mid_ecs_world_despawn(world, e1);
    CHECK(status == MID_ECS_OK, "despawn of a live entity returns MID_ECS_OK");
    CHECK(!mid_ecs_world_is_alive(world, e1), "despawned entity is no longer alive");
    CHECK(mid_ecs_world_entity_count(world) == 1, "entity_count drops to 1 after despawn");
    CHECK(mid_ecs_world_is_alive(world, e2), "e2 is untouched by e1's despawn");

    // --- despawn again: safe no-op, not a crash ---
    int32_t second = mid_ecs_world_despawn(world, e1);
    CHECK(second == MID_ECS_NOT_ALIVE, "despawning an already-dead entity returns MID_ECS_NOT_ALIVE, not OK");

    // --- generational safety through the real packed u64, through real C memory ---
    uint64_t e3 = mid_ecs_world_spawn(world); // reuses e1's freed slot, real allocator state
    CHECK(!mid_ecs_world_is_alive(world, e1), "the stale packed e1 value must not read as alive after slot reuse");
    CHECK(mid_ecs_world_is_alive(world, e3), "e3 (the entity that reused the slot) is alive");

    // --- bogus packed value: safe, never a crash ---
    uint64_t bogus = 0xFFFFFFFFFFFFFFFFULL;
    CHECK(!mid_ecs_world_is_alive(world, bogus), "a bogus packed u64 reads as not alive, not a crash");
    int32_t bogus_despawn = mid_ecs_world_despawn(world, bogus);
    CHECK(bogus_despawn == MID_ECS_NOT_ALIVE, "despawning a bogus packed u64 returns MID_ECS_NOT_ALIVE, not a crash");

    // --- NULL world: every function has a documented safe path ---
    CHECK(mid_ecs_world_spawn(NULL) == 0, "spawn on NULL world returns 0, not a crash");
    CHECK(!mid_ecs_world_is_alive(NULL, e2), "is_alive on NULL world returns false, not a crash");
    CHECK(mid_ecs_world_entity_count(NULL) == 0, "entity_count on NULL world returns 0, not a crash");
    CHECK(mid_ecs_world_despawn(NULL, e2) == MID_ECS_NULL_POINTER, "despawn on NULL world returns MID_ECS_NULL_POINTER");

    // --- lookup_ffi_component_id: real component_id has to come from
    // this C program's own name lookup, since register_ffi_* itself
    // isn't exposed to C at all (it's generic) ---
    uint32_t never_registered = mid_ecs_world_lookup_ffi_component_id(world, "NeverRegistered");
    CHECK(never_registered == MID_ECS_INVALID_ID, "looking up an unregistered name returns MID_ECS_INVALID_ID");
    CHECK(mid_ecs_world_lookup_ffi_component_id(NULL, "Health") == MID_ECS_INVALID_ID, "lookup on NULL world returns MID_ECS_INVALID_ID");
    CHECK(mid_ecs_world_lookup_ffi_component_id(world, NULL) == MID_ECS_INVALID_ID, "lookup with NULL name returns MID_ECS_INVALID_ID");

    mid_ecs_world_free(world);
    mid_ecs_world_free(NULL); // documented safe no-op

    // === Component-data round trip, through a real, separately-compiled
    // === C program reading real memory Rust laid out -- not a Rust unit
    // === test calling the same extern "C" fn from the same binary.
    MidEcsWorld *fixture = mid_ecs_test_fixture_world_new();
    CHECK(fixture != NULL, "test_fixture_world_new returns non-null handle");

    // --- Sparse Shell: lookup -> raw_span -> entity_ids ---
    uint32_t health_id = mid_ecs_world_lookup_ffi_component_id(fixture, "FfiHealth");
    CHECK(health_id != MID_ECS_INVALID_ID, "FfiHealth resolves to a real component_id");

    MidEcsFfiSpan span;
    int32_t span_status = mid_ecs_world_component_raw_span(fixture, health_id, &span);
    CHECK(span_status == MID_ECS_OK, "component_raw_span on a real registered id returns MID_ECS_OK");
    CHECK(span.count == 2, "component_raw_span sees both fixture entities");
    CHECK(span.stride == sizeof(FfiHealthC), "span.stride matches the real C struct size");
    const FfiHealthC *health = (const FfiHealthC *)span.ptr;
    CHECK(health[0].hp == 10 && health[1].hp == 20, "raw component bytes match the fixture's real Rust-side values, read through a real C struct");

    // Query mode first (NULL buffer), matching the documented idiom.
    int32_t queried_count = mid_ecs_world_component_entity_ids(fixture, health_id, NULL, 0);
    CHECK(queried_count == 2, "component_entity_ids query mode reports the real count");

    uint64_t entity_ids[2];
    int32_t written = mid_ecs_world_component_entity_ids(fixture, health_id, entity_ids, 2);
    CHECK(written == 2, "component_entity_ids fills exactly 2 real entity ids");
    CHECK(mid_ecs_world_is_alive(fixture, entity_ids[0]) && mid_ecs_world_is_alive(fixture, entity_ids[1]),
          "the packed entity ids read back from C are real, live entities in this world");
    CHECK(entity_ids[0] != entity_ids[1], "the two correlated entity ids are distinct");

    uint64_t too_small_buf[1];
    int32_t too_small = mid_ecs_world_component_entity_ids(fixture, health_id, too_small_buf, 1);
    CHECK(too_small == MID_ECS_BUFFER_TOO_SMALL, "a too-small non-null buffer returns MID_ECS_BUFFER_TOO_SMALL, not a partial fill");

    // --- Archetype Core: lookup -> archetypes_with -> raw_span -> entity_ids ---
    uint32_t static_health_id = mid_ecs_world_lookup_ffi_static_component_id(fixture, "FfiHealthStatic");
    CHECK(static_health_id != MID_ECS_INVALID_ID, "FfiHealthStatic resolves to a real component_id");

    int32_t archetype_count = mid_ecs_world_archetypes_with_static_component(fixture, static_health_id, NULL, 0);
    CHECK(archetype_count == 1, "both fixture entities share exactly one archetype");

    uint32_t archetype_ids[1];
    int32_t archetypes_written = mid_ecs_world_archetypes_with_static_component(fixture, static_health_id, archetype_ids, 1);
    CHECK(archetypes_written == 1, "archetypes_with_static_component fills exactly 1 real archetype id");

    MidEcsFfiSpan static_span;
    int32_t static_span_status = mid_ecs_world_static_component_raw_span(fixture, archetype_ids[0], static_health_id, &static_span);
    CHECK(static_span_status == MID_ECS_OK, "static_component_raw_span on a real (archetype_id, component_id) pair returns MID_ECS_OK");
    CHECK(static_span.count == 2, "static_component_raw_span sees both fixture entities");
    const FfiHealthC *static_health = (const FfiHealthC *)static_span.ptr;
    CHECK(static_health[0].hp == 100 && static_health[1].hp == 200, "Archetype Core raw bytes match the fixture's real Rust-side values");

    uint64_t static_entity_ids[2];
    int32_t static_written = mid_ecs_world_static_component_entity_ids(fixture, archetype_ids[0], static_health_id, static_entity_ids, 2);
    CHECK(static_written == 2, "static_component_entity_ids fills exactly 2 real entity ids");
    CHECK(mid_ecs_world_is_alive(fixture, static_entity_ids[0]) && mid_ecs_world_is_alive(fixture, static_entity_ids[1]),
          "the Archetype Core correlated entity ids are real, live entities in this world");

    // --- NotFound paths, on the real populated fixture, not just an empty world ---
    MidEcsFfiSpan bogus_span;
    CHECK(mid_ecs_world_component_raw_span(fixture, MID_ECS_INVALID_ID, &bogus_span) == MID_ECS_NOT_FOUND,
          "raw_span on a never-registered id is MID_ECS_NOT_FOUND, even on a populated world");
    CHECK(mid_ecs_world_static_component_raw_span(fixture, archetype_ids[0], MID_ECS_INVALID_ID, &bogus_span) == MID_ECS_NOT_FOUND,
          "static raw_span with a never-registered component_id is MID_ECS_NOT_FOUND, even for a real archetype_id");

    mid_ecs_world_free(fixture);

    // --- Filtered archetype enumeration (with/without id lists) ---
    MidEcsWorld *fw = mid_ecs_test_filter_fixture_world_new();
    uint32_t h = mid_ecs_world_lookup_ffi_static_component_id(fw, "FfiHealthStatic");
    uint32_t fa = mid_ecs_world_lookup_ffi_static_component_id(fw, "FfiFlagA");
    uint32_t fb = mid_ecs_world_lookup_ffi_static_component_id(fw, "FfiFlagB");
    CHECK(h != MID_ECS_INVALID_ID && fa != MID_ECS_INVALID_ID && fb != MID_ECS_INVALID_ID,
          "the filter fixture's three component names all resolve");

    // Sum Health.hp and count rows across every archetype matching the
    // filter, exactly as a C caller would. Every enumerated archetype must
    // resolve through raw_span with MID_ECS_OK, including the zero-row
    // intermediates.
    uint32_t sum_hp = 0, rows = 0, archetypes_seen = 0;
    bool all_ok = true;
#define WALK(with_arr, nwith, without_arr, nwithout, anyof_arr, nanyof) do { \
        sum_hp = 0; rows = 0; archetypes_seen = 0; all_ok = true; \
        uint32_t ids[16]; \
        int32_t n = mid_ecs_world_archetypes_matching_static(fw, (with_arr), (nwith), (without_arr), (nwithout), (anyof_arr), (nanyof), ids, 16); \
        if (n < 0) { all_ok = false; n = 0; } \
        archetypes_seen = (uint32_t)n; \
        for (int32_t i = 0; i < n; i++) { \
            MidEcsFfiSpan sp; \
            if (mid_ecs_world_static_component_raw_span(fw, ids[i], h, &sp) != MID_ECS_OK) { all_ok = false; continue; } \
            const FfiHealthC *hp = (const FfiHealthC *)sp.ptr; \
            for (size_t r = 0; r < sp.count; r++) { sum_hp += hp[r].hp; rows++; } \
        } \
    } while (0)

    uint32_t w_h[] = { h };
    uint32_t w_ha[] = { h, fa };
    uint32_t wo_a[] = { fa };
    uint32_t wo_b[] = { fb };
    uint32_t wo_ab[] = { fa, fb };
    uint32_t ao_ab[] = { fa, fb };

    WALK(w_h, 1, NULL, 0, NULL, 0);
    CHECK(all_ok && archetypes_seen == 4 && rows == 3 && sum_hp == 6,
          "with {Health}: 4 archetypes (one zero-row), 3 rows, hp 1+2+3, every raw_span OK");
    WALK(w_h, 1, wo_a, 1, NULL, 0);
    CHECK(all_ok && archetypes_seen == 2 && rows == 1 && sum_hp == 1,
          "with {Health} without {FlagA}: only e1's row, plus the zero-row {FlagB, Health}");
    WALK(w_ha, 2, NULL, 0, NULL, 0);
    CHECK(all_ok && archetypes_seen == 2 && rows == 2 && sum_hp == 5,
          "with {Health, FlagA}: e2 and e3, hp 2+3");
    WALK(w_ha, 2, wo_b, 1, NULL, 0);
    CHECK(all_ok && archetypes_seen == 1 && rows == 1 && sum_hp == 2,
          "with {Health, FlagA} without {FlagB}: e2 only");
    WALK(w_h, 1, wo_ab, 2, NULL, 0);
    CHECK(all_ok && archetypes_seen == 1 && rows == 1 && sum_hp == 1,
          "with {Health} without {FlagA, FlagB}: e1 only");
    // any_of {FlagA, FlagB}: e2 (FlagA) and e3 (FlagA and FlagB), not e1.
    WALK(w_h, 1, NULL, 0, ao_ab, 2);
    CHECK(all_ok && archetypes_seen == 3 && rows == 2 && sum_hp == 5,
          "with {Health} any_of {FlagA, FlagB}: 3 archetypes (the zero-row"
          " {FlagB, Health} has FlagB in its signature too), e2 and e3's rows, hp 2+3");
    // Empty any_of is "no constraint", identical to the plain with/without
    // case above.
    WALK(w_h, 1, NULL, 0, NULL, 0);
    int32_t no_any_of_seen = (int32_t)archetypes_seen;
    WALK(w_h, 1, NULL, 0, ao_ab, 0);
    CHECK(all_ok && (int32_t)archetypes_seen == no_any_of_seen,
          "an empty any_of list (non-NULL pointer, zero length) is still 'no constraint'");

    // --- Three components plus optional terms, from the same calls ---
    // Rust's World::query_data::<(Entity, &Health, &FlagA, &FlagB)> is
    // `with = {Health, FlagA, FlagB}` here. Its Option<&FlagA> and
    // Has<FlagB> terms are a per-archetype status check: raw_span is
    // MID_ECS_OK when the archetype's signature holds the component and
    // MID_ECS_NOT_FOUND when it does not. There is no dedicated C function
    // for this: an item tuple cannot cross a C ABI, and these calls already
    // carry everything it needs.
    {
        uint32_t w_hab[] = { h, fa, fb };
        uint32_t ids3[16];
        int32_t n3 = mid_ecs_world_archetypes_matching_static(fw, w_hab, 3, NULL, 0, NULL, 0, ids3, 16);
        uint32_t rows3 = 0, sum_h3 = 0, sum_fa3 = 0, sum_fb3 = 0;
        bool ok3 = (n3 == 1);
        for (int32_t i = 0; i < n3; i++) {
            MidEcsFfiSpan hs, as, bs;
            if (mid_ecs_world_static_component_raw_span(fw, ids3[i], h, &hs) != MID_ECS_OK ||
                mid_ecs_world_static_component_raw_span(fw, ids3[i], fa, &as) != MID_ECS_OK ||
                mid_ecs_world_static_component_raw_span(fw, ids3[i], fb, &bs) != MID_ECS_OK) { ok3 = false; continue; }
            if (hs.count != as.count || hs.count != bs.count) ok3 = false;
            for (size_t r = 0; r < hs.count; r++) {
                sum_h3 += ((const FfiHealthC *)hs.ptr)[r].hp;
                sum_fa3 += ((const FfiFlagC *)as.ptr)[r].v;
                sum_fb3 += ((const FfiFlagC *)bs.ptr)[r].v;
                rows3++;
            }
        }
        CHECK(ok3 && rows3 == 1 && sum_h3 == 3 && sum_fa3 == 30 && sum_fb3 == 300,
              "three-component query, with {Health, FlagA, FlagB}: one archetype, e3's row, hp 3 / FlagA 30 / FlagB 300 in step");

        uint32_t ids_o[16];
        int32_t no = mid_ecs_world_archetypes_matching_static(fw, w_h, 1, NULL, 0, NULL, 0, ids_o, 16);
        uint32_t total_o = 0, some_a = 0, none_a = 0, sum_a = 0, has_b = 0;
        bool ok_o = (no == 4);
        for (int32_t i = 0; i < no; i++) {
            MidEcsFfiSpan hs, as, bs;
            if (mid_ecs_world_static_component_raw_span(fw, ids_o[i], h, &hs) != MID_ECS_OK) { ok_o = false; continue; }
            int32_t a_status = mid_ecs_world_static_component_raw_span(fw, ids_o[i], fa, &as);
            int32_t b_status = mid_ecs_world_static_component_raw_span(fw, ids_o[i], fb, &bs);
            if ((a_status != MID_ECS_OK && a_status != MID_ECS_NOT_FOUND) ||
                (b_status != MID_ECS_OK && b_status != MID_ECS_NOT_FOUND)) { ok_o = false; continue; }
            for (size_t r = 0; r < hs.count; r++) {
                total_o++;
                if (a_status == MID_ECS_OK) { some_a++; sum_a += ((const FfiFlagC *)as.ptr)[r].v; }
                else { none_a++; }
                if (b_status == MID_ECS_OK) { has_b++; }
            }
        }
        CHECK(ok_o && total_o == 3 && some_a == 2 && none_a == 1 && sum_a == 50 && has_b == 1,
              "Option<FlagA> / Has<FlagB> over {Health}: raw_span OK = present, NOT_FOUND = absent; 2 rows with FlagA (20+30), 1 without, 1 with FlagB");
    }

    CHECK(mid_ecs_world_archetypes_matching_static(fw, NULL, 0, NULL, 0, NULL, 0, NULL, 0) == 6,
          "three empty lists (NULL, 0) match every archetype, the empty one included");
    CHECK(mid_ecs_world_archetypes_matching_static(fw, NULL, 1, NULL, 0, NULL, 0, NULL, 0) == MID_ECS_NULL_POINTER,
          "a NULL id list with a non-zero length is MID_ECS_NULL_POINTER");
    CHECK(mid_ecs_world_archetypes_matching_static(NULL, w_h, 1, NULL, 0, NULL, 0, NULL, 0) == MID_ECS_NULL_POINTER,
          "a NULL world is MID_ECS_NULL_POINTER");
    CHECK(mid_ecs_world_archetypes_matching_static(fw, w_h, 1, NULL, 0, NULL, 1, NULL, 0) == MID_ECS_NULL_POINTER,
          "a NULL any_of_ids with a non-zero length is MID_ECS_NULL_POINTER");
    uint32_t bogus_ids[] = { MID_ECS_INVALID_ID };
    CHECK(mid_ecs_world_archetypes_matching_static(fw, bogus_ids, 1, NULL, 0, NULL, 0, NULL, 0) == 0,
          "a never-registered id in with_ids matches nothing, and is not an error");
    CHECK(mid_ecs_world_archetypes_matching_static(fw, w_h, 1, NULL, 0, bogus_ids, 1, NULL, 0) == 0,
          "any_of naming only a never-registered id matches nothing, even though with_ids alone would");
    uint32_t small_buf[1];
    CHECK(mid_ecs_world_archetypes_matching_static(fw, w_h, 1, NULL, 0, NULL, 0, small_buf, 1) == MID_ECS_BUFFER_TOO_SMALL,
          "a too-small buffer is MID_ECS_BUFFER_TOO_SMALL, not a partial fill");

    // --- Statistics: counts and per-archetype rows ---
    // The filter fixture holds {}, {H}, {H,A}, {B}, {B,H}, {B,H,A}: six
    // archetypes, three entities (one each in {H}, {H,A}, {B,H,A}).
    {
        CHECK(mid_ecs_world_archetype_count(fw) == 6,
              "archetype_count: six archetypes, the empty one and the zero-row intermediates included");
        CHECK(mid_ecs_world_component_type_count(fw) == 0,
              "component_type_count: the fixture inserts nothing into the Sparse Shell");
        CHECK(mid_ecs_world_archetype_count(NULL) == 0 && mid_ecs_world_component_type_count(NULL) == 0,
              "both counts are 0 on a NULL world, not a crash");
        CHECK(mid_ecs_world_observer_count(fw) == 0 && mid_ecs_world_observer_count(NULL) == 0,
              "observer_count: 0 for a world C cannot add an observer to, and 0 on a NULL world");

        uint32_t every[16];
        int32_t n_every = mid_ecs_world_archetypes_matching_static(fw, NULL, 0, NULL, 0, NULL, 0, every, 16);
        bool stats_ok = (n_every == 6) && ((size_t)n_every == mid_ecs_world_archetype_count(fw));
        size_t total = 0, empty_tables = 0, most_components = 0;
        for (int32_t i = 0; stats_ok && i < n_every; i++) {
            size_t r = (size_t)-1;
            if (mid_ecs_world_archetype_row_count(fw, every[i], &r) != MID_ECS_OK || r == (size_t)-1) { stats_ok = false; break; }
            total += r;
            if (r == 0) empty_tables++;
            int32_t nc = mid_ecs_world_archetype_components(fw, every[i], NULL, 0);
            uint32_t comps[8];
            if (nc < 0 || nc > 8 || mid_ecs_world_archetype_components(fw, every[i], comps, 8) != nc) { stats_ok = false; break; }
            if ((size_t)nc > most_components) most_components = (size_t)nc;
            for (int32_t j = 0; j < nc; j++) {
                char name[256];
                int32_t len = mid_ecs_world_static_component_name(fw, comps[j], NULL, 0);
                if (len <= 0 || len >= (int32_t)sizeof name ||
                    mid_ecs_world_static_component_name(fw, comps[j], name, sizeof name) != len ||
                    strlen(name) != (size_t)len) { stats_ok = false; break; }
            }
        }
        CHECK(stats_ok && total == 3 && empty_tables == 3 && most_components == 3,
              "walking every archetype: rows add up to the 3 entities, 3 tables are empty, the widest has 3 components, every component has a name whose strlen is the returned length");

        // The one archetype holding all three components, and what its
        // components are called.
        uint32_t w_all[] = { h, fa, fb };
        uint32_t full[4];
        int32_t n_full = mid_ecs_world_archetypes_matching_static(fw, w_all, 3, NULL, 0, NULL, 0, full, 4);
        size_t full_rows = 0;
        CHECK(n_full == 1 && mid_ecs_world_archetype_row_count(fw, full[0], &full_rows) == MID_ECS_OK && full_rows == 1,
              "the archetype with all three components has exactly e3's one row");
        uint32_t full_comps[3];
        CHECK(mid_ecs_world_archetype_components(fw, full[0], full_comps, 3) == 3,
              "its signature lists three component ids");
        uint32_t sorted_ids[3] = { h, fa, fb };
        for (int a = 0; a < 3; a++) for (int b = a + 1; b < 3; b++)
            if (sorted_ids[b] < sorted_ids[a]) { uint32_t t = sorted_ids[a]; sorted_ids[a] = sorted_ids[b]; sorted_ids[b] = t; }
        CHECK(memcmp(full_comps, sorted_ids, sizeof sorted_ids) == 0, "in id order, and they are the ids lookup returned");
        char name_h[256], name_a[256], name_b[256];
        CHECK(mid_ecs_world_static_component_name(fw, h, name_h, sizeof name_h) > 0 && strstr(name_h, "MidEcsTestHealthStatic") != NULL,
              "the Health component's name is its Rust type name");
        CHECK(mid_ecs_world_static_component_name(fw, fa, name_a, sizeof name_a) > 0 && strstr(name_a, "MidEcsTestFlagA") != NULL,
              "FlagA's name is its Rust type name");
        CHECK(mid_ecs_world_static_component_name(fw, fb, name_b, sizeof name_b) > 0 && strstr(name_b, "MidEcsTestFlagB") != NULL,
              "FlagB's name is its Rust type name");

        // Buffer idiom and error paths.
        int32_t name_len = mid_ecs_world_static_component_name(fw, h, NULL, 0);
        char tight[256];
        memset(tight, 'x', sizeof tight);
        CHECK(name_len == (int32_t)strlen(name_h) &&
              mid_ecs_world_static_component_name(fw, h, tight, (size_t)name_len) == MID_ECS_BUFFER_TOO_SMALL &&
              tight[0] == 'x',
              "a buffer with room for the text but not its NUL is MID_ECS_BUFFER_TOO_SMALL and is left untouched");
        CHECK(mid_ecs_world_static_component_name(fw, h, tight, (size_t)name_len + 1) == name_len && tight[name_len] == '\0',
              "length + 1 is enough, and the string is NUL-terminated");
        uint32_t two[2];
        CHECK(mid_ecs_world_archetype_components(fw, full[0], two, 2) == MID_ECS_BUFFER_TOO_SMALL,
              "a too-small components buffer is MID_ECS_BUFFER_TOO_SMALL, not a partial fill");
        size_t rows_out = 777;
        CHECK(mid_ecs_world_archetype_row_count(fw, 1000, &rows_out) == MID_ECS_NOT_FOUND && rows_out == 777,
              "row_count of an archetype that does not exist is MID_ECS_NOT_FOUND and *out_rows is left alone");
        CHECK(mid_ecs_world_archetype_components(fw, 1000, NULL, 0) == MID_ECS_NOT_FOUND,
              "components of an archetype that does not exist is MID_ECS_NOT_FOUND");
        CHECK(mid_ecs_world_static_component_name(fw, 9999, NULL, 0) == MID_ECS_NOT_FOUND,
              "the name of a component id nobody was given is MID_ECS_NOT_FOUND");
        CHECK(mid_ecs_world_archetype_row_count(NULL, 0, &rows_out) == MID_ECS_NULL_POINTER &&
              mid_ecs_world_archetype_row_count(fw, 0, NULL) == MID_ECS_NULL_POINTER &&
              mid_ecs_world_archetype_components(NULL, 0, NULL, 0) == MID_ECS_NULL_POINTER &&
              mid_ecs_world_static_component_name(NULL, 0, NULL, 0) == MID_ECS_NULL_POINTER,
              "a NULL world (or NULL out_rows) is MID_ECS_NULL_POINTER on every stats function");

        // A world with a Shell type: the other fixture has FfiHealth in the Sparse Shell.
        MidEcsWorld *sw = mid_ecs_test_fixture_world_new();
        CHECK(mid_ecs_world_component_type_count(sw) == 1 && mid_ecs_world_archetype_count(sw) == 2,
              "the shell fixture: one Sparse Shell type with storage, and two archetypes (empty + {FfiHealthStatic})");
        mid_ecs_world_free(sw);
    }
    mid_ecs_world_free(fw);

    // --- Resources: lookup / read / write / remove ---
    typedef struct { float delta; uint32_t frame; } FfiTimeC;
    MidEcsWorld *rw = mid_ecs_test_resource_fixture_world_new();
    uint32_t time_id = mid_ecs_world_lookup_ffi_resource_id(rw, "FfiTime");
    uint32_t gravity_id = mid_ecs_world_lookup_ffi_resource_id(rw, "FfiGravity");
    CHECK(time_id != MID_ECS_INVALID_ID && gravity_id != MID_ECS_INVALID_ID && time_id != gravity_id,
          "both resource names resolve to distinct resource ids");
    CHECK(mid_ecs_world_lookup_ffi_resource_id(rw, "Nope") == MID_ECS_INVALID_ID,
          "an unregistered resource name is MID_ECS_INVALID_ID");

    MidEcsFfiSpan time_span;
    CHECK(mid_ecs_world_resource_raw_span(rw, time_id, &time_span) == MID_ECS_OK, "resource_raw_span on FfiTime is MID_ECS_OK");
    CHECK(time_span.count == 1 && time_span.stride == sizeof(FfiTimeC), "the span is one element of the registered size");
    const FfiTimeC *time_view = (const FfiTimeC *)time_span.ptr;
    CHECK(time_view->delta == 0.016f && time_view->frame == 7, "the fixture's inserted value reads back through C memory");

    MidEcsFfiSpan gravity_span;
    CHECK(mid_ecs_world_resource_raw_span(rw, gravity_id, &gravity_span) == MID_ECS_OK && gravity_span.count == 0,
          "a registered but not inserted resource is MID_ECS_OK with count 0");
    CHECK(mid_ecs_world_resource_raw_span(rw, 999, &gravity_span) == MID_ECS_NOT_FOUND,
          "a resource_id that was never issued is MID_ECS_NOT_FOUND");

    FfiTimeC next_time = { 0.033f, 8 };
    CHECK(mid_ecs_world_resource_write(rw, time_id, (const uint8_t *)&next_time, sizeof next_time) == MID_ECS_OK,
          "resource_write of a correctly sized value is MID_ECS_OK");
    MidEcsFfiSpan time_span_after;
    mid_ecs_world_resource_raw_span(rw, time_id, &time_span_after);
    CHECK(time_span_after.ptr == time_span.ptr, "the write updated the value in place (same address)");
    CHECK(time_view->delta == 0.033f && time_view->frame == 8, "the span taken before the write sees the new value");

    uint8_t too_short[4] = { 0 };
    CHECK(mid_ecs_world_resource_write(rw, time_id, too_short, sizeof too_short) == MID_ECS_SIZE_MISMATCH,
          "a wrong-sized write is MID_ECS_SIZE_MISMATCH");
    CHECK(time_view->delta == 0.033f && time_view->frame == 8, "and it changed nothing");

    float g = 9.8f;
    CHECK(mid_ecs_world_resource_write(rw, gravity_id, (const uint8_t *)&g, sizeof g) == MID_ECS_OK,
          "writing a registered but not inserted resource inserts it");
    mid_ecs_world_resource_raw_span(rw, gravity_id, &gravity_span);
    CHECK(gravity_span.count == 1 && *(const float *)gravity_span.ptr == 9.8f, "the inserted resource reads back");

    CHECK(mid_ecs_world_resource_write(rw, 999, (const uint8_t *)&g, sizeof g) == MID_ECS_NOT_FOUND,
          "writing an id that was never issued is MID_ECS_NOT_FOUND");
    CHECK(mid_ecs_world_resource_write(rw, time_id, NULL, sizeof next_time) == MID_ECS_NULL_POINTER,
          "NULL bytes with a non-zero length is MID_ECS_NULL_POINTER");
    CHECK(mid_ecs_world_resource_write(NULL, time_id, (const uint8_t *)&next_time, sizeof next_time) == MID_ECS_NULL_POINTER,
          "a NULL world is MID_ECS_NULL_POINTER");

    CHECK(mid_ecs_world_resource_remove(rw, time_id) == MID_ECS_OK, "resource_remove of an inserted resource is MID_ECS_OK");
    mid_ecs_world_resource_raw_span(rw, time_id, &time_span_after);
    CHECK(time_span_after.count == 0, "after remove the span is empty");
    CHECK(mid_ecs_world_resource_remove(rw, time_id) == MID_ECS_NOT_FOUND, "removing it again is MID_ECS_NOT_FOUND");
    mid_ecs_world_free(rw);

    // --- Resource change detection: added / changed since a tick you kept ---
    {
        MidEcsWorld *cw = mid_ecs_test_resource_fixture_world_new();
        uint32_t cd_time = mid_ecs_world_lookup_ffi_resource_id(cw, "FfiTime");
        uint32_t cd_gravity = mid_ecs_world_lookup_ffi_resource_id(cw, "FfiGravity");
        uint32_t cd_t0 = mid_ecs_world_change_tick(cw);

        CHECK(mid_ecs_world_resource_added_since(cw, cd_time, 0) == 1
                  && mid_ecs_world_resource_changed_since(cw, cd_time, 0) == 1,
              "an inserted resource is added and changed since tick 0");
        CHECK(mid_ecs_world_resource_added_since(cw, cd_gravity, 0) == 0
                  && mid_ecs_world_resource_changed_since(cw, cd_gravity, 0) == 0,
              "a registered but not inserted resource is neither");
        CHECK(mid_ecs_world_resource_added_since(cw, cd_time, cd_t0) == 0,
              "a change in the same tick as last_run is not reported");

        mid_ecs_world_increment_change_tick(cw);
        float cd_g = 9.8f;
        CHECK(mid_ecs_world_resource_write(cw, cd_gravity, (const uint8_t *)&cd_g, sizeof cd_g) == MID_ECS_OK
                  && mid_ecs_world_resource_added_since(cw, cd_gravity, cd_t0) == 1
                  && mid_ecs_world_resource_changed_since(cw, cd_gravity, cd_t0) == 1
                  && mid_ecs_world_resource_changed_since(cw, cd_time, cd_t0) == 0,
              "writing an absent resource adds it; the other resource is untouched");

        uint32_t cd_t1 = mid_ecs_world_change_tick(cw);
        mid_ecs_world_increment_change_tick(cw);
        float cd_g2 = 1.6f;
        CHECK(mid_ecs_world_resource_write(cw, cd_gravity, (const uint8_t *)&cd_g2, sizeof cd_g2) == MID_ECS_OK
                  && mid_ecs_world_resource_added_since(cw, cd_gravity, cd_t1) == 0
                  && mid_ecs_world_resource_changed_since(cw, cd_gravity, cd_t1) == 1,
              "replacing a value is a change, not an addition");

        MidEcsFfiSpan cd_span;
        mid_ecs_world_resource_raw_span(cw, cd_gravity, &cd_span);
        uint32_t cd_t2 = mid_ecs_world_change_tick(cw);
        mid_ecs_world_increment_change_tick(cw);
        CHECK(mid_ecs_world_resource_changed_since(cw, cd_gravity, cd_t2) == 0,
              "reading through a span is not a change");

        CHECK(mid_ecs_world_resource_remove(cw, cd_gravity) == MID_ECS_OK
                  && mid_ecs_world_resource_changed_since(cw, cd_gravity, cd_t2) == 0,
              "a removed resource is neither added nor changed");
        mid_ecs_world_increment_change_tick(cw);
        CHECK(mid_ecs_world_resource_write(cw, cd_gravity, (const uint8_t *)&cd_g, sizeof cd_g) == MID_ECS_OK
                  && mid_ecs_world_resource_added_since(cw, cd_gravity, cd_t2) == 1,
              "removed and written again is a new addition");

        CHECK(mid_ecs_world_resource_added_since(cw, 999, 0) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_resource_changed_since(cw, 999, 0) == MID_ECS_NOT_FOUND,
              "a resource_id that was never issued is MID_ECS_NOT_FOUND");
        CHECK(mid_ecs_world_resource_added_since(NULL, cd_time, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_resource_changed_since(NULL, cd_time, 0) == MID_ECS_NULL_POINTER,
              "a NULL world is MID_ECS_NULL_POINTER");
        uint32_t cd_t3 = mid_ecs_world_change_tick(cw);
        mid_ecs_world_increment_change_tick(cw);
        uint8_t cd_short[2] = { 1, 2 };
        CHECK(mid_ecs_world_resource_write(cw, cd_gravity, cd_short, sizeof cd_short) == MID_ECS_SIZE_MISMATCH
                  && mid_ecs_world_resource_changed_since(cw, cd_gravity, cd_t3) == 0,
              "a refused write stamps nothing");
        mid_ecs_world_free(cw);
    }

    // --- Change detection: added / changed rows ---
    MidEcsWorld *cw = mid_ecs_test_change_fixture_world_new();
    uint32_t ch_id = mid_ecs_world_lookup_ffi_static_component_id(cw, "FfiHealthStatic");
    CHECK(ch_id != MID_ECS_INVALID_ID, "change fixture: FfiHealthStatic resolves");
    uint32_t ch_arch[8];
    int32_t ch_arch_n = mid_ecs_world_archetypes_matching_static(cw, &ch_id, 1, NULL, 0, NULL, 0, ch_arch, 8);
    // The fixture's entities were spawned into the empty archetype and
    // migrated, so exactly one archetype holds Health and it is populated.
    CHECK(ch_arch_n == 1, "change fixture: exactly one archetype holds Health");
    uint32_t ch_a = ch_arch[0];

    CHECK(mid_ecs_world_change_tick(cw) == 2, "fixture leaves the change tick at 2");
    CHECK(mid_ecs_world_change_tick(NULL) == 0, "change_tick on a NULL world is 0");
    CHECK(mid_ecs_world_increment_change_tick(NULL) == 0, "increment_change_tick on a NULL world is 0");

    uint32_t ch_rows[8];
    // A fresh tracker (last_run 0) sees all three rows as added and changed.
    CHECK(mid_ecs_world_static_component_added_rows(cw, ch_a, ch_id, 0, NULL, 0) == 3,
          "NULL buffer queries the added-row count: 3 for a fresh tracker");
    CHECK(mid_ecs_world_static_component_added_rows(cw, ch_a, ch_id, 0, ch_rows, 8) == 3
              && ch_rows[0] == 0 && ch_rows[1] == 1 && ch_rows[2] == 2,
          "fresh tracker: added rows are 0, 1, 2 in ascending order");
    CHECK(mid_ecs_world_static_component_changed_rows(cw, ch_a, ch_id, 0, ch_rows, 8) == 3,
          "fresh tracker: all three rows are also changed");
    CHECK(mid_ecs_world_static_component_added_rows(cw, ch_a, ch_id, 0, ch_rows, 2) == MID_ECS_BUFFER_TOO_SMALL,
          "a too-small buffer is MID_ECS_BUFFER_TOO_SMALL, not a partial fill");

    // Having read the tick, the tracker sees nothing.
    uint32_t last_run = mid_ecs_world_change_tick(cw);
    CHECK(mid_ecs_world_static_component_added_rows(cw, ch_a, ch_id, last_run, NULL, 0) == 0
              && mid_ecs_world_static_component_changed_rows(cw, ch_a, ch_id, last_run, NULL, 0) == 0,
          "after last_run = change_tick, nothing is added or changed");

    // One frame of Rust-side game code: hp 2 -> 22, plus a new hp 4 entity.
    CHECK(mid_ecs_world_increment_change_tick(cw) == 3, "increment_change_tick returns the new tick, 3");
    CHECK(mid_ecs_test_change_fixture_mutate(cw) == MID_ECS_OK, "the fixture's scripted mutation runs");
    CHECK(mid_ecs_world_static_component_added_rows(cw, ch_a, ch_id, last_run, ch_rows, 8) == 1 && ch_rows[0] == 3,
          "added since last_run: only the new entity, row 3 (a mutation is not an addition)");
    CHECK(mid_ecs_world_static_component_changed_rows(cw, ch_a, ch_id, last_run, ch_rows, 8) == 2
              && ch_rows[0] == 1 && ch_rows[1] == 3,
          "changed since last_run: the mutated row 1 and the new row 3");

    // The table-level stamps say the same thing without a row list: the table
    // saw a write, an insert and an entering row since last_run, and nothing
    // since the tick now.
    CHECK(mid_ecs_world_static_component_table_changed(cw, ch_a, ch_id, last_run) == 1
              && mid_ecs_world_static_component_table_added(cw, ch_a, ch_id, last_run) == 1
              && mid_ecs_world_archetype_structure_changed(cw, ch_a, last_run) == 1,
          "table stamps since last_run: changed, added and restructured");
    uint32_t ch_now = mid_ecs_world_change_tick(cw);
    CHECK(mid_ecs_world_static_component_table_changed(cw, ch_a, ch_id, ch_now) == 0
              && mid_ecs_world_static_component_table_added(cw, ch_a, ch_id, ch_now) == 0
              && mid_ecs_world_archetype_structure_changed(cw, ch_a, ch_now) == 0,
          "table stamps since the tick now: clean (a 0 is what lets the row functions skip the table)");
    CHECK(mid_ecs_world_static_component_table_changed(cw, ch_a, 9999, 0) == MID_ECS_NOT_FOUND
              && mid_ecs_world_static_component_table_added(cw, 9999, ch_id, 0) == MID_ECS_NOT_FOUND
              && mid_ecs_world_archetype_structure_changed(cw, 9999, 0) == MID_ECS_NOT_FOUND,
          "table stamps: an unknown component or archetype id is MID_ECS_NOT_FOUND");
    CHECK(mid_ecs_world_static_component_table_changed(NULL, ch_a, ch_id, 0) == MID_ECS_NULL_POINTER
              && mid_ecs_world_static_component_table_added(NULL, ch_a, ch_id, 0) == MID_ECS_NULL_POINTER
              && mid_ecs_world_archetype_structure_changed(NULL, ch_a, 0) == MID_ECS_NULL_POINTER,
          "table stamps on a NULL world are MID_ECS_NULL_POINTER");

    // The rows index the same span and entity list a C caller already reads.
    MidEcsFfiSpan ch_span;
    CHECK(mid_ecs_world_static_component_raw_span(cw, ch_a, ch_id, &ch_span) == MID_ECS_OK && ch_span.count == 4,
          "the span now has 4 elements");
    const FfiHealthC *ch_view = (const FfiHealthC *)ch_span.ptr;
    CHECK(ch_view[1].hp == 22 && ch_view[3].hp == 4,
          "the changed rows point at hp 22 and hp 4 in the span");
    uint64_t ch_ids[8];
    CHECK(mid_ecs_world_static_component_entity_ids(cw, ch_a, ch_id, ch_ids, 8) == 4
              && mid_ecs_world_is_alive(cw, ch_ids[1]) && mid_ecs_world_is_alive(cw, ch_ids[3]),
          "the same rows resolve to live entities through entity_ids");

    CHECK(mid_ecs_test_change_fixture_mutate(cw) == MID_ECS_NOT_FOUND, "the scripted mutation only runs once");
    CHECK(mid_ecs_world_static_component_added_rows(cw, ch_a, 9999, 0, NULL, 0) == MID_ECS_NOT_FOUND,
          "an unregistered component id is MID_ECS_NOT_FOUND");
    CHECK(mid_ecs_world_static_component_changed_rows(cw, 9999, ch_id, 0, NULL, 0) == MID_ECS_NOT_FOUND,
          "an unknown archetype id is MID_ECS_NOT_FOUND");
    CHECK(mid_ecs_world_static_component_added_rows(NULL, ch_a, ch_id, 0, NULL, 0) == MID_ECS_NULL_POINTER
              && mid_ecs_world_static_component_changed_rows(NULL, ch_a, ch_id, 0, NULL, 0) == MID_ECS_NULL_POINTER,
          "a NULL world is MID_ECS_NULL_POINTER");
    CHECK(mid_ecs_test_change_fixture_mutate(NULL) == MID_ECS_NULL_POINTER,
          "the fixture mutation on a NULL world is MID_ECS_NULL_POINTER");
    mid_ecs_world_free(cw);

    // --- Writing component data from C: raw_span_mut (bulk) and write (one row) ---
    MidEcsWorld *ww = mid_ecs_test_write_fixture_world_new();
    uint32_t w_health = mid_ecs_world_lookup_ffi_static_component_id(ww, "FfiHealthStatic");
    uint32_t w_flag_a = mid_ecs_world_lookup_ffi_static_component_id(ww, "FfiFlagA");
    uint32_t w_flag_b = mid_ecs_world_lookup_ffi_static_component_id(ww, "FfiFlagB");
    CHECK(w_health != MID_ECS_INVALID_ID && w_flag_a != MID_ECS_INVALID_ID && w_flag_b != MID_ECS_INVALID_ID,
          "write fixture: FfiHealthStatic / FfiFlagA / FfiFlagB resolve");
    uint32_t w_arch[8];
    int32_t w_arch_n = mid_ecs_world_archetypes_matching_static(ww, &w_health, 1, NULL, 0, NULL, 0, w_arch, 8);
    CHECK(w_arch_n == 2, "write fixture: two archetypes hold Health ({Health} and {Health, FlagA})");
    uint32_t w_plain = MID_ECS_INVALID_ID, w_flagged = MID_ECS_INVALID_ID;
    for (int32_t i = 0; i < w_arch_n; i++) {
        MidEcsFfiSpan probe;
        if (mid_ecs_world_static_component_raw_span(ww, w_arch[i], w_health, &probe) == MID_ECS_OK) {
            if (probe.count == 2) w_plain = w_arch[i];
            if (probe.count == 1) w_flagged = w_arch[i];
        }
    }
    CHECK(w_plain != MID_ECS_INVALID_ID && w_flagged != MID_ECS_INVALID_ID, "the two archetypes told apart by row count (2 and 1)");

    uint32_t w_last_run = mid_ecs_world_change_tick(ww);
    mid_ecs_world_increment_change_tick(ww);
    uint32_t w_rows[8];
    CHECK(mid_ecs_world_static_component_changed_rows(ww, w_plain, w_health, w_last_run, NULL, 0) == 0
              && mid_ecs_world_static_component_changed_rows(ww, w_flagged, w_health, w_last_run, NULL, 0) == 0,
          "before any write, nothing is changed since last_run");

    // Bulk: a writable span over the {Health} column.
    MidEcsFfiSpanMut w_span = { NULL, 0, 0 };
    CHECK(mid_ecs_world_static_component_raw_span_mut(ww, w_plain, w_health, &w_span) == MID_ECS_OK
              && w_span.count == 2 && w_span.stride == sizeof(FfiHealthC) && w_span.ptr != NULL,
          "raw_span_mut on {Health}: a writable span of 2 rows, stride 4");
    for (size_t r = 0; r < w_span.count; r++) {
        ((FfiHealthC *)(w_span.ptr + r * w_span.stride))->hp += 100;
    }
    MidEcsFfiSpan w_read;
    CHECK(mid_ecs_world_static_component_raw_span(ww, w_plain, w_health, &w_read) == MID_ECS_OK
              && (const uint8_t *)w_read.ptr == (const uint8_t *)w_span.ptr
              && ((const FfiHealthC *)w_read.ptr)[0].hp == 101 && ((const FfiHealthC *)w_read.ptr)[1].hp == 103,
          "writes through the writable span show in the read-only span (same memory): hp 101 and 103");
    CHECK(mid_ecs_world_static_component_changed_rows(ww, w_plain, w_health, w_last_run, w_rows, 8) == 2
              && w_rows[0] == 0 && w_rows[1] == 1
              && mid_ecs_world_static_component_changed_rows(ww, w_flagged, w_health, w_last_run, NULL, 0) == 0,
          "raw_span_mut stamps the whole acquired column changed (rows 0, 1) and no other archetype");
    CHECK(mid_ecs_world_static_component_added_rows(ww, w_plain, w_health, w_last_run, NULL, 0) == 0,
          "...as changed, not added");

    // Precise: one entity's value, one row stamped.
    uint64_t w_flagged_ids[4], w_plain_ids[4];
    CHECK(mid_ecs_world_static_component_entity_ids(ww, w_flagged, w_health, w_flagged_ids, 4) == 1
              && mid_ecs_world_static_component_entity_ids(ww, w_plain, w_health, w_plain_ids, 4) == 2,
          "entity ids for the two archetypes: one entity and two entities");
    uint32_t hp_222 = 222;
    CHECK(mid_ecs_world_static_component_write(ww, w_flagged_ids[0], w_health, (const uint8_t *)&hp_222, sizeof hp_222) == MID_ECS_OK,
          "write: copy hp 222 into the {Health, FlagA} entity");
    MidEcsFfiSpan w_read2;
    CHECK(mid_ecs_world_static_component_raw_span(ww, w_flagged, w_health, &w_read2) == MID_ECS_OK
              && ((const FfiHealthC *)w_read2.ptr)[0].hp == 222
              && ((const FfiHealthC *)w_read.ptr)[0].hp == 101,
          "the written value reads back as 222 and the other archetype is untouched");
    CHECK(mid_ecs_world_static_component_changed_rows(ww, w_flagged, w_health, w_last_run, w_rows, 8) == 1 && w_rows[0] == 0,
          "write stamps exactly that one row changed");

    // Errors: nothing written, nothing stamped.
    MidEcsFfiSpanMut w_none = { NULL, 0, 0 };
    uint32_t hp_77 = 77;
    CHECK(mid_ecs_world_static_component_raw_span_mut(ww, w_flagged, w_flag_a, &w_none) == MID_ECS_NOT_WRITABLE
              && mid_ecs_world_static_component_write(ww, w_flagged_ids[0], w_flag_a, (const uint8_t *)&hp_77, 4) == MID_ECS_NOT_WRITABLE,
          "a component registered read-only is MID_ECS_NOT_WRITABLE, for both raw_span_mut and write");
    CHECK(mid_ecs_world_static_component_raw_span_mut(ww, w_plain, 9999, &w_none) == MID_ECS_NOT_FOUND
              && mid_ecs_world_static_component_raw_span_mut(ww, 9999, w_health, &w_none) == MID_ECS_NOT_FOUND
              && mid_ecs_world_static_component_raw_span_mut(ww, 0, w_health, &w_none) == MID_ECS_NOT_FOUND
              && mid_ecs_world_static_component_raw_span_mut(ww, w_plain, w_flag_b, &w_none) == MID_ECS_NOT_FOUND,
          "raw_span_mut: unregistered id, unknown archetype, signature lacking the component: MID_ECS_NOT_FOUND");
    CHECK(mid_ecs_world_static_component_write(ww, w_plain_ids[0], w_flag_b, (const uint8_t *)&hp_77, 4) == MID_ECS_NOT_FOUND
              && mid_ecs_world_static_component_write(ww, w_plain_ids[0], 9999, (const uint8_t *)&hp_77, 4) == MID_ECS_NOT_FOUND,
          "write: an alive entity without the component, or an unregistered id, is MID_ECS_NOT_FOUND");
    CHECK(mid_ecs_world_static_component_write(ww, w_plain_ids[0], w_health, (const uint8_t *)&hp_77, 3) == MID_ECS_SIZE_MISMATCH
              && mid_ecs_world_static_component_write(ww, w_plain_ids[0], w_health, (const uint8_t *)&hp_77, 5) == MID_ECS_SIZE_MISMATCH
              && mid_ecs_world_static_component_write(ww, w_plain_ids[0], w_health, NULL, 0) == MID_ECS_SIZE_MISMATCH,
          "write: a length other than the type's size (3, 5, or NULL with 0) is MID_ECS_SIZE_MISMATCH");
    CHECK(mid_ecs_world_static_component_write(ww, 0xFFFFFFFFFFFFFFFFull, w_health, (const uint8_t *)&hp_77, 4) == MID_ECS_NOT_ALIVE,
          "write: a bogus entity value is MID_ECS_NOT_ALIVE");
    CHECK(mid_ecs_world_static_component_raw_span_mut(NULL, w_plain, w_health, &w_none) == MID_ECS_NULL_POINTER
              && mid_ecs_world_static_component_raw_span_mut(ww, w_plain, w_health, NULL) == MID_ECS_NULL_POINTER
              && mid_ecs_world_static_component_write(NULL, w_plain_ids[0], w_health, (const uint8_t *)&hp_77, 4) == MID_ECS_NULL_POINTER
              && mid_ecs_world_static_component_write(ww, w_plain_ids[0], w_health, NULL, 4) == MID_ECS_NULL_POINTER,
          "NULL world, NULL out-span, or NULL bytes with a length is MID_ECS_NULL_POINTER");
    CHECK(((const FfiHealthC *)w_read.ptr)[0].hp == 101 && ((const FfiHealthC *)w_read.ptr)[1].hp == 103
              && ((const FfiHealthC *)w_read2.ptr)[0].hp == 222
              && mid_ecs_world_static_component_changed_rows(ww, w_flagged, w_health, w_last_run, NULL, 0) == 1,
          "none of the failed calls changed a value or stamped a row");

    // A write to a despawned entity is NOT_ALIVE and never reaches the slot's next occupant.
    CHECK(mid_ecs_world_despawn(ww, w_flagged_ids[0]) == MID_ECS_OK
              && mid_ecs_world_static_component_write(ww, w_flagged_ids[0], w_health, (const uint8_t *)&hp_77, 4) == MID_ECS_NOT_ALIVE,
          "write to a despawned entity is MID_ECS_NOT_ALIVE");
    mid_ecs_world_free(ww);

    // --- Inserting a component from C: insert (direct) and the queued forms ---
    {
        MidEcsWorld *iw = mid_ecs_test_write_fixture_world_new();
        uint32_t i_health = mid_ecs_world_lookup_ffi_static_component_id(iw, "FfiHealthStatic");
        uint32_t i_flag_a = mid_ecs_world_lookup_ffi_static_component_id(iw, "FfiFlagA");
        uint32_t i_flag_b = mid_ecs_world_lookup_ffi_static_component_id(iw, "FfiFlagB");
        uint32_t i_arch[8];
        int32_t i_n = mid_ecs_world_archetypes_matching_static(iw, &i_health, 1, NULL, 0, NULL, 0, i_arch, 8);
        uint64_t e1 = 0, e2 = 0, e3 = 0;
        {
            uint64_t all[8];
            int32_t found = 0;
            for (int32_t i = 0; i < i_n; i++) {
                uint64_t ids[8];
                int32_t c = mid_ecs_world_static_component_entity_ids(iw, i_arch[i], i_health, ids, 8);
                for (int32_t r = 0; r < c && found < 8; r++) all[found++] = ids[r];
            }
            CHECK(found == 3, "insert fixture: three entities hold Health");
            e1 = all[0]; e2 = all[1]; e3 = all[2];
        }
        uint32_t i_last_run = mid_ecs_world_change_tick(iw);
        mid_ecs_world_increment_change_tick(iw);
        uint32_t seen = 0, v41 = 41, v77 = 77;
        uint32_t e2_hp = 0;
        CHECK(u32_of(iw, i_health, e2, &e2_hp), "insert fixture: the second Health entity's hp reads back");
        CHECK(mid_ecs_world_archetypes_matching_static(iw, &i_flag_b, 1, NULL, 0, NULL, 0, i_arch, 8) == 0
                  && !u32_of(iw, i_flag_b, e1, &seen),
              "before any insert, no archetype holds FlagB");

        // Direct insert.
        CHECK(mid_ecs_world_static_component_insert(iw, e1, i_flag_b, (const uint8_t *)&v41, sizeof v41) == MID_ECS_OK
                  && u32_of(iw, i_flag_b, e1, &seen) && seen == 41,
              "insert: FlagB 41 is attached to an entity that had none, and reads back");
        {
            uint32_t fb_arch[8];
            int32_t fb_n = mid_ecs_world_archetypes_matching_static(iw, &i_flag_b, 1, NULL, 0, NULL, 0, fb_arch, 8);
            CHECK(fb_n == 1
                      && mid_ecs_world_static_component_changed_rows(iw, fb_arch[0], i_flag_b, i_last_run, NULL, 0) == 1
                      && mid_ecs_world_static_component_added_rows(iw, fb_arch[0], i_flag_b, i_last_run, NULL, 0) == 1,
                  "the inserted value is stamped both added and changed");
        }
        {
            uint32_t h_arch[8];
            int32_t h_n = mid_ecs_world_archetypes_matching_static(iw, &i_health, 1, NULL, 0, NULL, 0, h_arch, 8);
            int32_t restamped = 0;
            for (int32_t i = 0; i < h_n; i++) {
                restamped += mid_ecs_world_static_component_changed_rows(iw, h_arch[i], i_health, i_last_run, NULL, 0);
            }
            CHECK(h_n >= 2 && restamped == 0 && u32_of(iw, i_health, e1, &seen) && seen == 1,
                  "the entity's existing Health moved with it, intact and not re-stamped");
        }

        // Direct-insert errors: nothing inserted, nothing changed.
        CHECK(mid_ecs_world_static_component_insert(iw, e1, i_flag_b, (const uint8_t *)&v77, 4) == MID_ECS_ALREADY_PRESENT
                  && mid_ecs_world_static_component_insert(iw, e2, i_health, (const uint8_t *)&v77, 4) == MID_ECS_ALREADY_PRESENT
                  && u32_of(iw, i_flag_b, e1, &seen) && seen == 41
                  && u32_of(iw, i_health, e2, &seen) && seen == e2_hp,
              "insert of a component the entity already has is MID_ECS_ALREADY_PRESENT and the first value stays");
        CHECK(mid_ecs_world_static_component_insert(iw, e2, i_flag_a, (const uint8_t *)&v77, 4) == MID_ECS_NOT_WRITABLE
                  && mid_ecs_world_static_component_insert(iw, e2, 9999, (const uint8_t *)&v77, 4) == MID_ECS_NOT_FOUND,
              "insert: a read-only component is MID_ECS_NOT_WRITABLE, an unregistered id MID_ECS_NOT_FOUND");
        CHECK(mid_ecs_world_static_component_insert(iw, e2, i_flag_b, (const uint8_t *)&v77, 3) == MID_ECS_SIZE_MISMATCH
                  && mid_ecs_world_static_component_insert(iw, e2, i_flag_b, (const uint8_t *)&v77, 5) == MID_ECS_SIZE_MISMATCH
                  && mid_ecs_world_static_component_insert(iw, e2, i_flag_b, NULL, 0) == MID_ECS_SIZE_MISMATCH,
              "insert: a length other than the type's size (3, 5, or NULL with 0) is MID_ECS_SIZE_MISMATCH");
        CHECK(mid_ecs_world_static_component_insert(iw, 0xFFFFFFFFFFFFFFFFull, i_flag_b, (const uint8_t *)&v77, 4) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_despawn(iw, e3) == MID_ECS_OK
                  && mid_ecs_world_static_component_insert(iw, e3, i_flag_b, (const uint8_t *)&v77, 4) == MID_ECS_NOT_ALIVE,
              "insert: a bogus or despawned entity is MID_ECS_NOT_ALIVE");
        CHECK(mid_ecs_world_static_component_insert(NULL, e2, i_flag_b, (const uint8_t *)&v77, 4) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_insert(iw, e2, i_flag_b, NULL, 4) == MID_ECS_NULL_POINTER
                  && !u32_of(iw, i_flag_b, e2, &seen),
              "insert: NULL world, or NULL bytes with a length, is MID_ECS_NULL_POINTER and e2 still has no FlagB");

        // Queued: spawn two entities and give them components in one apply, plus one existing entity.
        MidEcsCommands *iq = mid_ecs_commands_new_for_world(iw);
        uint32_t v10 = 10, v20 = 20, v99 = 99;
        CHECK(mid_ecs_commands_spawn(iq) == MID_ECS_OK && mid_ecs_commands_spawn(iq) == MID_ECS_OK
                  && mid_ecs_commands_spawn_count(iq) == 2,
              "queue: two spawns");
        CHECK(mid_ecs_commands_static_component_insert_spawned(iq, iw, 1, i_flag_b, (const uint8_t *)&v20, 4) == MID_ECS_OK
                  && mid_ecs_commands_static_component_insert_spawned(iq, iw, 0, i_flag_b, (const uint8_t *)&v10, 4) == MID_ECS_OK
                  && mid_ecs_commands_static_component_insert(iq, iw, e2, i_flag_b, (const uint8_t *)&v99, 4) == MID_ECS_OK
                  && mid_ecs_commands_len(iq) == 5,
              "queue: inserts onto spawn slots 1 and 0 and onto an existing entity are queued (5 commands)");
        CHECK(!u32_of(iw, i_flag_b, e2, &seen) && mid_ecs_world_entity_count(iw) == 2,
              "nothing has touched the world before apply");
        uint64_t spawned[2] = { 0, 0 };
        CHECK(mid_ecs_commands_apply(iq, iw, spawned, 2) == 2
                  && u32_of(iw, i_flag_b, spawned[0], &seen) && seen == 10
                  && u32_of(iw, i_flag_b, spawned[1], &seen) && seen == 20
                  && u32_of(iw, i_flag_b, e2, &seen) && seen == 99
                  && mid_ecs_commands_len(iq) == 0,
              "apply: the spawned entities got FlagB 10 and 20 (by slot), the existing one 99, and the queue is empty");

        // Queue-time errors queue nothing.
        CHECK(mid_ecs_commands_static_component_insert(iq, iw, e2, i_flag_a, (const uint8_t *)&v10, 4) == MID_ECS_NOT_WRITABLE
                  && mid_ecs_commands_static_component_insert(iq, iw, e2, 9999, (const uint8_t *)&v10, 4) == MID_ECS_NOT_FOUND
                  && mid_ecs_commands_static_component_insert(iq, iw, e2, i_flag_b, (const uint8_t *)&v10, 3) == MID_ECS_SIZE_MISMATCH
                  && mid_ecs_commands_static_component_insert_spawned(iq, iw, 0, i_flag_b, (const uint8_t *)&v10, 4) == MID_ECS_NOT_FOUND
                  && mid_ecs_commands_static_component_insert_spawned(iq, iw, (size_t)-1, i_flag_b, (const uint8_t *)&v10, 4) == MID_ECS_NOT_FOUND
                  && mid_ecs_commands_len(iq) == 0,
              "queued insert errors (not writable, unknown id, wrong length, no such spawn slot) queue nothing");
        CHECK(mid_ecs_commands_static_component_insert(NULL, iw, e2, i_flag_b, (const uint8_t *)&v10, 4) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_static_component_insert(iq, NULL, e2, i_flag_b, (const uint8_t *)&v10, 4) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_static_component_insert(iq, iw, e2, i_flag_b, NULL, 4) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_static_component_insert_spawned(iq, NULL, 0, i_flag_b, (const uint8_t *)&v10, 4) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_len(iq) == 0,
              "queued insert: NULL commands, world or bytes is MID_ECS_NULL_POINTER and queues nothing");

        // A queued insert that no longer applies is a no-op at apply.
        CHECK(mid_ecs_commands_static_component_insert(iq, iw, e2, i_health, (const uint8_t *)&v77, 4) == MID_ECS_OK
                  && mid_ecs_commands_apply(iq, iw, NULL, 0) == 0
                  && u32_of(iw, i_health, e2, &seen) && seen == e2_hp,
              "a queued insert of a component the entity already has is a no-op when applied (hp unchanged)");
        CHECK(mid_ecs_commands_static_component_insert(iq, iw, spawned[0], i_flag_b, (const uint8_t *)&v77, 4) == MID_ECS_OK
                  && mid_ecs_world_despawn(iw, spawned[0]) == MID_ECS_OK
                  && mid_ecs_commands_apply(iq, iw, NULL, 0) == 0
                  && !mid_ecs_world_is_alive(iw, spawned[0]),
              "a queued insert onto an entity despawned before apply is a no-op");
        mid_ecs_commands_free(iq);
        mid_ecs_world_free(iw);
    }

    // --- Removing a component from C: remove (direct) and the queued form ---
    {
        MidEcsWorld *rw = mid_ecs_test_write_fixture_world_new();
        uint32_t r_health = mid_ecs_world_lookup_ffi_static_component_id(rw, "FfiHealthStatic");
        uint32_t r_flag_a = mid_ecs_world_lookup_ffi_static_component_id(rw, "FfiFlagA");
        uint32_t r_flag_b = mid_ecs_world_lookup_ffi_static_component_id(rw, "FfiFlagB");
        uint32_t r_arch[8];
        int32_t r_n = mid_ecs_world_archetypes_matching_static(rw, &r_health, 1, NULL, 0, NULL, 0, r_arch, 8);
        uint64_t all[8];
        int32_t found = 0;
        for (int32_t i = 0; i < r_n; i++) {
            uint64_t ids[8];
            int32_t c = mid_ecs_world_static_component_entity_ids(rw, r_arch[i], r_health, ids, 8);
            for (int32_t r = 0; r < c && found < 8; r++) all[found++] = ids[r];
        }
        CHECK(found == 3, "remove fixture: three entities hold Health");
        uint64_t e1 = all[0], e2 = all[1], e3 = all[2];
        uint32_t r_last_run = mid_ecs_world_change_tick(rw);
        mid_ecs_world_increment_change_tick(rw);
        uint32_t seen = 0, e2_hp = 0, e3_hp = 0, v5 = 5;
        CHECK(u32_of(rw, r_health, e2, &e2_hp) && u32_of(rw, r_health, e3, &e3_hp),
              "remove fixture: the other two entities' hp read back");

        CHECK(mid_ecs_world_static_component_remove(rw, e1, r_health) == MID_ECS_OK
                  && !u32_of(rw, r_health, e1, &seen) && mid_ecs_world_is_alive(rw, e1),
              "remove: the entity's Health is gone and the entity is still alive");
        {
            uint32_t h_arch[8];
            int32_t h_n = mid_ecs_world_archetypes_matching_static(rw, &r_health, 1, NULL, 0, NULL, 0, h_arch, 8);
            int32_t stamped = 0;
            for (int32_t i = 0; i < h_n; i++) {
                stamped += mid_ecs_world_static_component_changed_rows(rw, h_arch[i], r_health, r_last_run, NULL, 0);
            }
            CHECK(stamped == 0 && u32_of(rw, r_health, e2, &seen) && seen == e2_hp
                      && u32_of(rw, r_health, e3, &seen) && seen == e3_hp,
                  "the survivors are intact, and a removal stamps nothing");
        }
        CHECK(mid_ecs_world_static_component_remove(rw, e1, r_health) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_remove(rw, e1, r_flag_b) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_remove(rw, e1, 9999) == MID_ECS_NOT_FOUND,
              "remove: an entity without the component, or an unregistered id, is MID_ECS_NOT_FOUND");

        uint64_t flagged = 0;
        {
            uint32_t fa_arch[8];
            int32_t fa_n = mid_ecs_world_archetypes_matching_static(rw, &r_flag_a, 1, NULL, 0, NULL, 0, fa_arch, 8);
            uint64_t ids[4];
            CHECK(fa_n == 1 && mid_ecs_world_static_component_entity_ids(rw, fa_arch[0], r_flag_a, ids, 4) == 1,
                  "remove fixture: exactly one entity holds the read-only FlagA");
            flagged = ids[0];
        }
        CHECK(mid_ecs_world_static_component_remove(rw, flagged, r_flag_a) == MID_ECS_NOT_WRITABLE
                  && u32_of(rw, r_flag_a, flagged, &seen) && seen == 20,
              "remove: a read-only component is MID_ECS_NOT_WRITABLE even on the entity that has it, and stays");
        CHECK(mid_ecs_world_static_component_remove(rw, 0xFFFFFFFFFFFFFFFFull, r_health) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_despawn(rw, e3) == MID_ECS_OK
                  && mid_ecs_world_static_component_remove(rw, e3, r_health) == MID_ECS_NOT_ALIVE,
              "remove: a bogus or despawned entity is MID_ECS_NOT_ALIVE");
        CHECK(mid_ecs_world_static_component_remove(NULL, e2, r_health) == MID_ECS_NULL_POINTER
                  && u32_of(rw, r_health, e2, &seen) && seen == e2_hp,
              "remove: a NULL world is MID_ECS_NULL_POINTER and nothing is removed");

        // Queued: remove Health from e2, then give the same entity a FlagB, in order.
        MidEcsCommands *rq = mid_ecs_commands_new_for_world(rw);
        CHECK(mid_ecs_commands_static_component_remove(rq, rw, e2, r_health) == MID_ECS_OK
                  && mid_ecs_commands_static_component_insert(rq, rw, e2, r_flag_b, (const uint8_t *)&v5, 4) == MID_ECS_OK
                  && mid_ecs_commands_len(rq) == 2
                  && u32_of(rw, r_health, e2, &seen) && !u32_of(rw, r_flag_b, e2, &seen),
              "queue: a removal and an insert are recorded, and nothing has happened yet");
        CHECK(mid_ecs_commands_apply(rq, rw, NULL, 0) == 0
                  && !u32_of(rw, r_health, e2, &seen)
                  && u32_of(rw, r_flag_b, e2, &seen) && seen == 5,
              "apply: e2 lost its Health and gained FlagB 5, in queue order");

        // Queue-time errors queue nothing.
        CHECK(mid_ecs_commands_static_component_remove(rq, rw, e2, r_flag_a) == MID_ECS_NOT_WRITABLE
                  && mid_ecs_commands_static_component_remove(rq, rw, e2, 9999) == MID_ECS_NOT_FOUND
                  && mid_ecs_commands_static_component_remove(NULL, rw, e2, r_flag_b) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_static_component_remove(rq, NULL, e2, r_flag_b) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_len(rq) == 0,
              "queued remove errors (read-only, unknown id, NULL) queue nothing");

        // A queued removal that no longer applies is a no-op at apply.
        CHECK(mid_ecs_commands_static_component_remove(rq, rw, e2, r_health) == MID_ECS_OK
                  && mid_ecs_commands_apply(rq, rw, NULL, 0) == 0
                  && u32_of(rw, r_flag_b, e2, &seen) && seen == 5,
              "a queued removal of a component the entity no longer has is a no-op when applied");
        CHECK(mid_ecs_commands_static_component_remove(rq, rw, e2, r_flag_b) == MID_ECS_OK
                  && mid_ecs_world_despawn(rw, e2) == MID_ECS_OK
                  && mid_ecs_commands_apply(rq, rw, NULL, 0) == 0
                  && !mid_ecs_world_is_alive(rw, e2),
              "a queued removal from an entity despawned before apply is a no-op");
        mid_ecs_commands_free(rq);
        mid_ecs_world_free(rw);
    }

    // --- Bundles from C: insert_many / remove_many, direct and queued, all or nothing ---
    {
        MidEcsWorld *bw = mid_ecs_test_write_fixture_world_new();
        uint32_t b_health = mid_ecs_world_lookup_ffi_static_component_id(bw, "FfiHealthStatic");
        uint32_t b_flag_a = mid_ecs_world_lookup_ffi_static_component_id(bw, "FfiFlagA");
        uint32_t b_flag_b = mid_ecs_world_lookup_ffi_static_component_id(bw, "FfiFlagB");
        uint32_t b_arch[8];
        int32_t b_n = mid_ecs_world_archetypes_matching_static(bw, &b_health, 1, NULL, 0, NULL, 0, b_arch, 8);
        uint64_t has_health = 0;
        for (int32_t i = 0; i < b_n && has_health == 0; i++) {
            uint64_t ids[8];
            if (mid_ecs_world_static_component_entity_ids(bw, b_arch[i], b_health, ids, 8) > 0) has_health = ids[0];
        }
        uint64_t flagged = 0;
        {
            uint32_t fa[8];
            uint64_t ids[4];
            int32_t fa_n = mid_ecs_world_archetypes_matching_static(bw, &b_flag_a, 1, NULL, 0, NULL, 0, fa, 8);
            CHECK(fa_n == 1 && mid_ecs_world_static_component_entity_ids(bw, fa[0], b_flag_a, ids, 4) == 1,
                  "bundle fixture: one entity holds the read-only FlagA");
            flagged = ids[0];
        }
        uint32_t b_last_run = mid_ecs_world_change_tick(bw);
        mid_ecs_world_increment_change_tick(bw);
        uint32_t seen = 0, hp_before = 0, v1 = 1, v2 = 2, v7 = 7, v8 = 8;
        CHECK(has_health != 0 && u32_of(bw, b_health, has_health, &hp_before),
              "bundle fixture: an entity with Health, and its hp");
        uint8_t b3[3] = { 1, 2, 3 };

        // insert_many onto a bare entity: two components, one migration.
        uint64_t bare = mid_ecs_world_spawn(bw);
        MidEcsComponentValue ins[2] = {
            { b_health, (const uint8_t *)&v7, sizeof v7 },
            { b_flag_b, (const uint8_t *)&v8, sizeof v8 },
        };
        CHECK(mid_ecs_world_static_component_insert_many(bw, bare, ins, 2) == MID_ECS_OK
                  && u32_of(bw, b_health, bare, &seen) && seen == 7
                  && u32_of(bw, b_flag_b, bare, &seen) && seen == 8,
              "insert_many: Health 7 and FlagB 8 are attached to a bare entity in one call");
        {
            uint32_t fb[8];
            int32_t fb_n = mid_ecs_world_archetypes_matching_static(bw, &b_flag_b, 1, NULL, 0, NULL, 0, fb, 8);
            CHECK(fb_n == 1
                      && mid_ecs_world_static_component_changed_rows(bw, fb[0], b_flag_b, b_last_run, NULL, 0) == 1
                      && mid_ecs_world_static_component_added_rows(bw, fb[0], b_flag_b, b_last_run, NULL, 0) == 1,
                  "the inserted bundle's values are stamped both added and changed");
        }

        // All or nothing: an entity that already has one of them gets none of them.
        MidEcsComponentValue mixed[2] = {
            { b_flag_b, (const uint8_t *)&v1, sizeof v1 },
            { b_health, (const uint8_t *)&v2, sizeof v2 },
        };
        CHECK(mid_ecs_world_static_component_insert_many(bw, has_health, mixed, 2) == MID_ECS_ALREADY_PRESENT
                  && !u32_of(bw, b_flag_b, has_health, &seen)
                  && u32_of(bw, b_health, has_health, &seen) && seen == hp_before,
              "insert_many: an entity that already has Health is MID_ECS_ALREADY_PRESENT and gets no FlagB either");

        // List-level errors: nothing attached.
        uint64_t bare2 = mid_ecs_world_spawn(bw);
        MidEcsComponentValue ro[2] = { { b_flag_b, (const uint8_t *)&v1, 4 }, { b_flag_a, (const uint8_t *)&v2, 4 } };
        MidEcsComponentValue unk[2] = { { b_flag_b, (const uint8_t *)&v1, 4 }, { 9999, (const uint8_t *)&v2, 4 } };
        MidEcsComponentValue bad[2] = { { b_flag_b, (const uint8_t *)&v1, 4 }, { b_health, b3, 3 } };
        MidEcsComponentValue dup[2] = { { b_flag_b, (const uint8_t *)&v1, 4 }, { b_flag_b, (const uint8_t *)&v2, 4 } };
        CHECK(mid_ecs_world_static_component_insert_many(bw, bare2, ro, 2) == MID_ECS_NOT_WRITABLE
                  && mid_ecs_world_static_component_insert_many(bw, bare2, unk, 2) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_insert_many(bw, bare2, bad, 2) == MID_ECS_SIZE_MISMATCH
                  && mid_ecs_world_static_component_insert_many(bw, bare2, dup, 2) == MID_ECS_DUPLICATE
                  && mid_ecs_world_static_component_insert_many(bw, 0xFFFFFFFFFFFFFFFFull, ins, 2) == MID_ECS_NOT_ALIVE
                  && !u32_of(bw, b_flag_b, bare2, &seen) && !u32_of(bw, b_health, bare2, &seen),
              "insert_many: read-only, unknown id, wrong length, repeat, dead entity: each its own status, and nothing attached");
        MidEcsComponentValue null_bytes[1] = { { b_flag_b, NULL, 4 } };
        CHECK(mid_ecs_world_static_component_insert_many(NULL, bare2, ins, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_insert_many(bw, bare2, NULL, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_insert_many(bw, bare2, null_bytes, 1) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_insert_many(bw, bare2, NULL, 0) == MID_ECS_OK
                  && !u32_of(bw, b_flag_b, bare2, &seen),
              "insert_many: NULL world / list / bytes is MID_ECS_NULL_POINTER; an empty list is OK and changes nothing");

        // remove_many.
        uint32_t both[2] = { b_health, b_flag_b };
        uint32_t with_ro[2] = { b_health, b_flag_a };
        uint32_t repeat[2] = { b_health, b_health };
        uint32_t unknown_id[2] = { b_health, 9999 };
        CHECK(mid_ecs_world_static_component_remove_many(bw, has_health, both, 2) == MID_ECS_NOT_FOUND
                  && u32_of(bw, b_health, has_health, &seen) && seen == hp_before,
              "remove_many: an entity that lacks FlagB loses nothing, not even the Health it has");
        CHECK(mid_ecs_world_static_component_remove_many(bw, flagged, with_ro, 2) == MID_ECS_NOT_WRITABLE
                  && mid_ecs_world_static_component_remove_many(bw, bare, unknown_id, 2) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_remove_many(bw, bare, repeat, 2) == MID_ECS_DUPLICATE
                  && mid_ecs_world_static_component_remove_many(bw, 0xFFFFFFFFFFFFFFFFull, both, 2) == MID_ECS_NOT_ALIVE
                  && u32_of(bw, b_health, flagged, &seen) && u32_of(bw, b_flag_a, flagged, &seen) && seen == 20
                  && u32_of(bw, b_health, bare, &seen) && u32_of(bw, b_flag_b, bare, &seen),
              "remove_many: read-only in the list, unknown id, repeat, dead entity: each its own status, and nothing removed");
        CHECK(mid_ecs_world_static_component_remove_many(NULL, bare, both, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_remove_many(bw, bare, NULL, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_remove_many(bw, bare, NULL, 0) == MID_ECS_OK
                  && u32_of(bw, b_health, bare, &seen),
              "remove_many: NULL world / list is MID_ECS_NULL_POINTER; an empty list is OK and changes nothing");
        CHECK(mid_ecs_world_static_component_remove_many(bw, bare, both, 2) == MID_ECS_OK
                  && !u32_of(bw, b_health, bare, &seen) && !u32_of(bw, b_flag_b, bare, &seen)
                  && mid_ecs_world_is_alive(bw, bare),
              "remove_many: both components are gone in one call and the entity is still alive");

        // Queued bundles.
        MidEcsCommands *bq = mid_ecs_commands_new_for_world(bw);
        uint32_t v10 = 10, v11 = 11, v21 = 21, v30 = 30, v31 = 31;
        MidEcsComponentValue slot0[2] = { { b_health, (const uint8_t *)&v10, 4 }, { b_flag_b, (const uint8_t *)&v11, 4 } };
        MidEcsComponentValue slot1[1] = { { b_flag_b, (const uint8_t *)&v21, 4 } };
        MidEcsComponentValue onto2[2] = { { b_health, (const uint8_t *)&v30, 4 }, { b_flag_b, (const uint8_t *)&v31, 4 } };
        uint32_t drop_health[1] = { b_health };
        CHECK(mid_ecs_commands_spawn(bq) == MID_ECS_OK && mid_ecs_commands_spawn(bq) == MID_ECS_OK
                  && mid_ecs_commands_static_component_insert_many_spawned(bq, bw, 1, slot1, 1) == MID_ECS_OK
                  && mid_ecs_commands_static_component_insert_many_spawned(bq, bw, 0, slot0, 2) == MID_ECS_OK
                  && mid_ecs_commands_static_component_insert_many(bq, bw, bare2, onto2, 2) == MID_ECS_OK
                  && mid_ecs_commands_static_component_remove_many(bq, bw, bare2, drop_health, 1) == MID_ECS_OK
                  && mid_ecs_commands_len(bq) == 6,
              "queue: two spawns, bundles onto both slots, and a bundle then a removal on an existing entity (6 commands)");
        CHECK(!u32_of(bw, b_flag_b, bare2, &seen), "nothing has touched the world before apply");
        uint64_t spawned[2] = { 0, 0 };
        CHECK(mid_ecs_commands_apply(bq, bw, spawned, 2) == 2
                  && u32_of(bw, b_health, spawned[0], &seen) && seen == 10
                  && u32_of(bw, b_flag_b, spawned[0], &seen) && seen == 11
                  && !u32_of(bw, b_health, spawned[1], &seen)
                  && u32_of(bw, b_flag_b, spawned[1], &seen) && seen == 21
                  && !u32_of(bw, b_health, bare2, &seen)
                  && u32_of(bw, b_flag_b, bare2, &seen) && seen == 31,
              "apply: slot 0 got Health 10 + FlagB 11, slot 1 got FlagB 21, and bare2 ended with FlagB 31 only (insert then remove, in order)");

        // Queue-time errors queue nothing; empty lists queue nothing.
        CHECK(mid_ecs_commands_static_component_insert_many(bq, bw, bare, ro, 2) == MID_ECS_NOT_WRITABLE
                  && mid_ecs_commands_static_component_insert_many(bq, bw, bare, unk, 2) == MID_ECS_NOT_FOUND
                  && mid_ecs_commands_static_component_insert_many(bq, bw, bare, bad, 2) == MID_ECS_SIZE_MISMATCH
                  && mid_ecs_commands_static_component_insert_many(bq, bw, bare, dup, 2) == MID_ECS_DUPLICATE
                  && mid_ecs_commands_static_component_insert_many_spawned(bq, bw, 0, slot1, 1) == MID_ECS_NOT_FOUND
                  && mid_ecs_commands_static_component_remove_many(bq, bw, bare, with_ro, 2) == MID_ECS_NOT_WRITABLE
                  && mid_ecs_commands_static_component_remove_many(bq, bw, bare, repeat, 2) == MID_ECS_DUPLICATE
                  && mid_ecs_commands_static_component_insert_many(bq, bw, bare, NULL, 0) == MID_ECS_OK
                  && mid_ecs_commands_static_component_remove_many(bq, bw, bare, NULL, 0) == MID_ECS_OK
                  && mid_ecs_commands_len(bq) == 0,
              "queued bundle errors (read-only, unknown id, length, repeat, no such spawn slot) queue nothing, and empty lists queue nothing");
        CHECK(mid_ecs_commands_static_component_insert_many(NULL, bw, bare, ins, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_static_component_insert_many(bq, NULL, bare, ins, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_static_component_insert_many(bq, bw, bare, NULL, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_static_component_remove_many(bq, bw, bare, NULL, 2) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_len(bq) == 0,
              "queued bundles: NULL commands, world or list is MID_ECS_NULL_POINTER and queues nothing");

        // At apply, a miss refuses the WHOLE command.
        CHECK(mid_ecs_commands_static_component_insert_many(bq, bw, has_health, mixed, 2) == MID_ECS_OK
                  && mid_ecs_commands_static_component_remove_many(bq, bw, has_health, both, 2) == MID_ECS_OK
                  && mid_ecs_commands_apply(bq, bw, NULL, 0) == 0
                  && !u32_of(bw, b_flag_b, has_health, &seen)
                  && u32_of(bw, b_health, has_health, &seen) && seen == hp_before,
              "a queued bundle insert onto an entity that has one already, and a queued bundle removal from one that lacks one, are whole no-ops when applied");
        mid_ecs_commands_free(bq);
        mid_ecs_world_free(bw);
    }

    // --- Command queue: spawns and despawns recorded now, applied after ---
    {
        MidEcsWorld *qw = mid_ecs_world_new();
        MidEcsCommands *q = mid_ecs_commands_new_for_world(qw);
        CHECK(q != NULL, "commands_new returns a non-null handle");
        CHECK(mid_ecs_commands_len(q) == 0 && mid_ecs_commands_spawn_count(q) == 0,
              "a fresh queue is empty");

        uint64_t keep = mid_ecs_world_spawn(qw);
        uint64_t doomed = mid_ecs_world_spawn(qw);
        CHECK(mid_ecs_commands_spawn(q) == MID_ECS_OK
                  && mid_ecs_commands_spawn(q) == MID_ECS_OK
                  && mid_ecs_commands_spawn(q) == MID_ECS_OK,
              "three spawns queue with MID_ECS_OK");
        CHECK(mid_ecs_commands_despawn(q, doomed) == MID_ECS_OK, "a despawn queues with MID_ECS_OK");
        CHECK(mid_ecs_commands_len(q) == 4 && mid_ecs_commands_spawn_count(q) == 3,
              "len counts every command, spawn_count only the spawns");
        CHECK(mid_ecs_world_entity_count(qw) == 2 && mid_ecs_world_is_alive(qw, doomed),
              "nothing happens to the world until apply");

        uint64_t out[8];
        for (int i = 0; i < 8; i++) out[i] = 0xDEADBEEFULL;
        CHECK(mid_ecs_commands_apply(q, qw, out, 2) == MID_ECS_BUFFER_TOO_SMALL,
              "apply with a buffer smaller than the spawn count is MID_ECS_BUFFER_TOO_SMALL");
        CHECK(mid_ecs_world_entity_count(qw) == 2 && mid_ecs_world_is_alive(qw, doomed)
                  && mid_ecs_commands_len(q) == 4 && out[0] == 0xDEADBEEFULL,
              "a too-small apply applied nothing: world, queue and buffer are untouched");
        CHECK(mid_ecs_commands_apply(q, qw, NULL, 0) == MID_ECS_BUFFER_TOO_SMALL,
              "a NULL buffer with spawns waiting is MID_ECS_BUFFER_TOO_SMALL");
        CHECK(mid_ecs_commands_apply(q, qw, NULL, 4) == MID_ECS_BUFFER_TOO_SMALL
                  && mid_ecs_commands_len(q) == 4,
              "a NULL buffer is never written through, whatever capacity is claimed for it");

        CHECK(mid_ecs_commands_apply(q, qw, out, 8) == 3, "apply returns the number of spawned entities");
        CHECK(out[3] == 0xDEADBEEFULL, "only the spawned prefix of the buffer is written");
        CHECK(mid_ecs_world_is_alive(qw, out[0]) && mid_ecs_world_is_alive(qw, out[1])
                  && mid_ecs_world_is_alive(qw, out[2]),
              "all three returned entities are alive");
        CHECK(out[0] != out[1] && out[1] != out[2] && out[0] != out[2],
              "the returned entities are distinct");
        CHECK(!mid_ecs_world_is_alive(qw, doomed) && mid_ecs_world_is_alive(qw, keep),
              "the queued despawn ran and the untouched entity survived");
        CHECK(mid_ecs_world_entity_count(qw) == 4, "entity_count is 4 after apply (keep + 3 spawned)");
        CHECK(mid_ecs_commands_len(q) == 0 && mid_ecs_commands_spawn_count(q) == 0,
              "the queue is empty after apply");
        CHECK(mid_ecs_commands_apply(q, qw, NULL, 0) == 0,
              "a second apply with nothing queued returns 0, and a NULL buffer is fine");

        // A queued despawn of a stale handle must not touch the entity that
        // reused its slot.
        uint64_t stale = out[0];
        CHECK(mid_ecs_world_despawn(qw, stale) == MID_ECS_OK, "despawn the first spawned entity directly");
        uint64_t reuser = mid_ecs_world_spawn(qw);
        CHECK(reuser != stale, "the slot-reusing entity has a different packed value");
        CHECK(mid_ecs_commands_despawn(q, stale) == MID_ECS_OK
                  && mid_ecs_commands_apply(q, qw, NULL, 0) == 0,
              "a queued despawn of the stale handle applies cleanly");
        CHECK(mid_ecs_world_is_alive(qw, reuser),
              "the stale despawn did not kill the entity that reused the slot");

        // Bogus values are queued fine and are a no-op when run.
        CHECK(mid_ecs_commands_despawn(q, 0xFFFFFFFFFFFFFFFFULL) == MID_ECS_OK
                  && mid_ecs_commands_apply(q, qw, NULL, 0) == 0,
              "a bogus packed value queues and runs as a no-op, not a crash");

        // clear drops pending commands unrun.
        mid_ecs_commands_spawn(q);
        CHECK(mid_ecs_commands_clear(q) == MID_ECS_OK && mid_ecs_commands_len(q) == 0,
              "clear empties the queue");
        size_t before = mid_ecs_world_entity_count(qw);
        CHECK(mid_ecs_commands_apply(q, qw, NULL, 0) == 0 && mid_ecs_world_entity_count(qw) == before,
              "a cleared spawn never runs");

        // A queued spawn's entity id is known before apply and is the one apply returns.
        {
            uint64_t id0 = 0, id1 = 0, untouched = 0xABCDULL;
            CHECK(mid_ecs_commands_spawn(q) == MID_ECS_OK && mid_ecs_commands_spawn(q) == MID_ECS_OK,
                  "two spawns queue");
            CHECK(mid_ecs_commands_spawned_entity(q, 0, &id0) == MID_ECS_OK
                      && mid_ecs_commands_spawned_entity(q, 1, &id1) == MID_ECS_OK && id0 != id1,
                  "spawned_entity gives each queued spawn a distinct id at once");
            CHECK(!mid_ecs_world_is_alive(qw, id0) && !mid_ecs_world_is_alive(qw, id1),
                  "a reserved id is not alive before apply");
            CHECK(mid_ecs_commands_spawned_entity(q, 2, &untouched) == MID_ECS_NOT_FOUND && untouched == 0xABCDULL,
                  "spawned_entity past the last spawn is MID_ECS_NOT_FOUND and writes nothing");
            CHECK(mid_ecs_commands_spawned_entity(NULL, 0, &untouched) == MID_ECS_NULL_POINTER
                      && mid_ecs_commands_spawned_entity(q, 0, NULL) == MID_ECS_NULL_POINTER,
                  "spawned_entity with a NULL queue or a NULL out is MID_ECS_NULL_POINTER");
            uint64_t applied[2] = { 0, 0 };
            CHECK(mid_ecs_commands_apply(q, qw, applied, 2) == 2 && applied[0] == id0 && applied[1] == id1
                      && mid_ecs_world_is_alive(qw, id0) && mid_ecs_world_is_alive(qw, id1),
                  "apply returns the reserved ids in spawn order and they are alive afterwards");
            CHECK(mid_ecs_commands_spawned_entity(q, 0, &untouched) == MID_ECS_NOT_FOUND,
                  "the spawned list is emptied by apply");

            // A queue only applies to the world it was made for.
            MidEcsWorld *other = mid_ecs_world_new();
            CHECK(mid_ecs_commands_spawn(q) == MID_ECS_OK
                      && mid_ecs_commands_apply(q, other, applied, 2) == MID_ECS_INVALID_ARGUMENT
                      && mid_ecs_commands_spawn_count(q) == 1 && mid_ecs_world_entity_count(other) == 0,
                  "apply to a different world is MID_ECS_INVALID_ARGUMENT and runs nothing");
            CHECK(mid_ecs_commands_clear(q) == MID_ECS_OK, "the refused queue can be cleared");
            CHECK(mid_ecs_commands_new_for_world(NULL) == NULL, "a queue for a NULL world is NULL");
            mid_ecs_world_free(other);
        }

        // NULL handles are safe everywhere.
        CHECK(mid_ecs_commands_len(NULL) == 0 && mid_ecs_commands_spawn_count(NULL) == 0,
              "len and spawn_count on a NULL queue are 0");
        CHECK(mid_ecs_commands_spawn(NULL) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_despawn(NULL, 1) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_clear(NULL) == MID_ECS_NULL_POINTER,
              "spawn, despawn and clear on a NULL queue are MID_ECS_NULL_POINTER");
        CHECK(mid_ecs_commands_apply(NULL, qw, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_commands_apply(q, NULL, NULL, 0) == MID_ECS_NULL_POINTER,
              "apply with a NULL queue or a NULL world is MID_ECS_NULL_POINTER");
        mid_ecs_commands_free(NULL);
        CHECK(true, "freeing a NULL queue is a safe no-op");

        mid_ecs_commands_free(q);
        mid_ecs_world_free(qw);
    }

    // --- In-place mutable rows: row_mut stamps exactly the row it hands out ---
    {
        MidEcsWorld *mw = mid_ecs_test_write_fixture_world_new();
        uint32_t mu_health = mid_ecs_world_lookup_ffi_static_component_id(mw, "FfiHealthStatic");
        uint32_t mu_flag_a = mid_ecs_world_lookup_ffi_static_component_id(mw, "FfiFlagA");
        uint32_t mu_flag_b = mid_ecs_world_lookup_ffi_static_component_id(mw, "FfiFlagB");

        // Two entities hold only Health; one holds Health and FlagA.
        uint32_t mu_plain_arch[4], mu_flag_arch[4];
        CHECK(mid_ecs_world_archetypes_matching_static(mw, &mu_health, 1, &mu_flag_a, 1, NULL, 0, mu_plain_arch, 4) == 1
                  && mid_ecs_world_archetypes_matching_static(mw, &mu_health, 1, NULL, 0, &mu_flag_a, 1, mu_flag_arch, 4) == 1,
              "row_mut fixture: one {Health} archetype and one {Health, FlagA} archetype");
        uint64_t mu_plain[4], mu_flagged[4];
        CHECK(mid_ecs_world_static_component_entity_ids(mw, mu_plain_arch[0], mu_health, mu_plain, 4) == 2
                  && mid_ecs_world_static_component_entity_ids(mw, mu_flag_arch[0], mu_health, mu_flagged, 4) == 1,
              "two plain entities, one flagged");

        uint32_t mu_t0 = mid_ecs_world_change_tick(mw);
        mid_ecs_world_increment_change_tick(mw);

        MidEcsFfiSpanMut mu_span = { 0 };
        CHECK(mid_ecs_world_static_component_row_mut(mw, mu_plain[1], mu_health, &mu_span) == MID_ECS_OK
                  && mu_span.count == 1 && mu_span.stride == sizeof(uint32_t) && mu_span.ptr != NULL,
              "row_mut hands out one writable Health slot");
        *(uint32_t *)mu_span.ptr = 4242;

        // Exactly that row is Changed, and nothing is Added.
        uint32_t mu_health_only[1] = { mu_health };
        MidEcsRowFilter mu_changed = { .all_changed_ids = mu_health_only, .all_changed_len = 1 };
        MidEcsMatchedRow mu_rows[8];
        CHECK(mid_ecs_world_static_query_since(mw, mu_t0, &mu_changed, mu_rows, 8) == 1 && mu_rows[0].entity == mu_plain[1],
              "only the row row_mut handed out is Changed");
        MidEcsRowFilter mu_added = { .all_added_ids = mu_health_only, .all_added_len = 1 };
        CHECK(mid_ecs_world_static_query_since(mw, mu_t0, &mu_added, NULL, 0) == 0,
              "a mutation is not an addition");

        // The pointer is that row of the read-only span, and the write landed.
        MidEcsFfiSpan mu_ro;
        CHECK(mid_ecs_world_static_component_raw_span(mw, mu_rows[0].archetype_id, mu_health, &mu_ro) == MID_ECS_OK
                  && (const uint8_t *)mu_ro.ptr + (size_t)mu_rows[0].row * mu_ro.stride == (const uint8_t *)mu_span.ptr
                  && *(const uint32_t *)((const uint8_t *)mu_ro.ptr + (size_t)mu_rows[0].row * mu_ro.stride) == 4242,
              "the slot is the row's slot in the read-only span, holding the written value");

        // Contrast: the bulk form stamps every row of the archetype.
        MidEcsFfiSpanMut mu_bulk = { 0 };
        CHECK(mid_ecs_world_static_component_raw_span_mut(mw, mu_plain_arch[0], mu_health, &mu_bulk) == MID_ECS_OK
                  && mid_ecs_world_static_query_since(mw, mu_t0, &mu_changed, NULL, 0) == 2,
              "raw_span_mut over-reports: both {Health} rows are Changed after it");

        // Errors, in order, with *out_span untouched.
        MidEcsFfiSpanMut mu_untouched = { (uint8_t *)0xDEAD, 7, 9 };
        MidEcsFfiSpanMut mu_probe;
        int mu_ok = 1;
        int32_t mu_codes[5];
        uint64_t mu_bogus = 0x7FFFFFFFFFFFFFFFull;
        mu_probe = mu_untouched;
        mu_codes[0] = mid_ecs_world_static_component_row_mut(mw, mu_bogus, mu_health, &mu_probe);
        mu_ok = mu_ok && mu_probe.ptr == mu_untouched.ptr && mu_probe.count == 9;
        mu_probe = mu_untouched;
        mu_codes[1] = mid_ecs_world_static_component_row_mut(mw, mu_plain[0], 9999, &mu_probe);
        mu_ok = mu_ok && mu_probe.ptr == mu_untouched.ptr && mu_probe.count == 9;
        mu_probe = mu_untouched;
        mu_codes[2] = mid_ecs_world_static_component_row_mut(mw, mu_flagged[0], mu_flag_a, &mu_probe);
        mu_ok = mu_ok && mu_probe.ptr == mu_untouched.ptr && mu_probe.count == 9;
        mu_probe = mu_untouched;
        mu_codes[3] = mid_ecs_world_static_component_row_mut(mw, mu_plain[0], mu_flag_b, &mu_probe);
        mu_ok = mu_ok && mu_probe.ptr == mu_untouched.ptr && mu_probe.count == 9;
        mu_probe = mu_untouched;
        mu_codes[4] = mid_ecs_world_static_component_row_mut(mw, mu_plain[0], mu_flag_a, &mu_probe);
        mu_ok = mu_ok && mu_probe.ptr == mu_untouched.ptr && mu_probe.count == 9;
        CHECK(mu_codes[0] == MID_ECS_NOT_ALIVE, "a dead handle is MID_ECS_NOT_ALIVE");
        CHECK(mu_codes[1] == MID_ECS_NOT_FOUND, "an id never registered is MID_ECS_NOT_FOUND");
        CHECK(mu_codes[2] == MID_ECS_NOT_WRITABLE, "a read-only component is MID_ECS_NOT_WRITABLE");
        CHECK(mu_codes[3] == MID_ECS_NOT_FOUND, "an alive entity without the component is MID_ECS_NOT_FOUND");
        CHECK(mu_codes[4] == MID_ECS_NOT_WRITABLE, "read-only is decided before absence");
        CHECK(mu_ok, "*out_span is untouched by every error");
        CHECK(mid_ecs_world_static_component_row_mut(NULL, mu_plain[0], mu_health, &mu_probe) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_row_mut(mw, mu_plain[0], mu_health, NULL) == MID_ECS_NULL_POINTER,
              "a NULL world or out_span is MID_ECS_NULL_POINTER");

        // Reserved ids: mid_ecs_world_spawn already is the reservation. The id is real at
        // once, spawning leaves other archetypes' spans where they were, and queued commands
        // may use the id before the queue is applied.
        MidEcsFfiSpan mu_before, mu_after;
        CHECK(mid_ecs_world_static_component_raw_span(mw, mu_flag_arch[0], mu_health, &mu_before) == MID_ECS_OK,
              "span of the flagged archetype before the spawn");
        uint64_t mu_reserved = mid_ecs_world_spawn(mw);
        CHECK(mid_ecs_world_is_alive(mw, mu_reserved), "a spawned id is real at once");
        CHECK(mid_ecs_world_static_component_raw_span(mw, mu_flag_arch[0], mu_health, &mu_after) == MID_ECS_OK
                  && mu_after.ptr == mu_before.ptr && mu_after.count == mu_before.count,
              "spawning an empty entity does not move another archetype's span");
        MidEcsCommands *mu_q = mid_ecs_commands_new_for_world(mw);
        uint32_t mu_value = 99;
        CHECK(mid_ecs_commands_static_component_insert(mu_q, mw, mu_reserved, mu_health, (const uint8_t *)&mu_value, sizeof mu_value) == MID_ECS_OK
                  && mid_ecs_commands_apply(mu_q, mw, NULL, 0) == 0
                  && mid_ecs_world_static_component_row_mut(mw, mu_reserved, mu_health, &mu_span) == MID_ECS_OK
                  && *(const uint32_t *)mu_span.ptr == 99,
              "a queued insert on the reserved id applies and the value is there");
        mid_ecs_commands_clear(mu_q);
        mid_ecs_commands_free(mu_q);
        uint64_t mu_unused = mid_ecs_world_spawn(mw);
        CHECK(mid_ecs_world_is_alive(mw, mu_unused) && mid_ecs_world_despawn(mw, mu_unused) == MID_ECS_OK
                  && !mid_ecs_world_is_alive(mw, mu_unused),
              "a reservation is not a queued spawn: nothing takes it back but despawn");
        mid_ecs_world_free(mw);
    }

    // --- Filtered change queries: rows added/changed since last_run, across archetypes ---
    {
        MidEcsWorld *qw = mid_ecs_test_write_fixture_world_new();
        uint32_t qf_health = mid_ecs_world_lookup_ffi_static_component_id(qw, "FfiHealthStatic");
        uint32_t qf_flag_a = mid_ecs_world_lookup_ffi_static_component_id(qw, "FfiFlagA");
        uint32_t qf_flag_b = mid_ecs_world_lookup_ffi_static_component_id(qw, "FfiFlagB");

        // The fixture's three entities: {Health} twice and {Health, FlagA} once.
        uint32_t qf_plain_arch[4], qf_flag_arch[4];
        CHECK(mid_ecs_world_archetypes_matching_static(qw, &qf_health, 1, &qf_flag_a, 1, NULL, 0, qf_plain_arch, 4) == 1
                  && mid_ecs_world_archetypes_matching_static(qw, &qf_health, 1, NULL, 0, &qf_flag_a, 1, qf_flag_arch, 4) == 1,
              "filter fixture: one {Health} archetype and one {Health, FlagA} archetype");
        uint64_t qf_plain[4], qf_flagged[4];
        CHECK(mid_ecs_world_static_component_entity_ids(qw, qf_plain_arch[0], qf_health, qf_plain, 4) == 2
                  && mid_ecs_world_static_component_entity_ids(qw, qf_flag_arch[0], qf_health, qf_flagged, 4) == 1,
              "two entities hold only Health, one holds Health and FlagA");

        // Nothing has changed since the fixture settled.
        uint32_t qf_t0 = mid_ecs_world_change_tick(qw);
        uint32_t qf_health_only[1] = { qf_health };
        MidEcsRowFilter qf_changed = { .all_changed_ids = qf_health_only, .all_changed_len = 1 };
        MidEcsMatchedRow qf_rows[8];
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_changed, qf_rows, 8) == 0,
              "a tracker that has just read the tick sees no changed Health");

        // One step: Health 9 on the first plain entity and on the flagged one.
        mid_ecs_world_increment_change_tick(qw);
        uint32_t nine = 9;
        CHECK(mid_ecs_world_static_component_write(qw, qf_plain[0], qf_health, (const uint8_t *)&nine, sizeof nine) == MID_ECS_OK
                  && mid_ecs_world_static_component_write(qw, qf_flagged[0], qf_health, (const uint8_t *)&nine, sizeof nine) == MID_ECS_OK,
              "write Health on two entities in different archetypes");
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_changed, NULL, 0) == 2,
              "NULL buffer queries the count: two changed rows across two archetypes");
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_changed, qf_rows, 8) == 2
                  && qf_rows[0].archetype_id != qf_rows[1].archetype_id,
              "the two rows are in different archetypes");
        int qf_found_plain = 0, qf_found_flagged = 0, qf_values_ok = 1;
        for (int i = 0; i < 2; i++) {
            MidEcsFfiSpan span;
            if (mid_ecs_world_static_component_raw_span(qw, qf_rows[i].archetype_id, qf_health, &span) != MID_ECS_OK) {
                qf_values_ok = 0;
                continue;
            }
            const uint32_t *hp = (const uint32_t *)((const uint8_t *)span.ptr + (size_t)qf_rows[i].row * span.stride);
            qf_values_ok = qf_values_ok && *hp == 9;
            qf_found_plain += qf_rows[i].entity == qf_plain[0];
            qf_found_flagged += qf_rows[i].entity == qf_flagged[0];
        }
        CHECK(qf_found_plain == 1 && qf_found_flagged == 1,
              "the rows name the two written entities");
        CHECK(qf_values_ok, "each row indexes the archetype's span at the written value");

        // Structural lists narrow it.
        uint32_t qf_flag_only[1] = { qf_flag_a };
        MidEcsRowFilter qf_with = { .with_ids = qf_flag_only, .with_len = 1, .all_changed_ids = qf_health_only, .all_changed_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_with, qf_rows, 8) == 1 && qf_rows[0].entity == qf_flagged[0],
              "with FlagA: only the flagged entity");
        MidEcsRowFilter qf_without = { .without_ids = qf_flag_only, .without_len = 1, .all_changed_ids = qf_health_only, .all_changed_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_without, qf_rows, 8) == 1 && qf_rows[0].entity == qf_plain[0],
              "without FlagA: only the plain entity");

        // all_* is an AND, any_* an OR; FlagA was never written.
        uint32_t qf_both[2] = { qf_health, qf_flag_a };
        MidEcsRowFilter qf_all2 = { .all_changed_ids = qf_both, .all_changed_len = 2 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_all2, NULL, 0) == 0,
              "all_changed [Health, FlagA]: FlagA did not change, so no row (and the {Health} archetype lacks it)");
        MidEcsRowFilter qf_any2 = { .any_changed_ids = qf_both, .any_changed_len = 2 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_any2, NULL, 0) == 2,
              "any_changed [Health, FlagA]: the changed Health qualifies both rows");
        MidEcsRowFilter qf_any_flag = { .any_changed_ids = qf_flag_only, .any_changed_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_any_flag, NULL, 0) == 0,
              "any_changed [FlagA] alone: nothing");

        // Added versus changed: inserting FlagB is an addition, a write is not.
        uint32_t flag_b_value = 5;
        CHECK(mid_ecs_world_static_component_insert(qw, qf_plain[1], qf_flag_b, (const uint8_t *)&flag_b_value, sizeof flag_b_value) == MID_ECS_OK,
              "insert FlagB on the second plain entity");
        uint32_t qf_flag_b_only[1] = { qf_flag_b };
        MidEcsRowFilter qf_added_b = { .all_added_ids = qf_flag_b_only, .all_added_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_added_b, qf_rows, 8) == 1 && qf_rows[0].entity == qf_plain[1],
              "all_added [FlagB]: the entity it was inserted on");
        MidEcsRowFilter qf_added_health = { .all_added_ids = qf_health_only, .all_added_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_added_health, NULL, 0) == 0,
              "all_added [Health]: a write is not an addition, and a migration does not re-add");
        MidEcsRowFilter qf_mixed = { .any_added_ids = qf_flag_b_only, .any_added_len = 1, .any_changed_ids = qf_health_only, .any_changed_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_mixed, NULL, 0) == 3,
              "any_added [FlagB] + any_changed [Health] is one group: three rows");

        // The window.
        CHECK(mid_ecs_world_static_query_since(qw, mid_ecs_world_change_tick(qw), &qf_changed, NULL, 0) == 0,
              "last_run = the current tick: nothing is newer");
        CHECK(mid_ecs_world_static_query_since(qw, 0, &qf_changed, NULL, 0) == 3,
              "last_run 0 sees every Health row");

        // Buffers and errors.
        CHECK(mid_ecs_world_static_query_since(qw, qf_t0, &qf_changed, qf_rows, 1) == MID_ECS_BUFFER_TOO_SMALL,
              "a too-small buffer is MID_ECS_BUFFER_TOO_SMALL, not a partial fill");
        MidEcsRowFilter qf_empty = { 0 };
        CHECK(mid_ecs_world_static_query_since(qw, 0, &qf_empty, NULL, 0) == MID_ECS_INVALID_ARGUMENT,
              "no change term at all is MID_ECS_INVALID_ARGUMENT");
        uint32_t qf_bogus[1] = { 9999 };
        MidEcsRowFilter qf_bad_id = { .all_changed_ids = qf_bogus, .all_changed_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, 0, &qf_bad_id, NULL, 0) == MID_ECS_NOT_FOUND,
              "an unregistered id in a change list is MID_ECS_NOT_FOUND");
        MidEcsRowFilter qf_bad_with = { .with_ids = qf_bogus, .with_len = 1, .all_changed_ids = qf_health_only, .all_changed_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, 0, &qf_bad_with, NULL, 0) == 0,
              "an unknown id in the structural with list just matches nothing");
        MidEcsRowFilter qf_null_list = { .all_changed_len = 1 };
        CHECK(mid_ecs_world_static_query_since(qw, 0, &qf_null_list, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_query_since(NULL, 0, &qf_changed, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_query_since(qw, 0, NULL, NULL, 0) == MID_ECS_NULL_POINTER,
              "a NULL list pointer with a length, a NULL world and a NULL filter are MID_ECS_NULL_POINTER");
        mid_ecs_world_free(qw);
    }

    // --- Removal tracking: which entities lost a component ---
    {
        MidEcsWorld *rw = mid_ecs_test_write_fixture_world_new();
        uint32_t rm_health = mid_ecs_world_lookup_ffi_static_component_id(rw, "FfiHealthStatic");
        uint32_t rm_flag_a = mid_ecs_world_lookup_ffi_static_component_id(rw, "FfiFlagA");

        // The three fixture entities, found through the archetypes holding Health.
        uint32_t rm_arch[8];
        int32_t rm_arch_n = mid_ecs_world_archetypes_matching_static(rw, &rm_health, 1, NULL, 0, NULL, 0, rm_arch, 8);
        uint64_t rm_ents[8];
        size_t rm_ent_n = 0;
        for (int32_t i = 0; i < rm_arch_n; i++) {
            int32_t n = mid_ecs_world_static_component_entity_ids(rw, rm_arch[i], rm_health, rm_ents + rm_ent_n, 8 - rm_ent_n);
            if (n > 0) {
                rm_ent_n += (size_t)n;
            }
        }
        CHECK(rm_ent_n == 3, "removal fixture: three entities hold Health");

        uint64_t rm_out[8];
        CHECK(mid_ecs_world_static_component_tracks_removals(rw, rm_health) == 0,
              "removals of Health are not tracked to begin with");
        CHECK(mid_ecs_world_static_component_removal_count(rw, rm_health) == 0,
              "an untracked component's removal count is 0");
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, 0, rm_out, 8) == MID_ECS_NOT_TRACKED,
              "removed_since on an untracked component is MID_ECS_NOT_TRACKED, not an empty list");
        CHECK(mid_ecs_world_static_component_track_removals(rw, rm_health) == MID_ECS_OK
                  && mid_ecs_world_static_component_tracks_removals(rw, rm_health) == 1,
              "track_removals starts recording Health removals");
        CHECK(mid_ecs_world_static_component_track_removals(rw, rm_health) == MID_ECS_OK,
              "tracking twice is fine");
        CHECK(mid_ecs_world_static_component_track_removals(rw, rm_flag_a) == MID_ECS_OK,
              "tracking needs only a valid id, not a writable component");
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, 0, NULL, 0) == 0,
              "tracked and nothing removed yet: 0");

        uint32_t rm_t0 = mid_ecs_world_change_tick(rw);
        mid_ecs_world_increment_change_tick(rw);
        CHECK(mid_ecs_world_static_component_remove(rw, rm_ents[0], rm_health) == MID_ECS_OK,
              "remove Health from the first entity");
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, rm_t0, NULL, 0) == 1
                  && mid_ecs_world_static_component_removed_since(rw, rm_health, rm_t0, rm_out, 8) == 1
                  && rm_out[0] == rm_ents[0],
              "removed_since reports exactly that entity");
        CHECK(mid_ecs_world_is_alive(rw, rm_ents[0]), "losing a component does not despawn the entity");

        CHECK(mid_ecs_world_despawn(rw, rm_ents[1]) == MID_ECS_OK, "despawn the second entity");
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, rm_t0, rm_out, 8) == 2
                  && rm_out[0] == rm_ents[0] && rm_out[1] == rm_ents[1],
              "a despawn records its components too, oldest first");

        CHECK(mid_ecs_world_static_component_remove(rw, rm_ents[0], rm_health) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_removal_count(rw, rm_health) == 2,
              "a refused removal (the entity no longer has Health) records nothing");

        // The window: removals at or before last_run are not reported.
        uint32_t rm_t1 = mid_ecs_world_change_tick(rw);
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, rm_t1, NULL, 0) == 0,
              "nothing was removed after the current tick");
        mid_ecs_world_increment_change_tick(rw);
        CHECK(mid_ecs_world_static_component_remove(rw, rm_ents[2], rm_health) == MID_ECS_OK,
              "remove Health from the third entity, a tick later");
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, rm_t1, rm_out, 8) == 1
                  && rm_out[0] == rm_ents[2],
              "only the removal after rm_t1 is reported");
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, 0, rm_out, 8) == 3,
              "last_run 0 reports all three");
        CHECK(mid_ecs_world_static_component_removed_since(rw, rm_health, 0, rm_out, 2) == MID_ECS_BUFFER_TOO_SMALL,
              "a too-small buffer is MID_ECS_BUFFER_TOO_SMALL, not a partial fill");

        // Trimming drops what a reader at rm_t1 could not see; the component stays tracked.
        CHECK(mid_ecs_world_trim_removals(rw, rm_t1) == MID_ECS_OK
                  && mid_ecs_world_static_component_removal_count(rw, rm_health) == 1
                  && mid_ecs_world_static_component_tracks_removals(rw, rm_health) == 1,
              "trim_removals drops the old entries and keeps the component tracked");

        // Errors.
        CHECK(mid_ecs_world_static_component_track_removals(rw, 9999) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_tracks_removals(rw, 9999) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_removal_count(rw, 9999) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_static_component_removed_since(rw, 9999, 0, NULL, 0) == MID_ECS_NOT_FOUND,
              "an id this world never issued is MID_ECS_NOT_FOUND, for all four functions");
        CHECK(mid_ecs_world_static_component_track_removals(NULL, rm_health) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_tracks_removals(NULL, rm_health) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_removal_count(NULL, rm_health) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_static_component_removed_since(NULL, rm_health, 0, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_trim_removals(NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_clear_removals(NULL) == MID_ECS_NULL_POINTER,
              "a NULL world is MID_ECS_NULL_POINTER");
        mid_ecs_world_free(rw);

        // Both id spaces, on the Sparse-Shell + Archetype-Core fixture. A despawn
        // removes the entity's components from both storages.
        MidEcsWorld *sw = mid_ecs_test_fixture_world_new();
        uint32_t rm_sparse = mid_ecs_world_lookup_ffi_component_id(sw, "FfiHealth");
        uint32_t rm_static = mid_ecs_world_lookup_ffi_static_component_id(sw, "FfiHealthStatic");
        uint64_t rm_sparse_ents[4];
        CHECK(mid_ecs_world_component_entity_ids(sw, rm_sparse, rm_sparse_ents, 4) == 2,
              "the fixture has two entities with the Sparse-Shell Health");

        // Tracking one id space does not track the other, even when the numbers match.
        CHECK(mid_ecs_world_static_component_track_removals(sw, rm_static) == MID_ECS_OK
                  && mid_ecs_world_component_tracks_removals(sw, rm_sparse) == 0,
              "tracking the Archetype-Core component does not track the Sparse-Shell one");
        CHECK(mid_ecs_world_component_removed_since(sw, rm_sparse, 0, rm_out, 8) == MID_ECS_NOT_TRACKED,
              "Sparse-Shell removed_since is MID_ECS_NOT_TRACKED until tracked");
        CHECK(mid_ecs_world_component_track_removals(sw, rm_sparse) == MID_ECS_OK
                  && mid_ecs_world_component_tracks_removals(sw, rm_sparse) == 1,
              "track the Sparse-Shell component too");

        uint32_t rm_s0 = mid_ecs_world_change_tick(sw);
        mid_ecs_world_increment_change_tick(sw);
        CHECK(mid_ecs_world_despawn(sw, rm_sparse_ents[0]) == MID_ECS_OK, "despawn one fixture entity");
        CHECK(mid_ecs_world_component_removed_since(sw, rm_sparse, rm_s0, rm_out, 8) == 1
                  && rm_out[0] == rm_sparse_ents[0],
              "the Sparse-Shell removal is recorded by the despawn");
        CHECK(mid_ecs_world_static_component_removed_since(sw, rm_static, rm_s0, rm_out, 8) == 1
                  && rm_out[0] == rm_sparse_ents[0],
              "and so is the Archetype-Core one");
        CHECK(mid_ecs_world_component_removal_count(sw, rm_sparse) == 1
                  && mid_ecs_world_component_removal_count(sw, 9999) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_component_removed_since(sw, 9999, 0, NULL, 0) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_component_track_removals(NULL, rm_sparse) == MID_ECS_NULL_POINTER,
              "Sparse-Shell count, NOT_FOUND and NULL world behave like the Archetype-Core ones");

        CHECK(mid_ecs_world_clear_removals(sw) == MID_ECS_OK
                  && mid_ecs_world_component_removal_count(sw, rm_sparse) == 0
                  && mid_ecs_world_static_component_removal_count(sw, rm_static) == 0
                  && mid_ecs_world_component_tracks_removals(sw, rm_sparse) == 1,
              "clear_removals empties every log and keeps both components tracked");
        mid_ecs_world_increment_change_tick(sw);
        CHECK(mid_ecs_world_despawn(sw, rm_sparse_ents[1]) == MID_ECS_OK
                  && mid_ecs_world_component_removal_count(sw, rm_sparse) == 1,
              "still recording after a clear");
        mid_ecs_world_free(sw);
    }

    // ---- Parent/child hierarchy ----
    {
        MidEcsWorld *hw = mid_ecs_world_new();
        CHECK(mid_ecs_world_enable_hierarchy(NULL) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_enable_hierarchy(hw) == MID_ECS_OK
                  && mid_ecs_world_enable_hierarchy(hw) == MID_ECS_OK,
              "enable_hierarchy rejects NULL and is idempotent");

        uint64_t root = mid_ecs_world_spawn(hw);
        uint64_t k0 = mid_ecs_world_spawn(hw);
        uint64_t k1 = mid_ecs_world_spawn(hw);
        uint64_t k2 = mid_ecs_world_spawn(hw);
        uint64_t grand = mid_ecs_world_spawn(hw);
        CHECK(mid_ecs_world_set_parent(hw, k0, root) == MID_ECS_OK
                  && mid_ecs_world_set_parent(hw, k1, root) == MID_ECS_OK
                  && mid_ecs_world_set_parent(hw, k2, root) == MID_ECS_OK
                  && mid_ecs_world_set_parent(hw, grand, k1) == MID_ECS_OK,
              "set_parent builds a small tree");

        uint64_t kids[8] = {0};
        CHECK(mid_ecs_world_children(hw, root, NULL, 0) == 3
                  && mid_ecs_world_children(hw, root, kids, 8) == 3
                  && kids[0] == k0 && kids[1] == k1 && kids[2] == k2,
              "children reports the count and the children in the order they were added");
        uint64_t small[2] = {77, 77};
        CHECK(mid_ecs_world_children(hw, root, small, 2) == MID_ECS_BUFFER_TOO_SMALL
                  && small[0] == 77 && small[1] == 77,
              "children with too small a buffer fails and writes nothing");

        uint64_t got = 0;
        CHECK(mid_ecs_world_parent(hw, grand, &got) == MID_ECS_OK && got == k1
                  && mid_ecs_world_parent(hw, root, &got) == MID_ECS_NOT_FOUND && got == k1
                  && mid_ecs_world_parent(hw, grand, NULL) == MID_ECS_NULL_POINTER,
              "parent reads the parent, reports NOT_FOUND for a root and leaves the output alone");

        CHECK(mid_ecs_world_set_parent(hw, root, root) == MID_ECS_INVALID_ARGUMENT
                  && mid_ecs_world_set_parent(hw, root, grand) == MID_ECS_CYCLE
                  && mid_ecs_world_set_parent(hw, k0, 0xFFFFFFFFFFFFFFFFull) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_children(hw, root, NULL, 0) == 3,
              "self parent, cycle and dead parent are refused with distinct codes and change nothing");

        CHECK(mid_ecs_world_set_parent(hw, k2, k0) == MID_ECS_OK
                  && mid_ecs_world_children(hw, root, kids, 8) == 2
                  && kids[0] == k0 && kids[1] == k1
                  && mid_ecs_world_children(hw, k0, kids, 8) == 1 && kids[0] == k2,
              "set_parent moves a child to a new parent");

        CHECK(mid_ecs_world_remove_parent(hw, k2) == MID_ECS_OK
                  && mid_ecs_world_remove_parent(hw, k2) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_is_alive(hw, k2)
                  && mid_ecs_world_children(hw, k0, NULL, 0) == 0,
              "remove_parent detaches, then reports NOT_FOUND, and the child stays alive");

        CHECK(mid_ecs_world_despawn(hw, root) == MID_ECS_OK
                  && !mid_ecs_world_is_alive(hw, root)
                  && !mid_ecs_world_is_alive(hw, k0)
                  && !mid_ecs_world_is_alive(hw, k1)
                  && !mid_ecs_world_is_alive(hw, grand)
                  && mid_ecs_world_is_alive(hw, k2),
              "despawning a parent despawns its whole subtree, and not the detached child");

        uint64_t p2 = mid_ecs_world_spawn(hw);
        uint64_t c2a = mid_ecs_world_spawn(hw);
        uint64_t c2b = mid_ecs_world_spawn(hw);
        uint64_t g2 = mid_ecs_world_spawn(hw);
        mid_ecs_world_set_parent(hw, c2a, p2);
        mid_ecs_world_set_parent(hw, c2b, p2);
        mid_ecs_world_set_parent(hw, g2, c2b);
        CHECK(mid_ecs_world_clear_children(hw, p2) == 2
                  && mid_ecs_world_is_alive(hw, c2a) && mid_ecs_world_is_alive(hw, c2b)
                  && mid_ecs_world_children(hw, p2, NULL, 0) == 0
                  && mid_ecs_world_children(hw, c2b, NULL, 0) == 1,
              "clear_children detaches the children (and keeps their own subtrees)");
        mid_ecs_world_set_parent(hw, c2a, p2);
        mid_ecs_world_set_parent(hw, c2b, p2);
        CHECK(mid_ecs_world_despawn_children(hw, p2) == 3
                  && mid_ecs_world_is_alive(hw, p2)
                  && !mid_ecs_world_is_alive(hw, c2a) && !mid_ecs_world_is_alive(hw, g2)
                  && mid_ecs_world_despawn_children(hw, p2) == 0,
              "despawn_children returns the count, keeps the parent, and is then a no-op");

        CHECK(mid_ecs_world_children(NULL, p2, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_set_parent(NULL, c2a, p2) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_clear_children(hw, c2a) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_despawn_children(hw, c2a) == MID_ECS_NOT_ALIVE,
              "hierarchy functions reject a NULL world and a dead entity");
        mid_ecs_world_free(hw);
    }

    // ---- Disabling an entity ----
    {
        MidEcsWorld *dw = mid_ecs_world_new();
        uint64_t top = mid_ecs_world_spawn(dw);
        uint64_t mid = mid_ecs_world_spawn(dw);
        uint64_t low = mid_ecs_world_spawn(dw);
        uint64_t other = mid_ecs_world_spawn(dw);
        mid_ecs_world_set_parent(dw, mid, top);
        mid_ecs_world_set_parent(dw, low, mid);

        CHECK(!mid_ecs_world_is_disabled(dw, top) && !mid_ecs_world_is_effectively_disabled(dw, low),
              "a fresh entity is neither disabled nor effectively disabled");
        CHECK(mid_ecs_world_set_disabled(dw, top, true) == MID_ECS_OK
                  && mid_ecs_world_is_disabled(dw, top)
                  && mid_ecs_world_is_effectively_disabled(dw, top),
              "set_disabled(true) disables the entity");
        CHECK(!mid_ecs_world_is_disabled(dw, mid) && mid_ecs_world_is_effectively_disabled(dw, mid)
                  && !mid_ecs_world_is_disabled(dw, low) && mid_ecs_world_is_effectively_disabled(dw, low),
              "its descendants are effectively disabled, but not disabled themselves");
        CHECK(!mid_ecs_world_is_effectively_disabled(dw, other),
              "an unrelated entity is untouched");

        CHECK(mid_ecs_world_set_disabled(dw, top, true) == MID_ECS_OK && mid_ecs_world_is_disabled(dw, top),
              "disabling an already disabled entity is MID_ECS_OK and changes nothing");
        CHECK(mid_ecs_world_set_disabled(dw, mid, true) == MID_ECS_OK
                  && mid_ecs_world_set_disabled(dw, top, false) == MID_ECS_OK
                  && !mid_ecs_world_is_effectively_disabled(dw, top)
                  && mid_ecs_world_is_disabled(dw, mid) && mid_ecs_world_is_effectively_disabled(dw, low),
              "enabling the top leaves a child that was disabled itself, and what is below it, disabled");

        mid_ecs_world_set_disabled(dw, mid, false);
        CHECK(!mid_ecs_world_is_effectively_disabled(dw, mid) && !mid_ecs_world_is_effectively_disabled(dw, low),
              "enabling the child enables the whole chain");

        CHECK(mid_ecs_world_set_disabled(dw, top, true) == MID_ECS_OK
                  && mid_ecs_world_set_parent(dw, other, top) == MID_ECS_OK
                  && mid_ecs_world_is_effectively_disabled(dw, other)
                  && mid_ecs_world_remove_parent(dw, other) == MID_ECS_OK
                  && !mid_ecs_world_is_effectively_disabled(dw, other),
              "moving an entity under a disabled parent disables it, and moving it out enables it again");

        CHECK(mid_ecs_world_is_alive(dw, top) && mid_ecs_world_entity_count(dw) == 4,
              "disabling never removes an entity from the world");

        CHECK(mid_ecs_world_set_disabled(NULL, top, true) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_set_disabled(dw, 0xFFFFFFFFFFFFFFFFull, true) == MID_ECS_NOT_ALIVE
                  && !mid_ecs_world_is_disabled(NULL, top)
                  && !mid_ecs_world_is_effectively_disabled(NULL, top)
                  && !mid_ecs_world_is_disabled(dw, 0xFFFFFFFFFFFFFFFFull)
                  && !mid_ecs_world_is_effectively_disabled(dw, 0xFFFFFFFFFFFFFFFFull),
              "a NULL world is MID_ECS_NULL_POINTER or false, a bogus entity MID_ECS_NOT_ALIVE or false");

        mid_ecs_world_despawn(dw, top);
        CHECK(!mid_ecs_world_is_disabled(dw, top) && !mid_ecs_world_is_effectively_disabled(dw, low)
                  && mid_ecs_world_set_disabled(dw, top, false) == MID_ECS_NOT_ALIVE,
              "a despawned entity reads as not disabled, and set_disabled on it is MID_ECS_NOT_ALIVE");
        mid_ecs_world_free(dw);
    }

    // ---- Switching a component off ----
    {
        MidEcsWorld *tw = mid_ecs_test_toggle_fixture_world_new();
        uint32_t t_health = mid_ecs_world_lookup_ffi_static_component_id(tw, "FfiHealthStatic");
        uint32_t t_flag_a = mid_ecs_world_lookup_ffi_static_component_id(tw, "FfiFlagA");
        uint32_t t_flag_b = mid_ecs_world_lookup_ffi_static_component_id(tw, "FfiFlagB");
        CHECK(t_health != MID_ECS_INVALID_ID && t_flag_a != MID_ECS_INVALID_ID && t_flag_b != MID_ECS_INVALID_ID,
              "toggle fixture: FfiHealthStatic / FfiFlagA / FfiFlagB resolve");
        uint64_t t_first = 0, t_second = 0, t_flag_only = 0;
        CHECK(entity_with_u32(tw, t_health, 1, &t_first) && entity_with_u32(tw, t_health, 2, &t_second)
                  && entity_with_u32(tw, t_flag_a, 30, &t_flag_only),
              "toggle fixture: the three entities are found by value");

        bool on = false;
        CHECK(mid_ecs_world_is_component_enabled(tw, t_first, t_health, &on) == MID_ECS_OK && on,
              "a component is on until it is switched off");
        CHECK(mid_ecs_world_set_component_enabled(tw, t_first, t_health, false) == MID_ECS_OK,
              "set_component_enabled(false) switches a toggleable component off");
        on = true;
        CHECK(mid_ecs_world_is_component_enabled(tw, t_first, t_health, &on) == MID_ECS_OK && !on,
              "it then reads off");
        CHECK(mid_ecs_world_is_component_enabled(tw, t_second, t_health, &on) == MID_ECS_OK && on
                  && mid_ecs_world_is_component_enabled(tw, t_first, t_flag_a, &on) == MID_ECS_OK && on,
              "another entity's component, and the same entity's other component, are untouched");

        uint32_t value = 0;
        CHECK(u32_of(tw, t_health, t_first, &value) && value == 1,
              "the raw spans still hold the off component's value (they are not filtered)");

        CHECK(mid_ecs_world_set_component_enabled(tw, t_first, t_health, false) == MID_ECS_OK
                  && mid_ecs_world_is_component_enabled(tw, t_first, t_health, &on) == MID_ECS_OK && !on,
              "switching off an already off component is MID_ECS_OK and changes nothing");
        CHECK(mid_ecs_world_set_component_enabled(tw, t_first, t_health, true) == MID_ECS_OK
                  && mid_ecs_world_is_component_enabled(tw, t_first, t_health, &on) == MID_ECS_OK && on,
              "set_component_enabled(true) switches it back on");
        CHECK(u32_of(tw, t_health, t_first, &value) && value == 1,
              "and the value survived the round trip");

        CHECK(mid_ecs_world_set_component_enabled(NULL, t_first, t_health, false) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_is_component_enabled(NULL, t_first, t_health, &on) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_is_component_enabled(tw, t_first, t_health, NULL) == MID_ECS_NULL_POINTER,
              "a NULL world or a NULL out pointer is MID_ECS_NULL_POINTER");
        CHECK(mid_ecs_world_set_component_enabled(tw, 0xFFFFFFFFFFFFFFFFull, t_health, false) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_is_component_enabled(tw, 0xFFFFFFFFFFFFFFFFull, t_health, &on) == MID_ECS_NOT_ALIVE,
              "a bogus entity is MID_ECS_NOT_ALIVE");
        CHECK(mid_ecs_world_set_component_enabled(tw, t_first, 9999, false) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_is_component_enabled(tw, t_first, 9999, &on) == MID_ECS_NOT_FOUND,
              "an unregistered component id is MID_ECS_NOT_FOUND");
        CHECK(mid_ecs_world_set_component_enabled(tw, t_first, t_flag_a, false) == MID_ECS_INVALID_ARGUMENT
                  && mid_ecs_world_is_component_enabled(tw, t_first, t_flag_a, &on) == MID_ECS_OK && on,
              "a registered type that was not opted in is MID_ECS_INVALID_ARGUMENT and stays on");
        CHECK(mid_ecs_world_set_component_enabled(tw, t_second, t_flag_b, false) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_set_component_enabled(tw, t_flag_only, t_health, false) == MID_ECS_NOT_FOUND,
              "a component the entity does not hold is MID_ECS_NOT_FOUND");
        CHECK(mid_ecs_world_is_component_enabled(tw, t_first, t_health, &on) == MID_ECS_OK && on,
              "none of the refusals changed anything");
        mid_ecs_world_free(tw);
    }

#ifdef MID_ECS_REFLECT
    // --- Disabled entities in the JSON query (a build with the `reflect` feature) ---
    {
        MidEcsWorld *jw = mid_ecs_test_reflect_fixture_world_new();
        char jout[2048];
        char jerr[256];
        uint64_t extra = mid_ecs_world_spawn(jw);

        int32_t n = mid_ecs_world_query_json(jw, "{}", jout, sizeof jout, jerr, sizeof jerr);
        CHECK(n > 0 && strstr(jout, "\"total\":6,") != NULL, "query_json: {} sees the extra entity before it is disabled");

        CHECK(mid_ecs_world_set_disabled(jw, extra, true) == MID_ECS_OK, "the extra entity is disabled");
        n = mid_ecs_world_query_json(jw, "{}", jout, sizeof jout, jerr, sizeof jerr);
        CHECK(n > 0 && strstr(jout, "\"total\":5,") != NULL,
              "query_json: {} skips a disabled entity by default");
        n = mid_ecs_world_query_json(jw, "{\"include_disabled\":true}", jout, sizeof jout, jerr, sizeof jerr);
        CHECK(n > 0 && strstr(jout, "\"total\":6,") != NULL,
              "query_json: include_disabled true brings it back");
        n = mid_ecs_world_query_json(jw, "{\"include_disabled\":\"yes\"}", jout, sizeof jout, jerr, sizeof jerr);
        CHECK(n < 0 && strstr(jerr, "include_disabled") != NULL,
              "query_json: include_disabled must be a boolean, and the message names the key");
        mid_ecs_world_free(jw);
    }
#endif

#ifdef MID_ECS_REFLECT
    // --- Run-time query as JSON (a build with the `reflect` feature) ---
    {
        MidEcsWorld *qw = mid_ecs_test_reflect_fixture_world_new();
        char out[2048];
        char err[256];

        int32_t all_len = mid_ecs_world_query_json(qw, "{}", NULL, 0, NULL, 0);
        CHECK(all_len > 0 && (size_t)all_len < sizeof out, "query_json: a NULL buffer reports the length");
        int32_t n = mid_ecs_world_query_json(qw, "{}", out, sizeof out, err, sizeof err);
        CHECK(n == all_len && strlen(out) == (size_t)n && err[0] == '\0',
              "query_json: the reply is NUL-terminated at that length and the message is empty");
        CHECK(strstr(out, "\"total\":5,\"count\":5") != NULL, "query_json: {} matches all five entities");

        n = mid_ecs_world_query_json(
            qw,
            "{\"with\":[\"FfiHealthStatic\"],\"select\":[\"FfiHealthStatic\",\"FfiHealth\"],\"has\":[\"FfiHealth\"]}",
            out, sizeof out, err, sizeof err);
        CHECK(n > 0 && strstr(out, "\"total\":3,\"count\":3") != NULL,
              "query_json: with an Archetype Core name matches its three holders");
        CHECK(strstr(out, "\"components\":{\"FfiHealthStatic\":{\"hp\":100},\"FfiHealth\":{\"hp\":10}},\"has\":{\"FfiHealth\":true}") != NULL
                  && strstr(out, "\"components\":{\"FfiHealthStatic\":{\"hp\":200},\"FfiHealth\":{\"hp\":20}}") != NULL,
              "query_json: select returns the values of both storages, in the order asked");
        CHECK(strstr(out, "\"components\":{\"FfiHealthStatic\":{\"hp\":300}},\"has\":{\"FfiHealth\":false}") != NULL,
              "query_json: a selected component the entity lacks is left out");
        uint64_t first = nth_entity(out, 0);
        CHECK(first != 0 && mid_ecs_world_is_alive(qw, first),
              "query_json: an entity in the reply is a live entity id for the other functions");

        n = mid_ecs_world_query_json(qw, "{\"with\":[\"FfiHealth\"],\"without\":[\"FfiHealthStatic\"]}", out, sizeof out, NULL, 0);
        CHECK(n > 0 && strstr(out, "\"total\":1,") != NULL,
              "query_json: a Sparse Shell name filters, and without excludes");
        n = mid_ecs_world_query_json(qw, "{\"offset\":1,\"limit\":2}", out, sizeof out, NULL, 0);
        CHECK(n > 0 && strstr(out, "\"total\":5,\"count\":2") != NULL,
              "query_json: offset and limit cut the rows and not the total");

        // A buffer one byte short is refused whole, and says why.
        char sentinel[sizeof out];
        memset(sentinel, 0x55, sizeof sentinel);
        CHECK(mid_ecs_world_query_json(qw, "{}", sentinel, (size_t)all_len, err, sizeof err) == MID_ECS_BUFFER_TOO_SMALL
                  && sentinel[0] == 0x55 && sentinel[all_len - 1] == 0x55 && err[0] != '\0',
              "query_json: room for the text but not its NUL is BUFFER_TOO_SMALL, nothing written, a message given");

        CHECK(mid_ecs_world_query_json(qw, "{\"with\":[\"Nope\"]}", NULL, 0, err, sizeof err) == MID_ECS_NOT_FOUND
                  && strstr(err, "Nope") != NULL,
              "query_json: an unregistered name is NOT_FOUND and the message names it");
        CHECK(mid_ecs_world_query_json(qw, "{\"wiht\":[]}", NULL, 0, err, sizeof err) == MID_ECS_INVALID_ARGUMENT
                  && strstr(err, "wiht") != NULL,
              "query_json: an unknown key is INVALID_ARGUMENT");
        CHECK(mid_ecs_world_query_json(qw, "not json", NULL, 0, NULL, 0) == MID_ECS_INVALID_ARGUMENT
                  && mid_ecs_world_query_json(qw, "{\"added\":[\"FfiHealth\"]}", NULL, 0, NULL, 0) == MID_ECS_INVALID_ARGUMENT,
              "query_json: bad JSON and a Sparse Shell name in added are INVALID_ARGUMENT");
        CHECK(mid_ecs_world_query_json(NULL, "{}", NULL, 0, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_query_json(qw, NULL, NULL, 0, NULL, 0) == MID_ECS_NULL_POINTER,
              "query_json: a NULL world or spec is NULL_POINTER");

        MidEcsWorld *bare = mid_ecs_world_new();
        CHECK(mid_ecs_world_query_json(bare, "{}", NULL, 0, err, sizeof err) == MID_ECS_NOT_FOUND && err[0] != '\0',
              "query_json: a world with no type registry is NOT_FOUND");
        mid_ecs_world_free(bare);
        mid_ecs_world_free(qw);
    }

    // --- Copying entities (a build with the `reflect` feature) ---
    {
        char out[2048];
        char err[256];
        char needle[96];
        MidEcsWorld *cw = mid_ecs_test_clone_fixture_world_new();

        // Find a, b and c by what they hold: a has the link, to b.
        int32_t n = mid_ecs_world_query_json(cw, "{\"with\":[\"FfiLink\"],\"select\":[\"FfiLink\"]}", out, sizeof out, NULL, 0);
        CHECK(n > 0, "clone fixture: the link holder is found");
        uint64_t a = nth_entity(out, 0);
        const char *link = strstr(out, "\"FfiLink\":");
        uint64_t b = link != NULL ? strtoull(link + strlen("\"FfiLink\":"), NULL, 10) : 0;
        n = mid_ecs_world_query_json(cw, "{\"without\":[\"FfiHealthStatic\"]}", out, sizeof out, NULL, 0);
        uint64_t c = nth_entity(out, 0);
        CHECK(mid_ecs_world_is_alive(cw, a) && mid_ecs_world_is_alive(cw, b) && mid_ecs_world_is_alive(cw, c)
                  && a != b && b != c && a != c,
              "clone fixture: a, b and c are three live entities");

        // One entity, defaults: no parent, no children, a different entity.
        uint64_t copy = 0;
        uint32_t skipped = 99;
        size_t before = mid_ecs_world_entity_count(cw);
        CHECK(mid_ecs_world_clone_entity(cw, a, 0, 0, &copy, &skipped, err, sizeof err) == MID_ECS_OK
                  && copy != 0 && copy != a && mid_ecs_world_is_alive(cw, copy)
                  && mid_ecs_world_entity_count(cw) == before + 1,
              "clone_entity: copies one live entity into the same world");
        CHECK(skipped == 0 && err[0] == '\0', "clone_entity: nothing was left out, so the count is 0 and the message empty");
        uint64_t parent_of_copy = 0;
        CHECK(mid_ecs_world_parent(cw, copy, &parent_of_copy) == MID_ECS_NOT_FOUND,
              "clone_entity: the copy has no parent by default");
        n = mid_ecs_world_query_json(cw, "{\"with\":[\"FfiHealthStatic\"],\"select\":[\"FfiHealthStatic\"]}", out, sizeof out, NULL, 0);
        CHECK(strstr(out, "\"total\":3") != NULL, "clone_entity: the copy has the registered component too");
        snprintf(needle, sizeof needle, "\"FfiLink\":%llu", (unsigned long long)b);
        n = mid_ecs_world_query_json(cw, "{\"with\":[\"FfiLink\"],\"select\":[\"FfiLink\"]}", out, sizeof out, NULL, 0);
        const char *first_hit = strstr(out, needle);
        CHECK(strstr(out, "\"total\":2") != NULL && first_hit != NULL && strstr(first_hit + 1, needle) != NULL,
              "clone_entity: a handle to an entity that was not copied is kept in the same world");

        // A component nobody registered is left out and counted.
        CHECK(mid_ecs_world_clone_entity(cw, b, 0, 0, &copy, &skipped, err, sizeof err) == MID_ECS_OK
                  && skipped == 1 && strstr(err, "not registered") != NULL,
              "clone_entity: an unregistered component is left out, counted, and said so");

        // A parent, and the subtree.
        CHECK(mid_ecs_world_set_parent(cw, c, a) == MID_ECS_OK, "clone fixture: c goes under a");
        uint64_t kids[4];
        CHECK(mid_ecs_world_clone_entity(cw, a, 0, 0, &copy, NULL, NULL, 0) == MID_ECS_OK
                  && mid_ecs_world_children(cw, copy, kids, 4) == 0,
              "clone_entity: children are not copied by default");
        CHECK(mid_ecs_world_clone_entity(cw, a, MID_ECS_CLONE_SUBTREE, 0, &copy, NULL, NULL, 0) == MID_ECS_OK
                  && mid_ecs_world_children(cw, copy, kids, 4) == 1 && kids[0] != c && mid_ecs_world_is_alive(cw, kids[0]),
              "clone_entity: MID_ECS_CLONE_SUBTREE copies the children, as new entities");
        uint64_t under = 0;
        CHECK(mid_ecs_world_clone_entity(cw, b, 0, a, &under, NULL, NULL, 0) == MID_ECS_OK
                  && mid_ecs_world_parent(cw, under, &parent_of_copy) == MID_ECS_OK && parent_of_copy == a
                  && mid_ecs_world_children(cw, a, kids, 4) == 2 && kids[1] == under,
              "clone_entity: a parent makes the copy its last child");

        // Refusals change nothing.
        before = mid_ecs_world_entity_count(cw);
        CHECK(mid_ecs_world_clone_entity(NULL, a, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_clone_entity(cw, a, 2u, 0, NULL, NULL, err, sizeof err) == MID_ECS_INVALID_ARGUMENT && err[0] != '\0'
                  && mid_ecs_world_clone_entity(cw, 0, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_clone_entity(cw, a, 0, 0xdeadbeefULL, NULL, NULL, NULL, 0) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_entity_count(cw) == before,
              "clone_entity: NULL world, unknown flag bits, a dead source and a dead parent are refused, and nothing changed");
        MidEcsWorld *bare = mid_ecs_world_new();
        uint64_t bare_e = mid_ecs_world_spawn(bare);
        CHECK(mid_ecs_world_clone_entity(bare, bare_e, 0, 0, NULL, NULL, err, sizeof err) == MID_ECS_NOT_FOUND && err[0] != '\0'
                  && mid_ecs_world_entity_count(bare) == 1,
              "clone_entity: a world with no type registry is NOT_FOUND");

        // Between two worlds.
        MidEcsWorld *dw = mid_ecs_test_clone_fixture_world_new();
        uint64_t pair[2] = {a, b};
        uint64_t copies[2] = {0, 0};
        size_t dbefore = mid_ecs_world_entity_count(dw);
        size_t sbefore = mid_ecs_world_entity_count(cw);
        CHECK(mid_ecs_world_copy_entities(dw, cw, pair, 2, 0, 0, copies, &skipped, err, sizeof err) == MID_ECS_OK
                  && copies[0] != 0 && copies[1] != 0 && copies[0] != copies[1]
                  && mid_ecs_world_is_alive(dw, copies[0]) && mid_ecs_world_is_alive(dw, copies[1])
                  && mid_ecs_world_entity_count(dw) == dbefore + 2 && mid_ecs_world_entity_count(cw) == sbefore,
              "copy_entities: two entities go into the other world and the source world is untouched");
        CHECK(skipped == 1 && strstr(err, "not registered") != NULL,
              "copy_entities: the unregistered component is counted here too");
        snprintf(needle, sizeof needle, "\"FfiLink\":%llu", (unsigned long long)copies[1]);
        n = mid_ecs_world_query_json(dw, "{\"with\":[\"FfiLink\"],\"select\":[\"FfiLink\"]}", out, sizeof out, NULL, 0);
        first_hit = strstr(out, needle);
        CHECK(first_hit != NULL && strstr(first_hit + 1, needle) == NULL,
              "copy_entities: the copy of a links to the copy of b, and nothing else does");

        // A link to something that was not copied is dead, not aimed at whatever sits at that handle here.
        MidEcsWorld *dw2 = mid_ecs_test_clone_fixture_world_new();
        CHECK(mid_ecs_world_copy_entities(dw2, cw, &a, 1, 0, 0, copies, NULL, NULL, 0) == MID_ECS_OK,
              "copy_entities: one entity goes alone");
        snprintf(needle, sizeof needle, "\"entity\":%llu,\"components\":{\"FfiLink\":0}", (unsigned long long)copies[0]);
        n = mid_ecs_world_query_json(dw2, "{\"with\":[\"FfiLink\"],\"select\":[\"FfiLink\"]}", out, sizeof out, NULL, 0);
        CHECK(strstr(out, needle) != NULL && !mid_ecs_world_is_alive(dw2, 0),
              "copy_entities: a handle to an entity that was not copied becomes a handle that is not alive");

        // Subtree and parent between worlds.
        uint64_t home = mid_ecs_world_spawn(dw2);
        CHECK(mid_ecs_world_copy_entities(dw2, cw, &a, 1, MID_ECS_CLONE_SUBTREE, home, copies, NULL, NULL, 0) == MID_ECS_OK
                  && mid_ecs_world_children(dw2, home, kids, 4) == 1 && kids[0] == copies[0]
                  && mid_ecs_world_children(dw2, copies[0], kids, 4) == 2,
              "copy_entities: the subtree (a's two children by now) goes under a parent of the destination");

        // Refusals.
        size_t dw_before = mid_ecs_world_entity_count(dw);
        CHECK(mid_ecs_world_copy_entities(cw, cw, pair, 2, 0, 0, NULL, NULL, err, sizeof err) == MID_ECS_INVALID_ARGUMENT && err[0] != '\0'
                  && mid_ecs_world_copy_entities(NULL, cw, pair, 2, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_copy_entities(dw, NULL, pair, 2, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_copy_entities(dw, cw, NULL, 2, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NULL_POINTER
                  && mid_ecs_world_copy_entities(dw, cw, NULL, 0, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_OK
                  && mid_ecs_world_copy_entities(dw, cw, pair, 2, 4u, 0, NULL, NULL, NULL, 0) == MID_ECS_INVALID_ARGUMENT,
              "copy_entities: the same world twice, NULLs and unknown flag bits are refused; no list needs no pointer");
        uint64_t dead_one = 0;
        CHECK(mid_ecs_world_copy_entities(dw, cw, &dead_one, 1, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_copy_entities(dw, cw, pair, 2, 0, 0xdeadbeefULL, NULL, NULL, NULL, 0) == MID_ECS_NOT_ALIVE
                  && mid_ecs_world_copy_entities(bare, cw, pair, 2, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_copy_entities(dw, bare, &bare_e, 1, 0, 0, NULL, NULL, NULL, 0) == MID_ECS_NOT_FOUND
                  && mid_ecs_world_entity_count(dw) == dw_before,
              "copy_entities: a dead source or parent and a world with no registry are refused, and nothing changed");

        mid_ecs_world_free(dw2);
        mid_ecs_world_free(dw);
        mid_ecs_world_free(bare);
        mid_ecs_world_free(cw);
    }
#endif

    printf("\n=== %d check(s) failed ===\n", failures);
    return failures == 0 ? 0 : 1;
}
