// A real C program driving the remote protocol through the C API. The world is
// mid_ecs_test_reflect_fixture_world_new: "FfiHealthStatic" (Archetype Core)
// and "FfiHealth" (Sparse Shell) registered, five entities.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mid_remote.h"

static int failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { printf("FAIL: %s (line %d)\n", msg, __LINE__); failures++; } \
    else { printf("ok:   %s\n", msg); } \
} while (0)

static char reply[8192];

// Sends `request` and returns the reply's text ("" when there is none).
static const char *ask(MidRemoteSession *session, MidEcsWorld *world, const char *request) {
    int32_t length = mid_remote_session_handle(session, world, request);
    reply[0] = '\0';
    if (length < 0 || (size_t)length >= sizeof reply) {
        printf("handle returned %d\n", length);
        failures++;
        return reply;
    }
    if (mid_remote_session_reply(session, reply, sizeof reply) != length) {
        printf("reply length differs\n");
        failures++;
    }
    return reply;
}

// The number after the first "entity": in `json`.
static uint64_t entity_in(const char *json) {
    const char *p = strstr(json, "\"entity\":");
    return p == NULL ? 0 : strtoull(p + strlen("\"entity\":"), NULL, 10);
}

int main(void) {
    printf("=== mid-remote FFI: real C program against libmid_remote ===\n\n");

    MidEcsWorld *world = mid_ecs_test_reflect_fixture_world_new();
    MidRemoteSession *session = mid_remote_session_new();
    CHECK(world != NULL && session != NULL, "the fixture world and a session are created");

    CHECK(strstr(ask(session, world, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"rpc.discover\"}"),
                 "\"world.spawn_entity\"") != NULL,
          "rpc.discover lists the methods");

    CHECK(strstr(ask(session, world, "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"world.query+watch\","
                                     "\"params\":{\"with\":[\"FfiHealthStatic\"],\"select\":[\"FfiHealthStatic\"]}}"),
                 "\"watch\":1,\"total\":3") != NULL,
          "query+watch starts with three rows");
    CHECK(mid_remote_session_poll(session, world) == 0, "nothing changed yet");

    size_t before = mid_ecs_world_entity_count(world);
    int32_t length = mid_remote_session_handle(
        session, world,
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"world.spawn_entity\","
        "\"params\":{\"components\":{\"FfiHealthStatic\":{\"hp\":7},\"FfiHealth\":{\"hp\":8}}}}");
    CHECK(length > 0, "spawn answers");
    char small[4];
    memset(small, '#', sizeof small);
    CHECK(mid_remote_session_reply(session, small, sizeof small) == MID_ECS_BUFFER_TOO_SMALL && small[0] == '#',
          "a buffer that is too small gets nothing");
    CHECK(mid_remote_session_reply(session, reply, (size_t)length) == MID_ECS_BUFFER_TOO_SMALL,
          "room for the text but not its NUL is too small");
    CHECK(mid_remote_session_reply(session, reply, (size_t)length + 1) == length && strlen(reply) == (size_t)length,
          "an exact buffer gets the reply and its NUL");
    CHECK(mid_ecs_world_entity_count(world) == before + 1, "reading the reply did not spawn again");
    uint64_t spawned = entity_in(reply);
    CHECK(mid_ecs_world_is_alive(world, spawned), "the entity in the reply is a live id for mid_ecs");

    int32_t events = mid_remote_session_poll(session, world);
    CHECK(events > 0 && mid_remote_session_reply(session, reply, sizeof reply) == events,
          "the spawn is an event");
    CHECK(strstr(reply, "\"method\":\"world.watch.event\"") != NULL && strstr(reply, "\"hp\":7") != NULL
              && reply[events - 1] == '\n',
          "the event names the new row and ends its line");

    char request[256];
    snprintf(request, sizeof request,
             "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"world.mutate_components\","
             "\"params\":{\"entity\":%llu,\"component\":\"FfiHealth\",\"path\":\"hp\",\"value\":99}}",
             (unsigned long long)spawned);
    CHECK(strstr(ask(session, world, request), "\"result\":null") != NULL, "mutate a Sparse Shell component");
    snprintf(request, sizeof request,
             "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"world.get_components\",\"params\":{\"entity\":%llu}}",
             (unsigned long long)spawned);
    CHECK(strstr(ask(session, world, request), "\"FfiHealth\":{\"hp\":99}") != NULL, "and read it back");

    CHECK(strcmp(ask(session, world, "{\"jsonrpc\":\"2.0\",\"method\":\"world.spawn_entity\"}"), "") == 0,
          "a notification has no reply");
    CHECK(mid_ecs_world_entity_count(world) == before + 2, "and it ran");

    CHECK(strstr(ask(session, world, "\xff"), "-32700") != NULL, "bytes that are not UTF-8 are a parse error");
    CHECK(strstr(ask(session, world, "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"world.pause\"}"), "-32601") != NULL
              || strstr(reply, "-32009") != NULL,
          "pause needs an app");

    // A world made from C has no registry.
    MidEcsWorld *bare = mid_ecs_world_new();
    CHECK(strstr(ask(session, bare, "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"world.query\"}"), "-32007") != NULL,
          "a world with no registry says so");
    mid_ecs_world_free(bare);

    CHECK(mid_remote_session_handle(NULL, world, "{}") == MID_ECS_NULL_POINTER, "null session");
    CHECK(mid_remote_session_handle(session, NULL, "{}") == MID_ECS_NULL_POINTER, "null world");
    CHECK(mid_remote_session_handle(session, world, NULL) == MID_ECS_NULL_POINTER, "null request");
    CHECK(mid_remote_session_poll(NULL, world) == MID_ECS_NULL_POINTER, "null session in poll");
    CHECK(mid_remote_session_reply(session, NULL, 8) == MID_ECS_NULL_POINTER, "null buffer");

    mid_remote_session_free(NULL);
    mid_remote_session_free(session);
    mid_ecs_world_free(world);

    printf("\n=== %d check(s) failed ===\n", failures);
    return failures == 0 ? 0 : 1;
}
