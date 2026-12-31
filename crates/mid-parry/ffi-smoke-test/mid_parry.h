// crates/mid-parry/ffi-smoke-test/mid_parry.h
// Added by Mid Engine (Apache-2.0): hand-written C11 header matching crates/mid-parry/src/ffi/ (FFI Step 2).
//
// Verified against src/ffi/{mod,shapes,ray,queries,point,sweep}.rs by tests/ffi_header.rs
// and compiled/executed against libmid_parry.{so,a} by test.c.
//
// Conventions
//   * All functions return int32_t: MID_PARRY_OK (0) or a negative MID_PARRY_* code.
//   * Boolean query results (overlap / hit / is_inside) are written as int32_t (1 or 0).
//   * Non-finite inputs, negative radii/half-extents, inverted AABBs, zero-length
//     quaternions, and zero-length ray directions return MID_PARRY_INVALID_ARGUMENT.
//   * Null pointers return MID_PARRY_NULL_POINTER.

#ifndef MID_PARRY_H
#define MID_PARRY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// --- Status codes (matching MidParryStatus; -1 and -3 match mid_ecs.h / mid_net.h / mid_geom.h) ---
#define MID_PARRY_OK                0
#define MID_PARRY_NULL_POINTER     -1
#define MID_PARRY_INVALID_ARGUMENT -2
#define MID_PARRY_INTERNAL_PANIC   -3
#define MID_PARRY_UNSUPPORTED      -4

// --- Shape-cast termination status codes (matching MidParryCastStatus) ---
#define MID_PARRY_CAST_OUT_OF_ITERATIONS              0
#define MID_PARRY_CAST_CONVERGED                      1
#define MID_PARRY_CAST_FAILED                         2
#define MID_PARRY_CAST_PENETRATING_OR_WITHIN_TARGET   3

// --- Shared math types (guarded so mid_geom.h and mid_parry.h can be included together) ---
#ifndef MID_MATH_C_TYPES
#define MID_MATH_C_TYPES

typedef struct MidVec2 { float x, y; } MidVec2;
// 16 bytes: the last float is padding, always 0.
typedef struct MidVec3 { float x, y, z, _pad; } MidVec3;
typedef struct MidQuat { float x, y, z, w; } MidQuat;

#if defined(_MSC_VER)
#define MID_ALIGN16 __declspec(align(16))
#else
#define MID_ALIGN16 __attribute__((aligned(16)))
#endif
typedef struct MID_ALIGN16 MidMat4 { float cols[4][4]; } MidMat4;

#endif // MID_MATH_C_TYPES

// --- Core FFI structs (matching crates/mid-parry/src/ffi/) ---
typedef struct MidParryPose3 {
    MidVec3 translation;
    MidQuat rotation;
} MidParryPose3;

typedef struct MidParryAabb3 {
    MidVec3 mins;
    MidVec3 maxs;
} MidParryAabb3;

typedef struct MidParryBall {
    float radius;
} MidParryBall;

typedef struct MidParryCapsule {
    float half_height;
    float radius;
} MidParryCapsule;

typedef struct MidParryCuboid {
    MidVec3 half_extents;
} MidParryCuboid;

typedef struct MidParryCylinder {
    float half_height;
    float radius;
} MidParryCylinder;

typedef struct MidParryCone {
    float half_height;
    float radius;
} MidParryCone;

typedef struct MidParryRay3 {
    MidVec3 origin;
    MidVec3 dir;
} MidParryRay3;

typedef struct MidParryRayHit {
    float time_of_impact;
    MidVec3 normal;
} MidParryRayHit;

typedef struct MidParryContact {
    MidVec3 point1;
    MidVec3 point2;
    MidVec3 normal1;
    MidVec3 normal2;
    float dist;
} MidParryContact;

typedef struct MidParryPointProjection {
    MidVec3 point;
    int32_t is_inside;
} MidParryPointProjection;

// Witness points and normals follow mid_parry::query::cast_shapes conventions:
// witness1/normal1 in shape 1's local frame, witness2/normal2 in shape 2's local frame.
typedef struct MidParryShapeCastHit {
    float time_of_impact;
    MidVec3 witness1;
    MidVec3 witness2;
    MidVec3 normal1;
    MidVec3 normal2;
    int32_t status;
} MidParryShapeCastHit;

// --- Shapes & AABBs (src/ffi/shapes.rs) ---
int32_t mid_parry_aabb_intersects(
    const MidParryAabb3 *a,
    const MidParryAabb3 *b,
    int32_t *out_intersects);

int32_t mid_parry_ball_aabb(
    const MidParryPose3 *pose,
    const MidParryBall *ball,
    MidParryAabb3 *out_aabb);

int32_t mid_parry_cuboid_aabb(
    const MidParryPose3 *pose,
    const MidParryCuboid *cuboid,
    MidParryAabb3 *out_aabb);

int32_t mid_parry_capsule_aabb(
    const MidParryPose3 *pose,
    const MidParryCapsule *capsule,
    MidParryAabb3 *out_aabb);

int32_t mid_parry_cylinder_aabb(
    const MidParryPose3 *pose,
    const MidParryCylinder *cylinder,
    MidParryAabb3 *out_aabb);

int32_t mid_parry_cone_aabb(
    const MidParryPose3 *pose,
    const MidParryCone *cone,
    MidParryAabb3 *out_aabb);

// --- Ray casts (src/ffi/ray.rs) ---
int32_t mid_parry_ray_cast_aabb(
    const MidParryAabb3 *aabb,
    const MidParryRay3 *ray,
    float max_toi,
    int32_t solid,
    int32_t *out_hit,
    MidParryRayHit *out_result);

int32_t mid_parry_ray_cast_ball(
    const MidParryPose3 *pose,
    const MidParryBall *ball,
    const MidParryRay3 *ray,
    float max_toi,
    int32_t solid,
    int32_t *out_hit,
    MidParryRayHit *out_result);

int32_t mid_parry_ray_cast_cuboid(
    const MidParryPose3 *pose,
    const MidParryCuboid *cuboid,
    const MidParryRay3 *ray,
    float max_toi,
    int32_t solid,
    int32_t *out_hit,
    MidParryRayHit *out_result);

int32_t mid_parry_ray_cast_capsule(
    const MidParryPose3 *pose,
    const MidParryCapsule *capsule,
    const MidParryRay3 *ray,
    float max_toi,
    int32_t solid,
    int32_t *out_hit,
    MidParryRayHit *out_result);

// --- Intersection, distance & contact queries (src/ffi/queries.rs) ---
int32_t mid_parry_intersects_ball_ball(
    const MidParryPose3 *pos1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidParryBall *b2,
    int32_t *out_intersects);

int32_t mid_parry_intersects_ball_cuboid(
    const MidParryPose3 *pos1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    int32_t *out_intersects);

int32_t mid_parry_intersects_cuboid_cuboid(
    const MidParryPose3 *pos1,
    const MidParryCuboid *c1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    int32_t *out_intersects);

int32_t mid_parry_intersects_capsule_cuboid(
    const MidParryPose3 *pos1,
    const MidParryCapsule *cap1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    int32_t *out_intersects);

int32_t mid_parry_distance_ball_ball(
    const MidParryPose3 *pos1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidParryBall *b2,
    float *out_distance);

int32_t mid_parry_distance_ball_cuboid(
    const MidParryPose3 *pos1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    float *out_distance);

int32_t mid_parry_distance_capsule_cuboid(
    const MidParryPose3 *pos1,
    const MidParryCapsule *cap1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    float *out_distance);

int32_t mid_parry_distance_cuboid_cuboid(
    const MidParryPose3 *pos1,
    const MidParryCuboid *c1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    float *out_distance);

int32_t mid_parry_contact_ball_ball(
    const MidParryPose3 *pos1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidParryBall *b2,
    float prediction,
    int32_t *out_hit,
    MidParryContact *out_contact);

int32_t mid_parry_contact_ball_cuboid(
    const MidParryPose3 *pos1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    float prediction,
    int32_t *out_hit,
    MidParryContact *out_contact);

int32_t mid_parry_contact_cuboid_cuboid(
    const MidParryPose3 *pos1,
    const MidParryCuboid *c1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    float prediction,
    int32_t *out_hit,
    MidParryContact *out_contact);

int32_t mid_parry_contact_capsule_cuboid(
    const MidParryPose3 *pos1,
    const MidParryCapsule *cap1,
    const MidParryPose3 *pos2,
    const MidParryCuboid *c2,
    float prediction,
    int32_t *out_hit,
    MidParryContact *out_contact);

// --- Point projections (src/ffi/point.rs) ---
int32_t mid_parry_project_point_ball(
    const MidParryPose3 *pose,
    const MidParryBall *ball,
    const MidVec3 *point,
    int32_t solid,
    MidParryPointProjection *out_projection);

int32_t mid_parry_project_point_cuboid(
    const MidParryPose3 *pose,
    const MidParryCuboid *cuboid,
    const MidVec3 *point,
    int32_t solid,
    MidParryPointProjection *out_projection);

int32_t mid_parry_project_point_capsule(
    const MidParryPose3 *pose,
    const MidParryCapsule *capsule,
    const MidVec3 *point,
    int32_t solid,
    MidParryPointProjection *out_projection);

int32_t mid_parry_project_point_cylinder(
    const MidParryPose3 *pose,
    const MidParryCylinder *cylinder,
    const MidVec3 *point,
    int32_t solid,
    MidParryPointProjection *out_projection);

int32_t mid_parry_project_point_cone(
    const MidParryPose3 *pose,
    const MidParryCone *cone,
    const MidVec3 *point,
    int32_t solid,
    MidParryPointProjection *out_projection);

// --- Linear shape casts / TOI (src/ffi/sweep.rs) ---
int32_t mid_parry_cast_ball_ball(
    const MidParryPose3 *pos1,
    const MidVec3 *vel1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidVec3 *vel2,
    const MidParryBall *b2,
    float max_toi,
    int32_t stop_at_penetration,
    int32_t *out_hit,
    MidParryShapeCastHit *out_result);

int32_t mid_parry_cast_ball_cuboid(
    const MidParryPose3 *pos1,
    const MidVec3 *vel1,
    const MidParryBall *b1,
    const MidParryPose3 *pos2,
    const MidVec3 *vel2,
    const MidParryCuboid *c2,
    float max_toi,
    int32_t stop_at_penetration,
    int32_t *out_hit,
    MidParryShapeCastHit *out_result);

int32_t mid_parry_cast_cuboid_cuboid(
    const MidParryPose3 *pos1,
    const MidVec3 *vel1,
    const MidParryCuboid *c1,
    const MidParryPose3 *pos2,
    const MidVec3 *vel2,
    const MidParryCuboid *c2,
    float max_toi,
    int32_t stop_at_penetration,
    int32_t *out_hit,
    MidParryShapeCastHit *out_result);

int32_t mid_parry_cast_capsule_cuboid(
    const MidParryPose3 *pos1,
    const MidVec3 *vel1,
    const MidParryCapsule *cap1,
    const MidParryPose3 *pos2,
    const MidVec3 *vel2,
    const MidParryCuboid *c2,
    float max_toi,
    int32_t stop_at_penetration,
    int32_t *out_hit,
    MidParryShapeCastHit *out_result);

#ifdef __cplusplus
}
#endif

#endif // MID_PARRY_H
