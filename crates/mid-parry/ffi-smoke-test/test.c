// crates/mid-parry/ffi-smoke-test/test.c
// Added by Mid Engine (Apache-2.0): C11 smoke test for mid-parry FFI Step 2.
#include "mid_parry.h"

#include <math.h>
#include <stdio.h>

static int failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            printf("ok:   %s\n", msg);                                         \
        } else {                                                               \
            printf("FAIL: %s (line %d)\n", msg, __LINE__);                     \
            failures++;                                                        \
        }                                                                      \
    } while (0)

#define NEAR(a, b, eps) (fabsf((a) - (b)) <= (eps))

static MidVec3 vec3(float x, float y, float z) {
    MidVec3 v = {x, y, z, 0.0f};
    return v;
}

static MidParryPose3 pose_t(float x, float y, float z) {
    MidParryPose3 p;
    p.translation = vec3(x, y, z);
    p.rotation.x = 0.0f;
    p.rotation.y = 0.0f;
    p.rotation.z = 0.0f;
    p.rotation.w = 1.0f;
    return p;
}

int main(void) {
    // Compile-time ABI size sanity checks (matching Rust #[repr(C)] types)
    _Static_assert(sizeof(MidVec3) == 16, "MidVec3 size");
    _Static_assert(sizeof(MidQuat) == 16, "MidQuat size");
    _Static_assert(sizeof(MidParryPose3) == 32, "MidParryPose3 size");
    _Static_assert(sizeof(MidParryAabb3) == 32, "MidParryAabb3 size");
    _Static_assert(sizeof(MidParryRayHit) == 20, "MidParryRayHit size");
    _Static_assert(sizeof(MidParryContact) == 68, "MidParryContact size");
    _Static_assert(sizeof(MidParryPointProjection) == 20, "MidParryPointProjection size");
    _Static_assert(sizeof(MidParryShapeCastHit) == 72, "MidParryShapeCastHit size");

    MidParryPose3 origin = pose_t(0.0f, 0.0f, 0.0f);
    MidParryBall ball = {1.0f};
    MidParryCuboid box = {vec3(1.0f, 2.0f, 3.0f)};
    MidParryCapsule cap = {1.5f, 0.5f};
    MidParryCylinder cyl = {2.0f, 0.5f};
    MidParryCone cone = {1.0f, 0.75f};

    MidParryAabb3 aabb_b, aabb_c, aabb_cap, aabb_cyl, aabb_cone;
    CHECK(mid_parry_ball_aabb(&origin, &ball, &aabb_b) == MID_PARRY_OK, "ball_aabb status");
    CHECK(NEAR(aabb_b.mins.x, -1.0f, 1e-5f) && NEAR(aabb_b.maxs.y, 1.0f, 1e-5f), "ball_aabb bounds");

    CHECK(mid_parry_cuboid_aabb(&origin, &box, &aabb_c) == MID_PARRY_OK, "cuboid_aabb status");
    CHECK(NEAR(aabb_c.maxs.z, 3.0f, 1e-5f) && NEAR(aabb_c.mins.y, -2.0f, 1e-5f), "cuboid_aabb bounds");

    CHECK(mid_parry_capsule_aabb(&origin, &cap, &aabb_cap) == MID_PARRY_OK, "capsule_aabb status");
    CHECK(NEAR(aabb_cap.maxs.y, 2.0f, 1e-5f) && NEAR(aabb_cap.maxs.x, 0.5f, 1e-5f), "capsule_aabb bounds");

    CHECK(mid_parry_cylinder_aabb(&origin, &cyl, &aabb_cyl) == MID_PARRY_OK, "cylinder_aabb status");
    CHECK(NEAR(aabb_cyl.maxs.y, 2.0f, 1e-5f) && NEAR(aabb_cyl.maxs.x, 0.5f, 1e-5f), "cylinder_aabb bounds");

    CHECK(mid_parry_cone_aabb(&origin, &cone, &aabb_cone) == MID_PARRY_OK, "cone_aabb status");
    CHECK(NEAR(aabb_cone.maxs.y, 1.0f, 1e-5f) && NEAR(aabb_cone.maxs.x, 0.75f, 1e-5f), "cone_aabb bounds");

    int32_t hit = -1;
    CHECK(mid_parry_aabb_intersects(&aabb_b, &aabb_c, &hit) == MID_PARRY_OK && hit == 1, "aabb_intersects true");

    MidParryAabb3 far_aabb = {vec3(10.0f, 10.0f, 10.0f), vec3(11.0f, 11.0f, 11.0f)};
    CHECK(mid_parry_aabb_intersects(&aabb_b, &far_aabb, &hit) == MID_PARRY_OK && hit == 0, "aabb_intersects false");

    // Ray casts
    MidParryRay3 ray = {vec3(-5.0f, 0.0f, 0.0f), vec3(1.0f, 0.0f, 0.0f)};
    MidParryRayHit rh;
    CHECK(mid_parry_ray_cast_aabb(&aabb_b, &ray, 100.0f, 1, &hit, &rh) == MID_PARRY_OK && hit == 1 && NEAR(rh.time_of_impact, 4.0f, 1e-4f), "ray_cast_aabb");
    CHECK(mid_parry_ray_cast_ball(&origin, &ball, &ray, 100.0f, 1, &hit, &rh) == MID_PARRY_OK && hit == 1 && NEAR(rh.time_of_impact, 4.0f, 1e-4f), "ray_cast_ball");
    CHECK(mid_parry_ray_cast_cuboid(&origin, &box, &ray, 100.0f, 1, &hit, &rh) == MID_PARRY_OK && hit == 1 && NEAR(rh.time_of_impact, 4.0f, 1e-4f), "ray_cast_cuboid");
    CHECK(mid_parry_ray_cast_capsule(&origin, &cap, &ray, 100.0f, 1, &hit, &rh) == MID_PARRY_OK && hit == 1 && NEAR(rh.time_of_impact, 4.5f, 1e-4f), "ray_cast_capsule");

    MidParryRay3 miss_ray = {vec3(-5.0f, 20.0f, 0.0f), vec3(1.0f, 0.0f, 0.0f)};
    CHECK(mid_parry_ray_cast_ball(&origin, &ball, &miss_ray, 100.0f, 1, &hit, &rh) == MID_PARRY_OK && hit == 0, "ray_cast_ball miss");

    // Intersection queries (Step 2)
    MidParryPose3 p_right = pose_t(5.0f, 0.0f, 0.0f);
    MidParryPose3 p_overlap = pose_t(1.5f, 0.0f, 0.0f);
    MidParryPose3 p_cap_overlap = pose_t(1.25f, 0.0f, 0.0f);
    CHECK(mid_parry_intersects_ball_ball(&origin, &ball, &p_overlap, &ball, &hit) == MID_PARRY_OK && hit == 1, "intersects_ball_ball true");
    CHECK(mid_parry_intersects_ball_ball(&origin, &ball, &p_right, &ball, &hit) == MID_PARRY_OK && hit == 0, "intersects_ball_ball false");
    CHECK(mid_parry_intersects_ball_cuboid(&p_overlap, &ball, &origin, &box, &hit) == MID_PARRY_OK && hit == 1, "intersects_ball_cuboid true");
    CHECK(mid_parry_intersects_ball_cuboid(&p_right, &ball, &origin, &box, &hit) == MID_PARRY_OK && hit == 0, "intersects_ball_cuboid false");
    CHECK(mid_parry_intersects_cuboid_cuboid(&origin, &box, &p_overlap, &box, &hit) == MID_PARRY_OK && hit == 1, "intersects_cuboid_cuboid true");
    CHECK(mid_parry_intersects_cuboid_cuboid(&origin, &box, &p_right, &box, &hit) == MID_PARRY_OK && hit == 0, "intersects_cuboid_cuboid false");
    CHECK(mid_parry_intersects_capsule_cuboid(&p_cap_overlap, &cap, &origin, &box, &hit) == MID_PARRY_OK && hit == 1, "intersects_capsule_cuboid true");
    CHECK(mid_parry_intersects_capsule_cuboid(&p_right, &cap, &origin, &box, &hit) == MID_PARRY_OK && hit == 0, "intersects_capsule_cuboid false");

    // Distance queries
    float dist = -1.0f;
    CHECK(mid_parry_distance_ball_ball(&origin, &ball, &p_right, &ball, &dist) == MID_PARRY_OK && NEAR(dist, 3.0f, 1e-4f), "distance_ball_ball");
    CHECK(mid_parry_distance_ball_cuboid(&p_right, &ball, &origin, &box, &dist) == MID_PARRY_OK && NEAR(dist, 3.0f, 1e-4f), "distance_ball_cuboid");
    // GJK terminates when gap <= sqrt(10 * FLT_EPSILON) * dist (~3.8e-3 at dist = 3.5).
    CHECK(mid_parry_distance_capsule_cuboid(&p_right, &cap, &origin, &box, &dist) == MID_PARRY_OK && NEAR(dist, 3.5f, 5e-3f), "distance_capsule_cuboid");
    CHECK(mid_parry_distance_cuboid_cuboid(&origin, &box, &p_right, &box, &dist) == MID_PARRY_OK && NEAR(dist, 3.0f, 1e-4f), "distance_cuboid_cuboid");

    // Contact queries
    MidParryContact ct;
    CHECK(mid_parry_contact_ball_ball(&origin, &ball, &p_overlap, &ball, 0.0f, &hit, &ct) == MID_PARRY_OK && hit == 1 && NEAR(ct.dist, -0.5f, 1e-4f), "contact_ball_ball");
    CHECK(mid_parry_contact_ball_cuboid(&p_overlap, &ball, &origin, &box, 0.0f, &hit, &ct) == MID_PARRY_OK && hit == 1 && ct.dist < 0.0f, "contact_ball_cuboid");
    CHECK(mid_parry_contact_cuboid_cuboid(&origin, &box, &p_overlap, &box, 0.0f, &hit, &ct) == MID_PARRY_OK && hit == 1 && ct.dist < 0.0f, "contact_cuboid_cuboid");
    CHECK(mid_parry_contact_capsule_cuboid(&p_cap_overlap, &cap, &origin, &box, 0.0f, &hit, &ct) == MID_PARRY_OK && hit == 1 && NEAR(ct.dist, -0.25f, 1e-4f), "contact_capsule_cuboid");

    // Point projections (Step 2)
    MidVec3 pt_out = vec3(3.0f, 0.0f, 0.0f);
    MidVec3 pt_in = vec3(0.2f, 0.0f, 0.0f);
    MidVec3 pt_below = vec3(0.0f, -3.0f, 0.0f);
    MidParryPointProjection proj;
    CHECK(mid_parry_project_point_ball(&origin, &ball, &pt_out, 1, &proj) == MID_PARRY_OK && proj.is_inside == 0 && NEAR(proj.point.x, 1.0f, 1e-4f), "project_point_ball out");
    CHECK(mid_parry_project_point_ball(&origin, &ball, &pt_in, 1, &proj) == MID_PARRY_OK && proj.is_inside == 1, "project_point_ball in");
    CHECK(mid_parry_project_point_cuboid(&origin, &box, &pt_out, 1, &proj) == MID_PARRY_OK && proj.is_inside == 0 && NEAR(proj.point.x, 1.0f, 1e-4f), "project_point_cuboid");
    CHECK(mid_parry_project_point_capsule(&origin, &cap, &pt_out, 1, &proj) == MID_PARRY_OK && proj.is_inside == 0 && NEAR(proj.point.x, 0.5f, 1e-4f), "project_point_capsule");
    CHECK(mid_parry_project_point_cylinder(&origin, &cyl, &pt_out, 1, &proj) == MID_PARRY_OK && proj.is_inside == 0 && NEAR(proj.point.x, 0.5f, 1e-4f), "project_point_cylinder");
    CHECK(mid_parry_project_point_cone(&origin, &cone, &pt_below, 1, &proj) == MID_PARRY_OK && proj.is_inside == 0 && NEAR(proj.point.y, -1.0f, 1e-4f), "project_point_cone");

    // Linear shape casts / TOI (Step 2)
    MidParryPose3 p_ten = pose_t(10.0f, 0.0f, 0.0f);
    MidVec3 vel_zero = vec3(0.0f, 0.0f, 0.0f);
    MidVec3 vel_x1 = vec3(1.0f, 0.0f, 0.0f);
    MidVec3 vel_x2 = vec3(2.0f, 0.0f, 0.0f);
    MidVec3 vel_y1 = vec3(0.0f, 1.0f, 0.0f);
    MidParryShapeCastHit sh;
    CHECK(mid_parry_cast_ball_ball(&origin, &vel_x2, &ball, &p_ten, &vel_zero, &ball, 10.0f, 1, &hit, &sh) == MID_PARRY_OK && hit == 1 && NEAR(sh.time_of_impact, 4.0f, 1e-4f) && sh.status == MID_PARRY_CAST_CONVERGED, "cast_ball_ball hit");
    CHECK(mid_parry_cast_ball_ball(&origin, &vel_y1, &ball, &p_ten, &vel_zero, &ball, 10.0f, 1, &hit, &sh) == MID_PARRY_OK && hit == 0, "cast_ball_ball miss");
    CHECK(mid_parry_cast_ball_cuboid(&origin, &vel_x1, &ball, &p_right, &vel_zero, &box, 10.0f, 1, &hit, &sh) == MID_PARRY_OK && hit == 1 && NEAR(sh.time_of_impact, 3.0f, 1e-3f), "cast_ball_cuboid");
    CHECK(mid_parry_cast_cuboid_cuboid(&origin, &vel_x1, &box, &p_right, &vel_zero, &box, 10.0f, 1, &hit, &sh) == MID_PARRY_OK && hit == 1 && NEAR(sh.time_of_impact, 3.0f, 1e-3f), "cast_cuboid_cuboid");
    CHECK(mid_parry_cast_capsule_cuboid(&origin, &vel_x1, &cap, &p_right, &vel_zero, &box, 10.0f, 1, &hit, &sh) == MID_PARRY_OK && hit == 1 && NEAR(sh.time_of_impact, 3.5f, 1e-3f), "cast_capsule_cuboid");

    // Null-pointer and invalid-argument handling
    CHECK(mid_parry_ball_aabb(NULL, &ball, &aabb_b) == MID_PARRY_NULL_POINTER, "null pose rejected");
    MidParryBall bad_ball = {-1.0f};
    CHECK(mid_parry_ball_aabb(&origin, &bad_ball, &aabb_b) == MID_PARRY_INVALID_ARGUMENT, "negative radius rejected");
    MidParryRay3 zero_ray = {vec3(0.0f, 0.0f, 0.0f), vec3(0.0f, 0.0f, 0.0f)};
    CHECK(mid_parry_ray_cast_ball(&origin, &ball, &zero_ray, 10.0f, 1, &hit, &rh) == MID_PARRY_INVALID_ARGUMENT, "zero ray dir rejected");
    CHECK(mid_parry_project_point_ball(&origin, &ball, NULL, 1, &proj) == MID_PARRY_NULL_POINTER, "null point rejected");
    CHECK(mid_parry_cast_ball_ball(&origin, &vel_x1, &ball, &p_ten, &vel_zero, &ball, -1.0f, 1, &hit, &sh) == MID_PARRY_INVALID_ARGUMENT, "negative max_toi rejected");

    printf("=== %d check(s) failed ===\n", failures);
    return failures == 0 ? 0 : 1;
}
