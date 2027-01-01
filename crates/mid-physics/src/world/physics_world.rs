// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "world/physics_world.rs"
// ============================================================================
// crates/mid-physics/src/world/physics_world.rs
//! Deterministic fixed-timestep [`PhysicsWorld`] wiring `mid-geom`'s
//! [`DynamicBvh`], narrowphase manifold generation, real solver substeps,
//! union-find sleep islands, generational [`BodyHandle`] tombstones,
//! `mid-parry` spatial queries, and any [`ContactSolver`] (`TgsSoftSolver` or
//! `PgsSolver`).
//!
//! Designed for zero steady-state allocations: BVH traversal stack, broadphase
//! candidate pairs, contact manifolds, substep position snapshots, and island
//! union-find buffers are reused across ticks.

use mid_geom::{DynamicBvh, AABB};
use mid_math::{Quat, Vec3};
use mid_parry::query::{
    PointProjection, RayIntersection, ShapeCastHit, ShapeCastOptions, ShapeCastStatus,
};

use crate::body::{
    RigidBody, SLEEP_ANGULAR_SPEED_SQ, SLEEP_LINEAR_SPEED_SQ, SLEEP_TIME_THRESHOLD,
};
use crate::collision::{
    ccd_min_extent, generate_manifold, parry_cast_shapes, parry_project_point, parry_ray_cast,
    swept_aabb, CcdHit, Collider, ContactManifold, CCD_SKIN_FRACTION,
};
use crate::joints::{solve_joints, Joint, JointHandle};
use crate::solver::{ContactSolver, SolverConfig};

const NULL_PROXY: u32 = u32::MAX;

/// Generational handle identifying a body slot in [`PhysicsWorld`].
///
/// Survives removal of *other* bodies because removed slots become tombstones
/// reused via a free-list (never swap-removed). Stale handles whose slot was
/// removed or reused are rejected by matching `generation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BodyHandle {
    pub index: u32,
    pub generation: u32,
}

/// Per-tick diagnostics exposed to `mid-editor` Play mode and CI benchmarks.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PhysicsStats {
    pub body_count: u32,
    pub active_bodies: u32,
    pub sleeping_bodies: u32,
    pub candidate_pairs: u32,
    pub manifold_count: u32,
    pub bvh_reinsertions: u32,
}

/// Self-contained rigid-body simulation world (no ECS coupling required in M1).
#[derive(Debug, Clone)]
pub struct PhysicsWorld {
    gravity: Vec3,
    config: SolverConfig,
    bvh: DynamicBvh,
    bodies: Vec<RigidBody>,
    colliders: Vec<Collider>,
    proxies: Vec<u32>,
    active_proxies: Vec<u32>,
    alive: Vec<bool>,
    generations: Vec<u32>,
    free_list: Vec<u32>,
    joints: Vec<Joint>,
    joint_alive: Vec<bool>,
    joint_generations: Vec<u32>,
    joint_free_list: Vec<u32>,
    joint_lambda: Vec<f32>,
    joint_active_count: usize,
    no_collide_pairs: Vec<(u32, u32)>,
    bvh_stack: Vec<u32>,
    candidate_pairs: Vec<(u32, u32)>,
    manifolds: Vec<ContactManifold>,
    prev_positions: Vec<Vec3>,
    island_parent: Vec<u32>,
    island_rank: Vec<u8>,
    island_min_timer: Vec<f32>,
    ccd_start_pos: Vec<Vec3>,
    ccd_start_rot: Vec<Quat>,
    ccd_candidates: Vec<u32>,
    last_ccd_hits: u32,
    stats: PhysicsStats,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new(Vec3::new(0.0, -9.81, 0.0))
    }
}

impl PhysicsWorld {
    /// Creates an empty physics world with the given gravity vector.
    pub fn new(gravity: Vec3) -> Self {
        Self {
            gravity,
            config: SolverConfig::default(),
            bvh: DynamicBvh::new(),
            bodies: Vec::new(),
            colliders: Vec::new(),
            proxies: Vec::new(),
            active_proxies: Vec::new(),
            alive: Vec::new(),
            generations: Vec::new(),
            free_list: Vec::new(),
            joints: Vec::new(),
            joint_alive: Vec::new(),
            joint_generations: Vec::new(),
            joint_free_list: Vec::new(),
            joint_lambda: Vec::new(),
            joint_active_count: 0,
            no_collide_pairs: Vec::new(),
            bvh_stack: Vec::with_capacity(64),
            candidate_pairs: Vec::with_capacity(128),
            manifolds: Vec::with_capacity(128),
            prev_positions: Vec::new(),
            island_parent: Vec::new(),
            island_rank: Vec::new(),
            island_min_timer: Vec::new(),
            ccd_start_pos: Vec::new(),
            ccd_start_rot: Vec::new(),
            ccd_candidates: Vec::new(),
            last_ccd_hits: 0,
            stats: PhysicsStats::default(),
        }
    }

    /// Pre-allocates dense body/collider/BVH buffers for steady-state zero-alloc ticking.
    pub fn reserve(&mut self, body_capacity: usize) {
        self.bodies.reserve(body_capacity);
        self.colliders.reserve(body_capacity);
        self.proxies.reserve(body_capacity);
        self.active_proxies.reserve(body_capacity);
        self.alive.reserve(body_capacity);
        self.generations.reserve(body_capacity);
        self.free_list.reserve(body_capacity);
        self.prev_positions.reserve(body_capacity);
        self.island_parent.reserve(body_capacity);
        self.island_rank.reserve(body_capacity);
        self.island_min_timer.reserve(body_capacity);
        self.ccd_start_pos.reserve(body_capacity);
        self.ccd_start_rot.reserve(body_capacity);
        self.bvh.reserve(body_capacity);
    }

    pub fn set_gravity(&mut self, gravity: Vec3) {
        self.gravity = gravity;
    }

    pub fn gravity(&self) -> Vec3 {
        self.gravity
    }

    pub fn config(&self) -> &SolverConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut SolverConfig {
        &mut self.config
    }

    pub fn bodies(&self) -> &[RigidBody] {
        &self.bodies
    }

    pub fn bodies_mut(&mut self) -> &mut [RigidBody] {
        &mut self.bodies
    }

    pub fn colliders(&self) -> &[Collider] {
        &self.colliders
    }

    pub fn manifolds(&self) -> &[ContactManifold] {
        &self.manifolds
    }

    pub fn stats(&self) -> PhysicsStats {
        self.stats
    }

    /// Number of swept-shape CCD impacts resolved during the most recent [`Self::step`].
    #[inline]
    pub fn last_ccd_hits(&self) -> u32 {
        self.last_ccd_hits
    }

    /// Returns the number of currently alive bodies (excluding removed tombstones).
    pub fn alive_body_count(&self) -> usize {
        self.active_proxies.len()
    }

    /// Returns `true` if `handle` refers to a currently alive body of the same generation.
    #[inline]
    pub fn is_alive(&self, handle: BodyHandle) -> bool {
        let idx = handle.index as usize;
        idx < self.alive.len()
            && self.alive[idx]
            && self.generations[idx] == handle.generation
    }

    /// Returns the live [`BodyHandle`] for a raw slot index, or `None` if dead or out of range.
    #[inline]
    pub fn handle_for_index(&self, index: u32) -> Option<BodyHandle> {
        let idx = index as usize;
        if idx < self.alive.len() && self.alive[idx] {
            Some(BodyHandle {
                index,
                generation: self.generations[idx],
            })
        } else {
            None
        }
    }

    /// Borrows the [`RigidBody`] referenced by `handle`, or `None` if stale.
    #[inline]
    pub fn get_body(&self, handle: BodyHandle) -> Option<&RigidBody> {
        if self.is_alive(handle) {
            Some(&self.bodies[handle.index as usize])
        } else {
            None
        }
    }

    /// Mutably borrows the [`RigidBody`] referenced by `handle`, or `None` if stale.
    #[inline]
    pub fn get_body_mut(&mut self, handle: BodyHandle) -> Option<&mut RigidBody> {
        if self.is_alive(handle) {
            Some(&mut self.bodies[handle.index as usize])
        } else {
            None
        }
    }

    /// Borrows the [`Collider`] referenced by `handle`, or `None` if stale.
    #[inline]
    pub fn get_collider(&self, handle: BodyHandle) -> Option<&Collider> {
        if self.is_alive(handle) {
            Some(&self.colliders[handle.index as usize])
        } else {
            None
        }
    }

    pub fn clear(&mut self) {
        self.bvh.clear();
        self.bodies.clear();
        self.colliders.clear();
        self.proxies.clear();
        self.active_proxies.clear();
        self.alive.clear();
        self.generations.clear();
        self.free_list.clear();
        self.joints.clear();
        self.joint_alive.clear();
        self.joint_generations.clear();
        self.joint_free_list.clear();
        self.joint_lambda.clear();
        self.joint_active_count = 0;
        self.no_collide_pairs.clear();
        self.candidate_pairs.clear();
        self.manifolds.clear();
        self.prev_positions.clear();
        self.island_parent.clear();
        self.island_rank.clear();
        self.island_min_timer.clear();
        self.ccd_start_pos.clear();
        self.ccd_start_rot.clear();
        self.ccd_candidates.clear();
        self.last_ccd_hits = 0;
        self.stats = PhysicsStats::default();
    }

    /// Inserts a body + collider pair and returns its generational [`BodyHandle`].
    ///
    /// Reuses a tombstone slot from `free_list` if one is available so slot
    /// indices of surviving bodies never shift.
    pub fn add_body_handle(&mut self, body: RigidBody, collider: Collider) -> BodyHandle {
        let aabb = collider.world_aabb(body.position, body.rotation);
        if let Some(id) = self.free_list.pop() {
            let idx = id as usize;
            let proxy = self.bvh.insert(aabb, id);
            self.bodies[idx] = body;
            self.colliders[idx] = collider;
            self.proxies[idx] = proxy;
            self.active_proxies.push(proxy);
            self.alive[idx] = true;
            BodyHandle {
                index: id,
                generation: self.generations[idx],
            }
        } else {
            let id = self.bodies.len() as u32;
            let proxy = self.bvh.insert(aabb, id);
            self.bodies.push(body);
            self.colliders.push(collider);
            self.proxies.push(proxy);
            self.active_proxies.push(proxy);
            self.alive.push(true);
            self.generations.push(0);
            BodyHandle {
                index: id,
                generation: 0,
            }
        }
    }

    /// Inserts a body + collider pair and registers its dynamic BVH leaf.
    ///
    /// Preserves the M1 `u32` slot-index return value used by `mid-editor` and tests.
    pub fn add_body(&mut self, body: RigidBody, collider: Collider) -> u32 {
        self.add_body_handle(body, collider).index
    }

    /// Returns all joint slots (including tombstones; filter with [`Self::is_joint_alive`]).
    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// Returns the number of currently alive joints.
    pub fn alive_joint_count(&self) -> usize {
        self.joint_active_count
    }

    /// Returns `true` if `handle` refers to a currently alive joint.
    #[inline]
    pub fn is_joint_alive(&self, handle: JointHandle) -> bool {
        let idx = handle.index as usize;
        idx < self.joint_alive.len()
            && self.joint_alive[idx]
            && self.joint_generations[idx] == handle.generation
    }

    /// Borrows the [`Joint`] referenced by `handle`, or `None` if stale.
    #[inline]
    pub fn get_joint(&self, handle: JointHandle) -> Option<&Joint> {
        if self.is_joint_alive(handle) {
            Some(&self.joints[handle.index as usize])
        } else {
            None
        }
    }

    /// Mutably borrows the [`Joint`] referenced by `handle`, or `None` if stale.
    #[inline]
    pub fn get_joint_mut(&mut self, handle: JointHandle) -> Option<&mut Joint> {
        if self.is_joint_alive(handle) {
            Some(&mut self.joints[handle.index as usize])
        } else {
            None
        }
    }

    fn rebuild_no_collide_pairs(&mut self) {
        self.no_collide_pairs.clear();
        for (i, joint) in self.joints.iter().enumerate() {
            if !self.joint_alive[i] || !joint.enabled || joint.collide_connected {
                continue;
            }
            let a = joint.body_a.index;
            let b = joint.body_b.index;
            let pair = if a < b { (a, b) } else { (b, a) };
            self.no_collide_pairs.push(pair);
        }
        self.no_collide_pairs.sort_unstable();
        self.no_collide_pairs.dedup();
    }

    /// Adds a joint between two distinct alive bodies and wakes both.
    ///
    /// Returns `None` if either handle is stale or both refer to the same body.
    pub fn add_joint(&mut self, joint: Joint) -> Option<JointHandle> {
        if joint.body_a.index == joint.body_b.index
            || !self.is_alive(joint.body_a)
            || !self.is_alive(joint.body_b)
        {
            return None;
        }
        self.bodies[joint.body_a.index as usize].wake();
        self.bodies[joint.body_b.index as usize].wake();
        let handle = if let Some(id) = self.joint_free_list.pop() {
            let idx = id as usize;
            self.joints[idx] = joint;
            self.joint_alive[idx] = true;
            self.joint_lambda[idx] = 0.0;
            JointHandle {
                index: id,
                generation: self.joint_generations[idx],
            }
        } else {
            let id = self.joints.len() as u32;
            self.joints.push(joint);
            self.joint_alive.push(true);
            self.joint_generations.push(0);
            self.joint_lambda.push(0.0);
            JointHandle {
                index: id,
                generation: 0,
            }
        };
        self.joint_active_count += 1;
        self.rebuild_no_collide_pairs();
        Some(handle)
    }

    /// Removes a joint by handle, waking its connected bodies if still alive.
    pub fn remove_joint(&mut self, handle: JointHandle) -> bool {
        if !self.is_joint_alive(handle) {
            return false;
        }
        let idx = handle.index as usize;
        let ba = self.joints[idx].body_a;
        let bb = self.joints[idx].body_b;
        self.joint_alive[idx] = false;
        self.joint_generations[idx] = self.joint_generations[idx].wrapping_add(1);
        self.joint_free_list.push(handle.index);
        self.joint_lambda[idx] = 0.0;
        self.joint_active_count = self.joint_active_count.saturating_sub(1);
        if self.is_alive(ba) {
            self.bodies[ba.index as usize].wake();
        }
        if self.is_alive(bb) {
            self.bodies[bb.index as usize].wake();
        }
        self.rebuild_no_collide_pairs();
        true
    }

    /// Removes a body identified by `handle`, leaving a tombstone so surviving
    /// body indices remain stable. Automatically removes any joints attached
    /// to this body and wakes surviving partners. Returns `true` if removed.
    pub fn remove_body(&mut self, handle: BodyHandle) -> bool {
        if !self.is_alive(handle) {
            return false;
        }
        let idx = handle.index as usize;
        let proxy = self.proxies[idx];
        if proxy != NULL_PROXY {
            self.bvh.remove(proxy);
            if let Some(pos) = self.active_proxies.iter().position(|&p| p == proxy) {
                self.active_proxies.swap_remove(pos);
            }
            self.proxies[idx] = NULL_PROXY;
        }
        let mut removed_joint = false;
        for j in 0..self.joints.len() {
            if !self.joint_alive[j] {
                continue;
            }
            let ba = self.joints[j].body_a;
            let bb = self.joints[j].body_b;
            if ba == handle || bb == handle {
                self.joint_alive[j] = false;
                self.joint_generations[j] = self.joint_generations[j].wrapping_add(1);
                self.joint_free_list.push(j as u32);
                self.joint_lambda[j] = 0.0;
                self.joint_active_count = self.joint_active_count.saturating_sub(1);
                if ba != handle && self.is_alive(ba) {
                    self.bodies[ba.index as usize].wake();
                }
                if bb != handle && self.is_alive(bb) {
                    self.bodies[bb.index as usize].wake();
                }
                removed_joint = true;
            }
        }
        if removed_joint {
            self.rebuild_no_collide_pairs();
        }
        self.alive[idx] = false;
        self.bodies[idx] = RigidBody::new_static(Vec3::ZERO);
        self.generations[idx] = self.generations[idx].wrapping_add(1);
        self.free_list.push(handle.index);
        self.manifolds
            .retain(|mf| mf.body_a != handle.index && mf.body_b != handle.index);
        true
    }

    /// Appends every alive body's fattened broadphase AABB for debug rendering.
    pub fn collect_debug_aabbs(&self, out: &mut Vec<AABB>) {
        out.clear();
        for &proxy in &self.active_proxies {
            if let Some(aabb) = self.bvh.fat_aabb(proxy) {
                out.push(aabb);
            }
        }
    }

    /// Casts a world-space ray against all alive bodies via `mid-parry` and returns
    /// the closest hit `(handle, intersection)`.
    pub fn ray_cast(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_toi: f32,
        solid: bool,
    ) -> Option<(BodyHandle, RayIntersection)> {
        if !origin.is_finite() || !dir.is_finite() || dir.length_sq() <= 1e-12 {
            return None;
        }
        let mut best_toi = max_toi;
        let mut best: Option<(BodyHandle, RayIntersection)> = None;
        for i in 0..self.bodies.len() {
            if !self.alive[i] {
                continue;
            }
            let body = &self.bodies[i];
            if let Some(hit) = parry_ray_cast(
                &self.colliders[i],
                body.position,
                body.rotation,
                origin,
                dir,
                best_toi,
                solid,
            ) {
                if hit.time_of_impact < best_toi || best.is_none() {
                    best_toi = hit.time_of_impact;
                    best = Some((
                        BodyHandle {
                            index: i as u32,
                            generation: self.generations[i],
                        },
                        hit,
                    ));
                }
            }
        }
        best
    }

    /// Projects a world-space point onto every alive body via `mid-parry` and returns
    /// the closest `(handle, projection)`.
    pub fn project_point(&self, point: Vec3, solid: bool) -> Option<(BodyHandle, PointProjection)> {
        if !point.is_finite() {
            return None;
        }
        let mut best_dist_sq = f32::INFINITY;
        let mut best: Option<(BodyHandle, PointProjection)> = None;
        for i in 0..self.bodies.len() {
            if !self.alive[i] {
                continue;
            }
            let body = &self.bodies[i];
            let proj = parry_project_point(
                &self.colliders[i],
                body.position,
                body.rotation,
                point,
                solid,
            );
            let dist_sq = (proj.point - point).length_sq();
            if dist_sq < best_dist_sq || best.is_none() {
                best_dist_sq = dist_sq;
                best = Some((
                    BodyHandle {
                        index: i as u32,
                        generation: self.generations[i],
                    },
                    proj,
                ));
            }
        }
        best
    }

    /// Linearly sweeps `collider` along `vel` against all alive bodies via `mid-parry`
    /// and returns the earliest `(handle, hit)`.
    pub fn shape_cast(
        &self,
        collider: &Collider,
        pos: Vec3,
        rot: Quat,
        vel: Vec3,
        options: ShapeCastOptions,
    ) -> Option<(BodyHandle, ShapeCastHit)> {
        self.shape_cast_filtered(collider, pos, rot, vel, options, None, false)
    }

    /// Linearly sweeps `collider` along `vel` against alive bodies, optionally
    /// skipping a specific [`BodyHandle`] and/or sensor colliders.
    #[allow(clippy::too_many_arguments)]
    pub fn shape_cast_filtered(
        &self,
        collider: &Collider,
        pos: Vec3,
        rot: Quat,
        vel: Vec3,
        options: ShapeCastOptions,
        exclude: Option<BodyHandle>,
        ignore_sensors: bool,
    ) -> Option<(BodyHandle, ShapeCastHit)> {
        let swept_bounds = if options.max_time_of_impact.is_finite()
            && options.max_time_of_impact >= 0.0
            && options.max_time_of_impact <= 1.0e6
            && vel.is_finite()
        {
            let start = collider.world_aabb(pos, rot);
            let disp = vel * options.max_time_of_impact;
            let end_min = start.min + disp;
            let end_max = start.max + disp;
            let pad = options.target_distance.max(0.0);
            Some(AABB::new(
                Vec3::new(
                    start.min.x.min(end_min.x) - pad,
                    start.min.y.min(end_min.y) - pad,
                    start.min.z.min(end_min.z) - pad,
                ),
                Vec3::new(
                    start.max.x.max(end_max.x) + pad,
                    start.max.y.max(end_max.y) + pad,
                    start.max.z.max(end_max.z) + pad,
                ),
            ))
        } else {
            None
        };

        let mut best_toi = options.max_time_of_impact;
        let mut best: Option<(BodyHandle, ShapeCastHit)> = None;
        for i in 0..self.bodies.len() {
            if !self.alive[i] {
                continue;
            }
            if ignore_sensors && self.colliders[i].is_sensor {
                continue;
            }
            if let Some(ex) = exclude {
                if ex.index as usize == i && ex.generation == self.generations[i] {
                    continue;
                }
            }
            if let Some(ref region) = swept_bounds {
                if let Some(fat) = self.bvh.fat_aabb(self.proxies[i]) {
                    if !fat.intersects_aabb(region) {
                        continue;
                    }
                }
            }
            let body = &self.bodies[i];
            let local_opts = ShapeCastOptions {
                max_time_of_impact: best_toi,
                ..options
            };
            if let Some(hit) = parry_cast_shapes(
                collider,
                pos,
                rot,
                vel,
                &self.colliders[i],
                body.position,
                body.rotation,
                Vec3::ZERO,
                local_opts,
            ) {
                if hit.time_of_impact < best_toi || best.is_none() {
                    best_toi = hit.time_of_impact;
                    best = Some((
                        BodyHandle {
                            index: i as u32,
                            generation: self.generations[i],
                        },
                        hit,
                    ));
                }
            }
        }
        best
    }

    /// Queries all alive body handles whose fattened broadphase AABBs overlap `region`.
    pub fn query_aabb<F>(&self, region: &AABB, stack: &mut Vec<u32>, mut visitor: F)
    where
        F: FnMut(BodyHandle),
    {
        self.bvh.query_aabb(region, stack, |user_id| {
            if let Some(handle) = self.handle_for_index(user_id) {
                visitor(handle);
            }
        });
    }

    #[inline]
    fn find_root(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }

    #[inline]
    fn union_dynamic(&mut self, a: u32, b: u32) {
        if !self.alive[a as usize] || !self.alive[b as usize] {
            return;
        }
        if self.bodies[a as usize].is_static() || self.bodies[b as usize].is_static() {
            return;
        }
        let ra = Self::find_root(&mut self.island_parent, a);
        let rb = Self::find_root(&mut self.island_parent, b);
        if ra == rb {
            return;
        }
        let rank_a = self.island_rank[ra as usize];
        let rank_b = self.island_rank[rb as usize];
        if rank_a < rank_b {
            self.island_parent[ra as usize] = rb;
        } else if rank_a > rank_b {
            self.island_parent[rb as usize] = ra;
        } else {
            self.island_parent[rb as usize] = ra;
            self.island_rank[ra as usize] = rank_a.saturating_add(1);
        }
    }

    fn build_islands(&mut self) {
        let n = self.bodies.len();
        self.island_parent.resize(n, 0);
        self.island_rank.clear();
        self.island_rank.resize(n, 0);
        for i in 0..n {
            self.island_parent[i] = i as u32;
        }
        let mf_len = self.manifolds.len();
        for idx in 0..mf_len {
            let a = self.manifolds[idx].body_a;
            let b = self.manifolds[idx].body_b;
            self.union_dynamic(a, b);
        }
        let j_len = self.joints.len();
        for j in 0..j_len {
            if !self.joint_alive[j] || !self.joints[j].enabled {
                continue;
            }
            let a = self.joints[j].body_a.index;
            let b = self.joints[j].body_b.index;
            self.union_dynamic(a, b);
        }
    }

    /// Advances the simulation by one fixed timestep `dt` using `solver`.
    ///
    /// Deterministic order:
    /// 1. Refresh dynamic BVH leaves
    /// 2. Query canonically sorted candidate pairs `(a < b)`
    /// 3. Generate narrowphase manifolds (skipping static/static & sleeping/sleeping)
    /// 4. Build dynamic sleep islands and wake whole islands only when a member is active
    /// 5. Run real substeps (`1` for PGS, `config.substeps` for TGS Soft):
    ///    integrate velocity by `h`, solve velocities, integrate position by `h`,
    ///    refresh contact penetrations & contact arms between substeps
    /// 6. Relaxation pass (TGS Soft) or positional projection (PGS)
    /// 6b. Opt-in single-pass swept-shape CCD (skipped entirely if no awake body enables it)
    /// 7. Island-synchronized sleep update and stats
    pub fn step(&mut self, dt: f32, solver: &mut dyn ContactSolver) {
        if dt <= 0.0 {
            return;
        }

        let n_bodies = self.bodies.len();
        self.last_ccd_hits = 0;
        let mut any_ccd = false;
        for i in 0..n_bodies {
            if self.alive[i]
                && !self.bodies[i].is_static()
                && !self.bodies[i].sleeping
                && self.bodies[i].ccd_enabled
            {
                any_ccd = true;
                break;
            }
        }
        if any_ccd {
            self.ccd_start_pos.resize(n_bodies, Vec3::ZERO);
            self.ccd_start_rot.resize(n_bodies, Quat::IDENTITY);
            for i in 0..n_bodies {
                self.ccd_start_pos[i] = self.bodies[i].position;
                self.ccd_start_rot[i] = self.bodies[i].rotation;
            }
        }

        // 1. BVH leaf updates.
        let mut reinsertions: u32 = 0;
        for i in 0..n_bodies {
            if !self.alive[i] {
                continue;
            }
            let body = &self.bodies[i];
            if body.is_static() || body.sleeping {
                continue;
            }
            let tight = self.colliders[i].world_aabb(body.position, body.rotation);
            let disp = body.linear_velocity * dt;
            if self.bvh.update(self.proxies[i], tight, disp) {
                reinsertions += 1;
            }
        }

        // 2. Broadphase canonical overlap pairs `(a < b)` over live proxies only.
        self.bvh.compute_overlap_pairs(
            &self.active_proxies,
            &mut self.bvh_stack,
            &mut self.candidate_pairs,
        );

        // 3. Narrowphase manifold generation.
        self.manifolds.clear();
        for &(a_id, b_id) in &self.candidate_pairs {
            let ia = a_id as usize;
            let ib = b_id as usize;
            if !self.alive[ia] || !self.alive[ib] {
                continue;
            }
            let body_a = &self.bodies[ia];
            let body_b = &self.bodies[ib];
            if body_a.is_static() && body_b.is_static() {
                continue;
            }
            if body_a.sleeping && body_b.sleeping {
                continue;
            }
            if self.colliders[ia].is_sensor || self.colliders[ib].is_sensor {
                continue;
            }
            if !self.no_collide_pairs.is_empty()
                && self.no_collide_pairs.binary_search(&(a_id, b_id)).is_ok()
            {
                continue;
            }
            if let Some(mut mf) = generate_manifold(
                a_id,
                body_a.position,
                body_a.rotation,
                &self.colliders[ia],
                b_id,
                body_b.position,
                body_b.rotation,
                &self.colliders[ib],
            ) {
                mf.friction = (body_a.material.friction * body_b.material.friction).sqrt();
                mf.restitution = body_a.material.restitution.max(body_b.material.restitution);
                self.manifolds.push(mf);
            }
        }

        // 4. Build connected dynamic islands and propagate wake signals only if
        //    some body in the island is actually awake and moving.
        self.build_islands();
        self.island_min_timer.clear();
        self.island_min_timer.resize(n_bodies, f32::INFINITY);
        for i in 0..n_bodies {
            if !self.alive[i] {
                continue;
            }
            let b = &self.bodies[i];
            if b.is_static() {
                continue;
            }
            if !b.sleeping {
                let root = Self::find_root(&mut self.island_parent, i as u32) as usize;
                // Mark island awake using 0.0 sentinel only when waking a sleeping neighbor.
                let lin_sq = b.linear_velocity.length_sq();
                let ang_sq = b.angular_velocity.length_sq();
                if lin_sq >= SLEEP_LINEAR_SPEED_SQ || ang_sq >= SLEEP_ANGULAR_SPEED_SQ {
                    self.island_min_timer[root] = 0.0;
                }
            }
        }
        for i in 0..n_bodies {
            if !self.alive[i] || self.bodies[i].is_static() {
                continue;
            }
            let root = Self::find_root(&mut self.island_parent, i as u32) as usize;
            if self.island_min_timer[root] == 0.0 && self.bodies[i].sleeping {
                self.bodies[i].wake();
            }
        }

        // 5. Real substepped velocity + position integration.
        let substeps = solver.requested_substeps(&self.config).max(1);
        let h = dt / (substeps as f32);
        self.prev_positions.resize(n_bodies, Vec3::ZERO);

        for sub in 0..substeps {
            for i in 0..n_bodies {
                if self.alive[i] {
                    self.bodies[i].integrate_velocity(self.gravity, h);
                }
            }
            for i in 0..n_bodies {
                self.prev_positions[i] = self.bodies[i].position;
            }
            solver.solve_velocities_step(
                &mut self.bodies,
                &self.manifolds,
                h,
                &self.config,
                sub == 0,
                true,
            );
            if self.joint_active_count > 0 {
                let joint_iters = self.config.velocity_iterations.max(4);
                let beta = 0.25;
                solve_joints(
                    &mut self.bodies,
                    &self.joints,
                    &self.joint_alive,
                    &mut self.joint_lambda,
                    h,
                    joint_iters,
                    beta,
                );
            }
            for i in 0..n_bodies {
                if self.alive[i] {
                    self.bodies[i].integrate_position(h);
                }
            }
            // Refresh contact penetrations & contact arms between substeps so
            // TGS Soft actually integrates against updated geometry.
            if sub + 1 < substeps {
                for mf in &mut self.manifolds {
                    let ia = mf.body_a as usize;
                    let ib = mf.body_b as usize;
                    let prev_a = self.prev_positions[ia];
                    let prev_b = self.prev_positions[ib];
                    let dp_a = self.bodies[ia].position - prev_a;
                    let dp_b = self.bodies[ib].position - prev_b;
                    let w_a = self.bodies[ia].angular_velocity;
                    let w_b = self.bodies[ib].angular_velocity;
                    let cnt = mf.point_count as usize;
                    for cp in &mut mf.points[..cnt] {
                        let da = dp_a + w_a.cross(cp.point_a - prev_a) * h;
                        let db = dp_b + w_b.cross(cp.point_b - prev_b) * h;
                        let d_sep = (db - da).dot(mf.normal);
                        cp.point_a += da;
                        cp.point_b += db;
                        cp.penetration = (cp.penetration - d_sep).max(0.0);
                    }
                }
            }
        }

        // 6. Relaxation (substepped TGS) or positional correction (PGS).
        if substeps > 1 {
            solver.solve_velocities_step(
                &mut self.bodies,
                &self.manifolds,
                h,
                &self.config,
                false,
                false,
            );
        } else {
            solver.solve_positions(&mut self.bodies, &self.manifolds, &self.config);
        }

        // 6b. Opt-in swept-shape CCD (single-pass earliest TOI per CCD body).
        if any_ccd {
            self.resolve_ccd(n_bodies);
        }

        // 7. Island-synchronized sleep update: every dynamic body in a connected
        //    component sleeps together once ALL members have been calm long enough.
        for i in 0..n_bodies {
            if !self.alive[i] {
                continue;
            }
            let body = &mut self.bodies[i];
            if body.is_static() || body.sleeping {
                continue;
            }
            let lin_sq = body.linear_velocity.length_sq();
            let ang_sq = body.angular_velocity.length_sq();
            if lin_sq < SLEEP_LINEAR_SPEED_SQ && ang_sq < SLEEP_ANGULAR_SPEED_SQ {
                body.sleep_timer += dt;
            } else {
                body.sleep_timer = 0.0;
            }
        }

        self.island_min_timer.clear();
        self.island_min_timer.resize(n_bodies, f32::INFINITY);
        for i in 0..n_bodies {
            if !self.alive[i] {
                continue;
            }
            let b = &self.bodies[i];
            if b.is_static() {
                continue;
            }
            let root = Self::find_root(&mut self.island_parent, i as u32) as usize;
            let t = if b.sleeping { SLEEP_TIME_THRESHOLD } else { b.sleep_timer };
            if t < self.island_min_timer[root] {
                self.island_min_timer[root] = t;
            }
        }

        let mut alive_count: u32 = 0;
        let mut active: u32 = 0;
        let mut sleeping: u32 = 0;
        for i in 0..n_bodies {
            if !self.alive[i] {
                continue;
            }
            alive_count += 1;
            if self.bodies[i].is_static() {
                continue;
            }
            let root = Self::find_root(&mut self.island_parent, i as u32) as usize;
            if self.island_min_timer[root] >= SLEEP_TIME_THRESHOLD {
                self.bodies[i].linear_velocity = Vec3::ZERO;
                self.bodies[i].angular_velocity = Vec3::ZERO;
                self.bodies[i].sleeping = true;
            }
            if self.bodies[i].sleeping {
                sleeping += 1;
            } else {
                active += 1;
            }
        }

        self.stats = PhysicsStats {
            body_count: alive_count,
            active_bodies: active,
            sleeping_bodies: sleeping,
            candidate_pairs: self.candidate_pairs.len() as u32,
            manifold_count: self.manifolds.len() as u32,
            bvh_reinsertions: reinsertions,
        };
    }

    /// Single-pass earliest-TOI continuous collision sweep for bodies with
    /// [`RigidBody::ccd_enabled`]. Uses the already-populated dynamic BVH and
    /// reusable scratch buffers for zero steady-state heap allocations.
    ///
    /// Note: symmetric CCD-vs-CCD pairs are evaluated once in canonical `(min, max)`
    /// body index order. A full multi-event iterative TOI queue is left for a
    /// future milestone if scenes require chained high-speed ricochets within a
    /// single tick.
    fn resolve_ccd(&mut self, n_bodies: usize) {
        // Ensure every moving dynamic body's BVH leaf covers its full swept
        // trajectory [start, end]. Step 1 calls `bvh.update` with the start
        // AABB, which early-returns if it fits inside the existing fat margin
        // without expanding the leaf along `displacement`.
        for k in 0..n_bodies {
            if !self.alive[k] || self.bodies[k].is_static() || self.bodies[k].sleeping {
                continue;
            }
            let sp = self.ccd_start_pos[k];
            let sr = self.ccd_start_rot[k];
            let ep = self.bodies[k].position;
            let er = self.bodies[k].rotation;
            if (ep - sp).length_sq() <= 1e-8 && er == sr {
                continue;
            }
            let swept_k = swept_aabb(&self.colliders[k], sp, sr, ep, er);
            self.bvh.update(self.proxies[k], swept_k, Vec3::ZERO);
        }

        let rest_threshold = self.config.restitution_threshold;
        for i in 0..n_bodies {
            if !self.alive[i] {
                continue;
            }
            if self.bodies[i].is_static()
                || self.bodies[i].sleeping
                || !self.bodies[i].ccd_enabled
            {
                continue;
            }
            if self.colliders[i].is_sensor {
                continue;
            }
            let start_pos_a = self.ccd_start_pos[i];
            let start_rot_a = self.ccd_start_rot[i];
            let end_pos_a = self.bodies[i].position;
            let end_rot_a = self.bodies[i].rotation;
            let disp_a = end_pos_a - start_pos_a;
            let min_ext = ccd_min_extent(&self.colliders[i]).max(0.0);
            let min_disp = min_ext * 0.5;
            if !disp_a.is_finite() || disp_a.length_sq() <= min_disp * min_disp {
                continue;
            }

            let swept = swept_aabb(
                &self.colliders[i],
                start_pos_a,
                start_rot_a,
                end_pos_a,
                end_rot_a,
            );
            self.ccd_candidates.clear();
            let cands = &mut self.ccd_candidates;
            self.bvh.query_aabb(&swept, &mut self.bvh_stack, |user_id| {
                cands.push(user_id);
            });

            let mut best_hit: Option<CcdHit> = None;
            let mut best_t = 1.0_f32;
            let mut best_disp_b = Vec3::ZERO;
            let col_a = self.colliders[i];

            for idx_c in 0..self.ccd_candidates.len() {
                let j_u32 = self.ccd_candidates[idx_c];
                let j = j_u32 as usize;
                if j == i || j >= n_bodies || !self.alive[j] {
                    continue;
                }
                if self.colliders[j].is_sensor {
                    continue;
                }
                // Avoid double-resolving symmetric CCD-CCD pairs.
                if !self.bodies[j].is_static() && self.bodies[j].ccd_enabled && j < i {
                    continue;
                }
                let pair = if i < j {
                    (i as u32, j_u32)
                } else {
                    (j_u32, i as u32)
                };
                if !self.no_collide_pairs.is_empty()
                    && self.no_collide_pairs.binary_search(&pair).is_ok()
                {
                    continue;
                }

                let start_pos_b = self.ccd_start_pos[j];
                let start_rot_b = self.ccd_start_rot[j];
                let disp_b = if self.bodies[j].is_static() || self.bodies[j].sleeping {
                    Vec3::ZERO
                } else {
                    self.bodies[j].position - start_pos_b
                };

                let opts = ShapeCastOptions {
                    max_time_of_impact: best_t,
                    target_distance: 0.0,
                    stop_at_penetration: true,
                    compute_impact_geometry_on_penetration: true,
                };
                if let Some(hit) = parry_cast_shapes(
                    &col_a,
                    start_pos_a,
                    start_rot_a,
                    disp_a,
                    &self.colliders[j],
                    start_pos_b,
                    start_rot_b,
                    disp_b,
                    opts,
                ) {
                    // Already-overlapping shapes belong to the contact solver.
                    if hit.status == ShapeCastStatus::PenetratingOrWithinTargetDist {
                        continue;
                    }
                    let t = hit.time_of_impact;
                    if t >= 0.0 && t < best_t {
                        let normal_raw = start_rot_a.rotate(hit.normal1);
                        if normal_raw.length_sq() > 1e-6 {
                            let normal = normal_raw.normalize_or(Vec3::X);
                            best_t = t;
                            best_disp_b = disp_b;
                            best_hit = Some(CcdHit {
                                body_a: i as u32,
                                body_b: j_u32,
                                time_of_impact: t,
                                normal,
                            });
                        }
                    }
                }
            }

            if let Some(hit) = best_hit {
                let j = hit.body_b as usize;
                let t_clamped = (hit.time_of_impact * CCD_SKIN_FRACTION).max(0.0);
                let new_pos_a = start_pos_a + disp_a * t_clamped;
                self.bodies[i].position = new_pos_a;
                let tight_a = self.colliders[i].world_aabb(new_pos_a, self.bodies[i].rotation);
                self.bvh.update(self.proxies[i], tight_a, Vec3::ZERO);

                let b_is_static = self.bodies[j].is_static();
                if !b_is_static {
                    self.bodies[j].wake();
                    if best_disp_b.length_sq() > 0.0 {
                        let new_pos_b = self.ccd_start_pos[j] + best_disp_b * t_clamped;
                        self.bodies[j].position = new_pos_b;
                        let tight_b = self.colliders[j]
                            .world_aabb(new_pos_b, self.bodies[j].rotation);
                        self.bvh.update(self.proxies[j], tight_b, Vec3::ZERO);
                    }
                }

                // `normal` points outward from A toward B, so v_n > 0 means approaching.
                let vel_a = self.bodies[i].linear_velocity;
                let vel_b = if b_is_static {
                    Vec3::ZERO
                } else {
                    self.bodies[j].linear_velocity
                };
                let v_n = (vel_a - vel_b).dot(hit.normal);
                if v_n > 0.0 {
                    let mat_e = self.bodies[i]
                        .material
                        .restitution
                        .max(self.bodies[j].material.restitution);
                    let e = if v_n > rest_threshold { mat_e } else { 0.0 };
                    if b_is_static {
                        self.bodies[i].linear_velocity -= hit.normal * ((1.0 + e) * v_n);
                    } else {
                        let inv_m_a = self.bodies[i].inv_mass;
                        let inv_m_b = self.bodies[j].inv_mass;
                        let denom = inv_m_a + inv_m_b;
                        if denom > 0.0 {
                            let j_imp = (1.0 + e) * v_n / denom;
                            self.bodies[i].linear_velocity -= hit.normal * (j_imp * inv_m_a);
                            self.bodies[j].linear_velocity += hit.normal * (j_imp * inv_m_b);
                        }
                    }
                }

                self.last_ccd_hits = self.last_ccd_hits.saturating_add(1);
            }
        }
    }
}
