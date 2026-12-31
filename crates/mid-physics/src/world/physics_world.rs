// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "world/physics_world.rs"
// ============================================================================
// crates/mid-physics/src/world/physics_world.rs
//! Deterministic fixed-timestep [`PhysicsWorld`] wiring `mid-geom`'s
//! [`DynamicBvh`], narrowphase manifold generation, real solver substeps,
//! union-find sleep islands, and any [`ContactSolver`] (`TgsSoftSolver` or
//! `PgsSolver`).
//!
//! Designed for zero steady-state allocations: BVH traversal stack, broadphase
//! candidate pairs, contact manifolds, substep position snapshots, and island
//! union-find buffers are reused across ticks.

use mid_geom::{DynamicBvh, AABB};
use mid_math::Vec3;

use crate::body::{
    RigidBody, SLEEP_ANGULAR_SPEED_SQ, SLEEP_LINEAR_SPEED_SQ, SLEEP_TIME_THRESHOLD,
};
use crate::collision::{generate_manifold, Collider, ContactManifold};
use crate::solver::{ContactSolver, SolverConfig};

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
    bvh_stack: Vec<u32>,
    candidate_pairs: Vec<(u32, u32)>,
    manifolds: Vec<ContactManifold>,
    prev_positions: Vec<Vec3>,
    island_parent: Vec<u32>,
    island_rank: Vec<u8>,
    island_min_timer: Vec<f32>,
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
            bvh_stack: Vec::with_capacity(64),
            candidate_pairs: Vec::with_capacity(128),
            manifolds: Vec::with_capacity(128),
            prev_positions: Vec::new(),
            island_parent: Vec::new(),
            island_rank: Vec::new(),
            island_min_timer: Vec::new(),
            stats: PhysicsStats::default(),
        }
    }

    /// Pre-allocates dense body/collider/BVH buffers for steady-state zero-alloc ticking.
    pub fn reserve(&mut self, body_capacity: usize) {
        self.bodies.reserve(body_capacity);
        self.colliders.reserve(body_capacity);
        self.proxies.reserve(body_capacity);
        self.prev_positions.reserve(body_capacity);
        self.island_parent.reserve(body_capacity);
        self.island_rank.reserve(body_capacity);
        self.island_min_timer.reserve(body_capacity);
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

    pub fn clear(&mut self) {
        self.bvh.clear();
        self.bodies.clear();
        self.colliders.clear();
        self.proxies.clear();
        self.candidate_pairs.clear();
        self.manifolds.clear();
        self.prev_positions.clear();
        self.island_parent.clear();
        self.island_rank.clear();
        self.island_min_timer.clear();
        self.stats = PhysicsStats::default();
    }

    /// Inserts a body + collider pair and registers its dynamic BVH leaf.
    pub fn add_body(&mut self, body: RigidBody, collider: Collider) -> u32 {
        let id = self.bodies.len() as u32;
        let aabb = collider.world_aabb(body.position, body.rotation);
        let proxy = self.bvh.insert(aabb, id);
        self.bodies.push(body);
        self.colliders.push(collider);
        self.proxies.push(proxy);
        id
    }

    /// Appends every body's fattened broadphase AABB for debug rendering.
    pub fn collect_debug_aabbs(&self, out: &mut Vec<AABB>) {
        out.clear();
        for &proxy in &self.proxies {
            if let Some(aabb) = self.bvh.fat_aabb(proxy) {
                out.push(aabb);
            }
        }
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
    /// 7. Island-synchronized sleep update and stats
    pub fn step(&mut self, dt: f32, solver: &mut dyn ContactSolver) {
        if dt <= 0.0 {
            return;
        }

        let n_bodies = self.bodies.len();

        // 1. BVH leaf updates.
        let mut reinsertions: u32 = 0;
        for i in 0..n_bodies {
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

        // 2. Broadphase canonical overlap pairs `(a < b)`.
        self.bvh
            .compute_overlap_pairs(&self.proxies, &mut self.bvh_stack, &mut self.candidate_pairs);

        // 3. Narrowphase manifold generation.
        self.manifolds.clear();
        for &(a_id, b_id) in &self.candidate_pairs {
            let ia = a_id as usize;
            let ib = b_id as usize;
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
            if self.bodies[i].is_static() {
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
            for body in &mut self.bodies {
                body.integrate_velocity(self.gravity, h);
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
            for body in &mut self.bodies {
                body.integrate_position(h);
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

        // 7. Island-synchronized sleep update: every dynamic body in a connected
        //    component sleeps together once ALL members have been calm long enough.
        for body in &mut self.bodies {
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

        let mut active: u32 = 0;
        let mut sleeping: u32 = 0;
        for i in 0..n_bodies {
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
            body_count: n_bodies as u32,
            active_bodies: active,
            sleeping_bodies: sleeping,
            candidate_pairs: self.candidate_pairs.len() as u32,
            manifold_count: self.manifolds.len() as u32,
            bvh_reinsertions: reinsertions,
        };
    }
}
