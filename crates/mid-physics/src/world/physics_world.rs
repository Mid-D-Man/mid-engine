// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-physics.md, section "world/physics_world.rs"
// ============================================================================
// crates/mid-physics/src/world/physics_world.rs
//! Deterministic fixed-timestep [`PhysicsWorld`] wiring `mid-geom`'s
//! [`DynamicBvh`], narrowphase manifold generation, and any [`ContactSolver`]
//! (`TgsSoftSolver` or `PgsSolver`).
//!
//! Designed for zero steady-state allocations: BVH traversal stack, broadphase
//! candidate pairs, and contact manifolds reuse persistent `Vec` buffers.

use mid_geom::{DynamicBvh, AABB};
use mid_math::Vec3;

use crate::body::RigidBody;
use crate::collision::Collider;
use crate::collision::{generate_manifold, ContactManifold};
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
            stats: PhysicsStats::default(),
        }
    }

    /// Pre-allocates dense body/collider/BVH buffers for steady-state zero-alloc ticking.
    pub fn reserve(&mut self, body_capacity: usize) {
        self.bodies.reserve(body_capacity);
        self.colliders.reserve(body_capacity);
        self.proxies.reserve(body_capacity);
        self.bvh.reserve(body_capacity);
    }

    pub fn set_gravity(&mut self, gravity: Vec3) {
        self.gravity = gravity;
    }

    pub fn gravity(&self) -> Vec3 {
        self.gravity
    }

    pub fn set_config(&mut self, config: SolverConfig) {
        self.config = config;
    }

    pub fn config(&self) -> &SolverConfig {
        &self.config
    }

    /// Registers a rigid body and attached collider, returning its dense index (`u32`).
    pub fn add_body(&mut self, body: RigidBody, collider: Collider) -> u32 {
        let id = self.bodies.len() as u32;
        let aabb = collider.world_aabb(body.position, body.rotation);
        let proxy = self.bvh.insert(aabb, id);
        self.bodies.push(body);
        self.colliders.push(collider);
        self.proxies.push(proxy);
        self.stats.body_count = self.bodies.len() as u32;
        id
    }

    #[inline]
    pub fn bodies(&self) -> &[RigidBody] {
        &self.bodies
    }

    #[inline]
    pub fn bodies_mut(&mut self) -> &mut [RigidBody] {
        &mut self.bodies
    }

    #[inline]
    pub fn colliders(&self) -> &[Collider] {
        &self.colliders
    }

    #[inline]
    pub fn bvh(&self) -> &DynamicBvh {
        &self.bvh
    }

    #[inline]
    pub fn manifolds(&self) -> &[ContactManifold] {
        &self.manifolds
    }

    #[inline]
    pub fn candidate_pairs(&self) -> &[(u32, u32)] {
        &self.candidate_pairs
    }

    #[inline]
    pub fn stats(&self) -> PhysicsStats {
        self.stats
    }

    /// Returns fattened world AABBs for `mid-editor` BVH debug visualization.
    pub fn debug_aabbs(&self, out: &mut Vec<AABB>) {
        out.clear();
        for &proxy in &self.proxies {
            if let Some(aabb) = self.bvh.fat_aabb(proxy) {
                out.push(aabb);
            }
        }
    }

    /// Advances the simulation by one fixed timestep `dt` using `solver`.
    ///
    /// Deterministic order:
    /// 1. Integrate velocities (gravity + damping)
    /// 2. Refresh dynamic BVH leaves
    /// 3. Query canonically sorted candidate pairs `(a < b)`
    /// 4. Generate narrowphase manifolds (skipping static/static & sleeping/sleeping)
    /// 5. Wake sleeping partner on active contact
    /// 6. Solve contact velocities via `solver`
    /// 7. Integrate positions & orientations
    /// 8. Apply positional correction via `solver`
    /// 9. Update deterministic sleep timers
    pub fn step(&mut self, dt: f32, solver: &mut dyn ContactSolver) {
        if dt <= 0.0 {
            return;
        }

        // 1. Velocity integration.
        for body in &mut self.bodies {
            body.integrate_velocity(self.gravity, dt);
        }

        // 2. BVH leaf updates.
        let mut reinsertions: u32 = 0;
        for i in 0..self.bodies.len() {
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

        // 3. Broadphase canonical overlap pairs `(a < b)`.
        self.bvh
            .compute_overlap_pairs(&self.proxies, &mut self.bvh_stack, &mut self.candidate_pairs);

        // 4. Narrowphase manifold generation.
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
                // Combine material properties deterministically.
                mf.friction = (body_a.material.friction * body_b.material.friction).sqrt();
                mf.restitution = body_a.material.restitution.max(body_b.material.restitution);
                self.manifolds.push(mf);
            }
        }

        // 5. Propagate wake signals on active dynamic-vs-sleeping contact.
        for mf in &self.manifolds {
            let ia = mf.body_a as usize;
            let ib = mf.body_b as usize;
            let a_active = !self.bodies[ia].is_static() && !self.bodies[ia].sleeping;
            let b_active = !self.bodies[ib].is_static() && !self.bodies[ib].sleeping;
            if a_active && self.bodies[ib].sleeping && !self.bodies[ib].is_static() {
                self.bodies[ib].wake();
            }
            if b_active && self.bodies[ia].sleeping && !self.bodies[ia].is_static() {
                self.bodies[ia].wake();
            }
        }

        // 6. Solve contact velocities.
        solver.solve_velocities(&mut self.bodies, &self.manifolds, dt, &self.config);

        // 7. Integrate positions & orientations.
        for body in &mut self.bodies {
            body.integrate_position(dt);
        }

        // 8. Positional relaxation to prevent sinking.
        solver.solve_positions(&mut self.bodies, &self.manifolds, &self.config);

        // 9. Sleep timers and stats.
        let mut active: u32 = 0;
        let mut sleeping: u32 = 0;
        for body in &mut self.bodies {
            body.update_sleep(dt);
            if !body.is_static() {
                if body.sleeping {
                    sleeping += 1;
                } else {
                    active += 1;
                }
            }
        }

        self.stats = PhysicsStats {
            body_count: self.bodies.len() as u32,
            active_bodies: active,
            sleeping_bodies: sleeping,
            candidate_pairs: self.candidate_pairs.len() as u32,
            manifold_count: self.manifolds.len() as u32,
            bvh_reinsertions: reinsertions,
        };
    }
}
