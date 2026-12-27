// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "physics.rs"
// ============================================================================
//! Play mode's physics: the scene's shapes as `mid-physics` bodies.
//!
//! A shape whose entity has a `PhysicsBody` switched on, and no parent, falls
//! and collides. Other shapes are fixed obstacles, except the ones `Bob` moves,
//! which are not solid. There is a fixed ground under the grid.

use std::any::TypeId;

use mid_ecs::{Entity, GlobalTransform, LocalTransform, World};
use mid_math::{Quat, Vec3};
use mid_physics::{Collider, PhysicsWorld, RigidBody, TgsSoftSolver};

use crate::components::{Bob, BoxShape, CapsuleShape, PhysicsBody, SphereShape};

/// The length of one physics step, in seconds.
const STEP: f32 = 1.0 / 60.0;
/// The most steps one frame runs; time past that is dropped, so that a slow
/// frame does not make the next one slower.
const MOST_STEPS: u32 = 8;
/// Half the ground's width and depth.
const GROUND: f32 = 100.0;
/// The least a side or a radius can be, and the least a body can weigh.
const LEAST: f32 = 0.01;

/// The bodies of one spell of play.
pub(crate) struct Physics {
    world: PhysicsWorld,
    solver: TgsSoftSolver,
    /// The entities that move, and each one's body.
    moving: Vec<(Entity, usize)>,
    /// Time not yet stepped.
    left: f32,
}

/// The linear and angular velocity an entity's body had.
pub(crate) type Motion = (Entity, Vec3, Vec3);

/// The collider of `entity`'s shape at `scale`, and a body's inertia for it.
fn collider(world: &World, entity: Entity, scale: Vec3) -> Option<(Collider, Inertia)> {
    let on = |ty: TypeId| world.is_component_enabled_by_type(entity, ty) == Some(true);
    let across = scale.x.abs().max(scale.z.abs());
    if let Some(s) = world.get_static::<BoxShape>(entity) {
        if on(TypeId::of::<BoxShape>()) {
            let half = Vec3::new(
                (s.half.x * scale.x.abs()).max(LEAST),
                (s.half.y * scale.y.abs()).max(LEAST),
                (s.half.z * scale.z.abs()).max(LEAST),
            );
            return Some((Collider::box_half(half), Inertia::Box(half)));
        }
    }
    if let Some(s) = world.get_static::<SphereShape>(entity) {
        if on(TypeId::of::<SphereShape>()) {
            let radius = (s.radius * across.max(scale.y.abs())).max(LEAST);
            return Some((Collider::sphere(radius), Inertia::Sphere(radius)));
        }
    }
    if let Some(s) = world.get_static::<CapsuleShape>(entity) {
        if on(TypeId::of::<CapsuleShape>()) {
            let radius = (s.radius * across).max(LEAST);
            let half = (s.half_height * scale.y.abs()).max(0.0);
            return Some((
                Collider::capsule(radius, half),
                Inertia::Capsule(radius, half),
            ));
        }
    }
    None
}

enum Inertia {
    Box(Vec3),
    Sphere(f32),
    Capsule(f32, f32),
}

impl Physics {
    /// Bodies for the scene as it stands. `carried` gives back the motion of
    /// entities that were already moving.
    pub fn new(world: &World, carried: &[Motion]) -> Self {
        let mut physics = PhysicsWorld::new(Vec3::new(0.0, -9.81, 0.0));
        physics.add_body(
            RigidBody::new_static(Vec3::new(0.0, -0.5, 0.0)),
            Collider::box_half(Vec3::new(GROUND, 0.5, GROUND)),
        );
        let mut moving = Vec::new();
        let shaped: Vec<(Entity, GlobalTransform)> = world
            .query_data::<(Entity, &GlobalTransform)>()
            .map(|(e, g)| (e, *g))
            .collect();
        for (entity, global) in shaped {
            let root = world.parent(entity).is_none();
            let local = world.get_static::<LocalTransform>(entity).copied();
            // A top level entity's own transform is its place in the world,
            // and is current even before the frame composes it.
            let (position, rotation, scale) = match (root, local) {
                (true, Some(l)) => (l.translation, l.rotation, l.scale),
                _ => {
                    let m = global.0;
                    let scale = Vec3::new(m.x_axis.length(), m.y_axis.length(), m.z_axis.length());
                    (
                        m.transform_point(Vec3::new(0.0, 0.0, 0.0)),
                        Quat::IDENTITY,
                        scale,
                    )
                }
            };
            let Some((shape, inertia)) = collider(world, entity, scale) else {
                continue;
            };
            let dynamic = world
                .get_static::<PhysicsBody>(entity)
                .filter(|_| {
                    root && world.is_component_enabled_by_type(entity, TypeId::of::<PhysicsBody>())
                        == Some(true)
                })
                .copied();
            let mut body = match dynamic {
                Some(body) => {
                    let mass = if body.mass.is_finite() {
                        body.mass.max(LEAST)
                    } else {
                        1.0
                    };
                    let mut out = RigidBody::new_dynamic(position, mass);
                    out.material.restitution = if body.bounce.is_finite() {
                        body.bounce.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    match inertia {
                        Inertia::Box(half) => out.set_box_inertia(half),
                        Inertia::Sphere(radius) => out.set_sphere_inertia(radius),
                        Inertia::Capsule(radius, half) => out.set_capsule_inertia(radius, half),
                    }
                    out
                }
                None if world.get_static::<Bob>(entity).is_some() => continue,
                None => RigidBody::new_static(position),
            };
            body.rotation = rotation;
            if let Some(&(_, linear, angular)) = carried.iter().find(|m| m.0 == entity) {
                body.linear_velocity = linear;
                body.angular_velocity = angular;
            }
            let index = physics.add_body(body, shape) as usize;
            if dynamic.is_some() {
                moving.push((entity, index));
            }
        }
        Self {
            world: physics,
            solver: TgsSoftSolver::new(),
            moving,
            left: 0.0,
        }
    }

    /// Runs as many whole steps as `dt` seconds more makes due, and moves the
    /// entities of the bodies to where they got to.
    pub fn advance(&mut self, dt: f32, world: &mut World) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.left = (self.left + dt).min(STEP * MOST_STEPS as f32);
        let mut stepped = false;
        while self.left >= STEP {
            self.world.step(STEP, &mut self.solver);
            self.left -= STEP;
            stepped = true;
        }
        if !stepped {
            return;
        }
        for &(entity, index) in &self.moving {
            let Some(local) = world.get_static::<LocalTransform>(entity).copied() else {
                continue;
            };
            let body = &self.world.bodies()[index];
            let finite = body.position.x.is_finite()
                && body.position.y.is_finite()
                && body.position.z.is_finite();
            if !finite {
                continue;
            }
            let to = LocalTransform {
                translation: body.position,
                rotation: body.rotation,
                scale: local.scale,
            };
            // A body at rest is left alone, so that nothing is rebuilt for it.
            if to != local {
                // `insert_static` only adds; a held component is changed in
                // place, which also stamps it.
                if let Some(slot) = world.get_static_mut::<LocalTransform>(entity) {
                    *slot = to;
                }
            }
        }
    }

    /// How the moving bodies are moving, for the bodies that replace them.
    pub fn motion(&self) -> Vec<Motion> {
        self.moving
            .iter()
            .map(|&(entity, index)| {
                let body = &self.world.bodies()[index];
                (entity, body.linear_velocity, body.angular_velocity)
            })
            .collect()
    }
}
