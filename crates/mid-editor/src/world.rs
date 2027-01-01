// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "world.rs"
// ============================================================================
//! The world the editor shows and edits: a `mid-app` [`App`] holding a
//! `mid-ecs` world, the reflection registry that knows its components, the
//! boxes the viewport draws, the hierarchy rows the panel lists, and the
//! snapshot that play mode restores.

use std::any::TypeId;
use std::cell::RefCell;
use std::collections::HashSet;
use std::time::Duration;

use mid_app::mid_time::Clock;
use mid_app::{App, TransformPlugin, Update};
use mid_ecs::{
    ChangeTracker, ChildOf, Children, Entity, EntityMap, EntitySchema, GlobalTransform,
    GlobalTransformLWC, IncludeDisabled, LocalTransform, Mut, Outside, ReflectComponent,
    ToggleError, With, World,
};
use mid_math::{Affine3, Quat, Vec3};
use mid_name::{Name, WorldNames};
use mid_prefab::{Changes, Prefab, PrefabError, PrefabInstance, PrefabLibrary, Scene, Spawned};
use mid_reflect::{TypeRegistry, Value};

use crate::components::{registry, Bob, BoxShape, CapsuleShape, PhysicsBody, Rgba, SphereShape};
use crate::inspect::{self, Row};
use crate::physics::Physics;
use crate::scene::{spawn_demo, PALETTE};

/// Components that follow from others and are recomputed after a restore, so
/// the play-mode snapshot does not keep them. `InheritedDisabled` follows from
/// `Disabled` and `ChildOf`: the hooks put it back as the parents are linked
/// again, and it refuses to be written by hand.
const DERIVED: [&str; 3] = [
    "mid_ecs::GlobalTransform",
    "mid_ecs::GlobalTransformLWC",
    "mid_ecs::InheritedDisabled",
];
const CHILD_OF: &str = "mid_ecs::ChildOf";
const CHILDREN: &str = "mid_ecs::Children";

/// Seconds of play after which a kept comparison of a prefab instance is
/// thrown away.
const COMPARE_EVERY: f32 = 0.25;

/// Seconds the world has been playing; advanced by the play-mode system.
#[derive(Default)]
struct PlayTime(f32);

/// Moves every [`Bob`] entity for the time since the last frame.
fn bob(world: &mut World) {
    let dt = world.get_resource::<Clock>().map_or(0.0, Clock::delta_secs);
    let t = match world.get_resource_mut::<PlayTime>() {
        Some(time) => {
            time.0 += dt;
            time.0
        }
        None => {
            world.insert_resource(PlayTime(dt));
            dt
        }
    };
    let up = Vec3::new(0.0, 1.0, 0.0);
    for (b, mut local) in world.query_data_mut::<(&Bob, Mut<LocalTransform>)>() {
        local.translation.y = b.base_y + 0.3 * (t * 2.0 + b.phase).sin();
        local.rotation = Quat::from_axis_angle(up, t * 0.8 + b.phase);
    }
}

/// Whether the composed transforms may be out of date: a row entered or left
/// a table, or a column `propagate_transforms` reads was stamped (the locals,
/// the links of the hierarchy, and the globals it writes or leaves alone),
/// after `since`.
fn transforms_dirty(world: &World, since: &ChangeTracker) -> bool {
    structure_dirty(world, since)
        || !world.changed_archetypes::<LocalTransform>(since).is_empty()
        || !world.changed_archetypes::<ChildOf>(since).is_empty()
        || !world.changed_archetypes::<Children>(since).is_empty()
        || !world
            .changed_archetypes::<GlobalTransform>(since)
            .is_empty()
        || !world
            .changed_archetypes::<GlobalTransformLWC>(since)
            .is_empty()
}

/// Whether the roots and the row count may be out of date: they follow the
/// set of entities and the hierarchy's links, and every spawn, despawn, link
/// and unlink moves a row between tables.
fn structure_dirty(world: &World, since: &ChangeTracker) -> bool {
    !world.structure_changed_archetypes(since).is_empty()
}

/// Whether the boxes may be out of date: the entity set, the disabled state
/// and a switched-off `BoxShape` (all of them structure), and the two columns
/// a box is read from.
fn drawables_dirty(world: &World, since: &ChangeTracker) -> bool {
    structure_dirty(world, since)
        || !world
            .changed_archetypes::<GlobalTransform>(since)
            .is_empty()
        || !world.changed_archetypes::<BoxShape>(since).is_empty()
        || !world.changed_archetypes::<SphereShape>(since).is_empty()
        || !world.changed_archetypes::<CapsuleShape>(since).is_empty()
}

/// The shape of a [`Drawable`], in the entity's own space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// A box of the drawable's `half` size.
    Box,
    /// A sphere.
    Sphere {
        /// Its radius.
        radius: f32,
    },
    /// A capsule along the up axis.
    Capsule {
        /// The radius of the cylinder and its ends.
        radius: f32,
        /// From the origin to an end's center.
        half_height: f32,
    },
}

/// One shape for the viewport to draw, read from the world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drawable {
    /// What it is.
    pub kind: Kind,
    /// The entity it belongs to.
    pub entity: Entity,
    /// The entity's composed transform.
    pub xf: Affine3,
    /// Half the size of the box around the shape, on each axis, before the
    /// transform.
    pub half: [f32; 3],
    /// The box's half size along each of its own axes in world units: `half`
    /// scaled by the length of each axis of the transform.
    pub ext: [f32; 3],
    /// Outline color, `0xRRGGBBAA`.
    pub color: u32,
}

impl Drawable {
    /// The box's center in world space.
    pub fn center(&self) -> [f32; 3] {
        let t = self.xf.translation;
        [t.x, t.y, t.z]
    }

    /// The largest half extent: how far the box reaches from its center along
    /// an axis.
    pub fn radius(&self) -> f32 {
        self.ext[0].max(self.ext[1]).max(self.ext[2])
    }

    /// The eight corners in world space. Bit 0 of the index picks the sign on
    /// x, bit 1 on y, bit 2 on z (set means positive).
    pub fn corners(&self) -> [[f32; 3]; 8] {
        let mut out = [[0.0; 3]; 8];
        for (i, o) in out.iter_mut().enumerate() {
            let x = if i & 1 == 0 {
                -self.half[0]
            } else {
                self.half[0]
            };
            let y = if i & 2 == 0 {
                -self.half[1]
            } else {
                self.half[1]
            };
            let z = if i & 4 == 0 {
                -self.half[2]
            } else {
                self.half[2]
            };
            let p = self.xf.transform_point(Vec3::new(x, y, z));
            *o = [p.x, p.y, p.z];
        }
        out
    }
}

/// One line of the hierarchy panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HierarchyRow {
    /// The entity the row stands for.
    pub entity: Entity,
    /// How many parents it has.
    pub depth: usize,
    /// Whether it is disabled, itself or through an ancestor: the panel
    /// shows such a row dimmed. A disabled entity stays in the tree.
    pub disabled: bool,
    /// Whether it has children, and so can be opened and closed.
    pub has_children: bool,
    /// Whether its children are left out of the rows.
    pub collapsed: bool,
}

/// What putting the world back after play changed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RestoreReport {
    /// Entities that were in the snapshot, now alive and as they were. This
    /// includes the entities in `revived`.
    pub restored: usize,
    /// Entities spawned during play, now despawned.
    pub removed: usize,
    /// Entities that play despawned and the restore spawned again, as
    /// `(handle in the snapshot, handle now)`. The old handle is dead for good
    /// (a handle names one entity only), so every reference to the entity,
    /// inside the world and outside it, has to follow to the new one: the
    /// restore does that for the components it puts back, and
    /// [`Self::new_id_of`] is for what it cannot reach, such as a selection.
    pub revived: Vec<(Entity, Entity)>,
    /// Components that could not be put back.
    pub failed: usize,
}

impl RestoreReport {
    /// The entity that stands in for `old` now: `Some` if `old` was despawned
    /// during play and has been revived, `None` for any other handle.
    pub fn new_id_of(&self, old: Entity) -> Option<Entity> {
        self.revived
            .iter()
            .find(|(from, _)| *from == old)
            .map(|(_, to)| *to)
    }
}

/// One entity as the snapshot keeps it.
struct Saved {
    entity: Entity,
    components: Vec<(String, Value)>,
    /// Whether it had the derived transforms. Their values are recomputed
    /// after a restore, so only the fact is kept, for an entity that has to
    /// be spawned again.
    had_global: bool,
    had_global_lwc: bool,
    /// Components whose handles could not be remapped. The restore leaves
    /// them as they are now, instead of writing a value that still names
    /// entities that no longer exist. (They stay in `components`, so they are
    /// not taken off as if play had added them.)
    left_alone: Vec<String>,
    /// The components that were switched off (they are still held, and are
    /// kept in `components` with their value). Only a type opted in with
    /// `register_toggleable` can be.
    off: Vec<String>,
}

struct Snapshot {
    entities: Vec<Saved>,
}

/// Calls `visit` with each entity and its depth in the order the hierarchy
/// lists them, leaving out what is under a `collapsed` one, until `visit`
/// returns `false`.
fn walk(
    world: &World,
    roots: &[Entity],
    collapsed: &HashSet<Entity>,
    mut visit: impl FnMut(Entity, usize) -> bool,
) {
    let mut stack: Vec<(Entity, usize)> = Vec::new();
    for &root in roots {
        stack.push((root, 0));
        while let Some((entity, depth)) = stack.pop() {
            if !visit(entity, depth) {
                return;
            }
            if !collapsed.contains(&entity) {
                for &child in world.children(entity).iter().rev() {
                    stack.push((child, depth + 1));
                }
            }
        }
    }
}

/// What [`EditorWorld::add`] makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewShape {
    /// An entity with a place and a name only.
    Empty,
    /// A box of side one.
    Cube,
    /// A sphere of radius one half.
    Sphere,
    /// A capsule standing up.
    Capsule,
}

impl NewShape {
    /// Every kind, in the order the add menu lists them.
    pub const ALL: [NewShape; 4] = [Self::Cube, Self::Sphere, Self::Capsule, Self::Empty];

    /// The name a new one is given.
    pub fn name(self) -> &'static str {
        match self {
            Self::Empty => "Empty",
            Self::Cube => "Cube",
            Self::Sphere => "Sphere",
            Self::Capsule => "Capsule",
        }
    }
}

/// The editor's world.
pub struct EditorWorld {
    app: App,
    registry: TypeRegistry,
    drawables: Vec<Drawable>,
    roots: Vec<Entity>,
    rows: usize,
    /// The entities whose children the hierarchy does not show.
    collapsed: HashSet<Entity>,
    /// The bodies while playing, and whether the scene has changed under them.
    physics: Option<Physics>,
    physics_stale: bool,
    /// How many entities have been added by hand, to set each apart.
    added: u32,
    snapshot: Option<Snapshot>,
    /// Up to which tick the composed transforms are known to be right. A table
    /// of a column [`transforms_dirty`] reads that the world stamps after it
    /// means they may not be.
    composed: ChangeTracker,
    /// Up to which tick `drawables`, `roots` and `rows` were built from the
    /// world, in the same sense (see [`drawables_dirty`] and
    /// [`structure_dirty`]).
    viewed: ChangeTracker,
    /// Set by the one wholesale rewrite, the play-mode restore: rebuild
    /// everything at the next refresh without asking the stamps.
    rebuild_all: bool,
    /// The last comparison of a prefab instance, by its root, with what was
    /// spawned. Kept because every redraw of the inspector asks for it and
    /// comparing takes time in proportion to the instance.
    compared: RefCell<Option<(Entity, Option<Changes>)>>,
    /// How long it has been since play last threw the comparison away.
    compared_for: f32,
    #[cfg(test)]
    rebuilt: Rebuilt,
}

/// How many times each piece was redone (tests only), to see that a refresh
/// that has nothing to do does nothing.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rebuilt {
    transforms: u32,
    structure: u32,
    drawables: u32,
}

impl EditorWorld {
    /// A world of `count` demo cubes, with the systems that animate them in
    /// play mode.
    pub fn demo(count: usize) -> Self {
        let mut app = App::new();
        // What prefabs are captured and spawned with.
        app.world.set_type_registry(registry());
        app.add_plugin(TransformPlugin);
        app.add_systems(Update, bob);
        // The two components of the demo scene that the inspector can switch
        // off: no bob, and no box.
        app.world
            .register_toggleable::<Bob>()
            .expect("an editor component carries no engine structure");
        app.world
            .register_toggleable::<BoxShape>()
            .expect("an editor component carries no engine structure");
        app.world
            .register_toggleable::<SphereShape>()
            .expect("an editor component carries no engine structure");
        app.world
            .register_toggleable::<CapsuleShape>()
            .expect("an editor component carries no engine structure");
        app.world
            .register_toggleable::<PhysicsBody>()
            .expect("an editor component carries no engine structure");
        spawn_demo(&mut app.world, count);
        let mut w = Self {
            app,
            registry: registry(),
            drawables: Vec::new(),
            roots: Vec::new(),
            rows: 0,
            collapsed: HashSet::new(),
            physics: None,
            physics_stale: false,
            added: 0,
            snapshot: None,
            // A tracker that has seen nothing: the first refresh builds all.
            composed: ChangeTracker::new(),
            viewed: ChangeTracker::new(),
            rebuild_all: false,
            compared: RefCell::new(None),
            compared_for: 0.0,
            #[cfg(test)]
            rebuilt: Rebuilt::default(),
        };
        w.refresh();
        w
    }

    /// The world, to read.
    pub fn world(&self) -> &World {
        &self.app.world
    }

    /// The world, to change. Everything derived from it (the boxes, the
    /// hierarchy rows, the composed transforms) is brought up to date at the
    /// next [`Self::refresh`], for exactly what the world's table stamps say
    /// changed since the last one: borrowing the world and changing nothing
    /// costs nothing.
    pub fn world_mut(&mut self) -> &mut World {
        self.touched();
        &mut self.app.world
    }

    /// The registry of the components the editor can show.
    pub fn registry(&self) -> &TypeRegistry {
        &self.registry
    }

    /// Whether the world is being played.
    pub fn is_playing(&self) -> bool {
        self.snapshot.is_some()
    }

    /// Seconds since play began; zero when not playing.
    pub fn play_time(&self) -> f32 {
        self.app
            .world
            .get_resource::<PlayTime>()
            .map_or(0.0, |t| t.0)
    }

    /// Brings the boxes and hierarchy rows up to date with the world. Does
    /// nothing when nothing they read changed.
    ///
    /// What changed is asked of the table stamps (gap 13), not remembered by
    /// the editor: each of the three pieces below has the list of columns it
    /// reads ([`transforms_dirty`], [`structure_dirty`], [`drawables_dirty`]),
    /// and is redone when the world stamped one of them, or a row entered or
    /// left a table, after the tick the piece was last built at. A stamp is
    /// conservative, so a piece is sometimes redone for nothing, and never
    /// skipped when it is wrong.
    ///
    /// The refresh ends by moving both trackers to the current tick and
    /// beginning the next one, so that its own writes (the composed
    /// transforms) are not news at the next refresh and anything written
    /// after it is.
    pub fn refresh(&mut self) {
        let all = std::mem::take(&mut self.rebuild_all);
        if all || transforms_dirty(&self.app.world, &self.composed) {
            self.app.world.propagate_transforms();
            #[cfg(test)]
            {
                self.rebuilt.transforms += 1;
            }
        }
        // After the composition, so the globals it just wrote are news to the
        // boxes.
        let structure = all || structure_dirty(&self.app.world, &self.viewed);
        if structure {
            self.rebuild_structure();
            #[cfg(test)]
            {
                self.rebuilt.structure += 1;
            }
        }
        if structure || drawables_dirty(&self.app.world, &self.viewed) {
            self.rebuild_drawables();
            #[cfg(test)]
            {
                self.rebuilt.drawables += 1;
            }
        }
        self.composed.update(&self.app.world);
        self.viewed.update(&self.app.world);
        self.app.world.increment_change_tick();
    }

    fn rebuild_drawables(&mut self) {
        self.drawables.clear();
        let world = &self.app.world;
        let drawables = &mut self.drawables;
        let mut push = |entity, m: Affine3, kind, half: [f32; 3], color| {
            drawables.push(Drawable {
                kind,
                entity,
                xf: m,
                half,
                ext: [
                    half[0] * m.x_axis.length(),
                    half[1] * m.y_axis.length(),
                    half[2] * m.z_axis.length(),
                ],
                color,
            });
        };
        for (entity, global, shape) in world.query_data::<(Entity, &GlobalTransform, &BoxShape)>() {
            let half = [shape.half.x, shape.half.y, shape.half.z];
            push(entity, global.0, Kind::Box, half, shape.color.0);
        }
        for (entity, global, shape) in
            world.query_data::<(Entity, &GlobalTransform, &SphereShape)>()
        {
            let radius = shape.radius.max(0.0);
            let kind = Kind::Sphere { radius };
            push(entity, global.0, kind, [radius; 3], shape.color.0);
        }
        for (entity, global, shape) in
            world.query_data::<(Entity, &GlobalTransform, &CapsuleShape)>()
        {
            let (radius, half_height) = (shape.radius.max(0.0), shape.half_height.max(0.0));
            let kind = Kind::Capsule {
                radius,
                half_height,
            };
            let half = [radius, half_height + radius, radius];
            push(entity, global.0, kind, half, shape.color.0);
        }
    }

    fn rebuild_structure(&mut self) {
        let world = &self.app.world;
        self.roots.clear();
        self.roots
            .extend(world.entities().filter(|e| world.parent(*e).is_none()));
        // By slot, as `propagate_transforms` and the name lookup order roots.
        // The handle as a whole would put a revived entity after every older
        // one, because its generation is higher.
        self.roots.sort_by_key(|e| e.index());
        self.collapsed.retain(|e| world.is_alive(*e));
        // Every entity is under some root, so with nothing closed the rows are
        // the entities.
        self.rows = if self.collapsed.is_empty() {
            world.entity_count()
        } else {
            let mut shown = 0;
            walk(world, &self.roots, &self.collapsed, |_, _| {
                shown += 1;
                true
            });
            shown
        };
    }

    /// The boxes to draw, as of the last [`Self::refresh`].
    pub fn drawables(&self) -> &[Drawable] {
        &self.drawables
    }

    /// How many boxes there are to draw.
    pub fn box_count(&self) -> usize {
        self.drawables.len()
    }

    /// How many rows the hierarchy has: one per entity that is not inside a
    /// closed one.
    pub fn row_count(&self) -> usize {
        self.rows
    }

    /// How many entities the world holds, shown in the hierarchy or not.
    pub fn entity_count(&self) -> usize {
        self.app.world.entity_count()
    }

    /// The hierarchy rows from row `first` on, at most `count` of them, in
    /// tree order: roots by entity index, each followed by its children in
    /// order unless it is closed.
    pub fn hierarchy_rows(&self, first: usize, count: usize, out: &mut Vec<HierarchyRow>) {
        out.clear();
        if count == 0 {
            return;
        }
        let world = &self.app.world;
        let mut index = 0usize;
        walk(world, &self.roots, &self.collapsed, |entity, depth| {
            if index >= first {
                out.push(HierarchyRow {
                    entity,
                    depth,
                    disabled: world.is_effectively_disabled(entity),
                    has_children: !world.children(entity).is_empty(),
                    collapsed: self.collapsed.contains(&entity),
                });
            }
            index += 1;
            out.len() < count
        });
    }

    /// Which row `entity` is on; `None` if it is not shown.
    pub fn row_of(&self, entity: Entity) -> Option<usize> {
        let mut index = 0usize;
        let mut found = None;
        walk(&self.app.world, &self.roots, &self.collapsed, |e, _| {
            if e == entity {
                found = Some(index);
            }
            index += 1;
            found.is_none()
        });
        found
    }

    /// Closes `entity`'s children in the hierarchy, or opens them again.
    pub fn toggle_collapsed(&mut self, entity: Entity) {
        if !self.collapsed.remove(&entity) && !self.app.world.children(entity).is_empty() {
            self.collapsed.insert(entity);
        }
        self.rebuild_structure();
    }

    /// Opens whatever is closed above `entity`, so that it has a row.
    pub fn reveal(&mut self, entity: Entity) {
        let mut at = entity;
        let mut opened = false;
        while let Some(parent) = self.app.world.parent(at) {
            opened |= self.collapsed.remove(&parent);
            at = parent;
        }
        if opened {
            self.rebuild_structure();
        }
    }

    /// Adds an entity and gives it a row: a shape or an empty one, under
    /// `parent` or at the top level. A top level one goes at `position`, a
    /// child just above its parent; each is set a little aside from the one
    /// added before, so that they do not hide each other. Added while playing,
    /// it is gone again when play ends.
    pub fn add(&mut self, shape: NewShape, parent: Option<Entity>, position: [f32; 3]) -> Entity {
        self.touched();
        let parent = parent.filter(|p| self.app.world.is_alive(*p));
        let name = self.free_name(shape.name());
        let aside = 1.25 * (self.added % 6) as f32;
        let local = match parent {
            Some(_) => Vec3::new(aside, 1.25, 0.0),
            None => Vec3::new(position[0] + aside, position[1], position[2]),
        };
        let world = &mut self.app.world;
        let entity = world.spawn_bundle((
            LocalTransform::from_translation(local),
            GlobalTransform::IDENTITY,
        ));
        let color = Rgba(PALETTE[self.added as usize % PALETTE.len()]);
        match shape {
            NewShape::Empty => {}
            NewShape::Cube => {
                let half = Vec3::new(0.5, 0.5, 0.5);
                world.insert_static(entity, BoxShape { half, color });
            }
            NewShape::Sphere => {
                world.insert_static(entity, SphereShape { radius: 0.5, color });
            }
            NewShape::Capsule => {
                world.insert_static(
                    entity,
                    CapsuleShape {
                        radius: 0.35,
                        half_height: 0.5,
                        color,
                    },
                );
            }
        }
        if shape != NewShape::Empty && parent.is_none() {
            world.insert_static(
                entity,
                PhysicsBody {
                    mass: 1.0,
                    bounce: 0.3,
                },
            );
        }
        world
            .set_name(entity, &name)
            .expect("the name is not empty and the entity was just spawned");
        if let Some(p) = parent {
            world
                .set_parent(entity, p)
                .expect("both entities are alive and the new one has no children");
        }
        self.added = self.added.wrapping_add(1);
        self.rebuild_all = true;
        self.physics_stale = true;
        self.refresh();
        self.reveal(entity);
        entity
    }

    /// `entity` and everything under it as a prefab called `name`, and how
    /// many of their components the registry does not know and so were left
    /// out. With `links`, prefabs placed under it stay links to that library,
    /// and an instance becomes a variant; without, everything is copied in.
    ///
    /// # Errors
    /// As [`Prefab::capture`] and [`PrefabLibrary::capture_linked`].
    pub fn capture_prefab(
        &self,
        entity: Entity,
        name: &str,
        links: Option<&PrefabLibrary>,
    ) -> Result<(Prefab, usize), PrefabError> {
        let captured = match links {
            Some(library) => library.capture_linked(&self.app.world, entity, name)?,
            None => Prefab::capture(&self.app.world, entity, name)?,
        };
        let left_out = captured.unregistered.iter().map(|(_, n)| n).sum();
        Ok((captured.prefab, left_out))
    }

    /// Whether `entity` or anything under it was placed from a prefab.
    pub fn holds_prefab(&self, entity: Entity) -> bool {
        let world = &self.app.world;
        std::iter::once(entity)
            .chain(world.descendants(entity))
            .any(|e| world.get::<PrefabInstance>(e).is_some())
    }

    /// Places a copy of `prefab`, taking what it is built from out of
    /// `library`, and gives it rows. Under a `parent` its root goes at
    /// `position` in the parent's space; at the top level it goes at
    /// `position`, set aside as [`Self::add`] sets entities aside. It keeps
    /// the turn and scale the prefab has, and gets a free name if another
    /// entity has its own. Placed while playing, it is gone again when play
    /// ends.
    ///
    /// # Errors
    /// As [`Prefab::spawn_from`]; the world is not changed.
    pub fn spawn_prefab(
        &mut self,
        library: &PrefabLibrary,
        prefab: &Prefab,
        parent: Option<Entity>,
        position: [f32; 3],
    ) -> Result<Spawned, PrefabError> {
        self.touched();
        let spawned = prefab.spawn_from(&mut self.app.world, library, parent)?;
        let root = spawned.root;
        let aside = match parent {
            Some(_) => 0.0,
            None => 1.25 * (self.added % 6) as f32,
        };
        if let Some(local) = self.app.world.get_static_mut::<LocalTransform>(root) {
            local.translation = Vec3::new(position[0] + aside, position[1], position[2]);
        }
        let world = &self.app.world;
        let clash = world.name_of(root).and_then(|name| {
            world
                .entities()
                .any(|e| e != root && world.name_of(e) == Some(name))
                .then(|| self.free_name(crate::prefabs::stem(name)))
        });
        if let Some(name) = clash {
            self.app
                .world
                .set_name(root, &name)
                .expect("the name is not empty and the root was just spawned");
        }
        self.added = self.added.wrapping_add(1);
        self.rebuild_all = true;
        self.physics_stale = true;
        self.refresh();
        self.reveal(root);
        Ok(spawned)
    }

    /// Everything in the world as a scene called `name`, and how many
    /// components the registry does not know and so were left out.
    ///
    /// # Errors
    /// As [`Scene::capture`].
    pub fn capture_scene(&mut self, name: &str) -> Result<(Scene, usize), PrefabError> {
        // Brings the roots up to date, in the order the hierarchy lists them.
        self.refresh();
        let captured = Scene::capture(&self.app.world, &self.roots, name)?;
        let left_out = captured.unregistered.iter().map(|(_, n)| n).sum();
        Ok((captured.scene, left_out))
    }

    /// A world that holds what `scene` describes and nothing else.
    ///
    /// # Errors
    /// As [`Scene::spawn`].
    pub fn from_scene(scene: &Scene) -> Result<Self, PrefabError> {
        let mut world = Self::demo(0);
        scene.spawn(&mut world.app.world)?;
        world.rebuild_all = true;
        world.physics_stale = true;
        world.refresh();
        Ok(world)
    }

    /// Runs `change`, something a prefab does to an instance, on the world,
    /// and rebuilds what is derived from it.
    pub fn change_prefabs<T>(&mut self, change: impl FnOnce(&mut World) -> T) -> T {
        self.touched();
        let done = change(&mut self.app.world);
        self.rebuild_all = true;
        self.physics_stale = true;
        self.refresh();
        done
    }

    /// `base`, or `base.001` and so on: the first that no entity is called.
    fn free_name(&self, base: &str) -> String {
        let world = &self.app.world;
        let taken: HashSet<&str> = world.entities().filter_map(|e| world.name_of(e)).collect();
        std::iter::once(base.to_string())
            .chain((1u32..).map(|n| format!("{base}.{n:03}")))
            .find(|name| !taken.contains(name.as_str()))
            .expect("there are fewer entities than numbers")
    }

    /// Takes `entity` and everything under it out of the world. `false` if it
    /// is not alive.
    pub fn delete(&mut self, entity: Entity) -> bool {
        self.touched();
        if !self.app.world.despawn(entity) {
            return false;
        }
        self.rebuild_all = true;
        self.physics_stale = true;
        self.refresh();
        true
    }

    /// The name of `entity`, or `Entity <n>` if it has none.
    pub fn name_of(&self, entity: Entity) -> String {
        match self.app.world.name_of(entity) {
            Some(name) => name.to_string(),
            None => format!("Entity {}", entity.as_ffi() & 0xFFFF_FFFF),
        }
    }

    /// The first entity named `name`, disabled or not.
    pub fn find(&self, name: &str) -> Option<Entity> {
        let world = &self.app.world;
        world
            .query_data_filtered::<Entity, (With<Name>, IncludeDisabled)>()
            .find(|&e| world.name_of(e) == Some(name))
    }

    /// Disables (`true`) or enables (`false`) `entity`: the viewport stops
    /// drawing it, play stops moving it, and so for everything below it. It
    /// stays in the hierarchy. `false` if it is not alive.
    pub fn set_disabled(&mut self, entity: Entity, disabled: bool) -> bool {
        self.touched();
        self.physics_stale = true;
        self.world_mut().set_disabled(entity, disabled)
    }

    /// Whether `entity` was disabled itself.
    pub fn is_disabled(&self, entity: Entity) -> bool {
        self.app.world.is_disabled(entity)
    }

    /// Whether `entity` is disabled, itself or through an ancestor.
    pub fn is_effectively_disabled(&self, entity: Entity) -> bool {
        self.app.world.is_effectively_disabled(entity)
    }

    /// Switches `entity`'s component of type `type_id` off or on: the
    /// inspector's checkbox. `Ok(true)` if the state changed. Everything
    /// derived from the world is rebuilt at the next [`Self::refresh`], as
    /// a box whose `BoxShape` is off is no longer drawn.
    ///
    /// # Errors
    /// [`ToggleError`], see `World::set_component_enabled`.
    pub fn set_component_enabled(
        &mut self,
        entity: Entity,
        type_id: TypeId,
        enabled: bool,
    ) -> Result<bool, ToggleError> {
        self.touched();
        self.physics_stale = true;
        self.world_mut()
            .set_component_enabled_by_type(entity, type_id, enabled)
    }

    /// The registered name of the component type `type_id`, for a log line.
    pub fn component_name(&self, type_id: TypeId) -> Option<String> {
        self.registry
            .iter()
            .find(|r| r.type_id() == type_id)
            .map(|r| r.name().to_string())
    }

    /// Where `entity`'s origin is in world space.
    pub fn position_of(&self, entity: Entity) -> Option<[f32; 3]> {
        self.app
            .world
            .get_static::<GlobalTransform>(entity)
            .map(|g| [g.0.translation.x, g.0.translation.y, g.0.translation.z])
    }

    /// Writes the number at `path` of `entity`'s component registered as
    /// `component`: what a field of the inspector does. A component that is
    /// switched off takes the value and stays off. `false` if the entity or
    /// the component is gone, or the value does not fit; nothing changes then.
    pub fn set_number(&mut self, entity: Entity, component: &str, path: &str, value: f64) -> bool {
        self.touched();
        self.physics_stale = true;
        self.app
            .world
            .set_reflected_path(&self.registry, entity, component, path, Value::Float(value))
            .is_ok()
    }

    /// The inspector's rows for `entity`: each registered component and its
    /// fields, read through reflection.
    pub fn inspect(&self, entity: Entity) -> Vec<Row> {
        let world = &self.app.world;
        let root = mid_prefab::instance_root(world, entity);
        let mut kept = self.compared.borrow_mut();
        if let Some(root) = root {
            if kept.as_ref().map(|(of, _)| *of) != Some(root) {
                *kept = Some((root, mid_prefab::changes(world, root).ok()));
            }
        }
        let changes = root
            .and(kept.as_ref())
            .and_then(|(_, changes)| changes.as_ref());
        inspect::rows(world, &self.registry, entity, changes)
    }

    /// Forgets the kept comparison: something may have changed the world.
    fn touched(&mut self) {
        *self.compared.get_mut() = None;
    }

    /// Starts playing: keeps the world's state so [`Self::exit_play`] can put
    /// it back, and restarts the clock. Does nothing if already playing.
    pub fn enter_play(&mut self) {
        self.touched();
        if self.snapshot.is_some() {
            return;
        }
        self.refresh();
        self.snapshot = Some(self.capture());
        let world = &mut self.app.world;
        world.insert_resource(Clock::new());
        world.insert_resource(PlayTime(0.0));
        self.physics = None;
        self.physics_stale = true;
    }

    /// Runs one frame of play of `dt` seconds. Does nothing unless playing.
    pub fn step(&mut self, dt: f32) {
        if self.snapshot.is_none() {
            return;
        }
        // What moves while playing is compared a few times a second rather
        // than every frame.
        self.compared_for += dt;
        if self.compared_for >= COMPARE_EVERY {
            self.compared_for = 0.0;
            self.touched();
        }
        if std::mem::take(&mut self.physics_stale) {
            // What was edited or added has to be composed before it is read.
            self.refresh();
            let carried = self
                .physics
                .as_ref()
                .map(Physics::motion)
                .unwrap_or_default();
            self.physics = Some(Physics::new(&self.app.world, &carried));
        }
        // Before the frame, which composes where the bodies got to.
        if let Some(physics) = &mut self.physics {
            physics.advance(dt, &mut self.app.world);
        }
        self.app.update_with(Duration::from_secs_f32(dt));
        // The app's PostUpdate composed the transforms, so they are right up
        // to now; the boxes and rows are built at the next refresh from what
        // the frame stamped.
        self.composed.update(&self.app.world);
        self.app.world.increment_change_tick();
    }

    /// Stops playing and puts the world back as it was when play began.
    /// `None` if the world was not playing.
    pub fn exit_play(&mut self) -> Option<RestoreReport> {
        self.touched();
        let snapshot = self.snapshot.take()?;
        self.physics = None;
        let report = self.restore(snapshot);
        self.app.world.insert_resource(PlayTime(0.0));
        // The restore rewrites the scene wholesale (spawns, despawns, every
        // component put back): not worth asking the stamps.
        self.rebuild_all = true;
        self.refresh();
        Some(report)
    }

    /// The components the snapshot keeps: every registered component that is
    /// not derived from others.
    fn capturable(&self) -> Vec<(&str, &ReflectComponent)> {
        self.registry
            .iter()
            .filter(|r| !DERIVED.contains(&r.name()))
            .filter_map(|r| r.data::<ReflectComponent>().map(|d| (r.name(), d)))
            .collect()
    }

    /// The registered components whose type can be switched off, by name.
    fn toggleable(&self) -> Vec<(String, TypeId)> {
        self.registry
            .iter()
            .filter(|r| r.data::<ReflectComponent>().is_some())
            .filter(|r| self.app.world.is_toggleable_type(r.type_id()))
            .map(|r| (r.name().to_string(), r.type_id()))
            .collect()
    }

    fn capture(&self) -> Snapshot {
        let world = &self.app.world;
        let capturable = self.capturable();
        let toggleable = self.toggleable();
        let mut entities = Vec::with_capacity(world.entity_count());
        for entity in world.entities() {
            let mut components = Vec::new();
            for (name, data) in &capturable {
                if let Some(value) = data.get(world, entity) {
                    components.push((name.to_string(), value));
                }
            }
            let off = toggleable
                .iter()
                .filter(|(_, type_id)| {
                    world.is_component_enabled_by_type(entity, *type_id) == Some(false)
                })
                .map(|(name, _)| name.clone())
                .collect();
            entities.push(Saved {
                entity,
                components,
                had_global: world.has_static::<GlobalTransform>(entity),
                had_global_lwc: world.has_static::<GlobalTransformLWC>(entity),
                left_alone: Vec::new(),
                off,
            });
        }
        Snapshot { entities }
    }

    fn restore(&mut self, snapshot: Snapshot) -> RestoreReport {
        let capturable: Vec<(String, ReflectComponent)> = self
            .capturable()
            .into_iter()
            .map(|(n, d)| (n.to_string(), d.clone()))
            .collect();
        let find = |name: &str| capturable.iter().find(|(n, _)| n == name).map(|(_, d)| d);
        let toggleable = self.toggleable();
        let schema = EntitySchema::new(&self.registry);
        let world = &mut self.app.world;
        let mut report = RestoreReport::default();
        let mut entities = snapshot.entities;

        // What play spawned is listed now and despawned after the revived
        // entities exist, so that no handle below can be mistaken for one.
        let kept: HashSet<Entity> = entities.iter().map(|s| s.entity).collect();
        let extras: Vec<Entity> = world.entities().filter(|e| !kept.contains(e)).collect();

        // Entities play despawned come back, under new handles. Despawning
        // takes the whole subtree, so a child can be among them without
        // having been despawned itself. Nothing is put on them yet.
        //
        // The hierarchy lists roots by entity index, so the new handles are
        // matched to the old ones in index order: a root that was first stays
        // first among them. Slots are reused most recently freed first, so
        // when play spawned nothing of its own the new handles take exactly
        // the old slots and the whole order is as it was.
        let lost: Vec<Entity> = entities
            .iter()
            .map(|s| s.entity)
            .filter(|e| !world.is_alive(*e))
            .collect();
        let mut fresh: Vec<Entity> = lost.iter().map(|_| world.spawn()).collect();
        fresh.sort_by_key(|e| e.index());
        let mut old_in_order = lost;
        old_in_order.sort_by_key(|e| e.index());
        let mut moved = EntityMap::new(Outside::Keep);
        for (old, new) in old_in_order.into_iter().zip(fresh) {
            moved.insert(old, new);
        }
        report.revived = moved.iter().collect();

        for entity in extras {
            if world.despawn(entity) {
                report.removed += 1;
            }
        }

        // Every handle in the snapshot that names a revived entity is out of
        // date, in the revived entities' own components and in the ones that
        // are still alive (a link to the entity, the hierarchy's `ChildOf` and
        // `Children`). A handle to any other entity is as it was.
        if !moved.is_empty() {
            for saved in &mut entities {
                for (name, value) in &mut saved.components {
                    if !schema.holds_entities(name) {
                        continue;
                    }
                    // On an error the value may be half changed, so the
                    // change is made on a copy.
                    let mut mapped = value.clone();
                    match schema.map_named(name, &mut mapped, &mut moved) {
                        Ok(()) => *value = mapped,
                        Err(_) => {
                            report.failed += 1;
                            saved.left_alone.push(name.clone());
                        }
                    }
                }
            }
        }
        let now = |old: Entity| moved.get(old).unwrap_or(old);

        // Detach everything first: parents are put back one at a time below,
        // and a half-restored hierarchy could otherwise look like a cycle.
        for saved in &entities {
            world.remove_parent(now(saved.entity));
        }

        // Takes off what `entity` carries that the snapshot does not.
        let remove_unsaved =
            |world: &mut World, saved: &Saved, entity: Entity, report: &mut RestoreReport| {
                for (name, data) in &capturable {
                    if name == CHILD_OF || name == CHILDREN {
                        continue;
                    }
                    if !saved.components.iter().any(|(n, _)| n == name)
                        && data.contains(world, entity)
                        && data.remove(world, entity).is_err()
                    {
                        report.failed += 1;
                    }
                }
            };

        // Everything else goes back to its value, and what play added goes.
        for saved in &entities {
            let entity = now(saved.entity);
            report.restored += 1;
            if moved.contains(saved.entity) {
                if saved.had_global {
                    world.insert_static(entity, GlobalTransform::IDENTITY);
                }
                if saved.had_global_lwc {
                    world.insert_static(entity, GlobalTransformLWC::IDENTITY);
                }
            }
            remove_unsaved(world, saved, entity, &mut report);
            for (name, value) in &saved.components {
                if name == CHILD_OF || name == CHILDREN || saved.left_alone.contains(name) {
                    continue;
                }
                let Some(data) = find(name) else {
                    continue;
                };
                if data.insert(world, entity, value).is_err() {
                    report.failed += 1;
                }
            }
            // Putting a component back can fill in what it requires
            // (`mid_ecs::required`); the entity gets only what it held.
            remove_unsaved(world, saved, entity, &mut report);
            // The values are back; now the switches. A component that was off
            // goes off again, and one that play switched off comes back on.
            // (Writing a value does not change which it is.)
            for (name, type_id) in &toggleable {
                if saved.left_alone.contains(name)
                    || !saved.components.iter().any(|(n, _)| n == name)
                {
                    continue;
                }
                let on = !saved.off.contains(name);
                if world
                    .set_component_enabled_by_type(entity, *type_id, on)
                    .is_err()
                {
                    report.failed += 1;
                }
            }
        }

        // Parents, child by child in each parent's own order. The values are
        // the remapped ones, so they name the entities as they are now.
        if let Some(child_of) = find(CHILD_OF) {
            for saved in &entities {
                let Some((_, Value::List(children))) =
                    saved.components.iter().find(|(n, _)| n == CHILDREN)
                else {
                    continue;
                };
                // `saved.entity` is the old handle; the parent value is the
                // handle it has now.
                let parent = now(saved.entity);
                let parent_value = Value::from_u64(parent.as_ffi());
                for child in children {
                    let alive = child
                        .as_u64()
                        .map(Entity::from_ffi)
                        .is_some_and(|c| world.is_alive(c));
                    if !alive || !world.is_alive(parent) {
                        report.failed += 1;
                        continue;
                    }
                    let child = Entity::from_ffi(child.as_u64().unwrap_or_default());
                    if child_of.insert(world, child, &parent_value).is_err() {
                        report.failed += 1;
                    }
                }
            }
        }
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mid_ecs::reflect::register_component;
    use mid_reflect::impl_reflect_newtype;

    /// A component that holds an entity, to see what the restore does to a
    /// reference to an entity that was despawned.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Link(Entity);
    impl_reflect_newtype!("test::Link" => Link(Entity));

    fn world_with_links(count: usize) -> EditorWorld {
        let mut w = EditorWorld::demo(count);
        register_component::<Link>(&mut w.registry).unwrap();
        w
    }

    /// Every entity's name, composed position and parent's name, in name
    /// order, so that two worlds compare equal when they hold the same scene
    /// under different handles.
    fn by_name(w: &EditorWorld) -> Vec<(String, Option<[f32; 3]>, Option<String>)> {
        let mut all: Vec<_> = w
            .world()
            .entities()
            .map(|e| {
                (
                    w.name_of(e),
                    w.position_of(e),
                    w.world().parent(e).map(|p| w.name_of(p)),
                )
            })
            .collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        all
    }

    fn names(w: &EditorWorld, first: usize, count: usize) -> Vec<(String, usize)> {
        let mut rows = Vec::new();
        w.hierarchy_rows(first, count, &mut rows);
        rows.iter()
            .map(|r| (w.name_of(r.entity), r.depth))
            .collect()
    }

    fn rest_positions(w: &EditorWorld) -> Vec<(Entity, [f32; 3])> {
        let mut v: Vec<(Entity, [f32; 3])> = w
            .drawables()
            .iter()
            .map(|d| (d.entity, d.center()))
            .collect();
        v.sort_by_key(|(e, _)| e.as_ffi());
        v
    }

    #[test]
    fn a_demo_world_has_a_box_and_a_row_per_cube() {
        let w = EditorWorld::demo(12);
        assert_eq!(w.box_count(), 12);
        assert_eq!(w.row_count(), 12);
        assert!(!w.is_playing());
        assert_eq!(w.play_time(), 0.0);
    }

    #[test]
    fn an_empty_world_has_nothing_to_draw_or_list() {
        let w = EditorWorld::demo(0);
        assert_eq!((w.box_count(), w.row_count()), (0, 0));
        let mut rows = Vec::new();
        w.hierarchy_rows(0, 10, &mut rows);
        assert!(rows.is_empty());
    }

    #[test]
    fn hierarchy_rows_are_in_tree_order_with_depths() {
        let w = EditorWorld::demo(6);
        assert_eq!(
            names(&w, 0, 10),
            vec![
                ("Cube".to_string(), 0),
                ("Cube.001".to_string(), 1),
                ("Cube.002".to_string(), 1),
                ("Cube.003".to_string(), 2),
                ("Cube.004".to_string(), 0),
                ("Cube.005".to_string(), 0),
            ]
        );
    }

    #[test]
    fn roots_are_listed_by_slot_so_a_reused_slot_keeps_its_place() {
        let mut w = EditorWorld::demo(6);
        let four = w.find("Cube.004").unwrap();
        w.world_mut().despawn(four);
        let fresh = w.world_mut().spawn();
        assert_eq!(fresh.index(), four.index(), "the freed slot is reused");
        assert_ne!(fresh, four);
        w.world_mut().set_name(fresh, "Fresh").unwrap();
        w.refresh();
        let rows: Vec<String> = names(&w, 0, 10).into_iter().map(|r| r.0).collect();
        assert_eq!(
            rows,
            ["Cube", "Cube.001", "Cube.002", "Cube.003", "Fresh", "Cube.005"]
        );
    }

    #[test]
    fn hierarchy_rows_page_from_any_row() {
        let w = EditorWorld::demo(6);
        assert_eq!(
            names(&w, 3, 2),
            vec![("Cube.003".to_string(), 2), ("Cube.004".to_string(), 0)]
        );
        assert_eq!(names(&w, 5, 10).len(), 1);
        assert!(names(&w, 6, 10).is_empty());
        assert!(names(&w, 0, 0).is_empty());
        let mut rows = vec![HierarchyRow {
            entity: w.find("Cube").unwrap(),
            depth: 9,
            has_children: false,
            collapsed: false,
            disabled: false,
        }];
        w.hierarchy_rows(100, 5, &mut rows);
        assert!(
            rows.is_empty(),
            "the buffer is cleared even when nothing fits"
        );
    }

    #[test]
    fn composed_positions_match_the_grid_and_drawables_carry_them() {
        let w = EditorWorld::demo(4);
        let p = w.position_of(w.find("Cube.003").unwrap()).unwrap();
        assert_eq!(p, [1.25, 0.5, 1.25]);
        let d = w
            .drawables()
            .iter()
            .find(|d| d.entity == w.find("Cube.003").unwrap())
            .unwrap();
        assert_eq!(d.center(), p);
        assert_eq!(d.ext, [0.5, 0.5, 0.5]);
        assert_eq!(d.radius(), 0.5);
    }

    #[test]
    fn corners_are_eight_distinct_points_one_unit_apart_along_edges() {
        let w = EditorWorld::demo(1);
        let d = w.drawables()[0];
        let c = d.corners();
        for (i, a) in c.iter().enumerate() {
            for b in &c[i + 1..] {
                assert_ne!(a, b);
            }
        }
        for (a, b) in crate::scene::EDGES {
            let len = ((c[a][0] - c[b][0]).powi(2)
                + (c[a][1] - c[b][1]).powi(2)
                + (c[a][2] - c[b][2]).powi(2))
            .sqrt();
            assert!((len - 1.0).abs() < 1e-5, "edge {a}-{b} has length {len}");
        }
    }

    #[test]
    fn a_scaled_and_turned_entity_has_scaled_extents_and_corners() {
        let mut w = EditorWorld::demo(1);
        let e = w.find("Cube").unwrap();
        let world = w.world_mut();
        let local = world.get_static_mut::<LocalTransform>(e).unwrap();
        local.scale = Vec3::new(2.0, 1.0, 3.0);
        local.rotation =
            Quat::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), std::f32::consts::FRAC_PI_2);
        w.refresh();
        let d = w.drawables()[0];
        assert!((d.ext[0] - 1.0).abs() < 1e-5);
        assert!((d.ext[2] - 1.5).abs() < 1e-5);
        assert!((d.radius() - 1.5).abs() < 1e-5);
        let c = d.corners();
        let (min_x, max_x) = c.iter().fold((f32::MAX, f32::MIN), |(lo, hi), p| {
            (lo.min(p[0]), hi.max(p[0]))
        });
        // Turned a quarter, the z extent (3) lies along x.
        assert!((max_x - min_x - 3.0).abs() < 1e-4, "{min_x} {max_x}");
    }

    #[test]
    fn changing_the_world_refreshes_the_boxes_and_rows() {
        let mut w = EditorWorld::demo(3);
        let e = w.find("Cube.001").unwrap();
        w.world_mut().despawn(e);
        w.refresh();
        assert_eq!(w.box_count(), 2);
        assert_eq!(w.row_count(), 2);
        assert!(w.find("Cube.001").is_none());
    }

    fn shown(w: &EditorWorld) -> Vec<String> {
        let mut rows = Vec::new();
        w.hierarchy_rows(0, usize::MAX, &mut rows);
        assert_eq!(rows.len(), w.row_count());
        rows.iter().map(|r| w.name_of(r.entity)).collect()
    }

    #[test]
    fn closing_a_row_takes_its_subtree_off_the_rows_and_opening_puts_it_back() {
        let mut w = EditorWorld::demo(12);
        let all = shown(&w);
        let mut rows = Vec::new();
        w.hierarchy_rows(0, 1, &mut rows);
        assert!(rows[0].has_children && !rows[0].collapsed);
        let top = rows[0].entity;
        w.toggle_collapsed(top);
        let shut = shown(&w);
        assert!(shut.len() < all.len());
        assert_eq!(shut[0], all[0]);
        assert!(!shut.contains(&"Cube.001".to_string()));
        assert_eq!(w.entity_count(), 12, "they are only not shown");
        // Paging agrees with the whole list.
        w.hierarchy_rows(1, 2, &mut rows);
        let page: Vec<String> = rows.iter().map(|r| w.name_of(r.entity)).collect();
        assert_eq!(page, shut[1..3]);
        // Opening what is above an entity brings it back.
        let child = w.find("Cube.001").unwrap();
        assert_eq!(w.row_of(child), None);
        w.reveal(child);
        assert_eq!(w.row_of(child), Some(1));
        assert_eq!(shown(&w), all);
    }

    #[test]
    fn a_leaf_cannot_be_closed() {
        let mut w = EditorWorld::demo(1);
        let only = w.find("Cube").unwrap();
        w.toggle_collapsed(only);
        let mut rows = Vec::new();
        w.hierarchy_rows(0, 1, &mut rows);
        assert!(!rows[0].collapsed && !rows[0].has_children);
    }

    #[test]
    fn added_entities_are_named_apart_drawn_if_they_are_cubes_and_shown() {
        let mut w = EditorWorld::demo(12);
        let cube = w.add(NewShape::Cube, None, [0.0, 2.0, 0.0]);
        assert_eq!(w.name_of(cube), "Cube.012");
        assert_eq!((w.entity_count(), w.box_count()), (13, 13));
        let parent = w.find("Cube").unwrap();
        w.toggle_collapsed(parent);
        let empty = w.add(NewShape::Empty, Some(parent), [0.0; 3]);
        assert_eq!(w.name_of(empty), "Empty");
        assert_eq!(w.world().parent(empty), Some(parent));
        assert!(w.row_of(empty).is_some(), "its parent was opened for it");
        assert_eq!((w.entity_count(), w.box_count()), (14, 13));
        let second = w.add(NewShape::Empty, None, [0.0; 3]);
        assert_eq!(w.name_of(second), "Empty.001");
    }

    #[test]
    fn spheres_and_capsules_are_drawn_follow_edits_and_switch_off() {
        let mut w = EditorWorld::demo(1);
        let ball = w.add(NewShape::Sphere, None, [0.0, 2.0, 0.0]);
        let pill = w.add(NewShape::Capsule, None, [0.0, 2.0, 0.0]);
        assert_eq!(
            (w.name_of(ball), w.name_of(pill)),
            ("Sphere".into(), "Capsule".into())
        );
        let kind =
            |w: &EditorWorld, e| w.drawables().iter().find(|d| d.entity == e).map(|d| d.kind);
        assert_eq!(kind(&w, ball), Some(Kind::Sphere { radius: 0.5 }));
        assert!(w.set_number(ball, "mid_editor::SphereShape", "radius", 2.0));
        assert!(w.set_number(pill, "mid_editor::CapsuleShape", "half_height", 3.0));
        w.refresh();
        assert_eq!(kind(&w, ball), Some(Kind::Sphere { radius: 2.0 }));
        let tall = w.drawables().iter().find(|d| d.entity == pill).unwrap();
        assert_eq!(tall.half, [0.35, 3.35, 0.35]);
        w.set_component_enabled(ball, std::any::TypeId::of::<SphereShape>(), false)
            .expect("a sphere can be switched off");
        w.refresh();
        assert_eq!(kind(&w, ball), None);
    }

    fn height(w: &EditorWorld, e: Entity) -> f32 {
        w.position_of(e).unwrap()[1]
    }

    fn play(w: &mut EditorWorld, seconds: f32) {
        for _ in 0..(seconds * 60.0) as u32 {
            w.step(1.0 / 60.0);
            w.refresh();
        }
    }

    #[test]
    fn added_shapes_fall_onto_the_ground_in_play_and_go_back_after() {
        let mut w = EditorWorld::demo(12);
        let cubes: Vec<_> = ["Cube", "Cube.005"]
            .iter()
            .map(|n| w.find(n).unwrap())
            .collect();
        // Apart from each other and from the demo's cubes.
        let ball = w.add(NewShape::Sphere, None, [20.0, 3.0, 0.0]);
        let pill = w.add(NewShape::Capsule, None, [25.0, 3.0, 0.0]);
        let block = w.add(NewShape::Cube, None, [30.0, 3.0, 0.0]);
        let empty = w.add(NewShape::Empty, None, [35.0, 3.0, 0.0]);
        let started: Vec<[f32; 3]> = [ball, pill, block, empty]
            .iter()
            .map(|&e| w.position_of(e).unwrap())
            .collect();
        play(&mut w, 0.5);
        assert_eq!(height(&w, ball), 3.0, "nothing falls outside play");
        w.enter_play();
        play(&mut w, 0.5);
        assert!(
            (1.4..2.2).contains(&height(&w, ball)),
            "{}",
            height(&w, ball)
        );
        play(&mut w, 4.0);
        for (e, rest) in [(ball, 0.5), (pill, 0.85), (block, 0.5), (empty, 3.0)] {
            assert!(
                (height(&w, e) - rest).abs() < 0.06,
                "{}: {} for {rest}",
                w.name_of(e),
                height(&w, e)
            );
        }
        // Bob moves the demo's cubes as before: they are not bodies.
        for &c in &cubes {
            assert!(height(&w, c).abs() < 3.0);
        }
        w.exit_play();
        let after: Vec<[f32; 3]> = [ball, pill, block, empty]
            .iter()
            .map(|&e| w.position_of(e).unwrap())
            .collect();
        assert_eq!(after, started);
    }

    #[test]
    fn a_shape_with_its_body_switched_off_is_a_fixed_obstacle() {
        let mut w = EditorWorld::demo(1);
        let shelf = w.add(NewShape::Cube, None, [10.0, 2.0, 0.0]);
        let ball = w.add(NewShape::Sphere, None, [0.0; 3]);
        assert!(w.set_number(ball, "mid_ecs::LocalTransform", "translation.x", 10.0));
        assert!(w.set_number(ball, "mid_ecs::LocalTransform", "translation.y", 5.0));
        w.set_component_enabled(shelf, TypeId::of::<PhysicsBody>(), false)
            .expect("a body can be switched off");
        w.enter_play();
        play(&mut w, 4.0);
        assert_eq!(height(&w, shelf), 2.0);
        assert!(
            (height(&w, ball) - 3.0).abs() < 0.06,
            "{}",
            height(&w, ball)
        );
        // Deleting what holds it up lets it go on, mid play.
        assert!(w.delete(shelf));
        play(&mut w, 4.0);
        assert!(
            (height(&w, ball) - 0.5).abs() < 0.06,
            "{}",
            height(&w, ball)
        );
    }

    #[test]
    fn a_body_edited_in_play_carries_on_from_where_it_was_put() {
        let mut w = EditorWorld::demo(1);
        let ball = w.add(NewShape::Sphere, None, [10.0, 0.5, 0.0]);
        w.enter_play();
        play(&mut w, 1.0);
        assert!(w.set_number(ball, "mid_ecs::LocalTransform", "translation.y", 6.0));
        w.refresh();
        play(&mut w, 0.2);
        assert!(
            (5.0..6.0).contains(&height(&w, ball)),
            "{}",
            height(&w, ball)
        );
        // No number can stop the simulation.
        for (component, path) in [("mass", f64::NAN), ("bounce", 9.0), ("mass", -3.0)] {
            w.set_number(ball, "mid_editor::PhysicsBody", component, path);
            play(&mut w, 0.1);
        }
        play(&mut w, 3.0);
        assert!(height(&w, ball).is_finite() && height(&w, ball) > -0.1);
    }

    #[test]
    fn switching_a_body_or_its_entity_off_in_play_stops_it_there() {
        let mut w = EditorWorld::demo(1);
        let held = w.add(NewShape::Sphere, None, [10.0, 8.0, 0.0]);
        let gone = w.add(NewShape::Cube, None, [20.0, 8.0, 0.0]);
        w.enter_play();
        play(&mut w, 0.5);
        w.set_component_enabled(held, TypeId::of::<PhysicsBody>(), false)
            .expect("a body can be switched off");
        w.set_disabled(gone, true);
        let (at, then) = (height(&w, held), height(&w, gone));
        play(&mut w, 1.0);
        assert!(at < 8.0 && at > 0.6, "{at}");
        assert_eq!((height(&w, held), height(&w, gone)), (at, then));
        // Back on, it falls again.
        w.set_component_enabled(held, TypeId::of::<PhysicsBody>(), true)
            .expect("a body can be switched on");
        play(&mut w, 3.0);
        assert!(
            (height(&w, held) - 0.5).abs() < 0.06,
            "{}",
            height(&w, held)
        );
    }

    #[test]
    fn a_child_shape_rides_with_its_parent_and_is_no_body() {
        let mut w = EditorWorld::demo(1);
        let block = w.add(NewShape::Cube, None, [10.0, 4.0, 0.0]);
        let child = w.add(NewShape::Sphere, Some(block), [0.0; 3]);
        let apart = height(&w, child) - height(&w, block);
        w.enter_play();
        play(&mut w, 3.0);
        assert!(height(&w, block) < 1.0);
        assert!((height(&w, child) - height(&w, block) - apart).abs() < 0.05);
    }

    #[test]
    fn deleting_takes_the_subtree_and_its_boxes() {
        let mut w = EditorWorld::demo(12);
        let top = w.find("Cube").unwrap();
        let child = w.find("Cube.001").unwrap();
        w.toggle_collapsed(top);
        assert!(w.delete(top));
        assert!(!w.delete(top) && !w.delete(child));
        assert!(w.entity_count() < 12);
        assert_eq!(w.box_count(), w.entity_count());
        assert_eq!(shown(&w).len(), w.entity_count());
    }

    #[test]
    fn play_undoes_what_was_added_and_deleted_in_it() {
        let mut w = EditorWorld::demo(12);
        w.enter_play();
        w.add(NewShape::Cube, None, [0.0; 3]);
        let gone = w.find("Cube.002").unwrap();
        w.delete(gone);
        w.exit_play();
        assert_eq!((w.entity_count(), w.box_count()), (12, 12));
        assert!(w.find("Cube.002").is_some());
        assert!(w.find("Cube.012").is_none());
    }

    #[test]
    fn refresh_without_changes_keeps_the_same_boxes() {
        let mut w = EditorWorld::demo(5);
        let before = w.drawables().to_vec();
        w.refresh();
        assert_eq!(w.drawables(), &before[..]);
    }

    #[test]
    fn names_fall_back_to_the_entity_number() {
        let mut w = EditorWorld::demo(0);
        let e = w.world_mut().spawn();
        assert!(w.name_of(e).starts_with("Entity "));
    }

    // ── play mode ──────────────────────────────────────────────────────

    #[test]
    fn stepping_moves_the_bobbing_entities_and_the_children_follow_their_parent() {
        let mut w = EditorWorld::demo(6);
        let rest = rest_positions(&w);
        w.enter_play();
        assert!(w.is_playing());
        for _ in 0..30 {
            w.step(1.0 / 60.0);
        }
        w.refresh();
        let moved = rest_positions(&w);
        assert_ne!(rest, moved);
        assert!(w.play_time() > 0.4);
        // Cube.001 is a child of Cube: it keeps its offset from the parent's
        // origin, so it is never farther than that offset plus its own bob.
        let parent = w.position_of(w.find("Cube").unwrap()).unwrap();
        let child = w.position_of(w.find("Cube.001").unwrap()).unwrap();
        let rest_offset = ((2.5f32).powi(2)).sqrt();
        let dist = ((parent[0] - child[0]).powi(2)
            + (parent[1] - child[1]).powi(2)
            + (parent[2] - child[2]).powi(2))
        .sqrt();
        assert!((dist - rest_offset).abs() < 0.7, "child {dist} from parent");
    }

    #[test]
    fn step_does_nothing_unless_playing() {
        let mut w = EditorWorld::demo(4);
        let rest = rest_positions(&w);
        w.step(0.5);
        w.refresh();
        assert_eq!(rest_positions(&w), rest);
        assert_eq!(w.play_time(), 0.0);
    }

    #[test]
    fn exit_play_puts_every_position_and_rotation_back() {
        let mut w = EditorWorld::demo(8);
        let before = w.drawables().to_vec();
        w.enter_play();
        for _ in 0..90 {
            w.step(1.0 / 60.0);
        }
        let report = w.exit_play().unwrap();
        assert_eq!(report.restored, 8);
        assert_eq!(
            (report.removed, report.revived.len(), report.failed),
            (0, 0, 0)
        );
        assert!(!w.is_playing());
        assert_eq!(w.play_time(), 0.0);
        let mut after = w.drawables().to_vec();
        let mut expected = before;
        after.sort_by_key(|d| d.entity.as_ffi());
        expected.sort_by_key(|d| d.entity.as_ffi());
        assert_eq!(after, expected);
    }

    #[test]
    fn entering_play_twice_keeps_the_first_snapshot() {
        let mut w = EditorWorld::demo(4);
        let before = rest_positions(&w);
        w.enter_play();
        for _ in 0..30 {
            w.step(1.0 / 60.0);
        }
        w.enter_play();
        w.exit_play().unwrap();
        assert_eq!(rest_positions(&w), before);
        assert!(w.exit_play().is_none(), "not playing any more");
    }

    #[test]
    fn restart_play_starts_from_time_zero() {
        let mut w = EditorWorld::demo(2);
        w.enter_play();
        w.step(0.5);
        assert!(w.play_time() > 0.4);
        w.exit_play();
        w.enter_play();
        assert_eq!(w.play_time(), 0.0);
    }

    #[test]
    fn exit_play_despawns_what_play_spawned() {
        let mut w = EditorWorld::demo(3);
        w.enter_play();
        let extra = w.world_mut().spawn();
        let kid = w.world_mut().spawn();
        w.world_mut().set_parent(kid, extra).unwrap();
        w.step(0.1);
        let report = w.exit_play().unwrap();
        assert_eq!(report.removed, 2);
        assert_eq!(w.world().entity_count(), 3);
        assert!(!w.world().is_alive(extra));
        assert!(!w.world().is_alive(kid));
    }

    #[test]
    fn exit_play_undoes_edits_to_components_added_and_removed_during_play() {
        let mut w = EditorWorld::demo(3);
        let e = w.find("Cube.002").unwrap();
        w.enter_play();
        {
            let world = w.world_mut();
            world.remove_static::<Bob>(e);
            world.remove_static::<BoxShape>(e);
            world.set_name(e, "renamed").unwrap();
        }
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        assert!(w.world().has_static::<Bob>(e));
        assert!(w.world().has_static::<BoxShape>(e));
        assert_eq!(w.name_of(e), "Cube.002");
    }

    #[test]
    fn exit_play_removes_a_component_that_play_added() {
        let mut w = EditorWorld::demo(2);
        let e = w.find("Cube.001").unwrap();
        w.world_mut().remove_static::<Bob>(e);
        w.enter_play();
        w.world_mut().insert_static(
            e,
            Bob {
                base_y: 0.0,
                phase: 0.0,
            },
        );
        assert!(w.world().has_static::<Bob>(e));
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        assert!(
            !w.world().has_static::<Bob>(e),
            "play gave it a Bob; edit takes it back"
        );
    }

    #[test]
    fn exit_play_restores_the_hierarchy_even_when_play_reparented_it() {
        let mut w = EditorWorld::demo(6);
        let rows_before = names(&w, 0, 10);
        let root = w.find("Cube").unwrap();
        let two = w.find("Cube.002").unwrap();
        let four = w.find("Cube.004").unwrap();
        w.enter_play();
        {
            let world = w.world_mut();
            // Swap a parent and child: root under Cube.002 is a cycle, so
            // first free Cube.002, then hang the old root under it.
            world.remove_parent(two);
            world.set_parent(root, two).unwrap();
            world.set_parent(four, root).unwrap();
        }
        w.refresh();
        assert_ne!(names(&w, 0, 10), rows_before);
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        assert_eq!(names(&w, 0, 10), rows_before);
        assert_eq!(w.world().parent(two), Some(root));
        assert_eq!(w.world().parent(four), None);
    }

    #[test]
    fn a_child_despawned_during_play_is_revived_under_a_new_handle() {
        let mut w = EditorWorld::demo(4);
        let before = by_name(&w);
        let three = w.find("Cube.003").unwrap();
        w.enter_play();
        w.world_mut().despawn(three);
        let report = w.exit_play().unwrap();
        assert_eq!(report.restored, 4);
        assert_eq!((report.removed, report.failed), (0, 0));
        assert_eq!(report.revived.len(), 1);
        let (old, new) = report.revived[0];
        assert_eq!(old, three);
        assert_ne!(new, three, "a handle names one entity only");
        assert!(!w.world().is_alive(three));
        assert!(w.world().is_alive(new));
        assert_eq!(report.new_id_of(three), Some(new));
        assert_eq!(w.find("Cube.003"), Some(new));
        assert_eq!(
            by_name(&w),
            before,
            "name, place and parent are as they were"
        );
        assert_eq!(w.box_count(), 4);
        assert_eq!(w.row_count(), 4);
    }

    #[test]
    fn new_id_of_knows_only_the_revived() {
        let mut w = EditorWorld::demo(4);
        let three = w.find("Cube.003").unwrap();
        let one = w.find("Cube.001").unwrap();
        w.enter_play();
        w.world_mut().despawn(three);
        let report = w.exit_play().unwrap();
        assert!(report.new_id_of(three).is_some());
        assert_eq!(report.new_id_of(one), None, "alive all along");
        assert_eq!(report.new_id_of(Entity::dead()), None);
    }

    #[test]
    fn a_despawned_subtree_comes_back_whole_and_in_child_order() {
        let mut w = EditorWorld::demo(6);
        let before = by_name(&w);
        let rows_before = names(&w, 0, 10);
        let root = w.find("Cube").unwrap();
        w.enter_play();
        // Cube has Cube.001 and Cube.002, which has Cube.003: four entities.
        w.world_mut().despawn(root);
        assert_eq!(w.world().entity_count(), 2);
        let report = w.exit_play().unwrap();
        assert_eq!(report.restored, 6);
        assert_eq!(report.revived.len(), 4);
        assert_eq!((report.removed, report.failed), (0, 0));
        assert_eq!(by_name(&w), before);
        assert_eq!(
            names(&w, 0, 10),
            rows_before,
            "same rows, same depths, same order"
        );
    }

    #[test]
    fn the_children_of_a_revived_parent_are_under_the_new_handle() {
        let mut w = EditorWorld::demo(4);
        let root = w.find("Cube").unwrap();
        w.enter_play();
        w.world_mut().despawn(root);
        let report = w.exit_play().unwrap();
        let new_root = report.new_id_of(root).unwrap();
        let kids: Vec<String> = w
            .world()
            .children(new_root)
            .iter()
            .map(|c| w.name_of(*c))
            .collect();
        assert_eq!(kids, ["Cube.001", "Cube.002"]);
        for c in w.world().children(new_root) {
            assert_eq!(w.world().parent(*c), Some(new_root));
        }
    }

    #[test]
    fn a_link_from_a_live_entity_to_a_revived_one_follows_it() {
        let mut w = world_with_links(4);
        let holder = w.find("Cube.001").unwrap();
        let target = w.find("Cube.003").unwrap();
        w.world_mut().insert_static(holder, Link(target));
        w.enter_play();
        w.world_mut().despawn(target);
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        let new = report.new_id_of(target).unwrap();
        assert_eq!(w.world().get_static::<Link>(holder), Some(&Link(new)));
    }

    #[test]
    fn links_among_revived_entities_point_at_each_other() {
        let mut w = world_with_links(4);
        let two = w.find("Cube.002").unwrap();
        let three = w.find("Cube.003").unwrap();
        w.world_mut().insert_static(two, Link(three));
        w.world_mut().insert_static(three, Link(two));
        w.enter_play();
        w.world_mut().despawn(two); // takes Cube.003 with it
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        assert_eq!(report.revived.len(), 2);
        let (new_two, new_three) = (
            report.new_id_of(two).unwrap(),
            report.new_id_of(three).unwrap(),
        );
        assert_eq!(
            w.world().get_static::<Link>(new_two),
            Some(&Link(new_three))
        );
        assert_eq!(
            w.world().get_static::<Link>(new_three),
            Some(&Link(new_two))
        );
    }

    #[test]
    fn a_link_from_a_revived_entity_to_one_that_never_died_is_unchanged() {
        let mut w = world_with_links(4);
        let one = w.find("Cube.001").unwrap();
        let three = w.find("Cube.003").unwrap();
        w.world_mut().insert_static(three, Link(one));
        w.enter_play();
        w.world_mut().despawn(three);
        let report = w.exit_play().unwrap();
        let new = report.new_id_of(three).unwrap();
        assert_eq!(w.world().get_static::<Link>(new), Some(&Link(one)));
    }

    /// What [`Link`] is made to require below.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Tag(u32);
    impl_reflect_newtype!("test::Tag" => Tag(u32));

    #[test]
    fn exit_play_does_not_add_back_a_required_component_removed_before_play() {
        let mut w = world_with_links(4);
        register_component::<Tag>(&mut w.registry).unwrap();
        w.world_mut()
            .require_static_with::<Link, Tag>(|| Tag(9))
            .unwrap();
        let one = w.find("Cube.001").unwrap();
        let two = w.find("Cube.002").unwrap();
        let three = w.find("Cube.003").unwrap();
        // `one` and `two` had `Tag` removed; `three` changed its own.
        for e in [one, two, three] {
            w.world_mut().insert_static(e, Link(e));
        }
        w.world_mut().remove_static::<Tag>(one);
        w.world_mut().remove_static::<Tag>(two);
        w.world_mut().insert_static(three, Tag(4));

        w.enter_play();
        // `one` comes back revived; the others are put back where they are.
        w.world_mut().despawn(one);
        w.world_mut().remove_static::<Link>(two);
        w.world_mut().remove_static::<Link>(three);
        w.world_mut().remove_static::<Tag>(three);
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);

        let one = report.new_id_of(one).unwrap();
        for e in [one, two] {
            assert!(w.world().has_static::<Link>(e));
            assert!(!w.world().has_static::<Tag>(e));
        }
        assert!(w.world().has_static::<Link>(three));
        assert_eq!(w.world().get_static::<Tag>(three), Some(&Tag(4)));
    }

    #[test]
    fn a_snapshot_child_taken_down_with_a_spawned_parent_is_revived() {
        let mut w = EditorWorld::demo(4);
        let before = by_name(&w);
        let two = w.find("Cube.002").unwrap();
        w.enter_play();
        {
            // Play hangs Cube.002 (and so Cube.003) under a new entity and
            // then despawns that entity: the despawn takes both with it.
            let world = w.world_mut();
            let extra = world.spawn();
            world.set_parent(two, extra).unwrap();
            world.despawn(extra);
        }
        assert_eq!(w.world().entity_count(), 2);
        let report = w.exit_play().unwrap();
        assert_eq!(report.revived.len(), 2);
        assert_eq!(report.restored, 4);
        assert_eq!(report.failed, 0);
        assert_eq!(
            by_name(&w),
            before,
            "back under Cube, not under the spawned entity"
        );
    }

    // ── disabling ──────────────────────────────────────────────────────

    #[test]
    fn disabling_hides_the_box_and_keeps_the_row() {
        let mut w = EditorWorld::demo(4);
        let before = w.box_count();
        let rows = w.row_count();
        let two = w.find("Cube.002").unwrap();
        assert!(w.set_disabled(two, true));
        w.refresh();
        // Cube.002 and its child Cube.003.
        assert_eq!(w.box_count(), before - 2);
        assert_eq!(w.row_count(), rows, "the hierarchy still lists them");
        assert!(w.set_disabled(two, false));
        w.refresh();
        assert_eq!(w.box_count(), before);
    }

    #[test]
    fn a_row_says_whether_its_entity_is_disabled_through_itself_or_an_ancestor() {
        let mut w = EditorWorld::demo(4);
        let two = w.find("Cube.002").unwrap();
        w.set_disabled(two, true);
        w.refresh();
        let mut rows = Vec::new();
        w.hierarchy_rows(0, 10, &mut rows);
        let flags: Vec<(String, bool)> = rows
            .iter()
            .map(|r| (w.name_of(r.entity), r.disabled))
            .collect();
        assert_eq!(
            flags,
            vec![
                ("Cube".to_string(), false),
                ("Cube.001".to_string(), false),
                ("Cube.002".to_string(), true),
                ("Cube.003".to_string(), true),
            ]
        );
    }

    #[test]
    fn a_disabled_entity_is_still_found_by_name() {
        let mut w = EditorWorld::demo(4);
        let two = w.find("Cube.002").unwrap();
        let three = w.find("Cube.003").unwrap();
        w.set_disabled(two, true);
        assert_eq!(w.find("Cube.002"), Some(two));
        assert_eq!(
            w.find("Cube.003"),
            Some(three),
            "disabled through its parent"
        );
    }

    #[test]
    fn play_does_not_move_a_disabled_entity() {
        let mut w = EditorWorld::demo(6);
        let five = w.find("Cube.005").unwrap();
        let four = w.find("Cube.004").unwrap();
        w.set_disabled(four, true);
        w.refresh();
        let (rest_four, rest_five) = (w.position_of(four), w.position_of(five));
        w.enter_play();
        for _ in 0..20 {
            w.step(0.05);
        }
        assert_eq!(w.position_of(four), rest_four);
        assert_ne!(w.position_of(five), rest_five);
    }

    // ── switching components off ───────────────────────────────────────

    fn bob_type() -> TypeId {
        TypeId::of::<Bob>()
    }

    fn shape_type() -> TypeId {
        TypeId::of::<BoxShape>()
    }

    #[test]
    fn switching_a_boxshape_off_hides_the_box_and_keeps_the_row_and_the_value() {
        let mut w = EditorWorld::demo(4);
        let before = w.box_count();
        let rows = w.row_count();
        let two = w.find("Cube.002").unwrap();
        assert_eq!(w.set_component_enabled(two, shape_type(), false), Ok(true));
        w.refresh();
        assert_eq!(
            w.box_count(),
            before - 1,
            "that cube only: its child keeps its own"
        );
        assert_eq!(w.row_count(), rows);
        assert!(
            w.world().get_static::<BoxShape>(two).is_some(),
            "still held, by handle"
        );
        assert_eq!(w.set_component_enabled(two, shape_type(), false), Ok(false));
        assert_eq!(w.set_component_enabled(two, shape_type(), true), Ok(true));
        w.refresh();
        assert_eq!(w.box_count(), before);
    }

    #[test]
    fn only_the_two_demo_components_can_be_switched() {
        let mut w = EditorWorld::demo(2);
        let one = w.find("Cube.001").unwrap();
        let transform = TypeId::of::<LocalTransform>();
        assert_eq!(
            w.set_component_enabled(one, transform, false),
            Err(ToggleError::NotToggleable)
        );
        assert_eq!(
            w.component_name(bob_type()).as_deref(),
            Some("mid_editor::Bob")
        );
        assert_eq!(w.component_name(TypeId::of::<u8>()), None);
    }

    #[test]
    fn an_inspector_line_says_whether_its_component_is_on() {
        let mut w = EditorWorld::demo(2);
        let one = w.find("Cube.001").unwrap();
        let toggles = |w: &EditorWorld| -> Vec<(String, Option<bool>)> {
            w.inspect(one)
                .into_iter()
                .filter(|r| r.header)
                .map(|r| (r.label, r.toggle.map(|t| t.on)))
                .collect()
        };
        let at_first = toggles(&w);
        assert!(
            at_first.contains(&("Bob".to_string(), Some(true))),
            "{at_first:?}"
        );
        assert!(at_first.contains(&("BoxShape".to_string(), Some(true))));
        assert!(
            at_first.contains(&("LocalTransform".to_string(), None)),
            "a type that was not opted in has no switch"
        );
        w.set_component_enabled(one, bob_type(), false).unwrap();
        let after = toggles(&w);
        assert!(
            after.contains(&("Bob".to_string(), Some(false))),
            "an off component is still listed, as off: {after:?}"
        );
    }

    #[test]
    fn play_does_not_move_a_cube_whose_bob_is_off() {
        let mut w = EditorWorld::demo(6);
        let five = w.find("Cube.005").unwrap();
        let four = w.find("Cube.004").unwrap();
        w.set_component_enabled(four, bob_type(), false).unwrap();
        w.refresh();
        let (rest_four, rest_five) = (w.position_of(four), w.position_of(five));
        w.enter_play();
        for _ in 0..20 {
            w.step(0.05);
        }
        assert_eq!(w.position_of(four), rest_four);
        assert_ne!(w.position_of(five), rest_five);
    }

    #[test]
    fn exit_play_puts_the_switches_back() {
        let mut w = EditorWorld::demo(4);
        let one = w.find("Cube.001").unwrap();
        let two = w.find("Cube.002").unwrap();
        let three = w.find("Cube.003").unwrap();
        w.set_component_enabled(two, shape_type(), false).unwrap();
        w.set_component_enabled(three, bob_type(), false).unwrap();
        w.enter_play();
        // Play flips them: the off ones come on, and others go off.
        w.set_component_enabled(two, shape_type(), true).unwrap();
        w.set_component_enabled(three, bob_type(), true).unwrap();
        w.set_component_enabled(one, bob_type(), false).unwrap();
        w.set_component_enabled(one, shape_type(), false).unwrap();
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        let state = |e: Entity, t: TypeId| w.world().is_component_enabled_by_type(e, t);
        assert_eq!(state(two, shape_type()), Some(false));
        assert_eq!(state(three, bob_type()), Some(false));
        assert_eq!(state(one, bob_type()), Some(true));
        assert_eq!(state(one, shape_type()), Some(true));
        assert_eq!(state(two, bob_type()), Some(true), "never touched");
    }

    #[test]
    fn exit_play_restores_the_value_of_a_component_that_was_off_when_play_changed_it() {
        let mut w = EditorWorld::demo(3);
        let one = w.find("Cube.001").unwrap();
        let original = *w.world().get_static::<Bob>(one).unwrap();
        w.set_component_enabled(one, bob_type(), false).unwrap();
        w.enter_play();
        w.world_mut().get_static_mut::<Bob>(one).unwrap().phase = 99.0;
        w.exit_play().unwrap();
        assert_eq!(*w.world().get_static::<Bob>(one).unwrap(), original);
        assert_eq!(w.world().is_component_enabled::<Bob>(one), Some(false));
    }

    #[test]
    fn exit_play_puts_back_a_switched_off_component_that_play_removed() {
        let mut w = EditorWorld::demo(3);
        let one = w.find("Cube.001").unwrap();
        w.set_component_enabled(one, bob_type(), false).unwrap();
        w.enter_play();
        w.world_mut().remove_static::<Bob>(one);
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        assert!(w.world().get_static::<Bob>(one).is_some());
        assert_eq!(
            w.world().is_component_enabled::<Bob>(one),
            Some(false),
            "back, and off as it was"
        );
    }

    #[test]
    fn exit_play_puts_the_disabled_state_back() {
        let mut w = EditorWorld::demo(4);
        let two = w.find("Cube.002").unwrap();
        let three = w.find("Cube.003").unwrap();
        let one = w.find("Cube.001").unwrap();
        w.set_disabled(two, true);
        w.enter_play();
        {
            // Play flips both: enables the disabled one, disables another.
            let world = w.world_mut();
            world.set_disabled(two, false);
            world.set_disabled(one, true);
        }
        assert!(!w.is_effectively_disabled(three));
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        assert!(w.is_disabled(two));
        assert!(w.is_effectively_disabled(three), "recomputed, not stored");
        assert!(!w.is_disabled(one));
        assert!(!w.is_effectively_disabled(one));
    }

    #[test]
    fn a_disabled_parent_despawned_in_play_comes_back_disabled_with_its_child() {
        let mut w = EditorWorld::demo(4);
        let two = w.find("Cube.002").unwrap();
        w.set_disabled(two, true);
        w.refresh();
        let rest = by_name(&w);
        w.enter_play();
        w.world_mut().despawn(two); // takes Cube.003 with it
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 0);
        assert_eq!(report.revived.len(), 2);
        assert_eq!(by_name(&w), rest);
        let two = w.find("Cube.002").unwrap();
        let three = w.find("Cube.003").unwrap();
        assert!(w.is_disabled(two));
        assert!(!w.is_disabled(three));
        assert!(
            w.is_effectively_disabled(three),
            "disabled again through the revived parent"
        );
        assert!(w.world().has_static::<mid_ecs::InheritedDisabled>(three));
    }

    #[test]
    fn inherited_disabled_is_not_part_of_a_snapshot() {
        let mut w = EditorWorld::demo(4);
        let two = w.find("Cube.002").unwrap();
        w.set_disabled(two, true);
        w.enter_play();
        let kept: Vec<&str> = w
            .snapshot
            .as_ref()
            .unwrap()
            .entities
            .iter()
            .flat_map(|s| s.components.iter().map(|(n, _)| n.as_str()))
            .collect();
        assert!(
            kept.iter().all(|c| *c != "mid_ecs::InheritedDisabled"),
            "derived, so recomputed rather than stored: {kept:?}"
        );
        assert!(kept.contains(&"mid_ecs::Disabled"));
    }

    #[test]
    fn spawned_entities_go_and_despawned_ones_return_in_the_same_restore() {
        let mut w = EditorWorld::demo(3);
        let victim = w.find("Cube.001").unwrap();
        w.enter_play();
        w.world_mut().despawn(victim);
        // The next spawn is free to reuse the victim's slot.
        let extra = w.world_mut().spawn();
        let report = w.exit_play().unwrap();
        assert_eq!(report.removed, 1);
        assert_eq!(report.revived.len(), 1);
        assert!(!w.world().is_alive(extra));
        let new = report.new_id_of(victim).unwrap();
        assert!(
            w.world().is_alive(new),
            "the revived entity is not swept up as an extra"
        );
        assert_eq!(w.world().entity_count(), 3);
    }

    #[test]
    fn a_revived_entity_has_the_derived_transforms_it_had_and_no_others() {
        let mut w = EditorWorld::demo(4);
        let plain = w.find("Cube.001").unwrap();
        let wide = w.find("Cube.002").unwrap();
        w.world_mut().remove_static::<GlobalTransform>(plain);
        w.world_mut()
            .insert_static(wide, GlobalTransformLWC::IDENTITY);
        w.enter_play();
        w.world_mut().despawn(plain);
        w.world_mut().despawn(wide);
        let report = w.exit_play().unwrap();
        let plain = report.new_id_of(plain).unwrap();
        let wide = report.new_id_of(wide).unwrap();
        assert!(!w.world().has_static::<GlobalTransform>(plain));
        assert!(!w.world().has_static::<GlobalTransformLWC>(plain));
        assert!(w.world().has_static::<GlobalTransform>(wide));
        assert!(w.world().has_static::<GlobalTransformLWC>(wide));
    }

    #[test]
    fn a_component_whose_handles_cannot_be_remapped_is_left_as_play_left_it() {
        let mut w = world_with_links(4);
        let holder = w.find("Cube.001").unwrap();
        let target = w.find("Cube.003").unwrap();
        w.world_mut().insert_static(holder, Link(target));
        w.enter_play();
        // A value that is not an entity handle, as a damaged snapshot would
        // hold.
        let saved = w
            .snapshot
            .as_mut()
            .unwrap()
            .entities
            .iter_mut()
            .find(|s| s.entity == holder)
            .unwrap();
        let link = saved
            .components
            .iter_mut()
            .find(|(n, _)| n == "test::Link")
            .unwrap();
        link.1 = Value::Str("not a handle".to_string());
        w.world_mut().despawn(target);
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 1);
        assert_eq!(report.revived.len(), 1);
        assert_eq!(
            w.world().get_static::<Link>(holder),
            Some(&Link(target)),
            "still there, and not taken off as if play had added it"
        );
    }

    #[test]
    fn a_component_that_cannot_be_remapped_is_left_off_a_revived_entity() {
        let mut w = world_with_links(4);
        let target = w.find("Cube.003").unwrap();
        w.world_mut().insert_static(target, Link(target));
        w.enter_play();
        let saved = w
            .snapshot
            .as_mut()
            .unwrap()
            .entities
            .iter_mut()
            .find(|s| s.entity == target)
            .unwrap();
        saved
            .components
            .iter_mut()
            .find(|(n, _)| n == "test::Link")
            .unwrap()
            .1 = Value::Str("not a handle".to_string());
        w.world_mut().despawn(target);
        let report = w.exit_play().unwrap();
        assert_eq!(report.failed, 1);
        let new = report.new_id_of(target).unwrap();
        assert!(!w.world().has_static::<Link>(new));
        assert!(
            w.world().has_static::<BoxShape>(new),
            "the rest of the entity is back"
        );
    }

    #[test]
    fn a_live_entity_without_derived_transforms_does_not_gain_them() {
        let mut w = EditorWorld::demo(4);
        let plain = w.find("Cube.001").unwrap();
        let other = w.find("Cube.003").unwrap();
        w.world_mut().remove_static::<GlobalTransform>(plain);
        w.enter_play();
        w.world_mut().despawn(other);
        w.exit_play().unwrap();
        assert!(!w.world().has_static::<GlobalTransform>(plain));
    }

    #[test]
    fn roots_despawned_one_after_the_other_keep_their_order() {
        let mut w = EditorWorld::demo(6);
        let rows_before = names(&w, 0, 10);
        let four = w.find("Cube.004").unwrap();
        let five = w.find("Cube.005").unwrap();
        w.enter_play();
        // Freed in this order, the slots are handed out the other way round.
        w.world_mut().despawn(four);
        w.world_mut().despawn(five);
        let report = w.exit_play().unwrap();
        assert_eq!(report.revived.len(), 2);
        assert_eq!(names(&w, 0, 10), rows_before);
    }

    #[test]
    fn the_order_does_not_depend_on_the_order_the_snapshot_was_taken_in() {
        let mut w = EditorWorld::demo(6);
        let rows_before = names(&w, 0, 10);
        let four = w.find("Cube.004").unwrap();
        let five = w.find("Cube.005").unwrap();
        w.enter_play();
        w.world_mut().despawn(four);
        w.world_mut().despawn(five);
        // `entities()` makes no promise about its order.
        w.snapshot.as_mut().unwrap().entities.reverse();
        w.exit_play().unwrap();
        assert_eq!(names(&w, 0, 10), rows_before);
    }

    #[test]
    fn revived_entities_are_drawn_where_they_were() {
        let mut w = EditorWorld::demo(4);
        let at = w.position_of(w.find("Cube.003").unwrap()).unwrap();
        let three = w.find("Cube.003").unwrap();
        w.enter_play();
        w.world_mut().despawn(three);
        let report = w.exit_play().unwrap();
        let new = report.new_id_of(three).unwrap();
        let drawn = w.drawables().iter().find(|d| d.entity == new).unwrap();
        let t = drawn.xf.translation;
        assert_eq!([t.x, t.y, t.z], at);
    }

    #[test]
    fn inspect_lists_the_selected_entitys_components() {
        let w = EditorWorld::demo(3);
        let rows = w.inspect(w.find("Cube.001").unwrap());
        let labels: Vec<&str> = rows.iter().map(|r| r.label.as_str()).collect();
        for want in ["Name", "LocalTransform", "ChildOf", "BoxShape", "Bob"] {
            assert!(labels.contains(&want), "{want} in {labels:?}");
        }
    }

    // ---- what a refresh redoes (gap 13: it asks the table stamps) ----

    /// What one change and the refresh after it redid.
    fn redone(w: &mut EditorWorld, change: impl FnOnce(&mut EditorWorld)) -> Rebuilt {
        let before = w.rebuilt;
        change(w);
        w.refresh();
        Rebuilt {
            transforms: w.rebuilt.transforms - before.transforms,
            structure: w.rebuilt.structure - before.structure,
            drawables: w.rebuilt.drawables - before.drawables,
        }
    }

    const NOTHING: Rebuilt = Rebuilt {
        transforms: 0,
        structure: 0,
        drawables: 0,
    };

    #[test]
    fn a_refresh_with_nothing_changed_redoes_nothing() {
        let mut w = EditorWorld::demo(8);
        assert_eq!(redone(&mut w, |_| {}), NOTHING);
        // Borrowing the world to change it, and not changing it, is free: the
        // stamps decide, not the borrow.
        assert_eq!(
            redone(&mut w, |w| {
                let _ = w.world_mut();
            }),
            NOTHING
        );
        assert_eq!(redone(&mut w, |_| {}), NOTHING);
    }

    #[test]
    fn the_first_refresh_builds_everything_once() {
        let w = EditorWorld::demo(8);
        assert_eq!(
            w.rebuilt,
            Rebuilt {
                transforms: 1,
                structure: 1,
                drawables: 1
            }
        );
    }

    #[test]
    fn editing_a_component_no_piece_reads_redoes_nothing() {
        let mut w = EditorWorld::demo(8);
        let one = w.find("Cube.001").unwrap();
        let r = redone(&mut w, |w| {
            w.world_mut().get_static_mut::<Bob>(one).unwrap().phase = 3.0;
        });
        assert_eq!(r, NOTHING);
    }

    #[test]
    fn moving_an_entity_recomposes_and_redraws_but_keeps_the_rows() {
        let mut w = EditorWorld::demo(8);
        let one = w.find("Cube.001").unwrap();
        let before = w.position_of(one).unwrap();
        let r = redone(&mut w, |w| {
            w.world_mut()
                .get_static_mut::<LocalTransform>(one)
                .unwrap()
                .translation
                .x += 5.0;
        });
        assert_eq!(
            r,
            Rebuilt {
                transforms: 1,
                structure: 0,
                drawables: 1
            }
        );
        assert_eq!(w.position_of(one).unwrap()[0], before[0] + 5.0);
        let drawn = w.drawables().iter().find(|d| d.entity == one).unwrap();
        assert_eq!(drawn.center()[0], before[0] + 5.0);
    }

    #[test]
    fn changing_a_box_redraws_only() {
        let mut w = EditorWorld::demo(8);
        let one = w.find("Cube.001").unwrap();
        let r = redone(&mut w, |w| {
            w.world_mut().get_static_mut::<BoxShape>(one).unwrap().color =
                crate::components::Rgba(0x1234_56FF);
        });
        assert_eq!(
            r,
            Rebuilt {
                transforms: 0,
                structure: 0,
                drawables: 1
            }
        );
        let drawn = w.drawables().iter().find(|d| d.entity == one).unwrap();
        assert_eq!(drawn.color, 0x1234_56FF);
    }

    #[test]
    fn a_spawn_and_a_despawn_redo_the_rows_and_the_boxes() {
        let mut w = EditorWorld::demo(8);
        let r = redone(&mut w, |w| {
            w.world_mut().spawn();
        });
        assert_eq!((w.row_count(), r.structure, r.drawables), (9, 1, 1));
        let victim = w.find("Cube.007").unwrap();
        let r = redone(&mut w, |w| {
            w.world_mut().despawn(victim);
        });
        assert_eq!((w.row_count(), w.box_count()), (8, 7));
        assert_eq!((r.structure, r.drawables), (1, 1));
    }

    #[test]
    fn a_disable_and_a_switched_off_box_leave_the_drawn_set() {
        let mut w = EditorWorld::demo(8);
        let one = w.find("Cube.001").unwrap();
        let two = w.find("Cube.002").unwrap();
        // A disabled cube takes its children with it, so only the counts
        // matter here, not which cubes go.
        let before = w.box_count();
        w.set_disabled(one, true);
        w.refresh();
        assert!(w.box_count() < before);
        w.set_disabled(one, false);
        w.refresh();
        assert_eq!(w.box_count(), before);

        let shape = TypeId::of::<BoxShape>();
        assert_eq!(w.set_component_enabled(two, shape, false), Ok(true));
        w.refresh();
        assert_eq!(w.box_count(), before - 1);
        assert_eq!(w.set_component_enabled(two, shape, true), Ok(true));
        w.refresh();
        assert_eq!(w.box_count(), before);
    }

    #[test]
    fn a_frame_of_play_does_not_compose_twice_and_an_empty_world_redoes_nothing() {
        let mut w = EditorWorld::demo(6);
        w.enter_play();
        let r = redone(&mut w, |w| w.step(0.1));
        // The app composed the transforms; the boxes moved; no row did.
        assert_eq!(
            r,
            Rebuilt {
                transforms: 0,
                structure: 0,
                drawables: 1
            }
        );

        let mut empty = EditorWorld::demo(0);
        empty.enter_play();
        assert_eq!(redone(&mut empty, |w| w.step(0.1)), NOTHING);
    }

    #[test]
    fn leaving_play_rebuilds_everything() {
        let mut w = EditorWorld::demo(4);
        w.enter_play();
        w.step(0.1);
        w.refresh();
        let before = w.rebuilt;
        w.exit_play().unwrap();
        assert_eq!(w.rebuilt.transforms, before.transforms + 1);
        assert_eq!(w.rebuilt.structure, before.structure + 1);
        assert_eq!(w.rebuilt.drawables, before.drawables + 1);
    }

    // ---- the incremental view against a full rebuild ----

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }

        fn unit(&mut self) -> f32 {
            (self.next() % 2000) as f32 / 100.0 - 10.0
        }
    }

    /// Everything the viewport and the panels read, as plain data.
    #[derive(Debug, PartialEq)]
    struct View {
        drawables: Vec<Drawable>,
        rows: usize,
        listed: Vec<HierarchyRow>,
        globals: Vec<(Entity, Option<Affine3>)>,
    }

    fn view(w: &EditorWorld) -> View {
        let mut listed = Vec::new();
        w.hierarchy_rows(0, usize::MAX, &mut listed);
        View {
            drawables: w.drawables().to_vec(),
            rows: w.row_count(),
            listed,
            globals: w
                .world()
                .entities()
                .map(|e| (e, w.world().get_static::<GlobalTransform>(e).map(|g| g.0)))
                .collect(),
        }
    }

    /// The incremental refresh, then a refresh that asks no stamp: the same
    /// view, and nothing the full one composed that the first had missed.
    fn assert_view_is_complete(w: &mut EditorWorld, ctx: &str) {
        w.refresh();
        let incremental = view(w);
        w.rebuild_all = true;
        w.refresh();
        assert_eq!(incremental, view(w), "{ctx}");
    }

    fn a_box(rng: &mut Rng) -> BoxShape {
        BoxShape {
            half: Vec3::new(0.5 + rng.unit().abs() / 10.0, 0.5, 0.5),
            color: crate::components::Rgba(rng.next() as u32),
        }
    }

    fn random_edit(w: &mut EditorWorld, rng: &mut Rng) -> &'static str {
        let all: Vec<Entity> = w.world().entities().collect();
        let pick = |rng: &mut Rng| all[rng.below(all.len())];
        if all.is_empty() {
            w.world_mut().spawn_bundle((
                LocalTransform::from_translation(Vec3::new(rng.unit(), 0.0, 0.0)),
                GlobalTransform::IDENTITY,
                a_box(rng),
            ));
            return "spawn into an empty world";
        }
        match rng.below(15) {
            0 | 1 => {
                let e = pick(rng);
                let dx = rng.unit();
                if let Some(l) = w.world_mut().get_static_mut::<LocalTransform>(e) {
                    l.translation.x += dx;
                }
                "move"
            }
            2 => {
                let shape = a_box(rng);
                w.world_mut().spawn_bundle((
                    LocalTransform::from_translation(Vec3::new(rng.unit(), rng.unit(), 0.0)),
                    GlobalTransform::IDENTITY,
                    shape,
                ));
                "spawn"
            }
            3 => {
                let e = pick(rng);
                w.world_mut().despawn(e);
                "despawn"
            }
            4 => {
                let (a, b) = (pick(rng), pick(rng));
                let _ = w.world_mut().set_parent(a, b);
                "reparent"
            }
            5 => {
                let e = pick(rng);
                w.world_mut().remove_parent(e);
                "unparent"
            }
            6 => {
                let e = pick(rng);
                w.world_mut().remove_static::<BoxShape>(e);
                "remove box"
            }
            7 => {
                let e = pick(rng);
                let shape = a_box(rng);
                w.world_mut().insert_static(e, shape);
                "insert box"
            }
            8 => {
                let e = pick(rng);
                let off = rng.below(2) == 0;
                w.set_disabled(e, off);
                "disable"
            }
            9 => {
                let e = pick(rng);
                let on = rng.below(2) == 0;
                let _ = w.set_component_enabled(e, TypeId::of::<BoxShape>(), on);
                "toggle box"
            }
            10 => {
                let e = pick(rng);
                let phase = rng.unit();
                if let Some(b) = w.world_mut().get_static_mut::<Bob>(e) {
                    b.phase = phase;
                }
                "edit an unrelated component"
            }
            11 => {
                let e = pick(rng);
                let shape = a_box(rng);
                if let Some(b) = w.world_mut().get_static_mut::<BoxShape>(e) {
                    *b = shape;
                }
                "edit box"
            }
            12 => {
                let e = pick(rng);
                if rng.below(2) == 0 {
                    w.world_mut().remove_static::<GlobalTransform>(e);
                } else {
                    w.world_mut().insert_static(e, GlobalTransform::IDENTITY);
                }
                "global off/on"
            }
            13 => {
                let _ = w.world_mut();
                "borrow"
            }
            _ => {
                if !w.is_playing() {
                    w.enter_play();
                    "enter play"
                } else if rng.below(3) == 0 {
                    w.exit_play();
                    "exit play"
                } else {
                    w.step(0.05);
                    "step"
                }
            }
        }
    }

    #[test]
    fn random_edits_leave_the_view_equal_to_a_full_rebuild() {
        for seed in 1..=30u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let mut w = EditorWorld::demo(1 + (seed as usize % 7));
            let mut log: Vec<&str> = Vec::new();
            for step in 0..160 {
                // Several edits between two refreshes, so the stamps cover
                // more than one thing at a time.
                for _ in 0..rng.below(4) {
                    log.push(random_edit(&mut w, &mut rng));
                }
                if rng.below(3) != 0 {
                    assert_view_is_complete(
                        &mut w,
                        &format!("seed {seed} step {step}, edits so far: {log:?}"),
                    );
                    log.clear();
                }
            }
        }
    }

    #[test]
    fn a_comparison_is_kept_until_something_may_have_changed_the_world() {
        let mut w = EditorWorld::demo(12);
        let cube = w.find("Cube").unwrap();
        let (prefab, _) = w.capture_prefab(cube, "Cube", None).unwrap();
        let mut library = PrefabLibrary::default();
        library.set_recording(true);
        library.insert(prefab).unwrap();
        let prefab = library.get("Cube").unwrap();
        let root = w
            .spawn_prefab(&library, prefab, None, [0.0; 3])
            .unwrap()
            .root;
        let head = |w: &EditorWorld| w.inspect(root)[0].text.clone();
        assert_eq!(head(&w), "Cube");

        // Each way of writing throws the comparison away.
        assert!(w.set_number(root, "mid_editor::BoxShape", "half.x", 2.0));
        assert_eq!(head(&w), "Cube, 1 changed");
        let child = w.world().children(root)[0];
        w.delete(child);
        assert_eq!(head(&w), "Cube, 2 changed");

        // Play moves things every frame: the comparison follows a few times a
        // second.
        w.enter_play();
        let before = head(&w);
        w.step(0.1);
        assert_eq!(head(&w), before, "kept");
        w.step(0.2);
        assert_ne!(head(&w), before, "compared again");
    }
}
