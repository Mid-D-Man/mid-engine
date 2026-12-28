// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-reflect.md, section "Entity remapping and cloning"
// ============================================================================
//! Copying entities through reflection: clone an entity (or a set, or a
//! subtree) inside one world, or copy them into another world, pointing every
//! handle in the copies at the copies.
//!
//! There is no per-column clone function in `mid-ecs`, so a copy goes through
//! the registry like every other reflected access: each registered
//! component of the original is read as a [`Value`], the entity handles in it
//! are remapped, and the result is inserted into the copy. That makes three
//! rules for what a copy contains:
//!
//! - A component with no [`ReflectComponent`] in the registry is **skipped**,
//!   and the [`CloneReport`] says how many were left out of each entity. The
//!   Archetype Core can count what an entity holds; the Sparse Shell can
//!   count it too, but neither can name a type the registry does not know.
//! - `ChildOf` and `Children` are not copied as components. The hierarchy
//!   inside the copied set is rebuilt with `set_parent`, in each parent's own
//!   child order, which also puts `Children` right.
//! - A handle that points outside the copied set is **kept** when the copy
//!   goes into the same world and becomes [`Entity::dead`] when it goes into
//!   another one. The one exception is the parent link of the set's roots
//!   (the members whose parent is not in the set): [`CloneOptions::parent`]
//!   decides that, and the default is no parent.
//!
//! Finding the handles is automatic: [`EntitySchema`] walks the reflected
//! type of each component and notes where a `mid_ecs::Entity` sits, however
//! deep. A type that registers [`ReflectMapEntities`] (through
//! [`register_map_entities`]) is handled by its own [`MapEntities`] instead,
//! wherever it appears.
//!
//! The same two halves work on a set of entities held as values and living in
//! no world ([`DescribedEntity`]): [`World::describe_subtree`] reads one and
//! [`World::spawn_described`] makes one. Prefabs (`mid-prefab`) are built on
//! them.

use std::any::TypeId;
use std::collections::{HashMap, HashSet};
use std::fmt;

use mid_reflect::{ErrorKind, Kind, Reflect, ReflectError, Ty, TypeRegistry, Value};

use crate::entity_map::{EntityMap, EntityMapper, MapEntities, Outside};
use crate::hierarchy::{ChildOf, Children};
use crate::reflect::{ComponentReflectError, ReflectComponent};
use crate::world::{Entity, World};

/// The registered name of [`Entity`].
const ENTITY: &str = "mid_ecs::Entity";

/// The name `set_parent` failures are reported under.
const CHILD_OF: &str = "mid_ecs::ChildOf";

// ── ReflectMapEntities ──────────────────────────────────────────────────────

/// Type data: how a type points its entity handles somewhere else, written by
/// hand. Attached to a registered type with [`register_map_entities`], it is
/// used instead of the automatic search for that type, wherever the type
/// appears (as a component, or inside another).
#[derive(Clone)]
pub struct ReflectMapEntities {
    map: fn(&Value, &mut dyn EntityMapper) -> Result<Value, ReflectError>,
}

impl ReflectMapEntities {
    /// The data for `T`: builds a `T` from the value, runs its
    /// [`MapEntities`], and reads the result back as a value.
    pub fn of<T: Reflect + MapEntities>() -> Self {
        Self {
            map: |value, mapper| {
                let mut t = T::from_value(value)?;
                t.map_entities(mapper);
                Ok(t.to_value())
            },
        }
    }

    /// `value` with its entity handles passed through `mapper`.
    pub fn map_value(
        &self,
        value: &Value,
        mapper: &mut dyn EntityMapper,
    ) -> Result<Value, ReflectError> {
        (self.map)(value, mapper)
    }
}

impl fmt::Debug for ReflectMapEntities {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ReflectMapEntities")
    }
}

/// Attaches [`ReflectMapEntities`] to `T`'s registration. `false`, and
/// nothing attached, if `T` is not registered.
///
/// Register `T` first, and do it before building an [`EntitySchema`] or a
/// [`ClonePlan`] from the registry: they take what the registry holds when
/// they are built.
pub fn register_map_entities<T: Reflect + MapEntities>(registry: &mut TypeRegistry) -> bool {
    registry.insert_data::<T, _>(ReflectMapEntities::of::<T>())
}

// ── EntitySchema ────────────────────────────────────────────────────────────

/// Where the entity handles sit in the types of a registry, worked out once.
/// Owns what it needs, so it does not borrow the registry or the world.
///
/// A type is in the schema if it is `mid_ecs::Entity`, has
/// [`ReflectMapEntities`], or has a field (or a newtype's inner type, or the
/// element of a list or array, or the inside of an option) that is.
#[derive(Clone)]
pub struct EntitySchema {
    nodes: HashMap<String, Node>,
}

#[derive(Clone)]
enum Node {
    /// `mid_ecs::Entity` itself.
    Entity,
    /// A hand-written mapping.
    Custom(ReflectMapEntities),
    /// A struct: only the fields that can hold a handle.
    Struct(Vec<(String, Ty)>),
    /// A newtype around something that can hold one.
    Newtype(Ty),
}

fn ty_holds(ty: &Ty, holds: &HashSet<String>) -> bool {
    match ty {
        Ty::Named(name) => holds.contains(name),
        Ty::Option(inner) | Ty::List(inner) | Ty::Array(inner, _) => ty_holds(inner, holds),
        Ty::Bool | Ty::Int { .. } | Ty::Float { .. } | Ty::Str => false,
    }
}

impl EntitySchema {
    /// Reads the registry. The answer for a type that contains itself (a
    /// `Vec` of its own kind) is worked out by repeating until nothing new
    /// turns up, so it does not depend on where the search starts.
    pub fn new(registry: &TypeRegistry) -> Self {
        let mut holds: HashSet<String> = HashSet::new();
        holds.insert(ENTITY.to_string());
        for r in registry.iter() {
            if r.data::<ReflectMapEntities>().is_some() {
                holds.insert(r.name().to_string());
            }
        }
        loop {
            let mut changed = false;
            for r in registry.iter() {
                if holds.contains(r.name()) {
                    continue;
                }
                let hit = match &r.info().kind {
                    Kind::Struct(fields) => fields.iter().any(|f| ty_holds(&f.ty, &holds)),
                    Kind::Newtype(inner) => ty_holds(inner, &holds),
                    Kind::Enum(_) => false,
                };
                if hit {
                    holds.insert(r.name().to_string());
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut nodes = HashMap::new();
        nodes.insert(ENTITY.to_string(), Node::Entity);
        for r in registry.iter() {
            let name = r.name();
            if name == ENTITY || !holds.contains(name) {
                continue;
            }
            let node = if let Some(custom) = r.data::<ReflectMapEntities>() {
                Node::Custom(custom.clone())
            } else {
                match &r.info().kind {
                    Kind::Struct(fields) => Node::Struct(
                        fields
                            .iter()
                            .filter(|f| ty_holds(&f.ty, &holds))
                            .map(|f| (f.name.clone(), f.ty.clone()))
                            .collect(),
                    ),
                    Kind::Newtype(inner) => Node::Newtype(inner.clone()),
                    // An enum with only unit variants holds nothing, so it
                    // was never put in `holds`.
                    Kind::Enum(_) => continue,
                }
            };
            nodes.insert(name.to_string(), node);
        }
        Self { nodes }
    }

    /// Whether a value of the type registered as `name` can hold an entity
    /// handle. `false` for a name the registry did not have.
    pub fn holds_entities(&self, name: &str) -> bool {
        self.nodes.contains_key(name)
    }

    /// Passes every entity handle in `value`, which is a value of the type
    /// registered as `name`, through `mapper`. Does nothing for a type that
    /// holds none. On an error `value` may be partly changed: a caller that
    /// cares works on a copy.
    ///
    /// # Errors
    /// [`ReflectError`] if `value` does not have the shape of the type: a
    /// struct that is not a map, a missing field, a handle that is not a
    /// number.
    pub fn map_named(
        &self,
        name: &str,
        value: &mut Value,
        mapper: &mut dyn EntityMapper,
    ) -> Result<(), ReflectError> {
        self.visit_named(name, value, &mut MapHandles(mapper))
    }

    /// Like [`Self::map_named`], but `visitor` is given the value at each
    /// place a handle sits and may put anything there, or read something that
    /// is not yet a handle. A prefab file writes a node id in those places.
    ///
    /// # Errors
    /// [`ReflectError`] if `value` does not have the shape of the type, or if
    /// `visitor` returns one. `value` may be partly changed then.
    pub fn visit_named(
        &self,
        name: &str,
        value: &mut Value,
        visitor: &mut dyn HandleVisitor,
    ) -> Result<(), ReflectError> {
        match self.nodes.get(name) {
            None => Ok(()),
            Some(Node::Entity) => visitor.visit(value),
            Some(Node::Custom(custom)) => {
                *value = custom.map_value(value, visitor.mapper())?;
                Ok(())
            }
            Some(Node::Newtype(inner)) => self.visit_ty(inner, value, visitor),
            Some(Node::Struct(fields)) => {
                let Value::Map(entries) = value else {
                    return Err(ReflectError::mismatch(name, value));
                };
                for (field, ty) in fields {
                    let Some((_, inner)) = entries.iter_mut().find(|(k, _)| k == field) else {
                        return Err(ReflectError::new(ErrorKind::MissingField(field.clone())));
                    };
                    self.visit_ty(ty, inner, visitor)
                        .map_err(|e| e.at_field(field))?;
                }
                Ok(())
            }
        }
    }

    fn visit_ty(
        &self,
        ty: &Ty,
        value: &mut Value,
        visitor: &mut dyn HandleVisitor,
    ) -> Result<(), ReflectError> {
        match ty {
            Ty::Named(name) => self.visit_named(name, value, visitor),
            Ty::Option(inner) => match value {
                Value::Null => Ok(()),
                other => self.visit_ty(inner, other, visitor),
            },
            Ty::List(inner) | Ty::Array(inner, _) => {
                let Value::List(items) = value else {
                    return Err(ReflectError::mismatch(ty.to_string(), value));
                };
                for (i, item) in items.iter_mut().enumerate() {
                    self.visit_ty(inner, item, visitor)
                        .map_err(|e| e.at_index(i))?;
                }
                Ok(())
            }
            // A node only has fields that can hold a handle, so these are
            // never reached with a value worth looking at.
            Ty::Bool | Ty::Int { .. } | Ty::Float { .. } | Ty::Str => Ok(()),
        }
    }
}

/// What [`EntitySchema::visit_named`] does where a value holds an entity
/// handle.
pub trait HandleVisitor {
    /// `value` sits where a handle does. It may be rewritten to anything.
    ///
    /// # Errors
    /// [`ReflectError`] if what is there cannot be used.
    fn visit(&mut self, value: &mut Value) -> Result<(), ReflectError>;

    /// What a type that maps its own handles ([`ReflectMapEntities`]) is
    /// given instead: it names no places, so [`Self::visit`] is not called for
    /// it.
    fn mapper(&mut self) -> &mut dyn EntityMapper;
}

/// [`EntitySchema::map_named`]'s visitor.
struct MapHandles<'a>(&'a mut dyn EntityMapper);

impl HandleVisitor for MapHandles<'_> {
    fn visit(&mut self, value: &mut Value) -> Result<(), ReflectError> {
        let entity = Entity::from_value(value)?;
        *value = self.0.map_entity(entity).to_value();
        Ok(())
    }

    fn mapper(&mut self) -> &mut dyn EntityMapper {
        self.0
    }
}

impl fmt::Debug for EntitySchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut names: Vec<&String> = self.nodes.keys().collect();
        names.sort();
        f.debug_struct("EntitySchema")
            .field("types_that_hold_entities", &names)
            .finish()
    }
}

// ── options, errors, report ─────────────────────────────────────────────────

/// What a copy includes and where it goes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CloneOptions {
    /// Copy everything below each source entity too: its children, theirs,
    /// and so on, with the hierarchy between them.
    pub subtree: bool,
    /// The entity the roots of the copy become children of, last in its
    /// `Children`. An entity of the world the copy goes into. `None`: the
    /// roots have no parent, whatever their originals had.
    pub parent: Option<Entity>,
}

impl CloneOptions {
    /// One entity, no children, no parent. The same as `default()`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Also copy everything below each source entity.
    pub fn with_subtree(mut self) -> Self {
        self.subtree = true;
        self
    }

    /// Make the roots of the copy children of `parent`.
    pub fn under(mut self, parent: Entity) -> Self {
        self.parent = Some(parent);
        self
    }
}

/// Why nothing was copied. Nothing changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloneError {
    /// A world without a type registry cannot be copied through reflection.
    NoRegistry,
    /// A source entity is not alive.
    SourceNotAlive(Entity),
    /// The entity the copy is to go under is not alive.
    ParentNotAlive(Entity),
}

impl fmt::Display for CloneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CloneError::NoRegistry => write!(f, "the world holds no type registry"),
            CloneError::SourceNotAlive(e) => write!(f, "{e} is not alive, so it cannot be copied"),
            CloneError::ParentNotAlive(e) => {
                write!(f, "{e} is not alive, so the copy cannot go under it")
            }
        }
    }
}

impl std::error::Error for CloneError {}

/// Why a part of an entity was not copied.
#[derive(Debug, Clone, PartialEq)]
pub enum SkipReason {
    /// The original holds `count` components that no registered component
    /// type covers, in either storage.
    Unregistered {
        /// How many.
        count: usize,
    },
    /// The original has a registered component the destination's registry has
    /// no component of that name for.
    NotInDestination {
        /// The registered component name.
        component: String,
    },
    /// The original has this component switched off (`toggle.rs`) but the
    /// destination world never opted the type in with
    /// [`World::register_toggleable`], so the copy holds it **on**. The
    /// value was copied.
    NotToggleableInDestination {
        /// The registered component name.
        component: String,
    },
    /// Reading the value into the destination, or setting a parent, failed.
    Failed {
        /// The registered component name.
        component: String,
        /// Why.
        error: ComponentReflectError,
    },
}

impl fmt::Display for SkipReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SkipReason::Unregistered { count } => {
                write!(f, "{count} component(s) not registered for reflection")
            }
            SkipReason::NotInDestination { component } => {
                write!(f, "`{component}` is not registered in the destination")
            }
            SkipReason::NotToggleableInDestination { component } => write!(
                f,
                "`{component}` is switched off in the original, but the destination does not \
                 make it toggleable: the copy holds it on"
            ),
            SkipReason::Failed { component, error } => write!(f, "`{component}`: {error}"),
        }
    }
}

/// Something that was left out of a copy.
#[derive(Debug, Clone, PartialEq)]
pub struct Skipped {
    /// The original entity it belongs to.
    pub source: Entity,
    /// What was left out.
    pub reason: SkipReason,
}

/// What a copy did.
#[derive(Debug, Clone, PartialEq)]
pub struct CloneReport {
    /// Every entity that was copied, mapped to its copy, in the order they
    /// were copied: each source entity, then (with
    /// [`CloneOptions::subtree`]) what is below it.
    pub map: EntityMap,
    /// What was left out. Empty when the copies are complete.
    pub skipped: Vec<Skipped>,
}

impl CloneReport {
    /// The copy of `source`, if it was copied.
    pub fn copy_of(&self, source: Entity) -> Option<Entity> {
        self.map.get(source)
    }

    /// Whether nothing was left out.
    pub fn is_complete(&self) -> bool {
        self.skipped.is_empty()
    }
}

// ── ClonePlan ───────────────────────────────────────────────────────────────

struct PlannedComponent {
    name: String,
    type_id: TypeId,
    data: ReflectComponent,
}

/// What a registry says about copying: the registered components, and where
/// their entity handles are. Owns what it needs, so a world can be changed
/// while a plan is in use. Build one with [`ClonePlan::of_world`] for the
/// world's own registry, and reuse it for many copies: building it reads the
/// whole registry.
pub struct ClonePlan {
    schema: EntitySchema,
    components: Vec<PlannedComponent>,
    by_name: HashMap<String, usize>,
    /// Every type the plan accounts for: the components it copies, and the
    /// two hierarchy types and `InheritedDisabled`, which it rebuilds
    /// instead.
    known: HashSet<TypeId>,
}

impl ClonePlan {
    /// A plan for `registry`.
    pub fn new(registry: &TypeRegistry) -> Self {
        let child_of = TypeId::of::<ChildOf>();
        let children = TypeId::of::<Children>();
        // Kept by the engine from the copy's own parent (`disabled.rs`), so
        // it is never copied.
        let inherited = TypeId::of::<crate::disabled::InheritedDisabled>();
        let mut components = Vec::new();
        let mut by_name = HashMap::new();
        let mut known = HashSet::new();
        known.insert(child_of);
        known.insert(children);
        known.insert(inherited);
        for r in registry.iter() {
            let Some(data) = r.data::<ReflectComponent>() else {
                continue;
            };
            known.insert(r.type_id());
            if r.type_id() == child_of || r.type_id() == children || r.type_id() == inherited {
                continue;
            }
            by_name.insert(r.name().to_string(), components.len());
            components.push(PlannedComponent {
                name: r.name().to_string(),
                type_id: r.type_id(),
                data: data.clone(),
            });
        }
        Self {
            schema: EntitySchema::new(registry),
            components,
            by_name,
            known,
        }
    }

    /// A plan for the registry `world` holds.
    ///
    /// # Errors
    /// [`CloneError::NoRegistry`] if it holds none.
    pub fn of_world(world: &World) -> Result<Self, CloneError> {
        world
            .type_registry()
            .map(Self::new)
            .ok_or(CloneError::NoRegistry)
    }

    fn type_id_of(&self, name: &str) -> Option<TypeId> {
        self.by_name.get(name).map(|&i| self.components[i].type_id)
    }

    /// Where the plan found entity handles.
    pub fn schema(&self) -> &EntitySchema {
        &self.schema
    }

    /// How many registered components the plan copies.
    pub fn component_count(&self) -> usize {
        self.components.len()
    }
}

impl fmt::Debug for ClonePlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClonePlan")
            .field("components", &self.components.len())
            .field("schema", &self.schema)
            .finish()
    }
}

// ── gather and place ────────────────────────────────────────────────────────

/// One original entity, read.
struct Member<'p> {
    source: Entity,
    values: Vec<(&'p str, Value)>,
    /// The components of `values` the original holds switched off
    /// (`toggle.rs`): the copy switches them off too.
    off: Vec<&'p str>,
    unregistered: usize,
    /// Which types the destination requires the original holds, each with
    /// whether it is switched off: what the copy may fill in (`required.rs`).
    required: Vec<(TypeId, bool)>,
}

/// Everything read from the source world, so that the destination can be
/// written with no borrow of the source left (the two are the same world for
/// a clone).
struct Gathered<'p> {
    /// Source entities first, then what is below each, depth first.
    members: Vec<Member<'p>>,
    /// `(child, parent)` pairs inside the set, each parent's children in
    /// that parent's own order.
    links: Vec<(Entity, Entity)>,
    /// The members whose parent is not in the set.
    roots: Vec<Entity>,
}

fn gather<'p>(
    world: &World,
    plan: &'p ClonePlan,
    sources: &[Entity],
    options: &CloneOptions,
    required: &[TypeId],
) -> Result<Gathered<'p>, CloneError> {
    if let Some(dead) = sources.iter().find(|e| !world.is_alive(**e)) {
        return Err(CloneError::SourceNotAlive(*dead));
    }

    let mut seen: HashSet<Entity> = HashSet::new();
    let mut order: Vec<Entity> = Vec::new();
    for &source in sources {
        if seen.insert(source) {
            order.push(source);
        }
        if options.subtree {
            for below in world.descendants(source) {
                if seen.insert(below) {
                    order.push(below);
                }
            }
        }
    }

    let mut members = Vec::with_capacity(order.len());
    for &entity in &order {
        let values = plan
            .components
            .iter()
            .filter_map(|c| c.data.get(world, entity).map(|v| (c.name.as_str(), v)))
            .collect();
        let off = plan
            .components
            .iter()
            .filter(|c| world.is_component_enabled_by_type(entity, c.type_id) == Some(false))
            .map(|c| c.name.as_str())
            .collect();
        // `entity_type_ids` leaves out what is switched off (it already ran
        // its removal), so those are counted here: a registered one is in
        // `plan.known`, an unregistered one cannot be told apart and is not
        // counted, as for any component the registry does not know.
        let unregistered = world
            .entity_type_ids(entity)
            .iter()
            .filter(|t| !plan.known.contains(t))
            .count();
        let required = required
            .iter()
            .filter_map(|&t| Some((t, !world.is_component_enabled_by_type(entity, t)?)))
            .collect();
        members.push(Member {
            source: entity,
            values,
            off,
            unregistered,
            required,
        });
    }

    let mut links = Vec::new();
    for &parent in &order {
        for &child in world.children(parent) {
            if seen.contains(&child) {
                links.push((child, parent));
            }
        }
    }

    let roots = order
        .iter()
        .copied()
        .filter(|e| !matches!(world.parent(*e), Some(p) if seen.contains(&p)))
        .collect();

    Ok(Gathered {
        members,
        links,
        roots,
    })
}

fn place(
    dest: &mut World,
    plan: &ClonePlan,
    gathered: Gathered<'_>,
    options: &CloneOptions,
    outside: Outside,
) -> CloneReport {
    let mut map = EntityMap::new(outside);
    let mut skipped = Vec::new();

    // Every copy exists before any value is remapped, so a handle to an
    // entity later in the list already has its copy.
    for member in &gathered.members {
        let copy = dest.spawn();
        map.insert(member.source, copy);
    }

    // What each copy was given, and what its original holds that something
    // requires, for the fill below.
    let mut fills = Vec::new();
    for member in gathered.members {
        let copy = map
            .get(member.source)
            .expect("every member was given a copy above");
        let mut given = Vec::new();
        if member.unregistered > 0 {
            skipped.push(Skipped {
                source: member.source,
                reason: SkipReason::Unregistered {
                    count: member.unregistered,
                },
            });
        }
        for (name, mut value) in member.values {
            let Some(&index) = plan.by_name.get(name) else {
                skipped.push(Skipped {
                    source: member.source,
                    reason: SkipReason::NotInDestination {
                        component: name.to_string(),
                    },
                });
                continue;
            };
            let type_id = plan.components[index].type_id;
            let result = plan
                .schema
                .map_named(name, &mut value, &mut map)
                .map_err(ComponentReflectError::from)
                .and_then(|()| {
                    // A copy holds what its original holds: writing one
                    // component pulls nothing else in (`required.rs`).
                    dest.required.set_copying(Some((copy, type_id)));
                    let written = plan.components[index].data.insert(dest, copy, &value);
                    dest.required.set_copying(None);
                    written
                });
            if result.is_ok() {
                given.push(type_id);
            }
            match result {
                Err(error) => skipped.push(Skipped {
                    source: member.source,
                    reason: SkipReason::Failed {
                        component: name.to_string(),
                        error,
                    },
                }),
                // Carry the off state (`toggle.rs`): the copy was inserted on.
                Ok(()) if member.off.contains(&name) => {
                    if dest
                        .set_component_enabled_by_type(copy, type_id, false)
                        .is_err()
                    {
                        skipped.push(Skipped {
                            source: member.source,
                            reason: SkipReason::NotToggleableInDestination {
                                component: name.to_string(),
                            },
                        });
                    }
                }
                Ok(()) => {}
            }
        }
        if !member.required.is_empty() {
            fills.push((copy, given, member.required));
        }
    }

    let mut link = |dest: &mut World, source: Entity, parent: Entity, copy: Entity| {
        if let Err(e) = dest.set_parent(copy, parent) {
            skipped.push(Skipped {
                source,
                reason: SkipReason::Failed {
                    component: CHILD_OF.to_string(),
                    error: ComponentReflectError::from(e),
                },
            });
        }
    };
    for (child, parent) in gathered.links {
        if let (Some(c), Some(p)) = (map.get(child), map.get(parent)) {
            // The original has this link, so like a value it pulls nothing in.
            dest.required
                .set_copying(Some((c, TypeId::of::<ChildOf>())));
            link(dest, child, p, c);
            dest.required.set_copying(None);
        }
    }
    if let Some(parent) = options.parent {
        for root in gathered.roots {
            if let Some(c) = map.get(root) {
                link(dest, root, parent, c);
            }
        }
    }

    // What an original holds that something requires, and the copy could not
    // be given (not registered, say): a default of its own.
    for (copy, mut given, required) in fills {
        if dest.has_static::<ChildOf>(copy) {
            given.push(TypeId::of::<ChildOf>());
        }
        dest.fill_required(copy, &given, &required);
    }

    CloneReport { map, skipped }
}

// ── described entities ──────────────────────────────────────────────────────

/// One entity of a set held as values rather than living in a world. The set
/// is a `Vec` of these; a parent is named by its index in it, and a handle to
/// another member is [`described_handle`] of that index.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DescribedEntity {
    /// Each component's registered name and value. `ChildOf`, `Children` and
    /// `InheritedDisabled` are not here: [`Self::parent`] says it.
    pub components: Vec<(String, Value)>,
    /// The names of the components held switched off (`toggle.rs`).
    pub off: Vec<String>,
    /// The index of the parent in the set; `None` for a root.
    pub parent: Option<usize>,
    /// The registered names of components that something here requires and
    /// this entity does not hold: spawning does not fill them in.
    pub without: Vec<String>,
    /// How many components [`World::describe_subtree`] left out because the
    /// registry does not know them. Spawning ignores it.
    pub unregistered: usize,
}

/// The handle a value in a described set uses for member `index` of that set.
/// It means nothing in a world: its generation is even, and an entity handle
/// a world hands out has an odd one, so it is never another entity's.
#[must_use]
pub fn described_handle(index: usize) -> Entity {
    Entity::from_ffi((2 << 32) | index as u64)
}

// ── World ───────────────────────────────────────────────────────────────────

impl World {
    /// Reads `root` and everything below it as a set of [`DescribedEntity`],
    /// parents before their children and children in order, each with the
    /// entity it was read from. Handles in the values are still this world's.
    ///
    /// # Errors
    /// [`CloneError::SourceNotAlive`] if `root` is not alive.
    pub fn describe_subtree(
        &self,
        plan: &ClonePlan,
        root: Entity,
    ) -> Result<Vec<(Entity, DescribedEntity)>, CloneError> {
        let options = CloneOptions::new().with_subtree();
        let gathered = gather(self, plan, &[root], &options, &[])?;
        let index: HashMap<Entity, usize> = gathered
            .members
            .iter()
            .enumerate()
            .map(|(i, m)| (m.source, i))
            .collect();
        let parents: HashMap<Entity, usize> = gathered
            .links
            .iter()
            .filter_map(|(child, parent)| Some((*child, *index.get(parent)?)))
            .collect();

        Ok(gathered
            .members
            .into_iter()
            .map(|member| {
                let mut held: HashSet<TypeId> = member
                    .values
                    .iter()
                    .filter_map(|(name, _)| plan.type_id_of(name))
                    .collect();
                if self.has_static::<ChildOf>(member.source) {
                    held.insert(TypeId::of::<ChildOf>());
                }
                let missing: HashSet<TypeId> = held
                    .iter()
                    .flat_map(|&t| self.required_type_ids(t))
                    .filter(|t| !held.contains(t))
                    .collect();
                // In the plan's order, so the same entity reads the same way.
                let without = plan
                    .components
                    .iter()
                    .filter(|c| missing.contains(&c.type_id))
                    .map(|c| c.name.clone())
                    .collect();
                // Only what is listed can be listed as off.
                let off = member
                    .off
                    .iter()
                    .filter(|name| member.values.iter().any(|(held, _)| held == *name))
                    .map(|name| name.to_string())
                    .collect();
                let described = DescribedEntity {
                    components: member
                        .values
                        .into_iter()
                        .map(|(name, value)| (name.to_string(), value))
                        .collect(),
                    off,
                    parent: parents.get(&member.source).copied(),
                    without,
                    unregistered: member.unregistered,
                };
                (member.source, described)
            })
            .collect())
    }

    /// Makes the entities `set` describes, the roots as children of `parent`
    /// if one is given. The report's map goes from [`described_handle`] of an
    /// index to the entity made for it.
    ///
    /// A component is inserted as written, pulling nothing in. Then what the
    /// given components and the parent link require, and the entity does not
    /// hold, is filled in with defaults, except what it lists in
    /// [`DescribedEntity::without`]. That covers a required component whose
    /// given value could not be written. A handle that is not
    /// [`described_handle`] of a member becomes [`Entity::dead`], and a parent
    /// index outside the set is ignored.
    ///
    /// # Errors
    /// [`CloneError::ParentNotAlive`]. Nothing changes then. A component that
    /// cannot be written is left out and listed in the report.
    pub fn spawn_described(
        &mut self,
        plan: &ClonePlan,
        set: &[DescribedEntity],
        parent: Option<Entity>,
    ) -> Result<CloneReport, CloneError> {
        let options = CloneOptions {
            subtree: false,
            parent,
        };
        self.check_clone_parent(&options)?;

        let mut members = Vec::with_capacity(set.len());
        let mut links = Vec::new();
        let mut roots = Vec::new();
        for (i, entity) in set.iter().enumerate() {
            let source = described_handle(i);
            let child = match entity.parent {
                Some(p) if p < set.len() => {
                    links.push((source, described_handle(p)));
                    true
                }
                _ => {
                    roots.push(source);
                    parent.is_some()
                }
            };
            let mut given: Vec<TypeId> = entity
                .components
                .iter()
                .filter_map(|(name, _)| plan.type_id_of(name))
                .collect();
            if child {
                given.push(TypeId::of::<ChildOf>());
            }
            let without: HashSet<TypeId> = entity
                .without
                .iter()
                .filter_map(|name| plan.type_id_of(name))
                .collect();
            // A given type stays listed: if its value cannot be written, it
            // is filled like any other. One that was written is left alone.
            let mut required: Vec<(TypeId, bool)> = Vec::new();
            for &from in &given {
                for t in self.required_type_ids(from) {
                    if !without.contains(&t) && !required.iter().any(|(have, _)| *have == t) {
                        required.push((t, false));
                    }
                }
            }
            members.push(Member {
                source,
                values: entity
                    .components
                    .iter()
                    .map(|(name, value)| (name.as_str(), value.clone()))
                    .collect(),
                off: entity.off.iter().map(String::as_str).collect(),
                unregistered: 0,
                required,
            });
        }
        let gathered = Gathered {
            members,
            links,
            roots,
        };
        Ok(place(self, plan, gathered, &options, Outside::Dead))
    }

    /// Copies `source` inside this world, with the registry the world holds
    /// ([`World::set_type_registry`]). One entity, no children, no parent,
    /// unless `options` say otherwise. See the module docs for what the copy
    /// contains, and [`CloneReport`] for what comes back.
    ///
    /// Builds a [`ClonePlan`] from the registry on every call; use
    /// [`Self::clone_entities_with`] to build it once for many.
    ///
    /// # Errors
    /// [`CloneError`] if the world has no registry, `source` is not alive, or
    /// `options.parent` is not alive. Nothing changes then.
    pub fn clone_entity(
        &mut self,
        source: Entity,
        options: &CloneOptions,
    ) -> Result<CloneReport, CloneError> {
        self.clone_entities(&[source], options)
    }

    /// [`Self::clone_entity`] for a set. The copies keep the hierarchy that
    /// was between the originals, and handles between the originals point at
    /// the copies. A source listed twice is copied once.
    pub fn clone_entities(
        &mut self,
        sources: &[Entity],
        options: &CloneOptions,
    ) -> Result<CloneReport, CloneError> {
        let plan = ClonePlan::of_world(self)?;
        self.clone_entities_with(&plan, sources, options)
    }

    /// [`Self::clone_entities`] with a plan built earlier.
    pub fn clone_entities_with(
        &mut self,
        plan: &ClonePlan,
        sources: &[Entity],
        options: &CloneOptions,
    ) -> Result<CloneReport, CloneError> {
        self.check_clone_parent(options)?;
        let required = self.required.targets();
        let gathered = gather(self, plan, sources, options, &required)?;
        Ok(place(self, plan, gathered, options, Outside::Keep))
    }

    /// Copies `sources`, entities of `from`, into this world, with the
    /// registry each world holds. A component is matched to its copy by its
    /// registered name, so the destination's registry decides what the copy
    /// can hold. A handle to an entity that was not copied becomes
    /// [`Entity::dead`]. `options.parent` is an entity of **this** world.
    ///
    /// # Errors
    /// [`CloneError`] if either world has no registry, a source is not alive
    /// in `from`, or `options.parent` is not alive in this world. Nothing
    /// changes then.
    pub fn copy_entities_from(
        &mut self,
        from: &World,
        sources: &[Entity],
        options: &CloneOptions,
    ) -> Result<CloneReport, CloneError> {
        let plan = ClonePlan::of_world(self)?;
        let from_plan = ClonePlan::of_world(from)?;
        self.copy_entities_from_with(&plan, from, &from_plan, sources, options)
    }

    /// [`Self::copy_entities_from`] with plans built earlier: `plan` for this
    /// world, `from_plan` for `from`.
    pub fn copy_entities_from_with(
        &mut self,
        plan: &ClonePlan,
        from: &World,
        from_plan: &ClonePlan,
        sources: &[Entity],
        options: &CloneOptions,
    ) -> Result<CloneReport, CloneError> {
        self.check_clone_parent(options)?;
        let required = self.required.targets();
        let gathered = gather(from, from_plan, sources, options, &required)?;
        Ok(place(self, plan, gathered, options, Outside::Dead))
    }

    fn check_clone_parent(&self, options: &CloneOptions) -> Result<(), CloneError> {
        match options.parent {
            Some(p) if !self.is_alive(p) => Err(CloneError::ParentNotAlive(p)),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflect::{register_component, register_core_components, register_shell_component};
    use mid_reflect::{impl_reflect_newtype, impl_reflect_struct};

    // ── test components ────────────────────────────────────────────────

    /// No handles in it.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Health {
        current: u32,
        max: u32,
    }
    impl_reflect_struct!("test::Health" => Health { current: u32, max: u32 });

    /// The destination's idea of `test::Health`: one field short.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct SmallHealth {
        current: u32,
    }
    impl_reflect_struct!("test::Health" => SmallHealth { current: u32 });

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Target(Entity);
    impl_reflect_newtype!("test::Target" => Target(Entity));

    #[derive(Debug, Clone, PartialEq)]
    struct Follow {
        leader: Option<Entity>,
        buddies: Vec<Entity>,
        speed: f32,
    }
    impl_reflect_struct!("test::Follow" => Follow {
        leader: Option<Entity>,
        buddies: Vec<Entity>,
        speed: f32
    });

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Squad([Entity; 2]);
    impl_reflect_newtype!("test::Squad" => Squad([Entity; 2]));

    #[derive(Debug, Clone, PartialEq)]
    struct Inner {
        who: Entity,
    }
    impl_reflect_struct!("test::Inner" => Inner { who: Entity });

    #[derive(Debug, Clone, PartialEq)]
    struct Outer {
        label: String,
        inner: Inner,
        extra: Vec<Inner>,
    }
    impl_reflect_struct!("test::Outer" => Outer {
        label: String,
        inner: Inner,
        extra: Vec<Inner>
    });

    /// Contains itself.
    #[derive(Debug, Clone, PartialEq)]
    struct Tree {
        who: Option<Entity>,
        kids: Vec<Tree>,
    }
    impl_reflect_struct!("test::Tree" => Tree { who: Option<Entity>, kids: Vec<Tree> });

    /// Two types that contain each other, with the handle on one side only.
    #[derive(Debug, Clone, PartialEq)]
    struct Ping {
        pongs: Vec<Pong>,
        who: Entity,
    }
    impl_reflect_struct!("test::Ping" => Ping { pongs: Vec<Pong>, who: Entity });
    #[derive(Debug, Clone, PartialEq)]
    struct Pong {
        pings: Vec<Ping>,
    }
    impl_reflect_struct!("test::Pong" => Pong { pings: Vec<Ping> });

    /// A handle stored as a bare number: only the hand-written mapping finds
    /// it.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct RawLink(u64);
    impl_reflect_newtype!("test::RawLink" => RawLink(u64));
    impl MapEntities for RawLink {
        fn map_entities(&mut self, mapper: &mut dyn EntityMapper) {
            self.0 = mapper.map_entity(Entity::from_ffi(self.0)).as_ffi();
        }
    }

    /// Two handles, of which the hand-written mapping moves only the first.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Pair {
        first: Entity,
        second: Entity,
    }
    impl_reflect_struct!("test::Pair" => Pair { first: Entity, second: Entity });
    impl MapEntities for Pair {
        fn map_entities(&mut self, mapper: &mut dyn EntityMapper) {
            self.first = mapper.map_entity(self.first);
        }
    }

    /// Sparse Shell, with a handle.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Shelf(Entity);
    impl_reflect_newtype!("test::Shelf" => Shelf(Entity));

    /// Held by entities, never registered.
    #[allow(dead_code)]
    struct HiddenCore(u8);
    #[allow(dead_code)]
    struct HiddenShell(u8);

    fn registry() -> TypeRegistry {
        let mut r = TypeRegistry::new();
        register_core_components(&mut r).unwrap();
        register_component::<Health>(&mut r).unwrap();
        register_component::<Target>(&mut r).unwrap();
        register_component::<Follow>(&mut r).unwrap();
        register_component::<Squad>(&mut r).unwrap();
        register_component::<Outer>(&mut r).unwrap();
        register_component::<Tree>(&mut r).unwrap();
        register_component::<RawLink>(&mut r).unwrap();
        register_component::<Pair>(&mut r).unwrap();
        register_shell_component::<Shelf>(&mut r).unwrap();
        r.register::<Pong>().unwrap();
        assert!(register_map_entities::<RawLink>(&mut r));
        assert!(register_map_entities::<Pair>(&mut r));
        r
    }

    fn world() -> World {
        let mut w = World::new();
        w.set_type_registry(registry());
        w
    }

    fn health(current: u32) -> Health {
        Health { current, max: 100 }
    }

    fn with_health(w: &mut World, current: u32) -> Entity {
        let e = w.spawn();
        w.insert_static(e, health(current));
        e
    }

    /// The `current` of each entity's `Health`, for checking an order.
    fn currents(w: &World, entities: &[Entity]) -> Vec<u32> {
        entities
            .iter()
            .map(|e| w.get_static::<Health>(*e).unwrap().current)
            .collect()
    }

    fn one(w: &mut World, e: Entity) -> Entity {
        let report = w.clone_entity(e, &CloneOptions::default()).unwrap();
        report.copy_of(e).unwrap()
    }

    // ── one entity ─────────────────────────────────────────────────────

    #[test]
    fn the_entity_name_in_this_file_is_the_one_the_registry_uses() {
        assert_eq!(ENTITY, <Entity as Reflect>::info().unwrap().name);
        assert_eq!(CHILD_OF, "mid_ecs::ChildOf");
    }

    #[test]
    fn a_clone_has_the_same_components_and_is_a_different_entity() {
        let mut w = world();
        let a = w.spawn();
        w.insert_static(a, health(7));
        w.insert(a, Shelf(a));
        let copy = one(&mut w, a);
        assert_ne!(copy, a);
        assert!(w.is_alive(copy));
        assert_eq!(w.get_static::<Health>(copy), Some(&health(7)));
        assert_eq!(w.get::<Shelf>(copy), Some(&Shelf(copy)));
        // The original is as it was.
        assert_eq!(w.get_static::<Health>(a), Some(&health(7)));
        assert_eq!(w.get::<Shelf>(a), Some(&Shelf(a)));
    }

    #[test]
    fn a_clone_of_a_bare_entity_is_a_bare_entity() {
        let mut w = world();
        let a = w.spawn();
        let before = w.entity_count();
        let copy = one(&mut w, a);
        assert_eq!(w.entity_count(), before + 1);
        assert_eq!(w.static_component_types(copy).count(), 0);
    }

    #[test]
    fn the_default_is_one_entity_no_children_and_no_parent() {
        let mut w = world();
        let root = with_health(&mut w, 1);
        let kid = with_health(&mut w, 2);
        w.set_parent(kid, root).unwrap();

        let before = w.entity_count();
        let kid_copy = one(&mut w, kid);
        assert_eq!(
            w.parent(kid_copy),
            None,
            "the original's parent is not kept"
        );
        assert_eq!(w.children(root), &[kid], "and the parent gained no child");

        let root_copy = one(&mut w, root);
        assert!(w.children(root_copy).is_empty(), "no children");
        assert_eq!(w.entity_count(), before + 2);
    }

    #[test]
    fn a_clone_is_complete_when_everything_it_holds_is_registered() {
        let mut w = world();
        let a = with_health(&mut w, 1);
        let report = w.clone_entity(a, &CloneOptions::default()).unwrap();
        assert!(report.is_complete());
        assert!(report.skipped.is_empty());
        assert_eq!(report.map.len(), 1);
    }

    // ── handles ────────────────────────────────────────────────────────

    #[test]
    fn a_handle_inside_the_set_points_at_the_copy() {
        let mut w = world();
        let a = w.spawn();
        let b = with_health(&mut w, 2);
        w.insert_static(a, Target(b));
        let report = w.clone_entities(&[a, b], &CloneOptions::default()).unwrap();
        let (a2, b2) = (report.copy_of(a).unwrap(), report.copy_of(b).unwrap());
        assert_eq!(w.get_static::<Target>(a2), Some(&Target(b2)));
        assert_eq!(w.get_static::<Target>(a), Some(&Target(b)), "the original");
    }

    #[test]
    fn a_handle_outside_the_set_is_kept_inside_one_world() {
        let mut w = world();
        let a = w.spawn();
        let outside = with_health(&mut w, 9);
        w.insert_static(a, Target(outside));
        let a2 = one(&mut w, a);
        assert_eq!(w.get_static::<Target>(a2), Some(&Target(outside)));
    }

    #[test]
    fn a_handle_to_the_entity_itself_points_at_its_copy() {
        let mut w = world();
        let a = w.spawn();
        w.insert_static(a, Target(a));
        w.insert(a, Shelf(a));
        let a2 = one(&mut w, a);
        assert_eq!(w.get_static::<Target>(a2), Some(&Target(a2)));
        assert_eq!(w.get::<Shelf>(a2), Some(&Shelf(a2)));
    }

    #[test]
    fn handles_are_found_in_options_lists_arrays_and_nested_structs() {
        let mut w = world();
        let a = w.spawn();
        let b = w.spawn();
        let c = w.spawn();
        let stranger = w.spawn();
        w.insert_static(
            a,
            Follow {
                leader: Some(b),
                buddies: vec![c, stranger, b],
                speed: 2.5,
            },
        );
        w.insert_static(b, Squad([a, c]));
        w.insert_static(
            c,
            Outer {
                label: "keep me".to_string(),
                inner: Inner { who: a },
                extra: vec![Inner { who: b }, Inner { who: stranger }],
            },
        );
        let report = w
            .clone_entities(&[a, b, c], &CloneOptions::default())
            .unwrap();
        let (a2, b2, c2) = (
            report.copy_of(a).unwrap(),
            report.copy_of(b).unwrap(),
            report.copy_of(c).unwrap(),
        );
        assert_eq!(
            w.get_static::<Follow>(a2),
            Some(&Follow {
                leader: Some(b2),
                buddies: vec![c2, stranger, b2],
                speed: 2.5,
            })
        );
        assert_eq!(w.get_static::<Squad>(b2), Some(&Squad([a2, c2])));
        assert_eq!(
            w.get_static::<Outer>(c2),
            Some(&Outer {
                label: "keep me".to_string(),
                inner: Inner { who: a2 },
                extra: vec![Inner { who: b2 }, Inner { who: stranger }],
            })
        );
    }

    #[test]
    fn an_empty_option_and_empty_lists_copy_as_they_are() {
        let mut w = world();
        let a = w.spawn();
        let want = Follow {
            leader: None,
            buddies: Vec::new(),
            speed: 0.0,
        };
        w.insert_static(a, want.clone());
        let a2 = one(&mut w, a);
        assert_eq!(w.get_static::<Follow>(a2), Some(&want));
    }

    #[test]
    fn a_type_that_contains_itself_is_walked_to_the_bottom() {
        let mut w = world();
        let a = w.spawn();
        let b = w.spawn();
        w.insert_static(
            a,
            Tree {
                who: None,
                kids: vec![
                    Tree {
                        who: Some(a),
                        kids: vec![Tree {
                            who: Some(b),
                            kids: Vec::new(),
                        }],
                    },
                    Tree {
                        who: None,
                        kids: Vec::new(),
                    },
                ],
            },
        );
        let report = w.clone_entities(&[a, b], &CloneOptions::default()).unwrap();
        let (a2, b2) = (report.copy_of(a).unwrap(), report.copy_of(b).unwrap());
        let tree = w.get_static::<Tree>(a2).unwrap();
        assert_eq!(tree.kids[0].who, Some(a2));
        assert_eq!(tree.kids[0].kids[0].who, Some(b2));
        assert_eq!(tree.kids[1].who, None);
    }

    #[test]
    fn two_types_that_contain_each_other_are_both_known_to_hold_handles() {
        let schema = EntitySchema::new(&registry());
        assert!(schema.holds_entities("test::Ping"));
        assert!(schema.holds_entities("test::Pong"), "only through Ping");

        let mut w = World::new();
        let a = w.spawn();
        let b = w.spawn();
        let mut map = EntityMap::new(Outside::Keep);
        map.insert(a, b);
        let mut value = Pong {
            pings: vec![Ping {
                pongs: Vec::new(),
                who: a,
            }],
        }
        .to_value();
        schema
            .map_named("test::Pong", &mut value, &mut map)
            .unwrap();
        let got = Pong::from_value(&value).unwrap();
        assert_eq!(got.pings[0].who, b);
    }

    // ── hand-written mapping ───────────────────────────────────────────

    #[test]
    fn a_handle_stored_as_a_number_is_found_by_the_hand_written_mapping() {
        let mut w = world();
        let a = w.spawn();
        let b = w.spawn();
        w.insert_static(a, RawLink(b.as_ffi()));
        let report = w.clone_entities(&[a, b], &CloneOptions::default()).unwrap();
        let (a2, b2) = (report.copy_of(a).unwrap(), report.copy_of(b).unwrap());
        assert_eq!(
            w.get_static::<RawLink>(a2),
            Some(&RawLink(b2.as_ffi())),
            "the number followed the copy"
        );
    }

    #[test]
    fn without_the_hand_written_mapping_a_number_is_only_a_number() {
        // The same type registered with no `ReflectMapEntities`.
        let mut r = TypeRegistry::new();
        register_component::<RawLink>(&mut r).unwrap();
        let mut w = World::new();
        w.set_type_registry(r);
        let a = w.spawn();
        let b = w.spawn();
        w.insert_static(a, RawLink(b.as_ffi()));
        let report = w.clone_entities(&[a, b], &CloneOptions::default()).unwrap();
        let a2 = report.copy_of(a).unwrap();
        assert_eq!(w.get_static::<RawLink>(a2), Some(&RawLink(b.as_ffi())));
    }

    #[test]
    fn the_hand_written_mapping_replaces_the_automatic_search() {
        // `Pair` has two handle fields; its mapping moves only `first`.
        let mut w = world();
        let a = w.spawn();
        let b = w.spawn();
        w.insert_static(
            a,
            Pair {
                first: b,
                second: b,
            },
        );
        let report = w.clone_entities(&[a, b], &CloneOptions::default()).unwrap();
        let (a2, b2) = (report.copy_of(a).unwrap(), report.copy_of(b).unwrap());
        assert_eq!(
            w.get_static::<Pair>(a2),
            Some(&Pair {
                first: b2,
                second: b
            })
        );
    }

    #[test]
    fn registering_the_mapping_for_a_type_that_is_not_registered_does_nothing() {
        let mut r = TypeRegistry::new();
        assert!(!register_map_entities::<RawLink>(&mut r));
        assert!(!EntitySchema::new(&r).holds_entities("test::RawLink"));
    }

    // ── what the schema knows ──────────────────────────────────────────

    #[test]
    fn the_schema_lists_the_types_that_can_hold_a_handle() {
        let schema = EntitySchema::new(&registry());
        for name in [
            "mid_ecs::Entity",
            "mid_ecs::ChildOf",
            "test::Target",
            "test::Follow",
            "test::Squad",
            "test::Inner",
            "test::Outer",
            "test::Tree",
            "test::RawLink",
            "test::Pair",
            "test::Shelf",
        ] {
            assert!(schema.holds_entities(name), "{name}");
        }
        for name in ["test::Health", "test::Nothing", "mid_ecs::LocalTransform"] {
            assert!(!schema.holds_entities(name), "{name}");
        }
    }

    #[test]
    fn a_value_with_no_handles_is_left_as_it_is() {
        let schema = EntitySchema::new(&registry());
        let mut value = health(3).to_value();
        let before = value.clone();
        let mut map = EntityMap::new(Outside::Dead);
        schema
            .map_named("test::Health", &mut value, &mut map)
            .unwrap();
        assert_eq!(value, before);
    }

    #[test]
    fn a_value_of_the_wrong_shape_is_an_error_that_names_the_field() {
        let schema = EntitySchema::new(&registry());
        let mut map = EntityMap::new(Outside::Keep);

        let mut not_a_map = Value::Int(3);
        assert!(schema
            .map_named("test::Inner", &mut not_a_map, &mut map)
            .is_err());

        let mut missing = Value::Map(Vec::new());
        let err = schema
            .map_named("test::Inner", &mut missing, &mut map)
            .unwrap_err();
        assert!(matches!(&err.kind, ErrorKind::MissingField(f) if f == "who"));

        let mut bad_handle = Value::Map(vec![("who".to_string(), Value::Str("x".to_string()))]);
        let err = schema
            .map_named("test::Inner", &mut bad_handle, &mut map)
            .unwrap_err();
        assert_eq!(err.path_string(), "who");

        let mut bad_list = Value::Map(vec![
            ("leader".to_string(), Value::Null),
            ("buddies".to_string(), Value::Int(1)),
            ("speed".to_string(), Value::Float(0.0)),
        ]);
        assert!(schema
            .map_named("test::Follow", &mut bad_list, &mut map)
            .is_err());
    }

    #[test]
    fn a_bad_handle_inside_a_list_is_reported_with_its_place() {
        let schema = EntitySchema::new(&registry());
        let mut map = EntityMap::new(Outside::Keep);
        let mut value = Value::Map(vec![
            ("leader".to_string(), Value::Null),
            (
                "buddies".to_string(),
                Value::List(vec![
                    Entity::from_ffi((1 << 32) | 1).to_value(),
                    Value::Str("not a handle".to_string()),
                ]),
            ),
            ("speed".to_string(), Value::Float(0.0)),
        ]);
        let err = schema
            .map_named("test::Follow", &mut value, &mut map)
            .unwrap_err();
        assert_eq!(err.path_string(), "buddies[1]");
    }

    // ── hierarchy ──────────────────────────────────────────────────────

    /// root with children `a b c`, and `b` with children `x y`.
    fn family(w: &mut World) -> (Entity, [Entity; 3], [Entity; 2]) {
        let root = with_health(w, 0);
        let kids = [with_health(w, 1), with_health(w, 2), with_health(w, 3)];
        let grand = [with_health(w, 21), with_health(w, 22)];
        for k in kids {
            w.set_parent(k, root).unwrap();
        }
        for g in grand {
            w.set_parent(g, kids[1]).unwrap();
        }
        (root, kids, grand)
    }

    #[test]
    fn a_subtree_clone_copies_everything_below_in_the_same_order() {
        let mut w = world();
        let (root, kids, grand) = family(&mut w);
        let before = w.entity_count();
        let report = w
            .clone_entity(root, &CloneOptions::new().with_subtree())
            .unwrap();
        assert_eq!(w.entity_count(), before + 6);
        assert_eq!(report.map.len(), 6);
        assert!(report.is_complete());

        let root2 = report.copy_of(root).unwrap();
        assert_eq!(w.parent(root2), None);
        assert_eq!(currents(&w, w.children(root2)), vec![1, 2, 3]);
        let kids2: Vec<Entity> = kids.iter().map(|k| report.copy_of(*k).unwrap()).collect();
        assert_eq!(w.children(root2), kids2.as_slice());
        let b2 = kids2[1];
        assert_eq!(currents(&w, w.children(b2)), vec![21, 22]);
        let grand2: Vec<Entity> = grand.iter().map(|g| report.copy_of(*g).unwrap()).collect();
        assert_eq!(w.children(b2), grand2.as_slice());
        // The original tree did not change.
        assert_eq!(w.children(root), &kids);
        assert_eq!(w.children(kids[1]), &grand);
    }

    #[test]
    fn the_copy_of_a_child_belongs_to_the_copy_of_its_parent_not_the_original() {
        let mut w = world();
        let (root, kids, _) = family(&mut w);
        let report = w
            .clone_entity(root, &CloneOptions::new().with_subtree())
            .unwrap();
        for k in kids {
            let k2 = report.copy_of(k).unwrap();
            assert_eq!(w.parent(k2), report.copy_of(root));
        }
    }

    #[test]
    fn a_clone_can_go_under_a_parent_as_its_last_child() {
        let mut w = world();
        let home = with_health(&mut w, 100);
        let first = with_health(&mut w, 101);
        w.set_parent(first, home).unwrap();
        let src = with_health(&mut w, 5);
        let report = w
            .clone_entity(src, &CloneOptions::new().under(home))
            .unwrap();
        let copy = report.copy_of(src).unwrap();
        assert_eq!(w.children(home), &[first, copy]);
        assert_eq!(w.parent(copy), Some(home));
        assert_eq!(w.parent(src), None, "the original did not move");
    }

    #[test]
    fn a_clone_of_a_child_goes_under_the_new_parent_and_leaves_the_old_one() {
        let mut w = world();
        let old = with_health(&mut w, 1);
        let child = with_health(&mut w, 2);
        w.set_parent(child, old).unwrap();
        let home = with_health(&mut w, 3);
        let report = w
            .clone_entity(child, &CloneOptions::new().under(home))
            .unwrap();
        let copy = report.copy_of(child).unwrap();
        assert_eq!(w.parent(copy), Some(home));
        assert_eq!(w.children(old), &[child], "the original stayed");
    }

    #[test]
    fn every_root_of_a_set_goes_under_the_parent_in_the_order_given() {
        let mut w = world();
        let home = with_health(&mut w, 100);
        let a = with_health(&mut w, 1);
        let b = with_health(&mut w, 2);
        let c = with_health(&mut w, 3);
        let report = w
            .clone_entities(&[a, b, c], &CloneOptions::new().under(home))
            .unwrap();
        let copies: Vec<Entity> = [a, b, c]
            .iter()
            .map(|e| report.copy_of(*e).unwrap())
            .collect();
        assert_eq!(w.children(home), copies.as_slice());
    }

    #[test]
    fn a_subtree_clone_under_a_parent_attaches_only_the_root() {
        let mut w = world();
        let (root, _, _) = family(&mut w);
        let home = with_health(&mut w, 100);
        let report = w
            .clone_entity(root, &CloneOptions::new().with_subtree().under(home))
            .unwrap();
        let root2 = report.copy_of(root).unwrap();
        assert_eq!(w.children(home), &[root2]);
        assert_eq!(w.children(root2).len(), 3);
        assert_eq!(w.parent(root2), Some(home));
    }

    #[test]
    fn a_clone_can_go_under_something_inside_the_tree_it_was_copied_from() {
        let mut w = world();
        let (root, kids, _) = family(&mut w);
        let report = w
            .clone_entity(root, &CloneOptions::new().with_subtree().under(kids[0]))
            .unwrap();
        let root2 = report.copy_of(root).unwrap();
        assert_eq!(w.parent(root2), Some(kids[0]));
        assert_eq!(w.children(kids[0]), &[root2]);
    }

    #[test]
    fn a_set_keeps_the_hierarchy_between_its_members_and_cuts_the_rest() {
        let mut w = world();
        let (root, kids, _) = family(&mut w);
        // Only `b` and one of its children: `b`'s parent is not in the set.
        let x = w.children(kids[1])[0];
        let report = w
            .clone_entities(&[kids[1], x], &CloneOptions::default())
            .unwrap();
        let (b2, x2) = (report.copy_of(kids[1]).unwrap(), report.copy_of(x).unwrap());
        assert_eq!(w.parent(b2), None, "cut from the original parent");
        assert_eq!(w.parent(x2), Some(b2), "kept between members");
        assert_eq!(w.children(b2), &[x2], "and only the member came along");
        assert_eq!(w.children(root).len(), 3);
    }

    #[test]
    fn sibling_order_follows_the_original_not_the_order_of_the_list() {
        let mut w = world();
        let (root, kids, _) = family(&mut w);
        let report = w
            .clone_entities(&[kids[2], root, kids[0], kids[1]], &CloneOptions::default())
            .unwrap();
        let root2 = report.copy_of(root).unwrap();
        assert_eq!(currents(&w, w.children(root2)), vec![1, 2, 3]);
    }

    #[test]
    fn a_source_listed_twice_or_also_below_another_is_copied_once() {
        let mut w = world();
        let (root, kids, _) = family(&mut w);
        let before = w.entity_count();
        let report = w
            .clone_entities(&[root, kids[1], root], &CloneOptions::new().with_subtree())
            .unwrap();
        assert_eq!(report.map.len(), 6);
        assert_eq!(w.entity_count(), before + 6);
    }

    #[test]
    fn the_hierarchy_is_copied_even_when_the_registry_does_not_know_childof() {
        let mut r = TypeRegistry::new();
        register_component::<Health>(&mut r).unwrap();
        let mut w = World::new();
        w.set_type_registry(r);
        let (root, _, _) = family(&mut w);
        let report = w
            .clone_entity(root, &CloneOptions::new().with_subtree())
            .unwrap();
        let root2 = report.copy_of(root).unwrap();
        assert_eq!(currents(&w, w.children(root2)), vec![1, 2, 3]);
        assert!(report.is_complete(), "ChildOf and Children are not skipped");
    }

    // ── what is left out ───────────────────────────────────────────────

    #[test]
    fn components_nobody_registered_are_left_out_and_counted() {
        let mut w = world();
        let a = with_health(&mut w, 4);
        w.insert_static(a, HiddenCore(1));
        w.insert(a, HiddenShell(2));
        let clean = with_health(&mut w, 5);

        let report = w
            .clone_entities(&[a, clean], &CloneOptions::default())
            .unwrap();
        let a2 = report.copy_of(a).unwrap();
        assert_eq!(
            w.get_static::<Health>(a2),
            Some(&health(4)),
            "the rest came"
        );
        assert!(!w.has_static::<HiddenCore>(a2));
        assert!(!w.has::<HiddenShell>(a2));
        assert_eq!(
            report.skipped,
            vec![Skipped {
                source: a,
                reason: SkipReason::Unregistered { count: 2 }
            }]
        );
        assert!(!report.is_complete());
    }

    // ── errors ─────────────────────────────────────────────────────────

    #[test]
    fn a_world_without_a_registry_cannot_clone() {
        let mut w = World::new();
        let a = w.spawn();
        assert_eq!(
            w.clone_entity(a, &CloneOptions::default()).unwrap_err(),
            CloneError::NoRegistry
        );
        assert_eq!(w.entity_count(), 1);
        assert!(matches!(
            ClonePlan::of_world(&w),
            Err(CloneError::NoRegistry)
        ));
    }

    #[test]
    fn a_dead_source_changes_nothing() {
        let mut w = world();
        let a = with_health(&mut w, 1);
        let gone = with_health(&mut w, 2);
        w.despawn(gone);
        let before = w.entity_count();
        assert_eq!(
            w.clone_entities(&[a, gone], &CloneOptions::default())
                .unwrap_err(),
            CloneError::SourceNotAlive(gone)
        );
        assert_eq!(w.entity_count(), before);
    }

    #[test]
    fn a_dead_parent_changes_nothing() {
        let mut w = world();
        let a = with_health(&mut w, 1);
        let gone = w.spawn();
        w.despawn(gone);
        let before = w.entity_count();
        assert_eq!(
            w.clone_entity(a, &CloneOptions::new().under(gone))
                .unwrap_err(),
            CloneError::ParentNotAlive(gone)
        );
        assert_eq!(w.entity_count(), before);
    }

    #[test]
    fn an_empty_set_is_an_empty_report() {
        let mut w = world();
        let report = w.clone_entities(&[], &CloneOptions::default()).unwrap();
        assert!(report.map.is_empty());
        assert!(report.is_complete());
    }

    #[test]
    fn the_errors_say_what_they_are() {
        let mut w = World::new();
        let e = w.spawn();
        assert!(CloneError::NoRegistry.to_string().contains("registry"));
        assert!(CloneError::SourceNotAlive(e)
            .to_string()
            .contains("not alive"));
        assert!(CloneError::ParentNotAlive(e).to_string().contains("under"));
        let skip = SkipReason::Unregistered { count: 3 };
        assert!(skip.to_string().contains('3'));
        let skip = SkipReason::NotInDestination {
            component: "x::Y".to_string(),
        };
        assert!(skip.to_string().contains("x::Y"));
    }

    // ── switched-off components ────────────────────────────────────────

    #[test]
    fn a_clone_keeps_a_component_off_that_was_off_in_the_original() {
        let mut w = world();
        w.register_toggleable::<Health>().unwrap();
        w.register_toggleable::<Shelf>().unwrap();
        let a = with_health(&mut w, 4);
        let target = w.spawn();
        w.insert(a, Shelf(target));
        let kept_on = w.spawn();
        w.insert_static(kept_on, health(9));

        w.set_component_enabled::<Health>(a, false).unwrap();
        w.set_component_enabled::<Shelf>(a, false).unwrap();

        let report = w
            .clone_entities(&[a, kept_on], &CloneOptions::default())
            .unwrap();
        assert!(report.is_complete(), "{:?}", report.skipped);
        let (a2, on2) = (report.copy_of(a).unwrap(), report.copy_of(kept_on).unwrap());
        assert_eq!(w.get_static::<Health>(a2), Some(&health(4)), "value copied");
        assert_eq!(w.is_component_enabled::<Health>(a2), Some(false));
        assert_eq!(w.is_component_enabled::<Shelf>(a2), Some(false));
        assert_eq!(w.is_component_enabled::<Health>(on2), Some(true));
        // Each copy is its own: switching the original back on leaves it off.
        w.set_component_enabled::<Health>(a, true).unwrap();
        assert_eq!(w.is_component_enabled::<Health>(a2), Some(false));
        // And a query sees the original and the second copy only.
        assert_eq!(w.query_data::<&Health>().count(), 3);
    }

    #[test]
    fn a_copy_between_worlds_carries_the_off_state_when_the_destination_allows_it() {
        let mut src = world();
        src.register_toggleable::<Health>().unwrap();
        let a = with_health(&mut src, 6);
        src.set_component_enabled::<Health>(a, false).unwrap();

        let mut dst = world();
        dst.register_toggleable::<Health>().unwrap();
        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        assert!(report.is_complete(), "{:?}", report.skipped);
        let a2 = report.copy_of(a).unwrap();
        assert_eq!(dst.get_static::<Health>(a2), Some(&health(6)));
        assert_eq!(dst.is_component_enabled::<Health>(a2), Some(false));
        assert_eq!(dst.query_data::<&Health>().count(), 0);
    }

    #[test]
    fn a_copy_into_a_world_that_cannot_switch_the_type_holds_it_on_and_says_so() {
        let mut src = world();
        src.register_toggleable::<Health>().unwrap();
        let a = with_health(&mut src, 6);
        src.set_component_enabled::<Health>(a, false).unwrap();

        let mut dst = world();
        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        let a2 = report.copy_of(a).unwrap();
        assert_eq!(
            dst.get_static::<Health>(a2),
            Some(&health(6)),
            "the value is there"
        );
        assert_eq!(dst.is_component_enabled::<Health>(a2), Some(true), "and on");
        assert_eq!(report.skipped.len(), 1);
        assert_eq!(report.skipped[0].source, a);
        assert_eq!(
            report.skipped[0].reason,
            SkipReason::NotToggleableInDestination {
                component: "test::Health".to_string()
            }
        );
        assert!(!report.is_complete());
        assert!(report.skipped[0]
            .reason
            .to_string()
            .contains("test::Health"));
    }

    #[test]
    fn a_source_that_cannot_switch_a_type_has_nothing_to_carry() {
        let mut src = world();
        let a = with_health(&mut src, 2);
        let mut dst = world();
        dst.register_toggleable::<Health>().unwrap();
        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        assert!(report.is_complete());
        let a2 = report.copy_of(a).unwrap();
        assert_eq!(dst.is_component_enabled::<Health>(a2), Some(true));
    }

    // ── between worlds ─────────────────────────────────────────────────

    #[test]
    fn a_copy_into_another_world_has_the_values_and_the_remapped_handles() {
        let mut src = world();
        let a = src.spawn();
        let b = with_health(&mut src, 8);
        src.insert_static(a, Target(b));
        src.insert_static(a, health(3));

        let mut dst = world();
        dst.spawn();
        let report = dst
            .copy_entities_from(&src, &[a, b], &CloneOptions::default())
            .unwrap();
        let (a2, b2) = (report.copy_of(a).unwrap(), report.copy_of(b).unwrap());
        assert!(dst.is_alive(a2) && dst.is_alive(b2));
        assert_eq!(dst.get_static::<Target>(a2), Some(&Target(b2)));
        assert_eq!(dst.get_static::<Health>(a2), Some(&health(3)));
        assert_eq!(dst.get_static::<Health>(b2), Some(&health(8)));
        assert_eq!(dst.entity_count(), 3);
        assert_eq!(src.entity_count(), 2, "the source world is untouched");
    }

    #[test]
    fn a_handle_outside_the_set_is_dead_in_the_other_world() {
        let mut src = world();
        let a = src.spawn();
        let outside = with_health(&mut src, 8);
        src.insert_static(a, Target(outside));
        src.insert_static(
            a,
            Pair {
                first: outside,
                second: outside,
            },
        );

        let mut dst = world();
        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        let a2 = report.copy_of(a).unwrap();
        assert_eq!(dst.get_static::<Target>(a2), Some(&Target(Entity::dead())));
        assert_eq!(
            dst.get_static::<Pair>(a2).map(|p| p.first),
            Some(Entity::dead()),
            "the hand-written mapping gets the same rule"
        );
        assert!(!dst.is_alive(Entity::dead()));
    }

    #[test]
    fn a_handle_that_happens_to_name_a_live_entity_of_the_other_world_is_not_kept() {
        // The first entity of two fresh worlds has the same index and
        // generation: keeping the handle would aim it at an unrelated entity.
        let mut src = world();
        let outside = src.spawn();
        let a = src.spawn();
        src.insert_static(a, Target(outside));

        let mut dst = world();
        let unrelated = dst.spawn();
        assert_eq!(unrelated, outside, "the premise: same handle, other world");

        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        let a2 = report.copy_of(a).unwrap();
        let got = dst.get_static::<Target>(a2).unwrap().0;
        assert_ne!(got, unrelated);
        assert!(!dst.is_alive(got));
    }

    #[test]
    fn a_subtree_goes_into_another_world_under_a_parent_of_that_world() {
        let mut src = world();
        let (root, _, _) = family(&mut src);
        let mut dst = world();
        let home = with_health(&mut dst, 100);
        let report = dst
            .copy_entities_from(
                &src,
                &[root],
                &CloneOptions::new().with_subtree().under(home),
            )
            .unwrap();
        let root2 = report.copy_of(root).unwrap();
        assert_eq!(dst.children(home), &[root2]);
        assert_eq!(currents(&dst, dst.children(root2)), vec![1, 2, 3]);
        assert_eq!(dst.entity_count(), 1 + 6);
    }

    #[test]
    fn a_component_the_destination_has_no_name_for_is_reported() {
        let mut src = world();
        let a = with_health(&mut src, 1);
        src.insert_static(a, Target(a));

        // The destination knows `Health` and nothing else.
        let mut r = TypeRegistry::new();
        register_component::<Health>(&mut r).unwrap();
        let mut dst = World::new();
        dst.set_type_registry(r);

        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        let a2 = report.copy_of(a).unwrap();
        assert_eq!(dst.get_static::<Health>(a2), Some(&health(1)));
        assert_eq!(
            report.skipped,
            vec![Skipped {
                source: a,
                reason: SkipReason::NotInDestination {
                    component: "test::Target".to_string()
                }
            }]
        );
    }

    #[test]
    fn a_component_the_destination_reads_differently_is_reported_not_forced() {
        let mut src = world();
        let a = with_health(&mut src, 1);

        let mut r = TypeRegistry::new();
        register_component::<SmallHealth>(&mut r).unwrap();
        let mut dst = World::new();
        dst.set_type_registry(r);

        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        let a2 = report.copy_of(a).unwrap();
        assert!(!dst.has_static::<SmallHealth>(a2));
        assert_eq!(report.skipped.len(), 1);
        assert!(matches!(
            &report.skipped[0].reason,
            SkipReason::Failed { component, .. } if component == "test::Health"
        ));
    }

    #[test]
    fn copying_needs_a_registry_on_both_sides_and_changes_nothing_without() {
        let src = world();
        let mut bare = World::new();
        assert_eq!(
            bare.copy_entities_from(&src, &[], &CloneOptions::default())
                .unwrap_err(),
            CloneError::NoRegistry
        );

        let mut src2 = World::new();
        let a = src2.spawn();
        let mut dst = world();
        assert_eq!(
            dst.copy_entities_from(&src2, &[a], &CloneOptions::default())
                .unwrap_err(),
            CloneError::NoRegistry
        );
        assert_eq!(dst.entity_count(), 0);
    }

    #[test]
    fn a_dead_source_or_parent_stops_a_copy_between_worlds() {
        let mut src = world();
        let a = src.spawn();
        let gone = src.spawn();
        src.despawn(gone);
        let mut dst = world();
        let gone_here = dst.spawn();
        dst.despawn(gone_here);

        assert_eq!(
            dst.copy_entities_from(&src, &[a, gone], &CloneOptions::default())
                .unwrap_err(),
            CloneError::SourceNotAlive(gone)
        );
        assert_eq!(
            dst.copy_entities_from(&src, &[a], &CloneOptions::new().under(gone_here))
                .unwrap_err(),
            CloneError::ParentNotAlive(gone_here)
        );
        assert_eq!(dst.entity_count(), 0);
    }

    #[test]
    fn a_plan_built_once_serves_many_copies() {
        let mut src = world();
        let a = with_health(&mut src, 6);
        let mut dst = world();
        let plan = ClonePlan::of_world(&dst).unwrap();
        let from_plan = ClonePlan::of_world(&src).unwrap();
        assert!(plan.component_count() >= 9);
        let mut first = None;
        for _ in 0..3 {
            let report = dst
                .copy_entities_from_with(&plan, &src, &from_plan, &[a], &CloneOptions::default())
                .unwrap();
            assert!(report.is_complete());
            first = first.or(report.copy_of(a));
        }
        assert_eq!(dst.entity_count(), 3);
        // The same plan serves a clone inside the destination.
        let again = dst
            .clone_entities_with(&plan, &[first.unwrap()], &CloneOptions::default())
            .unwrap();
        assert!(again.is_complete());
        assert_eq!(dst.entity_count(), 4);
    }

    // ── required components ────────────────────────────────────────────

    /// `Target` requires `Health`, `HiddenCore` (not registered, so never
    /// copied) and `Shelf`.
    fn requiring_world() -> World {
        let mut w = world();
        w.register_toggleable::<HiddenCore>().unwrap();
        w.require_static_with::<Target, Health>(|| health(77))
            .unwrap();
        w.require_static_with::<Target, HiddenCore>(|| HiddenCore(77))
            .unwrap();
        w.require_with::<Target, Shelf>(|| Shelf(Entity::dead()))
            .unwrap();
        w
    }

    fn copy(w: &mut World, source: Entity) -> Entity {
        let report = w.clone_entity(source, &CloneOptions::default()).unwrap();
        report.copy_of(source).unwrap()
    }

    #[test]
    fn a_copy_holds_what_its_original_holds_and_nothing_a_requirement_would_add() {
        let mut w = requiring_world();
        let a = w.spawn();
        w.insert_static(a, Target(a));
        w.remove_static::<Health>(a);
        w.remove_static::<HiddenCore>(a);

        let c = copy(&mut w, a);
        assert_eq!(w.get_static::<Target>(c), Some(&Target(c)));
        assert!(!w.has_static::<Health>(c), "removed from the original");
        assert!(!w.has_static::<HiddenCore>(c));
        assert_eq!(w.get::<Shelf>(c), Some(&Shelf(Entity::dead())));
        // The next add is an ordinary one again.
        let fresh = w.spawn();
        w.insert_static(fresh, Target(fresh));
        assert_eq!(w.get_static::<Health>(fresh), Some(&health(77)));
    }

    #[test]
    fn a_required_component_that_cannot_be_copied_gets_its_default() {
        let mut w = requiring_world();
        let a = w.spawn();
        w.insert_static(a, Target(a));
        w.insert_static(a, HiddenCore(5));
        w.insert_static(a, health(3));

        let report = w.clone_entity(a, &CloneOptions::default()).unwrap();
        let c = report.copy_of(a).unwrap();
        assert_eq!(w.get_static::<Health>(c), Some(&health(3)));
        assert_eq!(w.get_static::<HiddenCore>(c).map(|h| h.0), Some(77));
        // Still reported: the original's value did not come across.
        assert_eq!(report.skipped.len(), 1);

        w.set_component_enabled::<HiddenCore>(a, false).unwrap();
        let c = copy(&mut w, a);
        assert_eq!(w.is_component_enabled::<HiddenCore>(c), Some(false));
    }

    #[test]
    fn an_add_made_by_a_hook_while_copying_is_an_ordinary_add() {
        #[derive(Default)]
        struct Armed(bool);
        let mut w = requiring_world();
        w.insert_resource(Armed::default());
        // Once armed, takes `Target` off again and puts it back.
        w.register_component_hooks::<Target>().on_add(|world, ctx| {
            let armed = &mut world.get_resource_mut::<Armed>().unwrap().0;
            if std::mem::replace(armed, false) {
                world
                    .commands()
                    .entity(ctx.entity)
                    .remove_static::<Target>()
                    .insert_static(Target(ctx.entity));
            }
        });
        let a = w.spawn();
        w.insert_static(a, Target(a));
        w.remove_static::<Health>(a);

        w.get_resource_mut::<Armed>().unwrap().0 = true;
        let c = copy(&mut w, a);
        // The copy of the value pulled nothing in; the re-add did.
        assert_eq!(w.get_static::<Health>(c), Some(&health(77)));
    }

    #[test]
    fn a_default_given_to_a_copy_runs_its_hooks() {
        #[derive(Default)]
        struct Added(Vec<Entity>);
        let mut w = requiring_world();
        w.insert_resource(Added::default());
        w.register_component_hooks::<HiddenCore>()
            .on_add(|world, ctx| {
                let added = world.get_resource_mut::<Added>().unwrap();
                added.0.push(ctx.entity);
            });
        let a = w.spawn();
        w.insert_static(a, Target(a));
        let c = copy(&mut w, a);
        assert_eq!(w.get_resource::<Added>().unwrap().0, [a, c]);
    }

    #[test]
    fn a_copy_of_a_tree_adds_nothing_through_the_links() {
        let mut w = world();
        w.require_static_with::<ChildOf, Health>(|| health(1))
            .unwrap();
        let (root, child) = (w.spawn(), w.spawn());
        w.set_parent(child, root).unwrap();
        w.remove_static::<Health>(child);
        let options = CloneOptions {
            subtree: true,
            ..CloneOptions::default()
        };
        let report = w.clone_entity(root, &options).unwrap();
        let c = report.copy_of(child).unwrap();
        assert!(w.has_static::<ChildOf>(c));
        assert!(!w.has_static::<Health>(c));
    }

    #[test]
    fn a_copy_between_worlds_follows_the_original_not_the_destination() {
        let mut src = world();
        let a = src.spawn();
        src.insert_static(a, Target(a));
        src.insert_static(a, HiddenCore(5));

        // Only the destination has the requirements.
        let mut dst = requiring_world();
        let report = dst
            .copy_entities_from(&src, &[a], &CloneOptions::default())
            .unwrap();
        let c = report.copy_of(a).unwrap();
        assert!(!dst.has_static::<Health>(c), "the original never had one");
        assert!(!dst.has::<Shelf>(c));
        // The original holds it, so the copy does, with its own default.
        assert_eq!(dst.get_static::<HiddenCore>(c).map(|h| h.0), Some(77));
    }

    // ── describing a subtree and spawning from a description ──────────

    fn described(w: &World, root: Entity) -> Vec<(Entity, DescribedEntity)> {
        let plan = ClonePlan::new(w.type_registry().unwrap());
        w.describe_subtree(&plan, root).unwrap()
    }

    fn spawned(w: &mut World, set: &[DescribedEntity], parent: Option<Entity>) -> CloneReport {
        let plan = ClonePlan::new(w.type_registry().unwrap());
        w.spawn_described(&plan, set, parent).unwrap()
    }

    fn holds(d: &DescribedEntity, name: &str) -> bool {
        d.components.iter().any(|(n, _)| n == name)
    }

    #[test]
    fn a_description_lists_parents_first_with_their_indices() {
        let mut w = world();
        let root = with_health(&mut w, 1);
        let (a, b) = (with_health(&mut w, 2), with_health(&mut w, 3));
        w.set_parent(a, root).unwrap();
        w.set_parent(b, a).unwrap();
        let outside = with_health(&mut w, 9);
        w.set_parent(root, outside).unwrap();

        let got = described(&w, root);
        let entities: Vec<Entity> = got.iter().map(|(e, _)| *e).collect();
        assert_eq!(entities, [root, a, b]);
        let parents: Vec<Option<usize>> = got.iter().map(|(_, d)| d.parent).collect();
        assert_eq!(parents, [None, Some(0), Some(1)]);
        for (_, d) in &got {
            assert!(holds(d, "test::Health"));
            assert!(!holds(d, CHILD_OF), "the link is the parent index");
            assert!(d.off.is_empty() && d.without.is_empty());
            assert_eq!(d.unregistered, 0);
        }
    }

    #[test]
    fn a_description_counts_what_is_not_registered_and_says_what_was_removed() {
        let mut w = requiring_world();
        let a = w.spawn();
        w.insert_static(a, Target(a));
        w.insert(a, HiddenShell(1));
        w.remove_static::<Health>(a);
        let got = described(&w, a);
        let d = &got[0].1;
        assert_eq!(d.without, ["test::Health"]);
        // `HiddenCore` and `HiddenShell` are held and not registered.
        assert_eq!(d.unregistered, 2);
        assert!(holds(d, "test::Shelf") && !holds(d, "test::Health"));
    }

    #[test]
    fn a_description_of_what_is_gone_is_an_error() {
        let mut w = world();
        let a = w.spawn();
        w.despawn(a);
        let plan = ClonePlan::new(w.type_registry().unwrap());
        assert!(w.describe_subtree(&plan, a).is_err());
    }

    #[test]
    fn spawning_fills_what_is_required_unless_the_description_removes_it() {
        let target = |i| {
            (
                "test::Target".to_string(),
                Target(described_handle(i)).to_value(),
            )
        };
        let mut w = requiring_world();
        let set = [DescribedEntity {
            components: vec![target(0)],
            ..DescribedEntity::default()
        }];
        let report = spawned(&mut w, &set, None);
        let a = report.copy_of(described_handle(0)).unwrap();
        assert_eq!(w.get_static::<Target>(a), Some(&Target(a)));
        assert_eq!(w.get_static::<Health>(a), Some(&health(77)));
        assert_eq!(w.get::<Shelf>(a), Some(&Shelf(Entity::dead())));

        let set = [DescribedEntity {
            components: vec![target(0)],
            without: vec!["test::Health".into(), "no::SuchType".into()],
            ..DescribedEntity::default()
        }];
        let report = spawned(&mut w, &set, None);
        let b = report.copy_of(described_handle(0)).unwrap();
        assert!(!w.has_static::<Health>(b));
        assert!(w.has::<Shelf>(b));
    }

    #[test]
    fn a_described_handle_is_no_entity_of_any_world() {
        let mut w = world();
        let mut seen = Vec::new();
        for _ in 0..3 {
            let made: Vec<Entity> = (0..4).map(|_| w.spawn()).collect();
            for &e in &made {
                w.despawn(e);
            }
            seen.extend(made);
        }
        for i in 0..4 {
            assert!(!w.is_alive(described_handle(i)));
            assert!(!seen.contains(&described_handle(i)));
            assert_ne!(described_handle(i), Entity::dead());
        }
    }

    #[test]
    fn spawned_handles_reach_inside_the_set_and_nowhere_else() {
        let mut w = world();
        let before = with_health(&mut w, 5);
        let parent = w.spawn();
        let set = [
            DescribedEntity {
                components: vec![(
                    "test::Target".into(),
                    Target(described_handle(1)).to_value(),
                )],
                ..DescribedEntity::default()
            },
            DescribedEntity {
                // The number of a live entity that is not of the set.
                components: vec![("test::Target".into(), Target(before).to_value())],
                parent: Some(0),
                ..DescribedEntity::default()
            },
            // A parent that is no index of the set: a root.
            DescribedEntity {
                parent: Some(7),
                ..DescribedEntity::default()
            },
        ];
        let report = spawned(&mut w, &set, Some(parent));
        let got: Vec<Entity> = (0..3)
            .map(|i| report.copy_of(described_handle(i)).unwrap())
            .collect();
        assert_eq!(w.get_static::<Target>(got[0]), Some(&Target(got[1])));
        assert_eq!(
            w.get_static::<Target>(got[1]),
            Some(&Target(Entity::dead()))
        );
        assert_eq!(w.parent(got[1]), Some(got[0]));
        assert_eq!(w.children(parent), &[got[0], got[2]]);
    }

    #[test]
    fn spawning_under_a_dead_parent_changes_nothing() {
        let mut w = world();
        let gone = w.spawn();
        w.despawn(gone);
        let before = w.entity_count();
        let plan = ClonePlan::new(w.type_registry().unwrap());
        let set = [DescribedEntity::default()];
        assert!(w.spawn_described(&plan, &set, Some(gone)).is_err());
        assert_eq!(w.entity_count(), before);
    }

    #[test]
    fn what_is_described_spawns_back_and_describes_the_same() {
        let mut w = requiring_world();
        let root = with_health(&mut w, 1);
        let kid = w.spawn();
        w.set_parent(kid, root).unwrap();
        w.insert_static(kid, HiddenCore(3));
        w.insert_static(
            kid,
            Follow {
                leader: None,
                buddies: Vec::new(),
                speed: 2.5,
            },
        );
        w.register_toggleable::<Follow>().unwrap_or(());
        let first: Vec<DescribedEntity> = described(&w, root).into_iter().map(|(_, d)| d).collect();
        let report = spawned(&mut w, &first, None);
        let copy = report.copy_of(described_handle(0)).unwrap();
        let mut second: Vec<DescribedEntity> =
            described(&w, copy).into_iter().map(|(_, d)| d).collect();
        // What is not registered cannot be carried.
        assert_eq!((first[1].unregistered, second[1].unregistered), (1, 0));
        second[1].unregistered = 1;
        assert_eq!(first, second);
    }

    #[test]
    fn every_handle_is_shown_to_a_visitor_under_its_name() {
        struct Count(u32, EntityMap);
        impl HandleVisitor for Count {
            fn visit(&mut self, _value: &mut Value) -> Result<(), ReflectError> {
                self.0 += 1;
                Ok(())
            }
            fn mapper(&mut self) -> &mut dyn EntityMapper {
                &mut self.1
            }
        }
        let schema = EntitySchema::new(&registry());
        let e = Entity::dead();
        let mut value = Follow {
            leader: Some(e),
            buddies: vec![e, e],
            speed: 1.0,
        }
        .to_value();
        let before = value.clone();
        let mut count = Count(0, EntityMap::new(Outside::Dead));
        schema
            .visit_named("test::Follow", &mut value, &mut count)
            .unwrap();
        assert_eq!(count.0, 3);
        assert_eq!(
            value, before,
            "a visitor that writes nothing changes nothing"
        );
    }

    #[test]
    fn a_required_type_whose_given_value_cannot_be_written_is_filled() {
        let mut w = requiring_world();
        let set = [DescribedEntity {
            components: vec![
                (
                    "test::Target".into(),
                    Target(described_handle(0)).to_value(),
                ),
                ("test::Health".into(), Value::Bool(true)),
            ],
            ..DescribedEntity::default()
        }];
        let report = spawned(&mut w, &set, None);
        let a = report.copy_of(described_handle(0)).unwrap();
        assert!(matches!(
            &report.skipped[..],
            [Skipped { reason: SkipReason::Failed { component, .. }, .. }]
                if component == "test::Health"
        ));
        assert_eq!(w.get_static::<Health>(a), Some(&health(77)));
    }

    #[test]
    fn what_a_parent_link_requires_is_filled_in_a_described_set() {
        let under = |parent| DescribedEntity {
            parent: Some(parent),
            ..DescribedEntity::default()
        };
        let set = [
            DescribedEntity::default(),
            under(0),
            DescribedEntity {
                without: vec!["test::Health".into()],
                ..under(1)
            },
            // One past the end is no member: a root.
            under(4),
        ];
        let mut w = world();
        w.require_static_with::<ChildOf, Health>(|| health(1))
            .unwrap();
        let holds_health = |w: &World, report: &CloneReport| -> Vec<bool> {
            (0..4)
                .map(|i| {
                    let e = report.copy_of(described_handle(i)).unwrap();
                    w.has_static::<Health>(e)
                })
                .collect()
        };

        let report = spawned(&mut w, &set, None);
        assert_eq!(holds_health(&w, &report), [false, true, false, false]);
        let loose = report.copy_of(described_handle(3)).unwrap();
        assert_eq!(w.parent(loose), None);

        let parent = w.spawn();
        let report = spawned(&mut w, &set, Some(parent));
        assert_eq!(holds_health(&w, &report), [true, true, false, true]);
        let loose = report.copy_of(described_handle(3)).unwrap();
        assert_eq!(w.parent(loose), Some(parent));
    }

    #[test]
    fn a_description_says_what_was_removed_of_what_a_parent_link_requires() {
        let mut w = world();
        w.require_static_with::<ChildOf, Health>(|| health(1))
            .unwrap();
        let (root, child) = (w.spawn(), w.spawn());
        w.set_parent(child, root).unwrap();
        w.remove_static::<Health>(child);
        let got = described(&w, root);
        assert!(got[0].1.without.is_empty(), "a root has no link");
        assert_eq!(got[1].1.without, ["test::Health"]);
    }

    #[test]
    fn only_what_a_description_lists_is_listed_as_off() {
        // Registered for the Sparse Shell and held in the Core: its value is
        // not found, so it must not be named as off either.
        let mut r = TypeRegistry::new();
        register_core_components(&mut r).unwrap();
        register_shell_component::<Health>(&mut r).unwrap();
        let mut w = World::new();
        w.set_type_registry(r);
        w.register_toggleable::<Health>().unwrap();
        let a = with_health(&mut w, 1);
        w.set_component_enabled::<Health>(a, false).unwrap();
        let got = described(&w, a);
        assert!(!holds(&got[0].1, "test::Health"));
        assert!(got[0].1.off.is_empty());
    }
}
