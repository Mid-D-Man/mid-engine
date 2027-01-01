// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "live.rs"
// ============================================================================
//! Reading a live subtree, and putting the handles in its values into other
//! terms.

use std::collections::HashMap;

use mid_ecs::{ClonePlan, DescribedEntity, Entity, EntityMapper, HandleVisitor, World};
use mid_reflect::{Reflect, ReflectError, TypeRegistry, Value};

use crate::capture::DERIVED;
use crate::member::{PrefabInstance, PrefabMember, INSTANCE_TYPE, MEMBER_TYPE};
use crate::prefab::{Node, PrefabError};

/// What becomes of each handle in a value.
pub(crate) struct Terms<'a> {
    /// What to write where a value holds a handle.
    pub handle: &'a dyn Fn(Entity) -> Value,
    /// What a type that maps its own handles is given instead.
    pub number: &'a dyn Fn(Entity) -> Entity,
}

struct Express<'a, 'b>(&'b Terms<'a>);

impl EntityMapper for Express<'_, '_> {
    fn map_entity(&mut self, entity: Entity) -> Entity {
        (self.0.number)(entity)
    }
}

impl HandleVisitor for Express<'_, '_> {
    fn visit(&mut self, value: &mut Value) -> Result<(), ReflectError> {
        let entity = Entity::from_value(value)?;
        *value = (self.0.handle)(entity);
        Ok(())
    }

    fn mapper(&mut self) -> &mut dyn EntityMapper {
        self
    }
}

/// Entities and everything below them, parents before children, as values.
pub(crate) struct Live {
    pub entities: Vec<Entity>,
    /// Without the two marks this crate puts on entities, unless they were
    /// asked for.
    pub described: Vec<DescribedEntity>,
    pub index: HashMap<Entity, usize>,
}

fn is_mark(name: &str) -> bool {
    name == MEMBER_TYPE || name == INSTANCE_TYPE
}

impl Live {
    /// Reads each of `roots` with what is below it, root after root. A parent
    /// is a position in the whole list. `keep_marks` leaves [`PrefabMember`]
    /// and [`PrefabInstance`] in as any other component.
    pub(crate) fn read(
        world: &World,
        plan: &ClonePlan,
        registry: &TypeRegistry,
        roots: &[Entity],
        keep_marks: bool,
    ) -> Result<Self, PrefabError> {
        let strip = |name: &str| !keep_marks && is_mark(name);
        // A mark that is not wanted is no loss when the registry does not know
        // it either.
        let member = !keep_marks && registry.get(MEMBER_TYPE).is_none();
        let instance = !keep_marks && registry.get(INSTANCE_TYPE).is_none();

        let mut entities = Vec::new();
        let mut described = Vec::new();
        for &root in roots {
            let base = entities.len();
            let set = world
                .describe_subtree(plan, root)
                .map_err(|_| PrefabError::NotAlive(root))?;
            for (entity, mut one) in set {
                one.parent = one.parent.map(|p| p + base);
                one.components.retain(|(name, _)| !strip(name));
                one.off.retain(|name| !strip(name));
                one.without.retain(|name| !strip(name));
                let marks = usize::from(member && world.get::<PrefabMember>(entity).is_some())
                    + usize::from(instance && world.get::<PrefabInstance>(entity).is_some());
                one.unregistered = one.unregistered.saturating_sub(marks);
                entities.push(entity);
                described.push(one);
            }
        }
        let index: HashMap<Entity, usize> =
            entities.iter().enumerate().map(|(i, &e)| (e, i)).collect();
        if index.len() != entities.len() {
            return Err(PrefabError::Invalid(
                "a root is listed twice or is below another root".into(),
            ));
        }
        Ok(Live {
            entities,
            described,
            index,
        })
    }

    /// The value of entity `i`'s component, in the terms given. `None` if it
    /// does not have it.
    pub(crate) fn value(
        &self,
        plan: &ClonePlan,
        i: usize,
        id: &str,
        component: &str,
        terms: &Terms<'_>,
    ) -> Result<Option<Value>, PrefabError> {
        let held = self.described[i]
            .components
            .iter()
            .find(|(name, _)| name == component);
        let Some((_, value)) = held else {
            return Ok(None);
        };
        express(plan, id, component, value, terms).map(Some)
    }

    /// Entity `i` as a node.
    pub(crate) fn node(
        &self,
        plan: &ClonePlan,
        i: usize,
        id: String,
        parent: Option<String>,
        terms: &Terms<'_>,
    ) -> Result<Node, PrefabError> {
        let one = &self.described[i];
        let mut components = Vec::with_capacity(one.components.len());
        for (name, value) in &one.components {
            let value = if DERIVED.contains(&name.as_str()) {
                None
            } else {
                Some(express(plan, &id, name, value, terms)?)
            };
            components.push((name.clone(), value));
        }
        Ok(Node {
            id,
            parent,
            components,
            off: one.off.clone(),
            removed: one.without.clone(),
            prefab: None,
        })
    }
}

/// `value`, a value of `component`, with its handles in the terms given.
pub(crate) fn express(
    plan: &ClonePlan,
    node: &str,
    component: &str,
    value: &Value,
    terms: &Terms<'_>,
) -> Result<Value, PrefabError> {
    let mut value = value.clone();
    plan.schema()
        .visit_named(component, &mut value, &mut Express(terms))
        .map_err(|e| PrefabError::BadValue {
            node: node.to_string(),
            component: component.to_string(),
            message: e.to_string(),
        })?;
    Ok(value)
}
