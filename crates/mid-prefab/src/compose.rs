// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "compose.rs"
// ============================================================================
//! A prefab built from a live tree with its links kept: what "make prefab"
//! over placed prefabs, and "save as variant", are made of.

use std::collections::{HashMap, HashSet};

use mid_ecs::{described_handle, ClonePlan, Entity, World};
use mid_reflect::Value;

use crate::capture::Captured;
use crate::instance::{instance_root, Role, Tree, FRESH, PLACEMENT};
use crate::library::PrefabLibrary;
use crate::live::Terms;
use crate::member::{PrefabInstance, PrefabMember};
use crate::prefab::{Node, Prefab, PrefabError};
use crate::record::Record;
use crate::reference::{Change, Override, PrefabRef};
use crate::resolve::{described_index, resolve, Source, Types};

/// The reference to write for the prefab a record came from.
pub(crate) fn reference(
    library: &PrefabLibrary,
    source: &Source,
) -> Result<PrefabRef, PrefabError> {
    let wanted = PrefabRef {
        id: source.id,
        name: source.name.clone(),
    };
    let found = library
        .lookup(&wanted)
        .ok_or_else(|| PrefabError::NoSuchPrefab(source.name.clone()))?;
    Ok(PrefabRef {
        id: found.id,
        name: found.name.clone(),
    })
}

/// The nodes a prefab needs for those of `which` that are not part of the top
/// instance: an added entity as a node, a placed instance as a nested prefab,
/// and the overrides that make the latter what it is now.
pub(crate) fn added_nodes(
    tree: &Tree,
    types: Types<'_>,
    library: &PrefabLibrary,
    which: &[usize],
) -> Result<(Vec<Node>, Vec<Override>), PrefabError> {
    let mut nodes = Vec::new();
    let mut overrides = Vec::new();
    for &i in which {
        if tree.in_top(i) {
            continue;
        }
        let parent = tree.live.described[i]
            .parent
            .map(|p| tree.address[p].clone());
        let address = tree.address[i].clone();
        match tree.roles[i] {
            Role::Added => {
                let node =
                    tree.written(|terms| tree.live.node(types.plan, i, address, parent, terms))?;
                nodes.push(node);
            }
            Role::Part { slot, node: 0 } => {
                let record = &tree.slots[slot].record;
                let link = reference(library, &record.source)?;
                nodes.push(placed(tree, types, i, parent, link, &record.nodes[0])?);
                overrides.extend(tree.diff(types, slot)?.into_iter().map(|item| item.change));
            }
            // Inside a placed instance: its link brings it.
            Role::Part { .. } => {}
        }
    }
    Ok((nodes, overrides))
}

/// The node for the instance placed at live entity `i`: the link, and where it
/// was put.
fn placed(
    tree: &Tree,
    types: Types<'_>,
    i: usize,
    parent: Option<String>,
    link: PrefabRef,
    root: &Node,
) -> Result<Node, PrefabError> {
    let now = &tree.live.described[i];
    let mut node = Node {
        id: tree.address[i].clone(),
        parent,
        prefab: Some(link),
        ..Node::default()
    };
    for name in PLACEMENT {
        let value = tree.written(|terms| tree.live.value(types.plan, i, &node.id, name, terms))?;
        match value {
            Some(value) => {
                node.components.push((name.to_string(), Some(value)));
                if now.off.iter().any(|n| n == name) {
                    node.off.push(name.to_string());
                }
            }
            None => {
                let had = root.components.iter().any(|(n, _)| n == name);
                if had || now.without.iter().any(|n| n == name) {
                    node.removed.push(name.to_string());
                }
            }
        }
    }
    Ok(node)
}

/// Gives the numbered handles of `prefab`'s own values the positions they have
/// in the prefab worked out. A number from [`FRESH`] counts through `live`,
/// the addresses of a live tree; one below it through `before`, the addresses
/// the prefab had until now.
pub(crate) fn renumber(
    prefab: &mut Prefab,
    before: &[String],
    live: &[String],
    library: &PrefabLibrary,
    types: Types<'_>,
) -> Result<(), PrefabError> {
    let listed = prefab
        .nodes
        .iter()
        .flat_map(|n| n.components.iter().map(|(name, _)| name));
    let set = prefab.overrides.iter().filter_map(|o| match &o.change {
        Change::Set { component, .. } => Some(component),
        _ => None,
    });
    if !listed.chain(set).any(|name| types.maps_itself(name)) {
        return Ok(());
    }
    let level = resolve(prefab, Some(library), types)?;
    let index: HashMap<&str, usize> = level
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.address.as_str(), i))
        .collect();
    let number = |e: Entity| match described_index(e) {
        None => e,
        Some(n) => {
            let address = match n.checked_sub(FRESH) {
                Some(n) => live.get(n),
                None => before.get(n),
            };
            address
                .and_then(|a| index.get(a.as_str()))
                .map_or_else(Entity::dead, |&i| described_handle(i))
        }
    };
    let fix = |node: &str, name: &str, value: &mut Value| {
        if types.maps_itself(name) {
            types.rewrite(node, name, value, |_| {}, number)
        } else {
            Ok(())
        }
    };
    for node in &mut prefab.nodes {
        for (name, value) in &mut node.components {
            if let Some(value) = value {
                fix(&node.id, name, value)?;
            }
        }
    }
    for change in &mut prefab.overrides {
        if let Change::Set {
            component,
            value: Some(value),
        } = &mut change.change
        {
            fix(&change.node, component, value)?;
        }
    }
    Ok(())
}

/// Every entity of the tree as a record node.
pub(crate) fn snapshot(tree: &Tree, types: Types<'_>) -> Result<Vec<Node>, PrefabError> {
    let handle = |e: Entity| match tree.live.index.get(&e) {
        Some(&j) => Value::Str(tree.address[j].clone()),
        None => mid_reflect::Reflect::to_value(&Entity::dead()),
    };
    let number = |e: Entity| match tree.live.index.get(&e) {
        Some(&j) => described_handle(j),
        None => Entity::dead(),
    };
    let terms = Terms {
        handle: &handle,
        number: &number,
    };
    (0..tree.address.len())
        .map(|i| {
            let parent = tree.live.described[i]
                .parent
                .map(|p| tree.address[p].clone());
            tree.live
                .node(types.plan, i, tree.address[i].clone(), parent, &terms)
        })
        .collect()
}

/// The ids an added entity must not take: those `prefab` uses, worked out.
pub(crate) fn taken_ids(
    prefab: &Prefab,
    library: &PrefabLibrary,
    types: Types<'_>,
) -> Result<HashSet<String>, PrefabError> {
    let level = resolve(prefab, Some(library), types)?;
    let mut ids: HashSet<String> = level.nodes.into_iter().map(|n| n.address).collect();
    ids.extend(prefab.nodes.iter().map(|n| n.id.clone()));
    Ok(ids)
}

impl PrefabLibrary {
    /// Reads `root` and everything below it into a prefab called `name`,
    /// keeping prefabs as links: an instance below becomes a nested prefab,
    /// and if `root` is itself an instance the result is a variant of its
    /// prefab. Neither the world nor the library changes.
    ///
    /// # Errors
    /// [`PrefabError`]: as [`Prefab::capture`], a placed prefab this library
    /// does not hold, or a prefab that would contain itself.
    pub fn capture_linked(
        &self,
        world: &World,
        root: Entity,
        name: &str,
    ) -> Result<Captured, PrefabError> {
        let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
        let plan = ClonePlan::new(registry);
        let types = Types {
            plan: &plan,
            registry,
        };
        let taken = match world.get::<PrefabInstance>(root) {
            Some(instance) => match Record::from_json(&instance.record) {
                Ok(record) => {
                    let link = reference(self, &record.source)?;
                    match self.lookup(&link) {
                        Some(base) => taken_ids(base, self, types)?,
                        None => HashSet::new(),
                    }
                }
                Err(_) => HashSet::new(),
            },
            None => HashSet::new(),
        };
        let tree = Tree::read(world, &plan, registry, root, true, taken)?;
        let prefab = self.compose(&tree, types, name)?;
        let unregistered = (0..tree.address.len())
            .filter(|&i| tree.live.described[i].unregistered > 0)
            .map(|i| (tree.address[i].clone(), tree.live.described[i].unregistered))
            .collect();
        Ok(Captured {
            prefab,
            unregistered,
        })
    }

    fn compose(&self, tree: &Tree, types: Types<'_>, name: &str) -> Result<Prefab, PrefabError> {
        let mut prefab = Prefab {
            name: name.to_string(),
            ..Prefab::default()
        };
        if tree.has_top {
            prefab.base = Some(reference(self, &tree.slots[0].record.source)?);
            prefab.overrides = tree
                .diff(types, 0)?
                .into_iter()
                .map(|item| item.change)
                .collect();
        }
        let everything: Vec<usize> = (0..tree.address.len()).collect();
        let (nodes, overrides) = added_nodes(tree, types, self, &everything)?;
        prefab.nodes = nodes;
        prefab.overrides.extend(overrides);
        renumber(&mut prefab, &[], &tree.address, self, types)?;
        prefab.validate()?;
        Ok(prefab)
    }

    /// Saves the instance `entity` is part of as a variant called `name` of
    /// its prefab, adds it here, and makes the instance one of the variant.
    ///
    /// # Errors
    /// [`PrefabError::NotAnInstance`], or as [`PrefabLibrary::capture_linked`]
    /// and [`PrefabLibrary::insert`]. Nothing changes then.
    pub fn save_variant(
        &mut self,
        world: &mut World,
        entity: Entity,
        name: &str,
    ) -> Result<(), PrefabError> {
        let root = instance_root(world, entity).ok_or(PrefabError::NotAnInstance(entity))?;
        let (tree, record) = {
            let registry = world.type_registry().ok_or(PrefabError::NoRegistry)?;
            let plan = ClonePlan::new(registry);
            let types = Types {
                plan: &plan,
                registry,
            };
            let instance = world
                .get::<PrefabInstance>(root)
                .ok_or(PrefabError::NotAnInstance(entity))?;
            let own = Record::from_json(&instance.record)
                .map_err(|_| PrefabError::NotAnInstance(entity))?;
            let link = reference(self, &own.source)?;
            let base = self
                .lookup(&link)
                .ok_or_else(|| PrefabError::NoSuchPrefab(link.name.clone()))?;
            let taken = taken_ids(base, self, types)?;
            let tree = Tree::read(world, &plan, registry, root, true, taken)?;
            if !tree.has_top {
                return Err(PrefabError::NotAnInstance(entity));
            }
            let prefab = self.compose(&tree, types, name)?;
            self.insert(prefab)?;

            let nodes = snapshot(&tree, types)?;
            let base = &tree.slots[0].record;
            let here: HashSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
            let mut links: Vec<(String, Record)> = base
                .links
                .iter()
                .filter(|(at, _)| here.contains(at.as_str()))
                .cloned()
                .collect();
            links.extend(tree.slots.iter().filter_map(|slot| {
                let id = slot.id.clone()?;
                Some((id, slot.record.clone()))
            }));
            let record = Record {
                source: Source {
                    name: name.to_string(),
                    id: self.get(name).and_then(|p| p.id),
                },
                nodes,
                links,
                base: Some(Box::new(base.clone())),
            };
            (tree, record)
        };
        adopt(
            world,
            &tree,
            &(0..tree.address.len()).collect::<Vec<_>>(),
            name,
        );
        world.insert(root, PrefabInstance::of(&record));
        Ok(())
    }
}

/// Makes the live entities `which` members of the instance of `prefab`, each
/// at its address. A placed instance among them stops being one of its own.
pub(crate) fn adopt(world: &mut World, tree: &Tree, which: &[usize], prefab: &str) {
    for &i in which {
        let entity = tree.live.entities[i];
        world.insert(
            entity,
            PrefabMember {
                prefab: prefab.to_string(),
                node: tree.address[i].clone(),
            },
        );
        let placed = tree
            .slots
            .iter()
            .any(|slot| slot.root == i && slot.id.is_some());
        if placed {
            world.remove::<PrefabInstance>(entity);
        }
    }
}
