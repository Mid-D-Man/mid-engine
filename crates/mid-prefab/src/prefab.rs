// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "prefab.rs"
// ============================================================================
//! [`Prefab`]: the data itself, its checks, and its form as a [`Value`],
//! which is what JSON, `.mdix` and the remote protocol all carry.

use std::collections::{HashMap, HashSet};
use std::fmt;

use mid_ecs::Entity;
use mid_reflect::Value;
use mid_storage::AssetId;

use crate::reference::{asset_id, data, is_address, Override, PrefabRef};

/// A subtree of entities kept as data.
///
/// A plain prefab holds every node itself. A *variant* has a [`Prefab::base`]
/// and holds only what it changes and adds. A node with a [`Node::prefab`] is
/// another prefab *nested* in this one.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Prefab {
    /// What the library calls it. Not empty.
    pub name: String,
    /// The name it keeps when it is renamed. A [`crate::PrefabLibrary`] gives
    /// one to a prefab that has none.
    pub id: Option<AssetId>,
    /// The prefab this is a variant of.
    pub base: Option<PrefabRef>,
    /// What this changes in the base and in the nested prefabs, applied in
    /// order.
    pub overrides: Vec<Override>,
    /// The nodes this prefab adds: without a base, the root first. Every node
    /// is after its parent, and siblings are in child order.
    pub nodes: Vec<Node>,
}

/// One entity of a [`Prefab`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Node {
    /// Unique in the prefab and without `/`. A value that holds an entity
    /// handle points at a node by this text, or by the address of a node in a
    /// nested prefab, `LeftGun/Barrel`.
    pub id: String,
    /// The id or address of the parent; `None` for the root alone.
    pub parent: Option<String>,
    /// Registered component names, each with its value. `None` is the type's
    /// default: a marker, or a transform the engine computes.
    pub components: Vec<(String, Option<Value>)>,
    /// The names in `components` that are switched off.
    pub off: Vec<String>,
    /// Required components this entity does not have, so that spawning does
    /// not fill them in.
    pub removed: Vec<String>,
    /// Another prefab that stands here. What the node lists is then laid over
    /// that prefab's root.
    pub prefab: Option<PrefabRef>,
}

/// Why a prefab could not be made, read or spawned. Nothing changed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PrefabError {
    /// The world holds no type registry.
    NoRegistry,
    /// The entity to capture, or to spawn under, is not alive.
    NotAlive(Entity),
    /// The entity is not part of an instance that kept what was spawned.
    NotAnInstance(Entity),
    /// The library has no prefab of this name.
    NoSuchPrefab(String),
    /// The prefab is not well formed.
    Invalid(String),
    /// Asked for something that is not built yet.
    NotSupported(&'static str),
    /// A component name the registry does not know as a component.
    UnknownComponent {
        /// The node that names it.
        node: String,
        /// The name.
        component: String,
    },
    /// A value that does not fit its component.
    BadValue {
        /// The node that holds it.
        node: String,
        /// The component.
        component: String,
        /// What is wrong.
        message: String,
    },
    /// The text could not be read at all.
    Source(String),
}

impl fmt::Display for PrefabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrefabError::NoRegistry => write!(f, "the world holds no type registry"),
            PrefabError::NotAlive(e) => write!(f, "{e} is not alive"),
            PrefabError::NotAnInstance(e) => {
                write!(
                    f,
                    "{e} is not part of a prefab instance that can be edited; \
                     only one spawned while recording was on can be"
                )
            }
            PrefabError::NoSuchPrefab(name) => write!(f, "there is no prefab called `{name}`"),
            PrefabError::Invalid(why) => write!(f, "not valid: {why}"),
            PrefabError::NotSupported(what) => write!(f, "{what} is not built yet"),
            PrefabError::UnknownComponent { node, component } => write!(
                f,
                "node `{node}` names `{component}`, which is not a registered component"
            ),
            PrefabError::BadValue {
                node,
                component,
                message,
            } => write!(f, "node `{node}`, component `{component}`: {message}"),
            PrefabError::Source(why) => write!(f, "cannot read the file: {why}"),
        }
    }
}

impl std::error::Error for PrefabError {}

/// The version of the saved form, written as `format_version`. Raise it when a
/// file of the new form would be read wrongly by the old code.
pub const FORMAT_VERSION: i64 = 1;

pub(crate) fn invalid(why: impl Into<String>) -> PrefabError {
    PrefabError::Invalid(why.into())
}

/// The first of `names` that appears twice.
fn repeated<'a>(mut names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let mut seen = HashSet::new();
    names.find(|name| !seen.insert(*name))
}

impl Prefab {
    /// A plain prefab of these nodes.
    #[must_use]
    pub fn new(name: impl Into<String>, nodes: Vec<Node>) -> Self {
        Prefab {
            name: name.into(),
            nodes,
            ..Prefab::default()
        }
    }

    /// The node this prefab itself holds under this id.
    #[must_use]
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// The prefabs this one names: its base, then its nested ones.
    pub fn references(&self) -> impl Iterator<Item = &PrefabRef> {
        let nested = self.nodes.iter().filter_map(|node| node.prefab.as_ref());
        self.base.iter().chain(nested)
    }

    pub(crate) fn references_mut(&mut self) -> impl Iterator<Item = &mut PrefabRef> {
        let nested = self
            .nodes
            .iter_mut()
            .filter_map(|node| node.prefab.as_mut());
        self.base.iter_mut().chain(nested)
    }

    /// Whether it takes anything from another prefab.
    #[must_use]
    pub fn is_linked(&self) -> bool {
        self.references().next().is_some()
    }

    /// Whether `other` means this prefab.
    pub(crate) fn is_meant_by(&self, other: &PrefabRef) -> bool {
        match (other.id, self.id) {
            (Some(theirs), Some(own)) => theirs == own,
            (Some(_), None) => false,
            (None, _) => other.name == self.name,
        }
    }

    /// Checks the shape: a name, one root, unique ids, parents before
    /// children, and per node no repeated component, nothing switched off that
    /// is not there and nothing both held and removed. Component names and
    /// values are checked against a registry, and addresses inside other
    /// prefabs against those prefabs, at [`Prefab::spawn`].
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] naming the first problem.
    pub fn validate(&self) -> Result<(), PrefabError> {
        if self.name.is_empty() {
            return Err(invalid("the name is empty"));
        }
        if self.nodes.is_empty() && self.base.is_none() {
            return Err(invalid("there are no nodes"));
        }
        for other in self.references() {
            if other.name.is_empty() {
                return Err(invalid("a prefab is referred to by an empty name"));
            }
            if self.is_meant_by(other) {
                return Err(invalid(format!("`{}` refers to itself", self.name)));
            }
        }
        if !self.overrides.is_empty() && !self.is_linked() {
            return Err(invalid(
                "there are overrides, but no base and no nested prefab to override",
            ));
        }
        for change in &self.overrides {
            change.validate()?;
        }
        if !self.is_linked() {
            return check_nodes(&self.nodes, true);
        }

        let mut positions: HashMap<&str, usize> = HashMap::new();
        for (i, node) in self.nodes.iter().enumerate() {
            let id = node.id.as_str();
            check_id(id)?;
            if positions.insert(id, i).is_some() {
                return Err(invalid(format!("two nodes have the id `{id}`")));
            }
        }
        for (i, node) in self.nodes.iter().enumerate() {
            self.check_parent(i, node, &positions)?;
            check_node(node)?;
        }
        Ok(())
    }

    fn check_parent(
        &self,
        i: usize,
        node: &Node,
        positions: &HashMap<&str, usize>,
    ) -> Result<(), PrefabError> {
        let id = node.id.as_str();
        let variant = self.base.is_some();
        let parent = match &node.parent {
            None if variant => {
                return Err(invalid(format!(
                    "node `{id}` has no parent, and the root of a variant comes from its base"
                )))
            }
            None if i > 0 => {
                return Err(invalid(format!(
                    "node `{id}` has no parent, and only the first node is the root"
                )))
            }
            None => {
                return match node.prefab {
                    None => Ok(()),
                    Some(_) => Err(invalid(
                        "the root cannot be another prefab: make this a variant with `base`",
                    )),
                }
            }
            Some(_) if i == 0 && !variant => {
                return Err(invalid("the first node is the root and has no parent"))
            }
            Some(parent) => parent.as_str(),
        };
        if !is_address(parent) {
            return Err(invalid(format!("`{parent}` is not a node address")));
        }
        let (first, inside) = match parent.split_once('/') {
            Some((first, _)) => (first, true),
            None => (parent, false),
        };
        let listed = match positions.get(first) {
            Some(&at) => at < i && (!inside || self.nodes[at].prefab.is_some()),
            // A variant may hang a node on one of its base's.
            None => variant,
        };
        if listed {
            Ok(())
        } else {
            Err(invalid(format!(
                "node `{id}` names the parent `{parent}`, which is not listed before it"
            )))
        }
    }

    /// The prefab as a [`Value`]:
    /// `{format_version, id, name, base, overrides, nodes}`, each node
    /// `{id, parent, prefab, off, removed, components}`, and each component
    /// `{type, value}`. What is empty is left out, except a node's
    /// `components` and a plain prefab's `nodes`.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut out = vec![("format_version", Value::Int(FORMAT_VERSION))];
        if let Some(id) = self.id {
            out.push(("id", Value::Str(id.to_string())));
        }
        out.push(("name", Value::Str(self.name.clone())));
        if let Some(base) = &self.base {
            out.push(("base", base.to_value()));
        }
        if !self.overrides.is_empty() {
            let list = self.overrides.iter().map(Override::to_value).collect();
            out.push(("overrides", Value::List(list)));
        }
        if !self.nodes.is_empty() || self.base.is_none() {
            let list = self.nodes.iter().map(node_to_value).collect();
            out.push(("nodes", Value::List(list)));
        }
        Value::map(out)
    }

    /// Reads [`Self::to_value`]'s form. `format_version` may be left out of a
    /// hand written prefab, and then means 1. A component or an override may
    /// carry `json` (the value as JSON text) instead of `value`. A reference
    /// is a name, or `{id, name}`. A key it does not know is an error, so that
    /// a misspelling is not silently ignored.
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] for a wrong shape, [`PrefabError::Source`] for
    /// `json` that does not parse, [`PrefabError::NotSupported`] for a newer
    /// version.
    pub fn from_value(value: &Value) -> Result<Self, PrefabError> {
        let top = entries(value, "a prefab")?;
        check_version(value, "a prefab from a newer version")?;
        for (key, _) in top {
            if !matches!(
                key.as_str(),
                "format_version" | "id" | "name" | "base" | "overrides" | "nodes"
            ) {
                return Err(invalid(format!("unknown key `{key}`")));
            }
        }
        let id = match value.get("id") {
            None => None,
            some => Some(asset_id(&text(some, "id")?)?),
        };
        let name = text(value.get("name"), "name")?;
        let base = match value.get("base") {
            None => None,
            Some(base) => Some(PrefabRef::from_value(base, "base")?),
        };
        let overrides = match value.get("overrides") {
            None => Vec::new(),
            some => list(some, "overrides")?
                .iter()
                .map(Override::from_value)
                .collect::<Result<Vec<_>, _>>()?,
        };
        let nodes = match value.get("nodes") {
            None if base.is_some() => Vec::new(),
            some => list(some, "nodes")?
                .iter()
                .map(node_from_value)
                .collect::<Result<Vec<_>, _>>()?,
        };
        let prefab = Prefab {
            name,
            id,
            base,
            overrides,
            nodes,
        };
        prefab.validate()?;
        Ok(prefab)
    }

    /// [`Self::to_value`] as indented JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        self.to_value().to_json_pretty()
    }

    /// Reads JSON in [`Self::to_value`]'s form.
    ///
    /// # Errors
    /// As [`Self::from_value`], and [`PrefabError::Source`] for bad JSON.
    pub fn from_json(text: &str) -> Result<Self, PrefabError> {
        let value = Value::from_json(text).map_err(|e| PrefabError::Source(e.to_string()))?;
        Self::from_value(&value)
    }
}

/// An id is not empty and has no `/`.
fn check_id(id: &str) -> Result<(), PrefabError> {
    if id.is_empty() || id.contains('/') {
        return Err(invalid(format!(
            "`{id}` is not an id: it must have text and no `/`"
        )));
    }
    Ok(())
}

/// What a node list with nothing from another prefab must satisfy: a plain
/// prefab's (`one_root`) or a scene's.
pub(crate) fn check_nodes(nodes: &[Node], one_root: bool) -> Result<(), PrefabError> {
    let mut seen: HashSet<&str> = HashSet::new();
    for (i, node) in nodes.iter().enumerate() {
        let id = node.id.as_str();
        check_id(id)?;
        if node.prefab.is_some() {
            return Err(invalid(format!(
                "node `{id}` places a prefab, which only a prefab can"
            )));
        }
        match &node.parent {
            None if one_root && i > 0 => {
                return Err(invalid(format!(
                    "node `{id}` has no parent, and only the first node is the root"
                )))
            }
            Some(_) if one_root && i == 0 => {
                return Err(invalid("the first node is the root and has no parent"))
            }
            Some(parent) if !seen.contains(parent.as_str()) => {
                return Err(invalid(format!(
                    "node `{id}` names the parent `{parent}`, which is not listed before it"
                )))
            }
            _ => {}
        }
        if !seen.insert(id) {
            return Err(invalid(format!("two nodes have the id `{id}`")));
        }
        check_node(node)?;
    }
    Ok(())
}

/// The rules about one node's own lists.
fn check_node(node: &Node) -> Result<(), PrefabError> {
    let id = node.id.as_str();
    let held = || node.components.iter().map(|(name, _)| name.as_str());
    if let Some(name) = repeated(held()) {
        return Err(invalid(format!("node `{id}` lists `{name}` twice")));
    }
    if let Some(name) = repeated(node.off.iter().map(String::as_str)) {
        return Err(invalid(format!("node `{id}` switches `{name}` off twice")));
    }
    // A nested prefab's components are its own to switch off.
    if node.prefab.is_none() {
        if let Some(name) = node.off.iter().find(|off| !held().any(|h| h == *off)) {
            return Err(invalid(format!(
                "node `{id}` switches off `{name}`, which it does not have"
            )));
        }
    }
    if let Some(name) = node.removed.iter().find(|gone| held().any(|h| h == *gone)) {
        return Err(invalid(format!(
            "node `{id}` both has and removes `{name}`"
        )));
    }
    Ok(())
}

/// Refuses a `format_version` this code does not read. `newer` says a later
/// version of the thing.
fn check_version(value: &Value, newer: &'static str) -> Result<(), PrefabError> {
    match value.get("format_version") {
        None | Some(Value::Int(FORMAT_VERSION) | Value::UInt(1)) => Ok(()),
        Some(Value::Int(n)) if *n > FORMAT_VERSION => Err(PrefabError::NotSupported(newer)),
        Some(_) => Err(invalid("`format_version` must be 1")),
    }
}

pub(crate) fn node_to_value(node: &Node) -> Value {
    let names = |list: &[String]| Value::List(list.iter().cloned().map(Value::Str).collect());
    let mut out = vec![("id", Value::Str(node.id.clone()))];
    if let Some(parent) = &node.parent {
        out.push(("parent", Value::Str(parent.clone())));
    }
    if let Some(prefab) = &node.prefab {
        out.push(("prefab", prefab.to_value()));
    }
    if !node.off.is_empty() {
        out.push(("off", names(&node.off)));
    }
    if !node.removed.is_empty() {
        out.push(("removed", names(&node.removed)));
    }
    let components = node.components.iter().map(|(name, value)| {
        let mut entry = vec![("type", Value::Str(name.clone()))];
        if let Some(value) = value {
            entry.push(("value", value.clone()));
        }
        Value::map(entry)
    });
    out.push(("components", Value::List(components.collect())));
    Value::map(out)
}

/// `{format_version, name, nodes}`.
pub(crate) fn document_value(name: &str, nodes: &[Node]) -> Value {
    Value::map([
        ("format_version", Value::Int(FORMAT_VERSION)),
        ("name", Value::Str(name.to_string())),
        (
            "nodes",
            Value::List(nodes.iter().map(node_to_value).collect()),
        ),
    ])
}

/// The parts of [`document_value`]'s form, not yet checked as a whole. `what` names the thing in an
/// error and `newer` says a later version of it.
pub(crate) fn read_document(
    value: &Value,
    what: &str,
    newer: &'static str,
) -> Result<(String, Vec<Node>), PrefabError> {
    let top = entries(value, what)?;
    for (key, _) in top {
        match key.as_str() {
            "format_version" | "name" | "nodes" => {}
            "base" | "overrides" => return Err(PrefabError::NotSupported("a variant")),
            other => return Err(invalid(format!("unknown key `{other}`"))),
        }
    }
    check_version(value, newer)?;
    let name = text(value.get("name"), "name")?;
    let nodes = list(value.get("nodes"), "nodes")?
        .iter()
        .map(node_from_value)
        .collect::<Result<Vec<_>, _>>()?;
    Ok((name, nodes))
}

pub(crate) fn entries<'v>(
    value: &'v Value,
    what: &str,
) -> Result<&'v [(String, Value)], PrefabError> {
    value
        .as_map()
        .ok_or_else(|| invalid(format!("{what} is a map, found {}", value.kind_name())))
}

pub(crate) fn text(value: Option<&Value>, key: &str) -> Result<String, PrefabError> {
    value
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| invalid(format!("`{key}` is missing or is not text")))
}

pub(crate) fn list<'v>(value: Option<&'v Value>, key: &str) -> Result<&'v [Value], PrefabError> {
    value
        .and_then(Value::as_list)
        .ok_or_else(|| invalid(format!("`{key}` is missing or is not a list")))
}

pub(crate) fn texts(value: Option<&Value>, key: &str) -> Result<Vec<String>, PrefabError> {
    match value {
        None => Ok(Vec::new()),
        Some(value) => list(Some(value), key)?
            .iter()
            .map(|item| text(Some(item), key))
            .collect(),
    }
}

pub(crate) fn node_from_value(value: &Value) -> Result<Node, PrefabError> {
    for (key, _) in entries(value, "a node")? {
        if !matches!(
            key.as_str(),
            "id" | "parent" | "prefab" | "off" | "removed" | "components"
        ) {
            return Err(invalid(format!("unknown key `{key}` in a node")));
        }
    }
    let prefab = match value.get("prefab") {
        None => None,
        Some(prefab) => Some(PrefabRef::from_value(prefab, "prefab")?),
    };
    let parent = match value.get("parent") {
        None | Some(Value::Null) => None,
        some => Some(text(some, "parent")?),
    };
    let components = match value.get("components") {
        None => Vec::new(),
        some => list(some, "components")?
            .iter()
            .map(component_from_value)
            .collect::<Result<Vec<_>, _>>()?,
    };
    Ok(Node {
        id: text(value.get("id"), "id")?,
        parent,
        components,
        off: texts(value.get("off"), "off")?,
        removed: texts(value.get("removed"), "removed")?,
        prefab,
    })
}

fn component_from_value(value: &Value) -> Result<(String, Option<Value>), PrefabError> {
    for (key, _) in entries(value, "a component")? {
        if !matches!(key.as_str(), "type" | "value" | "json") {
            return Err(invalid(format!("unknown key `{key}` in a component")));
        }
    }
    let name = text(value.get("type"), "type")?;
    if name.is_empty() {
        return Err(invalid("a component has an empty `type`"));
    }
    let data = data(value, &name)?;
    Ok((name, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: &str, parent: Option<&str>) -> Node {
        Node {
            id: id.into(),
            parent: parent.map(str::to_string),
            ..Node::default()
        }
    }

    fn two() -> Prefab {
        let mut child = node("Arm", Some("Body"));
        child.components = vec![
            ("a::Marker".into(), None),
            ("a::Count".into(), Some(Value::Int(3))),
        ];
        child.off = vec!["a::Count".into()];
        child.removed = vec!["a::Other".into()];
        Prefab::new("Robot", vec![node("Body", None), child])
    }

    fn why(prefab: &Prefab) -> String {
        prefab.validate().unwrap_err().to_string()
    }

    #[test]
    fn the_saved_form_says_its_version_and_refuses_a_newer_one() {
        let one = |version: &str| format!(r#"{{{version}"name":"a","nodes":[{{"id":"a"}}]}}"#);
        let prefab = Prefab::from_json(&one("")).unwrap();
        assert!(prefab.to_json().contains("\"format_version\": 1"));
        assert_eq!(
            Prefab::from_json(&one(r#""format_version":1,"#)),
            Ok(prefab)
        );
        assert_eq!(
            Prefab::from_json(&one(r#""format_version":2,"#)),
            Err(PrefabError::NotSupported("a prefab from a newer version"))
        );
        for bad in ["0", "-1", "1.0", "\"1\""] {
            let text = one(&format!(r#""format_version":{bad},"#));
            assert!(
                matches!(Prefab::from_json(&text), Err(PrefabError::Invalid(_))),
                "{text}"
            );
        }
    }

    #[test]
    fn a_value_and_json_round_trip() {
        let prefab = two();
        assert_eq!(Prefab::from_value(&prefab.to_value()), Ok(prefab.clone()));
        assert_eq!(Prefab::from_json(&prefab.to_json()), Ok(prefab.clone()));
        assert_eq!(prefab.node("Arm").unwrap().parent.as_deref(), Some("Body"));
        assert!(prefab.node("Leg").is_none());
    }

    #[test]
    fn empty_lists_are_left_out_and_read_back() {
        let prefab = Prefab::new("One", vec![node("One", None)]);
        let json = prefab.to_value().to_json();
        assert_eq!(
            json,
            r#"{"format_version":1,"name":"One","nodes":[{"id":"One","components":[]}]}"#
        );
        assert_eq!(
            Prefab::from_json(r#"{"name":"One","nodes":[{"id":"One"}]}"#),
            Ok(prefab)
        );
    }

    #[test]
    fn each_shape_rule_is_checked() {
        let mut p = two();
        p.name.clear();
        assert!(why(&p).contains("name is empty"));

        let mut p = two();
        p.nodes.clear();
        assert!(why(&p).contains("no nodes"));

        for bad in ["", "a/b"] {
            let mut p = two();
            p.nodes[1].id = bad.into();
            assert!(why(&p).contains("is not an id"), "{bad:?}");
        }

        let mut p = two();
        p.nodes[1].parent = None;
        assert!(why(&p).contains("only the first node"));

        let mut p = two();
        p.nodes[0].parent = Some("Arm".into());
        assert!(why(&p).contains("is the root"));

        let mut p = two();
        p.nodes[1].parent = Some("Arm".into());
        assert!(why(&p).contains("not listed before it"));

        let mut p = two();
        p.nodes[1].id = "Body".into();
        assert!(why(&p).contains("two nodes"));

        let mut p = two();
        p.nodes[1].components.push(("a::Marker".into(), None));
        assert!(why(&p).contains("twice"));

        let mut p = two();
        p.nodes[1].off.push("a::Count".into());
        assert!(why(&p).contains("off twice"));

        let mut p = two();
        p.nodes[1].off.push("a::Missing".into());
        assert!(why(&p).contains("does not have"));

        let mut p = two();
        p.nodes[1].removed.push("a::Marker".into());
        assert!(why(&p).contains("both has and removes"));
    }

    #[test]
    fn a_variant_and_a_nested_prefab_read_back() {
        let id = AssetId::from_u128(5).unwrap();
        let mut gun = node("LeftGun", Some("Body"));
        gun.prefab = Some(PrefabRef {
            id: Some(id),
            name: "Gun".into(),
        });
        gun.off = vec!["a::Inherited".into()];
        let mut sight = node("Sight", Some("LeftGun/Barrel"));
        sight.components = vec![("a::Marker".into(), None)];
        let variant = Prefab {
            name: "Heavy".into(),
            id: AssetId::from_u128(9),
            base: Some(PrefabRef::named("Tank")),
            overrides: vec![Override::new("Body/Gun", crate::Change::RemoveNode)],
            nodes: vec![gun, sight],
        };
        assert_eq!(variant.validate(), Ok(()));
        assert_eq!(Prefab::from_json(&variant.to_json()), Ok(variant.clone()));
        assert!(variant.is_linked());
        let names: Vec<&str> = variant.references().map(|r| r.name.as_str()).collect();
        assert_eq!(names, ["Tank", "Gun"]);

        // A variant may add and change nothing but the name.
        let same = Prefab::from_json(r#"{"name":"Copy","base":"Tank"}"#).unwrap();
        assert!(same.nodes.is_empty());
        assert!(!same.to_json().contains("nodes"));
        // A plain prefab always says its nodes.
        assert!(matches!(
            Prefab::from_json(r#"{"name":"p"}"#),
            Err(PrefabError::Invalid(_))
        ));
    }

    #[test]
    fn links_have_their_own_shape_rules() {
        let id = |n: u128| AssetId::from_u128(n);
        let nested = |name: &str, parent: &str, target: &str| {
            let mut n = node(name, Some(parent));
            n.prefab = Some(PrefabRef::named(target));
            n
        };
        let tank = |nodes: Vec<Node>| Prefab::new("Tank", nodes);

        let p = tank(vec![nested("Tank", "x", "Gun")]);
        assert!(why(&p).contains("is the root"));
        let mut root = node("Tank", None);
        root.prefab = Some(PrefabRef::named("Gun"));
        assert!(why(&tank(vec![root])).contains("cannot be another prefab"));

        let body = || node("Body", None);
        // Into a nested prefab's inside, but not into a plain node's.
        let p = tank(vec![
            body(),
            nested("L", "Body", "Gun"),
            node("a", Some("L/Barrel")),
        ]);
        assert_eq!(p.validate(), Ok(()));
        for parent in ["Body/Barrel", "Nope/Barrel", "Nope"] {
            let p = tank(vec![body(), node("a", Some(parent))]);
            assert!(why(&p).contains("not listed before it"), "{parent}");
        }
        for parent in ["L/", "/L", "L//x"] {
            let p = tank(vec![
                body(),
                nested("L", "Body", "Gun"),
                node("a", Some(parent)),
            ]);
            assert!(why(&p).contains("not a node address"), "{parent}");
        }

        // A variant may name what only its base has, never what it lists later.
        let mut variant = tank(vec![node("a", Some("Turret/Hatch"))]);
        variant.base = Some(PrefabRef::named("Base"));
        assert_eq!(variant.validate(), Ok(()));
        variant.nodes = vec![node("a", Some("b")), node("b", Some("Body"))];
        assert!(why(&variant).contains("not listed before it"));
        variant.nodes = vec![node("a", None)];
        assert!(why(&variant).contains("comes from its base"));

        let mut p = tank(vec![body()]);
        p.overrides = vec![Override::new("Body", crate::Change::RemoveNode)];
        assert!(why(&p).contains("no base and no nested"));

        let mut p = tank(vec![body(), nested("L", "Body", "Tank")]);
        assert!(why(&p).contains("refers to itself"));
        p.id = id(1);
        p.nodes[1].prefab = Some(PrefabRef {
            id: id(1),
            name: "Other".into(),
        });
        assert!(why(&p).contains("refers to itself"));
        // Another prefab that once had this name.
        p.nodes[1].prefab = Some(PrefabRef {
            id: id(2),
            name: "Tank".into(),
        });
        assert_eq!(p.validate(), Ok(()));
        p.nodes[1].prefab = Some(PrefabRef::named(""));
        assert!(why(&p).contains("empty name"));
    }

    #[test]
    fn misspellings_and_wrong_shapes_are_errors() {
        let bad = [
            r#"[]"#,
            r#"{"name":"a","node":[]}"#,
            r#"{"nodes":[{"id":"a"}]}"#,
            r#"{"name":1,"nodes":[{"id":"a"}]}"#,
            r#"{"name":"a","nodes":{}}"#,
            r#"{"name":"a","nodes":[{"id":"a","compnents":[]}]}"#,
            r#"{"name":"a","nodes":[{"components":[]}]}"#,
            r#"{"name":"a","nodes":[{"id":"a","off":"x"}]}"#,
            r#"{"name":"a","nodes":[{"id":"a","components":[{"value":1}]}]}"#,
            r#"{"name":"a","nodes":[{"id":"a","components":[{"type":""}]}]}"#,
            r#"{"name":"a","nodes":[{"id":"a","components":[{"type":"t","vaule":1}]}]}"#,
            r#"{"name":"a","nodes":[{"id":"a","components":[{"type":"t","value":1,"json":"1"}]}]}"#,
        ];
        for json in bad {
            assert!(
                matches!(Prefab::from_json(json), Err(PrefabError::Invalid(_))),
                "{json}"
            );
        }
        let broken = r#"{"name":"a","nodes":[{"id":"a","components":[{"type":"t","json":"{"}]}]}"#;
        assert!(matches!(
            Prefab::from_json(broken),
            Err(PrefabError::Source(_))
        ));
        assert!(matches!(
            Prefab::from_json("{"),
            Err(PrefabError::Source(_))
        ));
    }

    #[test]
    fn json_text_stands_for_a_value() {
        let prefab = Prefab::from_json(
            r#"{"name":"a","nodes":[{"id":"a","components":[{"type":"t","json":"[1,\"NaN\"]"}]}]}"#,
        )
        .unwrap();
        assert_eq!(
            prefab.nodes[0].components[0].1,
            Some(Value::List(vec![Value::Int(1), Value::Str("NaN".into())]))
        );
    }
}
