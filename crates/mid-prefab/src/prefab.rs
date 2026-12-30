// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "prefab.rs"
// ============================================================================
//! [`Prefab`]: the data itself, its checks, and its form as a [`Value`],
//! which is what JSON, `.mdix` and the remote protocol all carry.

use std::collections::HashSet;
use std::fmt;

use mid_ecs::Entity;
use mid_reflect::Value;

/// A subtree of entities kept as data.
#[derive(Debug, Clone, PartialEq)]
pub struct Prefab {
    /// What the library calls it. Not empty.
    pub name: String,
    /// The root first, and every other node after its parent. Siblings are in
    /// child order.
    pub nodes: Vec<Node>,
}

/// One entity of a [`Prefab`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Node {
    /// Unique in the prefab and without `/`. A value that holds an entity
    /// handle points at a node by this text.
    pub id: String,
    /// The id of the parent; `None` for the root alone.
    pub parent: Option<String>,
    /// Registered component names, each with its value. `None` is the type's
    /// default: a marker, or a transform the engine computes.
    pub components: Vec<(String, Option<Value>)>,
    /// The names in `components` that are switched off.
    pub off: Vec<String>,
    /// Required components this entity does not have, so that spawning does
    /// not fill them in.
    pub removed: Vec<String>,
}

/// Why a prefab could not be made, read or spawned. Nothing changed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PrefabError {
    /// The world holds no type registry.
    NoRegistry,
    /// The entity to capture, or to spawn under, is not alive.
    NotAlive(Entity),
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

fn invalid(why: impl Into<String>) -> PrefabError {
    PrefabError::Invalid(why.into())
}

/// The first of `names` that appears twice.
fn repeated<'a>(mut names: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let mut seen = HashSet::new();
    names.find(|name| !seen.insert(*name))
}

impl Prefab {
    /// The node with this id.
    #[must_use]
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// Checks the shape: a name, one root first, unique ids, parents before
    /// children, and per node no repeated component, nothing switched off that
    /// is not there and nothing both held and removed. Component names and
    /// values are checked against a registry at [`Prefab::spawn`].
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] naming the first problem.
    pub fn validate(&self) -> Result<(), PrefabError> {
        if self.name.is_empty() {
            return Err(invalid("the name is empty"));
        }
        if self.nodes.is_empty() {
            return Err(invalid("there are no nodes"));
        }
        check_nodes(&self.nodes, true)
    }

    /// The prefab as a [`Value`]: `{format_version, name, nodes}`, each node
    /// `{id, parent, off, removed, components}` with the empty ones left out,
    /// and each component `{type, value}`.
    #[must_use]
    pub fn to_value(&self) -> Value {
        document_value(&self.name, &self.nodes)
    }

    /// Reads [`Self::to_value`]'s form. `format_version` may be left out of a
    /// hand written prefab, and then means 1. A component may carry `json` (the
    /// value as JSON text) instead of `value`. A key it does not know is an
    /// error, so that a misspelling is not silently ignored.
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] for a wrong shape, [`PrefabError::Source`] for
    /// `json` that does not parse, [`PrefabError::NotSupported`] for nested
    /// prefabs and variants.
    pub fn from_value(value: &Value) -> Result<Self, PrefabError> {
        let (name, nodes) = read_document(value, "a prefab", "a prefab from a newer version")?;
        let prefab = Prefab { name, nodes };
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

/// What every node list must satisfy: a prefab's (`one_root`) or a scene's.
pub(crate) fn check_nodes(nodes: &[Node], one_root: bool) -> Result<(), PrefabError> {
    let mut seen: HashSet<&str> = HashSet::new();
    for (i, node) in nodes.iter().enumerate() {
        let id = node.id.as_str();
        if id.is_empty() || id.contains('/') {
            return Err(invalid(format!(
                "`{id}` is not an id: it must have text and no `/`"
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

        let held = || node.components.iter().map(|(name, _)| name.as_str());
        if let Some(name) = repeated(held()) {
            return Err(invalid(format!("node `{id}` lists `{name}` twice")));
        }
        if let Some(name) = repeated(node.off.iter().map(String::as_str)) {
            return Err(invalid(format!("node `{id}` switches `{name}` off twice")));
        }
        if let Some(name) = node.off.iter().find(|off| !held().any(|h| h == *off)) {
            return Err(invalid(format!(
                "node `{id}` switches off `{name}`, which it does not have"
            )));
        }
        if let Some(name) = node.removed.iter().find(|gone| held().any(|h| h == *gone)) {
            return Err(invalid(format!(
                "node `{id}` both has and removes `{name}`"
            )));
        }
    }
    Ok(())
}

/// `{format_version, name, nodes}`.
pub(crate) fn document_value(name: &str, nodes: &[Node]) -> Value {
    let names = |list: &[String]| Value::List(list.iter().cloned().map(Value::Str).collect());
    let nodes = nodes.iter().map(|node| {
        let mut entries = vec![("id", Value::Str(node.id.clone()))];
        if let Some(parent) = &node.parent {
            entries.push(("parent", Value::Str(parent.clone())));
        }
        if !node.off.is_empty() {
            entries.push(("off", names(&node.off)));
        }
        if !node.removed.is_empty() {
            entries.push(("removed", names(&node.removed)));
        }
        let components = node.components.iter().map(|(name, value)| {
            let mut entry = vec![("type", Value::Str(name.clone()))];
            if let Some(value) = value {
                entry.push(("value", value.clone()));
            }
            Value::map(entry)
        });
        entries.push(("components", Value::List(components.collect())));
        Value::map(entries)
    });
    Value::map([
        ("format_version", Value::Int(FORMAT_VERSION)),
        ("name", Value::Str(name.to_string())),
        ("nodes", Value::List(nodes.collect())),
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
    match value.get("format_version") {
        None | Some(Value::Int(FORMAT_VERSION) | Value::UInt(1)) => {}
        Some(Value::Int(n)) if *n > FORMAT_VERSION => return Err(PrefabError::NotSupported(newer)),
        Some(_) => return Err(invalid("`format_version` must be 1")),
    }
    let name = text(value.get("name"), "name")?;
    let nodes = list(value.get("nodes"), "nodes")?
        .iter()
        .map(node_from_value)
        .collect::<Result<Vec<_>, _>>()?;
    Ok((name, nodes))
}

fn entries<'v>(value: &'v Value, what: &str) -> Result<&'v [(String, Value)], PrefabError> {
    value
        .as_map()
        .ok_or_else(|| invalid(format!("{what} is a map, found {}", value.kind_name())))
}

fn text(value: Option<&Value>, key: &str) -> Result<String, PrefabError> {
    value
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| invalid(format!("`{key}` is missing or is not text")))
}

fn list<'v>(value: Option<&'v Value>, key: &str) -> Result<&'v [Value], PrefabError> {
    value
        .and_then(Value::as_list)
        .ok_or_else(|| invalid(format!("`{key}` is missing or is not a list")))
}

fn texts(value: Option<&Value>, key: &str) -> Result<Vec<String>, PrefabError> {
    match value {
        None => Ok(Vec::new()),
        Some(value) => list(Some(value), key)?
            .iter()
            .map(|item| text(Some(item), key))
            .collect(),
    }
}

fn node_from_value(value: &Value) -> Result<Node, PrefabError> {
    for (key, _) in entries(value, "a node")? {
        match key.as_str() {
            "id" | "parent" | "off" | "removed" | "components" => {}
            "prefab" => return Err(PrefabError::NotSupported("a nested prefab")),
            other => return Err(invalid(format!("unknown key `{other}` in a node"))),
        }
    }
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
    let data = match (value.get("value"), value.get("json")) {
        (Some(_), Some(_)) => return Err(invalid(format!("`{name}` has both `value` and `json`"))),
        (Some(value), None) => Some(value.clone()),
        (None, Some(json)) => {
            let json = text(Some(json), "json")?;
            let value = Value::from_json(&json)
                .map_err(|e| PrefabError::Source(format!("`{name}`: {e}")))?;
            Some(value)
        }
        (None, None) => None,
    };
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
        Prefab {
            name: "Robot".into(),
            nodes: vec![node("Body", None), child],
        }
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
        let prefab = Prefab {
            name: "One".into(),
            nodes: vec![node("One", None)],
        };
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
    fn what_comes_later_is_refused_by_name() {
        for json in [
            r#"{"name":"V","base":"Orc","nodes":[]}"#,
            r#"{"name":"V","overrides":[],"nodes":[]}"#,
        ] {
            assert_eq!(
                Prefab::from_json(json),
                Err(PrefabError::NotSupported("a variant"))
            );
        }
        assert_eq!(
            Prefab::from_json(r#"{"name":"V","nodes":[{"id":"a","prefab":"Axe"}]}"#),
            Err(PrefabError::NotSupported("a nested prefab"))
        );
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
