// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "reference.rs"
// ============================================================================
//! [`PrefabRef`] and [`Override`]: how one prefab names another, and what it
//! changes in what it takes from it.

use std::fmt;

use mid_reflect::Value;
use mid_storage::AssetId;

use crate::prefab::{entries, invalid, text, PrefabError};

/// Another prefab, as a file names it. The ID is what counts when it is there;
/// the name alone is what a hand written file may give.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefabRef {
    /// The asset ID of the prefab meant.
    pub id: Option<AssetId>,
    /// Its name. With an `id` this is only a label, kept up to date when the
    /// prefab is renamed.
    pub name: String,
}

impl PrefabRef {
    /// A reference by name alone.
    #[must_use]
    pub fn named(name: impl Into<String>) -> Self {
        PrefabRef {
            id: None,
            name: name.into(),
        }
    }

    /// `"name"`, or `{id, name}` when there is an ID.
    pub(crate) fn to_value(&self) -> Value {
        match self.id {
            None => Value::Str(self.name.clone()),
            Some(id) => Value::map([
                ("id", Value::Str(id.to_string())),
                ("name", Value::Str(self.name.clone())),
            ]),
        }
    }

    pub(crate) fn from_value(value: &Value, what: &str) -> Result<Self, PrefabError> {
        if let Some(name) = value.as_str() {
            return Ok(PrefabRef::named(name));
        }
        for (key, _) in entries(value, what)? {
            if !matches!(key.as_str(), "id" | "name") {
                return Err(invalid(format!("unknown key `{key}` in {what}")));
            }
        }
        let id = match value.get("id") {
            None => None,
            some => Some(asset_id(&text(some, "id")?)?),
        };
        Ok(PrefabRef {
            id,
            name: text(value.get("name"), "name")?,
        })
    }
}

impl fmt::Display for PrefabRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)
    }
}

/// An ID written as text.
pub(crate) fn asset_id(text: &str) -> Result<AssetId, PrefabError> {
    text.parse()
        .map_err(|e| invalid(format!("`{text}` is not an ID: {e}")))
}

/// One change a prefab makes to a node it takes from its base or from a
/// nested prefab.
#[derive(Debug, Clone, PartialEq)]
pub struct Override {
    /// The node's address: its id, with the ids of the nested prefabs around
    /// it in front, `LeftGun/Barrel`.
    pub node: String,
    /// What changes.
    pub change: Change,
}

/// What an [`Override`] does.
#[derive(Debug, Clone, PartialEq)]
pub enum Change {
    /// Sets one field of a component the node has.
    Field {
        /// The component.
        component: String,
        /// The field, or a dot path into it: `translation.x`.
        path: String,
        /// The new value.
        value: Value,
    },
    /// Adds a whole component, or replaces it.
    Set {
        /// The component.
        component: String,
        /// Its value; `None` for the type's default.
        value: Option<Value>,
    },
    /// Takes a component away.
    Remove {
        /// The component.
        component: String,
    },
    /// Switches a component off or back on.
    Switch {
        /// The component.
        component: String,
        /// Whether it is on.
        on: bool,
    },
    /// Takes the node and everything below it away.
    RemoveNode,
}

impl Change {
    /// The component the change is about; `None` for [`Change::RemoveNode`].
    #[must_use]
    pub fn component(&self) -> Option<&str> {
        match self {
            Change::Field { component, .. }
            | Change::Set { component, .. }
            | Change::Remove { component }
            | Change::Switch { component, .. } => Some(component),
            Change::RemoveNode => None,
        }
    }
}

impl Override {
    /// An override of the node `node`.
    #[must_use]
    pub fn new(node: impl Into<String>, change: Change) -> Self {
        Override {
            node: node.into(),
            change,
        }
    }

    /// Whether writing `later` after this one leaves nothing of this one, so
    /// that it can be dropped.
    #[must_use]
    pub fn superseded_by(&self, later: &Override) -> bool {
        if self.node != later.node {
            // A removed node takes what was said about it, and below it.
            return later.change == Change::RemoveNode && under(&self.node, &later.node);
        }
        match (&self.change, &later.change) {
            (_, Change::RemoveNode) => true,
            (Change::RemoveNode, _) => false,
            (
                Change::Field {
                    component, path, ..
                },
                Change::Field {
                    component: c,
                    path: p,
                    ..
                },
            ) => component == c && (path == p || dotted_under(path, p)),
            (Change::Switch { component, .. }, Change::Switch { component: c, .. }) => {
                component == c
            }
            (old, Change::Set { component: c, .. }) => {
                old.component() == Some(c) && !matches!(old, Change::Switch { .. })
            }
            (old, Change::Remove { component: c }) => old.component() == Some(c),
            (Change::Remove { component }, Change::Field { component: c, .. }) => component == c,
            _ => false,
        }
    }

    pub(crate) fn to_value(&self) -> Value {
        let mut out = vec![("node", Value::Str(self.node.clone()))];
        if let Some(component) = self.change.component() {
            out.push(("type", Value::Str(component.to_string())));
        }
        match &self.change {
            Change::Field { path, value, .. } => {
                out.push(("field", Value::Str(path.clone())));
                out.push(("value", value.clone()));
            }
            Change::Set { value, .. } => {
                if let Some(value) = value {
                    out.push(("value", value.clone()));
                }
            }
            Change::Remove { .. } | Change::RemoveNode => out.push(("remove", Value::Bool(true))),
            Change::Switch { on, .. } => out.push(("off", Value::Bool(!on))),
        }
        Value::map(out)
    }

    pub(crate) fn from_value(value: &Value) -> Result<Self, PrefabError> {
        for (key, _) in entries(value, "an override")? {
            if !matches!(
                key.as_str(),
                "node" | "type" | "field" | "value" | "json" | "remove" | "off"
            ) {
                return Err(invalid(format!("unknown key `{key}` in an override")));
            }
        }
        let node = text(value.get("node"), "node")?;
        let flag = |key: &str| match value.get(key) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(_) => Err(invalid(format!(
                "`{key}` of an override is `true` or `false`"
            ))),
        };
        let data = data(value, &node)?;
        let field = match value.get("field") {
            None => None,
            some => Some(text(some, "field")?),
        };
        let component = match value.get("type") {
            None => None,
            some => Some(text(some, "type")?),
        };
        let remove = flag("remove")?;
        if remove == Some(false) {
            return Err(invalid("`remove` in an override is only ever `true`"));
        }
        let off = flag("off")?;
        let change = match (component, field, data, remove, off) {
            (Some(component), Some(path), Some(value), None, None) => Change::Field {
                component,
                path,
                value,
            },
            (Some(component), None, value, None, None) => Change::Set { component, value },
            (Some(component), None, None, Some(true), None) => Change::Remove { component },
            (Some(component), None, None, None, Some(off)) => Change::Switch {
                component,
                on: !off,
            },
            (None, None, None, Some(true), None) => Change::RemoveNode,
            _ => {
                return Err(invalid(format!(
                    "the override of `{node}` is none of: `type` and `field` and `value`; \
                     `type` with or without `value`; `type` and `remove`; `type` and `off`; `remove`"
                )))
            }
        };
        Ok(Override { node, change })
    }

    /// The shape rules that need no other prefab.
    pub(crate) fn validate(&self) -> Result<(), PrefabError> {
        if !is_address(&self.node) {
            return Err(invalid(format!("`{}` is not a node address", self.node)));
        }
        if self.change.component() == Some("") {
            return Err(invalid(format!(
                "an override of `{}` has an empty `type`",
                self.node
            )));
        }
        if let Change::Field { path, .. } = &self.change {
            if path.is_empty() {
                return Err(invalid(format!(
                    "an override of `{}` has an empty `field`",
                    self.node
                )));
            }
        }
        Ok(())
    }
}

/// The `value` or `json` of a component or an override.
pub(crate) fn data(value: &Value, what: &str) -> Result<Option<Value>, PrefabError> {
    match (value.get("value"), value.get("json")) {
        (Some(_), Some(_)) => Err(invalid(format!("`{what}` has both `value` and `json`"))),
        (Some(value), None) => Ok(Some(value.clone())),
        (None, Some(json)) => {
            let json = text(Some(json), "json")?;
            Value::from_json(&json)
                .map(Some)
                .map_err(|e| PrefabError::Source(format!("`{what}`: {e}")))
        }
        (None, None) => Ok(None),
    }
}

/// Ids joined with `/`, none of them empty.
pub(crate) fn is_address(text: &str) -> bool {
    !text.is_empty() && text.split('/').all(|part| !part.is_empty())
}

/// Whether the node at `address` sits inside the nested prefab at `outer`.
pub(crate) fn under(address: &str, outer: &str) -> bool {
    address
        .strip_prefix(outer)
        .is_some_and(|rest| rest.starts_with('/'))
}

/// Whether the dot path `path` lies inside the dot path `outer`.
fn dotted_under(path: &str, outer: &str) -> bool {
    path.strip_prefix(outer)
        .is_some_and(|rest| rest.starts_with('.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> Result<Override, PrefabError> {
        Override::from_value(&Value::from_json(json).unwrap())
    }

    fn field(node: &str, component: &str, path: &str) -> Override {
        Override::new(
            node,
            Change::Field {
                component: component.into(),
                path: path.into(),
                value: Value::Int(1),
            },
        )
    }

    #[test]
    fn every_kind_reads_back_from_its_own_form() {
        let kinds = [
            field("a/b", "t", "x.y"),
            Override::new(
                "a",
                Change::Set {
                    component: "t".into(),
                    value: None,
                },
            ),
            Override::new(
                "a",
                Change::Set {
                    component: "t".into(),
                    value: Some(Value::Null),
                },
            ),
            Override::new(
                "a",
                Change::Remove {
                    component: "t".into(),
                },
            ),
            Override::new(
                "a",
                Change::Switch {
                    component: "t".into(),
                    on: false,
                },
            ),
            Override::new(
                "a",
                Change::Switch {
                    component: "t".into(),
                    on: true,
                },
            ),
            Override::new("a", Change::RemoveNode),
        ];
        for one in kinds {
            assert_eq!(Override::from_value(&one.to_value()), Ok(one.clone()));
            assert_eq!(one.validate(), Ok(()), "{one:?}");
        }
    }

    #[test]
    fn what_fits_no_kind_is_an_error() {
        for bad in [
            r#"{"node":"a"}"#,
            r#"{"type":"t"}"#,
            r#"{"node":"a","field":"x","value":1}"#,
            r#"{"node":"a","type":"t","field":"x"}"#,
            r#"{"node":"a","type":"t","remove":false}"#,
            r#"{"node":"a","type":"t","remove":1}"#,
            r#"{"node":"a","type":"t","off":"yes"}"#,
            r#"{"node":"a","type":"t","remove":true,"value":1}"#,
            r#"{"node":"a","type":"t","off":true,"value":1}"#,
            r#"{"node":"a","off":true}"#,
            r#"{"node":"a","value":1}"#,
            r#"{"node":"a","type":"t","vaule":1}"#,
            r#"{"node":"a","type":"t","value":1,"json":"1"}"#,
        ] {
            assert!(matches!(parse(bad), Err(PrefabError::Invalid(_))), "{bad}");
        }
        assert!(matches!(
            parse(r#"{"node":"a","type":"t","json":"{"}"#),
            Err(PrefabError::Source(_))
        ));
        for (node, component, path) in [("", "t", "x"), ("a//b", "t", "x"), ("/a", "t", "x")] {
            assert!(field(node, component, path).validate().is_err(), "{node}");
        }
        assert!(field("a", "", "x").validate().is_err());
        assert!(field("a", "t", "").validate().is_err());
    }

    #[test]
    fn a_reference_is_a_name_or_an_id_and_a_name() {
        let id = AssetId::from_u128(7).unwrap();
        let both = PrefabRef {
            id: Some(id),
            name: "Gun".into(),
        };
        for one in [PrefabRef::named("Gun"), both] {
            assert_eq!(PrefabRef::from_value(&one.to_value(), "base"), Ok(one));
        }
        for bad in [
            r#"1"#,
            r#"{"id":"00000000000000000000000000000007"}"#,
            r#"{"name":"a","id":"7"}"#,
            r#"{"name":"a","id":7}"#,
            r#"{"name":"a","nmae":1}"#,
        ] {
            assert!(
                PrefabRef::from_value(&Value::from_json(bad).unwrap(), "base").is_err(),
                "{bad}"
            );
        }
    }

    #[test]
    fn a_later_change_drops_what_it_covers() {
        let set = |node: &str| {
            Override::new(
                node,
                Change::Set {
                    component: "t".into(),
                    value: None,
                },
            )
        };
        let remove = Override::new(
            "a",
            Change::Remove {
                component: "t".into(),
            },
        );
        let off = Override::new(
            "a",
            Change::Switch {
                component: "t".into(),
                on: false,
            },
        );
        let gone = Override::new("a", Change::RemoveNode);
        let covers = |later: &Override, old: &Override| old.superseded_by(later);

        assert!(covers(&field("a", "t", "x"), &field("a", "t", "x")));
        assert!(covers(&field("a", "t", "x"), &field("a", "t", "x.y")));
        assert!(!covers(&field("a", "t", "x.y"), &field("a", "t", "x")));
        assert!(!covers(&field("a", "t", "xy"), &field("a", "t", "x")));
        assert!(!covers(&field("a", "u", "x"), &field("a", "t", "x")));
        assert!(!covers(&field("b", "t", "x"), &field("a", "t", "x")));
        assert!(covers(&set("a"), &field("a", "t", "x")));
        assert!(covers(&set("a"), &remove));
        assert!(!covers(&set("a"), &off));
        assert!(covers(&remove, &off));
        assert!(covers(&remove, &set("a")));
        assert!(covers(&field("a", "t", "x"), &remove));
        assert!(!covers(&field("a", "t", "x"), &set("a")));
        assert!(covers(&gone, &set("a")));
        assert!(covers(&gone, &set("a/b")));
        assert!(!covers(&gone, &set("ab")));
        assert!(!covers(&set("a"), &gone));
    }
}
