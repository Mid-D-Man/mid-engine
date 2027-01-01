// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "record.rs"
// ============================================================================
//! [`Record`]: what an instance looked like when it was spawned, kept on its
//! root.
//!
//! The changes an instance has are worked out against this and not against the
//! prefab as it is now, so that applying them writes back only what was changed
//! on this instance, whatever has happened to the prefab since.

use std::collections::{HashMap, HashSet};

use mid_reflect::Value;

use crate::capture::DERIVED;
use crate::member::PrefabInstance;
use crate::prefab::{
    entries, invalid, list, node_from_value, node_to_value, text, Node, PrefabError,
};
use crate::reference::{asset_id, under};
use crate::resolve::{addresses, Level, Source, Types};

/// What was spawned: one prefab's nodes, and the same for each prefab inside
/// it, each as that prefab alone.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Record {
    pub source: Source,
    /// The nodes by address, parents first.
    pub nodes: Vec<Node>,
    /// The prefabs nested in it, by the address each stands at.
    pub links: Vec<(String, Record)>,
    /// For a variant, its base.
    pub base: Option<Box<Record>>,
}

/// The address a node of a prefab standing at `at` has outside it.
pub(crate) fn outside(at: &str, root: &str, inner: &str) -> String {
    if inner == root {
        at.to_string()
    } else {
        format!("{at}/{inner}")
    }
}

/// The reverse of [`outside`]; `None` if `address` is not in that prefab.
pub(crate) fn inside(at: &str, root: &str, address: &str) -> Option<String> {
    if address == at {
        Some(root.to_string())
    } else if under(address, at) {
        Some(address[at.len() + 1..].to_string())
    } else {
        None
    }
}

impl Record {
    pub(crate) fn position(&self, address: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n.id == address)
    }

    /// The address of the root node.
    pub(crate) fn root(&self) -> &str {
        self.nodes.first().map_or("", |n| n.id.as_str())
    }

    /// The nested prefab standing at `address`, at any depth.
    pub(crate) fn link(&self, address: &str) -> Option<&Record> {
        self.links.iter().find_map(|(at, record)| {
            if at == address {
                Some(record)
            } else {
                let inner = inside(at, record.root(), address)?;
                record.link(&inner)
            }
        })
    }

    pub(crate) fn to_value(&self) -> Value {
        let mut out = vec![("prefab", Value::Str(self.source.name.clone()))];
        if let Some(id) = self.source.id {
            out.push(("asset", Value::Str(id.to_string())));
        }
        out.push((
            "nodes",
            Value::List(self.nodes.iter().map(node_to_value).collect()),
        ));
        if !self.links.is_empty() {
            let links = self.links.iter().map(|(at, record)| {
                Value::map([
                    ("node", Value::Str(at.clone())),
                    ("record", record.to_value()),
                ])
            });
            out.push(("links", Value::List(links.collect())));
        }
        if let Some(base) = &self.base {
            out.push(("base", base.to_value()));
        }
        Value::map(out)
    }

    pub(crate) fn from_value(value: &Value) -> Result<Self, PrefabError> {
        entries(value, "a record")?;
        let id = match value.get("asset") {
            None => None,
            some => Some(asset_id(&text(some, "asset")?)?),
        };
        let nodes = list(value.get("nodes"), "nodes")?
            .iter()
            .map(node_from_value)
            .collect::<Result<Vec<_>, _>>()?;
        if nodes.is_empty() {
            return Err(invalid("a record has no nodes"));
        }
        let links = match value.get("links") {
            None => Vec::new(),
            some => list(some, "links")?
                .iter()
                .map(|link| {
                    let at = text(link.get("node"), "node")?;
                    let record = link
                        .get("record")
                        .ok_or_else(|| invalid("a link has no `record`"))?;
                    Ok((at, Record::from_value(record)?))
                })
                .collect::<Result<Vec<_>, PrefabError>>()?,
        };
        let base = match value.get("base") {
            None => None,
            Some(base) => Some(Box::new(Record::from_value(base)?)),
        };
        Ok(Record {
            source: Source {
                name: text(value.get("prefab"), "prefab")?,
                id,
            },
            nodes,
            links,
            base,
        })
    }

    pub(crate) fn to_json(&self) -> String {
        self.to_value().to_json()
    }

    pub(crate) fn from_json(text: &str) -> Result<Self, PrefabError> {
        let value = Value::from_json(text).map_err(|e| PrefabError::Source(e.to_string()))?;
        Self::from_value(&value)
    }
}

/// What the whole instance was seen to hold, and what the prefab itself lists,
/// both by address. The difference is what spawning filled in.
pub(crate) struct Seen<'a> {
    pub nodes: HashMap<&'a str, &'a Node>,
    pub listed: HashMap<&'a str, HashSet<&'a str>>,
}

impl<'a> Seen<'a> {
    pub(crate) fn new(captured: &'a [Node], level: &'a Level) -> Self {
        Seen {
            nodes: captured.iter().map(|n| (n.id.as_str(), n)).collect(),
            listed: level
                .nodes
                .iter()
                .map(|n| {
                    let names = n.components.iter().map(|p| p.name.as_str()).collect();
                    (n.address.as_str(), names)
                })
                .collect(),
        }
    }

    /// The record of the prefab worked out as `level`, which stands at `at`
    /// (`None` for a base, whose addresses are the instance's own).
    pub(crate) fn pure(
        &self,
        level: &Level,
        source: &Source,
        at: Option<&str>,
        types: Types<'_>,
    ) -> Result<Record, PrefabError> {
        let root = level.nodes.first().map_or("", |n| n.address.as_str());
        let out = |inner: &str| match at {
            Some(at) => outside(at, root, inner),
            None => inner.to_string(),
        };

        let mut nodes = Vec::with_capacity(level.nodes.len());
        for flat in &level.nodes {
            let mut node = flat.to_node();
            for (name, value) in &mut node.components {
                if DERIVED.contains(&name.as_str()) {
                    *value = None;
                } else if let Some(value) = value {
                    *value = types.canonical(name, value);
                }
            }
            let outer = out(&flat.address);
            let listed = self.listed.get(outer.as_str());
            if let Some(seen) = self.nodes.get(outer.as_str()) {
                for (name, value) in &seen.components {
                    let added = listed.is_some_and(|l| l.contains(name.as_str()));
                    if flat.has(name) || added {
                        continue;
                    }
                    let mut value = value.clone();
                    if let Some(value) = &mut value {
                        let back = addresses(|a| {
                            let new = match at {
                                Some(at) => inside(at, root, a),
                                None => Some(a.to_string()),
                            };
                            Some(match new {
                                Some(new) => Value::Str(new),
                                None => mid_reflect::Reflect::to_value(&mid_ecs::Entity::dead()),
                            })
                        });
                        types.rewrite(&flat.address, name, value, back, |e| e)?;
                    }
                    node.components.push((name.clone(), value));
                }
            }
            nodes.push(node);
        }

        let links = level
            .links
            .iter()
            .map(|(inner, source, sub)| {
                let record = self.pure(sub, source, Some(&out(inner)), types)?;
                Ok((inner.clone(), record))
            })
            .collect::<Result<Vec<_>, PrefabError>>()?;
        let base = match &level.base {
            None => None,
            Some((source, base)) => Some(Box::new(self.pure(base, source, at, types)?)),
        };
        Ok(Record {
            source: source.clone(),
            nodes,
            links,
            base,
        })
    }
}

impl PrefabInstance {
    /// The component that keeps `record` on an instance's root.
    pub(crate) fn of(record: &Record) -> Self {
        PrefabInstance {
            prefab: record.source.name.clone(),
            asset: record
                .source
                .id
                .map_or_else(String::new, |id| id.to_string()),
            record: record.to_json(),
        }
    }
}
