// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "watch.rs"
// ============================================================================
//! Watches: what a session remembers about something a client asked to hear
//! about, and what changed in it since it last looked.
//!
//! A watch compares values. It does not read change ticks, so it sees every
//! way a value can change (the Sparse Shell keeps no ticks), and says nothing
//! when a write leaves a value as it was. Each look reads everything the
//! watch covers.

use std::collections::{HashMap, HashSet};

use mid_ecs::{Entity, QueryRow, ReflectQuery, World};
use mid_reflect::Value;

use crate::jsonrpc::{code, RpcError};
use crate::methods::{components, query};

/// The most watches one session holds at once.
pub const MAX_WATCHES: usize = 64;

/// The method name of the notifications a watch produces.
pub const WATCH_EVENT: &str = "world.watch.event";

/// `(name, value)` pairs, as read.
type Components = Vec<(String, Value)>;

enum Subject {
    Entity {
        entity: Entity,
        names: Option<Vec<String>>,
        last: Components,
    },
    Query {
        query: ReflectQuery,
        last: Vec<QueryRow>,
    },
}

struct Watch {
    id: u64,
    subject: Subject,
}

/// A session's watches, in the order they were asked for.
#[derive(Default)]
pub(crate) struct Watches {
    list: Vec<Watch>,
    last_id: u64,
}

/// What one look at a watch found.
enum Look {
    Unchanged,
    /// The event's parameters, after `watch`.
    Changed(Vec<(String, Value)>),
    /// The last event this watch sends.
    Ended(Vec<(String, Value)>),
}

impl Watches {
    pub(crate) fn len(&self) -> usize {
        self.list.len()
    }

    pub(crate) fn clear(&mut self) {
        self.list.clear();
    }

    fn room(&self) -> Result<(), RpcError> {
        if self.list.len() < MAX_WATCHES {
            return Ok(());
        }
        Err(RpcError::new(
            code::WATCH_LIMIT,
            format!("a session holds at most {MAX_WATCHES} watches"),
        ))
    }

    fn add(&mut self, subject: Subject) -> u64 {
        self.last_id += 1;
        self.list.push(Watch {
            id: self.last_id,
            subject,
        });
        self.last_id
    }

    /// Starts watching `entity`; `now` is what the caller was just told.
    pub(crate) fn watch_entity(
        &mut self,
        entity: Entity,
        names: Option<Vec<String>>,
        now: Components,
    ) -> Result<u64, RpcError> {
        self.room()?;
        Ok(self.add(Subject::Entity {
            entity,
            names,
            last: now,
        }))
    }

    /// Starts watching `query`; `now` is what the caller was just told.
    pub(crate) fn watch_query(
        &mut self,
        query: ReflectQuery,
        now: Vec<QueryRow>,
    ) -> Result<u64, RpcError> {
        self.room()?;
        Ok(self.add(Subject::Query { query, last: now }))
    }

    /// Whether there was such a watch.
    pub(crate) fn remove(&mut self, id: u64) -> bool {
        let before = self.list.len();
        self.list.retain(|watch| watch.id != id);
        self.list.len() != before
    }

    /// Looks at every watch and returns the parameters of the events to send,
    /// dropping the watches that ended.
    pub(crate) fn look(&mut self, world: &World) -> Vec<Value> {
        let mut events = Vec::new();
        self.list.retain_mut(|watch| {
            let (entries, keep) = match look_at(world, &mut watch.subject) {
                Look::Unchanged => return true,
                Look::Changed(entries) => (entries, true),
                Look::Ended(entries) => (entries, false),
            };
            let mut params = vec![("watch".to_string(), Value::from_u64(watch.id))];
            params.extend(entries);
            events.push(Value::Map(params));
            keep
        });
        events
    }
}

fn entry(key: &str, value: Value) -> (String, Value) {
    (key.to_string(), value)
}

fn failed(error: &RpcError) -> Look {
    Look::Ended(vec![
        entry("error", error.to_value()),
        entry("closed", Value::Bool(true)),
    ])
}

fn look_at(world: &World, subject: &mut Subject) -> Look {
    match subject {
        Subject::Entity {
            entity,
            names,
            last,
        } => {
            if !world.is_alive(*entity) {
                return Look::Ended(vec![entry("despawned", Value::Bool(true))]);
            }
            match components::snapshot(world, *entity, names.as_deref()) {
                Err(e) => failed(&e),
                Ok(read) => {
                    let look = entity_changes(last, &read.components);
                    *last = read.components;
                    look
                }
            }
        }
        Subject::Query { query: asked, last } => match query::run(world, asked) {
            Err(e) => failed(&e),
            Ok(response) => {
                let look = query_changes(last, &response.rows);
                *last = response.rows;
                look
            }
        },
    }
}

fn entity_changes(last: &Components, now: &Components) -> Look {
    let before: HashMap<&str, &Value> = last.iter().map(|(n, v)| (n.as_str(), v)).collect();
    let after: HashSet<&str> = now.iter().map(|(n, _)| n.as_str()).collect();
    let changed: Components = now
        .iter()
        .filter(|(name, value)| {
            !before
                .get(name.as_str())
                .is_some_and(|old| same(old, value))
        })
        .cloned()
        .collect();
    let removed: Vec<Value> = last
        .iter()
        .filter(|(name, _)| !after.contains(name.as_str()))
        .map(|(name, _)| Value::from(name.as_str()))
        .collect();
    if changed.is_empty() && removed.is_empty() {
        return Look::Unchanged;
    }
    Look::Changed(vec![
        entry("changed", Value::Map(changed)),
        entry("removed", Value::List(removed)),
    ])
}

fn query_changes(last: &[QueryRow], now: &[QueryRow]) -> Look {
    let before: HashMap<Entity, &QueryRow> = last.iter().map(|row| (row.entity, row)).collect();
    let after: HashSet<Entity> = now.iter().map(|row| row.entity).collect();
    let mut added = Vec::new();
    let mut changed = Vec::new();
    for row in now {
        match before.get(&row.entity) {
            None => added.push(row.to_value()),
            Some(old) if !same_row(old, row) => changed.push(row.to_value()),
            Some(_) => {}
        }
    }
    let removed: Vec<Value> = last
        .iter()
        .filter(|row| !after.contains(&row.entity))
        .map(|row| Value::from_u64(row.entity.as_ffi()))
        .collect();
    if added.is_empty() && changed.is_empty() && removed.is_empty() {
        return Look::Unchanged;
    }
    Look::Changed(vec![
        entry("added", Value::List(added)),
        entry("changed", Value::List(changed)),
        entry("removed", Value::List(removed)),
    ])
}

fn same_row(a: &QueryRow, b: &QueryRow) -> bool {
    a.has == b.has && same_entries(&a.components, &b.components)
}

fn same_entries(a: &[(String, Value)], b: &[(String, Value)]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|((ka, va), (kb, vb))| ka == kb && same(va, vb))
}

/// Equality with floats compared by their bits. `==` would call a NaN
/// changed on every look.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
        (Value::List(a), Value::List(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Map(a), Value::Map(b)) => same_entries(a, b),
        _ => a == b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_compare_by_bits_all_the_way_down() {
        let nan = || {
            Value::map([(
                "v",
                Value::List(vec![Value::Float(f64::NAN), Value::Float(1.0)]),
            )])
        };
        assert_ne!(nan(), nan());
        assert!(same(&nan(), &nan()));
        assert!(!same(&Value::Float(0.0), &Value::Float(-0.0)));
        assert!(!same(&Value::Int(1), &Value::Float(1.0)));
    }

    #[test]
    fn same_notices_names_and_lengths() {
        let one = Value::map([("a", Value::Int(1))]);
        let other_name = Value::map([("b", Value::Int(1))]);
        let longer = Value::map([("a", Value::Int(1)), ("b", Value::Int(2))]);
        assert!(!same(&one, &other_name));
        assert!(!same(&one, &longer));
        assert!(!same(
            &Value::List(vec![Value::Int(1)]),
            &Value::List(vec![Value::Int(1), Value::Int(1)])
        ));
    }
}
