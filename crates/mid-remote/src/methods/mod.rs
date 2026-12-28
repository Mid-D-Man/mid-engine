// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! The methods, one table per subject. Adding a method is adding an entry to
//! a table: dispatch, parameter checking and `rpc.discover` all read it.

pub(crate) mod components;
#[cfg(feature = "app")]
mod control;
mod discover;
mod entities;
pub(crate) mod names;
mod prefabs;
pub(crate) mod query;
mod resources;
mod schema;
mod stats;
mod watching;

use crate::params::Method;

pub(crate) const TABLES: &[&[Method]] = &[
    discover::METHODS,
    schema::METHODS,
    stats::METHODS,
    query::METHODS,
    components::METHODS,
    entities::METHODS,
    names::METHODS,
    prefabs::METHODS,
    resources::METHODS,
    watching::METHODS,
    #[cfg(feature = "app")]
    control::METHODS,
];

pub(crate) fn all() -> impl Iterator<Item = &'static Method> {
    TABLES.iter().flat_map(|table| table.iter())
}

pub(crate) fn find(name: &str) -> Option<&'static Method> {
    all().find(|method| method.name == name)
}
