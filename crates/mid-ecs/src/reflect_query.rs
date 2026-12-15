// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-reflect.md, section "reflect_query.rs"
// ============================================================================
//! Run-time queries by component *name*, returning values (feature `reflect`).
//!
//! [`World::dyn_query`] answers a question put in component ids. This layer
//! puts names on it, through a [`TypeRegistry`]: a [`ReflectQuery`] lists
//! registered component names, and each matching entity comes back with the
//! values of the components the query selected ([`QueryRow`]). It is what a
//! console, an inspector, a script host or a C caller has: strings in,
//! entities and values out.
//!
//! A name resolves to the type registered under it, and the type to whichever
//! storage this world holds it in; the query then runs as a [`DynQuery`]. A
//! registered type that nothing in this world has used is not an error: it
//! matches nothing (see [`DynTerm::Unseen`]). A name that is not registered,
//! or is registered but not as a component, is.
//!
//! The request and the response also have a JSON text form
//! ([`ReflectQuery::from_json`], [`QueryResponse::to_json`]), and
//! [`World::query_json`] runs a request from text against the registry the
//! world holds as a resource ([`World::set_type_registry`]). The C API's
//! `mid_ecs_world_query_json` is a wrapper around it.
//!
//! ```
//! use mid_ecs::reflect::register_core_components;
//! use mid_ecs::{LocalTransform, World};
//! use mid_math::Vec3;
//! use mid_reflect::TypeRegistry;
//!
//! let mut registry = TypeRegistry::new();
//! register_core_components(&mut registry).unwrap();
//!
//! let mut world = World::new();
//! let e = world.spawn();
//! world.insert_static(e, LocalTransform::from_translation(Vec3::new(1.0, 2.0, 3.0)));
//! world.set_type_registry(registry);
//!
//! let json = world
//!     .query_json(r#"{"with": ["mid_ecs::LocalTransform"], "select": ["mid_ecs::LocalTransform"]}"#)
//!     .unwrap();
//! assert!(json.starts_with(r#"{"total":1,"count":1,"rows":[{"entity":"#));
//! ```

use std::any::TypeId;
use std::fmt;

use mid_reflect::{Registration, TypeRegistry, Value};

use crate::dyn_query::{DynQuery, DynQueryError, DynTerm, Storage};
use crate::reflect::ReflectComponent;
use crate::tick::Tick;
use crate::world::{Entity, World};

/// A run-time query written in registered component names. The lists mean
/// what they do in [`DynQuery`]; this adds [`Self::select`], the components
/// whose values come back.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReflectQuery {
    /// Must have all of these.
    pub with: Vec<String>,
    /// Must have none of these.
    pub without: Vec<String>,
    /// Must have at least one of these (no constraint when empty).
    pub any_of: Vec<String>,
    /// Must have each, inserted after [`Self::since`]. Archetype Core only.
    pub added: Vec<String>,
    /// Must have each, inserted or changed after [`Self::since`]. Archetype
    /// Core only.
    pub changed: Vec<String>,
    /// The tick `added` and `changed` count from (see [`DynQuery::since`]).
    pub since: u32,
    /// Components whose values are returned for each match. They do not
    /// filter: an entity that lacks one is returned without it.
    pub select: Vec<String>,
    /// Components whose presence is returned for each match. They do not
    /// filter.
    pub has: Vec<String>,
    /// Matches to skip before the first one returned.
    pub offset: usize,
    /// Matches to return at most; `None` is all.
    pub limit: Option<usize>,
    /// Also match entities that are [`Disabled`](crate::Disabled) or
    /// [`InheritedDisabled`](crate::InheritedDisabled). Off by default (see
    /// [`DynQuery::include_disabled`]); naming either marker in
    /// `with`/`without`/`any_of` lifts only that marker's skip.
    pub include_disabled: bool,
    /// Components whose switched-off state (`toggle.rs`) this query ignores
    /// (see [`DynQuery::include_toggled`]): an entity that holds one off still
    /// counts as having it in every list, and `select` returns its value.
    /// Without it an off component is absent to the query.
    pub include_toggled: Vec<String>,
}

/// One matching entity with what was asked about it.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryRow {
    /// The entity.
    pub entity: Entity,
    /// For each name in [`ReflectQuery::select`] (first occurrence, in order)
    /// that the entity holds: the registered name and its current value.
    pub components: Vec<(String, Value)>,
    /// For each name in [`ReflectQuery::has`] (first occurrence, in order):
    /// whether the entity holds it.
    pub has: Vec<(String, bool)>,
}

/// What [`World::reflect_query`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryResponse {
    /// How many entities matched in all, before offset and limit.
    pub total: usize,
    /// The matches after offset and limit, in the order [`DynResult::rows`]
    /// documents.
    ///
    /// [`DynResult::rows`]: crate::dyn_query::DynResult::rows
    pub rows: Vec<QueryRow>,
}

/// Why a name-based query was refused. Nothing was read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryError {
    /// No type is registered under this name.
    UnknownComponent(String),
    /// The type is registered, but not as a component.
    NotAComponent(String),
    /// [`World::query_json`] was called on a world with no
    /// [`TypeRegistry`] resource.
    NoRegistry,
    /// A Sparse Shell component was named in `added` or `changed`; the Shell
    /// keeps no change ticks.
    ShellHasNoTicks(String),
    /// The request text is not a valid request: not JSON, not an object, an
    /// unknown key, or a value of the wrong kind. The text says which.
    Spec(String),
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QueryError::UnknownComponent(name) => write!(f, "no type registered as `{name}`"),
            QueryError::NotAComponent(name) => {
                write!(f, "`{name}` is registered, but not as a component")
            }
            QueryError::NoRegistry => write!(f, "the world holds no type registry"),
            QueryError::ShellHasNoTicks(name) => write!(
                f,
                "`{name}` is a Sparse Shell component and cannot be used in added/changed: the Shell keeps no change ticks"
            ),
            QueryError::Spec(why) => write!(f, "invalid query: {why}"),
        }
    }
}

impl std::error::Error for QueryError {}

// ── request: JSON in ────────────────────────────────────────────────────────

const KEYS: &str = "with, without, any_of, added, changed, since, select, has, limit, offset, \
     include_disabled, include_toggled";

fn spec_error(why: String) -> QueryError {
    QueryError::Spec(why)
}

fn names_of(key: &str, value: &Value) -> Result<Vec<String>, QueryError> {
    let Some(items) = value.as_list() else {
        return Err(spec_error(format!(
            "`{key}` must be a list of names, found {}",
            value.kind_name()
        )));
    };
    items
        .iter()
        .map(|item| {
            item.as_str().map(str::to_owned).ok_or_else(|| {
                spec_error(format!(
                    "`{key}` must hold only strings, found {}",
                    item.kind_name()
                ))
            })
        })
        .collect()
}

fn flag_of(key: &str, value: &Value) -> Result<bool, QueryError> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        other => Err(spec_error(format!(
            "`{key}` must be true or false, found {}",
            other.kind_name()
        ))),
    }
}

fn count_of(key: &str, value: &Value) -> Result<u64, QueryError> {
    value.as_u64().ok_or_else(|| {
        spec_error(format!(
            "`{key}` must be a non-negative integer, found {}",
            value.kind_name()
        ))
    })
}

impl ReflectQuery {
    /// A query that matches every entity and selects nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads a request from a [`Value`]: a map whose keys are the field names
    /// of this struct, all optional. See [`Self::from_json`].
    ///
    /// # Errors
    /// [`QueryError::Spec`] for anything that is not a request: not a map, a
    /// key that is not one of the twelve, a name list that is not a list of
    /// strings, a count that is not a non-negative integer, a `since` above
    /// `u32::MAX`, an `include_disabled` that is not a boolean.
    pub fn from_value(value: &Value) -> Result<Self, QueryError> {
        let Some(entries) = value.as_map() else {
            return Err(spec_error(format!(
                "a query is an object, found {}",
                value.kind_name()
            )));
        };
        let mut query = ReflectQuery::new();
        for (key, value) in entries {
            match key.as_str() {
                "with" => query.with = names_of(key, value)?,
                "without" => query.without = names_of(key, value)?,
                "any_of" => query.any_of = names_of(key, value)?,
                "added" => query.added = names_of(key, value)?,
                "changed" => query.changed = names_of(key, value)?,
                "select" => query.select = names_of(key, value)?,
                "has" => query.has = names_of(key, value)?,
                "include_disabled" => query.include_disabled = flag_of(key, value)?,
                "include_toggled" => query.include_toggled = names_of(key, value)?,
                "since" => {
                    query.since = u32::try_from(count_of(key, value)?)
                        .map_err(|_| spec_error(format!("`since` must be at most {}", u32::MAX)))?;
                }
                "offset" => {
                    query.offset = usize::try_from(count_of(key, value)?)
                        .map_err(|_| spec_error("`offset` is too large".to_string()))?;
                }
                "limit" => {
                    query.limit = match value {
                        Value::Null => None,
                        _ => Some(
                            usize::try_from(count_of(key, value)?)
                                .map_err(|_| spec_error("`limit` is too large".to_string()))?,
                        ),
                    };
                }
                other => {
                    return Err(spec_error(format!(
                        "unknown key `{other}` (the keys are {KEYS})"
                    )));
                }
            }
        }
        Ok(query)
    }

    /// Reads a request from JSON text: one object, every key optional and
    /// strict (an unknown key is an error, not ignored).
    ///
    /// ```text
    /// {
    ///   "with": ["game::Health"], "without": [], "any_of": [],
    ///   "added": [], "changed": [], "since": 0,
    ///   "select": ["game::Health"], "has": ["game::Shield"],
    ///   "offset": 0, "limit": 100, "include_disabled": false,
    ///   "include_toggled": ["game::Shield"]
    /// }
    /// ```
    ///
    /// `limit` may be `null` (no limit). `include_disabled` defaults to
    /// `false`: disabled entities are skipped unless asked for.
    /// `include_toggled` names the components whose switched-off state the
    /// query ignores (none by default: a component that is off is absent to
    /// the query). `{}` is the query that matches every live, enabled entity.
    ///
    /// # Errors
    /// [`QueryError::Spec`] if the text is not JSON or not a request.
    pub fn from_json(text: &str) -> Result<Self, QueryError> {
        let value = Value::from_json(text).map_err(|e| spec_error(e.to_string()))?;
        Self::from_value(&value)
    }
}

// ── response: JSON out ──────────────────────────────────────────────────────

impl QueryRow {
    /// This row as a [`Value`]: `{"entity": <u64>, "components": {name: value},
    /// "has": {name: bool}}`. The entity is `Entity::as_ffi`.
    pub fn to_value(&self) -> Value {
        Value::map([
            ("entity", Value::from_u64(self.entity.as_ffi())),
            ("components", Value::Map(self.components.clone())),
            (
                "has",
                Value::Map(
                    self.has
                        .iter()
                        .map(|(name, present)| (name.clone(), Value::Bool(*present)))
                        .collect(),
                ),
            ),
        ])
    }
}

impl QueryResponse {
    /// The response as a [`Value`]: `{"total": n, "count": n, "rows": [...]}`
    /// where `count` is the number of rows returned and each row is
    /// [`QueryRow::to_value`]. All three keys are always present, and so are
    /// `components` and `has` in each row (empty when nothing was asked).
    pub fn to_value(&self) -> Value {
        Value::map([
            ("total", Value::from_u64(self.total as u64)),
            ("count", Value::from_u64(self.rows.len() as u64)),
            (
                "rows",
                Value::List(self.rows.iter().map(QueryRow::to_value).collect()),
            ),
        ])
    }

    /// [`Self::to_value`] as compact JSON text.
    ///
    /// An entity id above 2^53 is not exact in a JavaScript number; ids stay
    /// below that until one index has been reused about a million times (the
    /// generation is the high 32 bits and goes up by 2 per reuse).
    pub fn to_json(&self) -> String {
        self.to_value().to_json()
    }
}

// ── running a query ─────────────────────────────────────────────────────────

/// A name resolved against the registry and the world.
struct Named<'r> {
    name: &'r str,
    type_id: TypeId,
    term: DynTerm,
    data: &'r ReflectComponent,
}

fn resolve<'r>(
    world: &World,
    registry: &'r TypeRegistry,
    name: &str,
) -> Result<Named<'r>, QueryError> {
    let registration: &'r Registration = registry
        .get(name)
        .ok_or_else(|| QueryError::UnknownComponent(name.to_string()))?;
    let data = registration
        .data::<ReflectComponent>()
        .ok_or_else(|| QueryError::NotAComponent(name.to_string()))?;
    Ok(Named {
        name: registration.name(),
        type_id: registration.type_id(),
        term: world.dyn_term_for_type(registration.type_id()),
        data,
    })
}

fn resolve_all<'r>(
    world: &World,
    registry: &'r TypeRegistry,
    names: &[String],
) -> Result<Vec<Named<'r>>, QueryError> {
    names
        .iter()
        .map(|name| resolve(world, registry, name))
        .collect()
}

/// `list` with later repeats of a name dropped, so each key of a response map
/// appears once.
fn first_occurrences<'r>(list: Vec<Named<'r>>) -> Vec<Named<'r>> {
    let mut kept: Vec<Named<'r>> = Vec::with_capacity(list.len());
    for named in list {
        if !kept.iter().any(|k| k.name == named.name) {
            kept.push(named);
        }
    }
    kept
}

fn terms(list: &[Named<'_>]) -> Vec<DynTerm> {
    list.iter().map(|named| named.term).collect()
}

impl World {
    /// Runs `query` against this world, naming components through `registry`.
    /// See the module docs for what a name resolves to.
    ///
    /// Cost: the cost of the [`DynQuery`] it becomes, plus one value read per
    /// returned row per selected component. Only rows that survive offset and
    /// limit are read.
    ///
    /// # Errors
    /// [`QueryError::UnknownComponent`] / [`QueryError::NotAComponent`] for a
    /// name in any list, [`QueryError::ShellHasNoTicks`] for a Sparse Shell
    /// component in `added` or `changed`. Names are checked first, then the
    /// tick rule, and both before anything is read, so the answer does not
    /// depend on what the world holds.
    pub fn reflect_query(
        &self,
        registry: &TypeRegistry,
        query: &ReflectQuery,
    ) -> Result<QueryResponse, QueryError> {
        let with = resolve_all(self, registry, &query.with)?;
        let without = resolve_all(self, registry, &query.without)?;
        let any_of = resolve_all(self, registry, &query.any_of)?;
        let added = resolve_all(self, registry, &query.added)?;
        let changed = resolve_all(self, registry, &query.changed)?;
        let select = first_occurrences(resolve_all(self, registry, &query.select)?);
        let has = first_occurrences(resolve_all(self, registry, &query.has)?);
        let lifted = resolve_all(self, registry, &query.include_toggled)?;

        // By the registered storage as well as by what the world holds, so a
        // type no entity has been given yet is refused too.
        for named in added.iter().chain(&changed) {
            if named.data.storage() == Storage::Shell || matches!(named.term, DynTerm::Shell(_)) {
                return Err(QueryError::ShellHasNoTicks(named.name.to_string()));
            }
        }

        let dynamic = DynQuery {
            with: terms(&with),
            without: terms(&without),
            any_of: terms(&any_of),
            added: terms(&added),
            changed: terms(&changed),
            since: Tick::new(query.since),
            has: terms(&has),
            offset: query.offset,
            limit: query.limit,
            include_disabled: query.include_disabled,
            include_toggled: terms(&lifted),
        };
        let result = self.dyn_query(&dynamic).map_err(|e| match e {
            // Unreachable after the check above, kept as an error rather than
            // a panic in case the two ever disagree.
            DynQueryError::ShellHasNoTicks(id) => {
                QueryError::ShellHasNoTicks(format!("component id {}", id.as_u32()))
            }
        })?;

        let rows = result
            .rows
            .into_iter()
            .map(|row| QueryRow {
                components: select
                    .iter()
                    .filter_map(|named| {
                        // A component that is switched off is absent to the
                        // query, so its value is not returned, unless the
                        // query lifts it (`toggle.rs`).
                        let off = self.is_component_enabled_by_type(row.entity, named.type_id)
                            == Some(false)
                            && !lifted.iter().any(|l| l.type_id == named.type_id);
                        if off {
                            return None;
                        }
                        named
                            .data
                            .get(self, row.entity)
                            .map(|value| (named.name.to_string(), value))
                    })
                    .collect(),
                has: has
                    .iter()
                    .zip(&row.has)
                    .map(|(named, present)| (named.name.to_string(), *present))
                    .collect(),
                entity: row.entity,
            })
            .collect();
        Ok(QueryResponse {
            total: result.total,
            rows,
        })
    }

    /// Stores `registry` in this world as a resource, replacing and returning
    /// the one already there. [`Self::query_json`] and the C API read it.
    ///
    /// The resource is the [`TypeRegistry`] itself, so
    /// `world.get_resource::<TypeRegistry>()` finds it too. Registering more
    /// types afterwards goes through `get_resource_mut`.
    pub fn set_type_registry(&mut self, registry: TypeRegistry) -> Option<TypeRegistry> {
        self.insert_resource(registry)
    }

    /// The registry stored by [`Self::set_type_registry`], if there is one.
    pub fn type_registry(&self) -> Option<&TypeRegistry> {
        self.get_resource::<TypeRegistry>()
    }

    /// Runs a request given as JSON text (see [`ReflectQuery::from_json`]) and
    /// returns the response as JSON text (see [`QueryResponse::to_json`]),
    /// naming components through the registry the world holds.
    ///
    /// # Errors
    /// [`QueryError::Spec`] if the text is not a valid request (checked first,
    /// since it is wrong whatever the world holds), [`QueryError::NoRegistry`]
    /// if no registry was stored, and whatever [`Self::reflect_query`] returns.
    pub fn query_json(&self, spec: &str) -> Result<String, QueryError> {
        let query = ReflectQuery::from_json(spec)?;
        let registry = self.type_registry().ok_or(QueryError::NoRegistry)?;
        Ok(self.reflect_query(registry, &query)?.to_json())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reflect::{register_component, register_shell_component};
    use mid_reflect::{impl_reflect_newtype, impl_reflect_struct};

    // Archetype Core components.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Health {
        current: u32,
        max: u32,
    }
    impl_reflect_struct!("test::Health" => Health { current: u32, max: u32 });

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Armor(u8);
    impl_reflect_newtype!("test::Armor" => Armor(u8));

    /// Registered, never inserted anywhere.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Idle(u8);
    impl_reflect_newtype!("test::Idle" => Idle(u8));

    // Sparse Shell components.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Mood(u8);
    impl_reflect_newtype!("test::Mood" => Mood(u8));

    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Aura {
        power: u32,
    }
    impl_reflect_struct!("test::Aura" => Aura { power: u32 });

    /// A Shell component nobody has been given.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Spare(u8);
    impl_reflect_newtype!("test::Spare" => Spare(u8));

    /// Registered as a type, never as a component.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Plain {
        n: u32,
    }
    impl_reflect_struct!("test::Plain" => Plain { n: u32 });

    fn registry() -> TypeRegistry {
        let mut registry = TypeRegistry::new();
        register_component::<Health>(&mut registry).unwrap();
        register_component::<Armor>(&mut registry).unwrap();
        register_component::<Idle>(&mut registry).unwrap();
        register_shell_component::<Mood>(&mut registry).unwrap();
        register_shell_component::<Aura>(&mut registry).unwrap();
        register_shell_component::<Spare>(&mut registry).unwrap();
        registry.register::<Plain>().unwrap();
        registry
    }

    struct Fixture {
        world: World,
        registry: TypeRegistry,
        a: Entity,
        b: Entity,
        c: Entity,
        d: Entity,
        e: Entity,
    }

    /// | name | Core             | Shell        |
    /// |------|------------------|--------------|
    /// | a    | Health, Armor    |              |
    /// | b    | Health           | Mood         |
    /// | c    | Armor            | Mood, Aura   |
    /// | d    |                  |              |
    /// | e    | Health           | Mood, Aura   |
    fn fixture() -> Fixture {
        let mut world = World::new();
        let a = world.spawn();
        world.insert_static(
            a,
            Health {
                current: 10,
                max: 10,
            },
        );
        world.insert_static(a, Armor(1));
        let b = world.spawn();
        world.insert_static(
            b,
            Health {
                current: 5,
                max: 10,
            },
        );
        world.insert(b, Mood(2));
        let c = world.spawn();
        world.insert_static(c, Armor(3));
        world.insert(c, Mood(4));
        world.insert(c, Aura { power: 40 });
        let d = world.spawn();
        let e = world.spawn();
        world.insert_static(
            e,
            Health {
                current: 1,
                max: 10,
            },
        );
        world.insert(e, Mood(6));
        world.insert(e, Aura { power: 60 });
        Fixture {
            world,
            registry: registry(),
            a,
            b,
            c,
            d,
            e,
        }
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn run(f: &Fixture, query: ReflectQuery) -> QueryResponse {
        f.world
            .reflect_query(&f.registry, &query)
            .expect("query accepted")
    }

    fn sorted_entities(response: &QueryResponse) -> Vec<Entity> {
        let mut list: Vec<Entity> = response.rows.iter().map(|r| r.entity).collect();
        list.sort_by_key(|e| e.as_ffi());
        list
    }

    fn sorted(mut list: Vec<Entity>) -> Vec<Entity> {
        list.sort_by_key(|e| e.as_ffi());
        list
    }

    fn row(response: &QueryResponse, entity: Entity) -> &QueryRow {
        response
            .rows
            .iter()
            .find(|r| r.entity == entity)
            .unwrap_or_else(|| panic!("{entity:?} is in the response"))
    }

    // ── components switched off ─────────────────────────────────────────

    #[test]
    fn a_component_that_is_off_is_absent_to_a_query_unless_include_toggled_names_it() {
        let mut f = fixture();
        f.world.register_toggleable::<Health>().unwrap();
        f.world.register_toggleable::<Mood>().unwrap();
        f.world.set_component_enabled::<Health>(f.b, false).unwrap();
        f.world.set_component_enabled::<Mood>(f.e, false).unwrap();

        let health = ReflectQuery {
            with: names(&["test::Health"]),
            select: names(&["test::Health", "test::Mood"]),
            has: names(&["test::Mood"]),
            ..ReflectQuery::new()
        };
        let plain = run(&f, health.clone());
        assert_eq!(
            sorted_entities(&plain),
            sorted(vec![f.a, f.e]),
            "b's Health is off"
        );
        let e_row = row(&plain, f.e);
        assert!(
            e_row
                .components
                .iter()
                .all(|(name, _)| name != "test::Mood"),
            "e's Mood is off, so it is not selected"
        );
        assert_eq!(e_row.has, vec![("test::Mood".to_string(), false)]);

        let lifted = run(
            &f,
            ReflectQuery {
                include_toggled: names(&["test::Health", "test::Mood"]),
                ..health
            },
        );
        assert_eq!(sorted_entities(&lifted), sorted(vec![f.a, f.b, f.e]));
        let e_row = row(&lifted, f.e);
        assert!(e_row
            .components
            .iter()
            .any(|(name, _)| name == "test::Mood"));
        assert_eq!(e_row.has, vec![("test::Mood".to_string(), true)]);
    }

    #[test]
    fn without_matches_the_entity_whose_component_is_off_and_a_shell_with_follows_it() {
        let mut f = fixture();
        f.world.register_toggleable::<Mood>().unwrap();
        f.world.set_component_enabled::<Mood>(f.b, false).unwrap();
        let without = run(
            &f,
            ReflectQuery {
                without: names(&["test::Mood"]),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(sorted_entities(&without), sorted(vec![f.a, f.b, f.d]));
        let with = run(
            &f,
            ReflectQuery {
                with: names(&["test::Mood"]),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(sorted_entities(&with), sorted(vec![f.c, f.e]));
        let lifted = run(
            &f,
            ReflectQuery {
                with: names(&["test::Mood"]),
                include_toggled: names(&["test::Mood"]),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(sorted_entities(&lifted), sorted(vec![f.b, f.c, f.e]));
    }

    #[test]
    fn include_toggled_names_are_checked_like_the_other_terms() {
        let f = fixture();
        let query = |name: &str| ReflectQuery {
            include_toggled: names(&[name]),
            ..ReflectQuery::new()
        };
        assert!(f
            .world
            .reflect_query(&f.registry, &query("test::Health"))
            .is_ok());
        assert!(f
            .world
            .reflect_query(&f.registry, &query("test::Nope"))
            .is_err());
        assert!(f
            .world
            .reflect_query(&f.registry, &query("test::Plain"))
            .is_err());
    }

    // ── running a query ─────────────────────────────────────────────────

    #[test]
    fn select_returns_the_values_of_core_and_shell_components() {
        let f = fixture();
        let response = run(
            &f,
            ReflectQuery {
                with: names(&["test::Health"]),
                select: names(&["test::Health", "test::Mood"]),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(response.total, 3);
        assert_eq!(sorted_entities(&response), sorted(vec![f.a, f.b, f.e]));

        for entity in [f.a, f.b, f.e] {
            let expected: Vec<(String, Value)> = ["test::Health", "test::Mood"]
                .iter()
                .filter_map(|name| {
                    f.world
                        .reflect_component(&f.registry, entity, name)
                        .ok()
                        .map(|value| (name.to_string(), value))
                })
                .collect();
            assert_eq!(row(&response, entity).components, expected);
        }
        // `a` has no Mood: it is returned without it.
        assert_eq!(row(&response, f.a).components.len(), 1);
        assert_eq!(
            row(&response, f.b).components[1],
            ("test::Mood".to_string(), Value::Int(2))
        );
        assert_eq!(
            row(&response, f.e).components[0]
                .1
                .get_path("current")
                .unwrap(),
            &Value::Int(1)
        );
    }

    #[test]
    fn select_does_not_filter() {
        let f = fixture();
        let response = run(
            &f,
            ReflectQuery {
                select: names(&["test::Aura"]),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(response.total, 5);
        for entity in [f.a, f.b, f.d] {
            assert!(row(&response, entity).components.is_empty());
        }
        assert_eq!(
            row(&response, f.c).components,
            vec![(
                "test::Aura".to_string(),
                Value::map([("power", Value::Int(40))])
            )]
        );
    }

    #[test]
    fn has_reports_presence_by_name_in_both_storages() {
        let f = fixture();
        let response = run(
            &f,
            ReflectQuery {
                has: names(&["test::Armor", "test::Mood", "test::Idle"]),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(response.total, 5, "has does not filter");
        let has = |e| {
            row(&response, e)
                .has
                .iter()
                .map(|(_, present)| *present)
                .collect::<Vec<_>>()
        };
        assert_eq!(has(f.a), [true, false, false]);
        assert_eq!(has(f.b), [false, true, false]);
        assert_eq!(has(f.c), [true, true, false]);
        assert_eq!(has(f.d), [false, false, false]);
        assert_eq!(
            row(&response, f.a).has[0].0,
            "test::Armor",
            "keyed by the registered name"
        );
    }

    #[test]
    fn names_filter_across_both_storages_together() {
        let f = fixture();
        let q = |with: &[&str], without: &[&str], any_of: &[&str]| ReflectQuery {
            with: names(with),
            without: names(without),
            any_of: names(any_of),
            ..ReflectQuery::new()
        };
        let got = |query| sorted_entities(&run(&f, query));
        assert_eq!(got(q(&["test::Health"], &["test::Mood"], &[])), vec![f.a]);
        assert_eq!(
            got(q(&[], &[], &["test::Armor", "test::Aura"])),
            sorted(vec![f.a, f.c, f.e])
        );
        assert_eq!(
            got(q(&["test::Mood", "test::Aura"], &[], &[])),
            sorted(vec![f.c, f.e])
        );
        assert_eq!(got(q(&["test::Mood"], &["test::Aura"], &[])), vec![f.b]);
        assert_eq!(got(q(&[], &["test::Mood"], &[])), sorted(vec![f.a, f.d]));
    }

    #[test]
    fn a_repeated_name_in_select_or_has_is_answered_once() {
        let f = fixture();
        let response = run(
            &f,
            ReflectQuery {
                with: names(&["test::Mood"]),
                select: names(&["test::Mood", "test::Mood"]),
                has: names(&["test::Aura", "test::Aura"]),
                ..ReflectQuery::new()
            },
        );
        for r in &response.rows {
            assert_eq!(r.components.len(), 1);
            assert_eq!(r.has.len(), 1);
        }
    }

    #[test]
    fn an_unknown_or_non_component_name_is_an_error_in_every_list() {
        let f = fixture();
        type Set = fn(&mut ReflectQuery, Vec<String>);
        let setters: [(&str, Set); 7] = [
            ("with", |q, v| q.with = v),
            ("without", |q, v| q.without = v),
            ("any_of", |q, v| q.any_of = v),
            ("added", |q, v| q.added = v),
            ("changed", |q, v| q.changed = v),
            ("select", |q, v| q.select = v),
            ("has", |q, v| q.has = v),
        ];
        for (list, set) in setters {
            let mut unknown = ReflectQuery::new();
            set(&mut unknown, names(&["test::Nope"]));
            assert_eq!(
                f.world.reflect_query(&f.registry, &unknown),
                Err(QueryError::UnknownComponent("test::Nope".into())),
                "{list}"
            );
            let mut plain = ReflectQuery::new();
            set(&mut plain, names(&["test::Plain"]));
            assert_eq!(
                f.world.reflect_query(&f.registry, &plain),
                Err(QueryError::NotAComponent("test::Plain".into())),
                "{list}"
            );
        }
    }

    #[test]
    fn a_registered_component_nobody_has_matches_nothing() {
        let f = fixture();
        let q = |with: &[&str], without: &[&str], any_of: &[&str]| ReflectQuery {
            with: names(with),
            without: names(without),
            any_of: names(any_of),
            ..ReflectQuery::new()
        };
        assert_eq!(run(&f, q(&["test::Idle"], &[], &[])).total, 0);
        assert_eq!(run(&f, q(&[], &["test::Idle"], &[])).total, 5);
        assert_eq!(run(&f, q(&[], &[], &["test::Idle"])).total, 0);
        assert_eq!(run(&f, q(&["test::Spare"], &[], &[])).total, 0);
        let response = run(
            &f,
            ReflectQuery {
                select: names(&["test::Idle"]),
                has: names(&["test::Idle"]),
                ..ReflectQuery::new()
            },
        );
        assert!(response.rows.iter().all(|r| r.components.is_empty()));
        assert!(response.rows.iter().all(|r| r.has[0].1 == false));
    }

    #[test]
    fn a_shell_name_in_added_or_changed_is_refused_even_if_nothing_holds_it() {
        let f = fixture();
        for name in ["test::Mood", "test::Spare"] {
            for (added, changed) in [(true, false), (false, true)] {
                let query = ReflectQuery {
                    added: if added { names(&[name]) } else { vec![] },
                    changed: if changed { names(&[name]) } else { vec![] },
                    ..ReflectQuery::new()
                };
                assert_eq!(
                    f.world.reflect_query(&f.registry, &query),
                    Err(QueryError::ShellHasNoTicks(name.to_string())),
                    "{name} added={added}"
                );
            }
        }
    }

    #[test]
    fn a_wrong_storage_tag_still_filters_by_what_the_world_holds() {
        // `Mood` lives in the Shell, but is registered as if it were Core.
        let mut registry = TypeRegistry::new();
        register_component::<Mood>(&mut registry).unwrap();
        let mut world = World::new();
        let e = world.spawn();
        world.insert(e, Mood(3));

        let ask = |query: ReflectQuery| world.reflect_query(&registry, &query);
        let found = ask(ReflectQuery {
            with: names(&["test::Mood"]),
            select: names(&["test::Mood"]),
            ..ReflectQuery::new()
        })
        .unwrap();
        assert_eq!(found.total, 1, "the filter follows the world, not the tag");
        assert!(
            found.rows[0].components.is_empty(),
            "the value read goes through the tag, finds nothing and is left out"
        );

        // And the tick rule follows the world too: the tag says Core, the
        // world says Shell, and Shell has no ticks.
        assert_eq!(
            ask(ReflectQuery {
                added: names(&["test::Mood"]),
                ..ReflectQuery::new()
            }),
            Err(QueryError::ShellHasNoTicks("test::Mood".to_string()))
        );
    }

    #[test]
    fn added_and_changed_work_by_name() {
        let mut world = World::new();
        let old = world.spawn();
        world.insert_static(old, Health { current: 1, max: 1 });
        let since = world.change_tick();
        world.increment_change_tick();
        let new = world.spawn();
        world.insert_static(new, Health { current: 2, max: 2 });
        world.increment_change_tick();
        world.get_static_mut::<Health>(old).unwrap().current = 7;
        let f = Fixture {
            world,
            registry: registry(),
            a: old,
            b: new,
            c: old,
            d: old,
            e: old,
        };
        let q = |added: bool| ReflectQuery {
            added: if added {
                names(&["test::Health"])
            } else {
                vec![]
            },
            changed: if added {
                vec![]
            } else {
                names(&["test::Health"])
            },
            since: since.get(),
            select: names(&["test::Health"]),
            ..ReflectQuery::new()
        };
        assert_eq!(sorted_entities(&run(&f, q(true))), vec![new]);
        assert_eq!(
            sorted_entities(&run(&f, q(false))),
            sorted(vec![old, new]),
            "old was mutated, new was inserted"
        );
        assert_eq!(
            row(&run(&f, q(false)), old).components[0].1,
            Value::map([("current", Value::Int(7)), ("max", Value::Int(1))])
        );
    }

    #[test]
    fn offset_and_limit_cut_the_rows_and_leave_the_total() {
        let f = fixture();
        let all = run(
            &f,
            ReflectQuery {
                select: names(&["test::Mood"]),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(all.total, 5);
        let cut = run(
            &f,
            ReflectQuery {
                select: names(&["test::Mood"]),
                offset: 1,
                limit: Some(2),
                ..ReflectQuery::new()
            },
        );
        assert_eq!(cut.total, 5);
        assert_eq!(cut.rows, all.rows[1..3].to_vec());
    }

    #[test]
    fn the_registered_name_labels_the_values_and_stays_the_same_across_calls() {
        let f = fixture();
        let query = ReflectQuery {
            with: names(&["test::Aura"]),
            select: names(&["test::Aura"]),
            ..ReflectQuery::new()
        };
        assert_eq!(run(&f, query.clone()), run(&f, query));
    }

    // ── request JSON ────────────────────────────────────────────────────

    #[test]
    fn a_request_reads_every_key() {
        let query = ReflectQuery::from_json(
            r#"{"with":["a"],"without":["b"],"any_of":["c","d"],"added":["e"],"changed":["f"],
                "since":12,"select":["g"],"has":["h"],"offset":3,"limit":4,
                "include_disabled":true,"include_toggled":["i","j"]}"#,
        )
        .unwrap();
        assert_eq!(
            query,
            ReflectQuery {
                with: names(&["a"]),
                without: names(&["b"]),
                any_of: names(&["c", "d"]),
                added: names(&["e"]),
                changed: names(&["f"]),
                since: 12,
                select: names(&["g"]),
                has: names(&["h"]),
                offset: 3,
                limit: Some(4),
                include_disabled: true,
                include_toggled: names(&["i", "j"]),
            }
        );
    }

    #[test]
    fn an_empty_object_is_the_query_that_matches_everything() {
        assert_eq!(ReflectQuery::from_json("{}").unwrap(), ReflectQuery::new());
        assert_eq!(
            ReflectQuery::from_json("  { }  ").unwrap(),
            ReflectQuery::new()
        );
    }

    #[test]
    fn a_null_limit_means_no_limit() {
        let query = ReflectQuery::from_json(r#"{"limit":null}"#).unwrap();
        assert_eq!(query.limit, None);
    }

    fn spec_message(text: &str) -> String {
        match ReflectQuery::from_json(text) {
            Err(QueryError::Spec(why)) => why,
            other => panic!("{text}: expected a Spec error, got {other:?}"),
        }
    }

    #[test]
    fn a_request_that_is_not_a_request_says_why() {
        assert!(spec_message(r#"{"wiht":["a"]}"#).contains("unknown key `wiht`"));
        assert!(
            spec_message(r#"{"wiht":["a"]}"#).contains("with, without"),
            "lists the keys"
        );
        assert!(spec_message("[]").contains("an object"));
        assert!(spec_message("7").contains("an object"));
        assert!(spec_message("").contains("empty"));
        assert!(spec_message("{").contains("end of input"));
        assert!(spec_message(r#"{"with":"a"}"#).contains("`with` must be a list"));
        assert!(spec_message(r#"{"with":[1]}"#).contains("only strings"));
        assert!(spec_message(r#"{"with":[null]}"#).contains("only strings"));
        assert!(spec_message(r#"{"limit":-1}"#).contains("non-negative"));
        assert!(spec_message(r#"{"offset":1.5}"#).contains("non-negative"));
        assert!(spec_message(r#"{"offset":"1"}"#).contains("non-negative"));
        assert!(spec_message(r#"{"since":4294967296}"#).contains("at most 4294967295"));
        assert!(spec_message(r#"{"with":[],"with":[]}"#).contains("duplicate key"));
    }

    #[test]
    fn since_accepts_its_largest_value() {
        let query = ReflectQuery::from_json(r#"{"since":4294967295}"#).unwrap();
        assert_eq!(query.since, u32::MAX);
    }

    // ── response JSON ───────────────────────────────────────────────────

    #[test]
    fn a_response_has_one_fixed_shape() {
        let mut world = World::new();
        let e = world.spawn();
        world.insert_static(e, Armor(7));
        world.set_type_registry(registry());
        let json = world
            .query_json(r#"{"with":["test::Armor"],"select":["test::Armor"],"has":["test::Mood"]}"#)
            .unwrap();
        assert_eq!(
            json,
            format!(
                r#"{{"total":1,"count":1,"rows":[{{"entity":{},"components":{{"test::Armor":7}},"has":{{"test::Mood":false}}}}]}}"#,
                e.as_ffi()
            )
        );
        // Nothing asked: the keys are still there, empty.
        let json = world.query_json("{}").unwrap();
        assert_eq!(
            json,
            format!(
                r#"{{"total":1,"count":1,"rows":[{{"entity":{},"components":{{}},"has":{{}}}}]}}"#,
                e.as_ffi()
            )
        );
        // No matches.
        assert_eq!(
            world.query_json(r#"{"with":["test::Idle"]}"#).unwrap(),
            r#"{"total":0,"count":0,"rows":[]}"#
        );
    }

    #[test]
    fn count_is_the_rows_returned_and_total_is_every_match() {
        let f = fixture();
        let mut world = f.world;
        world.set_type_registry(f.registry);
        let json = world.query_json(r#"{"offset":1,"limit":2}"#).unwrap();
        let value = Value::from_json(&json).unwrap();
        assert_eq!(value.get("total"), Some(&Value::Int(5)));
        assert_eq!(value.get("count"), Some(&Value::Int(2)));
        assert_eq!(value.get("rows").unwrap().as_list().unwrap().len(), 2);
    }

    #[test]
    fn an_entity_with_a_large_generation_is_written_in_full() {
        let row = QueryRow {
            entity: Entity::from_ffi(u64::MAX),
            components: vec![],
            has: vec![],
        };
        assert!(row
            .to_value()
            .to_json()
            .starts_with(r#"{"entity":18446744073709551615,"#));
    }

    // ── the registry as a resource ──────────────────────────────────────

    #[test]
    fn query_json_needs_a_registry() {
        let world = World::new();
        assert_eq!(world.query_json("{}"), Err(QueryError::NoRegistry));
        assert!(world.type_registry().is_none());
    }

    #[test]
    fn query_json_checks_the_text_before_looking_for_a_registry() {
        let world = World::new();
        assert!(matches!(world.query_json("nope"), Err(QueryError::Spec(_))));
        assert!(matches!(
            world.query_json(r#"{"x":1}"#),
            Err(QueryError::Spec(_))
        ));
    }

    #[test]
    fn query_json_reports_names_the_registry_does_not_have() {
        let mut world = World::new();
        world.set_type_registry(registry());
        assert_eq!(
            world.query_json(r#"{"with":["test::Nope"]}"#),
            Err(QueryError::UnknownComponent("test::Nope".into()))
        );
    }

    #[test]
    fn set_type_registry_replaces_and_returns_the_previous_one() {
        let mut world = World::new();
        assert!(world.set_type_registry(registry()).is_none());
        assert!(world.type_registry().unwrap().get("test::Health").is_some());
        let previous = world.set_type_registry(TypeRegistry::new());
        assert!(previous.unwrap().get("test::Health").is_some());
        assert!(world.type_registry().unwrap().get("test::Health").is_none());
        assert!(world.get_resource::<TypeRegistry>().is_some());
    }

    // ── agreement with the name-based presence API ──────────────────────

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    #[test]
    fn random_name_queries_agree_with_has_reflected() {
        const POOL: [&str; 6] = [
            "test::Health",
            "test::Armor",
            "test::Idle",
            "test::Mood",
            "test::Aura",
            "test::Spare",
        ];
        let registry = registry();
        for seed in 1..=3u64 {
            let mut rng = Lcg(seed);
            let mut world = World::new();
            for _ in 0..120 {
                let e = world.spawn();
                if rng.below(2) == 0 {
                    world.insert_static(e, Health { current: 1, max: 2 });
                }
                if rng.below(2) == 0 {
                    world.insert_static(e, Armor(1));
                }
                if rng.below(2) == 0 {
                    world.insert(e, Mood(1));
                }
                if rng.below(3) == 0 {
                    world.insert(e, Aura { power: 9 });
                }
                if rng.below(10) == 0 {
                    world.despawn(e);
                }
            }
            let live = sorted(world.entities().collect());
            for _ in 0..200 {
                let mut pick = |max: u32| -> Vec<String> {
                    (0..rng.below(max + 1))
                        .map(|_| POOL[rng.below(POOL.len() as u32) as usize].to_string())
                        .collect()
                };
                let query = ReflectQuery {
                    with: pick(2),
                    without: pick(2),
                    any_of: pick(3),
                    select: pick(2),
                    ..ReflectQuery::new()
                };
                let holds =
                    |e: Entity, name: &String| world.has_reflected(&registry, e, name).unwrap();
                let expected: Vec<Entity> = live
                    .iter()
                    .copied()
                    .filter(|&e| {
                        query.with.iter().all(|n| holds(e, n))
                            && !query.without.iter().any(|n| holds(e, n))
                            && (query.any_of.is_empty() || query.any_of.iter().any(|n| holds(e, n)))
                    })
                    .collect();
                let response = world.reflect_query(&registry, &query).unwrap();
                assert_eq!(response.total, expected.len(), "seed {seed}: {query:?}");
                assert_eq!(
                    sorted_entities(&response),
                    expected,
                    "seed {seed}: {query:?}"
                );
                for r in &response.rows {
                    for (name, value) in &r.components {
                        assert_eq!(
                            &world.reflect_component(&registry, r.entity, name).unwrap(),
                            value,
                            "seed {seed}"
                        );
                    }
                    let selected: Vec<&String> = {
                        let mut seen: Vec<&String> = Vec::new();
                        for n in &query.select {
                            if holds(r.entity, n) && !seen.contains(&n) {
                                seen.push(n);
                            }
                        }
                        seen
                    };
                    assert_eq!(r.components.len(), selected.len(), "seed {seed}");
                }
            }
        }
    }
}
