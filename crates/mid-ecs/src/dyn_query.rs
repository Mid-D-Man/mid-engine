// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs.md, section "dyn_query.rs: run-time queries (gap 1)"
// ============================================================================
//! A query whose terms are chosen at run time, over component *ids*.
//!
//! The typed queries (`Query<(&A, &B), With<C>>`) fix their terms when the code
//! is compiled. A tool, a console, a script or a C caller only learns which
//! components to ask about while the program runs. [`DynQuery`] is that
//! question as plain data: which components an entity must have, must not
//! have, may have one of, was added or changed since a tick, and which
//! presences to report. [`World::dyn_query`] answers it with the matching
//! entities.
//!
//! This layer knows nothing about names or values. It works on
//! [`ComponentId`]s, which only mean something to the world that issued them;
//! the `reflect` feature (`reflect_query.rs`) puts names on top and reads the
//! values.
//!
//! Terms can name either storage. An Archetype Core component narrows which
//! tables are visited (the cheap part); a Sparse Shell component is checked
//! per entity. The Sparse Shell keeps no change ticks, so [`DynQuery::added`]
//! and [`DynQuery::changed`] take Core components only.

use std::any::TypeId;
use std::fmt;

use crate::component::ComponentId;
use crate::tick::Tick;
use crate::world::{Entity, World};

/// Which storage a component type lives in. The two have separate id
/// numberings. A world keeps a type in exactly one of them for its whole life
/// (using both panics at the second use), so a type alone names its storage;
/// see [`World::dyn_term_for_type`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Storage {
    /// The Archetype Core: one table per set of component types
    /// (`World::insert_static`, bundles, `spawn_bundle`).
    Core,
    /// The Sparse Shell: one sparse set per type (`World::insert`).
    Shell,
}

/// One component a query names, already resolved to this world's ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DynTerm {
    /// An Archetype Core component.
    Core(ComponentId),
    /// A Sparse Shell component.
    Shell(ComponentId),
    /// A type this world never gave an id in the requested storage, so no
    /// entity can have it. It is a valid term with a fixed meaning rather than
    /// an error, because "nothing has a Frobnicator" is a true answer about a
    /// world no Frobnicator has been inserted into: see [`DynQuery`] for what
    /// it does in each list.
    Unseen,
}

/// What to ask. Every list is optional; an empty query matches every entity.
///
/// A matching entity satisfies all of these at once:
///
/// - has every [`Self::with`] component;
/// - has none of the [`Self::without`] components;
/// - has at least one of [`Self::any_of`], if that list is not empty;
/// - for each [`Self::added`] component, has it and it was inserted after
///   [`Self::since`]; for each [`Self::changed`], has it and it was inserted
///   or changed after `since`.
///
/// [`DynTerm::Unseen`] in each list: in `with`, `added` or `changed` nothing
/// can match, so the result is empty; in `without` it is ignored, since every
/// entity lacks it; in `any_of` that member can never be the one that matches
/// (and a list of only `Unseen` members matches nothing); in `has` the answer
/// is `false`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DynQuery {
    /// Must have all of these.
    pub with: Vec<DynTerm>,
    /// Must have none of these.
    pub without: Vec<DynTerm>,
    /// Must have at least one of these (no constraint when empty).
    pub any_of: Vec<DynTerm>,
    /// Must have each, and it must have been inserted after [`Self::since`].
    /// Archetype Core only; a Shell term is [`DynQueryError::ShellHasNoTicks`].
    pub added: Vec<DynTerm>,
    /// Must have each, and it must have been inserted or changed after
    /// [`Self::since`]. Archetype Core only, like [`Self::added`].
    pub changed: Vec<DynTerm>,
    /// The tick `added` and `changed` are measured from: a value counts only
    /// if it was stamped *after* this tick, so one stamped at exactly `since`
    /// does not. The default, [`Tick::ZERO`], is before every stamp (a world's
    /// tick starts at 1), so "since the world began". Measured against
    /// [`World::change_tick`] as it stands when the query runs.
    pub since: Tick,
    /// Components whose presence is reported for each matching entity
    /// ([`DynRow::has`], same order). They do not filter.
    pub has: Vec<DynTerm>,
    /// Lifts the default skip of disabled entities (`disabled.rs`): a query
    /// visits archetypes holding `Disabled` and `InheritedDisabled` like any
    /// other. Without it a query skips them, except for the marker a term of
    /// `with`, `without`, `any_of`, `added` or `changed` names itself.
    pub include_disabled: bool,
    /// Lifts the skip of switched-off components (`toggle.rs`) for each of
    /// these types: an entity whose `T` is off still counts as having it in
    /// `with`, `without`, `any_of`, `added`, `changed` and `has`. Without it
    /// an off component is absent to the query, like a removed one. A term
    /// that is not toggleable, or `Unseen`, is ignored.
    pub include_toggled: Vec<DynTerm>,
    /// How many matching entities to skip before the first one returned.
    pub offset: usize,
    /// How many matching entities to return at most; `None` is all of them.
    pub limit: Option<usize>,
}

impl DynQuery {
    /// A query that matches every entity.
    pub fn new() -> Self {
        Self::default()
    }
}

/// One matching entity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynRow {
    /// The entity.
    pub entity: Entity,
    /// For each term of [`DynQuery::has`], in order: whether the entity has it.
    pub has: Vec<bool>,
}

/// What [`World::dyn_query`] returns.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DynResult {
    /// How many entities matched in all, before [`DynQuery::offset`] and
    /// [`DynQuery::limit`] cut the list. Always what a query with no limit
    /// would have returned.
    pub total: usize,
    /// The matching entities after offset and limit: archetype by archetype
    /// (in archetype id order), and within an archetype by row. The order is
    /// stable while the world does not change structurally; an insert or
    /// remove moves an entity to another table and so to another place.
    pub rows: Vec<DynRow>,
}

/// Why [`World::dyn_query`] refused a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynQueryError {
    /// A Sparse Shell component was named in `added` or `changed`. The Shell
    /// stamps no ticks, so "added since" has no meaning for it. Reported
    /// before anything else, so a query is refused the same way whatever the
    /// world holds.
    ShellHasNoTicks(ComponentId),
}

impl fmt::Display for DynQueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShellHasNoTicks(id) => write!(
                f,
                "Sparse Shell component {} cannot be used in added/changed: the Shell keeps no change ticks",
                id.as_u32()
            ),
        }
    }
}

impl std::error::Error for DynQueryError {}

/// A query's terms sorted by storage, with `Unseen` already applied. Built
/// once per query; `None` from [`Plan::resolve`] means "nothing can match".
struct Plan {
    core_with: Vec<ComponentId>,
    core_without: Vec<ComponentId>,
    shell_with: Vec<ComponentId>,
    shell_without: Vec<ComponentId>,
    /// Whether `any_of` constrains anything (it had a member that is not
    /// `Unseen`; a non-empty list of only `Unseen` never gets this far).
    any_required: bool,
    any_core: Vec<ComponentId>,
    any_shell: Vec<ComponentId>,
    /// `(component, added_only)`: `true` is `added`, `false` is `changed`.
    ticks: Vec<(ComponentId, bool)>,
}

impl Plan {
    fn resolve(query: &DynQuery) -> Result<Option<Self>, DynQueryError> {
        // Refused before any "nothing matches" shortcut, so the answer does
        // not depend on what the world happens to hold.
        for term in query.added.iter().chain(&query.changed) {
            if let DynTerm::Shell(id) = *term {
                return Err(DynQueryError::ShellHasNoTicks(id));
            }
        }

        let mut plan = Plan {
            core_with: Vec::new(),
            core_without: Vec::new(),
            shell_with: Vec::new(),
            shell_without: Vec::new(),
            any_required: false,
            any_core: Vec::new(),
            any_shell: Vec::new(),
            ticks: Vec::new(),
        };

        for term in &query.with {
            match *term {
                DynTerm::Core(id) => plan.core_with.push(id),
                DynTerm::Shell(id) => plan.shell_with.push(id),
                DynTerm::Unseen => return Ok(None),
            }
        }
        for term in &query.without {
            match *term {
                DynTerm::Core(id) => plan.core_without.push(id),
                DynTerm::Shell(id) => plan.shell_without.push(id),
                DynTerm::Unseen => {}
            }
        }
        for term in &query.any_of {
            match *term {
                DynTerm::Core(id) => plan.any_core.push(id),
                DynTerm::Shell(id) => plan.any_shell.push(id),
                DynTerm::Unseen => {}
            }
        }
        if !query.any_of.is_empty() {
            if plan.any_core.is_empty() && plan.any_shell.is_empty() {
                return Ok(None);
            }
            plan.any_required = true;
        }
        for (terms, added_only) in [(&query.added, true), (&query.changed, false)] {
            for term in terms {
                match *term {
                    // Having the component is part of being added or changed,
                    // so it also narrows the tables visited.
                    DynTerm::Core(id) => {
                        plan.core_with.push(id);
                        plan.ticks.push((id, added_only));
                    }
                    DynTerm::Shell(_) => unreachable!("refused above"),
                    DynTerm::Unseen => return Ok(None),
                }
            }
        }
        Ok(Some(plan))
    }
}

/// The rows of one archetype that are still candidates.
enum Rows {
    /// Every row, `0..n`.
    All(usize),
    /// These rows, ascending.
    List(Vec<u32>),
}

impl Rows {
    fn len(&self) -> usize {
        match self {
            Self::All(n) => *n,
            Self::List(rows) => rows.len(),
        }
    }

    /// The table row of the `k`th candidate.
    fn at(&self, k: usize) -> usize {
        match self {
            Self::All(_) => k,
            Self::List(rows) => rows[k] as usize,
        }
    }

    /// Keeps the candidates that are also in `found` (ascending).
    fn intersect(self, found: Vec<u32>) -> Self {
        match self {
            Self::All(_) => Self::List(found),
            Self::List(rows) => {
                let mut kept = Vec::with_capacity(rows.len().min(found.len()));
                let (mut a, mut b) = (0, 0);
                while a < rows.len() && b < found.len() {
                    match rows[a].cmp(&found[b]) {
                        std::cmp::Ordering::Less => a += 1,
                        std::cmp::Ordering::Greater => b += 1,
                        std::cmp::Ordering::Equal => {
                            kept.push(rows[a]);
                            a += 1;
                            b += 1;
                        }
                    }
                }
                Self::List(kept)
            }
        }
    }

    /// Keeps the candidates `keep` accepts, given their table row.
    fn retain(self, mut keep: impl FnMut(usize) -> bool) -> Self {
        let mut kept = Vec::new();
        for k in 0..self.len() {
            let row = self.at(k);
            if keep(row) {
                kept.push(row as u32);
            }
        }
        Self::List(kept)
    }
}

impl World {
    /// The term for a component type that is only known by its `TypeId` (the
    /// name-based layer holds one), in the given storage. [`DynTerm::Unseen`]
    /// if this world never gave the type an id there.
    ///
    /// Looking a type up never gives it an id.
    pub fn dyn_term(&self, type_id: TypeId, storage: Storage) -> DynTerm {
        let found = match storage {
            Storage::Core => self.archetypes.existing_id_of_type(type_id),
            Storage::Shell => self.components.existing_id_of_type(type_id),
        };
        match (found, storage) {
            (Some(id), Storage::Core) => DynTerm::Core(id),
            (Some(id), Storage::Shell) => DynTerm::Shell(id),
            (None, _) => DynTerm::Unseen,
        }
    }

    /// The term for a component type, in whichever storage this world holds
    /// it. [`DynTerm::Unseen`] if it holds it in neither.
    ///
    /// A world keeps a type in one storage only, so this has one answer.
    /// Prefer it to [`Self::dyn_term`] when the caller has no reason to
    /// distrust its idea of the storage: a wrong idea makes `dyn_term` answer
    /// `Unseen`, and so "nothing has it", where this one finds the type.
    pub fn dyn_term_for_type(&self, type_id: TypeId) -> DynTerm {
        match self.dyn_term(type_id, Storage::Core) {
            DynTerm::Unseen => self.dyn_term(type_id, Storage::Shell),
            core => core,
        }
    }

    /// [`Self::dyn_term`] for a type known at compile time.
    pub fn dyn_term_of<T: 'static>(&self, storage: Storage) -> DynTerm {
        self.dyn_term(TypeId::of::<T>(), storage)
    }

    /// The default-skip bits `query` lifts (`disabled.rs`): all of them with
    /// [`DynQuery::include_disabled`], else the marker a filtering term names.
    fn dyn_lifted(&self, query: &DynQuery) -> u8 {
        use crate::disabled::{HIDE_ALL, HIDE_INHERITED, HIDE_OWN};
        if query.include_disabled {
            return HIDE_ALL;
        }
        let [own, inherited] = self.archetypes.hide_ids();
        let mut lifted = 0;
        for term in query
            .with
            .iter()
            .chain(&query.without)
            .chain(&query.any_of)
            .chain(&query.added)
            .chain(&query.changed)
        {
            if let DynTerm::Core(id) = *term {
                if Some(id) == own {
                    lifted |= HIDE_OWN;
                } else if Some(id) == inherited {
                    lifted |= HIDE_INHERITED;
                }
            }
        }
        lifted
    }

    /// The entities that satisfy `query`, with the presences it asked for. See
    /// [`DynQuery`] for what matches and [`DynResult`] for the order.
    ///
    /// Cost: one pass over the archetypes (a signature check each), then over
    /// the rows of the archetypes that pass. A query that names only Archetype
    /// Core components, and no `added`/`changed`, touches no row except the ones
    /// returned. Any Sparse Shell term in `with`/`without`/`any_of` makes every
    /// entity of the passing tables a candidate that is checked one by one,
    /// because the Shell cannot list its holders without a type.
    ///
    /// `&self`: nothing is stamped, nothing is moved.
    pub fn dyn_query(&self, query: &DynQuery) -> Result<DynResult, DynQueryError> {
        let Some(plan) = Plan::resolve(query)? else {
            return Ok(DynResult::default());
        };

        let first = query.offset;
        let end = query.limit.map_or(usize::MAX, |l| first.saturating_add(l));
        let mut out = DynResult::default();
        let lifted = self.dyn_lifted(query);

        // Switched-off components (`toggle.rs`). While nothing was ever
        // switched off this is all `false`/empty and the walk below is the
        // one it was before toggles existed.
        let live_off = self.archetypes.any_off() || self.components.any_off();
        let lifted_core: Vec<ComponentId> = query
            .include_toggled
            .iter()
            .filter_map(|term| match *term {
                DynTerm::Core(id) => Some(id),
                _ => None,
            })
            .collect();
        let lifted_shell: Vec<ComponentId> = query
            .include_toggled
            .iter()
            .filter_map(|term| match *term {
                DynTerm::Shell(id) => Some(id),
                _ => None,
            })
            .collect();
        // A toggleable `without` term cannot prune a table: its off rows
        // lack the component. The rest prune as before.
        let (without_pruned, without_soft): (Vec<ComponentId>, Vec<ComponentId>) = if live_off {
            plan.core_without
                .iter()
                .partition(|&&id| !self.archetypes.is_toggleable(id) || lifted_core.contains(&id))
        } else {
            (plan.core_without.clone(), Vec::new())
        };

        for archetype in self.archetypes_matching_static(&plan.core_with, &without_pruned, &[]) {
            if !self.archetypes.visible_to(archetype, lifted) {
                continue;
            }
            let Some(entities) = self.archetypes.entities_in(archetype) else {
                continue;
            };
            if entities.is_empty() {
                continue;
            }
            let signature = self.archetypes.components_in(archetype).unwrap_or(&[]);

            // `any_of`: a Core member in the signature settles it for every
            // row of the table; otherwise only a Shell member can, per entity.
            let any_core_hit = plan.any_core.iter().any(|id| signature.contains(id));
            if plan.any_required && !any_core_hit && plan.any_shell.is_empty() {
                continue;
            }
            // With switched-off components a Core member in the signature
            // settles nothing: its row may be the one that is off.
            let any_per_row = plan.any_required && (live_off || !any_core_hit);

            // Whether `id` counts as held in `row` of this table: in its
            // signature and not switched off (unless the query lifts that).
            let core_on = |id: ComponentId, row: usize| {
                signature.contains(&id)
                    && (!live_off
                        || lifted_core.contains(&id)
                        || !self
                            .archetypes
                            .off_bits_of(archetype, id)
                            .is_some_and(|bits| bits.is_off(row)))
            };
            let shell_on = |id: ComponentId, entity: Entity| {
                self.components.contains_id(id, entity)
                    && (!live_off
                        || lifted_shell.contains(&id)
                        || !self.components.is_off_id(id, entity))
            };

            let mut rows = Rows::All(entities.len());
            for &(id, added_only) in &plan.ticks {
                rows = rows.intersect(self.dyn_change_rows(archetype, id, query.since, added_only));
                if rows.len() == 0 {
                    break;
                }
            }
            if rows.len() == 0 {
                continue;
            }

            if !plan.shell_with.is_empty()
                || !plan.shell_without.is_empty()
                || any_per_row
                || live_off
            {
                rows = rows.retain(|row| {
                    let entity = entities[row];
                    (!live_off || plan.core_with.iter().all(|&id| core_on(id, row)))
                        && plan.shell_with.iter().all(|&id| shell_on(id, entity))
                        && !without_soft.iter().any(|&id| core_on(id, row))
                        && !plan.shell_without.iter().any(|&id| shell_on(id, entity))
                        && (!any_per_row
                            || plan.any_core.iter().any(|&id| core_on(id, row))
                            || plan.any_shell.iter().any(|&id| shell_on(id, entity)))
                });
            }

            // This table's matches are the global matches `base..base + n`;
            // only those inside `first..end` are built.
            let n = rows.len();
            let base = out.total;
            out.total += n;
            let lo = first.saturating_sub(base).min(n);
            let hi = end.saturating_sub(base).min(n);
            for k in lo..hi {
                let entity = entities[rows.at(k)];
                out.rows.push(DynRow {
                    entity,
                    has: query
                        .has
                        .iter()
                        .map(|term| match *term {
                            DynTerm::Core(id) => core_on(id, rows.at(k)),
                            DynTerm::Shell(id) => shell_on(id, entity),
                            DynTerm::Unseen => false,
                        })
                        .collect(),
                });
            }
        }
        Ok(out)
    }

    /// The rows of `archetype`'s table where `component` was inserted
    /// (`added_only`) or inserted or changed after `since`, ascending.
    ///
    /// The same test as `static_component_added_rows` /
    /// `static_component_changed_rows`, without their FFI registration gate
    /// (see `Archetypes::ticks_in`).
    fn dyn_change_rows(
        &self,
        archetype: crate::archetype::ArchetypeId,
        component: ComponentId,
        since: Tick,
        added_only: bool,
    ) -> Vec<u32> {
        let this_run = self.change_tick();
        if self
            .archetypes
            .column_dirty(archetype, component, since, this_run, added_only)
            == Some(false)
        {
            return Vec::new();
        }
        self.archetypes
            .ticks_in(archetype, component)
            .map(|ticks| {
                ticks
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        if added_only {
                            t.is_added(since, this_run)
                        } else {
                            t.is_changed(since, this_run)
                        }
                    })
                    .map(|(row, _)| row as u32)
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Archetype Core types.
    #[derive(Debug, PartialEq)]
    struct Pos(f32);
    #[derive(Debug, PartialEq)]
    struct Vel(f32);
    #[derive(Debug, PartialEq)]
    struct Tag;
    // Sparse Shell types.
    #[derive(Debug, PartialEq)]
    struct Mood(u8);
    #[derive(Debug, PartialEq)]
    struct Aura(u8);
    /// Never inserted anywhere: always `Unseen`.
    struct Never;

    // None of these types is registered for FFI. The tick tests depend on it:
    // `static_component_added_rows` answers `None` for an unregistered type,
    // and this layer must not.

    fn core<T: 'static>(world: &World) -> DynTerm {
        world.dyn_term_of::<T>(Storage::Core)
    }

    fn shell<T: 'static>(world: &World) -> DynTerm {
        world.dyn_term_of::<T>(Storage::Shell)
    }

    fn run(world: &World, query: DynQuery) -> DynResult {
        world.dyn_query(&query).expect("query accepted")
    }

    fn entities(result: &DynResult) -> Vec<Entity> {
        result.rows.iter().map(|row| row.entity).collect()
    }

    fn sorted(mut list: Vec<Entity>) -> Vec<Entity> {
        list.sort_by_key(|e| e.as_ffi());
        list
    }

    /// The entities a query returns, sorted, with `total` checked against
    /// their number (no limit is set, so they must agree).
    fn found(world: &World, query: DynQuery) -> Vec<Entity> {
        let result = run(world, query);
        assert_eq!(result.total, result.rows.len(), "no limit: total == rows");
        sorted(entities(&result))
    }

    struct Fixture {
        world: World,
        none: Entity,
        p: Entity,
        pv: Entity,
        v: Entity,
        ptm: Entity,
        m: Entity,
        pam: Entity,
    }

    /// Seven entities across five tables and both storages:
    ///
    /// | name  | Core          | Shell      |
    /// |-------|---------------|------------|
    /// | none  |               |            |
    /// | p     | Pos           |            |
    /// | pv    | Pos, Vel      |            |
    /// | v     | Vel           |            |
    /// | ptm   | Pos, Tag      | Mood       |
    /// | m     |               | Mood       |
    /// | pam   | Pos           | Aura, Mood |
    ///
    /// `p` and `pam` share a table (`[Pos]`) and differ only in the Shell.
    fn fixture() -> Fixture {
        let mut world = World::new();
        let none = world.spawn();
        let p = world.spawn();
        world.insert_static(p, Pos(1.0));
        let pv = world.spawn();
        world.insert_static(pv, Pos(2.0));
        world.insert_static(pv, Vel(2.0));
        let v = world.spawn();
        world.insert_static(v, Vel(3.0));
        let ptm = world.spawn();
        world.insert_static(ptm, Pos(4.0));
        world.insert_static(ptm, Tag);
        world.insert(ptm, Mood(4));
        let m = world.spawn();
        world.insert(m, Mood(5));
        let pam = world.spawn();
        world.insert_static(pam, Pos(6.0));
        world.insert(pam, Aura(6));
        world.insert(pam, Mood(6));
        Fixture {
            world,
            none,
            p,
            pv,
            v,
            ptm,
            m,
            pam,
        }
    }

    #[test]
    fn an_empty_query_matches_every_entity() {
        let f = fixture();
        let all = sorted(f.world.entities().collect());
        assert_eq!(all.len(), 7);
        assert_eq!(found(&f.world, DynQuery::new()), all);
    }

    #[test]
    fn with_needs_every_listed_core_component() {
        let f = fixture();
        let w = &f.world;
        let pos = core::<Pos>(w);
        let vel = core::<Vel>(w);
        let q = |with: Vec<DynTerm>| DynQuery {
            with,
            ..DynQuery::new()
        };
        assert_eq!(
            found(w, q(vec![pos])),
            sorted(vec![f.p, f.pv, f.ptm, f.pam])
        );
        assert_eq!(found(w, q(vec![pos, vel])), vec![f.pv]);
        // Listing a term twice changes nothing.
        assert_eq!(found(w, q(vec![pos, vel, pos])), vec![f.pv]);
    }

    #[test]
    fn without_excludes_entities_that_have_any_listed_core_component() {
        let f = fixture();
        let w = &f.world;
        let (pos, vel) = (core::<Pos>(w), core::<Vel>(w));
        let q = DynQuery {
            without: vec![pos],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.none, f.v, f.m]));
        let q = DynQuery {
            without: vec![pos, vel],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.none, f.m]));
        let q = DynQuery {
            with: vec![pos],
            without: vec![vel],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.p, f.ptm, f.pam]));
    }

    #[test]
    fn any_of_needs_at_least_one_core_member() {
        let f = fixture();
        let w = &f.world;
        let (pos, vel, tag) = (core::<Pos>(w), core::<Vel>(w), core::<Tag>(w));
        let q = DynQuery {
            any_of: vec![vel, tag],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.pv, f.v, f.ptm]));
        let q = DynQuery {
            with: vec![pos],
            any_of: vec![vel, tag],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.pv, f.ptm]));
    }

    #[test]
    fn shell_terms_are_checked_per_entity_inside_a_shared_table() {
        let f = fixture();
        let w = &f.world;
        let (mood, aura) = (shell::<Mood>(w), shell::<Aura>(w));
        let q = |with: Vec<DynTerm>, without: Vec<DynTerm>| DynQuery {
            with,
            without,
            ..DynQuery::new()
        };
        assert_eq!(
            found(w, q(vec![mood], vec![])),
            sorted(vec![f.ptm, f.m, f.pam])
        );
        assert_eq!(
            found(w, q(vec![], vec![mood])),
            sorted(vec![f.none, f.p, f.pv, f.v])
        );
        assert_eq!(found(w, q(vec![mood, aura], vec![])), vec![f.pam]);
        assert_eq!(
            found(w, q(vec![mood], vec![aura])),
            sorted(vec![f.ptm, f.m])
        );
        // `p` and `pam` are both in `[Pos]`; only the Shell tells them apart.
        let pos = core::<Pos>(w);
        assert_eq!(
            found(w, q(vec![pos], vec![aura])),
            sorted(vec![f.p, f.pv, f.ptm])
        );
    }

    #[test]
    fn any_of_over_shell_members() {
        let f = fixture();
        let w = &f.world;
        let (mood, aura) = (shell::<Mood>(w), shell::<Aura>(w));
        let q = DynQuery {
            any_of: vec![aura],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), vec![f.pam]);
        let q = DynQuery {
            any_of: vec![aura, mood],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.ptm, f.m, f.pam]));
    }

    #[test]
    fn any_of_can_mix_core_and_shell_members() {
        let f = fixture();
        let w = &f.world;
        let (vel, aura) = (core::<Vel>(w), shell::<Aura>(w));
        // `pv` and `v` match through the Core member (the table settles it for
        // every row); `pam` through the Shell member, one row of `[Pos]`
        // while `p`, its table-mate, does not.
        let q = DynQuery {
            any_of: vec![vel, aura],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.pv, f.v, f.pam]));
    }

    #[test]
    fn core_and_shell_terms_combine() {
        let f = fixture();
        let w = &f.world;
        let (pos, tag) = (core::<Pos>(w), core::<Tag>(w));
        let (mood, aura) = (shell::<Mood>(w), shell::<Aura>(w));
        let q = DynQuery {
            with: vec![pos, mood],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), sorted(vec![f.ptm, f.pam]));
        let q = DynQuery {
            with: vec![pos, mood],
            without: vec![tag],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), vec![f.pam]);
        let q = DynQuery {
            with: vec![mood],
            without: vec![pos],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), vec![f.m]);
        let q = DynQuery {
            with: vec![pos],
            without: vec![mood],
            any_of: vec![aura, core::<Vel>(w)],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q), vec![f.pv]);
    }

    #[test]
    fn has_reports_presence_for_each_match_without_filtering() {
        let f = fixture();
        let w = &f.world;
        let q = DynQuery {
            with: vec![core::<Pos>(w)],
            has: vec![
                core::<Vel>(w),
                shell::<Mood>(w),
                shell::<Aura>(w),
                core::<Never>(w),
            ],
            ..DynQuery::new()
        };
        let result = run(w, q);
        assert_eq!(result.total, 4, "has does not filter");
        let has_of = |e: Entity| {
            result
                .rows
                .iter()
                .find(|row| row.entity == e)
                .unwrap_or_else(|| panic!("{e:?} is in the result"))
                .has
                .clone()
        };
        assert_eq!(has_of(f.p), [false, false, false, false]);
        assert_eq!(has_of(f.pv), [true, false, false, false]);
        assert_eq!(has_of(f.ptm), [false, true, false, false]);
        assert_eq!(has_of(f.pam), [false, true, true, false]);
    }

    #[test]
    fn an_unseen_term_means_what_the_docs_say_in_each_list() {
        let f = fixture();
        let w = &f.world;
        let never = core::<Never>(w);
        assert_eq!(never, DynTerm::Unseen);
        let vel = core::<Vel>(w);
        let all = sorted(w.entities().collect());

        let with = DynQuery {
            with: vec![never],
            ..DynQuery::new()
        };
        assert_eq!(run(w, with).total, 0, "with Unseen: nothing");

        let without = DynQuery {
            without: vec![never],
            ..DynQuery::new()
        };
        assert_eq!(found(w, without), all, "without Unseen: ignored");

        let only_unseen = DynQuery {
            any_of: vec![never, never],
            ..DynQuery::new()
        };
        assert_eq!(
            run(w, only_unseen).total,
            0,
            "any_of of only Unseen: nothing"
        );

        let some_unseen = DynQuery {
            any_of: vec![never, vel],
            ..DynQuery::new()
        };
        assert_eq!(
            found(w, some_unseen),
            sorted(vec![f.pv, f.v]),
            "any_of: the seen member still counts"
        );

        let added = DynQuery {
            added: vec![never],
            ..DynQuery::new()
        };
        assert_eq!(run(w, added).total, 0);
        let changed = DynQuery {
            changed: vec![never],
            ..DynQuery::new()
        };
        assert_eq!(run(w, changed).total, 0);
    }

    #[test]
    fn a_type_is_unseen_in_the_storage_it_was_never_put_in() {
        let f = fixture();
        let w = &f.world;
        assert_eq!(core::<Mood>(w), DynTerm::Unseen, "Mood is Shell only");
        assert_eq!(shell::<Pos>(w), DynTerm::Unseen, "Pos is Core only");
        assert!(matches!(core::<Pos>(w), DynTerm::Core(_)));
        assert!(matches!(shell::<Mood>(w), DynTerm::Shell(_)));
    }

    #[test]
    fn a_type_alone_resolves_to_the_storage_the_world_gave_it() {
        let f = fixture();
        let w = &f.world;
        assert_eq!(
            w.dyn_term_for_type(TypeId::of::<Pos>()),
            core::<Pos>(w),
            "Core type"
        );
        assert_eq!(
            w.dyn_term_for_type(TypeId::of::<Mood>()),
            shell::<Mood>(w),
            "Shell type"
        );
        assert_eq!(w.dyn_term_for_type(TypeId::of::<Never>()), DynTerm::Unseen);
        // A wrong idea of the storage reads as "nothing has it"; the
        // type-only lookup is not fooled.
        assert_eq!(
            w.dyn_term(TypeId::of::<Mood>(), Storage::Core),
            DynTerm::Unseen
        );
        assert_ne!(w.dyn_term_for_type(TypeId::of::<Mood>()), DynTerm::Unseen);
    }

    #[test]
    fn looking_a_term_up_does_not_give_the_type_an_id() {
        let mut world = World::new();
        let e = world.spawn();
        let before = world.stats();
        assert_eq!(core::<Vel>(&world), DynTerm::Unseen);
        assert_eq!(shell::<Mood>(&world), DynTerm::Unseen);
        assert_eq!(world.stats(), before);
        // Once the type is used, the same lookup finds it.
        world.insert_static(e, Vel(1.0));
        assert!(matches!(core::<Vel>(&world), DynTerm::Core(_)));
    }

    #[test]
    fn a_shell_term_in_added_or_changed_is_refused() {
        let f = fixture();
        let w = &f.world;
        let mood = shell::<Mood>(w);
        let DynTerm::Shell(id) = mood else {
            panic!("Mood is a Shell term")
        };
        let added = DynQuery {
            added: vec![mood],
            ..DynQuery::new()
        };
        assert_eq!(w.dyn_query(&added), Err(DynQueryError::ShellHasNoTicks(id)));
        let changed = DynQuery {
            changed: vec![core::<Pos>(w), mood],
            ..DynQuery::new()
        };
        assert_eq!(
            w.dyn_query(&changed),
            Err(DynQueryError::ShellHasNoTicks(id))
        );
        // Refused even where an Unseen `with` would have made it empty anyway:
        // the answer does not depend on what the world holds.
        let both = DynQuery {
            with: vec![core::<Never>(w)],
            added: vec![mood],
            ..DynQuery::new()
        };
        assert_eq!(w.dyn_query(&both), Err(DynQueryError::ShellHasNoTicks(id)));
    }

    #[test]
    fn the_error_names_the_component_id() {
        let text = DynQueryError::ShellHasNoTicks(ComponentId(7)).to_string();
        assert!(text.contains('7') && text.contains("Shell"), "{text}");
    }

    #[test]
    fn added_and_changed_follow_the_world_ticks_for_unregistered_types() {
        let mut world = World::new();
        let a = world.spawn();
        world.insert_static(a, Pos(1.0)); // stamped at the starting tick (1)
        let start = world.change_tick();
        world.increment_change_tick(); // 2
        let b = world.spawn();
        world.insert_static(b, Pos(2.0)); // stamped 2
        let pos = core::<Pos>(&world);
        let q = |added: bool, since: Tick| DynQuery {
            added: if added { vec![pos] } else { vec![] },
            changed: if added { vec![] } else { vec![pos] },
            since,
            ..DynQuery::new()
        };

        assert_eq!(found(&world, q(true, Tick::ZERO)), sorted(vec![a, b]));
        assert_eq!(found(&world, q(true, start)), vec![b], "strictly after");
        assert_eq!(found(&world, q(true, world.change_tick())), vec![]);

        world.increment_change_tick(); // 3
        world.get_static_mut::<Pos>(a).unwrap().0 = 9.0; // `a` changed at 3
        assert_eq!(found(&world, q(false, Tick::new(2))), vec![a]);
        assert_eq!(found(&world, q(false, start)), sorted(vec![a, b]));
        assert_eq!(
            found(&world, q(true, Tick::new(2))),
            vec![],
            "nobody added after 2"
        );
        assert_eq!(
            found(&world, q(true, start)),
            vec![b],
            "a change is not an add"
        );
    }

    #[test]
    fn added_implies_having_the_component() {
        let f = fixture();
        let w = &f.world;
        let pos = core::<Pos>(w);
        let added = DynQuery {
            added: vec![pos],
            ..DynQuery::new()
        };
        let with = DynQuery {
            with: vec![pos],
            ..DynQuery::new()
        };
        // Everything was inserted after the tick before the world began.
        assert_eq!(found(w, added), found(w, with));
    }

    #[test]
    fn added_and_changed_terms_must_all_hold_for_the_same_entity() {
        let mut world = World::new();
        let a = world.spawn();
        world.insert_static(a, Pos(1.0));
        world.insert_static(a, Vel(1.0)); // tick 1
        world.increment_change_tick(); // 2
        let b = world.spawn();
        world.insert_static(b, Pos(2.0));
        world.insert_static(b, Vel(2.0)); // tick 2
        world.increment_change_tick(); // 3
        world.get_static_mut::<Vel>(a).unwrap().0 = 5.0; // a.Vel changed at 3
        let c = world.spawn();
        world.insert_static(c, Pos(3.0));
        world.insert_static(c, Vel(3.0)); // tick 3

        let (pos, vel) = (core::<Pos>(&world), core::<Vel>(&world));
        let q = |since: u32| DynQuery {
            added: vec![pos],
            changed: vec![vel],
            since: Tick::new(since),
            ..DynQuery::new()
        };
        // Pos added after 1: b, c. Vel changed after 1: a, b, c.
        assert_eq!(found(&world, q(1)), sorted(vec![b, c]));
        // Pos added after 2: c. Vel changed after 2: a, c.
        assert_eq!(found(&world, q(2)), vec![c]);
        // Nothing was stamped after 3.
        assert_eq!(found(&world, q(3)), vec![]);
        // And they combine with the plain terms.
        let with_shell = DynQuery {
            without: vec![core::<Never>(&world)],
            ..q(1)
        };
        assert_eq!(found(&world, with_shell), sorted(vec![b, c]));
    }

    #[test]
    fn added_combines_with_shell_terms() {
        let mut world = World::new();
        let a = world.spawn();
        world.insert_static(a, Pos(1.0));
        world.insert(a, Mood(1));
        world.increment_change_tick();
        let b = world.spawn();
        world.insert_static(b, Pos(2.0));
        world.insert(b, Mood(2));
        let c = world.spawn();
        world.insert_static(c, Pos(3.0));
        let q = DynQuery {
            added: vec![core::<Pos>(&world)],
            with: vec![shell::<Mood>(&world)],
            since: Tick::new(1),
            ..DynQuery::new()
        };
        assert_eq!(found(&world, q), vec![b], "added after 1, and has Mood");
    }

    #[test]
    fn results_come_archetype_by_archetype_then_by_row() {
        let mut world = World::new();
        let a = world.spawn();
        world.insert_static(a, Pos(1.0));
        let b = world.spawn();
        world.insert_static(b, Pos(2.0));
        let c = world.spawn();
        world.insert_static(c, Pos(3.0));
        world.insert_static(c, Vel(3.0)); // moves to its own table
        let d = world.spawn();
        world.insert_static(d, Pos(4.0));
        let q = DynQuery {
            with: vec![core::<Pos>(&world)],
            ..DynQuery::new()
        };
        assert_eq!(entities(&run(&world, q)), vec![a, b, d, c]);
    }

    #[test]
    fn offset_and_limit_cut_the_list_and_leave_the_total() {
        let mut world = World::new();
        let mut spawned = Vec::new();
        for i in 0..7 {
            let e = world.spawn();
            world.insert_static(e, Pos(i as f32));
            if i % 3 == 0 {
                world.insert_static(e, Vel(i as f32)); // spreads over two tables
            }
            spawned.push(e);
        }
        let pos = core::<Pos>(&world);
        let base = DynQuery {
            with: vec![pos],
            ..DynQuery::new()
        };
        let full = run(&world, base.clone());
        assert_eq!(full.total, 7);
        assert_eq!(full.rows.len(), 7);

        let cut = |offset: usize, limit: Option<usize>| {
            run(
                &world,
                DynQuery {
                    offset,
                    limit,
                    ..base.clone()
                },
            )
        };
        for offset in 0..9 {
            for limit in [None, Some(0), Some(1), Some(3), Some(7), Some(usize::MAX)] {
                let got = cut(offset, limit);
                let start = offset.min(7);
                let stop = limit.map_or(7, |l| start.saturating_add(l).min(7));
                assert_eq!(got.total, 7, "offset {offset} limit {limit:?}");
                assert_eq!(
                    got.rows,
                    full.rows[start..stop].to_vec(),
                    "offset {offset} limit {limit:?}"
                );
            }
        }
        // An offset so large that offset + limit would overflow.
        let got = cut(usize::MAX, Some(usize::MAX));
        assert_eq!((got.total, got.rows.len()), (7, 0));
    }

    #[test]
    fn despawned_and_migrated_entities_are_listed_once_where_they_are_now() {
        let mut f = fixture();
        f.world.despawn(f.p);
        f.world.remove_static::<Vel>(f.pv);
        f.world.remove::<Mood>(f.m);
        let w = &f.world;
        let (pos, vel, mood) = (core::<Pos>(w), core::<Vel>(w), shell::<Mood>(w));
        let q = |with: DynTerm| DynQuery {
            with: vec![with],
            ..DynQuery::new()
        };
        assert_eq!(found(w, q(pos)), sorted(vec![f.pv, f.ptm, f.pam]));
        assert_eq!(found(w, q(vel)), vec![f.v]);
        assert_eq!(found(w, q(mood)), sorted(vec![f.ptm, f.pam]));
        assert_eq!(found(w, DynQuery::new()).len(), 6);
    }

    /// A small deterministic generator, so a failure replays.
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

    // Component kinds for the random test: 0 Pos, 1 Vel, 2 Tag (Core),
    // 3 Mood, 4 Aura (Shell), 5 Never (Core, never inserted).
    fn kind_term(world: &World, kind: u32) -> DynTerm {
        match kind {
            0 => core::<Pos>(world),
            1 => core::<Vel>(world),
            2 => core::<Tag>(world),
            3 => shell::<Mood>(world),
            4 => shell::<Aura>(world),
            _ => core::<Never>(world),
        }
    }

    fn kind_present(world: &World, entity: Entity, kind: u32) -> bool {
        match kind {
            0 => world.has_static::<Pos>(entity),
            1 => world.has_static::<Vel>(entity),
            2 => world.has_static::<Tag>(entity),
            3 => world.has::<Mood>(entity),
            4 => world.has::<Aura>(entity),
            _ => false,
        }
    }

    #[test]
    fn random_queries_agree_with_asking_each_entity_directly() {
        for seed in 1..=4u64 {
            let mut rng = Lcg(seed);
            let mut world = World::new();
            let mut all = Vec::new();
            for _ in 0..150 {
                let e = world.spawn();
                if rng.below(2) == 0 {
                    world.insert_static(e, Pos(0.0));
                }
                if rng.below(2) == 0 {
                    world.insert_static(e, Vel(0.0));
                }
                if rng.below(3) == 0 {
                    world.insert_static(e, Tag);
                }
                if rng.below(2) == 0 {
                    world.insert(e, Mood(0));
                }
                if rng.below(3) == 0 {
                    world.insert(e, Aura(0));
                }
                all.push(e);
            }
            // Churn: remove some components and despawn some entities, so the
            // tables hold swapped rows.
            for &e in &all {
                match rng.below(8) {
                    0 => {
                        world.remove_static::<Pos>(e);
                    }
                    1 => {
                        world.remove::<Mood>(e);
                    }
                    2 => {
                        world.despawn(e);
                    }
                    _ => {}
                }
            }
            let live: Vec<Entity> = sorted(world.entities().collect());

            for _ in 0..300 {
                let mut pick = |rng: &mut Lcg, max: u32| -> Vec<u32> {
                    (0..rng.below(max + 1)).map(|_| rng.below(6)).collect()
                };
                let with = pick(&mut rng, 2);
                let without = pick(&mut rng, 2);
                let any_of = pick(&mut rng, 3);
                let has = pick(&mut rng, 3);
                let terms = |kinds: &[u32]| -> Vec<DynTerm> {
                    kinds.iter().map(|&k| kind_term(&world, k)).collect()
                };
                let query = DynQuery {
                    with: terms(&with),
                    without: terms(&without),
                    any_of: terms(&any_of),
                    has: terms(&has),
                    ..DynQuery::new()
                };

                let matches = |e: Entity| {
                    with.iter().all(|&k| kind_present(&world, e, k))
                        && !without.iter().any(|&k| kind_present(&world, e, k))
                        && (any_of.is_empty() || any_of.iter().any(|&k| kind_present(&world, e, k)))
                };
                let expected: Vec<Entity> = live.iter().copied().filter(|&e| matches(e)).collect();

                let result = run(&world, query.clone());
                assert_eq!(result.total, expected.len(), "seed {seed}: {query:?}");
                assert_eq!(
                    sorted(entities(&result)),
                    expected,
                    "seed {seed}: {query:?}"
                );
                for row in &result.rows {
                    let want: Vec<bool> = has
                        .iter()
                        .map(|&k| kind_present(&world, row.entity, k))
                        .collect();
                    assert_eq!(row.has, want, "seed {seed}: has for {:?}", row.entity);
                }

                // A slice of the answer is the same slice of the full answer.
                let offset = rng.below(expected.len() as u32 + 2) as usize;
                let limit = if rng.below(3) == 0 {
                    None
                } else {
                    Some(rng.below(6) as usize)
                };
                let cut = run(
                    &world,
                    DynQuery {
                        offset,
                        limit,
                        ..query.clone()
                    },
                );
                let start = offset.min(result.rows.len());
                let stop = limit.map_or(result.rows.len(), |l| {
                    start.saturating_add(l).min(result.rows.len())
                });
                assert_eq!(cut.total, result.total);
                assert_eq!(cut.rows, result.rows[start..stop].to_vec(), "seed {seed}");
            }
        }
    }
}
