// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-disabling.md, section "tests.rs"
// ============================================================================
//! Tests for `disabled.rs`: the markers, the default skip in every query
//! family, how a filter lifts it, how the state follows the hierarchy, and a
//! seeded random run of hierarchy and marker changes checked against a model
//! computed from scratch after every step.
//!
//! Layout of the fixture used by most tests (see [`scene`]):
//!
//! | entity  | Core (Archetype Core)  | Shell (Sparse Shell) | state                    |
//! |---------|------------------------|----------------------|--------------------------|
//! | `on`    | Pos, Vel               | Mood, Aura           | enabled                  |
//! | `plain` | Pos                    | Mood                 | enabled                  |
//! | `off`   | Pos, Vel               | Mood, Aura           | `Disabled`               |
//! | `kid`   | Pos, Vel               | Mood, Aura           | child of `off`: inherited |
//! | `deep`  | Pos                    | Mood                 | child of `kid`: inherited |

use std::sync::Mutex;

use super::*;
use crate::dyn_query::{DynQuery, DynTerm, Storage};
use crate::filter::{IncludeDisabled, Or, With, Without};
use crate::observer::{Add, On, Remove};
use crate::query_data::{Added, QueryEntityError};
use crate::system_param::{Query, Res, ResMut};
use crate::tick::{ChangeTracker, Mut};

// Archetype Core.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Pos(i32);
#[derive(Debug, Clone, Copy, PartialEq)]
struct Vel(i32);
// Sparse Shell.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Mood(u8);
#[derive(Debug, Clone, Copy, PartialEq)]
struct Aura(u8);

struct Scene {
    w: World,
    on: Entity,
    plain: Entity,
    off: Entity,
    kid: Entity,
    deep: Entity,
}

impl Scene {
    fn visible(&self) -> Vec<Entity> {
        sorted([self.on, self.plain])
    }
    fn everyone(&self) -> Vec<Entity> {
        sorted([self.on, self.plain, self.off, self.kid, self.deep])
    }
}

fn sorted(it: impl IntoIterator<Item = Entity>) -> Vec<Entity> {
    let mut v: Vec<Entity> = it.into_iter().collect();
    v.sort_by_key(|e| e.as_ffi());
    v
}

fn full(w: &mut World, e: Entity, n: i32) {
    w.insert_static(e, Pos(n));
    w.insert_static(e, Vel(n));
    w.insert(e, Mood(n as u8));
    w.insert(e, Aura(n as u8));
}

fn scene() -> Scene {
    let mut w = World::new();
    w.enable_hierarchy();
    let on = w.spawn();
    full(&mut w, on, 1);
    let plain = w.spawn();
    w.insert_static(plain, Pos(2));
    w.insert(plain, Mood(2));
    let off = w.spawn();
    full(&mut w, off, 3);
    let kid = w.spawn();
    full(&mut w, kid, 4);
    let deep = w.spawn();
    w.insert_static(deep, Pos(5));
    w.insert(deep, Mood(5));
    w.add_child(off, kid).unwrap();
    w.add_child(kid, deep).unwrap();
    assert!(w.set_disabled(off, true));
    Scene {
        w,
        on,
        plain,
        off,
        kid,
        deep,
    }
}

/// `(carries Disabled, carries InheritedDisabled)`.
fn marks(w: &World, e: Entity) -> (bool, bool) {
    (
        w.has_static::<Disabled>(e),
        w.has_static::<InheritedDisabled>(e),
    )
}

/// The whole invariant, recomputed from the hierarchy as it stands:
/// `InheritedDisabled` exactly when an ancestor carries `Disabled` and the
/// entity does not, and never both markers.
fn assert_invariant(w: &World) {
    for e in w.entities() {
        let own = w.has_static::<Disabled>(e);
        let inherited = w.has_static::<InheritedDisabled>(e);
        let ancestor_off = w.ancestors(e).any(|a| w.has_static::<Disabled>(a));
        assert_eq!(
            inherited,
            !own && ancestor_off,
            "{e:?}: own={own} inherited={inherited} ancestor_disabled={ancestor_off}"
        );
        assert!(!(own && inherited), "{e:?} carries both markers");
        assert_eq!(w.is_effectively_disabled(e), own || ancestor_off);
    }
}

// ── the markers and the methods ───────────────────────────────────────────

#[test]
fn set_disabled_reports_whether_the_entity_is_alive() {
    let mut w = World::new();
    let e = w.spawn();
    assert!(w.set_disabled(e, true));
    assert!(w.set_disabled(e, true), "no change is still `true`");
    assert!(w.despawn(e));
    assert!(!w.set_disabled(e, true));
    assert!(!w.set_disabled(e, false));
}

#[test]
fn is_disabled_and_is_effectively_disabled() {
    let s = scene();
    let w = &s.w;
    assert!(!w.is_disabled(s.on) && !w.is_effectively_disabled(s.on));
    assert!(w.is_disabled(s.off) && w.is_effectively_disabled(s.off));
    for e in [s.kid, s.deep] {
        assert!(!w.is_disabled(e), "{e:?} is not disabled itself");
        assert!(w.is_effectively_disabled(e), "{e:?} inherits it");
    }
}

#[test]
fn the_questions_are_false_for_a_dead_entity() {
    let mut w = World::new();
    let e = w.spawn();
    w.set_disabled(e, true);
    w.despawn(e);
    assert!(!w.is_disabled(e));
    assert!(!w.is_effectively_disabled(e));
}

#[test]
fn enabling_removes_the_marker_and_is_idempotent() {
    let mut w = World::new();
    let e = w.spawn();
    w.set_disabled(e, true);
    assert_eq!(marks(&w, e), (true, false));
    w.set_disabled(e, false);
    assert_eq!(marks(&w, e), (false, false));
    w.set_disabled(e, false);
    w.set_disabled(e, true);
    w.set_disabled(e, true);
    assert_eq!(marks(&w, e), (true, false));
}

#[test]
fn disabling_keeps_every_component_value() {
    let mut s = scene();
    assert_eq!(s.w.get_static::<Pos>(s.off), Some(&Pos(3)));
    assert_eq!(s.w.get::<Mood>(s.off), Some(&Mood(3)));
    s.w.set_disabled(s.off, false);
    assert_eq!(s.w.get_static::<Pos>(s.off), Some(&Pos(3)));
    assert_eq!(s.w.get::<Aura>(s.off), Some(&Aura(3)));
}

#[test]
fn direct_access_by_handle_is_not_filtered() {
    let mut s = scene();
    for e in [s.off, s.kid, s.deep] {
        assert!(s.w.get_static::<Pos>(e).is_some());
        assert!(s.w.get::<Mood>(e).is_some());
        assert!(s.w.has_static::<Pos>(e));
        assert!(s.w.get_static_mut::<Pos>(e).is_some());
    }
}

#[test]
fn enumeration_and_counts_are_structural() {
    let s = scene();
    assert_eq!(s.w.entity_count(), 5);
    assert_eq!(sorted(s.w.entities()), s.everyone());
}

#[test]
fn a_disabled_entity_can_be_despawned_and_leaves_no_marker_behind() {
    let mut s = scene();
    assert!(s.w.despawn(s.off));
    assert!(!s.w.is_alive(s.off));
    assert_invariant(&s.w);
}

// ── the default skip, family by family ────────────────────────────────────

#[test]
fn query_static_skips_disabled_and_inherited() {
    let s = scene();
    assert_eq!(
        sorted(s.w.query_static::<Pos>().map(|(e, _)| e)),
        s.visible()
    );
    assert_eq!(
        sorted(s.w.query_static::<Vel>().map(|(e, _)| e)),
        sorted([s.on])
    );
}

#[test]
fn query2_static_skips_disabled_and_inherited() {
    let s = scene();
    let both: Vec<Entity> = sorted(s.w.query2_static::<Pos, Vel>().map(|(e, _, _)| e));
    assert_eq!(both, sorted([s.on]));
}

#[test]
fn the_entity_free_static_queries_skip_them_too() {
    let s = scene();
    assert_eq!(s.w.query_static_ref::<Pos>().count(), 2);
    assert_eq!(s.w.query2_static_ref::<Pos, Vel>().count(), 1);
    // The benchmark-only twin of the last one.
    assert_eq!(
        s.w.query2_static_ref_unchecked_always::<Pos, Vel>().count(),
        1
    );
}

#[test]
fn filtered_static_queries_skip_them_and_include_disabled_lifts_it() {
    let s = scene();
    assert_eq!(
        sorted(
            s.w.query_static_filtered::<Pos, Without<Vel>>()
                .map(|(e, _)| e)
        ),
        sorted([s.plain])
    );
    assert_eq!(
        sorted(
            s.w.query_static_filtered::<Pos, With<Vel>>()
                .map(|(e, _)| e)
        ),
        sorted([s.on])
    );
    assert_eq!(
        sorted(
            s.w.query_static_filtered::<Pos, IncludeDisabled>()
                .map(|(e, _)| e)
        ),
        s.everyone()
    );
    assert_eq!(
        sorted(
            s.w.query2_static_filtered::<Pos, Vel, IncludeDisabled>()
                .map(|(e, _, _)| e)
        ),
        sorted([s.on, s.off, s.kid])
    );
    assert_eq!(
        s.w.query_static_ref_filtered::<Pos, IncludeDisabled>()
            .count(),
        5
    );
    assert_eq!(
        s.w.query2_static_ref_filtered::<Pos, Vel, IncludeDisabled>()
            .count(),
        3
    );
}

#[test]
fn the_mutable_static_queries_skip_them_and_never_touch_their_values() {
    let mut s = scene();
    for (_, mut p) in s.w.query_static_mut::<Pos>() {
        p.0 += 100;
    }
    assert_eq!(s.w.get_static::<Pos>(s.on), Some(&Pos(101)));
    assert_eq!(s.w.get_static::<Pos>(s.plain), Some(&Pos(102)));
    assert_eq!(s.w.get_static::<Pos>(s.off), Some(&Pos(3)));
    assert_eq!(s.w.get_static::<Pos>(s.kid), Some(&Pos(4)));
    assert_eq!(s.w.get_static::<Pos>(s.deep), Some(&Pos(5)));

    assert_eq!(s.w.query2_static_mut::<Pos, Vel>().count(), 1);
    assert_eq!(
        s.w.query_static_mut_filtered::<Pos, IncludeDisabled>()
            .count(),
        5
    );
    assert_eq!(
        s.w.query2_static_mut_filtered::<Pos, Vel, IncludeDisabled>()
            .count(),
        3
    );
    assert_eq!(s.w.query2_static_mut_ref::<Pos, Vel>().count(), 1);
    assert_eq!(
        s.w.query2_static_mut_ref_filtered::<Pos, Vel, IncludeDisabled>()
            .count(),
        3
    );
}

#[test]
fn the_sparse_shell_queries_skip_them() {
    let s = scene();
    assert_eq!(
        sorted(s.w.query::<Mood>().map(|(e, _)| e)),
        s.visible(),
        "Mood is held by all five, two are visible"
    );
    assert_eq!(
        sorted(s.w.query2::<Mood, Aura>().map(|(e, _, _)| e)),
        sorted([s.on])
    );
}

#[test]
fn the_sparse_shell_queries_see_everything_again_once_enabled() {
    let mut s = scene();
    s.w.set_disabled(s.off, false);
    assert_eq!(s.w.query::<Mood>().count(), 5);
    assert_eq!(s.w.query2::<Mood, Aura>().count(), 3);
}

#[test]
fn query_data_skips_them_for_core_terms_and_shell_filters() {
    let s = scene();
    // `&T` terms are Archetype Core; a Sparse Shell component enters a
    // data query as a row-level filter.
    assert_eq!(
        sorted(s.w.query_data::<(Entity, &Pos)>().map(|(e, _)| e)),
        s.visible()
    );
    assert_eq!(
        sorted(s.w.query_data_filtered::<Entity, With<Mood>>()),
        s.visible(),
        "Mood is held by all five, two are visible"
    );
    assert_eq!(
        sorted(
            s.w.query_data_filtered::<(Entity, &Pos), With<Aura>>()
                .map(|(e, _)| e)
        ),
        sorted([s.on])
    );
    assert_eq!(
        sorted(s.w.query_data_filtered::<Entity, Without<Aura>>()),
        sorted([s.plain])
    );
    assert_eq!(s.w.query_data::<Entity>().count(), 2);
}

#[test]
fn query_data_with_include_disabled_sees_all_of_them() {
    let s = scene();
    assert_eq!(
        sorted(s.w.query_data_filtered::<Entity, IncludeDisabled>()),
        s.everyone()
    );
    assert_eq!(
        s.w.query_data_filtered::<Entity, (With<Mood>, IncludeDisabled)>()
            .count(),
        5,
        "a Shell filter reaches a disabled entity too"
    );
    assert_eq!(
        s.w.query_data_filtered::<(Entity, &Pos), (With<Aura>, IncludeDisabled)>()
            .count(),
        3
    );
}

#[test]
fn query_data_mut_skips_them() {
    let mut s = scene();
    for (_, mut p) in s.w.query_data_mut::<(Entity, Mut<Pos>)>() {
        p.0 = 0;
    }
    assert_eq!(s.w.get_static::<Pos>(s.on), Some(&Pos(0)));
    assert_eq!(s.w.get_static::<Pos>(s.plain), Some(&Pos(0)));
    for e in [s.off, s.kid, s.deep] {
        assert_ne!(s.w.get_static::<Pos>(e), Some(&Pos(0)), "{e:?} was written");
    }
    for (_, mut p) in
        s.w.query_data_mut_filtered::<(Entity, Mut<Pos>), IncludeDisabled>()
    {
        p.0 = 7;
    }
    for e in s.everyone() {
        assert_eq!(s.w.get_static::<Pos>(e), Some(&Pos(7)));
    }
}

#[test]
fn the_change_queries_skip_them() {
    let mut s = scene();
    let tracker = ChangeTracker::new();
    assert_eq!(
        sorted(s.w.query_added::<Pos>(&tracker).map(|(e, _)| e)),
        s.visible()
    );
    assert_eq!(
        sorted(s.w.query_changed::<Pos>(&tracker).map(|(e, _)| e)),
        s.visible()
    );
    // The row-level `Added` term of the data family.
    assert_eq!(
        sorted(
            s.w.query_data_since::<(Entity, Added<Pos>)>(&tracker)
                .filter(|&(_, added)| added)
                .map(|(e, _)| e)
        ),
        s.visible()
    );
    assert_eq!(
        s.w.query_data_filtered_since::<(Entity, Added<Pos>), IncludeDisabled>(&tracker)
            .filter(|&(_, added)| added)
            .count(),
        5
    );
    // A data term that names the marker is a term, not a filter: it does not
    // lift the skip.
    let flagged = |w: &World| {
        sorted(
            w.query_data_since::<(Entity, Added<Disabled>)>(&tracker)
                .filter(|&(_, added)| added)
                .map(|(e, _)| e),
        )
    };
    assert!(flagged(&s.w).is_empty());
    assert_eq!(
        s.w.query_data_filtered_since::<(Entity, Added<Disabled>), IncludeDisabled>(&tracker)
            .filter(|&(_, added)| added)
            .map(|(e, _)| e)
            .collect::<Vec<_>>(),
        vec![s.off]
    );
    // Writing through a disabled entity's handle does not leak it into the
    // default view.
    s.w.get_static_mut::<Pos>(s.off).unwrap().0 += 1;
    let mut fresh = ChangeTracker::new();
    fresh.update(&s.w);
    s.w.increment_change_tick();
    s.w.get_static_mut::<Pos>(s.off).unwrap().0 += 1;
    s.w.get_static_mut::<Pos>(s.on).unwrap().0 += 1;
    assert_eq!(
        sorted(s.w.query_changed::<Pos>(&fresh).map(|(e, _)| e)),
        sorted([s.on])
    );
}

// ── Query as a system parameter ───────────────────────────────────────────

#[derive(Default)]
struct Out {
    ids: Vec<Entity>,
    count: usize,
    empty: bool,
    got: Vec<bool>,
    contains: Vec<bool>,
    misses: Vec<String>,
    parallel: Vec<Entity>,
    many: usize,
}

struct Targets(Vec<Entity>);

fn skipping(q: Query<(Entity, &Pos)>, targets: Res<Targets>, mut out: ResMut<Out>) {
    out.ids = q.iter().map(|(e, _)| e).collect();
    out.count = q.count();
    out.empty = q.is_empty();
    for &e in &targets.0 {
        out.got.push(q.get(e).is_ok());
        out.contains.push(q.contains(e));
        out.misses.push(match q.get(e) {
            Ok(_) => "ok".into(),
            Err(QueryEntityError::QueryDoesNotMatch(_)) => "does not match".into(),
            Err(QueryEntityError::NoSuchEntity(_)) => "no such entity".into(),
            Err(other) => format!("{other:?}"),
        });
    }
    out.many = q.iter_many(targets.0.clone()).count();
    let seen = Mutex::new(Vec::new());
    q.par_iter().for_each(|(e, _)| seen.lock().unwrap().push(e));
    out.parallel = seen.into_inner().unwrap();
}

fn lifting(q: Query<(Entity, &Pos), IncludeDisabled>, targets: Res<Targets>, mut out: ResMut<Out>) {
    out.ids = q.iter().map(|(e, _)| e).collect();
    out.count = q.count();
    out.empty = q.is_empty();
    for &e in &targets.0 {
        out.got.push(q.get(e).is_ok());
        out.contains.push(q.contains(e));
    }
}

type TestSystem = fn(Query<(Entity, &Pos)>, Res<Targets>, ResMut<Out>);

fn run_with(s: &mut Scene, system: TestSystem) -> Out {
    s.w.insert_resource(Out::default());
    s.w.insert_resource(Targets(vec![s.on, s.off, s.kid, s.deep]));
    s.w.run_system_once(system);
    s.w.remove_resource::<Out>().unwrap()
}

#[test]
fn a_system_query_skips_them_in_every_form() {
    let mut s = scene();
    let out = run_with(&mut s, skipping);
    assert_eq!(sorted(out.ids), s.visible());
    assert_eq!(out.count, 2);
    assert!(!out.empty);
    assert_eq!(
        out.got,
        [true, false, false, false],
        "get: on, off, kid, deep"
    );
    assert_eq!(out.contains, [true, false, false, false]);
    assert_eq!(
        out.misses,
        ["ok", "does not match", "does not match", "does not match"],
        "a disabled entity is a miss, not a missing entity"
    );
    assert_eq!(out.many, 1);
    assert_eq!(sorted(out.parallel), s.visible());
}

#[test]
fn a_system_query_with_include_disabled_sees_them() {
    let mut s = scene();
    s.w.insert_resource(Out::default());
    s.w.insert_resource(Targets(vec![s.on, s.off, s.kid, s.deep]));
    s.w.run_system_once(lifting);
    let out = s.w.remove_resource::<Out>().unwrap();
    assert_eq!(sorted(out.ids), s.everyone_with_pos());
    assert_eq!(out.count, 5);
    assert!(!out.empty);
    assert_eq!(out.got, [true; 4]);
    assert_eq!(out.contains, [true; 4]);
}

impl Scene {
    fn everyone_with_pos(&self) -> Vec<Entity> {
        self.everyone()
    }
}

#[test]
fn a_system_query_of_only_disabled_entities_is_empty() {
    fn probe(q: Query<&Pos>, mut out: ResMut<Out>) {
        out.empty = q.is_empty();
        out.count = q.count();
    }
    let mut w = World::new();
    let e = w.spawn();
    w.insert_static(e, Pos(1));
    w.set_disabled(e, true);
    w.insert_resource(Out::default());
    w.run_system_once(probe);
    let out = w.remove_resource::<Out>().unwrap();
    assert!(out.empty);
    assert_eq!(out.count, 0);
}

#[test]
fn a_system_can_name_the_marker_to_see_only_the_disabled() {
    fn only_disabled(q: Query<Entity, With<Disabled>>, mut out: ResMut<Out>) {
        out.ids = q.iter().collect();
    }
    let mut s = scene();
    s.w.insert_resource(Out::default());
    s.w.run_system_once(only_disabled);
    let out = s.w.remove_resource::<Out>().unwrap();
    assert_eq!(out.ids, vec![s.off]);
}

// ── lifting the skip by naming a marker ───────────────────────────────────

fn ids_with<F: crate::data_filter::DataFilter>(w: &World) -> Vec<Entity> {
    sorted(w.query_data_filtered::<Entity, F>())
}

#[test]
fn naming_disabled_lifts_only_that_markers_skip() {
    let s = scene();
    assert_eq!(ids_with::<With<Disabled>>(&s.w), sorted([s.off]));
    assert_eq!(
        ids_with::<Without<Disabled>>(&s.w),
        s.visible(),
        "Without<Disabled> still excludes the inherited ones"
    );
}

#[test]
fn naming_inherited_disabled_lifts_only_that_markers_skip() {
    let s = scene();
    assert_eq!(
        ids_with::<With<InheritedDisabled>>(&s.w),
        sorted([s.kid, s.deep])
    );
    assert_eq!(
        ids_with::<Without<InheritedDisabled>>(&s.w),
        s.visible(),
        "Without<InheritedDisabled> still excludes the Disabled one"
    );
}

#[test]
fn naming_both_markers_lifts_both_and_nothing_carries_both() {
    let s = scene();
    assert!(ids_with::<(With<Disabled>, With<InheritedDisabled>)>(&s.w).is_empty());
    assert_eq!(
        ids_with::<(Without<Disabled>, Without<InheritedDisabled>)>(&s.w),
        s.visible()
    );
}

#[test]
fn or_names_the_markers_it_contains() {
    let s = scene();
    assert_eq!(
        ids_with::<Or<(With<Disabled>, With<Vel>)>>(&s.w),
        sorted([s.on, s.off]),
        "Disabled is named so it is lifted; the inherited marker is not"
    );
    assert_eq!(
        ids_with::<Or<(With<Disabled>, With<InheritedDisabled>)>>(&s.w),
        sorted([s.off, s.kid, s.deep])
    );
}

#[test]
fn a_filter_beside_a_named_marker_still_applies() {
    let s = scene();
    assert_eq!(
        ids_with::<(With<Disabled>, With<Vel>)>(&s.w),
        sorted([s.off])
    );
    assert_eq!(
        ids_with::<(With<InheritedDisabled>, Without<Vel>)>(&s.w),
        sorted([s.deep])
    );
}

#[test]
fn the_static_filters_name_markers_the_same_way() {
    let s = scene();
    assert_eq!(
        sorted(
            s.w.query_static_filtered::<Pos, With<Disabled>>()
                .map(|(e, _)| e)
        ),
        sorted([s.off])
    );
    assert_eq!(
        sorted(
            s.w.query_static_filtered::<Pos, With<InheritedDisabled>>()
                .map(|(e, _)| e)
        ),
        sorted([s.kid, s.deep])
    );
}

#[test]
fn the_static_filters_compose_with_a_named_marker_in_a_tuple_and_in_or() {
    let s = scene();
    let ids = |it: Vec<(Entity, &Pos)>| sorted(it.into_iter().map(|(e, _)| e));
    // A tuple names the marker through one member and still applies the other.
    assert_eq!(
        ids(s
            .w
            .query_static_filtered::<Pos, (With<Disabled>, With<Vel>)>()
            .collect()),
        sorted([s.off])
    );
    // `Or` lifts what any of its members names: `off` matches through `Vel`
    // and is visible because `Disabled` is named; `kid` is inherited and
    // that marker is not named.
    assert_eq!(
        ids(s
            .w
            .query_static_filtered::<Pos, Or<(With<Disabled>, With<Vel>)>>()
            .collect()),
        sorted([s.on, s.off])
    );
    // A `Without` inside `Or` names the marker too.
    assert_eq!(
        ids(s
            .w
            .query_static_filtered::<Pos, Or<(Without<Disabled>, With<Vel>)>>()
            .collect()),
        sorted([s.on, s.plain, s.off])
    );
    assert_eq!(
        ids(s
            .w
            .query_static_filtered::<Pos, Or<(Without<InheritedDisabled>, With<Vel>)>>()
            .collect()),
        sorted([s.on, s.plain, s.kid])
    );
}

#[test]
fn the_data_filters_name_a_marker_in_a_without_inside_or_too() {
    let s = scene();
    assert_eq!(
        ids_with::<Or<(Without<Disabled>, With<Vel>)>>(&s.w),
        sorted([s.on, s.plain, s.off])
    );
    assert_eq!(
        ids_with::<Or<(Without<InheritedDisabled>, With<Vel>)>>(&s.w),
        sorted([s.on, s.plain, s.kid])
    );
}

// ── dynamic queries ───────────────────────────────────────────────────────

fn dyn_found(w: &World, query: DynQuery) -> Vec<Entity> {
    let result = w.dyn_query(&query).unwrap();
    assert_eq!(result.total, result.rows.len());
    sorted(result.rows.iter().map(|r| r.entity))
}

#[test]
fn a_dynamic_query_skips_them_unless_asked() {
    let s = scene();
    let w = &s.w;
    let pos = w.dyn_term_of::<Pos>(Storage::Core);
    let mood = w.dyn_term_of::<Mood>(Storage::Shell);
    let q = |with: Vec<DynTerm>, include| DynQuery {
        with,
        include_disabled: include,
        ..DynQuery::new()
    };
    assert_eq!(dyn_found(w, q(vec![], false)), s.visible());
    assert_eq!(dyn_found(w, q(vec![pos], false)), s.visible());
    assert_eq!(dyn_found(w, q(vec![mood], false)), s.visible());
    assert_eq!(dyn_found(w, q(vec![], true)), s.everyone());
    assert_eq!(dyn_found(w, q(vec![pos, mood], true)), s.everyone());
}

#[test]
fn a_dynamic_query_lifts_the_marker_a_term_names() {
    let s = scene();
    let w = &s.w;
    let off = w.dyn_term_of::<Disabled>(Storage::Core);
    let inherited = w.dyn_term_of::<InheritedDisabled>(Storage::Core);
    let with = |terms: Vec<DynTerm>| DynQuery {
        with: terms,
        ..DynQuery::new()
    };
    let without = |terms: Vec<DynTerm>| DynQuery {
        without: terms,
        ..DynQuery::new()
    };
    let any = |terms: Vec<DynTerm>| DynQuery {
        any_of: terms,
        ..DynQuery::new()
    };
    assert_eq!(dyn_found(w, with(vec![off])), sorted([s.off]));
    assert_eq!(dyn_found(w, with(vec![inherited])), sorted([s.kid, s.deep]));
    assert_eq!(dyn_found(w, without(vec![off])), s.visible());
    assert_eq!(dyn_found(w, without(vec![inherited])), s.visible());
    assert_eq!(
        dyn_found(w, any(vec![off, inherited])),
        sorted([s.off, s.kid, s.deep])
    );
    assert_eq!(dyn_found(w, any(vec![off])), sorted([s.off]));
}

#[test]
fn a_dynamic_query_lifts_the_marker_an_added_or_changed_term_names() {
    let s = scene();
    let w = &s.w;
    let off = w.dyn_term_of::<Disabled>(Storage::Core);
    let inherited = w.dyn_term_of::<InheritedDisabled>(Storage::Core);
    let added = |terms: Vec<DynTerm>| DynQuery {
        added: terms,
        ..DynQuery::new()
    };
    let changed = |terms: Vec<DynTerm>| DynQuery {
        changed: terms,
        ..DynQuery::new()
    };
    assert_eq!(dyn_found(w, added(vec![off])), sorted([s.off]));
    assert_eq!(
        dyn_found(w, added(vec![inherited])),
        sorted([s.kid, s.deep])
    );
    assert_eq!(dyn_found(w, changed(vec![off])), sorted([s.off]));
    assert_eq!(
        dyn_found(w, changed(vec![inherited])),
        sorted([s.kid, s.deep])
    );
}

#[test]
fn a_dynamic_query_for_a_marker_nothing_carries_yet_finds_nothing() {
    let mut w = World::new();
    let e = w.spawn();
    w.insert_static(e, Pos(1));
    let off = w.dyn_term_of::<Disabled>(Storage::Core);
    let q = DynQuery {
        with: vec![off],
        ..DynQuery::new()
    };
    assert!(dyn_found(&w, q).is_empty());
    assert_eq!(dyn_found(&w, DynQuery::new()), vec![e]);
}

#[test]
fn a_dynamic_query_counts_the_skip_in_total_and_paging() {
    let s = scene();
    let q = DynQuery {
        limit: Some(1),
        ..DynQuery::new()
    };
    let r = s.w.dyn_query(&q).unwrap();
    assert_eq!(
        r.total, 2,
        "total counts what matched, not what was skipped"
    );
    assert_eq!(r.rows.len(), 1);
}

// ── the state follows the hierarchy ───────────────────────────────────────

#[test]
fn disabling_a_parent_marks_the_whole_subtree() {
    let s = scene();
    assert_eq!(marks(&s.w, s.off), (true, false));
    assert_eq!(marks(&s.w, s.kid), (false, true));
    assert_eq!(marks(&s.w, s.deep), (false, true));
    assert_eq!(marks(&s.w, s.on), (false, false));
    assert_invariant(&s.w);
}

#[test]
fn enabling_the_parent_clears_the_whole_subtree() {
    let mut s = scene();
    s.w.set_disabled(s.off, false);
    for e in s.everyone() {
        assert_eq!(marks(&s.w, e), (false, false), "{e:?}");
    }
    assert_eq!(
        sorted(s.w.query_static::<Pos>().map(|(e, _)| e)),
        s.everyone()
    );
}

#[test]
fn disabling_a_middle_entity_marks_only_below_it() {
    let mut s = scene();
    s.w.set_disabled(s.off, false);
    s.w.set_disabled(s.kid, true);
    assert_eq!(marks(&s.w, s.off), (false, false));
    assert_eq!(marks(&s.w, s.kid), (true, false));
    assert_eq!(marks(&s.w, s.deep), (false, true));
    assert_invariant(&s.w);
}

#[test]
fn a_child_disabled_by_itself_stays_disabled_when_the_parent_is_enabled() {
    let mut s = scene();
    s.w.set_disabled(s.kid, true);
    assert_eq!(
        marks(&s.w, s.kid),
        (true, false),
        "own marker replaces the inherited one"
    );
    assert_eq!(marks(&s.w, s.deep), (false, true));
    s.w.set_disabled(s.off, false);
    assert_eq!(marks(&s.w, s.kid), (true, false));
    assert_eq!(marks(&s.w, s.deep), (false, true), "kid is still disabled");
    s.w.set_disabled(s.kid, false);
    assert_eq!(marks(&s.w, s.kid), (false, false));
    assert_eq!(marks(&s.w, s.deep), (false, false));
    assert_invariant(&s.w);
}

#[test]
fn enabling_a_child_under_a_disabled_parent_leaves_it_inherited() {
    let mut s = scene();
    s.w.set_disabled(s.kid, true);
    s.w.set_disabled(s.kid, false);
    assert_eq!(marks(&s.w, s.kid), (false, true));
    assert_eq!(marks(&s.w, s.deep), (false, true));
    assert_invariant(&s.w);
}

#[test]
fn a_child_spawned_under_a_disabled_parent_is_disabled_at_once() {
    let mut s = scene();
    let fresh = s.w.spawn_child(s.off).unwrap();
    assert_eq!(marks(&s.w, fresh), (false, true));
    s.w.insert_static(fresh, Pos(9));
    assert_eq!(
        s.w.query_static::<Pos>().count(),
        2,
        "and invisible to queries"
    );
}

#[test]
fn moving_an_enabled_entity_under_a_disabled_one_disables_its_subtree() {
    let mut s = scene();
    let a = s.w.spawn();
    let b = s.w.spawn_child(a).unwrap();
    s.w.insert_static(a, Pos(1));
    s.w.insert_static(b, Pos(1));
    s.w.set_parent(a, s.off).unwrap();
    assert_eq!(marks(&s.w, a), (false, true));
    assert_eq!(marks(&s.w, b), (false, true));
    assert_invariant(&s.w);
}

#[test]
fn moving_an_entity_out_of_a_disabled_parent_enables_its_subtree() {
    let mut s = scene();
    s.w.set_parent(s.kid, s.on).unwrap();
    assert_eq!(marks(&s.w, s.kid), (false, false));
    assert_eq!(marks(&s.w, s.deep), (false, false));
    assert_eq!(marks(&s.w, s.off), (true, false));
    assert_invariant(&s.w);
}

#[test]
fn removing_the_parent_makes_a_root_and_clears_the_inheritance() {
    let mut s = scene();
    assert!(s.w.remove_parent(s.kid));
    assert_eq!(marks(&s.w, s.kid), (false, false));
    assert_eq!(marks(&s.w, s.deep), (false, false));
    assert_invariant(&s.w);
}

#[test]
fn reparenting_between_two_disabled_parents_stays_disabled() {
    let mut s = scene();
    let other = s.w.spawn();
    s.w.set_disabled(other, true);
    s.w.set_parent(s.kid, other).unwrap();
    assert_eq!(marks(&s.w, s.kid), (false, true));
    assert_eq!(marks(&s.w, s.deep), (false, true));
    assert_invariant(&s.w);
}

#[test]
fn a_disabled_entity_moved_under_an_enabled_parent_stays_disabled() {
    let mut s = scene();
    s.w.set_parent(s.off, s.on).unwrap();
    assert_eq!(marks(&s.w, s.off), (true, false));
    assert_eq!(marks(&s.w, s.kid), (false, true));
    assert_invariant(&s.w);
}

#[test]
fn clearing_and_despawning_children_leaves_a_consistent_world() {
    let mut s = scene();
    assert_eq!(s.w.clear_children(s.off), 1);
    assert_eq!(marks(&s.w, s.kid), (false, false));
    assert_eq!(
        marks(&s.w, s.deep),
        (false, false),
        "deep is still kid's child, kid is enabled"
    );
    assert_invariant(&s.w);

    let mut s = scene();
    s.w.despawn_children(s.off);
    assert!(!s.w.is_alive(s.kid));
    assert_invariant(&s.w);
}

#[test]
fn despawning_the_disabled_parent_frees_what_it_leaves_behind() {
    let mut s = scene();
    s.w.despawn(s.off);
    assert_invariant(&s.w);
    for e in s.w.entities() {
        assert!(!s.w.is_effectively_disabled(e), "{e:?} still disabled");
    }
}

#[test]
fn a_very_deep_chain_follows_without_recursion_or_hook_rounds() {
    const DEPTH: usize = 20_000;
    let mut w = World::new();
    w.enable_hierarchy();
    // `nodes[0]` is the deepest leaf and `nodes[DEPTH]` the root. Linked from
    // the leaf up, because the hierarchy's loop check walks the new parent's
    // ancestors: top-down that is O(depth) per link, bottom-up it is O(1).
    let nodes: Vec<Entity> = (0..=DEPTH).map(|_| w.spawn()).collect();
    for i in 0..DEPTH {
        w.set_parent(nodes[i], nodes[i + 1]).unwrap();
    }
    let (root, leaf, middle) = (nodes[DEPTH], nodes[0], nodes[DEPTH / 2]);
    w.set_disabled(root, true);
    assert_eq!(marks(&w, leaf), (false, true));
    assert_eq!(marks(&w, middle), (false, true));
    w.set_disabled(root, false);
    assert_eq!(marks(&w, leaf), (false, false));
    // A subtree under a middle entity that is disabled by itself is not
    // walked again on enable: the cut-off keeps the work proportional to
    // what changed.
    w.set_disabled(middle, true);
    w.set_disabled(root, true);
    w.set_disabled(root, false);
    assert_eq!(marks(&w, middle), (true, false));
    assert_eq!(marks(&w, nodes[DEPTH / 2 - 1]), (false, true));
    assert_eq!(marks(&w, nodes[DEPTH / 2 + 1]), (false, false));
    assert_eq!(marks(&w, leaf), (false, true));
}

#[test]
fn a_wide_fan_out_follows() {
    let mut w = World::new();
    w.enable_hierarchy();
    let root = w.spawn();
    let kids: Vec<Entity> = (0..5_000).map(|_| w.spawn_child(root).unwrap()).collect();
    w.set_disabled(root, true);
    assert!(kids.iter().all(|&k| w.has_static::<InheritedDisabled>(k)));
    w.set_disabled(root, false);
    assert!(kids.iter().all(|&k| !w.has_static::<InheritedDisabled>(k)));
}

// ── passes that keep a derived value true see disabled entities ──────────

#[test]
fn transform_propagation_composes_disabled_roots_and_their_subtrees() {
    use crate::{GlobalTransform, LocalTransform};
    use mid_math::Vec3;
    let mut w = World::new();
    w.enable_hierarchy();
    let root = w.spawn();
    let kid = w.spawn();
    for (e, at) in [
        (root, Vec3::new(1.0, 0.0, 0.0)),
        (kid, Vec3::new(0.0, 2.0, 0.0)),
    ] {
        w.insert_static(e, LocalTransform::from_translation(at));
        w.insert_static(e, GlobalTransform::IDENTITY);
    }
    w.set_parent(kid, root).unwrap();
    w.set_disabled(root, true);
    w.propagate_transforms();
    let at = |w: &World, e| w.get_static::<GlobalTransform>(e).unwrap().0.translation;
    assert_eq!((at(&w, kid).x, at(&w, kid).y), (1.0, 2.0));
    // Moving it while disabled is picked up too.
    w.get_static_mut::<LocalTransform>(root)
        .unwrap()
        .translation
        .x = 5.0;
    w.propagate_transforms();
    assert_eq!((at(&w, root).x, at(&w, kid).x), (5.0, 5.0));
    // And a disabled child under an enabled root.
    w.set_disabled(root, false);
    w.set_disabled(kid, true);
    w.get_static_mut::<LocalTransform>(kid)
        .unwrap()
        .translation
        .y = 9.0;
    w.propagate_transforms();
    assert_eq!((at(&w, kid).x, at(&w, kid).y), (5.0, 9.0));
}

#[test]
fn propagation_finds_a_disabled_root_whichever_way_it_is_a_root() {
    use crate::{GlobalTransform, LocalTransform};
    use mid_math::Vec3;
    let mut w = World::new();
    w.enable_hierarchy();
    // A root with a transform and no children.
    let lone = w.spawn();
    w.insert_static(
        lone,
        LocalTransform::from_translation(Vec3::new(3.0, 0.0, 0.0)),
    );
    w.insert_static(lone, GlobalTransform::IDENTITY);
    // A root with children and no transform of its own.
    let group = w.spawn();
    let part = w.spawn();
    w.insert_static(
        part,
        LocalTransform::from_translation(Vec3::new(0.0, 0.0, 4.0)),
    );
    w.insert_static(part, GlobalTransform::IDENTITY);
    w.set_parent(part, group).unwrap();
    w.set_disabled(lone, true);
    w.set_disabled(group, true);
    w.propagate_transforms();
    let at = |w: &World, e| w.get_static::<GlobalTransform>(e).unwrap().0.translation;
    assert_eq!(at(&w, lone).x, 3.0);
    assert_eq!(at(&w, part).z, 4.0);
}

// ── worlds that never opt in, and markers placed by hand ──────────────────

#[test]
fn a_world_that_never_disables_anything_has_no_hooks_for_it() {
    let mut w = World::new();
    w.enable_hierarchy();
    let a = w.spawn();
    let b = w.spawn_child(a).unwrap();
    w.insert_static(b, Pos(1));
    assert!(!w.disabling_enabled);
    assert_eq!(w.query_static::<Pos>().count(), 1);
    assert_eq!(w.query::<Mood>().count(), 0);
}

#[test]
fn enable_disabling_brings_hand_placed_markers_into_line() {
    let mut w = World::new();
    w.enable_hierarchy();
    let a = w.spawn();
    let b = w.spawn_child(a).unwrap();
    let c = w.spawn_child(b).unwrap();
    w.insert_static(a, Disabled);
    assert_eq!(
        marks(&w, b),
        (false, false),
        "nothing keeps them in line yet"
    );
    w.enable_disabling();
    assert_eq!(marks(&w, b), (false, true));
    assert_eq!(marks(&w, c), (false, true));
    // A second call changes nothing.
    w.enable_disabling();
    assert_invariant(&w);
}

#[test]
fn a_world_that_never_opted_in_leaves_the_markers_alone_when_it_relinks() {
    let mut w = World::new();
    w.enable_hierarchy();
    let a = w.spawn();
    w.insert_static(a, Disabled);
    let b = w.spawn();
    w.set_parent(b, a).unwrap();
    assert_eq!(marks(&w, b), (false, false), "no hook keeps it in line");
    w.remove_parent(b);
    let c = w.spawn_child(a).unwrap();
    assert_eq!(marks(&w, c), (false, false));
    // Opting in is what brings them into line.
    w.enable_disabling();
    assert_eq!(marks(&w, c), (false, true));
    assert_invariant(&w);
}

#[test]
fn enable_disabling_removes_stale_inherited_markers_at_any_depth() {
    let mut w = World::new();
    w.enable_hierarchy();
    let root = w.spawn();
    let a = w.spawn_child(root).unwrap();
    let b = w.spawn_child(a).unwrap();
    let c = w.spawn_child(b).unwrap();
    // Nothing above is disabled, so these markers are wrong: one on a root,
    // one three levels down below unmarked entities.
    w.insert_static(root, InheritedDisabled);
    w.insert_static(c, InheritedDisabled);
    w.enable_disabling();
    for e in [root, a, b, c] {
        assert_eq!(marks(&w, e), (false, false));
    }
    assert_invariant(&w);
}

#[test]
fn a_refresh_for_an_entity_that_is_gone_does_nothing() {
    let mut s = scene();
    let gone = s.w.spawn();
    s.w.despawn(gone);
    refresh_subtree(&mut s.w, gone, false);
    refresh_subtree(&mut s.w, gone, true);
    assert_invariant(&s.w);
}

#[test]
fn a_marker_inserted_or_removed_by_hand_after_opting_in_is_followed() {
    let mut w = World::new();
    w.enable_hierarchy();
    w.enable_disabling();
    let a = w.spawn();
    let b = w.spawn_child(a).unwrap();
    w.insert_static(a, Disabled);
    assert_eq!(marks(&w, b), (false, true));
    w.remove_static::<Disabled>(a);
    assert_eq!(marks(&w, b), (false, false));
}

#[test]
fn a_hand_inserted_marker_on_an_inherited_entity_replaces_it() {
    let mut s = scene();
    s.w.insert_static(s.kid, Disabled);
    assert_eq!(marks(&s.w, s.kid), (true, false));
    assert_invariant(&s.w);
}

#[test]
fn despawning_an_entity_with_either_marker_works() {
    let mut s = scene();
    assert!(s.w.despawn(s.deep));
    assert!(s.w.despawn(s.kid));
    assert_invariant(&s.w);
}

// ── hooks and observers still see disabled entities ───────────────────────

#[derive(Default)]
struct Log(Vec<String>);

fn world_with_log() -> World {
    let mut w = World::new();
    w.insert_resource(Log::default());
    w
}

fn logged(w: &World) -> Vec<String> {
    w.get_resource::<Log>().unwrap().0.clone()
}

#[test]
fn a_component_hook_runs_for_a_disabled_entity() {
    fn on_pos(world: &mut DeferredWorld<'_>, ctx: HookContext) {
        let _ = ctx;
        world
            .get_resource_mut::<Log>()
            .unwrap()
            .0
            .push("pos added".into());
    }
    let mut w = world_with_log();
    w.register_component_hooks::<Pos>().on_add(on_pos);
    let e = w.spawn();
    w.set_disabled(e, true);
    w.insert_static(e, Pos(1));
    assert_eq!(logged(&w), ["pos added"]);
}

#[test]
fn an_observer_hears_a_component_added_to_a_disabled_entity() {
    fn heard(on: On<Add<Pos>>, mut log: ResMut<Log>) {
        let _ = on;
        log.0.push("add pos".into());
    }
    let mut w = world_with_log();
    w.add_observer(heard);
    let e = w.spawn();
    w.set_disabled(e, true);
    w.insert_static(e, Pos(1));
    assert_eq!(logged(&w), ["add pos"]);
}

#[test]
fn observers_hear_the_marker_arrive_and_leave() {
    fn added(on: On<Add<Disabled>>, mut log: ResMut<Log>) {
        let _ = on;
        log.0.push("disabled".into());
    }
    fn removed(on: On<Remove<Disabled>>, mut log: ResMut<Log>) {
        let _ = on;
        log.0.push("enabled".into());
    }
    fn inherited(on: On<Add<InheritedDisabled>>, mut log: ResMut<Log>) {
        let _ = on;
        log.0.push("inherited".into());
    }
    let mut w = world_with_log();
    w.enable_hierarchy();
    w.add_observer(added);
    w.add_observer(removed);
    w.add_observer(inherited);
    let a = w.spawn();
    let _b = w.spawn_child(a).unwrap();
    w.set_disabled(a, true);
    w.set_disabled(a, false);
    assert_eq!(logged(&w), ["disabled", "inherited", "enabled"]);
}

#[test]
#[should_panic]
fn a_user_hook_on_disabled_makes_enable_disabling_refuse() {
    fn mine(_: &mut DeferredWorld<'_>, _: HookContext) {}
    let mut w = World::new();
    w.register_component_hooks::<Disabled>().on_add(mine);
    w.enable_disabling();
}

// ── the cost model ────────────────────────────────────────────────────────

#[test]
fn the_shell_fast_path_is_taken_until_something_is_disabled() {
    let mut w = World::new();
    let e = w.spawn();
    w.insert(e, Mood(1));
    assert!(!w.archetypes.any_hidden());
    assert_eq!(w.query::<Mood>().count(), 1);
    w.set_disabled(e, true);
    assert!(w.archetypes.any_hidden());
    assert_eq!(w.query::<Mood>().count(), 0);
    w.set_disabled(e, false);
    assert!(
        w.archetypes.any_hidden(),
        "archetypes are never removed, so the flag stays"
    );
    assert_eq!(w.query::<Mood>().count(), 1);
}

#[test]
fn the_hide_mask_of_each_archetype_matches_its_signature() {
    let s = scene();
    for e in [s.on, s.plain] {
        assert!(!s.w.archetypes.is_hidden(e));
    }
    for e in [s.off, s.kid, s.deep] {
        assert!(s.w.archetypes.is_hidden(e));
    }
}

// ── a seeded random run against a model ───────────────────────────────────

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Spawns, links, unlinks, disables, enables and despawns at random, and
/// after every step compares the markers and every query family with the
/// state recomputed from the hierarchy.
fn random_run(seed: u64, steps: usize, opt_in_first: bool) {
    let mut rng = Rng(seed | 1);
    let mut w = World::new();
    w.enable_hierarchy();
    if opt_in_first {
        w.enable_disabling();
    }
    let mut pool: Vec<Entity> = Vec::new();
    for step in 0..steps {
        let alive: Vec<Entity> = pool.iter().copied().filter(|&e| w.is_alive(e)).collect();
        let pick = |rng: &mut Rng| alive[rng.below(alive.len())];
        match rng.below(8) {
            0 | 1 => {
                let e = w.spawn();
                w.insert_static(e, Pos(step as i32));
                w.insert(e, Mood(1));
                pool.push(e);
            }
            2 if !alive.is_empty() => {
                let p = pick(&mut rng);
                let e = w.spawn_child(p).unwrap();
                w.insert_static(e, Pos(step as i32));
                w.insert(e, Mood(1));
                pool.push(e);
            }
            3 if alive.len() > 1 => {
                let (c, p) = (pick(&mut rng), pick(&mut rng));
                let _ = w.set_parent(c, p); // refused for a loop or itself
            }
            4 if !alive.is_empty() => {
                let c = pick(&mut rng);
                w.remove_parent(c);
            }
            5 | 6 if !alive.is_empty() => {
                let e = pick(&mut rng);
                let on = rng.below(2) == 0;
                w.set_disabled(e, on);
            }
            7 if alive.len() > 3 => {
                let e = pick(&mut rng);
                w.despawn(e);
            }
            _ => {}
        }
        assert_invariant(&w);
        let visible: Vec<Entity> = sorted(
            w.entities()
                .filter(|&e| w.has_static::<Pos>(e) && !w.is_effectively_disabled(e)),
        );
        assert_eq!(
            sorted(w.query_static::<Pos>().map(|(e, _)| e)),
            visible,
            "seed {seed} step {step}: query_static"
        );
        assert_eq!(
            sorted(w.query_data::<(Entity, &Pos)>().map(|(e, _)| e)),
            visible,
            "seed {seed} step {step}: query_data"
        );
        assert_eq!(
            sorted(w.query::<Mood>().map(|(e, _)| e)),
            visible,
            "seed {seed} step {step}: query (Shell)"
        );
        let all: Vec<Entity> = sorted(w.entities().filter(|&e| w.has_static::<Pos>(e)));
        assert_eq!(
            sorted(
                w.query_data_filtered::<Entity, IncludeDisabled>()
                    .filter(|&e| w.has_static::<Pos>(e))
            ),
            all,
            "seed {seed} step {step}: IncludeDisabled"
        );
        let own: Vec<Entity> = sorted(w.entities().filter(|&e| w.has_static::<Disabled>(e)));
        assert_eq!(
            sorted(w.query_data_filtered::<Entity, With<Disabled>>()),
            own,
            "seed {seed} step {step}: With<Disabled>"
        );
    }
}

#[test]
fn a_random_run_agrees_with_the_model_when_opted_in_first() {
    for seed in 1..=40 {
        random_run(seed * 7919, 250, true);
    }
}

#[test]
fn a_random_run_agrees_with_the_model_when_opting_in_lazily() {
    for seed in 1..=40 {
        random_run(seed * 104_729, 250, false);
    }
}
