# mid-ecs relationships

## Overview

General relationships for `mid-ecs`: a `Relationship` component on a *source*
entity that points at one *target* entity, and a `RelationshipTarget` component on
the target that lists its sources in the order they were added. The relationship
is the source of truth; component hooks keep the list in step, remove an empty
list, and take out a link that is invalid. `ChildOf` and `Children` (the
hierarchy, `docs/mid-ecs-hierarchy.md`) are one implementation of the pair.

This is gap 8 of `docs/research-ecs-comparison.md`. The decisions came from the
maintainer, asked rather than assumed: a one-to-many pair like Bevy's, `ChildOf`
as one implementation of it, and the cycle check opt-in. Source:
`crates/mid-ecs/src/relationship.rs`, with the hierarchy's impls in
`hierarchy.rs` and two `EntityCommands` methods in `commands.rs`. The design
follows Bevy's `relationship/mod.rs` (0.19.1, read from the registry source),
adapted to mid-ecs's hook system and its plain components.

## Decisions

- **One-to-many, `Vec` only.** A source points at at most one target; a target
  is pointed at by many sources, kept in a `Vec<Entity>`. Bevy's other source
  collections (sets, a single entity for one-to-one, small vectors) are not
  built: the maintainer chose one-to-many, and a `Vec` is what the hierarchy
  needs.
- **Three per-relationship choices, all `const`s, all off by default.**
  - `Relationship::ACYCLIC`: refuse a link that would make a source its own
    ancestor. **Opt-in, as chosen.** `ChildOf` turns it on. A relationship that
    leaves it off pays no walk up the chain per link. Bevy's hooks check only
    for a self reference (`ALLOW_SELF_REFERENTIAL`); this is stronger for a
    relationship that asks for it.
  - `Relationship::ALLOW_SELF_REFERENTIAL`: a source may point at itself. Cannot
    be combined with `ACYCLIC` (a self link is the shortest loop):
    `enable_relationship` panics.
  - `RelationshipTarget::LINKED_SPAWN`: despawning the target despawns its
    sources, and theirs in turn. `Children` turns it on. Without it the sources
    lose the relationship and stay alive, so nothing keeps pointing at a dead
    entity.
- **Hooks are opt-in per world**, like the hierarchy's were.
  `World::enable_relationship::<R>()` registers them and is idempotent per type;
  `World::relate` calls it itself; `enable_hierarchy` is `enable_relationship::<ChildOf>`
  behind a cached flag, so `set_parent` does not pay a type lookup. A world that
  enables nothing pays nothing on structural changes. Hooks are one per kind per
  component (`docs/mid-ecs.md`, "Component hooks"), so enabling a relationship
  whose component already has an `on_insert` or `on_discard` hook panics rather
  than overwriting it. Not measured: the cost once hooks exist.
- **Both components live in the Archetype Core.** The hooks read nothing else, so
  a relationship inserted through the Sparse Shell is taken out again. The cost,
  as for the hierarchy: `insert_static` never overwrites, so moving a source is a
  removal and an insert, and any field other than the entity is rebuilt by
  `Relationship::from_entity` (a test pins this).
- **`Internal`, a token only the crate can make.** `RelationshipTarget`'s two
  methods that change a list (`sources_mut`, `from_sources`) take one. An
  implementor writes them but cannot call them, so a target cannot be built or
  edited by hand. This keeps an earlier hierarchy guarantee ("`Children` has no
  public constructor, so it cannot be inserted by hand") true under a public
  trait. Bevy's equivalents are `collection_mut_risky` and `from_collection_risky`,
  which are public and rely on the name as the warning. A doctest shows the
  constructor is private (`compile_fail`, checked to fail for that reason:
  E0423).
- **Names.** `get`/`from_entity` where Bevy has `get`/`from`; `sources`,
  `sources_mut`, `from_sources` for its collection methods. The relationship traits
  have no `Component` supertrait, because mid-ecs components are plain types
  (`T: 'static`); they require `Send + Sync`.
- **Traversal terminates whatever the relationship.** `iter_ancestors` and
  `iter_descendants` keep a visited set when the relationship is not `ACYCLIC`,
  yield each entity once, and never yield the start. For an acyclic one there is
  no set and no cost. The 2^20-level bound the hierarchy had still applies to a
  walk up. `Ancestors` and `Descendants` are now generic with the hierarchy's
  types as defaults (`Ancestors<'w, R = ChildOf>`), so existing names still work.
- **Linked despawn is one command per subtree**, as before (a chain deeper than
  the hook-command loop's 1,000 rounds must not panic; a test despawns a
  2,500-deep chain through a generic relationship). For a relationship that is not
  acyclic the walk keeps a visited set, so a loop of linked entities despawns and
  ends.
- **Hook commands re-check before acting.** Four of them, each pinned by a test:
  the link command confirms the source still points at the target; the
  invalid-insert command removes the relationship only if it still points at the
  target it was queued for; the detach command (target list lost) skips a source
  another hook moved in the same flush; and the subtree despawn skips a root that
  was moved. Without these, two hooks acting in one flush could undo each other.
- **`despawn_related` and `clear_related`** are the generic `despawn_children` and
  `clear_children`. `despawn_related` works on a target that is not linked too, and
  returns how many entities it despawned, not counting the target. One exception,
  by the nature of a *linked* loop: if the target is itself owned by one of its
  sources, despawning that source despawns the target with it. Without
  `LINKED_SPAWN` the target always survives (a test), and an acyclic relationship
  has no loop.
- **Errors.** `RelationshipError` (`NotAlive`, `SelfReferential`, `Cycle`).
  `HierarchyError` is unchanged and converts from it (`SelfReferential` is
  `SelfParent`; `Cycle`'s `source` and `target` are `child` and `parent`), so
  nothing that matched on it, including the C mapping, changes.
- **No C API for custom relationships.** They are Rust types; the C surface stays
  the hierarchy's (`docs/mid-ecs-hierarchy.md`). `ChildOf`'s C functions run on
  the same hooks.

## API

On `World`: `enable_relationship::<R>`, `relate::<R>(source, target)` (moves the
source if it points elsewhere; same target keeps its place), `unrelate::<R>`,
`relation_target::<R>(source)`, `relation_sources::<T>(target)`,
`iter_ancestors::<R>`, `iter_descendants::<T>`, `root_ancestor::<R>`,
`clear_related::<T>`, `despawn_related::<T>`.

On `EntityCommands`: `relate::<R>(target)` and `unrelate::<R>()`. The target can be
a queued spawn's real id (`commands.spawn().id()`, since the reserved-id work in
`docs/mid-ecs.md`, "`entity_alloc.rs`"). Refused links do nothing, like every
other command.

Types: `Relationship`, `RelationshipTarget`, `RelationshipError`, `Internal`
(exported from the crate root), `Ancestors`, `Descendants`.

A complete example is the module's doctest (`Follows` and `Followers`).

## Modules

### `relationship.rs`

The two traits, the hooks (`relationship_on_insert`, `relationship_on_discard`,
`target_on_discard`, `target_on_despawn`, all generic functions: a hook is a plain
`fn` pointer, and a generic function instantiated per type is one), `despawn_linked`,
the `World` methods above, and the two iterators. `World` gained one field, the set
of enabled relationships (`TypeIdMap<()>`).

### `hierarchy.rs` (changed)

`impl Relationship for ChildOf` (`ACYCLIC`) and `impl RelationshipTarget for
Children` (`LINKED_SPAWN`); the hierarchy's hooks, `reaches`, `despawn_subtrees` and the
two iterators are gone, and the `World` hierarchy methods are thin wrappers over the
generic ones. `HierarchyError` stays. Its 41 tests pass; the only edit to them is one import in the test module.

### `commands.rs` (additions)

`EntityCommands::relate` and `unrelate`.

## Tests

32 in `relationship.rs`. Five relationship pairs defined by a macro cover the useful
combinations of the choices: plain (`Follows`), acyclic (`Needs`), linked (`OwnedBy`),
self-referential (`Likes`), and acyclic plus linked like the hierarchy (`In`). Two more
types exist for one test each: a contradictory pair (`Bad`) and one with a field besides
the entity (`Slotted`).
- **Behaviour:** both components follow each other; enabling twice; a raw insert is
  followed only after enabling; moving a source, the same target again, `unrelate`;
  extra fields rebuilt on a move; refusals change nothing; self reference allowed only
  when asked for; loops allowed without the opt-in and refused with it, at any depth;
  invalid raw inserts and a Sparse Shell insert taken out again; the contradictory
  choices and a clashing hook both panic; despawning an unlinked target, a source, a
  linked target and its subtree, a loop of linked entities, a 2,500-deep linked chain;
  removing the target component by hand; `despawn_related` (also in a loop) and
  `clear_related`; two relationships on the same entities not interfering; traversals;
  `Commands::relate`/`unrelate` including to a queued spawn's id, and a refused one
  doing nothing.
- **Same-flush interference (2):** a source moved by another hook is not detached by
  its old target's removal (tried with the other hook first and last), and an
  invalid insert does not take out a link made since.
- **A random history** (8 seeds, 500 steps each) for each of the five pairs, and for
  `ChildOf`, compared with an independent model after every step: liveness, target,
  sources, and both traversals for every entity, plus the structural invariants. It
  counts what it reached and fails if it did not reach enough. Calibration run, per
  pair (links / re-targetings / loops formed / loops refused / cascading despawns /
  detaches by despawn / invalid raw inserts):
  plain 1,358 / 684 / 240 / 0 / 0 / 97 / 33; acyclic 1,230 / 601 / 0 / 108 / 0 / 96 / 57;
  linked 1,311 / 607 / 173 / 0 / 56 / 0 / 39 (and the target taken by its own source 12
  times); self-referential 1,490 / 796 / 360 / 0 / 0 / 107 / 14; `In` and `ChildOf`
  1,223 / 561 / 0 / 98 / 53 / 0 / 62, identical, as they must be: the hierarchy
  behaves exactly like a custom relationship with the same choices.

## Not built yet

- Source collections other than `Vec`: sets, one-to-one, many-to-many.
- Observer propagation along a relationship other than `ChildOf` (Bevy's `Traversal`).
  `Event::PROPAGATE` still follows `ChildOf` only.
- A `Commands` method for `despawn_related` and `clear_related`; `with_related`-style
  spawning of sources under a queued target for a custom relationship (the hierarchy
  has `with_children`).
- A plugin form (`mid-app`) of `enable_relationship`: `App` users call it on the
  world.
- Query-side helpers for traversal; a C API.
- Whether a relationship should be allowed to turn `ACYCLIC` on after links exist.
  The const is per type, so this cannot happen.

## Verification status

All numbers from the sandbox (rustc 1.97.0), not CI. Nothing here has run in CI yet.

- 1,259 lib tests (1,299 with all features), 42 doctests (43 with all features), 0
  failures. 32 of the lib tests are new; the existing 1,227 pass unchanged, including
  the 41 hierarchy tests, the C API tests, observers and transforms, all now running
  on the generic hooks.
- mid-app, mid-editor, mid-editor-ffi, mid-reflect, headless-server, mid-platform and
  the `ecs-vs-bevy-ecs` bench crate compile against it.
- **Mutation testing: 21 mutants, all caught in the end.** Two survived the first run
  and each got a test (the two same-flush tests above). The 19 caught at once include
  one that made the walk lose its visited set, caught by the test hanging (the harness
  kills it at 150 seconds, so "caught" there means "timed out"). The mutants: the
  acyclic check dropped, reversed and walked the wrong way; the self check dropped;
  the link command and the detach command not re-checking; the empty list kept; an
  unlinked despawn not detaching; no visited set for loops; a moved root not skipped;
  a same-target relate not a no-op; the linked hook registered for the wrong case;
  the contradictory-choices assert removed; the start included in a traversal (twice);
  a Sparse Shell copy kept; an invalid insert removing a link made since;
  `despawn_related` taking its target; the idempotence guard removed; the two
  `HierarchyError` conversions swapped; `Commands::relate` ignoring its target.
- **Timing (sandbox, release build, noisy).** A hierarchy of 20,000 entities
  (100 parents of 200), the old hierarchy code against this, three alternating rounds,
  best of nine: build 4,127 / 4,111 / 4,200 µs against 4,188 / 4,199 / 4,241;
  `set_parent` on every child 8,204 / 8,236 / 8,365 against 8,418 / 8,385 / 8,544;
  `descendants` x20 1,964 / 1,964 / 1,973 against 1,941 / 1,951 / 1,965; `ancestors`
  x200 on a 1,000-deep chain 3,536 / 3,523 / 3,543 against 3,333 / 3,320 / 3,329;
  despawning the tree 1,708 / 1,768 / 1,817 against 1,746 / 1,771 / 1,712;
  `despawn_children` 1,707 / 1,729 / 1,713 against 1,731 / 1,770 / 1,737. Everything
  is within about 2% except `ancestors`, about 6% faster; `set_parent` may be 1-2%
  slower, within the round-to-round spread. This is the hierarchy only: no
  benchmark of a custom relationship exists, and the `ecs-vs-bevy-ecs` hierarchy
  groups were not run (they have never run in CI, see `docs/ecs-vs-bevy-ecs.md`).
- The C smoke test (309 `ok:` lines, the program as of the reserved-ids work; no C
  surface changed here) was rebuilt and run against this tree: it passes with `gcc -Wall -Wextra` (no warnings) against both
  the shared and the static library, and under valgrind (`--leak-check=full`) with no
  errors and no leaks. It exercises the hierarchy through the generic hooks.

## Fixes and Problems

### The first random run found a wrong count

`despawn_related` returned 1 where two entities died, in a linked relationship with a
loop. Despawning one entity of the loop despawned a later one through its own linked
despawn, and the call for the later one then returned `false`, so adding up the
results undercounted. Fixed: for a relationship that is not acyclic the count is taken
afterwards (how many of the walked entities are gone); for an acyclic one adding up the
results is exact, and the extra pass is skipped (it cost about 3% on `despawn_children`
in the timing above before the skip).

### The model was wrong about a loop, not the code

The next failure was an entity the code had despawned and the model had kept: in a
linked loop, `despawn_related(a)` despawns a source `x` that owns `a`, and despawning
`x` despawns everything `x` owns, `a` included. That is what linked means. The model
protected the target; the code was right. Fixed in the model, documented as the
exception above, and the test now counts that it reached the case (12 times).

### Two mutants survived the hand-written tests

The detach command's check (the source still points at this target) and the
invalid-insert command's check (the relationship still points at the target it was
queued for) were each unreachable with one hook alone. Both need a second hook acting
in the same flush, ordered before the relationship's own. The tests build that with a
component whose hook moves a source, and try it with that component first and last on
the entity, because which hook fires first decides which command runs first.
