// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs-toggle.md, section "Queries: `archetype/toggle_match.rs`"
// ============================================================================
//! Which rows of which archetypes a typed query visits when some toggleable
//! component is switched off (gap 6b).
//!
//! A query picks its archetypes once, when it is created. Before toggles an
//! archetype was either in or out, decided from its signature alone. A
//! toggled-off component makes the answer depend on the row: `T` is in the
//! signature, yet the entity behaves as if it lacked `T`. This file turns the
//! old list of archetype ids into a list of [`Seg`]s, an archetype plus the
//! range of its rows the query visits:
//!
//! - **Nothing is off** (the usual case, and every world that never toggles):
//!   the list holds one whole-archetype `Seg` per matching archetype, chosen
//!   by exactly the test that chose it before. The iterators' per-row loops
//!   are the ones they always were; the only difference is the range read
//!   once per archetype when it is entered.
//! - **A component the query mentions is off somewhere in an archetype:**
//!   that archetype is evaluated row by row, with the same filter code and a
//!   presence test that says "has `T`" only for a row whose `T` is on, and
//!   its visited rows become one `Seg` per run of consecutive rows. Only an
//!   archetype with an off bit for a mentioned id takes this path; the cost is
//!   one pass over its rows when the query is created, never per `next()`.
//!
//! A component is *mentioned* when it is a required term of the query or the
//! target of a `With`/`Without` in its filter. `IncludeToggled<T>` takes `T`
//! out of the mentioned set: its off rows count as having `T`.
//!
//! Child module of `archetype`, not a sibling: `Archetype` and `Table` are
//! private there.

use std::any::TypeId;

use super::{ArchetypeId, Archetypes};
use crate::component::ComponentId;
use crate::filter::QueryFilter;

/// One archetype and the rows of it a query visits: `start..end`, with
/// `end == Seg::WHOLE` meaning "to the end of the table".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Seg {
    pub(crate) id: ArchetypeId,
    pub(crate) start: u32,
    pub(crate) end: u32,
}

impl Seg {
    /// The `end` of a segment that runs to the end of its table.
    pub(crate) const WHOLE: u32 = u32::MAX;

    /// Every row of `id`.
    #[inline]
    pub(crate) fn whole(id: ArchetypeId) -> Self {
        Self {
            id,
            start: 0,
            end: Self::WHOLE,
        }
    }

    /// Whether this is a whole archetype.
    #[inline]
    pub(crate) fn is_whole(&self) -> bool {
        self.start == 0 && self.end == Self::WHOLE
    }

    /// The row range this segment covers in a table of `len` rows. Only the
    /// tests read a segment this way; the iterators clamp inline.
    #[cfg(test)]
    #[inline]
    pub(crate) fn rows(&self, len: usize) -> std::ops::Range<usize> {
        let end = (self.end as usize).min(len);
        (self.start as usize).min(end)..end
    }
}

impl Archetypes {
    /// Every archetype (as [`Seg`]s) whose signature contains all of
    /// `required` *and* satisfies filter `F`, in dense archetype order, with
    /// the rows a toggled-off component rules out left out. One pass over
    /// the archetypes, plus one pass over the rows of each archetype that
    /// holds an off bit for a component the query mentions.
    pub(super) fn matched_filtered<F: QueryFilter>(&self, required: &[ComponentId]) -> Vec<Seg> {
        let state = F::get_state(&|type_id| self.component_ids.get(&type_id).copied());
        // The default-skip bits this filter names or lifts (`disabled.rs`).
        let lifted = F::lifted();
        if !self.any_off {
            return self
                .archetypes
                .iter()
                .filter_map(|(id, archetype)| {
                    let signature = &archetype.component_ids;
                    let keep = archetype.hide_mask & !lifted == 0
                        && required.iter().all(|c| signature.contains(c))
                        && F::matches_component_set(&state, &|c| signature.contains(&c));
                    keep.then(|| Seg::whole(id))
                })
                .collect();
        }

        let mut mentioned: Vec<ComponentId> = required.to_vec();
        F::collect_ids(&state, &mut mentioned);
        let mut lifted_toggles: Vec<TypeId> = Vec::new();
        F::collect_lifted_toggles(&state, &mut lifted_toggles);

        let mut out = Vec::new();
        for (id, archetype) in self.archetypes.iter() {
            if archetype.hide_mask & !lifted != 0 {
                continue;
            }
            let signature = &archetype.component_ids;
            let table = &archetype.table;
            // The components whose off bits can change this archetype's
            // answer: mentioned, present, not lifted, and off somewhere.
            let active: Vec<ComponentId> = if table.has_off_rows() {
                mentioned
                    .iter()
                    .copied()
                    .filter(|c| {
                        signature.contains(c)
                            && !self
                                .type_id_of(*c)
                                .is_some_and(|type_id| lifted_toggles.contains(&type_id))
                            && table.off_count(*c) > 0
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if active.is_empty() {
                let keep = required.iter().all(|c| signature.contains(c))
                    && F::matches_component_set(&state, &|c| signature.contains(&c));
                if keep {
                    out.push(Seg::whole(id));
                }
                continue;
            }
            if !required.iter().all(|c| signature.contains(c)) {
                continue;
            }
            let mut start: Option<usize> = None;
            let len = table.len();
            for row in 0..len {
                let present = |c: ComponentId| {
                    signature.contains(&c) && !(active.contains(&c) && table.is_off(c, row))
                };
                let keep = required.iter().all(|&c| present(c))
                    && F::matches_component_set(&state, &present);
                match (keep, start) {
                    (true, None) => start = Some(row),
                    (false, Some(s)) => {
                        out.push(Seg {
                            id,
                            start: s as u32,
                            end: row as u32,
                        });
                        start = None;
                    }
                    _ => {}
                }
            }
            if let Some(s) = start {
                out.push(Seg {
                    id,
                    start: s as u32,
                    end: len as u32,
                });
            }
        }
        out
    }

    /// The segments of an unfiltered query over `id`: every visible
    /// archetype holding it. With nothing switched off this is the list the
    /// query always had, one whole segment per archetype.
    pub(super) fn matched_one(&self, id: ComponentId) -> Vec<Seg> {
        if self.any_off {
            return self.matched_filtered::<()>(&[id]);
        }
        self.archetypes_visible_with(id).map(Seg::whole).collect()
    }

    /// [`Self::matched_one`] for a query over two components.
    pub(super) fn matched_two(&self, a: ComponentId, b: ComponentId) -> Vec<Seg> {
        if self.any_off {
            return self.matched_filtered::<()>(&[a, b]);
        }
        self.archetypes_visible_with(a)
            .filter(|&archetype_id| {
                self.archetypes
                    .get(archetype_id)
                    .is_some_and(|archetype| archetype.component_ids.contains(&b))
            })
            .map(Seg::whole)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_whole_segment_covers_the_table() {
        let seg = Seg::whole(ArchetypeId::from_u32(3));
        assert!(seg.is_whole());
        assert_eq!(seg.rows(0), 0..0);
        assert_eq!(seg.rows(7), 0..7);
    }

    #[test]
    fn a_data_query_cuts_only_the_archetypes_that_have_an_off_row() {
        #[derive(Clone, Copy)]
        struct Hp(#[allow(dead_code)] u32);
        #[derive(Clone, Copy)]
        struct Shield(#[allow(dead_code)] u32);
        struct Marker;
        let mut world = crate::World::new();
        world.register_toggleable::<Shield>().unwrap();
        let mut first = Vec::new();
        for i in 0..3 {
            let e = world.spawn();
            world.insert_static(e, Hp(i));
            world.insert_static(e, Shield(i));
            first.push(e);
        }
        for i in 0..2 {
            let e = world.spawn();
            world.insert_static(e, Hp(i));
            world.insert_static(e, Shield(i));
            world.insert_static(e, Marker);
        }
        world
            .set_component_enabled::<Shield>(first[1], false)
            .unwrap();
        let shield = world.archetypes.component_id::<Shield>();
        let matched: Vec<ArchetypeId> = world.archetypes.archetypes_visible_with(shield).collect();
        assert_eq!(matched.len(), 2);
        let cut = world
            .archetypes
            .data_segments(matched.clone(), &[shield], false);
        let of = |id: ArchetypeId| cut.iter().filter(|seg| seg.id == id).collect::<Vec<_>>();
        let (with_off, plain) = if of(matched[0]).len() == 2 {
            (matched[0], matched[1])
        } else {
            (matched[1], matched[0])
        };
        assert_eq!(
            of(with_off)
                .iter()
                .map(|s| (s.start, s.end))
                .collect::<Vec<_>>(),
            vec![(0, 1), (2, 3)]
        );
        assert_eq!(of(plain).len(), 1);
        assert!(of(plain)[0].is_whole(), "no off row, so no per-row cut");
        // when the rows are selected by a filter instead, nothing is cut
        let uncut = world.archetypes.data_segments(matched, &[shield], true);
        assert!(uncut.iter().all(Seg::is_whole) && uncut.len() == 2);
    }

    #[test]
    fn a_partial_segment_is_clamped_to_the_table() {
        let seg = Seg {
            id: ArchetypeId::from_u32(1),
            start: 2,
            end: 5,
        };
        assert!(!seg.is_whole());
        assert_eq!(seg.rows(10), 2..5);
        assert_eq!(seg.rows(4), 2..4);
        assert_eq!(seg.rows(1), 1..1);
    }
}
