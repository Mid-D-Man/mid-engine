// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "editor/prefab_view.rs"
// ============================================================================
//! Prefabs in the editor: making one of the selection, the list on the project
//! tab, placing, copying and deleting, what can be done with a placed one, and
//! what a host calls.

use std::any::TypeId;

use mid_ecs::Entity;
use mid_prefab::{ApplyTo, PrefabError, Scope, Unpack};
use mid_ui::{LazyRows, NodeId, ScrollState};

use super::{Action, Editor, Tab, Ui, DIM, PRESSED, ROW_INSET, ROW_PRESS_DELAY, ROW_RADIUS, TEXT};
use crate::camera::Area;
use crate::prefabs::{HostRequest, Shelf};

/// Where a prefab placed under an entity goes, in that entity's space.
const CHILD_AT: [f32; 3] = [0.0, 1.5, 0.0];

/// The height of a row of the list and of the buttons on it, in UI units.
const PREFAB_ROW: f32 = 44.0;
const PREFAB_BUTTON: f32 = 36.0;

/// Which of an instance's changes a button is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum About {
    /// All of the instance.
    Instance,
    /// One entity.
    Entity,
    /// One component of one entity.
    Component(TypeId),
}

/// What the project tab shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ProjectView {
    /// The widgets the editor is built with.
    Widgets,
    /// The prefabs.
    Prefabs,
    /// The scene's file.
    Scene,
}

impl ProjectView {
    pub(super) const ALL: [ProjectView; 3] = [
        ProjectView::Widgets,
        ProjectView::Prefabs,
        ProjectView::Scene,
    ];

    pub(super) fn label(self) -> &'static str {
        match self {
            ProjectView::Widgets => "WIDGETS",
            ProjectView::Prefabs => "PREFABS",
            ProjectView::Scene => "SCENE",
        }
    }
}

impl Editor {
    /// Takes in a prefab file the host holds, `file` being its plain name. A
    /// host calls this for each of its `.mdix` files when the editor starts.
    /// `false` if it could not be read; the console says why, and the file is
    /// never written over.
    pub fn load_prefab(&mut self, file: &str, text: &str) -> bool {
        match self.shelf.load(file, text) {
            Ok(name) => {
                self.project = ProjectView::Prefabs;
                self.log(format!("loaded prefab {name}"));
                true
            }
            Err(e) => {
                self.log(format!("{file}: {e}"));
                false
            }
        }
    }

    /// A host's prefab file that it cannot read: the editor never writes over
    /// it.
    pub fn leave_prefab_file(&mut self, file: &str) {
        self.shelf.leave_alone(file);
        self.log(format!("{file}: left alone, it cannot be read"));
    }

    /// The oldest thing the editor wants done that the host has not taken. A
    /// host takes them all after each frame and does them in order.
    pub fn next_request(&mut self) -> Option<HostRequest> {
        self.shelf
            .next_request()
            .or_else(|| self.level.next_request())
    }

    /// The prefabs the editor holds.
    pub fn prefabs(&self) -> &Shelf {
        &self.shelf
    }

    /// Opens a menu of `items` beside the button that was tapped.
    fn choose(&mut self, items: Vec<(String, Action)>) {
        self.choices = Some(items);
    }

    /// Makes a prefab of `entity`, asking first whether to keep links if
    /// something under it was placed from a prefab.
    pub(super) fn ask_make_prefab(&mut self, entity: Entity) {
        if !self.world.world().is_alive(entity) {
            return;
        }
        if !self.world.holds_prefab(entity) {
            self.make_prefab(entity, false);
            return;
        }
        self.choose(vec![
            ("Keep links".to_string(), Action::MakePrefabAs(entity, true)),
            (
                "Copy everything in".to_string(),
                Action::MakePrefabAs(entity, false),
            ),
        ]);
    }

    /// Keeps `entity` and what is under it as a new prefab, named after it,
    /// and shows it in the list.
    pub(super) fn make_prefab(&mut self, entity: Entity, keep_links: bool) {
        if !self.world.world().is_alive(entity) {
            return;
        }
        let name = self.shelf.free_name(&self.world.name_of(entity));
        let links = keep_links.then(|| self.shelf.library());
        let captured = self.world.capture_prefab(entity, &name, links);
        let made =
            captured.and_then(|(prefab, left_out)| self.shelf.keep(prefab).map(|()| left_out));
        match made {
            Ok(left_out) => {
                let mut line = format!("made prefab {name}");
                if left_out > 0 {
                    line.push_str(&format!(" ({left_out} components left out)"));
                }
                self.log(line);
                self.tab = Tab::Project;
                self.project = ProjectView::Prefabs;
                self.scroll.scroll_to(0.0);
                self.reveal_prefab = self.shelf.key_of(&name);
            }
            Err(e) => self.log(format!("cannot make a prefab: {e}")),
        }
    }

    /// Places a copy of the prefab `key` stands for and selects it: under the
    /// selection (`child`), or in front of the camera.
    pub(super) fn place_prefab(&mut self, key: u32, child: bool) {
        let Some(name) = self.shelf.name_of(key).map(str::to_string) else {
            return;
        };
        let Some(prefab) = self.shelf.get(&name) else {
            return;
        };
        let parent = self.selected.filter(|e| self.world.world().is_alive(*e));
        let parent = parent.filter(|_| child);
        if child && parent.is_none() {
            return;
        }
        let at = if child {
            CHILD_AT
        } else {
            let at = self.viewport.orbit.target;
            [at[0], at[1] + 2.0, at[2]]
        };
        let library = self.shelf.library();
        match self.world.spawn_prefab(library, prefab, parent, at) {
            Ok(spawned) => {
                self.selected = Some(spawned.root);
                self.reveal = Some(spawned.root);
                let line = format!("placed {}", self.world.name_of(spawned.root));
                self.log(line);
                for (node, why) in spawned.skipped {
                    self.log(format!("{node}: {why}"));
                }
                for stale in spawned.stale {
                    self.log(stale.to_string());
                }
            }
            Err(e) => {
                let line = format!("cannot place {name}: {e}");
                self.log(line);
            }
        }
    }

    /// What can be done with the instance `entity` is part of.
    pub(super) fn prefab_menu(&mut self, entity: Entity) {
        if mid_prefab::instance_root(self.world.world(), entity).is_none() {
            return;
        }
        let items = [
            ("Revert entity", Action::Revert(entity, About::Entity)),
            ("Apply entity", Action::AskApply(entity, About::Entity)),
            ("Revert all", Action::Revert(entity, About::Instance)),
            ("Apply all", Action::AskApply(entity, About::Instance)),
            ("Save as variant", Action::SaveVariant(entity)),
            ("Unpack", Action::Unpack(entity, Unpack::OneLevel)),
            (
                "Unpack completely",
                Action::Unpack(entity, Unpack::Completely),
            ),
        ];
        let items = items.map(|(label, action)| (label.to_string(), action));
        self.choose(items.to_vec());
    }

    /// What can be done with one changed component.
    pub(super) fn component_menu(&mut self, entity: Entity, component: TypeId) {
        let Some(name) = self.world.component_name(component) else {
            return;
        };
        let short = name.rsplit("::").next().unwrap_or(&name);
        let about = About::Component(component);
        self.choose(vec![
            (format!("Revert {short}"), Action::Revert(entity, about)),
            (format!("Apply {short}"), Action::AskApply(entity, about)),
        ]);
    }

    fn scope(&self, entity: Entity, about: About) -> Option<Scope> {
        Some(match about {
            About::Instance => Scope::Instance,
            About::Entity => Scope::Entity(entity),
            About::Component(id) => Scope::Component(entity, self.world.component_name(id)?),
        })
    }

    pub(super) fn revert_prefab(&mut self, entity: Entity, about: About) {
        let Some(scope) = self.scope(entity, about) else {
            return;
        };
        let name = self.world.name_of(entity);
        let reverted = self
            .world
            .change_prefabs(|world| mid_prefab::revert(world, entity, &scope));
        match reverted {
            Ok(0) => self.log("nothing to revert".to_string()),
            Ok(n) => self.log(format!("reverted {n} on {name}")),
            Err(e) => self.log(format!("cannot revert: {e}")),
        }
    }

    /// Writes the changes into the one prefab they can go to, or asks which.
    pub(super) fn ask_apply(&mut self, entity: Entity, about: About) {
        let Some(scope) = self.scope(entity, about) else {
            return;
        };
        let library = self.shelf.library();
        let targets = match library.apply_targets(self.world.world(), entity, &scope) {
            Ok(targets) => targets,
            Err(e) => return self.log(format!("cannot apply: {e}")),
        };
        match targets.as_slice() {
            [] => self.log("nothing to apply".to_string()),
            [_] => {
                self.targets = targets;
                self.apply_to(entity, about, 0);
            }
            _ => {
                let own = mid_prefab::changes(self.world.world(), entity)
                    .map(|c| c.prefab)
                    .unwrap_or_default();
                let base = library
                    .get(&own)
                    .and_then(|p| p.base.as_ref())
                    .map(|b| b.name.clone())
                    .unwrap_or_default();
                let items = targets
                    .iter()
                    .enumerate()
                    .map(|(i, to)| {
                        let label = match to {
                            ApplyTo::Own => format!("Into {own}"),
                            ApplyTo::Base => format!("Into base {base}"),
                            ApplyTo::Nested(at) => format!("Into nested {at}"),
                        };
                        (label, Action::Apply(entity, about, i))
                    })
                    .collect();
                self.targets = targets;
                self.choose(items);
            }
        }
    }

    /// Writes the changes into the target `index` of the last
    /// [`Self::ask_apply`].
    pub(super) fn apply_to(&mut self, entity: Entity, about: About, index: usize) {
        let (Some(scope), Some(to)) = (self.scope(entity, about), self.targets.get(index).cloned())
        else {
            return;
        };
        let world = &mut self.world;
        let applied = self.shelf.edit(|library| {
            world.change_prefabs(|world| library.apply(world, entity, &scope, &to))
        });
        match applied {
            Ok(0) => self.log("nothing to apply".to_string()),
            Ok(n) => self.log(format!("applied {n}")),
            Err(e) => self.log(format!("cannot apply: {e}")),
        }
    }

    /// Saves the instance `entity` is part of as a variant under a free name.
    pub(super) fn save_variant(&mut self, entity: Entity) {
        let prefab = match mid_prefab::changes(self.world.world(), entity) {
            Ok(changes) => changes.prefab,
            Err(e) => return self.log(format!("cannot save a variant: {e}")),
        };
        let name = self.shelf.free_name(&prefab);
        let world = &mut self.world;
        let saved: Result<(), PrefabError> = self.shelf.edit(|library| {
            world.change_prefabs(|world| library.save_variant(world, entity, &name))
        });
        match saved {
            Ok(()) => {
                self.reveal_prefab = self.shelf.key_of(&name);
                self.log(format!("saved variant {name}"));
            }
            Err(e) => self.log(format!("cannot save a variant: {e}")),
        }
    }

    pub(super) fn unpack_prefab(&mut self, entity: Entity, how: Unpack) {
        let name = self.world.name_of(entity);
        let done = self
            .world
            .change_prefabs(|world| mid_prefab::unpack(world, entity, how));
        match done {
            Ok(()) => self.log(format!("unpacked {name}")),
            Err(e) => self.log(format!("cannot unpack: {e}")),
        }
    }

    /// Asks the host to put a prefab's text on the clipboard.
    pub(super) fn copy_prefab(&mut self, key: u32) {
        let Some(name) = self.shelf.name_of(key).map(str::to_string) else {
            return;
        };
        if self.shelf.copy(&name) {
            self.log(format!("copied prefab {name}"));
        }
    }

    /// Drops a prefab and its file. Copies already placed stay.
    pub(super) fn delete_prefab(&mut self, key: u32) {
        let Some(name) = self.shelf.name_of(key).map(str::to_string) else {
            return;
        };
        if self.shelf.remove(&name) {
            self.log(format!("deleted prefab {name}"));
        }
    }
}

/// The two chips at the head of the project tab, `shown` lit.
pub(super) fn chips(ui: &mut Ui<'_>, inner: Area, shown: ProjectView) {
    let u = ui.unit;
    let mut x = inner.x;
    for view in ProjectView::ALL {
        let w = ui.measure.width(view.label(), 15.0 * u) + 20.0 * u;
        let chip = Area {
            x,
            y: inner.y - 8.0 * u,
            w,
            h: 32.0 * u,
        };
        ui.tab(chip, view.label(), view == shown, Action::ShowProject(view));
        x += w + 6.0 * u;
    }
}

/// Where the list goes: the panel it scrolls in, the panel's inside and the
/// list's own area.
pub(super) struct Place {
    pub panel: (NodeId, Area),
    pub inner: Area,
    pub list: Area,
}

/// Paints the prefabs: a row each, a tap on the name placing one, with buttons
/// to copy its text and to delete it, and, with something selected (`child`),
/// to place it under that. `reveal` is a row to scroll into sight.
pub(super) fn paint_list(
    ui: &mut Ui<'_>,
    shelf: &Shelf,
    scroll: &mut ScrollState<f32>,
    reveal: Option<u32>,
    child: bool,
    at: Place,
) {
    let u = ui.unit;
    let Place { panel, inner, list } = at;
    let rh = PREFAB_ROW * u;
    let rows = LazyRows::new(shelf.len(), rh, 0.0);
    scroll.set_extent(rows.extent(), list.h);
    if let Some(row) = reveal.and_then(|key| {
        shelf
            .names()
            .position(|name| shelf.key_of(name) == Some(key))
    }) {
        let top = rows.row_top(row);
        let now = scroll.offset();
        if top < now {
            scroll.scroll_to(top);
        } else if top + rh > now + list.h {
            scroll.scroll_to(top + rh - list.h);
        }
    }
    let offset = scroll.offset();
    let under = ui.list(panel, list);
    ui.out.push_clip(list.x, list.y, list.w, list.h);
    if shelf.is_empty() {
        ui.text_fit(
            inner.x,
            list.y + 4.0 * u,
            16.0 * u,
            TEXT,
            inner.w,
            "No prefabs yet.",
        );
        ui.text_fit(
            inner.x,
            list.y + 32.0 * u,
            14.0 * u,
            DIM,
            inner.w,
            "Select an entity, then + and Make prefab.",
        );
    }
    let range = rows.visible(offset, list.h);
    for (i, name) in shelf
        .names()
        .enumerate()
        .skip(range.start)
        .take(range.len())
    {
        let Some(key) = shelf.key_of(name) else {
            continue;
        };
        let row = Area {
            x: list.x + ROW_INSET * u,
            y: list.y + rows.row_top(i) - offset,
            w: list.w - 2.0 * ROW_INSET * u,
            h: rh,
        };
        // The buttons, from the right.
        let mut right = inner.x + inner.w;
        let buttons = [
            ("Delete", Action::AskDeletePrefab(key)),
            ("Copy", Action::CopyPrefab(key)),
            ("Child", Action::PlaceChildPrefab(key)),
        ];
        for (label, action) in buttons.into_iter().take(if child { 3 } else { 2 }) {
            let w = ui.measure.width(label, 15.0 * u) + 24.0 * u;
            let a = Area {
                x: right - w,
                y: row.y + (rh - PREFAB_BUTTON * u) * 0.5,
                w,
                h: PREFAB_BUTTON * u,
            };
            ui.button(Some(under), a, label, false, action);
            right = a.x - 6.0 * u;
        }
        let tap = Area {
            w: (right - row.x).max(0.0),
            ..row
        };
        let node = ui.target(Some(under), tap, Action::PlacePrefab(key));
        if ui.pressed(node, ROW_PRESS_DELAY) {
            ui.out
                .rect(tap.x, tap.y, tap.w, tap.h, PRESSED, ROW_RADIUS * u);
        }
        let count = match shelf.get(name) {
            Some(prefab) if prefab.base.is_some() => "variant".to_string(),
            Some(prefab) if prefab.nodes.len() > 1 => format!("{} parts", prefab.nodes.len()),
            _ => String::new(),
        };
        let cw = ui.measure.width(&count, 13.0 * u);
        ui.text_fit(
            inner.x,
            row.y + (rh - 16.0 * u) * 0.5,
            16.0 * u,
            TEXT,
            (right - inner.x - cw - 14.0 * u).max(0.0),
            name,
        );
        ui.text(
            right - cw - 6.0 * u,
            row.y + (rh - 13.0 * u) * 0.5,
            13.0 * u,
            DIM,
            &count,
        );
    }
    ui.out.pop_clip();
    ui.scrollbar(list, rows.extent(), offset);
}
