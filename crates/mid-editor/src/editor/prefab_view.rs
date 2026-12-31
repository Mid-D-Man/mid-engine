// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "editor/prefab_view.rs"
// ============================================================================
//! Prefabs in the editor: making one of the selection, the list on the project
//! tab, placing, copying and deleting, and what a host calls.

use mid_ecs::Entity;
use mid_ui::{LazyRows, NodeId, ScrollState};

use super::{Action, Editor, Tab, Ui, DIM, PRESSED, ROW_INSET, ROW_PRESS_DELAY, ROW_RADIUS, TEXT};
use crate::camera::Area;
use crate::prefabs::{HostRequest, Shelf};

/// The height of a row of the list and of the buttons on it, in UI units.
const PREFAB_ROW: f32 = 44.0;
const PREFAB_BUTTON: f32 = 36.0;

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

    /// Keeps `entity` and what is under it as a new prefab, named after it,
    /// and shows it in the list.
    pub(super) fn make_prefab(&mut self, entity: Entity) {
        if !self.world.world().is_alive(entity) {
            return;
        }
        let name = self.shelf.free_name(&self.world.name_of(entity));
        let made = self
            .world
            .capture_prefab(entity, &name)
            .and_then(|(prefab, left_out)| self.shelf.keep(prefab).map(|()| left_out));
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

    /// Places a copy of the prefab `key` stands for in front of the camera and
    /// selects it.
    pub(super) fn place_prefab(&mut self, key: u32) {
        let Some(name) = self.shelf.name_of(key) else {
            return;
        };
        let Some(prefab) = self.shelf.get(name) else {
            return;
        };
        let at = self.viewport.orbit.target;
        match self.world.spawn_prefab(prefab, [at[0], at[1] + 2.0, at[2]]) {
            Ok(spawned) => {
                self.selected = Some(spawned.root);
                self.reveal = Some(spawned.root);
                let line = format!("placed {}", self.world.name_of(spawned.root));
                self.log(line);
                for (node, why) in spawned.skipped {
                    self.log(format!("{node}: {why}"));
                }
            }
            Err(e) => {
                let line = format!("cannot place {name}: {e}");
                self.log(line);
            }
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
/// to copy its text and to delete it. `reveal` is a row to scroll into sight.
pub(super) fn paint_list(
    ui: &mut Ui<'_>,
    shelf: &Shelf,
    scroll: &mut ScrollState<f32>,
    reveal: Option<u32>,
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
        for (label, action) in [
            ("Delete", Action::AskDeletePrefab(key)),
            ("Copy", Action::CopyPrefab(key)),
        ] {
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
        let parts = shelf.get(name).map_or(0, |p| p.nodes.len());
        let count = if parts > 1 {
            format!("{parts} parts")
        } else {
            String::new()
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
