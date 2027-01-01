// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "editor/interact.rs"
// ============================================================================
//! What the input layer's events do to the editor: scrolling, buttons, the
//! number fields and the keypad.

use mid_ecs::Entity;
use mid_ui::{
    Axis, EventKind, MenuEvent, NodeId, NumberField, Point, Rect, ScrollState, ScrollTuning,
    TextEvent, UiEvent,
};

use super::{area_of, gizmo_in, Editor, Widget, GIZMO_SLOP, KNOB};
use crate::inspect::Number;

/// How many UI units a finger travels for a number to change by one.
const UNITS_PER_STEP: f64 = 50.0;

/// Which number of the world a field shows.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FieldId {
    pub entity: Entity,
    pub component: String,
    pub path: String,
}

/// The one field being typed into or dragged.
pub(super) struct ActiveField {
    pub id: FieldId,
    pub input: NumberField,
    /// The value moved during the drag in progress.
    scrubbed: bool,
}

/// A scroll state for a screen of `unit` pixels per UI unit: the speeds of
/// `mid-ui`'s tuning are in UI units, and the editor's lists are in pixels.
pub(super) fn scroll_state(unit: f32) -> ScrollState<f32> {
    let tuning = ScrollTuning::<f32>::default();
    ScrollState::with_tuning(ScrollTuning {
        friction: tuning.friction,
        min_fling: tuning.min_fling * unit,
        stop_speed: tuning.stop_speed * unit,
    })
}

impl Editor {
    /// Acts on the events of one call of the input layer, and on the ones
    /// acting on them causes. `at` is where the pointer is.
    pub(super) fn on_ui(&mut self, mut events: Vec<UiEvent<f32>>, at: (f32, f32)) {
        let mut next = 0;
        while next < events.len() {
            let kind = events[next].kind;
            next += 1;
            if let Some(panel) = self.hot.node_of(&Widget::Panel) {
                self.scroll.handle(panel, Axis::Y, &kind);
            }
            match kind {
                EventKind::Pressed { node } => self.press = Some((node, self.time)),
                EventKind::PressCancelled { .. } | EventKind::Activated { .. } => self.press = None,
                EventKind::DragStart { .. } => self.last_touch = "drag".to_string(),
                _ => {}
            }
            match kind {
                EventKind::Activated { node } if self.hot.key_of(node) == Some(&Widget::Speed) => {
                    self.slide(node, &kind, at.0);
                }
                EventKind::Activated { node } if self.hot.key_of(node) == Some(&Widget::Gizmo) => {
                    self.aim(at);
                }
                // A drag on the gizmo turns the camera, as one in the view does.
                EventKind::Drag { node, delta, .. }
                    if self.hot.key_of(node) == Some(&Widget::Gizmo) =>
                {
                    if !self.viewport.mode2d {
                        self.viewport.orbit.orbit(delta.x, delta.y);
                    }
                }
                EventKind::Activated { node } => {
                    self.last_touch = format!("tap {:.0},{:.0}", at.0, at.1);
                    self.activated(node, &kind, &mut events);
                }
                EventKind::Drag { node, .. } if self.hot.key_of(node) == Some(&Widget::Speed) => {
                    self.slide(node, &kind, at.0);
                }
                EventKind::DragStart { node, .. }
                | EventKind::Drag { node, .. }
                | EventKind::DragEnd { node, .. } => self.field_event(node, &kind, &mut events),
                EventKind::Focused { node } => match node {
                    Some(n) if matches!(self.hot.key_of(n), Some(Widget::Field(_))) => {
                        self.field_event(n, &kind, &mut events);
                    }
                    _ => self.commit_field(),
                },
                _ => {}
            }
        }
        events.clear();
        self.events = events;
    }

    /// A tap on the axis gizmo: looks from the end of the ball under it.
    fn aim(&mut self, at: (f32, f32)) {
        let vp = area_of(&self.tree, self.ids.viewport);
        let gizmo = gizmo_in(vp, self.unit);
        let (right, up, forward) = self.viewport.view_basis();
        let balls = gizmo.balls(right, up, forward);
        let slop = GIZMO_SLOP * self.unit;
        if let Some(axis) = gizmo.hit(&balls, Point::new(at.0, at.1), slop) {
            let now = self.viewport.look_from(axis);
            self.log(format!("view from {}", now.label()));
        }
    }

    /// A tap or a drag on the speed slider.
    fn slide(&mut self, node: NodeId, kind: &EventKind<f32>, tap_x: f32) {
        let Some(held) = self.hot.rect(node) else {
            return;
        };
        // The node is half a knob wider than the track at each end.
        let half = KNOB * self.unit * 0.5;
        let track = Rect {
            x: held.x + half,
            y: held.y,
            w: (held.w - 2.0 * half).max(0.0),
            h: held.h,
        };
        self.speed.on_event(node, kind, track, tap_x);
    }

    fn activated(&mut self, node: NodeId, kind: &EventKind<f32>, events: &mut Vec<UiEvent<f32>>) {
        if let Some(text) = self.hot.keypad().and_then(|(pad, _)| pad.on_event(kind)) {
            self.key(&text, events);
            return;
        }
        if let Some(button) = self.hot.dialog().and_then(|d| d.on_event(kind)) {
            if let Some(ask) = self.confirm.take() {
                if button == 1 {
                    self.perform(ask.action());
                }
            }
            return;
        }
        if let Some(event) = self.hot.menu().and_then(|m| m.on_event(kind)) {
            match event {
                MenuEvent::Picked(i) => {
                    if let Some(&action) = self.menu_items.get(i) {
                        self.perform(action);
                    }
                }
                MenuEvent::Dismissed => {
                    self.menu = false;
                    self.choices = None;
                }
            }
            return;
        }
        match self.hot.key_of(node) {
            Some(Widget::Button(action)) => {
                let action = *action;
                // Where a menu that the button opens goes.
                if let Some(area) = self.hot.rect(node) {
                    self.anchor = area;
                }
                self.perform(action);
            }
            Some(Widget::Field(_)) => self.field_event(node, kind, events),
            _ => {}
        }
    }

    /// Tells the field being typed into what a key said.
    fn key(&mut self, text: &TextEvent, events: &mut Vec<UiEvent<f32>>) {
        let Some(field) = &mut self.field else { return };
        let changed = field.input.text_event(text);
        let id = field.id.clone();
        if let Some(value) = changed {
            self.write(&id, value);
            self.log_value(&id, value);
        }
        // `Done` and `Esc` end the edit, and a field being edited has the focus.
        if matches!(text, TextEvent::Commit | TextEvent::Cancel) {
            self.ui.focus(self.hot.tree(), None, events);
        }
    }

    /// An event of the input layer on a field's node.
    fn field_event(&mut self, node: NodeId, kind: &EventKind<f32>, events: &mut Vec<UiEvent<f32>>) {
        let Some(Widget::Field(id)) = self.hot.key_of(node) else {
            return;
        };
        let id = id.clone();
        let starting = matches!(
            kind,
            EventKind::Activated { .. } | EventKind::DragStart { .. }
        );
        match &mut self.field {
            Some(field) if field.id == id => {
                // The world may have moved on since the field was last used.
                if starting && !field.input.is_editing() {
                    if let Some(now) = number_of(&self.world, &id) {
                        field.input.set_value(now.value);
                    }
                }
            }
            _ => {
                self.commit_field();
                let Some(now) = number_of(&self.world, &id) else {
                    self.field = None;
                    return;
                };
                let per_pixel = 1.0 / (UNITS_PER_STEP * f64::from(self.unit));
                self.field = Some(ActiveField {
                    id: id.clone(),
                    input: NumberField::new(now.value)
                        .with_range(now.min, now.max)
                        .with_scrub(per_pixel),
                    scrubbed: false,
                });
            }
        }
        // A drag does not move the focus; one on another field takes it away
        // from the field that had it, which is committed already.
        if matches!(kind, EventKind::DragStart { .. }) && self.ui.focused() != Some(node) {
            self.ui.focus(self.hot.tree(), None, events);
        }
        let Some(field) = &mut self.field else { return };
        let changed = field.input.handle(node, kind);
        match kind {
            EventKind::DragStart { .. } => field.scrubbed = false,
            EventKind::Drag { .. } => field.scrubbed |= changed.is_some(),
            _ => {}
        }
        let ended = matches!(kind, EventKind::DragEnd { .. });
        let scrubbed = (ended && std::mem::take(&mut field.scrubbed)).then(|| field.input.value());
        if let Some(value) = changed {
            self.write(&id, value);
        }
        if let Some(value) = scrubbed {
            self.log_value(&id, value);
        }
    }

    /// Takes what is typed in the open field, if one is, into the world.
    pub(super) fn commit_field(&mut self) {
        let Some(field) = &mut self.field else { return };
        if let Some(value) = field.input.commit() {
            let id = field.id.clone();
            self.write(&id, value);
            self.log_value(&id, value);
        }
    }

    /// Commits the open field and lets go of it and of the focus: what every
    /// action does first, so that nothing typed is lost to it.
    pub(super) fn finish_edit(&mut self) {
        self.commit_field();
        self.field = None;
        // Nothing is left for the event to tell anyone.
        let mut done = Vec::new();
        self.ui.focus(self.hot.tree(), None, &mut done);
    }

    fn write(&mut self, id: &FieldId, value: f64) {
        self.world
            .set_number(id.entity, &id.component, &id.path, value);
    }

    fn log_value(&mut self, id: &FieldId, value: f64) {
        let component = id.component.rsplit("::").next().unwrap_or(&id.component);
        let line = format!(
            "{} {component}.{} = {value:.2}",
            self.world.name_of(id.entity),
            id.path
        );
        self.log(line);
    }
}

/// The number `id` stands for, as the world holds it now.
fn number_of(world: &crate::world::EditorWorld, id: &FieldId) -> Option<Number> {
    world
        .inspect(id.entity)
        .into_iter()
        .filter(|row| row.component == id.component)
        .flat_map(|row| row.numbers)
        .find(|n| n.path == id.path)
}
