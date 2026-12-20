// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "editor.rs"
// ============================================================================
//! The editor: panels on `mid-ui`, the viewport, touch routing and the paint
//! list for one frame.

use std::any::TypeId;
use std::time::Instant;

use mid_ui::{draw, layout, Color32, DrawCmd, Flow, Insets, NodeId, Size, Sizing, Style, Tree};

use crate::camera::Area;
use crate::input::{Gesture, Phase, Tracker};
use crate::paint::{rgba, PaintList};
use crate::stats::Stats;
use crate::text::{fit, TextMeasure};
use crate::viewport::{Viewport, SELECTED};
use crate::world::{EditorWorld, HierarchyRow};
use mid_ecs::Entity;

// The look follows the flecs explorer: a near-black window, grey-blue cards with rounded corners and a gap between them, a dark blue
// selected row, dark input fields with green numbers. The values are sampled from a screenshot of it (docs/mid-editor.md, "The look").
const BG: u32 = rgba(0x16, 0x19, 0x1D, 0xFF);
const BAR: u32 = rgba(0x25, 0x29, 0x2D, 0xFF);
const VIEW_BG: u32 = rgba(0x10, 0x12, 0x15, 0xFF);
const PANEL: u32 = rgba(0x25, 0x29, 0x2D, 0xFF);
const BUTTON: u32 = rgba(0x33, 0x38, 0x3E, 0xFF);
/// The dark box a value sits in.
const FIELD: u32 = rgba(0x1C, 0x1E, 0x21, 0xFF);
const ACTIVE: u32 = rgba(0x1C, 0x4A, 0x96, 0xFF);
const ROW_SELECTED: u32 = rgba(0x12, 0x33, 0x6A, 0xFF);
const TEXT: u32 = rgba(0xE3, 0xE9, 0xED, 0xFF);
const DIM: u32 = rgba(0x8E, 0x99, 0x9F, 0xFF);
/// A row or title of an entity that is disabled: dimmer than [`DIM`].
const DISABLED_TEXT: u32 = rgba(0x5D, 0x67, 0x6D, 0xFF);
/// A number in a value field.
const VALUE: u32 = rgba(0xB4, 0xE1, 0xC0, 0xFF);
/// The tags at the ends of the status bar.
const TAG: u32 = rgba(0x3E, 0x68, 0x52, 0xFF);
const TAG_TEXT: u32 = rgba(0xE9, 0xED, 0xF2, 0xFF);
/// The dot before an entity in the hierarchy: on, selected.
const DOT_ON: u32 = rgba(0x65, 0xB7, 0x87, 0xFF);
const DOT_SELECTED: u32 = rgba(0xDC, 0xDE, 0xE3, 0xFF);

/// The window's padding and the space between cards, in UI units.
const CARD_GAP: f32 = 6.0;
/// The corner radius of a card, a button and a row, in UI units.
const CARD_RADIUS: f32 = 10.0;
const BUTTON_RADIUS: f32 = 8.0;
const ROW_RADIUS: f32 = 6.0;
/// How far a row or a header bar stands in from the edge of its card, in UI units.
const ROW_INSET: f32 = 6.0;
/// The height of the status bar, in UI units.
const STATUS_HEIGHT: f32 = 26.0;

/// Pixels per UI unit for a screen whose short side is 411 pixels. A Galaxy
/// A13 is 1080 pixels across, so a unit is about 2.6 pixels there, close to
/// one Android dp.
const REFERENCE_SHORT_SIDE: f32 = 411.0;
const CUBE_COUNTS: [usize; 4] = [12, 200, 1000, 5000];
const LOG_LINES: usize = 40;

/// Whether the world is being edited or run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The world is still; it is being edited.
    Edit,
    /// The world is stepping.
    Play,
}

/// The panels in the tab strip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    /// The entity tree.
    Hierarchy,
    /// The selected entity's properties.
    Inspector,
    /// The project's files.
    Project,
    /// Statistics and the log.
    Console,
}

impl Tab {
    /// Every tab, in strip order.
    pub const ALL: [Tab; 4] = [Tab::Hierarchy, Tab::Inspector, Tab::Project, Tab::Console];

    fn label(self) -> &'static str {
        match self {
            Tab::Hierarchy => "Hierarchy",
            Tab::Inspector => "Inspector",
            Tab::Project => "Project",
            Tab::Console => "Console",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Action {
    SetMode(Mode),
    Set2D(bool),
    SetTab(Tab),
    Select(Entity),
    /// Disables the entity, or enables it if it is disabled itself.
    ToggleDisabled(Entity),
    /// Switches the entity's component of this type off, or on if it is off:
    /// the checkbox on a component's line in the inspector.
    ToggleComponent(Entity, TypeId),
    SetCount(usize),
}

/// Where the regions of the screen are, in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Areas {
    /// The bar with the mode buttons.
    pub top: Area,
    /// The scene viewport.
    pub viewport: Area,
    /// The tab strip.
    pub tabs: Area,
    /// The panel under (or beside) the viewport.
    pub panel: Area,
    /// The status bar along the bottom.
    pub status: Area,
}

#[derive(Clone, Copy)]
struct Ids {
    top: NodeId,
    viewport: NodeId,
    tabs: NodeId,
    panel: NodeId,
    status: NodeId,
}

/// A small drawing context: where to paint, how to measure text, where taps land.
struct Ui<'a> {
    out: &'a mut PaintList,
    measure: &'a dyn TextMeasure,
    hot: &'a mut Vec<(Area, Action)>,
    unit: f32,
}

impl Ui<'_> {
    fn text(&mut self, x: f32, y: f32, size: f32, color: u32, s: &str) {
        self.out.text(x, y, size, color, s);
    }

    fn text_fit(&mut self, x: f32, y: f32, size: f32, color: u32, max_w: f32, s: &str) {
        let shown = fit(self.measure, s, size, max_w);
        self.out.text(x, y, size, color, &shown);
    }

    fn centered(&mut self, a: Area, size: f32, color: u32, s: &str) {
        let shown = fit(self.measure, s, size, a.w);
        let w = self.measure.width(&shown, size);
        self.out.text(
            a.x + (a.w - w) * 0.5,
            a.y + (a.h - size) * 0.5,
            size,
            color,
            &shown,
        );
    }

    fn button(&mut self, a: Area, label: &str, active: bool, action: Action) {
        self.out.rect(
            a.x,
            a.y,
            a.w,
            a.h,
            if active { ACTIVE } else { BUTTON },
            BUTTON_RADIUS * self.unit,
        );
        self.centered(a, 15.0 * self.unit, TEXT, label);
        self.hot.push((a, action));
    }

    /// A tab: a blue pill when it is the one showing, plain text when not.
    fn tab(&mut self, a: Area, label: &str, active: bool, action: Action) {
        if active {
            self.out.rect(a.x, a.y, a.w, a.h, ROW_SELECTED, BUTTON_RADIUS * self.unit);
        }
        self.centered(a, 15.0 * self.unit, if active { TEXT } else { DIM }, label);
        self.hot.push((a, action));
    }

    /// A read-only value in its dark box: green when it is a number or a list of numbers.
    fn field(&mut self, a: Area, size: f32, dim: bool, s: &str) {
        self.out.rect(a.x, a.y, a.w, a.h, FIELD, 4.0 * self.unit);
        let pad = 8.0 * self.unit;
        let color = match (dim, looks_numeric(s)) {
            (true, _) => DISABLED_TEXT,
            (false, true) => VALUE,
            (false, false) => TEXT,
        };
        let shown = fit(self.measure, s, size, (a.w - 2.0 * pad).max(0.0));
        self.out.text(a.x + pad, a.y + (a.h - size) * 0.5, size, color, &shown);
    }
}

/// Whether a value reads as a number or a list of them ("1.00, 0.00, -2"): digits and the characters that go between them.
fn looks_numeric(s: &str) -> bool {
    let s = s.strip_prefix("pos ").unwrap_or(s);
    s.chars().any(|c| c.is_ascii_digit())
        && s.chars().all(|c| c.is_ascii_digit() || " .,-+eE()x".contains(c))
}

fn area_of(tree: &Tree<f32>, id: NodeId) -> Area {
    tree.rect(id)
        .map(|r| Area {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
        })
        .unwrap_or_default()
}

fn color(rgba: u32) -> Color32 {
    Color32::from_u32_rgba(rgba)
}

fn now() -> Option<Instant> {
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        Some(Instant::now())
    }
}

/// The editor core. A host owns one, feeds it pointer events and frame times,
/// and paints [`Editor::paint`] after each [`Editor::frame`].
pub struct Editor {
    tree: Tree<f32>,
    ids: Ids,
    measure: Box<dyn TextMeasure>,
    size: (f32, f32),
    unit: f32,
    mode: Mode,
    tab: Tab,
    world: EditorWorld,
    selected: Option<Entity>,
    /// How far the panel's list is scrolled, in pixels, and how far it can go.
    scroll: f32,
    scroll_max: f32,
    rows: Vec<HierarchyRow>,
    viewport: Viewport,
    tracker: Tracker,
    stats: Stats,
    time: f32,
    paint: PaintList,
    hot: Vec<(Area, Action)>,
    cmds: Vec<DrawCmd<f32>>,
    gestures: Vec<Gesture>,
    log: Vec<String>,
    version: String,
    last_touch: String,
}

impl Editor {
    /// An editor for a screen of `width` by `height` pixels, with the demo
    /// scene. `measure` sizes text.
    pub fn new(width: f32, height: f32, measure: Box<dyn TextMeasure>) -> Self {
        let (w, h) = if width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0 {
            (width, height)
        } else {
            (411.0, 891.0)
        };
        let unit = Self::unit_for(w, h);
        let (tree, ids) = Self::build_tree(w, h, unit);
        let mut e = Self {
            tree,
            ids,
            measure,
            size: (w, h),
            unit,
            mode: Mode::Edit,
            tab: Tab::Hierarchy,
            world: EditorWorld::demo(CUBE_COUNTS[0]),
            selected: None,
            scroll: 0.0,
            scroll_max: 0.0,
            rows: Vec::new(),
            viewport: Viewport::default(),
            tracker: Tracker::new(10.0 * unit),
            stats: Stats::default(),
            time: 0.0,
            paint: PaintList::new(),
            hot: Vec::new(),
            cmds: Vec::new(),
            gestures: Vec::new(),
            log: Vec::new(),
            version: String::from("dev"),
            last_touch: String::from("none"),
        };
        e.log(format!("editor core {}", env!("CARGO_PKG_VERSION")));
        e.build_paint();
        e
    }

    fn unit_for(w: f32, h: f32) -> f32 {
        (w.min(h) / REFERENCE_SHORT_SIDE).clamp(0.5, 6.0)
    }

    fn build_tree(w: f32, h: f32, unit: f32) -> (Tree<f32>, Ids) {
        let fill = |weight: f32| Sizing::Fill(weight);
        let gap = CARD_GAP * unit;
        let radius = CARD_RADIUS * unit;
        // The window: padding and a gap that show its color between the cards.
        let mut tree = Tree::new(Style {
            flow: Flow::Column,
            background: color(BG),
            padding: Insets::all(gap),
            gap,
            ..Style::default()
        });
        let root = tree.root();
        let top = tree
            .add_child(
                root,
                Style {
                    height: Sizing::Fixed(56.0 * unit),
                    background: color(BAR),
                    radius,
                    ..Style::default()
                },
            )
            .expect("root exists");
        let (viewport, tabs, panel);
        if w <= h {
            viewport = tree
                .add_child(
                    root,
                    Style {
                        height: fill(3.0),
                        background: color(VIEW_BG),
                        radius,
                        ..Style::default()
                    },
                )
                .expect("root exists");
            tabs = tree
                .add_child(
                    root,
                    Style {
                        height: Sizing::Fixed(56.0 * unit),
                        background: color(BAR),
                        radius,
                        ..Style::default()
                    },
                )
                .expect("root exists");
            panel = tree
                .add_child(
                    root,
                    Style {
                        height: fill(2.0),
                        background: color(PANEL),
                        radius,
                        ..Style::default()
                    },
                )
                .expect("root exists");
        } else {
            let body = tree
                .add_child(
                    root,
                    Style {
                        flow: Flow::Row,
                        gap,
                        ..Style::default()
                    },
                )
                .expect("root exists");
            viewport = tree
                .add_child(
                    body,
                    Style {
                        width: fill(3.0),
                        background: color(VIEW_BG),
                        radius,
                        ..Style::default()
                    },
                )
                .expect("body exists");
            let side = tree
                .add_child(
                    body,
                    Style {
                        width: fill(2.0),
                        flow: Flow::Column,
                        gap,
                        ..Style::default()
                    },
                )
                .expect("body exists");
            tabs = tree
                .add_child(
                    side,
                    Style {
                        height: Sizing::Fixed(56.0 * unit),
                        background: color(BAR),
                        radius,
                        ..Style::default()
                    },
                )
                .expect("side exists");
            panel = tree
                .add_child(
                    side,
                    Style {
                        background: color(PANEL),
                        radius,
                        ..Style::default()
                    },
                )
                .expect("side exists");
        }
        // The status bar has no card of its own: its tags and text sit on the window.
        let status = tree
            .add_child(
                root,
                Style {
                    height: Sizing::Fixed(STATUS_HEIGHT * unit),
                    ..Style::default()
                },
            )
            .expect("root exists");
        layout::compute(&mut tree, Size::new(w, h));
        (
            tree,
            Ids {
                top,
                viewport,
                tabs,
                panel,
                status,
            },
        )
    }

    /// Tells the editor the screen is now `width` by `height` pixels. Sizes
    /// that are not positive and finite are ignored.
    pub fn resize(&mut self, width: f32, height: f32) {
        if !(width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0) {
            return;
        }
        self.size = (width, height);
        self.unit = Self::unit_for(width, height);
        self.tracker.slop = 10.0 * self.unit;
        let (tree, ids) = Self::build_tree(width, height, self.unit);
        self.tree = tree;
        self.ids = ids;
    }

    /// The version text a host shows in the top bar.
    pub fn set_version(&mut self, version: &str) {
        self.version = version.chars().take(24).collect();
    }

    /// Adds a line to the console log, keeping the newest 40.
    pub fn log(&mut self, line: String) {
        self.log.push(line);
        if self.log.len() > LOG_LINES {
            self.log.remove(0);
        }
    }

    /// Feeds one pointer event: a touch going down, moving or lifting.
    pub fn pointer(&mut self, phase: Phase, id: i32, x: f32, y: f32) {
        let mut found = std::mem::take(&mut self.gestures);
        found.clear();
        self.tracker.event(phase, id, x, y, self.time, &mut found);
        for g in &found {
            self.apply(*g);
        }
        self.gestures = found;
    }

    /// Forgets every touch in progress. A host calls this when the app is
    /// paused or resumed, or when it cannot tell which fingers are still down.
    pub fn cancel_pointers(&mut self) {
        self.tracker.clear();
    }

    fn apply(&mut self, g: Gesture) {
        let vp = area_of(&self.tree, self.ids.viewport);
        match g {
            Gesture::Tap { x, y } => {
                self.last_touch = format!("tap {x:.0},{y:.0}");
                let action = self
                    .hot
                    .iter()
                    .rev()
                    .find(|(a, _)| a.contains(x, y))
                    .map(|(_, act)| *act);
                if let Some(action) = action {
                    self.perform(action);
                } else if vp.contains(x, y) {
                    let hit =
                        self.viewport
                            .pick(self.world.drawables(), vp, x, y, 20.0 * self.unit);
                    self.selected = hit;
                    match hit {
                        Some(e) => {
                            let line = format!("selected {}", self.world.name_of(e));
                            self.log(line);
                        }
                        None => self.log("selection cleared".to_string()),
                    }
                }
            }
            Gesture::Drag {
                dx,
                dy,
                start_x,
                start_y,
                ..
            } => {
                self.last_touch = "drag".to_string();
                if vp.contains(start_x, start_y) {
                    self.viewport.drag(dx, dy, vp.h);
                } else if area_of(&self.tree, self.ids.panel).contains(start_x, start_y) {
                    // A finger moving up moves the list up.
                    self.scroll = (self.scroll - dy).clamp(0.0, self.scroll_max);
                }
            }
            Gesture::Pinch {
                ratio,
                x,
                y,
                dx,
                dy,
            } => {
                self.last_touch = format!("pinch x{ratio:.2}");
                if vp.contains(x, y) {
                    self.viewport.pinch(ratio, dx, dy, vp.h);
                }
            }
            Gesture::DragEnd => {}
        }
    }

    fn perform(&mut self, action: Action) {
        match action {
            Action::SetMode(m) => {
                self.mode = m;
                match m {
                    Mode::Play => self.world.enter_play(),
                    Mode::Edit => {
                        if let Some(report) = self.world.exit_play() {
                            // An entity play despawned is back under a new
                            // handle, and the selection follows it.
                            if let Some(now) = self.selected.and_then(|e| report.new_id_of(e)) {
                                self.selected = Some(now);
                            }
                            let revived = report.revived.len();
                            let mut line = format!("restored {} entities", report.restored);
                            if revived + report.removed + report.failed > 0 {
                                line.push_str(&format!(
                                    " ({} revived, {} removed, {} failed)",
                                    revived, report.removed, report.failed
                                ));
                            }
                            self.log(line);
                        }
                    }
                }
                self.log(format!("mode {m:?}"));
            }
            Action::Set2D(on) => {
                self.viewport.mode2d = on;
                self.log(format!("view {}", if on { "2D" } else { "3D" }));
            }
            Action::SetTab(t) => {
                self.tab = t;
                self.scroll = 0.0;
            }
            Action::Select(e) => {
                if self.world.world().is_alive(e) {
                    self.selected = Some(e);
                }
            }
            Action::ToggleDisabled(e) => {
                if self.world.world().is_alive(e) {
                    let disable = !self.world.is_disabled(e);
                    self.world.set_disabled(e, disable);
                    let line = format!(
                        "{} {}",
                        if disable { "disabled" } else { "enabled" },
                        self.world.name_of(e)
                    );
                    self.log(line);
                }
            }
            Action::ToggleComponent(e, type_id) => {
                if self.world.world().is_alive(e) {
                    let on = self.world.world().is_component_enabled_by_type(e, type_id);
                    if let Some(on) = on {
                        // `Ok(false)` and an error both mean the state did not
                        // change, which is all there is to say about them.
                        let changed = self.world.set_component_enabled(e, type_id, !on);
                        if changed == Ok(true) {
                            let component = self
                                .world
                                .component_name(type_id)
                                .unwrap_or_else(|| "component".to_string());
                            let line = format!(
                                "{} {} on {}",
                                component,
                                if on { "off" } else { "on" },
                                self.world.name_of(e)
                            );
                            self.log(line);
                        }
                    }
                }
            }
            Action::SetCount(n) => {
                self.world = EditorWorld::demo(n);
                if self.mode == Mode::Play {
                    self.world.enter_play();
                }
                self.selected = None;
                self.scroll = 0.0;
                self.log(format!("scene of {n} cubes"));
            }
        }
    }

    /// Advances one frame of `dt` seconds and builds the paint list.
    pub fn frame(&mut self, dt: f32) {
        self.stats.push(dt);
        let dt = if dt.is_finite() {
            dt.clamp(0.0, 0.1)
        } else {
            0.0
        };
        self.time += dt;
        let started = now();
        if self.mode == Mode::Play {
            self.world.step(dt);
        } else {
            self.world.refresh();
        }
        // While playing, a selection whose entity died is kept: leaving play
        // brings the entity back under a new handle and the selection follows
        // it. Edit mode has nothing to bring back, so the selection goes.
        if self.mode == Mode::Edit
            && self
                .selected
                .is_some_and(|e| !self.world.world().is_alive(e))
        {
            self.selected = None;
        }
        self.build_paint();
        if let Some(t) = started {
            self.stats.set_core_ms(t.elapsed().as_secs_f32() * 1000.0);
        }
    }

    /// The shapes for the last frame.
    pub fn paint(&self) -> &PaintList {
        &self.paint
    }

    /// Where the screen regions are.
    pub fn areas(&self) -> Areas {
        Areas {
            top: area_of(&self.tree, self.ids.top),
            viewport: area_of(&self.tree, self.ids.viewport),
            tabs: area_of(&self.tree, self.ids.tabs),
            panel: area_of(&self.tree, self.ids.panel),
            status: area_of(&self.tree, self.ids.status),
        }
    }

    /// Edit or play.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The tab showing.
    pub fn tab(&self) -> Tab {
        self.tab
    }

    /// The selected entity, if any.
    pub fn selected(&self) -> Option<Entity> {
        self.selected
    }

    /// The world being edited.
    pub fn world(&self) -> &EditorWorld {
        &self.world
    }

    /// The viewport state.
    pub fn viewport(&self) -> &Viewport {
        &self.viewport
    }

    /// Pixels per UI unit.
    pub fn unit(&self) -> f32 {
        self.unit
    }

    /// The screen size in pixels.
    pub fn size(&self) -> (f32, f32) {
        self.size
    }

    /// The frame statistics.
    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    fn build_paint(&mut self) {
        let u = self.unit;
        self.world.refresh();
        self.paint.clear();
        self.hot.clear();

        self.cmds.clear();
        draw::build_draw_list(&self.tree, &mut self.cmds);
        for cmd in &self.cmds {
            match cmd {
                DrawCmd::FillRect {
                    rect,
                    color,
                    radius,
                } => self
                    .paint
                    .rect(rect.x, rect.y, rect.w, rect.h, color.to_u32_rgba(), *radius),
                DrawCmd::PushClip(r) => self.paint.push_clip(r.x, r.y, r.w, r.h),
                DrawCmd::PopClip => self.paint.pop_clip(),
                _ => {}
            }
        }

        let areas = Areas {
            top: area_of(&self.tree, self.ids.top),
            viewport: area_of(&self.tree, self.ids.viewport),
            tabs: area_of(&self.tree, self.ids.tabs),
            panel: area_of(&self.tree, self.ids.panel),
            status: area_of(&self.tree, self.ids.status),
        };

        // The viewport, clipped to its own rectangle.
        let vp = areas.viewport;
        self.paint.push_clip(vp.x, vp.y, vp.w, vp.h);
        self.viewport.paint(
            self.world.drawables(),
            vp,
            self.selected,
            u,
            &mut self.paint,
        );
        let hud = format!(
            "{:.0} fps  {:.1} ms  core {:.1} ms",
            self.stats.fps(),
            self.stats.avg_ms(),
            self.stats.core_ms()
        );
        let view = format!(
            "{:?} | {} | {} cubes",
            self.mode,
            if self.viewport.mode2d { "2D" } else { "3D" },
            self.world.box_count()
        );
        let measure: &dyn TextMeasure = &*self.measure;
        let size = 12.0 * u;
        self.paint.text(
            vp.x + 8.0 * u,
            vp.y + 6.0 * u,
            size,
            DIM,
            &fit(measure, &hud, size, vp.w - 16.0 * u),
        );
        self.paint.text(
            vp.x + 8.0 * u,
            vp.y + vp.h - 6.0 * u - size,
            size,
            DIM,
            &fit(measure, &view, size, vp.w - 16.0 * u),
        );
        self.paint.pop_clip();

        let mut ui = Ui {
            out: &mut self.paint,
            measure,
            hot: &mut self.hot,
            unit: u,
        };

        // The top bar: mode buttons, view buttons, version.
        let top = areas.top;
        let (bh, gap) = (40.0 * u, 8.0 * u);
        let by = top.y + (top.h - bh) * 0.5;
        let mut x = top.x + gap;
        let items: [(&str, bool, Action, f32); 4] = [
            (
                "Edit",
                self.mode == Mode::Edit,
                Action::SetMode(Mode::Edit),
                0.0,
            ),
            (
                "Play",
                self.mode == Mode::Play,
                Action::SetMode(Mode::Play),
                16.0 * u,
            ),
            ("3D", !self.viewport.mode2d, Action::Set2D(false), 0.0),
            ("2D", self.viewport.mode2d, Action::Set2D(true), 0.0),
        ];
        let mut after_group = 0.0;
        for (label, active, action, extra) in items {
            let w = (ui.measure.width(label, 15.0 * u) + 24.0 * u).max(56.0 * u);
            if label == "3D" {
                x += after_group;
            }
            ui.button(Area { x, y: by, w, h: bh }, label, active, action);
            x += w + gap;
            if label == "Play" {
                after_group = 16.0 * u;
            }
            let _ = extra;
        }

        // The tab strip.
        let tabs = areas.tabs;
        let tw = (tabs.w - 8.0 * u) / Tab::ALL.len() as f32;
        for (i, t) in Tab::ALL.iter().enumerate() {
            let a = Area {
                x: tabs.x + 4.0 * u + tw * i as f32 + u,
                y: tabs.y + 4.0 * u,
                w: tw - 2.0 * u,
                h: tabs.h - 8.0 * u,
            };
            ui.tab(a, t.label(), self.tab == *t, Action::SetTab(*t));
        }

        // The panel.
        let p = areas.panel;
        let pad = 12.0 * u;
        let inner = Area {
            x: p.x + pad,
            y: p.y + pad,
            w: (p.w - 2.0 * pad).max(0.0),
            h: (p.h - 2.0 * pad).max(0.0),
        };
        ui.out.push_clip(p.x, p.y, p.w, p.h);
        if !matches!(self.tab, Tab::Hierarchy | Tab::Inspector) {
            self.scroll_max = 0.0;
            self.scroll = 0.0;
        }
        match self.tab {
            Tab::Hierarchy => {
                let (ts, rh) = (16.0 * u, 48.0 * u);
                ui.text(inner.x, inner.y, 13.0 * u, DIM, "SCENE");
                let top = inner.y + 24.0 * u;
                let cap = (((inner.y + inner.h) - top) / rh).floor().max(0.0) as usize;
                let total = self.world.row_count();
                // The list scrolls a whole row at a time.
                let max_first = total.saturating_sub(cap);
                self.scroll_max = max_first as f32 * rh;
                self.scroll = self.scroll.clamp(0.0, self.scroll_max);
                let first = ((self.scroll / rh).round() as usize).min(max_first);
                let rest = total - first;
                let shown = if rest > cap && cap > 0 {
                    cap - 1
                } else {
                    rest.min(cap)
                };
                self.world.hierarchy_rows(first, shown, &mut self.rows);
                for (i, r) in self.rows.iter().enumerate() {
                    let row = Area {
                        x: p.x + ROW_INSET * u,
                        y: top + rh * i as f32,
                        w: p.w - 2.0 * ROW_INSET * u,
                        h: rh,
                    };
                    let selected = self.selected == Some(r.entity);
                    if selected {
                        ui.out.rect(
                            row.x,
                            row.y,
                            row.w,
                            row.h,
                            ROW_SELECTED,
                            ROW_RADIUS * u,
                        );
                    }
                    let indent = 16.0 * u * r.depth.min(8) as f32;
                    // The dot says what the row is: green on, white selected, grey disabled.
                    let dot = 8.0 * u;
                    ui.out.rect(
                        inner.x + indent + 2.0 * u,
                        row.y + (rh - dot) * 0.5,
                        dot,
                        dot,
                        match (r.disabled, selected) {
                            (true, _) => DISABLED_TEXT,
                            (false, true) => DOT_SELECTED,
                            (false, false) => DOT_ON,
                        },
                        dot * 0.5,
                    );
                    ui.text_fit(
                        inner.x + indent + 18.0 * u,
                        row.y + (rh - ts) * 0.5,
                        ts,
                        if r.disabled { DISABLED_TEXT } else { TEXT },
                        inner.w - indent - 18.0 * u,
                        &self.world.name_of(r.entity),
                    );
                    ui.hot.push((row, Action::Select(r.entity)));
                }
                if first + shown < total {
                    ui.text(
                        inner.x,
                        top + rh * shown as f32 + (rh - 14.0 * u) * 0.5,
                        14.0 * u,
                        DIM,
                        &format!("+ {} more", total - first - shown),
                    );
                }
            }
            Tab::Inspector => {
                let (ts, rh) = (15.0 * u, 34.0 * u);
                let selected = self.selected.filter(|e| self.world.world().is_alive(*e));
                match selected {
                    Some(e) => {
                        let title =
                            format!("{}  #{}", self.world.name_of(e), e.as_ffi() & 0xFFFF_FFFF);
                        // The button on the title line turns the entity off
                        // and on. It is lit while the entity is disabled
                        // itself; one disabled only by an ancestor still
                        // offers "Disable", and its rows say why.
                        let own = self.world.is_disabled(e);
                        let label = if own { "Enable" } else { "Disable" };
                        let bw = ui.measure.width(label, 15.0 * u) + 24.0 * u;
                        let button = Area {
                            x: inner.x + inner.w - bw,
                            y: inner.y - 6.0 * u,
                            w: bw,
                            h: 36.0 * u,
                        };
                        ui.button(button, label, own, Action::ToggleDisabled(e));
                        let title_w = (inner.w - bw - 8.0 * u).max(0.0);
                        let title_color = if self.world.is_effectively_disabled(e) {
                            DISABLED_TEXT
                        } else {
                            TEXT
                        };
                        ui.text_fit(inner.x, inner.y, 17.0 * u, title_color, title_w, &title);
                        let top = inner.y + 36.0 * u;
                        let rows = self.world.inspect(e);
                        let visible = (((inner.y + inner.h) - top) / rh).floor().max(0.0) as usize;
                        let max_first = rows.len().saturating_sub(visible);
                        self.scroll_max = max_first as f32 * rh;
                        self.scroll = self.scroll.clamp(0.0, self.scroll_max);
                        let first = ((self.scroll / rh).round() as usize).min(max_first);
                        let value_x = inner.x + inner.w * 0.42;
                        for (i, row) in rows.iter().enumerate().skip(first).take(visible) {
                            let y = top + rh * (i - first) as f32;
                            if row.header {
                                ui.out.rect(
                                    p.x + ROW_INSET * u,
                                    y,
                                    p.w - 2.0 * ROW_INSET * u,
                                    rh,
                                    BUTTON,
                                    ROW_RADIUS * u,
                                );
                            }
                            // A component that can be switched off has a
                            // checkbox at the right end of its line, and the
                            // text stops short of it. One that is off is
                            // dimmed: it is still there, but queries do not
                            // see it.
                            let check = row.toggle.map(|t| {
                                (
                                    Area {
                                        x: p.x + p.w - ROW_INSET * u - rh,
                                        y,
                                        w: rh,
                                        h: rh,
                                    },
                                    t,
                                )
                            });
                            let right = check.map_or(inner.x + inner.w, |(a, _)| a.x - 4.0 * u);
                            let x = inner.x + 14.0 * u * f32::from(row.indent);
                            let ty = y + (rh - ts) * 0.5;
                            let label_w = if row.text.is_empty() {
                                right - x
                            } else {
                                (value_x - x - 6.0 * u).max(0.0)
                            };
                            let off = row.toggle.is_some_and(|t| !t.on);
                            let label_color = match (row.header, off) {
                                (true, true) => DISABLED_TEXT,
                                (true, false) => TEXT,
                                (false, _) => DIM,
                            };
                            ui.text_fit(x, ty, ts, label_color, label_w, &row.label);
                            if !row.text.is_empty() {
                                let w = (right - value_x).max(0.0);
                                let field = Area {
                                    x: value_x - 6.0 * u,
                                    y: y + 3.0 * u,
                                    w: w + 6.0 * u,
                                    h: rh - 6.0 * u,
                                };
                                ui.field(field, ts, off, &row.text);
                            }
                            if let Some((hit, t)) = check {
                                let side = 18.0 * u;
                                let (bx, by) =
                                    (hit.x + (hit.w - side) * 0.5, hit.y + (hit.h - side) * 0.5);
                                ui.out.rect(
                                    bx,
                                    by,
                                    side,
                                    side,
                                    if t.on { ACTIVE } else { DISABLED_TEXT },
                                    4.0 * u,
                                );
                                ui.out.rect(
                                    bx + 2.0 * u,
                                    by + 2.0 * u,
                                    side - 4.0 * u,
                                    side - 4.0 * u,
                                    PANEL,
                                    3.0 * u,
                                );
                                if t.on {
                                    ui.out.rect(
                                        bx + 5.0 * u,
                                        by + 5.0 * u,
                                        side - 10.0 * u,
                                        side - 10.0 * u,
                                        ACTIVE,
                                        2.0 * u,
                                    );
                                }
                                ui.hot.push((hit, Action::ToggleComponent(e, t.type_id)));
                            }
                        }
                    }
                    None => {
                        self.scroll_max = 0.0;
                        ui.text_fit(
                            inner.x,
                            inner.y,
                            16.0 * u,
                            TEXT,
                            inner.w,
                            "Nothing selected.",
                        );
                        ui.text_fit(
                            inner.x,
                            inner.y + 40.0 * u,
                            14.0 * u,
                            DIM,
                            inner.w,
                            "Tap a cube in the viewport",
                        );
                        ui.text_fit(
                            inner.x,
                            inner.y + 64.0 * u,
                            14.0 * u,
                            DIM,
                            inner.w,
                            "or a row in the hierarchy.",
                        );
                    }
                }
            }
            Tab::Project => {
                let (ts, rh) = (16.0 * u, 40.0 * u);
                let rows = [
                    ("scenes/", TEXT),
                    ("  demo.scene  (not saved)", DIM),
                    ("assets/", TEXT),
                    ("  (empty)", DIM),
                    ("", DIM),
                    ("Files will come from the project folder.", DIM),
                ];
                for (i, (r, c)) in rows.iter().enumerate() {
                    ui.text_fit(inner.x, inner.y + rh * i as f32, ts, *c, inner.w, r);
                }
            }
            Tab::Console => {
                let (ts, rh) = (14.0 * u, 26.0 * u);
                let s = &self.stats;
                let lines = [
                    format!(
                        "fps {:.1}   frame {:.1} ms   worst {:.1} ms",
                        s.fps(),
                        s.avg_ms(),
                        s.worst_ms()
                    ),
                    format!("core {:.2} ms   paint items {}", s.core_ms(), ui.out.len()),
                    format!(
                        "screen {:.0} x {:.0}   unit {:.2} px",
                        self.size.0, self.size.1, u
                    ),
                    format!("touch: {}", self.last_touch),
                ];
                let mut y = inner.y;
                for l in &lines {
                    ui.text_fit(inner.x, y, ts, TEXT, inner.w, l);
                    y += rh;
                }
                y += 4.0 * u;
                ui.text(inner.x, y + (44.0 * u - ts) * 0.5, ts, DIM, "Cubes");
                let lw = ui.measure.width("Cubes", ts) + 12.0 * u;
                let cw = ((inner.w - lw) / CUBE_COUNTS.len() as f32 - 6.0 * u).max(20.0 * u);
                for (i, n) in CUBE_COUNTS.iter().enumerate() {
                    let a = Area {
                        x: inner.x + lw + (cw + 6.0 * u) * i as f32,
                        y,
                        w: cw,
                        h: 44.0 * u,
                    };
                    ui.button(
                        a,
                        &n.to_string(),
                        self.world.row_count() == *n,
                        Action::SetCount(*n),
                    );
                }
                y += 44.0 * u + 10.0 * u;
                for l in self.log.iter().rev() {
                    if y + ts > inner.y + inner.h {
                        break;
                    }
                    ui.text_fit(inner.x, y, 13.0 * u, DIM, inner.w, l);
                    y += 22.0 * u;
                }
            }
        }
        ui.out.pop_clip();

        // The status bar: what is in the scene at the left, the version in the middle, what the editor is doing at the right.
        let st = areas.status;
        let tag_size = 12.0 * u;
        let tag_h = (st.h - 6.0 * u).max(0.0);
        let tag_y = st.y + (st.h - tag_h) * 0.5;
        let left = format!("{} entities", self.world.row_count());
        let right = if self.mode == Mode::Play { "playing" } else { "editing" };
        let lw = ui.measure.width(&left, tag_size) + 16.0 * u;
        let rw = ui.measure.width(right, tag_size) + 16.0 * u;
        let ver = format!("v{}", self.version);
        let vw = ui.measure.width(&ver, tag_size);
        ui.out.rect(st.x, tag_y, lw, tag_h, TAG, 4.0 * u);
        ui.centered(Area { x: st.x, y: tag_y, w: lw, h: tag_h }, tag_size, TAG_TEXT, &left);
        ui.out.rect(st.x + st.w - rw, tag_y, rw, tag_h, TAG, 4.0 * u);
        ui.centered(Area { x: st.x + st.w - rw, y: tag_y, w: rw, h: tag_h }, tag_size, TAG_TEXT, right);
        if lw + vw + rw + 24.0 * u < st.w {
            ui.text(st.x + (st.w - vw) * 0.5, st.y + (st.h - tag_size) * 0.5, tag_size, DIM, &ver);
        }

        // The selection color is part of the legend of the viewport.
        let _ = SELECTED;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::FixedWidth;

    fn editor() -> Editor {
        Editor::new(1080.0, 2408.0, Box::new(FixedWidth(0.5)))
    }

    /// The checkbox areas the inspector painted, with what a tap on each does.
    fn checkboxes(e: &Editor) -> Vec<(Area, Entity, TypeId)> {
        e.hot
            .iter()
            .filter_map(|(a, act)| match *act {
                Action::ToggleComponent(entity, type_id) => Some((*a, entity, type_id)),
                _ => None,
            })
            .collect()
    }

    fn inspecting(name: &str) -> (Editor, Entity) {
        let mut e = editor();
        let target = e.world.find(name).unwrap();
        e.perform(Action::Select(target));
        e.perform(Action::SetTab(Tab::Inspector));
        e.frame(0.016);
        // The component lines that can be switched come last, below the
        // fold of a phone-sized panel.
        e.scroll = e.scroll_max;
        e.frame(0.016);
        (e, target)
    }

    #[test]
    fn the_inspector_puts_a_checkbox_on_each_line_of_a_component_that_can_be_switched() {
        let (e, target) = inspecting("Cube.001");
        let boxes = checkboxes(&e);
        let mut types: Vec<TypeId> = boxes
            .iter()
            .map(|(_, who, t)| {
                assert_eq!(*who, target);
                *t
            })
            .collect();
        types.sort();
        let mut want = vec![
            TypeId::of::<crate::components::Bob>(),
            TypeId::of::<crate::components::BoxShape>(),
        ];
        want.sort();
        assert_eq!(types, want, "Bob and BoxShape, not LocalTransform or Name");
    }

    #[test]
    fn tapping_a_checkbox_switches_the_component_and_says_so_in_the_log() {
        let (mut e, target) = inspecting("Cube.001");
        let bob = TypeId::of::<crate::components::Bob>();
        let (area, _, _) = *checkboxes(&e).iter().find(|(_, _, t)| *t == bob).unwrap();
        let (x, y) = (area.x + area.w * 0.5, area.y + area.h * 0.5);
        e.apply(Gesture::Tap { x, y });
        assert_eq!(
            e.world.world().is_component_enabled_by_type(target, bob),
            Some(false)
        );
        assert!(
            e.log.iter().any(|l| l == "mid_editor::Bob off on Cube.001"),
            "{:?}",
            e.log
        );
        // The line stays, now off, and a second tap turns it back on.
        e.frame(0.016);
        let (area, _, _) = *checkboxes(&e).iter().find(|(_, _, t)| *t == bob).unwrap();
        e.apply(Gesture::Tap {
            x: area.x + area.w * 0.5,
            y: area.y + area.h * 0.5,
        });
        assert_eq!(
            e.world.world().is_component_enabled_by_type(target, bob),
            Some(true)
        );
        assert!(e.log.iter().any(|l| l == "mid_editor::Bob on on Cube.001"));
    }

    #[test]
    fn switching_a_boxshape_off_from_the_inspector_removes_the_box_from_the_viewport() {
        let (mut e, target) = inspecting("Cube.001");
        let before = e.world.box_count();
        e.perform(Action::ToggleComponent(
            target,
            TypeId::of::<crate::components::BoxShape>(),
        ));
        e.frame(0.016);
        assert_eq!(e.world.box_count(), before - 1);
    }

    #[test]
    fn a_toggle_on_a_dead_entity_or_a_component_it_lacks_does_nothing() {
        let mut e = editor();
        let victim = e.world.find("Cube.002").unwrap();
        let bob = TypeId::of::<crate::components::Bob>();
        e.world.world_mut().despawn(victim);
        let lines = e.log.len();
        e.perform(Action::ToggleComponent(victim, bob));
        let root = e.world.find("Cube").unwrap();
        e.world
            .world_mut()
            .remove_static::<crate::components::Bob>(root);
        e.perform(Action::ToggleComponent(root, bob));
        assert_eq!(e.log.len(), lines, "nothing happened, so nothing is logged");
    }

    #[test]
    fn a_selection_whose_entity_dies_is_cleared_at_the_next_frame() {
        let mut e = editor();
        let victim = e.world.find("Cube.002").unwrap();
        e.selected = Some(victim);
        e.world.world_mut().despawn(victim);
        e.frame(0.016);
        assert_eq!(e.selected, None);
    }

    #[test]
    fn a_selection_follows_an_entity_play_despawned_and_exit_brought_back() {
        let mut e = editor();
        let victim = e.world.find("Cube.003").unwrap();
        e.perform(Action::SetMode(Mode::Play));
        e.perform(Action::Select(victim));
        e.world.world_mut().despawn(victim);
        e.frame(0.016);
        assert_eq!(
            e.selected,
            Some(victim),
            "kept while playing, so that leaving play can move it"
        );
        e.perform(Action::SetMode(Mode::Edit));
        let now = e.world.find("Cube.003").unwrap();
        assert_ne!(now, victim);
        assert_eq!(e.selected, Some(now));
        e.frame(0.016);
        assert_eq!(e.selected, Some(now), "and it stays");
        assert!(e
            .log
            .iter()
            .any(|l| l.contains("1 revived, 0 removed, 0 failed")));
    }

    #[test]
    fn a_selection_that_play_never_touched_is_left_alone_by_exit() {
        let mut e = editor();
        let keep = e.world.find("Cube.001").unwrap();
        let victim = e.world.find("Cube.003").unwrap();
        e.perform(Action::SetMode(Mode::Play));
        e.perform(Action::Select(keep));
        e.world.world_mut().despawn(victim);
        e.perform(Action::SetMode(Mode::Edit));
        assert_eq!(e.selected, Some(keep));
    }

    #[test]
    fn a_selection_on_something_play_spawned_is_cleared_after_play() {
        let mut e = editor();
        e.perform(Action::SetMode(Mode::Play));
        let extra = e.world.world_mut().spawn();
        e.perform(Action::Select(extra));
        assert_eq!(e.selected, Some(extra));
        e.perform(Action::SetMode(Mode::Edit));
        e.frame(0.016);
        assert_eq!(e.selected, None, "nothing was revived for it to follow");
    }

    #[test]
    fn a_dead_selection_kept_during_play_shows_as_nothing_selected() {
        let mut e = editor();
        let victim = e.world.find("Cube.002").unwrap();
        e.perform(Action::SetMode(Mode::Play));
        e.perform(Action::Select(victim));
        e.perform(Action::SetTab(Tab::Inspector));
        e.world.world_mut().despawn(victim);
        e.frame(0.016);
        assert_eq!(e.selected, Some(victim));
        let p = e.paint();
        assert!(p
            .items
            .iter()
            .any(|i| p.text_of(i) == Some("Nothing selected.")));
    }

    #[test]
    fn a_log_line_with_nothing_to_report_stays_short() {
        let mut e = editor();
        e.perform(Action::SetMode(Mode::Play));
        e.perform(Action::SetMode(Mode::Edit));
        let line = e.log.iter().find(|l| l.starts_with("restored")).unwrap();
        assert!(!line.contains('('), "{line}");
    }

    #[test]
    fn selecting_a_dead_entity_does_nothing() {
        let mut e = editor();
        let victim = e.world.find("Cube.002").unwrap();
        e.world.world_mut().despawn(victim);
        e.perform(Action::Select(victim));
        assert_eq!(e.selected, None);
    }

    #[test]
    fn the_inspector_ignores_a_selection_that_died_before_the_frame() {
        let mut e = editor();
        let victim = e.world.find("Cube.002").unwrap();
        e.selected = Some(victim);
        e.perform(Action::SetTab(Tab::Inspector));
        e.world.world_mut().despawn(victim);
        e.build_paint();
        let p = e.paint();
        assert!(p
            .items
            .iter()
            .any(|i| p.text_of(i) == Some("Nothing selected.")));
    }
}
