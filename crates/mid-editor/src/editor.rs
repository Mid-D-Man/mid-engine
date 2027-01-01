// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "editor.rs"
// ============================================================================
//! The editor: panels on `mid-ui`, the viewport, touch routing and the paint
//! list for one frame.

mod interact;
mod prefab_view;
mod scene_view;

use std::any::TypeId;
use std::time::Instant;

use mid_ui::{
    draw, layout, progress_fill, progress_sweep, AxisGizmo, Caps, Color32, DrawCmd, Flow,
    GizmoAxis, Insets, Key, LazyRows, NodeId, NumberField, Point, PointerEvent, PointerPhase, Rect, ScrollState, Size,
    Sizing, Slider, Style, Tree, UiEvent, UiState,
};

use crate::camera::Area;
use crate::hot::Hot;
use crate::input::{Gesture, Phase, Tracker};
use crate::inspect::{Row, Toggle};
use crate::paint::{rgba, PaintList};
use crate::level::LevelFile;
use crate::prefabs::Shelf;
use crate::stats::Stats;
use crate::text::{fit, TextMeasure};
use crate::viewport::{Viewport, SELECTED};
use crate::world::{NewShape, EditorWorld, HierarchyRow};
use mid_ecs::Entity;
use mid_prefab::{ApplyTo, Unpack};

use interact::{ActiveField, FieldId};
use prefab_view::{About, ProjectView};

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
/// A button or key while a finger is on it.
const PRESSED: u32 = rgba(0x48, 0x50, 0x59, 0xFF);
/// The bar that says how far down a list is.
const SCROLLBAR: u32 = rgba(0x8E, 0x99, 0x9F, 0x80);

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
/// How long a finger rests on a row before the row shows it, in seconds, so
/// that rows do not light up at the start of every scroll.
const ROW_PRESS_DELAY: f32 = 0.1;
/// The keypad's widest width, row height and spacing, in UI units.
const KEYPAD_WIDTH: f32 = 360.0;
const KEYPAD_ROW: f32 = 48.0;
const KEYPAD_GAP: f32 = 6.0;
/// The add menu's width, row height and padding, in UI units.
const MENU_WIDTH: f32 = 200.0;
const MENU_ROW: f32 = 40.0;
const MENU_PAD: f32 = 6.0;
/// How long the gallery's pretend load takes, and how long its busy bar takes
/// to cross, in seconds.
const LOAD_SECONDS: f64 = 2.0;
/// The axis gizmo, in UI units: the square it is touched in, how far a ball
/// sits from the middle, a ball's radius and how far past it a tap counts.
const GIZMO_SIDE: f32 = 96.0;
const GIZMO_REACH: f32 = 32.0;
const GIZMO_BALL: f32 = 11.0;
const GIZMO_SLOP: f32 = 6.0;
/// The colors of the x, y and z balls.
const GIZMO_COLORS: [u32; 3] = [
    rgba(226, 78, 78, 255),
    rgba(96, 200, 96, 255),
    rgba(86, 140, 230, 255),
];
/// The slider's knob across, in UI units.
const KNOB: f32 = 20.0;
const SWEEP_SECONDS: f64 = 1.4;
/// What a dialog dims the screen with.
const SCRIM: u32 = rgba(0x00, 0x00, 0x00, 0x99);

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
    /// Closes the row's children in the hierarchy, or opens them.
    ToggleCollapsed(Entity),
    /// Opens or closes the hierarchy's add menu.
    ToggleAddMenu,
    /// Adds an entity of this shape, under the selection (`child`) or at the
    /// top level.
    Add { shape: NewShape, child: bool },
    /// Shows or hides the ground grid.
    ToggleGrid,
    /// Starts the gallery's pretend load.
    RunLoad,
    /// Asks whether to reset the scene.
    AskReset,
    /// Puts the demo scene back.
    ResetScene,
    /// Takes the entity and what is under it out of the world.
    Delete(Entity),
    /// Keeps the entity and what is under it as a prefab, asking about links
    /// if there is something to ask.
    MakePrefab(Entity),
    /// The same, keeping placed prefabs as links (`true`) or copying them in.
    MakePrefabAs(Entity, bool),
    /// Shows the widgets or the prefabs on the project tab.
    ShowProject(ProjectView),
    /// Places a copy of the prefab this key stands for.
    PlacePrefab(u32),
    /// Places one under the selection.
    PlaceChildPrefab(u32),
    /// Opens the choices for the instance the entity is part of.
    PrefabMenu(Entity),
    /// Opens the choices for one changed component.
    ComponentMenu(Entity, TypeId),
    /// Puts back what was spawned.
    Revert(Entity, About),
    /// Writes changes into a prefab, asking which if there is a choice.
    AskApply(Entity, About),
    /// Writes them into the target of this index.
    Apply(Entity, About, usize),
    /// Saves the instance as a variant.
    SaveVariant(Entity),
    /// Turns the instance into ordinary entities.
    Unpack(Entity, Unpack),
    /// Copies the prefab's text.
    CopyPrefab(u32),
    /// Writes the scene, asking first if the file there could not be read.
    SaveScene,
    /// Writes the scene over a file that could not be read.
    ReplaceSceneFile,
    /// Asks whether to go back to the saved scene.
    AskLoadScene,
    /// Puts the saved scene back.
    LoadScene,
    /// Copies the scene's text.
    CopyScene,
    /// Asks whether to delete the prefab.
    AskDeletePrefab(u32),
    /// Deletes the prefab and its file.
    DeletePrefab(u32),
    /// Switches the entity's component of this type off, or on if it is off:
    /// the checkbox on a component's line in the inspector.
    ToggleComponent(Entity, TypeId),
    SetCount(usize),
}

/// What a dialog asks before it is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Confirm {
    ResetScene,
    LoadScene,
    ReplaceSceneFile,
    DeletePrefab(u32),
}

impl Confirm {
    /// What saying yes does.
    fn action(self) -> Action {
        match self {
            Confirm::ResetScene => Action::ResetScene,
            Confirm::LoadScene => Action::LoadScene,
            Confirm::ReplaceSceneFile => Action::ReplaceSceneFile,
            Confirm::DeletePrefab(key) => Action::DeletePrefab(key),
        }
    }

    /// The question, what it costs in one or two lines, and the button that
    /// says yes.
    fn words(self, shelf: &Shelf) -> (String, [String; 2], &'static str) {
        match self {
            Confirm::ResetScene => (
                "Reset the scene?".to_string(),
                [
                    "What you added or changed is lost.".to_string(),
                    String::new(),
                ],
                "Reset",
            ),
            Confirm::LoadScene => (
                "Load the saved scene?".to_string(),
                [
                    "Changes since the last save are lost.".to_string(),
                    String::new(),
                ],
                "Load",
            ),
            Confirm::ReplaceSceneFile => (
                "Replace the saved scene?".to_string(),
                [
                    "That file could not be read. It is lost.".to_string(),
                    String::new(),
                ],
                "Replace",
            ),
            Confirm::DeletePrefab(key) => {
                let name = shelf.name_of(key).unwrap_or("the prefab");
                let users = shelf.library().dependants(name);
                let used = match users.as_slice() {
                    [] => String::new(),
                    users => format!("Needed by {}.", users.join(", ")),
                };
                (
                    format!("Delete {name}?"),
                    ["Its file goes. Placed copies stay.".to_string(), used],
                    "Delete",
                )
            }
        }
    }
}

/// What a node of the hit tree is.
#[derive(Clone, Debug, PartialEq)]
enum Widget {
    /// A button, tab, chip, row or checkbox.
    Button(Action),
    /// The panel of a tab with a list: a drag anywhere on it scrolls.
    Panel,
    /// Where the rows of the list are, and can be touched.
    List,
    /// A number of the inspector.
    Field(FieldId),
    /// The play speed slider of the gallery.
    Speed,
    /// The axis gizmo in the corner of the viewport.
    Gizmo,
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

/// A small drawing context: where to paint, how to measure text, what can be
/// touched.
struct Ui<'a> {
    out: &'a mut PaintList,
    measure: &'a dyn TextMeasure,
    hot: &'a mut Hot<Widget>,
    /// The node a finger is on, and for how long.
    press: Option<(NodeId, f32)>,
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

    fn pressed(&self, node: NodeId, after: f32) -> bool {
        self.press
            .is_some_and(|(n, held)| n == node && held >= after)
    }

    /// Declares something a tap acts on, inside `under`.
    fn target(&mut self, under: Option<(NodeId, Area)>, a: Area, action: Action) -> NodeId {
        self.hot
            .put(Widget::Button(action), under, a, Caps::PRESS, false)
    }

    /// Declares a panel that scrolls its list.
    fn panel(&mut self, a: Area) -> (NodeId, Area) {
        (self.hot.put(Widget::Panel, None, a, Caps::DRAG_Y, true), a)
    }

    /// Declares where the list of `panel` is: rows outside it are not touched.
    fn list(&mut self, panel: (NodeId, Area), a: Area) -> (NodeId, Area) {
        let node = self
            .hot
            .put(Widget::List, Some(panel), a, Caps::NONE, true);
        (node, a)
    }

    fn button(
        &mut self,
        under: Option<(NodeId, Area)>,
        a: Area,
        label: &str,
        active: bool,
        action: Action,
    ) {
        let node = self.target(under, a, action);
        let fill = match (self.pressed(node, 0.0), active) {
            (true, _) => PRESSED,
            (false, true) => ACTIVE,
            (false, false) => BUTTON,
        };
        self.out
            .rect(a.x, a.y, a.w, a.h, fill, BUTTON_RADIUS * self.unit);
        self.centered(a, 15.0 * self.unit, TEXT, label);
    }

    /// A tab: a blue pill when it is the one showing, plain text when not.
    fn tab(&mut self, a: Area, label: &str, active: bool, action: Action) {
        let node = self.target(None, a, action);
        if active {
            self.out
                .rect(a.x, a.y, a.w, a.h, ROW_SELECTED, BUTTON_RADIUS * self.unit);
        } else if self.pressed(node, 0.0) {
            self.out
                .rect(a.x, a.y, a.w, a.h, PRESSED, BUTTON_RADIUS * self.unit);
        }
        self.centered(a, 15.0 * self.unit, if active { TEXT } else { DIM }, label);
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

    /// A number that can be changed: the value box with a bar under it, or,
    /// while it is typed into, a ring around it with the caret or selection.
    fn number(&mut self, a: Area, size: f32, dim: bool, value: f64, typing: Option<&NumberField>) {
        let u = self.unit;
        let pad = 6.0 * u;
        let room = (a.w - 2.0 * pad).max(0.0);
        let text_y = a.y + (a.h - size) * 0.5;
        match typing {
            Some(input) => {
                self.out.rect(a.x, a.y, a.w, a.h, ACTIVE, 4.0 * u);
                self.out.rect(
                    a.x + 1.5 * u,
                    a.y + 1.5 * u,
                    a.w - 3.0 * u,
                    a.h - 3.0 * u,
                    FIELD,
                    3.0 * u,
                );
                let text = input.display();
                let at = |i: usize| {
                    self.measure
                        .width(&text[..i.min(text.len())], size)
                        .min(room)
                };
                match input.selection().filter(|r| !r.is_empty()) {
                    Some(r) => {
                        let (from, to) = (at(r.start), at(r.end));
                        self.out
                            .rect(a.x + pad + from, text_y, to - from, size, ACTIVE, 0.0);
                    }
                    None => {
                        let x = at(input.caret().unwrap_or(text.len()));
                        self.out
                            .rect(a.x + pad + x, text_y, 1.5 * u, size, TEXT, 0.0);
                    }
                }
                self.text_fit(a.x + pad, text_y, size, TEXT, room, &text);
            }
            None => {
                self.out.rect(a.x, a.y, a.w, a.h, FIELD, 4.0 * u);
                self.out.rect(
                    a.x + 4.0 * u,
                    a.y + a.h - 2.0 * u,
                    (a.w - 8.0 * u).max(0.0),
                    1.5 * u,
                    ACTIVE,
                    0.0,
                );
                let color = if dim { DISABLED_TEXT } else { VALUE };
                self.text_fit(a.x + pad, text_y, size, color, room, &format!("{value:.2}"));
            }
        }
    }

    /// The bar at the right edge of a list that does not all fit.
    fn scrollbar(&mut self, list: Area, content: f32, offset: f32) {
        let u = self.unit;
        if content <= list.h + 0.5 {
            return;
        }
        let h = (list.h * list.h / content).max(24.0 * u).min(list.h);
        let y = list.y + (list.h - h) * (offset / (content - list.h)).clamp(0.0, 1.0);
        self.out
            .rect(list.x + list.w - 5.0 * u, y, 3.0 * u, h, SCROLLBAR, 1.5 * u);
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
    /// Where the panel's list is, in pixels, and the fling it may be in.
    scroll: ScrollState<f32>,
    rows: Vec<HierarchyRow>,
    viewport: Viewport,
    tracker: Tracker,
    stats: Stats,
    time: f32,
    paint: PaintList,
    /// What can be touched, and which finger is doing what to it.
    hot: Hot<Widget>,
    ui: UiState<f32>,
    events: Vec<UiEvent<f32>>,
    field: Option<ActiveField>,
    /// How much of each edge of the screen the system draws over.
    insets: Insets<f32>,
    /// Whether the hierarchy's add menu is open, and what the items of the
    /// menu that shows do.
    menu: bool,
    menu_items: Vec<Action>,
    /// A menu of choices about a prefab, if one is open.
    choices: Option<Vec<(String, Action)>>,
    /// Where the button that was last tapped is: choices open beside it.
    anchor: Area,
    /// Where the changes of the last apply that asked can go.
    targets: Vec<ApplyTo>,
    /// An entity whose row is to be scrolled into sight.
    reveal: Option<Entity>,
    /// How many cubes the scene was last made with: what a reset goes back to.
    demo_count: usize,
    /// How fast play runs.
    speed: Slider,
    /// When the gallery's pretend load began.
    load: Option<f32>,
    /// What the dialog that is up asks, if one is.
    confirm: Option<Confirm>,
    /// The prefabs. Not part of the world: a reset keeps them.
    shelf: Shelf,
    /// The scene's file.
    level: LevelFile,
    /// What the project tab shows.
    project: ProjectView,
    /// A prefab whose row is to be scrolled into sight.
    reveal_prefab: Option<u32>,
    /// The node a finger went down on, and when.
    press: Option<(NodeId, f32)>,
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
        let (tree, ids) = Self::build_tree(w, h, unit, Insets::ZERO);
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
            scroll: interact::scroll_state(unit),
            rows: Vec::new(),
            viewport: Viewport::default(),
            tracker: Tracker::new(10.0 * unit),
            stats: Stats::default(),
            time: 0.0,
            paint: PaintList::new(),
            hot: Hot::new(w, h),
            ui: UiState::new(10.0 * unit),
            events: Vec::new(),
            field: None,
            insets: Insets::ZERO,
            menu: false,
            menu_items: Vec::new(),
            choices: None,
            anchor: Area::default(),
            targets: Vec::new(),
            reveal: None,
            demo_count: 12,
            speed: Slider::new(1.0, 0.0, 2.0).with_step(0.05),
            load: None,
            confirm: None,
            shelf: Shelf::default(),
            level: LevelFile::default(),
            project: ProjectView::Widgets,
            reveal_prefab: None,
            press: None,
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

    fn build_tree(w: f32, h: f32, unit: f32, insets: Insets<f32>) -> (Tree<f32>, Ids) {
        let fill = |weight: f32| Sizing::Fill(weight);
        let gap = CARD_GAP * unit;
        let radius = CARD_RADIUS * unit;
        // The window: padding and a gap that show its color between the cards.
        let mut tree = Tree::new(Style {
            flow: Flow::Column,
            background: color(BG),
            padding: Insets {
                left: gap + insets.left,
                top: gap + insets.top,
                right: gap + insets.right,
                bottom: gap + insets.bottom,
            },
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
        self.rebuild_layout();
    }

    /// Says how much of each edge of the screen the system draws over (a
    /// navigation bar, a status bar, a notch), in pixels: everything is laid
    /// out inside what is left. A value that is not a number or is negative
    /// counts as none, and no edge takes more than a quarter of its side.
    pub fn set_insets(&mut self, left: f32, top: f32, right: f32, bottom: f32) {
        let (w, h) = self.size;
        let fit = |v: f32, side: f32| {
            if v.is_finite() {
                v.clamp(0.0, side * 0.25)
            } else {
                0.0
            }
        };
        let insets = Insets {
            left: fit(left, w),
            top: fit(top, h),
            right: fit(right, w),
            bottom: fit(bottom, h),
        };
        if insets == self.insets {
            return;
        }
        self.insets = insets;
        self.rebuild_layout();
        self.build_paint();
    }

    /// Lays the screen out afresh, for a new size or new insets.
    fn rebuild_layout(&mut self) {
        let (width, height) = self.size;
        // The nodes are about to be replaced: end what holds on to them.
        self.finish_edit();
        self.menu = false;
        self.choices = None;
        self.cancel_pointers();
        let before = self.unit;
        self.unit = Self::unit_for(width, height);
        self.tracker.slop = 10.0 * self.unit;
        self.ui.set_slop(10.0 * self.unit);
        let mut scroll = interact::scroll_state(self.unit);
        scroll.set_extent(f32::MAX, 0.0);
        scroll.scroll_to(self.scroll.offset() * self.unit / before);
        self.scroll = scroll;
        self.hot = Hot::new(width, height);
        self.press = None;
        let (tree, ids) = Self::build_tree(width, height, self.unit, self.insets);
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
        let pointer = id as u32;
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        self.ui.pointer(
            self.hot.tree(),
            PointerEvent {
                id: pointer,
                phase: match phase {
                    Phase::Down => PointerPhase::Down,
                    Phase::Move => PointerPhase::Move,
                    Phase::Up => PointerPhase::Up,
                    Phase::Cancel => PointerPhase::Cancel,
                },
                pos: Point::new(x, y),
                time: self.time,
            },
            &mut events,
        );
        // A finger that went down on the UI is the UI's until it lifts. The
        // others move the world.
        let ui_owns = phase == Phase::Down && self.ui.owns(pointer);
        // What the UI did comes first: a tap in the viewport ends the field
        // being typed into before it selects something else.
        self.on_ui(events, (x, y));

        let mut found = std::mem::take(&mut self.gestures);
        found.clear();
        // For a finger of the UI's, drop what the tracker may still hold
        // under the same number.
        let phase = if ui_owns { Phase::Cancel } else { phase };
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
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        self.ui.cancel_all(&mut events);
        self.on_ui(events, (0.0, 0.0));
    }

    /// A gesture of the fingers that are not on the UI.
    fn apply(&mut self, g: Gesture) {
        let vp = area_of(&self.tree, self.ids.viewport);
        match g {
            Gesture::Tap { x, y } => {
                self.last_touch = format!("tap {x:.0},{y:.0}");
                if vp.contains(x, y) {
                    let hit =
                        self.viewport
                            .pick(self.world.drawables(), vp, x, y, 20.0 * self.unit);
                    self.selected = hit;
                    match hit {
                        Some(e) => {
                            self.world.reveal(e);
                            self.reveal = Some(e);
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
        // Nothing typed is lost to whatever the action does.
        self.finish_edit();
        // Anything done closes the menu that is open.
        let was_open = std::mem::take(&mut self.menu);
        self.choices = None;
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
                self.scroll.scroll_to(0.0);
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
            Action::ToggleCollapsed(e) => self.world.toggle_collapsed(e),
            Action::ToggleAddMenu => self.menu = !was_open,
            Action::Add { shape, child } => {
                let parent = self.selected.filter(|_| child);
                let at = self.viewport.orbit.target;
                let e = self.world.add(shape, parent, [at[0], at[1] + 2.0, at[2]]);
                self.selected = Some(e);
                self.reveal = Some(e);
                let line = format!("added {}", self.world.name_of(e));
                self.log(line);
            }
            Action::Delete(e) => {
                let name = self.world.name_of(e);
                if self.world.delete(e) {
                    self.selected = self
                        .selected
                        .filter(|s| self.world.world().is_alive(*s));
                    self.log(format!("deleted {name}"));
                }
            }
            Action::MakePrefab(e) => self.ask_make_prefab(e),
            Action::MakePrefabAs(e, keep_links) => self.make_prefab(e, keep_links),
            Action::ShowProject(view) => {
                self.project = view;
                self.scroll.scroll_to(0.0);
            }
            Action::PlacePrefab(key) => self.place_prefab(key, false),
            Action::PlaceChildPrefab(key) => self.place_prefab(key, true),
            Action::PrefabMenu(e) => self.prefab_menu(e),
            Action::ComponentMenu(e, component) => self.component_menu(e, component),
            Action::Revert(e, about) => self.revert_prefab(e, about),
            Action::AskApply(e, about) => self.ask_apply(e, about),
            Action::Apply(e, about, target) => self.apply_to(e, about, target),
            Action::SaveVariant(e) => self.save_variant(e),
            Action::Unpack(e, how) => self.unpack_prefab(e, how),
            Action::CopyPrefab(key) => self.copy_prefab(key),
            Action::AskDeletePrefab(key) => self.confirm = Some(Confirm::DeletePrefab(key)),
            Action::SaveScene => {
                if self.level.unreadable() {
                    self.confirm = Some(Confirm::ReplaceSceneFile);
                } else {
                    self.save_scene();
                }
            }
            Action::ReplaceSceneFile => {
                self.confirm = None;
                self.save_scene();
            }
            Action::AskLoadScene => {
                if self.level.saved().is_some() {
                    self.confirm = Some(Confirm::LoadScene);
                } else {
                    self.log("there is no saved scene yet".to_string());
                }
            }
            Action::LoadScene => {
                self.confirm = None;
                self.load_saved_scene();
            }
            Action::CopyScene => self.copy_scene(),
            Action::DeletePrefab(key) => self.delete_prefab(key),
            Action::ToggleGrid => self.viewport.hide_grid = !self.viewport.hide_grid,
            Action::RunLoad => self.load = Some(self.time),
            Action::AskReset => self.confirm = Some(Confirm::ResetScene),
            Action::ResetScene => {
                self.confirm = None;
                self.perform(Action::SetCount(self.demo_count));
            }
            Action::SetCount(n) => {
                self.demo_count = n;
                self.world = EditorWorld::demo(n);
                if self.mode == Mode::Play {
                    self.world.enter_play();
                }
                self.selected = None;
                self.scroll.scroll_to(0.0);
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
        self.scroll.step(dt);
        let started = now();
        if self.mode == Mode::Play {
            self.world.step(dt * self.speed.value() as f32);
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
        self.hot.begin();
        let typing = self.field.as_ref().is_some_and(|f| f.input.is_editing());
        let press = self
            .press
            .map(|(node, since)| (node, self.time - since));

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
        // The axis gizmo, in the top right corner, over the scene.
        let gizmo = gizmo_in(vp, u);
        let side = GIZMO_SIDE * u;
        self.hot.put(
            Widget::Gizmo,
            None,
            Area {
                x: gizmo.center.x - side * 0.5,
                y: gizmo.center.y - side * 0.5,
                w: side,
                h: side,
            },
            Caps::PRESS | Caps::DRAG_X | Caps::DRAG_Y,
            false,
        );
        let (right, up, forward) = self.viewport.view_basis();
        for b in gizmo.balls(right, up, forward) {
            let color = GIZMO_COLORS[b.axis.index()];
            let (cx, cy, r) = (b.center.x, b.center.y, gizmo.ball);
            // Solid unless it is behind the middle; then only a ring.
            let solid = b.depth <= 1.0e-3;
            if solid {
                self.paint
                    .rect(cx - r, cy - r, 2.0 * r, 2.0 * r, color, r);
            } else {
                let at = |i: usize| {
                    let a = i as f32 / 16.0 * std::f32::consts::TAU;
                    (cx + r * a.cos(), cy + r * a.sin())
                };
                for i in 0..16 {
                    let (p, q) = (at(i), at(i + 1));
                    self.paint.line(p.0, p.1, q.0, q.1, 1.5 * u, color);
                }
            }
            let (label, size) = (b.axis.label(), 11.0 * u);
            let w = self.measure.width(label, size);
            self.paint.text(
                cx - w * 0.5,
                cy - size * 0.5,
                size,
                if solid { TEXT } else { color },
                label,
            );
        }
        let hud = format!(
            "{:.0} fps  {:.1} ms  core {:.1} ms",
            self.stats.fps(),
            self.stats.avg_ms(),
            self.stats.core_ms()
        );
        let view = format!(
            "{:?} | {} | {} cubes",
            self.mode,
            if self.viewport.mode2d {
                match self.viewport.ortho.from {
                    GizmoAxis::PosY => "2D top",
                    GizmoAxis::NegY => "2D bottom",
                    GizmoAxis::PosZ => "2D front",
                    GizmoAxis::NegZ => "2D back",
                    GizmoAxis::PosX => "2D right",
                    GizmoAxis::NegX => "2D left",
                }
            } else {
                "3D"
            },
            self.world.box_count()
        );
        let measure: &dyn TextMeasure = &*self.measure;
        let size = 12.0 * u;
        // A host may draw all text after all shapes, so text under the keypad
        // would show through it: none is written there while it is up.
        if !typing {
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
        }
        self.paint.pop_clip();

        let mut ui = Ui {
            out: &mut self.paint,
            measure,
            hot: &mut self.hot,
            press,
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
            ui.button(None, Area { x, y: by, w, h: bh }, label, active, action);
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
        // A list runs from `top` to the foot of the panel.
        let list_from = |top: f32| Area {
            x: p.x,
            y: top,
            w: p.w,
            h: (p.y + p.h - ROW_INSET * u - top).max(0.0),
        };
        let mut listed = false;
        let mut add_anchor = None;
        ui.out.push_clip(p.x, p.y, p.w, p.h);
        match self.tab {
            Tab::Hierarchy => {
                let (ts, rh) = (16.0 * u, 48.0 * u);
                ui.text(inner.x, inner.y + 4.0 * u, 13.0 * u, DIM, "SCENE");
                let list = list_from(inner.y + 36.0 * u);
                let rows = LazyRows::new(self.world.row_count(), rh, 0.0);
                self.scroll.set_extent(rows.extent(), list.h);
                // Bring a row that was just made or picked into sight.
                if let Some(row) = self.reveal.take().and_then(|e| self.world.row_of(e)) {
                    let top = rows.row_top(row);
                    let at = self.scroll.offset();
                    if top < at {
                        self.scroll.scroll_to(top);
                    } else if top + rh > at + list.h {
                        self.scroll.scroll_to(top + rh - list.h);
                    }
                }
                let offset = self.scroll.offset();
                let range = rows.visible(offset, list.h);
                self.world
                    .hierarchy_rows(range.start, range.len(), &mut self.rows);
                let panel = ui.panel(p);
                let add = Area {
                    x: inner.x + inner.w - 44.0 * u,
                    y: inner.y - 6.0 * u,
                    w: 44.0 * u,
                    h: 36.0 * u,
                };
                ui.button(Some(panel), add, "+", self.menu, Action::ToggleAddMenu);
                add_anchor = Some(add);
                let under = ui.list(panel, list);
                listed = true;
                ui.out.push_clip(list.x, list.y, list.w, list.h);
                for (i, r) in self.rows.iter().enumerate() {
                    let row = Area {
                        x: p.x + ROW_INSET * u,
                        y: list.y + rows.row_top(range.start + i) - offset,
                        w: p.w - 2.0 * ROW_INSET * u,
                        h: rh,
                    };
                    let node = ui.target(Some(under), row, Action::Select(r.entity));
                    let selected = self.selected == Some(r.entity);
                    let fill = if selected {
                        Some(ROW_SELECTED)
                    } else if ui.pressed(node, ROW_PRESS_DELAY) {
                        Some(PRESSED)
                    } else {
                        None
                    };
                    if let Some(fill) = fill {
                        ui.out
                            .rect(row.x, row.y, row.w, row.h, fill, ROW_RADIUS * u);
                    }
                    let indent = 16.0 * u * r.depth.min(8) as f32;
                    // A row with children has a mark that opens and closes
                    // them: down when open, to the right when closed.
                    if r.has_children {
                        let hit = Area {
                            x: inner.x + indent - 8.0 * u,
                            y: row.y,
                            w: 32.0 * u,
                            h: rh,
                        };
                        ui.target(Some(under), hit, Action::ToggleCollapsed(r.entity));
                        let (cx, cy) = (inner.x + indent + 5.0 * u, row.y + rh * 0.5);
                        let points = if r.collapsed {
                            [(-2.5, -5.0), (2.5, 0.0), (-2.5, 5.0)]
                        } else {
                            [(-5.0, -2.5), (0.0, 2.5), (5.0, -2.5)]
                        };
                        for two in points.windows(2) {
                            ui.out.line(
                                cx + two[0].0 * u,
                                cy + two[0].1 * u,
                                cx + two[1].0 * u,
                                cy + two[1].1 * u,
                                1.5 * u,
                                TEXT,
                            );
                        }
                    }
                    // The dot says what the row is: green on, white selected, grey disabled.
                    let dot = 8.0 * u;
                    ui.out.rect(
                        inner.x + indent + 18.0 * u,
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
                        inner.x + indent + 34.0 * u,
                        row.y + (rh - ts) * 0.5,
                        ts,
                        if r.disabled { DISABLED_TEXT } else { TEXT },
                        inner.w - indent - 34.0 * u,
                        &self.world.name_of(r.entity),
                    );
                }
                ui.out.pop_clip();
                ui.scrollbar(list, rows.extent(), offset);
            }
            Tab::Inspector => {
                let selected = self.selected.filter(|e| self.world.world().is_alive(*e));
                match selected {
                    Some(e) => {
                        let title =
                            format!("{}  #{}", self.world.name_of(e), e.as_ffi() & 0xFFFF_FFFF);
                        // The button on the title line turns the entity off
                        // and on. It is lit while the entity is disabled
                        // itself; one disabled only by an ancestor still
                        // offers "Disable", and its rows say why.
                        let panel = ui.panel(p);
                        let own = self.world.is_disabled(e);
                        let label = if own { "Enable" } else { "Disable" };
                        let bw = ui.measure.width(label, 15.0 * u) + 24.0 * u;
                        let button = Area {
                            x: inner.x + inner.w - bw,
                            y: inner.y - 6.0 * u,
                            w: bw,
                            h: 36.0 * u,
                        };
                        ui.button(Some(panel), button, label, own, Action::ToggleDisabled(e));
                        let mut taken = bw;
                        // On a prefab instance, the button beside it offers
                        // what can be done with that.
                        let placed = mid_prefab::instance_root(self.world.world(), e);
                        if placed.is_some() {
                            let pw = ui.measure.width("Prefab", 15.0 * u) + 24.0 * u;
                            let prefab = Area {
                                x: button.x - pw - 6.0 * u,
                                w: pw,
                                ..button
                            };
                            ui.button(Some(panel), prefab, "Prefab", false, Action::PrefabMenu(e));
                            taken += pw + 6.0 * u;
                        }
                        let title_w = (inner.w - taken - 8.0 * u).max(0.0);
                        let title_color = if self.world.is_effectively_disabled(e) {
                            DISABLED_TEXT
                        } else {
                            TEXT
                        };
                        ui.text_fit(inner.x, inner.y, 17.0 * u, title_color, title_w, &title);
                        let list = list_from(inner.y + 36.0 * u);
                        let rows = self.world.inspect(e);
                        let lines = LazyRows::new(rows.len(), 34.0 * u, 0.0);
                        self.scroll.set_extent(lines.extent(), list.h);
                        let offset = self.scroll.offset();
                        let under = ui.list(panel, list);
                        listed = true;
                        ui.out.push_clip(list.x, list.y, list.w, list.h);
                        for (i, row) in rows.iter().enumerate() {
                            let line = InspectorLine {
                                entity: e,
                                row,
                                panel: p,
                                inner,
                                y: list.y + lines.row_top(i) - offset,
                                height: lines.row_height,
                                list: under,
                            };
                            line.put(&mut ui, self.field.as_ref());
                        }
                        ui.out.pop_clip();
                        ui.scrollbar(list, lines.extent(), offset);
                    }
                    None => {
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
            Tab::Project if self.project == ProjectView::Prefabs => {
                let panel = ui.panel(p);
                prefab_view::chips(&mut ui, inner, self.project);
                let list = list_from(inner.y + 24.0 * u);
                listed = true;
                let at = prefab_view::Place { panel, inner, list };
                let reveal = self.reveal_prefab.take();
                let child = self
                    .selected
                    .is_some_and(|e| self.world.world().is_alive(e));
                prefab_view::paint_list(&mut ui, &self.shelf, &mut self.scroll, reveal, child, at);
            }
            Tab::Project if self.project == ProjectView::Scene => {
                ui.panel(p);
                prefab_view::chips(&mut ui, inner, self.project);
                scene_view::paint(&mut ui, &self.level, inner);
            }
            Tab::Project => {
                // Six of these fit the panel over the A13's navigation bar.
                let (ts, rh) = (15.0 * u, 37.0 * u);
                let panel = ui.panel(p);
                prefab_view::chips(&mut ui, inner, self.project);
                let list = list_from(inner.y + 24.0 * u);
                let rows = LazyRows::new(6, rh, 0.0);
                self.scroll.set_extent(rows.extent(), list.h);
                let offset = self.scroll.offset();
                let under = ui.list(panel, list);
                listed = true;
                ui.out.push_clip(list.x, list.y, list.w, list.h);
                let row = |i: usize| list.y + rows.row_top(i) - offset;
                let left = inner.x + inner.w * 0.32;
                let right = inner.x + inner.w;
                let text_y = |i: usize| row(i) + (rh - ts) * 0.5;
                for (i, label) in ["Play speed", "Grid", "Loading", "Busy"].iter().enumerate() {
                    ui.text_fit(inner.x, text_y(i), ts, TEXT, left - inner.x, label);
                }
                // A slider: the whole box is the track, so the knob is under
                // the finger.
                let shown = 56.0 * u;
                let knob = KNOB * u;
                let track = Area {
                    x: left + knob * 0.5,
                    y: row(0),
                    w: (right - left - shown - knob).max(0.0),
                    h: rh,
                };
                // The touch area reaches half a knob past each end, so that
                // all of the knob can be taken hold of.
                let held = Area {
                    x: track.x - knob * 0.5,
                    w: track.w + knob,
                    ..track
                };
                ui.hot.put(
                    Widget::Speed,
                    Some(under),
                    held,
                    Caps::PRESS | Caps::DRAG_X,
                    false,
                );
                let bar = Area {
                    y: row(0) + (rh - 6.0 * u) * 0.5,
                    h: 6.0 * u,
                    ..track
                };
                let done = progress_fill(self.speed.fraction(), rect_of(bar));
                ui.out.rect(bar.x, bar.y, bar.w, bar.h, FIELD, 3.0 * u);
                ui.out.rect(done.x, done.y, done.w, done.h, ACTIVE, 3.0 * u);
                ui.out.rect(
                    bar.x + done.w - knob * 0.5,
                    row(0) + (rh - knob) * 0.5,
                    knob,
                    knob,
                    TEXT,
                    knob * 0.5,
                );
                let value = format!("{:.2}x", self.speed.value());
                ui.text_fit(right - shown + 8.0 * u, text_y(0), ts, VALUE, shown, &value);
                // A switch.
                let on = !self.viewport.hide_grid;
                let pill = Area {
                    x: right - 52.0 * u,
                    y: row(1) + (rh - 28.0 * u) * 0.5,
                    w: 52.0 * u,
                    h: 28.0 * u,
                };
                ui.target(Some(under), pill, Action::ToggleGrid);
                ui.out.rect(
                    pill.x,
                    pill.y,
                    pill.w,
                    pill.h,
                    if on { ACTIVE } else { BUTTON },
                    pill.h * 0.5,
                );
                let dot = 22.0 * u;
                let dot_x = if on {
                    pill.x + pill.w - dot - 3.0 * u
                } else {
                    pill.x + 3.0 * u
                };
                ui.out
                    .rect(dot_x, pill.y + 3.0 * u, dot, dot, TEXT, dot * 0.5);
                // A progress bar with a known end, and one without.
                let now = f64::from(self.time);
                let run = Area {
                    x: right - 64.0 * u,
                    y: row(2) + 5.0 * u,
                    w: 64.0 * u,
                    h: rh - 10.0 * u,
                };
                ui.button(Some(under), run, "Run", false, Action::RunLoad);
                let meter = Area {
                    x: left,
                    y: row(2) + (rh - 22.0 * u) * 0.5,
                    w: (run.x - left - 8.0 * u).max(0.0),
                    h: 22.0 * u,
                };
                let loaded = self.load.map_or(0.0, |from| {
                    ((now - f64::from(from)) / LOAD_SECONDS).clamp(0.0, 1.0)
                });
                let done = progress_fill(loaded, rect_of(meter));
                ui.out
                    .rect(meter.x, meter.y, meter.w, meter.h, FIELD, 6.0 * u);
                ui.out
                    .rect(done.x, done.y, done.w, done.h, ACTIVE, 6.0 * u);
                let percent = format!("{:.0}%", (loaded * 100.0).floor());
                ui.centered(meter, 12.0 * u, TEXT, &percent);
                let busy = Area {
                    x: left,
                    y: row(3) + (rh - 10.0 * u) * 0.5,
                    w: (right - left).max(0.0),
                    h: 10.0 * u,
                };
                let lit = progress_sweep(now, SWEEP_SECONDS, rect_of(busy));
                ui.out
                    .rect(busy.x, busy.y, busy.w, busy.h, FIELD, 5.0 * u);
                ui.out.rect(lit.x, lit.y, lit.w, lit.h, ACTIVE, 5.0 * u);
                // A button that asks first.
                let reset = Area {
                    x: inner.x,
                    y: row(4) + 4.0 * u,
                    w: inner.w,
                    h: rh - 8.0 * u,
                };
                ui.button(Some(under), reset, "Reset scene...", false, Action::AskReset);
                ui.text_fit(
                    inner.x,
                    text_y(5),
                    13.0 * u,
                    DIM,
                    inner.w,
                    "assets: none yet",
                );
                ui.out.pop_clip();
                ui.scrollbar(list, rows.extent(), offset);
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
                        None,
                        a,
                        &n.to_string(),
                        self.world.entity_count() == *n,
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
        let left = format!("{} entities", self.world.entity_count());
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

        // The keypad, over the foot of the viewport, so that the field it
        // types into stays in sight in the panel. Last, so it is on top.
        let keypad = typing.then(|| {
            let w = (vp.w - 2.0 * KEYPAD_GAP * u).min(KEYPAD_WIDTH * u).max(0.0);
            let h = ((4.0 * KEYPAD_ROW + 5.0 * KEYPAD_GAP) * u).min(vp.h);
            Area {
                x: vp.x + (vp.w - w) * 0.5,
                y: (vp.y + vp.h - h - KEYPAD_GAP * u).max(vp.y),
                w,
                h,
            }
        });
        ui.hot.keypad_over(keypad, KEYPAD_GAP * u);
        // The menu that is open: choices about a prefab, or the add menu, whose
        // offer depends on what is selected.
        let mut items: Vec<(String, Action)> = Vec::new();
        let mut menu_at = None;
        if let Some(choices) = &self.choices {
            items.clone_from(choices);
            menu_at = Some(self.anchor);
        } else if self.menu && add_anchor.is_some() {
            menu_at = add_anchor;
            let selected = self.selected.filter(|e| self.world.world().is_alive(*e));
            for (verb, child) in [("New", false), ("Child", true)] {
                if child && selected.is_none() {
                    continue;
                }
                for shape in NewShape::ALL {
                    let label = format!("{verb} {}", shape.name().to_lowercase());
                    items.push((label, Action::Add { shape, child }));
                }
            }
            if let Some(e) = selected {
                items.push(("Make prefab".to_string(), Action::MakePrefab(e)));
                items.push((format!("Delete {}", self.world.name_of(e)), Action::Delete(e)));
            }
        } else {
            self.menu = false;
        }
        ui.hot.menu_over(
            menu_at.map(|a| (a, items.len())),
            MENU_WIDTH * u,
            MENU_ROW * u,
            MENU_PAD * u,
        );
        let dialog = self
            .confirm
            .map(|_| ((vp.w.max(p.w) - 24.0 * u).min(300.0 * u), 160.0 * u));
        ui.hot.dialog_over(dialog, 40.0 * u, 12.0 * u);
        ui.hot.end();
        if let (Some(d), Some(ask)) = (ui.hot.dialog(), self.confirm) {
            let (title, [cost, more], yes) = ask.words(&self.shelf);
            let frame = ui.hot.rect(d.root);
            let buttons: Vec<Option<Area>> = d.buttons.iter().map(|&n| ui.hot.rect(n)).collect();
            let nodes = d.buttons.clone();
            let (w, h) = self.size;
            ui.out.rect(0.0, 0.0, w, h, SCRIM, 0.0);
            if let Some(f) = frame {
                let r = CARD_RADIUS * u;
                ui.out
                    .rect(f.x - u, f.y - u, f.w + 2.0 * u, f.h + 2.0 * u, ACTIVE, r + u);
                ui.out.rect(f.x, f.y, f.w, f.h, BAR, r);
                let inside = f.w - 32.0 * u;
                ui.text_fit(f.x + 16.0 * u, f.y + 18.0 * u, 18.0 * u, TEXT, inside, &title);
                ui.text_fit(f.x + 16.0 * u, f.y + 52.0 * u, 14.0 * u, DIM, inside, &cost);
                ui.text_fit(f.x + 16.0 * u, f.y + 74.0 * u, 14.0 * u, DIM, inside, &more);
            }
            for ((a, node), (label, fill)) in buttons
                .into_iter()
                .zip(nodes)
                .zip([("Cancel", BUTTON), (yes, ACTIVE)])
            {
                let Some(a) = a else { continue };
                let held = ui.press.is_some_and(|(n, _)| n == node);
                ui.out.rect(
                    a.x,
                    a.y,
                    a.w,
                    a.h,
                    if held { PRESSED } else { fill },
                    BUTTON_RADIUS * u,
                );
                ui.centered(a, 15.0 * u, TEXT, label);
            }
        }
        if let Some(menu) = ui.hot.menu() {
            let frame = ui.hot.rect(menu.root);
            let rows: Vec<(NodeId, Option<Area>)> =
                menu.items.iter().map(|&n| (n, ui.hot.rect(n))).collect();
            if let Some(f) = frame {
                let r = CARD_RADIUS * u;
                ui.out
                    .rect(f.x - u, f.y - u, f.w + 2.0 * u, f.h + 2.0 * u, ACTIVE, r + u);
                ui.out.rect(f.x, f.y, f.w, f.h, BAR, r);
            }
            for (&(node, a), (label, _)) in rows.iter().zip(&items) {
                let Some(a) = a else { continue };
                if ui.press.is_some_and(|(n, _)| n == node) {
                    ui.out
                        .rect(a.x, a.y, a.w, a.h, PRESSED, BUTTON_RADIUS * u);
                }
                let size = 15.0 * u;
                ui.text_fit(
                    a.x + 10.0 * u,
                    a.y + (a.h - size) * 0.5,
                    size,
                    TEXT,
                    a.w - 20.0 * u,
                    label,
                );
            }
        }
        self.menu_items.clear();
        self.menu_items.extend(items.into_iter().map(|(_, a)| a));
        if let Some((pad, a)) = ui.hot.keypad() {
            ui.out.rect(
                a.x - u,
                a.y - u,
                a.w + 2.0 * u,
                a.h + 2.0 * u,
                ACTIVE,
                (CARD_RADIUS + 1.0) * u,
            );
            ui.out
                .rect(a.x, a.y, a.w, a.h, BG, CARD_RADIUS * u);
            for &(node, key) in &pad.keys {
                let Some(k) = ui.hot.rect(node) else {
                    continue;
                };
                let fill = if ui.press.is_some_and(|(n, _)| n == node) {
                    PRESSED
                } else if key == Key::Done {
                    ACTIVE
                } else {
                    BUTTON
                };
                ui.out
                    .rect(k.x, k.y, k.w, k.h, fill, BUTTON_RADIUS * u);
                let size = 17.0 * u;
                let shown = fit(ui.measure, key.label(), size, k.w);
                let w = ui.measure.width(&shown, size);
                ui.out.text(
                    k.x + (k.w - w) * 0.5,
                    k.y + (k.h - size) * 0.5,
                    size,
                    TEXT,
                    &shown,
                );
            }
        }

        // The selection color is part of the legend of the viewport.
        let _ = SELECTED;

        // Tell the input layer what of the old frame is gone, and which list
        // is coasting so that a touch on it stops it instead of pressing.
        if !listed {
            self.scroll.set_extent(0.0, 0.0);
            self.scroll.drag_end(0.0, true);
        }
        if self.field.as_ref().is_some_and(|f| {
            self.hot
                .node_of(&Widget::Field(f.id.clone()))
                .is_none()
        }) {
            self.field = None;
        }
        if let Some(panel) = self.hot.node_of(&Widget::Panel) {
            self.ui.set_moving(panel, self.scroll.is_flinging());
        }
        let mut events = std::mem::take(&mut self.events);
        events.clear();
        self.ui.prune(self.hot.tree(), &mut events);
        self.on_ui(events, (0.0, 0.0));
    }
}

/// The axis gizmo of a viewport.
fn gizmo_in(vp: Area, unit: f32) -> AxisGizmo<f32> {
    let from_corner = (GIZMO_SIDE * 0.5 + 4.0) * unit;
    AxisGizmo {
        center: Point::new(vp.x + vp.w - from_corner, vp.y + from_corner),
        reach: GIZMO_REACH * unit,
        ball: GIZMO_BALL * unit,
    }
}

/// An area as `mid-ui` writes a rectangle.
fn rect_of(a: Area) -> Rect<f32> {
    Rect {
        x: a.x,
        y: a.y,
        w: a.w,
        h: a.h,
    }
}

/// One line of the inspector and where it goes.
struct InspectorLine<'a> {
    entity: Entity,
    row: &'a Row,
    panel: Area,
    inner: Area,
    y: f32,
    height: f32,
    list: (NodeId, Area),
}

impl InspectorLine<'_> {
    /// Declares what can be touched on the line, and paints it if it is in
    /// sight. Declared in or out of sight, so that a field being typed into
    /// stays while it is scrolled away.
    fn put(&self, ui: &mut Ui<'_>, field: Option<&ActiveField>) {
        let InspectorLine {
            entity,
            row,
            panel: p,
            inner,
            y,
            height: rh,
            list,
        } = *self;
        let u = ui.unit;
        let ts = 15.0 * u;
        let seen = y + rh > list.1.y && y < list.1.y + list.1.h;
        if row.header && seen {
            ui.out.rect(
                p.x + ROW_INSET * u,
                y,
                p.w - 2.0 * ROW_INSET * u,
                rh,
                BUTTON,
                ROW_RADIUS * u,
            );
        }
        // A component that can be switched off has a checkbox at the right
        // end of its line, and the text stops short of it. One that is off is
        // dimmed: it is still there, but queries do not see it.
        let check: Option<(Area, Toggle)> = row.toggle.map(|t| {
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
        let off = row.toggle.is_some_and(|t| !t.on);
        let mut right = check.map_or(inner.x + inner.w, |(a, _)| a.x - 4.0 * u);
        // A component that differs from what was spawned says so, and a tap on
        // that offers to put it back or to write it into the prefab.
        if let Some(component) = row.changed {
            let w = ui.measure.width("changed", 12.0 * u) + 14.0 * u;
            let mark = Area {
                x: right - w,
                y: y + 4.0 * u,
                w,
                h: rh - 8.0 * u,
            };
            right = mark.x - 4.0 * u;
            let action = Action::ComponentMenu(entity, component);
            ui.target(Some(list), mark, action);
            if seen {
                ui.out
                    .rect(mark.x, mark.y, mark.w, mark.h, ACTIVE, ROW_RADIUS * u);
                ui.centered(mark, 12.0 * u, TEXT, "changed");
            }
        }
        let x = inner.x + 14.0 * u * f32::from(row.indent);
        let value_x = inner.x + inner.w * 0.42;
        let ty = y + (rh - ts) * 0.5;
        if seen {
            let label_w = if row.text.is_empty() {
                right - x
            } else {
                (value_x - x - 6.0 * u).max(0.0)
            };
            let label_color = match (row.header, off) {
                (true, true) => DISABLED_TEXT,
                (true, false) => TEXT,
                (false, _) => DIM,
            };
            ui.text_fit(x, ty, ts, label_color, label_w, &row.label);
        }
        let value = Area {
            x: value_x - 6.0 * u,
            y: y + 3.0 * u,
            w: (right - value_x).max(0.0) + 6.0 * u,
            h: rh - 6.0 * u,
        };
        if row.numbers.is_empty() {
            if seen && !row.text.is_empty() {
                ui.field(value, ts, off, &row.text);
            }
        } else {
            let gap = 4.0 * u;
            let count = row.numbers.len() as f32;
            let w = ((value.w - gap * (count - 1.0)) / count).max(0.0);
            for (i, n) in row.numbers.iter().enumerate() {
                let a = Area {
                    x: value.x + (w + gap) * i as f32,
                    w,
                    ..value
                };
                let id = FieldId {
                    entity,
                    component: row.component.clone(),
                    path: n.path.clone(),
                };
                let typing = field
                    .filter(|f| f.id == id && f.input.is_editing())
                    .map(|f| &f.input);
                ui.hot.put(
                    Widget::Field(id),
                    Some(list),
                    a,
                    Caps::PRESS | Caps::FOCUS | Caps::DRAG_X,
                    false,
                );
                if seen {
                    ui.number(a, ts, off, n.value, typing);
                }
            }
        }
        if let Some((hit, t)) = check {
            ui.target(Some(list), hit, Action::ToggleComponent(entity, t.type_id));
            if !seen {
                return;
            }
            let side = 18.0 * u;
            let (bx, by) = (hit.x + (hit.w - side) * 0.5, hit.y + (hit.h - side) * 0.5);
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::FixedWidth;

    fn editor() -> Editor {
        Editor::new(1080.0, 2408.0, Box::new(FixedWidth(0.5)))
    }

    /// The checkbox areas of the inspector that are in sight, with what a tap
    /// on each does.
    fn checkboxes(e: &Editor) -> Vec<(Area, Entity, TypeId)> {
        let panel = e.areas().panel;
        e.hot
            .areas()
            .filter_map(|(widget, a)| match *widget {
                Widget::Button(Action::ToggleComponent(entity, type_id))
                    if panel.contains(a.x, a.y + a.h * 0.5) =>
                {
                    Some((a, entity, type_id))
                }
                _ => None,
            })
            .collect()
    }

    fn tap_at(e: &mut Editor, x: f32, y: f32) {
        e.pointer(Phase::Down, 0, x, y);
        e.pointer(Phase::Up, 0, x, y);
    }

    fn inspecting(name: &str) -> (Editor, Entity) {
        let mut e = editor();
        let target = e.world.find(name).unwrap();
        e.perform(Action::Select(target));
        e.perform(Action::SetTab(Tab::Inspector));
        e.frame(0.016);
        // The component lines that can be switched come last, below the
        // fold of a phone-sized panel.
        e.scroll.scroll_to(e.scroll.max_offset());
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
        tap_at(&mut e, x, y);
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
        tap_at(&mut e, area.x + area.w * 0.5, area.y + area.h * 0.5);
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

    /// The centre of the first field of the inspector over `path`.
    fn field_at(e: &Editor, path: &str) -> (f32, f32) {
        e.hot
            .areas()
            .find_map(|(widget, a)| match widget {
                Widget::Field(id) if id.path == path => {
                    Some((a.x + a.w * 0.5, a.y + a.h * 0.5))
                }
                _ => None,
            })
            .expect("a field for the path")
    }

    #[test]
    fn a_field_being_typed_into_is_forgotten_when_its_entity_dies() {
        let mut e = editor();
        let victim = e.world.find("Cube.001").unwrap();
        e.perform(Action::SetMode(Mode::Play));
        e.perform(Action::Select(victim));
        e.perform(Action::SetTab(Tab::Inspector));
        e.frame(0.016);
        let (x, y) = field_at(&e, "translation.x");
        tap_at(&mut e, x, y);
        e.frame(0.016);
        assert!(e.hot.keypad().is_some());
        e.world.world_mut().despawn(victim);
        e.frame(0.016);
        e.frame(0.016);
        assert!(e.field.is_none() && e.hot.keypad().is_none());
        assert_eq!(e.ui.focused(), None);
    }

    #[test]
    fn a_number_of_a_component_that_is_off_is_written_and_the_component_stays_off() {
        let (mut e, target) = inspecting("Cube.001");
        let bob = TypeId::of::<crate::components::Bob>();
        e.perform(Action::ToggleComponent(target, bob));
        assert!(e
            .world
            .set_number(target, "mid_editor::Bob", "phase", 2.0));
        assert_eq!(
            e.world.world().is_component_enabled_by_type(target, bob),
            Some(false)
        );
        let phase = e
            .world
            .inspect(target)
            .into_iter()
            .flat_map(|r| r.numbers)
            .find(|n| n.path == "phase")
            .unwrap();
        assert_eq!(phase.value, 2.0);
    }

    #[test]
    fn a_number_that_cannot_be_written_changes_nothing() {
        let mut e = editor();
        let victim = e.world.find("Cube.001").unwrap();
        let local = "mid_ecs::LocalTransform";
        assert!(!e.world.set_number(victim, local, "translation.w", 1.0));
        assert!(!e.world.set_number(victim, "nothing::Here", "x", 1.0));
        e.world.world_mut().despawn(victim);
        assert!(!e.world.set_number(victim, local, "translation.x", 1.0));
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
