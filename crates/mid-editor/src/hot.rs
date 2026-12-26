// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "hot.rs"
// ============================================================================
//! The nodes the editor's pointer can land on.
//!
//! The editor paints by hand, so what can be touched lives in its own `mid-ui`
//! tree: each frame it declares a node per button, row and field, keyed by what
//! the node is. A node keeps its id from frame to frame while its key is
//! declared, which is what lets [`mid_ui::UiState`] hold on to a press, a drag
//! and the focus across a repaint.

use mid_ui::{layout, Caps, Dialog, Insets, Keypad, Menu, NodeId, Rect, Size, Sizing, Style, Tree};

use crate::camera::Area;

struct Entry<K> {
    key: K,
    node: NodeId,
    area: Area,
    seen: bool,
}

/// A tree of touchable areas, in screen pixels.
pub(crate) struct Hot<K> {
    tree: Tree<f32>,
    size: (f32, f32),
    entries: Vec<Entry<K>>,
    keypad: Option<(Keypad, Area)>,
    menu: Option<(Menu, Area, usize)>,
    dialog: Option<Dialog>,
}

fn placed(area: Area, under: Area) -> Style<f32> {
    Style {
        width: Sizing::Fixed(area.w),
        height: Sizing::Fixed(area.h),
        margin: Insets {
            left: area.x - under.x,
            top: area.y - under.y,
            right: 0.0,
            bottom: 0.0,
        },
        interactive: true,
        ..Style::default()
    }
}

impl<K: PartialEq> Hot<K> {
    pub fn new(width: f32, height: f32) -> Self {
        Self {
            tree: Tree::new(Style::default()),
            size: (width, height),
            entries: Vec::new(),
            keypad: None,
            menu: None,
            dialog: None,
        }
    }

    pub fn tree(&self) -> &Tree<f32> {
        &self.tree
    }

    /// Starts a frame: every node not declared again before [`Hot::end`] goes.
    pub fn begin(&mut self) {
        for e in &mut self.entries {
            e.seen = false;
        }
    }

    /// Declares the node of `key` over `area`, inside the node of `under`
    /// (the screen when `None`). A `clip` node hides what is under it from
    /// pointers outside its own area.
    pub fn put(
        &mut self,
        key: K,
        under: Option<(NodeId, Area)>,
        area: Area,
        caps: Caps,
        clip: bool,
    ) -> NodeId {
        let (parent, origin) = under.unwrap_or((self.tree.root(), Area::default()));
        let mut style = placed(area, origin);
        style.clip = clip;
        let found = self.entries.iter().position(|e| e.key == key);
        if let Some(i) = found {
            let node = self.entries[i].node;
            if self.tree.parent(node) == Some(parent) {
                if let Some(s) = self.tree.style_mut(node) {
                    *s = style;
                }
                self.tree.set_caps(node, caps);
                self.entries[i].area = area;
                self.entries[i].seen = true;
                return node;
            }
            self.tree.remove(node);
            self.entries.remove(i);
        }
        let node = self
            .tree
            .add_child(parent, style)
            .expect("the parent was declared this frame");
        self.tree.set_caps(node, caps);
        self.entries.push(Entry {
            key,
            node,
            area,
            seen: true,
        });
        node
    }

    /// Ends a frame: drops the nodes not declared and lays the rest out.
    pub fn end(&mut self) {
        for e in self.entries.iter().filter(|e| !e.seen) {
            self.tree.remove(e.node);
        }
        let tree = &self.tree;
        self.entries.retain(|e| e.seen && tree.contains(e.node));
        layout::compute(&mut self.tree, Size::new(self.size.0, self.size.1));
    }

    /// Shows the numeric keypad over `area`, or hides it with `None`. It goes
    /// on top of everything declared before it.
    pub fn keypad_over(&mut self, area: Option<Area>, gap: f32) {
        if self.keypad.as_ref().map(|(_, a)| *a) == area {
            return;
        }
        if let Some((pad, _)) = self.keypad.take() {
            self.tree.remove(pad.root);
        }
        let Some(area) = area else { return };
        let mut container = placed(area, Area::default());
        container.padding = Insets::all(gap);
        let root = self.tree.root();
        if let Some(pad) = Keypad::new(&mut self.tree, root, container, Style::default(), gap) {
            // The frame takes presses so that a tap between two keys neither
            // falls through to what is underneath nor takes the focus away.
            self.tree.set_caps(pad.root, Caps::PRESS);
            self.keypad = Some((pad, area));
        }
    }

    /// Shows a menu of `items` rows, `width` by `row` each, beside `anchor`,
    /// or hides it with `None`. It goes on top of everything declared before
    /// it.
    pub fn menu_over(&mut self, at: Option<(Area, usize)>, width: f32, row: f32, pad: f32) {
        if self.menu.as_ref().map(|(_, a, n)| (*a, *n)) == at {
            return;
        }
        if let Some((menu, ..)) = self.menu.take() {
            menu.close(&mut self.tree);
        }
        let Some((anchor, items)) = at else { return };
        let root = self.tree.root();
        let from = Rect {
            x: anchor.x,
            y: anchor.y,
            w: anchor.w,
            h: anchor.h,
        };
        let screen = Size::new(self.size.0, self.size.1);
        let opened = Menu::open(&mut self.tree, root, from, screen, items, width, row, pad);
        self.menu = opened.map(|m| (m, anchor, items));
    }

    /// Shows a modal dialog of `width` by `height` with two buttons of height
    /// `button`, or hides it with `None`. It goes on top of everything
    /// declared before it.
    pub fn dialog_over(&mut self, size: Option<(f32, f32)>, button: f32, pad: f32) {
        if self.dialog.is_some() == size.is_some() {
            return;
        }
        if let Some(dialog) = self.dialog.take() {
            dialog.close(&mut self.tree);
        }
        let Some((width, height)) = size else { return };
        let root = self.tree.root();
        let screen = Size::new(self.size.0, self.size.1);
        let size = Size::new(width, height);
        self.dialog = Dialog::open(&mut self.tree, root, screen, size, 2, button, pad);
    }

    /// The dialog, while one is open.
    pub fn dialog(&self) -> Option<&Dialog> {
        self.dialog.as_ref()
    }

    /// The menu, while one is open.
    pub fn menu(&self) -> Option<&Menu> {
        self.menu.as_ref().map(|(m, ..)| m)
    }

    /// The keypad and where it is, while it shows.
    pub fn keypad(&self) -> Option<(&Keypad, Area)> {
        self.keypad.as_ref().map(|(p, a)| (p, *a))
    }

    pub fn key_of(&self, node: NodeId) -> Option<&K> {
        self.entries.iter().find(|e| e.node == node).map(|e| &e.key)
    }

    pub fn node_of(&self, key: &K) -> Option<NodeId> {
        self.entries.iter().find(|e| &e.key == key).map(|e| e.node)
    }

    /// Every declared key and the area it was declared over.
    #[cfg(test)]
    pub fn areas(&self) -> impl Iterator<Item = (&K, Area)> {
        self.entries.iter().map(|e| (&e.key, e.area))
    }

    /// Where a node is, after [`Hot::end`].
    pub fn rect(&self, node: NodeId) -> Option<Area> {
        self.tree.rect(node).map(|r| Area {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
        })
    }
}
