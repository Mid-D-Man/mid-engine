// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "menu.rs"
// ============================================================================
//! A dropdown menu: a list of items that opens beside what was tapped, and
//! closes when something else is.

use crate::geom::{Insets, Rect, Size};
use crate::input::{Caps, EventKind};
use crate::real::Real;
use crate::style::{Flow, Sizing, Style};
use crate::tree::{NodeId, Tree};

/// What a tap on an open menu asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuEvent {
    /// The item at this index was tapped.
    Picked(usize),
    /// Something outside the menu was tapped.
    Dismissed,
}

/// Where a menu of `size` goes when it opens from `anchor` on a screen of
/// `bounds`: under the anchor with their right edges in line, over it when
/// there is more room there and not enough under, and always on the screen.
pub fn place<R: Real>(anchor: Rect<R>, size: Size<R>, bounds: Size<R>) -> Rect<R> {
    let zero = R::ZERO;
    let below = bounds.h - (anchor.y + anchor.h);
    let above = anchor.y;
    let w = size.w.min(bounds.w);
    let h = size.h.min(bounds.h);
    let y = if h <= below || below >= above {
        anchor.y + anchor.h
    } else {
        anchor.y - h
    };
    let x = anchor.x + anchor.w - w;
    Rect {
        x: x.max(zero).min(bounds.w - w),
        y: y.max(zero).min(bounds.h - h),
        w,
        h,
    }
}

/// The nodes of an open menu. The caller paints them, as for [`crate::Keypad`].
#[derive(Clone, Debug)]
pub struct Menu {
    /// Covers the screen under the menu, so that a tap outside lands here and
    /// not on what is behind.
    pub scrim: NodeId,
    /// The frame the items are in.
    pub root: NodeId,
    /// The items, from the top.
    pub items: Vec<NodeId>,
}

impl Menu {
    /// Opens a menu of `items` rows of height `row` and width `width`, with
    /// `pad` around them, beside `anchor`. `parent` covers the screen from its
    /// top left corner (the tree's root does); the menu goes on top of what
    /// `parent` holds already. Returns `None` when `parent` is not in the tree.
    #[allow(clippy::too_many_arguments)]
    pub fn open<R: Real>(
        tree: &mut Tree<R>,
        parent: NodeId,
        anchor: Rect<R>,
        bounds: Size<R>,
        items: usize,
        width: R,
        row: R,
        pad: R,
    ) -> Option<Menu> {
        let at = |r: Rect<R>| Style {
            width: Sizing::Fixed(r.w),
            height: Sizing::Fixed(r.h),
            margin: Insets {
                left: r.x,
                top: r.y,
                right: R::ZERO,
                bottom: R::ZERO,
            },
            interactive: true,
            ..Style::default()
        };
        let screen = Rect {
            x: R::ZERO,
            y: R::ZERO,
            w: bounds.w,
            h: bounds.h,
        };
        let scrim = tree.add_child(parent, at(screen))?;
        tree.set_caps(scrim, Caps::PRESS);
        let count = R::from_f32(items as f32);
        let height = row * count + pad + pad;
        let frame = place(anchor, Size::new(width, height), bounds);
        let root = tree.add_child(
            parent,
            Style {
                flow: Flow::Column,
                padding: Insets::all(pad),
                ..at(frame)
            },
        )?;
        // The frame takes presses so that a tap on its edge does not count as
        // one outside.
        tree.set_caps(root, Caps::PRESS);
        let mut nodes = Vec::with_capacity(items);
        for _ in 0..items {
            let node = tree.add_child(
                root,
                Style {
                    width: Sizing::Fill(R::ONE),
                    height: Sizing::Fixed(row),
                    interactive: true,
                    ..Style::default()
                },
            )?;
            tree.set_caps(node, Caps::PRESS);
            nodes.push(node);
        }
        Some(Menu {
            scrim,
            root,
            items: nodes,
        })
    }

    /// Takes the menu's nodes out of the tree.
    pub fn close<R: Real>(self, tree: &mut Tree<R>) {
        tree.remove(self.root);
        tree.remove(self.scrim);
    }

    /// What an event of the input layer means for the menu.
    pub fn on_event<R: Real>(&self, kind: &EventKind<R>) -> Option<MenuEvent> {
        let EventKind::Activated { node } = *kind else {
            return None;
        };
        if node == self.scrim {
            return Some(MenuEvent::Dismissed);
        }
        let i = self.items.iter().position(|&n| n == node)?;
        Some(MenuEvent::Picked(i))
    }
}
