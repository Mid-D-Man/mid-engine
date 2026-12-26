// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "dialog.rs"
// ============================================================================
//! A modal dialog: a frame in the middle of the screen with a row of buttons,
//! over a scrim that lets nothing else be touched until a button is.

use crate::geom::{Insets, Rect, Size};
use crate::input::{Caps, EventKind};
use crate::real::Real;
use crate::style::{Flow, Sizing, Style};
use crate::tree::{NodeId, Tree};

/// The nodes of an open dialog. The caller paints them, title and all.
#[derive(Clone, Debug)]
pub struct Dialog {
    /// Covers the screen under the dialog.
    pub scrim: NodeId,
    /// The frame.
    pub root: NodeId,
    /// The buttons, from the left.
    pub buttons: Vec<NodeId>,
}

impl Dialog {
    /// Opens a dialog of `size` with `buttons` buttons of height `button`
    /// along its foot, `pad` in from the edges and apart. `parent` covers the
    /// screen from its top left corner (the tree's root does); the dialog goes
    /// on top of what `parent` holds already. A size larger than `bounds` is
    /// cut to it. Returns `None` when `parent` is not in the tree.
    #[allow(clippy::too_many_arguments)]
    pub fn open<R: Real>(
        tree: &mut Tree<R>,
        parent: NodeId,
        bounds: Size<R>,
        size: Size<R>,
        buttons: usize,
        button: R,
        pad: R,
    ) -> Option<Dialog> {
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
        let (w, h) = (size.w.min(bounds.w), size.h.min(bounds.h));
        let half = R::from_f32(0.5);
        let root = tree.add_child(
            parent,
            at(Rect {
                x: (bounds.w - w) * half,
                y: (bounds.h - h) * half,
                w,
                h,
            }),
        )?;
        tree.set_caps(root, Caps::PRESS);
        let row = tree.add_child(
            root,
            Style {
                flow: Flow::Row,
                gap: pad,
                ..at(Rect {
                    x: pad,
                    y: (h - button - pad).max(R::ZERO),
                    w: (w - pad - pad).max(R::ZERO),
                    h: button,
                })
            },
        )?;
        let mut nodes = Vec::with_capacity(buttons);
        for _ in 0..buttons {
            let node = tree.add_child(
                row,
                Style {
                    width: Sizing::Fill(R::ONE),
                    height: Sizing::Fill(R::ONE),
                    interactive: true,
                    ..Style::default()
                },
            )?;
            tree.set_caps(node, Caps::PRESS);
            nodes.push(node);
        }
        Some(Dialog {
            scrim,
            root,
            buttons: nodes,
        })
    }

    /// Takes the dialog's nodes out of the tree.
    pub fn close<R: Real>(self, tree: &mut Tree<R>) {
        tree.remove(self.root);
        tree.remove(self.scrim);
    }

    /// Which button an event tapped. A tap anywhere else says nothing.
    pub fn on_event<R: Real>(&self, kind: &EventKind<R>) -> Option<usize> {
        match *kind {
            EventKind::Activated { node } => self.buttons.iter().position(|&n| n == node),
            _ => None,
        }
    }
}
