// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "draw.rs"
// ============================================================================
//! The draw-command list: the only thing a renderer backend consumes.

use crate::geom::Rect;
use crate::measure::ContentKey;
use crate::real::Real;
use crate::tree::{NodeId, Tree};
use mid_math::Color32;

/// One backend-agnostic drawing instruction.
///
/// The list is in paint order. `PushClip` and `PopClip` are always balanced;
/// a backend keeps a clip stack and intersects each pushed rectangle with
/// the one below it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DrawCmd<R: Real = f32> {
    /// Fill a rectangle, with rounded corners when `radius` is above zero.
    FillRect {
        /// Rectangle to fill.
        rect: Rect<R>,
        /// Fill color.
        color: Color32,
        /// Corner radius.
        radius: R,
    },
    /// Start clipping to a rectangle.
    PushClip(Rect<R>),
    /// End the most recent clip.
    PopClip,
    /// Draw a leaf's content (its text) in a rectangle. The list says where and in what order; the host's [`ContentKey`] table says what.
    /// It comes after the node's own fill and clip, so a clipping node clips its own content, and before the node's children.
    Content {
        /// The key the node carries ([`Tree::set_content`]).
        key: ContentKey,
        /// The node's content box: its rectangle less its padding, the room the content has and the width the solver gave
        /// [`Measure::wrapped_height`](crate::Measure::wrapped_height).
        rect: Rect<R>,
    },
}

enum Item {
    Visit(NodeId),
    PopClip,
}

/// Appends the draw commands for `tree` to `out`, using the rectangles from
/// the last layout pass. `out` is not cleared, so a caller can reuse one
/// buffer across frames by clearing it itself.
///
/// Hidden subtrees produce nothing. Fully transparent and empty fills are
/// skipped, and so is the content of a node whose content box (its rectangle less its padding) is empty.
pub fn build_draw_list<R: Real>(tree: &Tree<R>, out: &mut Vec<DrawCmd<R>>) {
    let mut stack = vec![Item::Visit(tree.root())];
    while let Some(item) = stack.pop() {
        let id = match item {
            Item::PopClip => {
                out.push(DrawCmd::PopClip);
                continue;
            }
            Item::Visit(id) => id,
        };
        let (style, rect) = match (tree.style(id), tree.rect(id)) {
            (Some(s), Some(r)) => (s, r),
            _ => continue,
        };
        if !style.visible {
            continue;
        }
        if !style.background.is_transparent() && rect.w > R::ZERO && rect.h > R::ZERO {
            out.push(DrawCmd::FillRect { rect, color: style.background, radius: style.radius });
        }
        if style.clip {
            out.push(DrawCmd::PushClip(rect));
            stack.push(Item::PopClip);
        }
        if let Some(key) = tree.content(id) {
            let p = style.padding;
            let inner = Rect::new(rect.x + p.left, rect.y + p.top, (rect.w - p.left - p.right).non_neg(), (rect.h - p.top - p.bottom).non_neg());
            if inner.w > R::ZERO && inner.h > R::ZERO {
                out.push(DrawCmd::Content { key, rect: inner });
            }
        }
        stack.extend(tree.children(id).iter().rev().map(|c| Item::Visit(*c)));
    }
}
