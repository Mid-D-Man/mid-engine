// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui-text.md, section "mdix.rs"
// ============================================================================
//! Fills a [`TextBook`] from a loaded `.mdix` file (feature `mdix`).
//!
//! One file holds the tree (read by `mid-ui-mxui`), the fonts, the styles and the lists of spans (read by `mid-text-mdix`). A node with
//! `text` gets a plain text in the base style; a node with `spans = "key"` gets the list under that key with its styles resolved. Nothing
//! stops on a mistake: what is wrong is returned as lines of text, and the node it concerns keeps no content.

use std::collections::HashMap;

use mid_text::{Align, FontId, FontLibrary, Look, Span, StyleSheet, TextStyle};
use mid_text_mdix::{rich_from_str, DixError, SpanReadEvent};
use mid_ui::{Anchor, ContentKey, NodeId, Real, Tree};
use mid_ui_mxui::Loaded;

use crate::book::TextBook;

/// What text has when a style does not say: the font, the em size in pixels and the color `0xRRGGBBAA`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Base {
    /// The font of the text.
    pub font: FontId,
    /// The em size in pixels.
    pub size: f32,
    /// The color, `0xRRGGBBAA`.
    pub color: u32,
}

/// Where the text of a node sits in its content box, as `UiAnchor` positions: `TopLeft` is where text starts, `Center` is centered on both
/// axes, `Right` is right aligned and vertically centered, and so on.
pub fn align_of(anchor: Anchor) -> Align {
    let (h, v) = match anchor {
        Anchor::TopLeft => (0.0, 0.0),
        Anchor::Top => (0.5, 0.0),
        Anchor::TopRight => (1.0, 0.0),
        Anchor::Left => (0.0, 0.5),
        Anchor::Center => (0.5, 0.5),
        Anchor::Right => (1.0, 0.5),
        Anchor::BottomLeft => (0.0, 1.0),
        Anchor::Bottom => (0.5, 1.0),
        Anchor::BottomRight => (1.0, 1.0),
    };
    Align::new(h, v)
}

// Where a node's text sits: what the node says, else centered for a button and left and top for everything else.
fn node_align(said: Option<Anchor>, button: bool) -> Align {
    match said {
        Some(anchor) => align_of(anchor),
        None if button => Align::CENTER,
        None => Align::START,
    }
}

// The nodes of a tree in paint order.
fn paint_order<R: Real>(tree: &Tree<R>) -> Vec<NodeId> {
    let mut order = Vec::new();
    let mut stack = vec![tree.root()];
    while let Some(id) = stack.pop() {
        order.push(id);
        stack.extend(tree.children(id).iter().rev().copied());
    }
    order
}

/// Reads the styles and span lists of `source` (the text `loaded` was read from), makes the spans of every node that has `text` or `spans`,
/// gives each such node a content key (`Tree::set_content`) and returns the book with every problem as a line of text.
///
/// A key that several nodes name is one entry they share when they also align it the same way. A node whose key the file does not have, or names a list that is not a list,
/// is left without content. `lib` is the loaded fonts, which the book keeps.
pub fn attach<R: Real>(loaded: &mut Loaded<R>, source: &str, lib: FontLibrary, base: Base) -> Result<(TextBook, Vec<String>), DixError> {
    let order = paint_order(&loaded.tree);
    let mut keys: Vec<String> = Vec::new();
    for id in &order {
        if let Some(k) = loaded.meta.get(id).and_then(|m| m.spans.as_ref()) {
            if !keys.contains(k) {
                keys.push(k.clone());
            }
        }
    }
    let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
    let rich = rich_from_str(source, &key_refs)?;

    let mut events: Vec<String> = rich.styles.events.iter().map(ToString::to_string).collect();
    let (sheet, sheet_events) = StyleSheet::build(&rich.styles.defs, &lib);
    events.extend(sheet_events.iter().map(ToString::to_string));

    let style = TextStyle::new(base.font, base.size);
    let look = Look::new(base.color);
    let mut resolved: HashMap<String, Vec<Span>> = HashMap::new();
    for (key, read) in &rich.spans {
        events.extend(read.events.iter().map(ToString::to_string));
        let absent = read.events.iter().any(|e| matches!(e, SpanReadEvent::NoSpansList { .. } | SpanReadEvent::SpansNotAList { .. }));
        if absent {
            continue;
        }
        let (spans, style_events) = sheet.resolve(&lib, style, look, &read.spans);
        events.extend(style_events.iter().map(ToString::to_string));
        resolved.insert(key.clone(), spans);
    }

    let mut book = TextBook::new(lib);
    // Nodes share a list when they name one key and align it the same way.
    let mut shared: HashMap<(String, u32, u32), ContentKey> = HashMap::new();
    for id in order {
        let Some(meta) = loaded.meta.get(&id) else { continue };
        let label = meta.name.clone().unwrap_or_else(|| "(unnamed)".to_string());
        let align = node_align(meta.align, meta.kind.as_ref().is_some_and(|k| k.field == "Button"));
        let content = if let Some(k) = &meta.spans {
            let slot = (k.clone(), align.h.to_bits(), align.v.to_bits());
            match (shared.get(&slot), resolved.get(k)) {
                (Some(c), _) => Some(*c),
                (None, Some(spans)) => {
                    let c = book.add_aligned(spans.clone(), align);
                    shared.insert(slot, c);
                    Some(c)
                }
                (None, None) => {
                    events.push(format!("node '{label}': no list of spans under '{k}'; the node has no content"));
                    None
                }
            }
        } else {
            meta.text.as_deref().map(|t| book.plain_aligned(t, style, look, align))
        };
        if content.is_some() {
            loaded.tree.set_content(id, content);
        }
    }
    Ok((book, events))
}
