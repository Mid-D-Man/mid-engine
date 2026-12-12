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

use mid_text::{FontId, FontLibrary, Look, Span, StyleSheet, TextStyle};
use mid_text_mdix::{rich_from_str, DixError, SpanReadEvent};
use mid_ui::{ContentKey, NodeId, Real, Tree};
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
/// A key that several nodes name is one entry they share. A node whose key the file does not have, or names a list that is not a list,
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
    let mut shared: HashMap<String, ContentKey> = HashMap::new();
    for id in order {
        let Some(meta) = loaded.meta.get(&id) else { continue };
        let label = meta.name.clone().unwrap_or_else(|| "(unnamed)".to_string());
        let content = if let Some(k) = &meta.spans {
            match (shared.get(k), resolved.get(k)) {
                (Some(c), _) => Some(*c),
                (None, Some(spans)) => {
                    let c = book.add(spans.clone());
                    shared.insert(k.clone(), c);
                    Some(c)
                }
                (None, None) => {
                    events.push(format!("node '{label}': no list of spans under '{k}'; the node has no content"));
                    None
                }
            }
        } else {
            meta.text.as_deref().map(|t| book.plain(t, style, look))
        };
        if content.is_some() {
            loaded.tree.set_content(id, content);
        }
    }
    Ok((book, events))
}
