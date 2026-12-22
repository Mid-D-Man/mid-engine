// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "keypad.rs" (the contract is docs/mid-ui-input.md, section 5)
// ============================================================================
//! A numeric keypad made of buttons in the tree.
//!
//! [`Keypad::new`] adds the keys as nodes that take presses. A tap on one comes back from the input layer as an `Activated` event; the
//! keypad turns it into a [`TextEvent`] for whichever field has the focus. Because a press-only node leaves the focus alone
//! (`docs/mid-ui-input.md`, decision 7), typing on it does not make the field lose it.

use crate::edit::TextEvent;
use crate::geom::Insets;
use crate::input::{Caps, EventKind};
use crate::real::Real;
use crate::style::{Flow, Sizing, Style};
use crate::tree::{NodeId, Tree};

/// One key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    /// A digit, 0 to 9.
    Digit(u8),
    /// The decimal point.
    Point,
    /// Flips the sign.
    Negate,
    /// Deletes the character before the caret, or the selection.
    Backspace,
    /// Gives up the edit.
    Cancel,
    /// Takes the edit.
    Done,
}

const DIGITS: [&str; 10] = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

impl Key {
    /// The text on the key, in ASCII.
    pub fn label(self) -> &'static str {
        match self {
            Key::Digit(d) => DIGITS[usize::from(d.min(9))],
            Key::Point => ".",
            Key::Negate => "+/-",
            Key::Backspace => "Del",
            Key::Cancel => "Esc",
            Key::Done => "Done",
        }
    }

    /// What the key tells the field.
    pub fn event(self) -> TextEvent {
        match self {
            Key::Digit(d) => TextEvent::Insert(DIGITS[usize::from(d.min(9))].to_string()),
            Key::Point => TextEvent::Insert(".".to_string()),
            Key::Negate => TextEvent::ToggleSign,
            Key::Backspace => TextEvent::Backspace,
            Key::Cancel => TextEvent::Cancel,
            Key::Done => TextEvent::Commit,
        }
    }
}

/// The rows of keys, top to bottom, each key with the share of the row's width it gets.
const ROWS: [&[(Key, u8)]; 4] = [
    &[(Key::Digit(7), 1), (Key::Digit(8), 1), (Key::Digit(9), 1), (Key::Backspace, 1)],
    &[(Key::Digit(4), 1), (Key::Digit(5), 1), (Key::Digit(6), 1), (Key::Negate, 1)],
    &[(Key::Digit(1), 1), (Key::Digit(2), 1), (Key::Digit(3), 1), (Key::Cancel, 1)],
    &[(Key::Digit(0), 1), (Key::Point, 1), (Key::Done, 2)],
];

/// The keys of a keypad in the tree.
#[derive(Clone, Debug)]
pub struct Keypad {
    /// The node that holds the four rows. Place it with its own style, or by the style given to [`Keypad::new`].
    pub root: NodeId,
    /// Every key's node, in reading order.
    pub keys: Vec<(NodeId, Key)>,
}

impl Keypad {
    /// Adds a keypad under `parent`: a column of four rows, keys that share the width of their row and rows that share the height.
    /// `container` is the style of the column (its size and place), `key` the style every key starts from (look, margin, radius), and
    /// `gap` the space between keys and between rows. The keys' size is set here, and they take presses and no more. Returns `None` when
    /// `parent` is not in the tree.
    pub fn new<R: Real>(tree: &mut Tree<R>, parent: NodeId, container: Style<R>, key: Style<R>, gap: R) -> Option<Keypad> {
        let root = tree.add_child(parent, Style { flow: Flow::Column, gap, ..container })?;
        let mut keys = Vec::new();
        for row in ROWS {
            let row_id = tree.add_child(
                root,
                Style { flow: Flow::Row, gap, height: Sizing::Fill(R::ONE), width: Sizing::Fill(R::ONE), margin: Insets::ZERO, ..Style::default() },
            )?;
            for &(k, weight) in row {
                let id = tree.add_child(
                    row_id,
                    Style { width: Sizing::Fill(R::from_f32(f32::from(weight))), height: Sizing::Fill(R::ONE), interactive: true, ..key },
                )?;
                tree.set_caps(id, Caps::PRESS);
                keys.push((id, k));
            }
        }
        Some(Keypad { root, keys })
    }

    /// The key whose node is `node`.
    pub fn key_of(&self, node: NodeId) -> Option<Key> {
        self.keys.iter().find(|(n, _)| *n == node).map(|(_, k)| *k)
    }

    /// The node of `key`.
    pub fn node_of(&self, key: Key) -> Option<NodeId> {
        self.keys.iter().find(|(_, k)| *k == key).map(|(n, _)| *n)
    }

    /// What a key's tap tells the focused field: the text event of the key that was activated, and nothing for any other event.
    pub fn on_event<R: Real>(&self, kind: &EventKind<R>) -> Option<TextEvent> {
        match *kind {
            EventKind::Activated { node } => self.key_of(node).map(Key::event),
            _ => None,
        }
    }
}
