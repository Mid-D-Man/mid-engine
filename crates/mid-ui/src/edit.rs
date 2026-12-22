// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ui.md, section "edit.rs" (the contract is docs/mid-ui-input.md, section 5)
// ============================================================================
//! Editing one line of text, and the numeric field built on it.
//!
//! [`TextEvent`]s are what the focused field is told: from a keypad ([`crate::Keypad`]), later from the OS keyboard. [`LineEdit`] is
//! the text, the caret and the selection. [`NumberField`] is a value a finger can scrub sideways, or tap and type a new one into.
//! Neither draws, owns a node or reads a clock: a widget feeds them events and reads [`NumberField::display`], the caret and the
//! selection to draw.

use core::ops::Range;

use crate::input::EventKind;
use crate::real::Real;
use crate::tree::NodeId;

/// Where a caret moves to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cursor {
    /// One character back.
    Left,
    /// One character forward.
    Right,
    /// The start of the line.
    Start,
    /// The end of the line.
    End,
}

/// What a focused field is told to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextEvent {
    /// Put this text at the caret, over the selection if there is one.
    Insert(String),
    /// Delete the selection, or the character before the caret.
    Backspace,
    /// Delete the selection, or the character after the caret.
    Delete,
    /// Move the caret; with `select` the selection stretches to it.
    Move {
        /// Where to.
        to: Cursor,
        /// Whether the selection follows.
        select: bool,
    },
    /// Select the whole line.
    SelectAll,
    /// Flip the sign of a number being typed.
    ToggleSign,
    /// Done: take what was typed.
    Commit,
    /// Give up: go back to what there was.
    Cancel,
}

/// A line of text with a caret and a selection. The text only ever changes to something its `accept` function allows.
#[derive(Clone, Debug)]
pub struct LineEdit {
    text: String,
    /// Byte index of the caret, on a character boundary.
    caret: usize,
    /// The other end of the selection; equal to `caret` when nothing is selected.
    anchor: usize,
    max_chars: usize,
    accept: fn(&str) -> bool,
}

fn accept_any(_: &str) -> bool {
    true
}

fn prev_boundary(text: &str, i: usize) -> usize {
    text[..i].char_indices().next_back().map_or(0, |(p, _)| p)
}

fn next_boundary(text: &str, i: usize) -> usize {
    text[i..].chars().next().map_or(i, |c| i + c.len_utf8())
}

impl Default for LineEdit {
    fn default() -> Self {
        Self::new()
    }
}

impl LineEdit {
    /// An empty line that takes any text, up to 256 characters.
    pub fn new() -> Self {
        LineEdit { text: String::new(), caret: 0, anchor: 0, max_chars: 256, accept: accept_any }
    }

    /// A line that takes only text `accept` says yes to. It is asked about the whole line the edit would make, so it can allow `-` or `.`
    /// only where they belong.
    pub fn with_accept(accept: fn(&str) -> bool) -> Self {
        LineEdit { accept, ..Self::new() }
    }

    /// Limits the line to `n` characters.
    pub fn with_max_chars(mut self, n: usize) -> Self {
        self.max_chars = n;
        self
    }

    /// The text.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Where the caret is, as a byte index on a character boundary.
    pub fn caret(&self) -> usize {
        self.caret
    }

    /// The selected bytes; empty when nothing is selected.
    pub fn selection(&self) -> Range<usize> {
        self.caret.min(self.anchor)..self.caret.max(self.anchor)
    }

    /// `true` when something is selected.
    pub fn has_selection(&self) -> bool {
        self.caret != self.anchor
    }

    /// Replaces the whole text (cut to the length limit), with the caret at the end and nothing selected. The text is not asked of `accept`:
    /// the owner is the one setting it.
    pub fn set_text(&mut self, text: &str) {
        self.text = text.chars().take(self.max_chars).collect();
        self.caret = self.text.len();
        self.anchor = self.caret;
    }

    /// Selects the whole line, with the caret at its end.
    pub fn select_all(&mut self) {
        self.anchor = 0;
        self.caret = self.text.len();
    }

    // Puts `with` in place of the selection (or at the caret). A line `accept` or the length limit refuses is left as it was.
    fn replace_selection(&mut self, with: &str) -> bool {
        let r = self.selection();
        let mut candidate = String::with_capacity(self.text.len() + with.len());
        candidate.push_str(&self.text[..r.start]);
        candidate.push_str(with);
        candidate.push_str(&self.text[r.end..]);
        if candidate.chars().count() > self.max_chars || !(self.accept)(&candidate) {
            return false;
        }
        let changed = candidate != self.text;
        self.text = candidate;
        self.caret = r.start + with.len();
        self.anchor = self.caret;
        changed
    }

    /// Types `s` at the caret, over the selection. `false` when `s` is empty or the line would not be allowed.
    pub fn insert(&mut self, s: &str) -> bool {
        !s.is_empty() && self.replace_selection(s)
    }

    /// Deletes the selection, or the character before the caret.
    pub fn backspace(&mut self) -> bool {
        if self.has_selection() {
            return self.replace_selection("");
        }
        if self.caret == 0 {
            return false;
        }
        self.anchor = prev_boundary(&self.text, self.caret);
        let done = self.replace_selection("");
        if !done {
            self.anchor = self.caret;
        }
        done
    }

    /// Deletes the selection, or the character after the caret.
    pub fn delete(&mut self) -> bool {
        if self.has_selection() {
            return self.replace_selection("");
        }
        if self.caret >= self.text.len() {
            return false;
        }
        self.anchor = next_boundary(&self.text, self.caret);
        let done = self.replace_selection("");
        if !done {
            self.anchor = self.caret;
        }
        done
    }

    /// Moves the caret. Without `select`, a move left or right with something selected goes to that end of the selection and clears it.
    pub fn move_caret(&mut self, to: Cursor, select: bool) {
        let r = self.selection();
        let target = match to {
            Cursor::Left if self.has_selection() && !select => r.start,
            Cursor::Right if self.has_selection() && !select => r.end,
            Cursor::Left => prev_boundary(&self.text, self.caret),
            Cursor::Right => next_boundary(&self.text, self.caret),
            Cursor::Start => 0,
            Cursor::End => self.text.len(),
        };
        self.caret = target;
        if !select {
            self.anchor = target;
        }
    }

    /// Applies an event that edits the line. Returns `true` when the text, the caret or the selection changed. `Commit`, `Cancel` and
    /// `ToggleSign` are not the line's to answer and do nothing here.
    pub fn apply(&mut self, ev: &TextEvent) -> bool {
        let before = (self.caret, self.anchor);
        match ev {
            TextEvent::Insert(s) => return self.insert(s),
            TextEvent::Backspace => return self.backspace(),
            TextEvent::Delete => return self.delete(),
            TextEvent::Move { to, select } => self.move_caret(*to, *select),
            TextEvent::SelectAll => self.select_all(),
            TextEvent::ToggleSign | TextEvent::Commit | TextEvent::Cancel => return false,
        }
        (self.caret, self.anchor) != before
    }
}

// A number being typed: an optional minus, digits, at most one point. "", "-", "." and "-." are allowed on the way to one.
fn is_partial_number(s: &str) -> bool {
    let body = s.strip_prefix('-').unwrap_or(s);
    let mut points = 0;
    body.chars().all(|c| match c {
        '0'..='9' => true,
        '.' => {
            points += 1;
            points <= 1
        }
        _ => false,
    })
}

fn round_to(v: f64, decimals: u8) -> f64 {
    let m = 10f64.powi(i32::from(decimals));
    (v * m).round() / m
}

fn format_number(v: f64, decimals: u8) -> String {
    let s = format!("{:.*}", usize::from(decimals), v);
    match s.strip_prefix('-') {
        // A value that rounds to zero is shown as 0, not -0.
        Some(rest) if rest.chars().all(|c| c == '0' || c == '.') => rest.to_string(),
        _ => s,
    }
}

/// A number in a field: a finger drags it sideways to change it, or taps it and types a new one.
///
/// The value is an `f64` kept inside `min..=max` and rounded to `decimals` places, so what is drawn is what is held.
#[derive(Clone, Debug)]
pub struct NumberField {
    value: f64,
    min: f64,
    max: f64,
    decimals: u8,
    /// How much the value changes for one unit of sideways drag.
    per_unit: f64,
    edit: Option<LineEdit>,
    /// The value when the drag began, and how far the pointer has gone since.
    scrub: Option<(f64, f64)>,
}

impl NumberField {
    /// A field holding `value`, with no range, 2 decimals and a scrub of 0.1 for every unit dragged.
    pub fn new(value: f64) -> Self {
        let mut f = NumberField { value: 0.0, min: f64::MIN, max: f64::MAX, decimals: 2, per_unit: 0.1, edit: None, scrub: None };
        f.set_value(value);
        f
    }

    /// Limits the value to `min..=max` (swapped if given the wrong way round), and brings the held value inside. A bound that is not a
    /// number leaves the range as it was.
    pub fn with_range(mut self, min: f64, max: f64) -> Self {
        if !(min.is_finite() && max.is_finite()) {
            return self;
        }
        let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
        self.min = lo;
        self.max = hi;
        let v = self.value;
        self.set_value(v);
        self
    }

    /// How many decimals the value is shown with and rounded to (at most 9).
    pub fn with_decimals(mut self, decimals: u8) -> Self {
        self.decimals = decimals.min(9);
        let v = self.value;
        self.set_value(v);
        self
    }

    /// How much the value changes for one unit of sideways drag.
    pub fn with_scrub(mut self, per_unit: f64) -> Self {
        self.per_unit = if per_unit.is_finite() { per_unit } else { 0.0 };
        self
    }

    /// The value.
    pub fn value(&self) -> f64 {
        self.value
    }

    fn fit(&self, v: f64) -> f64 {
        round_to(v, self.decimals).clamp(self.min, self.max)
    }

    /// Sets the value from outside (the thing it shows changed), brought inside the range and rounded. A value that is not a number is
    /// ignored. A line being typed is left alone, and what it reverts to is this value.
    pub fn set_value(&mut self, v: f64) {
        if v.is_finite() {
            self.value = self.fit(v);
        }
    }

    /// `true` while a value is being typed.
    pub fn is_editing(&self) -> bool {
        self.edit.is_some()
    }

    /// The text to draw: what is being typed, or the value with its decimals.
    pub fn display(&self) -> String {
        match &self.edit {
            Some(e) => e.text().to_string(),
            None => format_number(self.value, self.decimals),
        }
    }

    /// The caret, as a byte index into [`NumberField::display`], while typing.
    pub fn caret(&self) -> Option<usize> {
        self.edit.as_ref().map(LineEdit::caret)
    }

    /// The selected bytes of [`NumberField::display`], while typing; empty when nothing is selected.
    pub fn selection(&self) -> Option<Range<usize>> {
        self.edit.as_ref().map(LineEdit::selection)
    }

    /// Starts typing: the line is the value as it is shown, all selected, so the first digit replaces it.
    pub fn begin_edit(&mut self) {
        if self.edit.is_some() {
            return;
        }
        let mut e = LineEdit::with_accept(is_partial_number).with_max_chars(24);
        e.set_text(&format_number(self.value, self.decimals));
        e.select_all();
        self.edit = Some(e);
        self.scrub = None;
    }

    /// Ends typing and takes the line as the value if it is a number: it is rounded and brought inside the range. A line that is not a
    /// number (empty, or just `-` or `.`) leaves the value as it was. Returns the new value when it differs from the old one.
    pub fn commit(&mut self) -> Option<f64> {
        let e = self.edit.take()?;
        let parsed: f64 = e.text().parse().ok().filter(|v: &f64| v.is_finite())?;
        let v = self.fit(parsed);
        let changed = v != self.value;
        self.value = v;
        changed.then_some(v)
    }

    /// Ends typing and goes back to the value.
    pub fn cancel(&mut self) {
        self.edit = None;
    }

    fn toggle_sign(&mut self) {
        let Some(e) = &mut self.edit else { return };
        let flipped = match e.text().strip_prefix('-') {
            Some(rest) => rest.to_string(),
            None => format!("-{}", e.text()),
        };
        if is_partial_number(&flipped) {
            e.set_text(&flipped);
        }
    }

    /// Takes one text event. Typing events edit the line, if one is open; `Commit` and `Cancel` end it. Returns the new value when the event
    /// made the value change.
    pub fn text_event(&mut self, ev: &TextEvent) -> Option<f64> {
        match ev {
            TextEvent::Commit => self.commit(),
            TextEvent::Cancel => {
                self.cancel();
                None
            }
            TextEvent::ToggleSign => {
                self.toggle_sign();
                None
            }
            other => {
                if let Some(e) = &mut self.edit {
                    e.apply(other);
                }
                None
            }
        }
    }

    /// A sideways drag began. Anything being typed is taken first, as when the field loses the focus.
    pub fn scrub_start(&mut self) -> Option<f64> {
        let taken = self.commit();
        self.scrub = Some((self.value, 0.0));
        taken
    }

    /// The pointer moved `dx` units sideways during a drag. Returns the new value when it changed.
    pub fn scrub(&mut self, dx: f64) -> Option<f64> {
        let (from, moved) = self.scrub?;
        if !dx.is_finite() {
            return None;
        }
        let moved = moved + dx;
        self.scrub = Some((from, moved));
        let v = self.fit(from + moved * self.per_unit);
        let changed = v != self.value;
        self.value = v;
        changed.then_some(v)
    }

    /// The drag ended.
    pub fn scrub_end(&mut self) {
        self.scrub = None;
    }

    /// Takes one event of the input layer for the field whose node is `node`: a drag on it scrubs, the focus coming to it opens the line,
    /// and the focus going anywhere else takes what was typed. Returns the new value when the event made it change.
    pub fn handle<R: Real>(&mut self, node: NodeId, kind: &EventKind<R>) -> Option<f64> {
        match *kind {
            EventKind::DragStart { node: n, .. } if n == node => self.scrub_start(),
            EventKind::Drag { node: n, delta, .. } if n == node => self.scrub(delta.x.to_f64()),
            EventKind::DragEnd { node: n, .. } if n == node => {
                self.scrub_end();
                None
            }
            // A tap opens the line whether or not the focus moved: a field that kept the focus after Done is tapped again.
            EventKind::Focused { node: Some(n) } | EventKind::Activated { node: n } if n == node => {
                self.begin_edit();
                None
            }
            EventKind::Focused { .. } => self.commit(),
            _ => None,
        }
    }
}
