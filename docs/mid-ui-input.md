# mid-ui input: the contract (B4)

Written 2026-12-20. The deliverable of B4 in `docs/mid-ui-roadmap.md`: how a touch or a mouse becomes presses,
drags, focus and text in the UI, and what the code that exists does. The first slice is built
(`crates/mid-ui/src/input.rs`, `docs/mid-ui.md`, section "input.rs"), and since 2026-12-21 so is the scroll state with its
fling and the catch of a coasting area (`crates/mid-ui/src/scroll.rs`), and since 2026-12-22 the text events, the line editor, the numeric
field and the keypad (`edit.rs`, `keypad.rs`). The OS keyboard, overlays and the host mapping are design only. Every statement is marked **[built]** (code and tests exist),
**[designed]** (decided here, not written) or **[reasoned]** (an argument, not run). **Nothing here has been run on the
phone.** Every number that says how a gesture feels is a chosen value, not a measured one.

## 1. What this covers

Pointer and touch events, hit order, press and activate, drag ownership, capture, the speed a drag leaves at, focus,
hover, scrolling with touch inertia, text input through a keypad and through the OS keyboard, overlays. It reads the
harness stack's input pass (`docs/research-ui-harness.md`, "Input") for hit order and state, and the editor's own
gesture tracker (`crates/mid-editor/src/input.rs`: taps, a slop distance, drags, a pinch of two fingers) for what the phone
already does.

## 2. Decisions

| # | Decision | Status |
|---|---|---|
| 1 | **Hover, press and focus are fields of a `UiState`, not relations on one entity (D8).** `UiState` is plain data owned by the host, so it works under every node model B2 may choose, and it can become an ECS resource unchanged. The harness stack's relations avoid moving nodes between tables when hover changes; that cost does not exist while the tree is `mid-ui`'s own arena. Revisit with B2. | [built] |
| 2 | **The input layer answers with events, not callbacks.** `UiState::pointer(tree, event, &mut out)` appends `UiEvent`s; a widget reads the ones that name its node. No widget state lives in `UiState`. | [built] |
| 3 | **What a node takes is a `Caps` on the node** (`PRESS`, `FOCUS`, `DRAG_X`, `DRAG_Y`), stored in the tree next to the style, not in it: a style is a layout and look rule and caps are behavior. A pointer finds the topmost interactive node (`hit_test`, paint order) and then the nearest ancestor-or-self that has the capability, as a browser bubbles an event. A label inside a button needs no caps. | [built] |
| 4 | **Tap and drag are told apart by a slop distance the host gives in UI units** (the editor uses 10 units). A press activates only if the pointer never left the slop and lifted over the node it pressed. | [built] |
| 5 | **A drag goes to the nearest ancestor-or-self of the touched node that takes the axis the pointer mostly moved on when it passed the slop** (`DRAG_X` or `DRAG_Y`; a tie is y). The choice is made once. A numeric field with `DRAG_X` inside a list with `DRAG_Y` scrubs on a sideways swipe and lets a vertical swipe scroll the list. When nobody takes the axis the touch is dead: the press is cancelled and nothing more comes of it. | [built] |
| 6 | **The drag owner keeps the pointer until it lifts**, wherever it goes (implicit capture). The first `Drag` carries the whole distance from the start, so scrolled content does not lag by the slop. | [built] |
| 7 | **Focus.** A tap that lifts over a `FOCUS` node focuses it. A tap on nothing that takes a press or the focus lets go of the focus; the blank space of a scroll area is such a place (changed 2026-12-24, found by the editor). A tap on a `PRESS`-only node leaves it, which is what lets a keypad button type into the focused field. A drag never changes the focus. | [built] |
| 8 | **The speed of a release** is taken from the last 8 samples, over the last 100 ms of them; a finger that rested more than 80 ms before lifting leaves at zero; two samples less than 1 ms apart say nothing. These are chosen values, to be tuned on the phone. | [built], values [reasoned] |
| 9 | **The UI-versus-world seam is `UiState::owns(pointer)`**: true when the pointer went down on an interactive node. A pointer that is not owned goes to the world (orbit, pinch). It extends `hit::claims_pointer`, which stays. | [built] |
| 10 | **Hover is a separate call** (`UiState::hover`), made by hosts that have a mouse. Touch hosts never call it. | [built] |
| 11 | **Up to five pointers**, each tracked on its own; a sixth is ignored, a repeated down ends the old touch as cancelled, a non-finite position or time is ignored, a cancel needs neither. | [built] |
| 12 | **A removed node is let go of by `prune`**, once a frame after the host changed the tree: hover and focus clear, a press is cancelled, a drag ends as cancelled. | [built] |
| 13 | **A touch on an area that is coasting catches it.** A widget tells `UiState` which of its nodes are coasting (`set_moving`, every frame, from `ScrollState::is_flinging`). A touch that lands on such a node, or inside it, is a `Caught` and a `DragStart` owned by it, with nothing pressed, so the tap that stops a fling does not press a button. The nearest coasting area above the touch is the one caught; a node that takes no drags cannot be; a touch outside the area is untouched. The caught touch is a drag from the first move, with no slop to cross. It does not change the focus. | [built] |
| 14 | **A numeric field opens all selected, commits on Done or blur, reverts what is not a number, and rounds to its decimals.** A sideways drag scrubs it. The keypad is buttons that leave the focus alone. Details in section 5. | [built] |
| 15 | **The soft keyboard helper is Kotlin** (D11, decided 2026-11-26). The roadmap's B4 text said Java first; that text is corrected with this document. | decided |

## 3. The event model [built]

A pointer event is `{ id, phase, pos, time }` with the phase `Down`, `Move`, `Up` or `Cancel`, in the tree's
coordinates and in seconds. What comes out, by touch:

| Touch | Events |
|---|---|
| tap on a button | `Pressed`, `Activated` |
| tap, lifted off the button but inside the slop | `Pressed`, `PressCancelled` |
| button in a list, swiped vertically | `Pressed`, then `PressCancelled`, `DragStart(list)`, `Drag`, ..., `DragEnd(list, velocity)` |
| tap on a text field | `Focused(field)` |
| tap on blank panel | `Focused(None)` if something had the focus |
| anything that went down on nothing interactive | none: `owns` is false and the host gives it to the world |
| touch on an area that is coasting | `Caught`, `DragStart`: nothing is pressed (decision 13) |
| cancel (the system took it) | `PressCancelled`, or `DragEnd` with `cancelled: true` and zero speed |

`Pressed` fires at the down, so a button can show it at once; a swipe that starts a scroll cancels it. A widget that
does not want a flash of "pressed" at the start of every scroll delays that look by about 100 ms: a widget's rule,
not the layer's.

## 4. Scrolling [built, 2026-12-21]

`ScrollState` in `crates/mid-ui/src/scroll.rs`: pure numbers, one axis, no nodes and no clock.
- **The range.** `set_extent(content, viewport)`; the offset is 0 at the start and `max_offset` (content minus window, never below
  0) at the end, and is brought back inside when the extent changes. A length that is negative or not a number is 0.
- **A drag** moves the offset so the content follows the finger (the pointer moving toward the start of the axis grows the offset).
  There is no overscroll in v1: the offset stops at the ends.
- **A release** starts a fling in the direction the finger was going if it is at least `min_fling` (50 units a second) and is not
  pushing against the end it is already at; a cancelled release does not.
- **The fling** decays as `v * exp(-friction * t)` with `friction` 4 a second, so a release at `v` travels about `v / 4` units (a time
  constant of 0.25 s: 2000 units a second travels about 500). `step(dt)` uses the closed form for both the speed and the distance, so
  the result does not depend on how the time is cut into frames. The fling stops when the speed is under `stop_speed` (5 units a second) or
  at an end. These three numbers are `ScrollTuning`, and are chosen values, to be tuned on the phone.
- **Events.** `handle(node, axis, &kind)` takes the events of the input layer: a catch stops the fling, a drag moves the content, the end
  of a drag may start a fling; it returns whether the event was about its node.
- **The catch** is decision 13: a widget passes `is_flinging()` to `UiState::set_moving` every frame.
- **Not events:** the mouse wheel and a jump are `wheel(delta)` and `scroll_to(offset)`, which also stop a fling; the host calls them.
- **`LazyRows`** takes the offset (`visible(offset, view)`) and gives the extent (`extent()`); a test runs a fling to the end of
  1000 rows and checks the last rows are the ones in view.

## 5. Text input

### 5.1 Built 2026-12-22: text events, the line, the numeric field, the keypad

`crates/mid-ui/src/edit.rs` and `keypad.rs`.
- **Text events** (`TextEvent`): insert a string, backspace, delete forward, move the caret (left, right, start, end, each with a
  select flag), select all, flip the sign, commit, cancel. They go to the focused field, not to the pointer layer.
- **The line** (`LineEdit`): text, caret, selection, a character limit and an `accept` function that is asked about the whole line
  an edit would make, so `-` and `.` are allowed only where they belong and a paste is all or nothing. The caret is a byte index
  on a character boundary. Word movement is not built.
- **The numeric field** (`NumberField`, an `f64` with a range and a number of decimals):
  - opening the line **selects it all**, so the first digit replaces the value;
  - **commit** takes the line if it is a number, rounds it to the decimals and brings it inside the range; a line that is not a
    number (empty, `-`, `.`) reverts. **Cancel** reverts;
  - **losing the focus commits** (the same rules);
  - a **sideways drag** (`DRAG_X`) scrubs the value by `per_unit` for every unit dragged, from the value the drag began at; a drag
    takes a line being typed first; a vertical drag belongs to the list around the field (decision 5);
  - a **tap on a field that already has the focus** opens the line again (the focus does not change, so no `Focused` comes), and a
    tap while typing leaves the line as it is. So the field takes `PRESS` as well as `FOCUS` and `DRAG_X`;
  - a value set from outside while typing does not disturb the line, and is what a cancel returns to.
- **The keypad** (`Keypad::new`) adds 15 `PRESS` keys in four rows: `7 8 9 Del`, `4 5 6 +/-`, `1 2 3 Esc`, `0 . Done` (Done twice as
  wide). An `Activated` key becomes a `TextEvent` (`on_event`); a tap on a key leaves the focus on the field (decision 7).
- **Who ends the edit.** The widget that routes events clears the focus when `Done` or `Esc` arrives (`UiState::focus(.., None)`),
  which the field then sees as losing it. `NumberField` cannot do this itself: it does not own the input state.

### 5.2 Designed, not built

- **The OS keyboard** is the Kotlin helper (A10): the host shows or hides it on `Focused` with the kind of field, and sends commit and
  composition back. Composition (text the keyboard is still building, with its range) needs a text event of its own.
- **Where the caret, selection and composition live** is the widget layer, above the text crate (`docs/mid-ui-contracts.md`, 3.3,
  decided 2026-11-26): `LineEdit` is that layer for one line.
- **A multi-line field**, word movement, clipboard: later.

## 6. Overlays and modal capture [designed]

A popup list or a menu is a node appended last under the root, so paint order puts it on top and `hit_test` finds it
first. A modal one needs two more rules: while it is open, hit testing is limited to its subtree, and a tap outside it is a
`Dismiss` event for it. Both are small additions to `hit.rs` and `UiState`, and are written with the popup list in A6.

## 7. The host [designed]

- **Android.** `MotionEvent` down and pointer-down become `Down` with the pointer's id, moves become `Move` (one per active
  pointer), up and pointer-up become `Up`, and cancel becomes `cancel_all`. The time is the event's time in seconds. The
  positions are in pixels, and the slop is 10 times the editor's unit.
- **Desktop with a mouse.** The button is pointer 0; motion with no button calls `hover`.
- **The editor (A9)** [built 2026-12-24]. Its tracker keeps the world gestures (orbit, pinch) for pointers `UiState` does
  not own. Its buttons, rows and fields are nodes of a tree of their own, declared each frame by key (`docs/mid-editor.md`,
  `hot.rs`), its panel scrolls by a `ScrollState`, and its inspector edits numbers with `NumberField` and `Keypad`.

## 8. Verification

Keypad and numeric field, 2026-12-22, rustc 1.100.1 from conda-forge: 28 tests in `tests/edit.rs` (the line's insert, selection, deletion,
multi-byte characters, caret moves, the accept function and the length limit, 20,000 random edits; the field's formatting, range,
typing rules, commit and cancel, sign, scrubbing, the input layer's events at both scalars, 30,000 random steps) and 13 in
`tests/keypad.rs` (the 15 keys and their layout, and whole flows through a real tree and `UiState`: tap, type, Done, Esc, tap again,
blur, scrub, and a vertical drag on a field in a list). Twenty-one hand-made mutants were run and all were caught; one of them
(reopening a line already open resets it) first survived, and the test for tapping the field while typing was added for it. Clippy
reports nothing in the new code and the wasm32 check passes. **Not run:** the phone, and no host draws the keypad or a field yet.

Scroll and catch, 2026-12-21, rustc 1.100.1 from conda-forge: 26 tests in `tests/scroll.rs` (the range, the drag and its clamps, the release
rules, the fling's distance and its independence of the frame rate against the closed form, the ends, the stop speed, friction 0, bad
`dt`, wheel and jump, `handle` and its axis, `f32` against `f64`, `LazyRows`, and a fling caught by a real touch in a real tree, which
then scrolls again or is tapped) and 8 more in `tests/input.rs` for the catch (nearest area, outside touches, a node that takes no
drags, `set_moving` idempotent, the caught touch as a drag, focus left alone, `prune`). Nineteen hand-made mutants (drag sign,
no minimum fling, a fling out of an end, a distance that is not the integral, a fling that never stops, no start edge, a drag that
keeps the fling, a drag taken from any node, a wheel or a shrunken range that keeps the fling, a cancelled release that flings, and
six of the catch) were run: eighteen were caught, one was equivalent. That one removes the guard that stops `step` during a drag, which
no public sequence can reach because starting a drag already zeroes the fling. A mutant of `prune` (stale coasting areas kept) first
survived, and `UiState::is_moving` was added so a test can see it. Clippy reports nothing in the new code and the wasm32 check passes.
**Not run:** the phone, a real fling, how the friction, the minimum fling or the stop speed feel.

Built slice, 2026-12-20, rustc 1.100.1 from conda-forge, x86_64: 38 tests in `crates/mid-ui/tests/input.rs`, covering
every row of section 3, the arbitration and capture rules, the release speed (steady, window, rest, noise, a full sample
buffer), focus, hover, pruning, five pointers, non-finite events, `f32` against `f64`, and a run of 4000 random touches that
checks the event order (a press ends once, a drag starts only after its press is cancelled, nothing is left armed after an up).
Thirteen hand-made mutants were each caught: no slop, a tap on nothing never blurring, a cancel not marked, swapped axes,
no rest check, activation wherever the pointer lifted, no ownership, stale hover kept by `prune`, a first drag that loses the
slop, a repeated down keeping the old touch, an ignored speed window, focus where the pointer lifted elsewhere, no pointer
limit. Two of them first survived, and the tests for the speed window and for a lift off a field were added for them. Clippy
reports nothing in the new code and `cargo check --target wasm32-unknown-unknown` passes. **Not run:** the phone, a real
`MotionEvent` stream, any feel of the slop, the speed window or the fling.

## 9. Open for the maintainer

1. Is a slop of 10 units right on the phone, or should it follow the screen's density?
2. The fling friction (4 a second) and the speed window (100 ms) are guesses: say what feels wrong once they are on the phone.
3. Should `Pressed` wait about 100 ms before showing, or is that left to each widget (the position taken above)?
