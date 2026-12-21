# mid-ui input: the contract (B4)

Written 2026-12-20. The deliverable of B4 in `docs/mid-ui-roadmap.md`: how a touch or a mouse becomes presses,
drags, focus and text in the UI, and what the code that exists does. The first slice is built
(`crates/mid-ui/src/input.rs`, `docs/mid-ui.md`, section "input.rs"). Scroll physics, the keypad, text events,
overlays and the host mapping are design only. Every statement is marked **[built]** (code and tests exist),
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
| 7 | **Focus.** A tap that lifts over a `FOCUS` node focuses it. A tap on nothing that takes anything lets go of the focus. A tap on a `PRESS`-only node leaves it, which is what lets a keypad button type into the focused field. A drag never changes the focus. | [built] |
| 8 | **The speed of a release** is taken from the last 8 samples, over the last 100 ms of them; a finger that rested more than 80 ms before lifting leaves at zero; two samples less than 1 ms apart say nothing. These are chosen values, to be tuned on the phone. | [built], values [reasoned] |
| 9 | **The UI-versus-world seam is `UiState::owns(pointer)`**: true when the pointer went down on an interactive node. A pointer that is not owned goes to the world (orbit, pinch). It extends `hit::claims_pointer`, which stays. | [built] |
| 10 | **Hover is a separate call** (`UiState::hover`), made by hosts that have a mouse. Touch hosts never call it. | [built] |
| 11 | **Up to five pointers**, each tracked on its own; a sixth is ignored, a repeated down ends the old touch as cancelled, a non-finite position or time is ignored, a cancel needs neither. | [built] |
| 12 | **A removed node is let go of by `prune`**, once a frame after the host changed the tree: hover and focus clear, a press is cancelled, a drag ends as cancelled. | [built] |
| 13 | **The soft keyboard helper is Kotlin** (D11, decided 2026-11-26). The roadmap's B4 text said Java first; that text is corrected with this document. | decided |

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
| cancel (the system took it) | `PressCancelled`, or `DragEnd` with `cancelled: true` and zero speed |

`Pressed` fires at the down, so a button can show it at once; a swipe that starts a scroll cancels it. A widget that
does not want a flash of "pressed" at the start of every scroll delays that look by about 100 ms: a widget's rule,
not the layer's.

## 4. Scrolling [designed]

A pure `ScrollState` in `mid-ui` (slice 2 of A5): the offset, the content size and the viewport size on its axis, a velocity.
- A `Drag` moves the offset so the content follows the finger. The offset is clamped to the content; there is no overscroll in v1.
- A `DragEnd` with a velocity starts a fling: `v` decays as `v *= exp(-k * dt)` and the offset advances by `v * dt`, until
  `|v|` is under 5 units a second or the edge is reached. `k` starts at 4 a second (a time constant of 0.25 s: a release at
  2000 units a second travels about 500 units). Chosen, to be tuned on the phone.
- A touch that lands on a flinging area stops it, and that touch does not press what is under it, so a tap meant to stop a
  fling does not press a button. The host tells `UiState` which node is moving (`set_moving`); the touch then starts as a
  drag owned by that node. This needs a small addition to the down rule and is not written.
- The mouse wheel is not a pointer event; it comes as its own scroll event with a delta.
- `LazyRows` (`docs/mid-ui.md`, "lazy.rs") takes the scroll offset; the two do not know each other.

## 5. Text input [designed]

- **Where it lives.** The caret, the selection and the composition range live in the widget layer, above the text crate
  (`docs/mid-ui-contracts.md`, 3.3, decided 2026-11-26). `UiState` only says which node has the focus.
- **Events.** The focused node is sent text events, not pointer events: insert a string, backspace, delete forward, move
  by a character, a word, to the ends (each with a select flag), commit, a composition (the text an OS keyboard is still
  building, with its range), and an action (done, next, search).
- **The keypad** is a widget made of `PRESS` buttons that send those events to the focused field. Decision 7 is why a keypad
  tap does not blur the field.
- **A numeric field** scrubs on a sideways drag (`DRAG_X`) and takes the keypad on a tap. It parses on commit or blur; a
  value that does not parse goes back to what it was.
- **The OS keyboard** is the Kotlin helper (A10): the host shows or hides it on `Focused` with the kind of field, and sends
  composition and commit back as the events above. Not reached.

## 6. Overlays and modal capture [designed]

A popup list or a menu is a node appended last under the root, so paint order puts it on top and `hit_test` finds it
first. A modal one needs two more rules: while it is open, hit testing is limited to its subtree, and a tap outside it is a
`Dismiss` event for it. Both are small additions to `hit.rs` and `UiState`, and are written with the popup list in A6.

## 7. The host [designed]

- **Android.** `MotionEvent` down and pointer-down become `Down` with the pointer's id, moves become `Move` (one per active
  pointer), up and pointer-up become `Up`, and cancel becomes `cancel_all`. The time is the event's time in seconds. The
  positions are in pixels, and the slop is 10 times the editor's unit.
- **Desktop with a mouse.** The button is pointer 0; motion with no button calls `hover`.
- **The editor (A9).** Its tracker keeps the world gestures (orbit, pinch) for pointers `UiState` does not own. Its hot
  areas (`Ui.hot`, the rectangles it taps by hand) become `PRESS` nodes in the tree it already builds for layout, and its
  rows scroll by a `ScrollState`. Until then nothing in the editor calls `UiState`.

## 8. Verification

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
