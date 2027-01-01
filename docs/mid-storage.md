# mid-storage

What a Mid Engine project keeps on disk: the project file, the names of files inside a project,
whole-file writing and safe `.mdix` reading.

## Overview

`mid-storage` depends on no other engine crate, only on DixScript (feature `dixscript`, for reading).
`mid-prefab` depends on it, so it can never depend on `mid-prefab`: scene save and load are in
`mid-prefab` (`docs/mid-prefab.md`, "`scene.rs`").

Using the engine as a library needs none of this. Nothing has to be in a project folder.

## A project on disk

```
my-game/
  project.mdix
  .gitignore      lists .mid/
  .mid/           what can be rebuilt, not committed
```

No other folder is required or made. `project.mdix`:

```
// Brought to u by MidManStudio
@CONFIG(
  version -> "1.0.0"
  features -> "data"
)

@DATA(
  format_version = 1
  name = "my game"
  start_scene = "scenes/main.scene.mdix"
)
```

`start_scene` is left out when there is none.

## Modules

### `lib.rs`

The exports.

### `error.rs`

`StorageError`, one type for the crate. `Newer` is apart from `Invalid` so that a tool can tell a
person to update the engine.

### `id.rs`

`AssetId`, 128 bits, the name a file keeps when it is renamed or moved. `ParseAssetIdError` says why a
text is not one.

**Decisions:**
- In `.mdix` it is a quoted string of 32 hex characters. DixScript has no integer that wide: it
  refuses one above `i64::MAX`.
- Zero is not an ID, so `Option<AssetId>` is 16 bytes and zero can mean "none" across C.
- Written lowercase, read in either case.
- `new_random` mixes `std`'s OS-seeded hasher keys with the time and a counter. No crate is needed,
  and an ID is a name, not a secret.
- `wasm32-unknown-unknown` has no source of randomness in `std`, so a loader must supply the import
  `env.mid_storage_random_u64`, returning a `u64`.

### `mdix.rs`

`quote` and `HEADER` for writing, `read` for reading.

**Decisions:**
- `read` refuses `@IMPORTS`, `@DLM` and `@SECURITY`. An import reads any path on disk, including an
  absolute one, and DixScript can also import from a URL with its default features (off here).
- The check runs DixScript's tokenizer and looks for the section tokens, not for the words: a string
  or a comment may hold them, and the keyword is taken in any case (`@imports`).
- The loader tokenizes the same text with the same settings, so it cannot see a section the check did
  not.
- `@ENUMS` and `@QUICKFUNCS` are allowed: they are the reason to write a file by hand.
- DixScript answers most syntax errors in `@DATA` with no data and no error. Every engine file has
  data, so `read` reports none as an error.
- The keys come from the root entries of `DixData`'s index. `to_structural_hashmap` gives the same
  result in quadratic time; a test compares the two.
- `mid-prefab` writes with `quote` and `HEADER` and reads with `read`.

### `path.rs`

`ProjectPath`: relative, `/` between parts, no `.`, `..`, `\`, `:` or control characters. The text in
a file is the same on every system, and a file cannot name something outside its project.

### `atomic.rs`

`write_atomic`: a temporary file beside the target, synced, then renamed over it. On a phone the app
can be killed at any moment, and a half-written scene is a lost scene. The folder is synced on Unix
where the file system allows it.

### `project.rs`

`Project` and its `.mdix` form. The text is written here rather than by DixScript, so the same project
is always the same text.

**Decisions:**
- `to_mdix` checks the project first: a file that would not load is not written.
- `format_version` is read before the other keys, so a newer file is reported as newer and not as
  having an unknown key.
- Unknown keys are errors, as in `mid-prefab`. A save would otherwise drop them.
- The start scene must end in `.scene.mdix`.

### `root.rs`

`ProjectRoot`: `create`, `open`, `find` (upwards from a folder), `load`, `save`. `create` writes
`project.mdix` last, so a failure leaves no half-made project, and only adds a line to an existing
`.gitignore`.

### `testing.rs`

A temporary folder for the tests.

## Limits

- DixScript reads an unknown escape such as `\m` as `m`. A hand-written Windows path loses its
  backslashes without an error.
- A symbolic link inside a project can point outside it. `ProjectPath` checks text only.
- Paths are case sensitive on Linux and Android and usually not on macOS or Windows.
- `ProjectRoot::save` does not keep comments added by hand.
- Reading has not been hardened against a file built to hang or to exhaust memory.
- The editor writes `project.mdix` and does not read it. `mid project check` reads it.

## CI and Workflows

`.github/workflows/mid-storage-test.yml` (by hand): rustfmt and clippy (reported only), tests with and
without `dixscript`, tests on 32-bit x86, `cargo check` for `armv7-linux-androideabi` and
`wasm32-unknown-unknown`, results through `scripts/parse_test_results.py`.

The shared parser: with cargo 1.101, test binaries are no longer under `deps/`, so the parser names the
suites "unknown suite". The counts are right except for doc tests, and the run's result does not come
from the parser.

**Tests:** 18 without the feature, 26 with it (`tests/refused_sections.rs` holds the two for refused
sections). Before this was delivered they ran on x86-64 Linux, the two cross targets were checked, and
the 32-bit x86 step had not run.

## Fixes and Problems

### `mdix.rs`

- **Reading was quadratic in the size of the file.** 5,000 nodes of a scene took 45 s in
  `to_structural_hashmap`.

### `project.rs`

- **A syntax slip read as "there is no `format_version`".** DixScript had returned no data at all.
  `mdix::read` now reports empty data as a syntax error, for every reader.
