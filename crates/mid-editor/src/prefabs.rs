// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "prefabs.rs"
// ============================================================================
//! The editor's [`Shelf`] of prefabs, and what it asks of its host about them.
//!
//! The editor core does no I/O. It keeps the prefabs in memory and queues
//! [`HostRequest`]s: a host writes and deletes the files, puts copied text on
//! the clipboard, and at start hands every file it holds to [`Shelf::load`].
//! The shelf is not part of the world, so resetting the scene keeps it. Every
//! change to its library goes through it, so that the files stay in step.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use mid_prefab::{Prefab, PrefabError, PrefabLibrary};

/// The longest file name made, without its extension. File systems take 255
/// bytes.
const MAX_STEM: usize = 200;
const EXTENSION: &str = ".prefab.mdix";

/// Something the editor wants its host to do. File names are plain names with
/// no directory in them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostRequest {
    /// Keep `text` in the prefab file `file`, replacing what is there.
    Write {
        /// The file's name.
        file: String,
        /// What it is to hold.
        text: String,
    },
    /// Delete the prefab file `file`.
    Remove {
        /// The file's name.
        file: String,
    },
    /// Keep `text` in the project file `path`, replacing what is there. The
    /// path is relative to the project folder, with `/` between its parts;
    /// folders on the way may not exist yet.
    Save {
        /// Where in the project.
        path: String,
        /// What it is to hold.
        text: String,
    },
    /// Put `text` on the clipboard.
    Copy {
        /// The text.
        text: String,
    },
}

#[derive(Clone, Debug)]
struct Kept {
    /// The file the prefab is kept in.
    file: String,
    /// What stands for the prefab while its name may move in the list.
    key: u32,
    /// Whether the file the host holds is JSON.
    json: bool,
}

/// The prefabs the editor holds, and the file each is kept in.
#[derive(Debug)]
pub struct Shelf {
    library: PrefabLibrary,
    /// One entry per prefab of the library, by the same name.
    kept: BTreeMap<String, Kept>,
    /// Files that exist and hold no prefab of the shelf: ones that could not
    /// be read. They are never written over.
    unread: BTreeSet<String>,
    requests: VecDeque<HostRequest>,
    next_key: u32,
}

impl Default for Shelf {
    /// An editor reverts and applies, so its library records what it spawns.
    fn default() -> Self {
        let mut library = PrefabLibrary::default();
        library.set_recording(true);
        Shelf {
            library,
            kept: BTreeMap::new(),
            unread: BTreeSet::new(),
            requests: VecDeque::new(),
            next_key: 0,
        }
    }
}

impl Shelf {
    /// The names, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.library.names()
    }

    /// How many prefabs there are.
    pub fn len(&self) -> usize {
        self.library.len()
    }

    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.library.is_empty()
    }

    /// The prefab called `name`.
    pub fn get(&self, name: &str) -> Option<&Prefab> {
        self.library.get(name)
    }

    /// The file the prefab called `name` is kept in.
    pub fn file_of(&self, name: &str) -> Option<&str> {
        self.kept.get(name).map(|k| k.file.as_str())
    }

    /// A number that stands for the prefab called `name` as long as it is
    /// held.
    pub fn key_of(&self, name: &str) -> Option<u32> {
        self.kept.get(name).map(|k| k.key)
    }

    /// The name `key` stands for.
    pub fn name_of(&self, key: u32) -> Option<&str> {
        self.kept
            .iter()
            .find(|(_, k)| k.key == key)
            .map(|(name, _)| name.as_str())
    }

    /// `base` if no prefab and no file is in its way, else the first of
    /// `stem.001`, `stem.002` and so on that is free, where `stem` is `base`
    /// without a number of that form.
    pub fn free_name(&self, base: &str) -> String {
        let free = |name: &str| self.library.get(name).is_none() && !self.taken(&file_name(name));
        if free(base) {
            return base.to_string();
        }
        let stem = stem(base);
        std::iter::once(stem.to_string())
            .chain((1u32..).map(|n| format!("{stem}.{n:03}")))
            .find(|name| free(name))
            .expect("there are fewer files than numbers")
    }

    /// The library, to spawn from and to compare instances with.
    pub fn library(&self) -> &PrefabLibrary {
        &self.library
    }

    /// Takes `prefab` in under its name and asks the host to keep it. One of
    /// the same name is replaced, in the file it was in. A prefab without an
    /// asset ID is given one.
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] if the library refuses it
    /// ([`PrefabLibrary::insert`]), or if it is new and the file its name
    /// gives holds something else (see [`Self::free_name`]). Nothing changes.
    pub fn keep(&mut self, prefab: Prefab) -> Result<(), PrefabError> {
        let name = prefab.name.clone();
        if !self.kept.contains_key(&name) {
            let file = file_name(&name);
            if self.taken(&file) {
                return Err(PrefabError::Invalid(format!("{file} holds something else")));
            }
        }
        let before = self.library.clone();
        self.library.insert(prefab)?;
        self.follow(&before, Some(&name));
        Ok(())
    }

    /// Runs `change` on the library and keeps the files in step: every prefab
    /// it adds or alters is written, and the file of one it takes out is
    /// deleted.
    ///
    /// # Errors
    /// What `change` returns; the library is then as it was.
    pub fn edit<T>(
        &mut self,
        change: impl FnOnce(&mut PrefabLibrary) -> Result<T, PrefabError>,
    ) -> Result<T, PrefabError> {
        let before = self.library.clone();
        match change(&mut self.library) {
            Ok(done) => {
                self.follow(&before, None);
                Ok(done)
            }
            Err(e) => {
                self.library = before;
                Err(e)
            }
        }
    }

    /// Takes in the prefab the host's file `file` holds as `text`: `.mdix`,
    /// or JSON if it begins with `{`. Returns its name.
    ///
    /// The host is asked to write only what reading changed: a file whose
    /// prefab had no asset ID, and one that names this prefab without its ID.
    ///
    /// # Errors
    /// [`PrefabError`] if it cannot be read, another file already holds a
    /// prefab of the same name or ID, or it would contain itself through the
    /// prefabs held. The file is remembered as one to leave alone.
    pub fn load(&mut self, file: &str, text: &str) -> Result<String, PrefabError> {
        let before = self.library.clone();
        match self.take_in(file, text) {
            Ok((name, as_read)) => {
                let json = text.trim_start().starts_with('{');
                let gone: Vec<String> = self
                    .kept
                    .iter()
                    .filter(|(n, k)| k.file == file && **n != name)
                    .map(|(n, _)| n.clone())
                    .collect();
                for name in gone {
                    self.kept.remove(&name);
                }
                self.hold(name.clone(), file.to_string(), json);
                self.unread.remove(file);
                // The others that reading this one completed.
                let changed: Vec<String> = self
                    .library
                    .names()
                    .filter(|&n| n != name && before.get(n) != self.library.get(n))
                    .map(str::to_string)
                    .collect();
                for other in changed {
                    self.write(&other);
                }
                if self.library.get(&name) != Some(&as_read) {
                    self.write(&name);
                }
                Ok(name)
            }
            Err(e) => {
                self.library = before;
                self.leave_alone(file);
                Err(e)
            }
        }
    }

    /// Reads `text` into the library in place of what `file` gave before.
    /// Returns the name, and the prefab as the file has it.
    fn take_in(&mut self, file: &str, text: &str) -> Result<(String, Prefab), PrefabError> {
        let prefab = read(text)?;
        prefab.validate()?;
        let name = prefab.name.clone();
        if let Some(other) = self.kept.get(&name).filter(|other| other.file != file) {
            return Err(PrefabError::Invalid(format!(
                "`{name}` is already read from {}",
                other.file
            )));
        }
        // The file may have held a prefab of another name before.
        for (old, kept) in &self.kept {
            if kept.file == file && *old != name {
                self.library.remove(old);
            }
        }
        let as_read = prefab.clone();
        self.library.insert(prefab)?;
        Ok((name, as_read))
    }

    /// Writes and deletes the files of what differs between `before` and the
    /// library, and writes `also` whether it differs or not.
    fn follow(&mut self, before: &PrefabLibrary, also: Option<&str>) {
        let gone: Vec<String> = before
            .names()
            .filter(|n| self.library.get(n).is_none())
            .map(str::to_string)
            .collect();
        for name in gone {
            self.forget(&name);
        }
        let changed: Vec<String> = self
            .library
            .names()
            .filter(|&n| also == Some(n) || before.get(n) != self.library.get(n))
            .map(str::to_string)
            .collect();
        for name in changed {
            let file = match self.kept.get(&name) {
                Some(kept) => kept.file.clone(),
                None => self.new_file(&name),
            };
            self.hold(name.clone(), file, false);
            self.write(&name);
        }
    }

    /// Asks the host to write the prefab called `name`, in the form its file
    /// has.
    fn write(&mut self, name: &str) {
        let (Some(kept), Some(prefab)) = (self.kept.get(name), self.library.get(name)) else {
            return;
        };
        let text = if kept.json {
            prefab.to_json()
        } else {
            prefab.to_mdix()
        };
        let file = kept.file.clone();
        self.requests.push_back(HostRequest::Write { file, text });
    }

    /// Drops the file entry of `name` and asks the host to delete the file.
    fn forget(&mut self, name: &str) -> bool {
        match self.kept.remove(name) {
            Some(kept) => {
                self.requests
                    .push_back(HostRequest::Remove { file: kept.file });
                true
            }
            None => false,
        }
    }

    /// A file for a prefab that has none: the one its name gives, or, if that
    /// holds something else, one of the numbered ones.
    fn new_file(&self, name: &str) -> String {
        std::iter::once(file_name(name))
            .chain((1u32..).map(|n| file_name(&format!("{name}.{n:03}"))))
            .find(|file| !self.taken(file))
            .expect("there are fewer files than numbers")
    }

    /// Remembers that the host's file `file` is there and holds nothing the
    /// shelf can use, so that no new prefab is written over it. A host says
    /// this of a file it cannot read; [`Self::load`] does it for one that does
    /// not parse.
    pub fn leave_alone(&mut self, file: &str) {
        if !self.kept.values().any(|k| k.file == file) {
            self.unread.insert(file.to_string());
        }
    }

    /// Drops the prefab called `name` and asks the host to delete its file.
    /// Whether there was one. Prefabs built from it stay, and cannot be
    /// spawned until one with its ID is back.
    pub fn remove(&mut self, name: &str) -> bool {
        self.library.remove(name);
        self.forget(name)
    }

    /// Asks the host to put the `.mdix` text of the prefab called `name` on
    /// the clipboard. Whether there is one.
    pub fn copy(&mut self, name: &str) -> bool {
        let Some(prefab) = self.library.get(name) else {
            return false;
        };
        let text = prefab.to_mdix();
        self.requests.push_back(HostRequest::Copy { text });
        true
    }

    /// The oldest request the host has not taken.
    pub fn next_request(&mut self) -> Option<HostRequest> {
        self.requests.pop_front()
    }

    /// Whether `file` is there already, for a prefab or unread. Without regard
    /// to case: some file systems do not tell `Cube.prefab.mdix` from `cube.prefab.mdix`.
    fn taken(&self, file: &str) -> bool {
        self.kept
            .values()
            .map(|k| k.file.as_str())
            .chain(self.unread.iter().map(String::as_str))
            .any(|used| used.eq_ignore_ascii_case(file))
    }

    fn hold(&mut self, name: String, file: String, json: bool) {
        let next = &mut self.next_key;
        self.kept
            .entry(name)
            .and_modify(|kept| {
                kept.file.clone_from(&file);
                kept.json = json;
            })
            .or_insert_with(|| {
                *next = next.wrapping_add(1);
                Kept {
                    file,
                    key: *next,
                    json,
                }
            });
    }
}

fn read(text: &str) -> Result<Prefab, PrefabError> {
    if text.trim_start().starts_with('{') {
        return Prefab::from_json(text);
    }
    #[cfg(feature = "mdix")]
    {
        Prefab::from_mdix(text)
    }
    #[cfg(not(feature = "mdix"))]
    {
        Err(PrefabError::Source(
            "this build cannot read .mdix".to_string(),
        ))
    }
}

/// `name` without a `.001` of the kind [`Shelf::free_name`] puts on.
pub(crate) fn stem(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((stem, n))
            if !stem.is_empty() && n.len() >= 3 && n.bytes().all(|b| b.is_ascii_digit()) =>
        {
            stem
        }
        _ => name,
    }
}

/// The file a new prefab called `name` is kept in: the name itself where
/// every file system takes it, any other byte as `%XX`, and `.prefab.mdix`. Never a
/// path, never hidden, and different for different names.
pub fn file_name(name: &str) -> String {
    let mut out = String::new();
    for (i, b) in name.bytes().enumerate() {
        if b.is_ascii_alphanumeric() || matches!(b, b' ' | b'_' | b'-') || (b == b'.' && i > 0) {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    if out.len() > MAX_STEM {
        // `~` is never written above, so a shortened name cannot be the name
        // of another prefab. FNV-1a of the whole name tells long ones apart.
        let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        out.truncate(MAX_STEM - 17);
        out.push_str(&format!("~{hash:016x}"));
    }
    out.push_str(EXTENSION);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use mid_prefab::{AssetId, Node, PrefabRef};

    /// A prefab of one node, with an asset ID that goes with its name, so that
    /// reading it changes nothing.
    fn one(name: &str, id: &str) -> Prefab {
        let mut prefab = Prefab::new(
            name,
            vec![Node {
                id: id.into(),
                ..Node::default()
            }],
        );
        let hash = name.bytes().fold(0x9E37_79B9_7F4A_7C15_u128, |h, b| {
            (h ^ u128::from(b)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013B)
        });
        prefab.id = AssetId::from_u128(hash | 1);
        prefab
    }

    /// [`one`] with the prefab `other` nested in it, named but without its ID.
    fn nesting(name: &str, other: &str) -> Prefab {
        let mut prefab = one(name, "root");
        prefab.nodes.push(Node {
            id: "inner".into(),
            parent: Some("root".into()),
            prefab: Some(PrefabRef::named(other)),
            ..Node::default()
        });
        prefab
    }

    fn reference<'a>(shelf: &'a Shelf, name: &str) -> &'a PrefabRef {
        shelf.get(name).unwrap().nodes[1].prefab.as_ref().unwrap()
    }

    fn written(requests: &[HostRequest]) -> Vec<&str> {
        requests
            .iter()
            .map(|r| match r {
                HostRequest::Write { file, .. } => file.as_str(),
                other => panic!("not a write: {other:?}"),
            })
            .collect()
    }

    fn drain(shelf: &mut Shelf) -> Vec<HostRequest> {
        std::iter::from_fn(|| shelf.next_request()).collect()
    }

    #[test]
    fn the_shelf_records_what_is_spawned_from_it() {
        assert!(Shelf::default().library().is_recording());
    }

    #[test]
    fn a_file_name_is_plain_and_tells_names_apart() {
        assert_eq!(file_name("Cube"), "Cube.prefab.mdix");
        assert_eq!(file_name("Cube.001"), "Cube.001.prefab.mdix");
        assert_eq!(file_name("big red_box-2"), "big red_box-2.prefab.mdix");
        assert_eq!(file_name("../x"), "%2E.%2Fx.prefab.mdix");
        assert_eq!(file_name(".hidden"), "%2Ehidden.prefab.mdix");
        assert_eq!(file_name("a:b%c~d"), "a%3Ab%25c%7Ed.prefab.mdix");
        assert_eq!(file_name("é"), "%C3%A9.prefab.mdix");
        let long = "a".repeat(400);
        let other = format!("{long}b");
        assert_eq!(file_name(&long).len(), MAX_STEM + EXTENSION.len());
        assert_ne!(file_name(&long), file_name(&other));
        for name in ["", "/", "\\", "\0", "..", "a/b/c", "x.mdix"] {
            let file = file_name(name);
            assert!(!file.contains(['/', '\\', '\0']), "{file:?}");
            assert!(!file.starts_with('.') || name.is_empty(), "{file:?}");
        }
    }

    #[test]
    fn a_kept_prefab_is_written_and_replaced_in_the_same_file() {
        let mut shelf = Shelf::default();
        shelf.keep(one("Cube", "a")).unwrap();
        let key = shelf.key_of("Cube").unwrap();
        shelf.keep(one("Cube", "b")).unwrap();
        assert_eq!(shelf.len(), 1);
        assert_eq!(shelf.key_of("Cube"), Some(key));
        assert_eq!(shelf.name_of(key), Some("Cube"));
        assert_eq!(
            drain(&mut shelf),
            [
                HostRequest::Write {
                    file: "Cube.prefab.mdix".into(),
                    text: one("Cube", "a").to_mdix()
                },
                HostRequest::Write {
                    file: "Cube.prefab.mdix".into(),
                    text: one("Cube", "b").to_mdix()
                },
            ]
        );
    }

    #[test]
    fn a_broken_prefab_changes_nothing() {
        let mut shelf = Shelf::default();
        assert!(shelf.keep(one("", "a")).is_err());
        assert!(shelf.is_empty());
        assert_eq!(drain(&mut shelf), []);
    }

    #[test]
    fn a_free_name_steps_past_prefabs_and_files() {
        let mut shelf = Shelf::default();
        assert_eq!(shelf.free_name("Cube"), "Cube");
        assert_eq!(shelf.free_name("Cube.001"), "Cube.001");
        shelf.keep(one("Cube", "a")).unwrap();
        assert_eq!(shelf.free_name("Cube"), "Cube.001");
        // Another case is the same file to some file systems.
        assert_eq!(shelf.free_name("cube"), "cube.001");
        shelf.keep(one("Cube.001", "a")).unwrap();
        assert_eq!(shelf.free_name("Cube.001"), "Cube.002");
        // A file that could not be read keeps its name taken.
        assert!(shelf.load("Lamp.prefab.mdix", "{ nonsense").is_err());
        assert_eq!(shelf.free_name("Lamp"), "Lamp.001");
    }

    #[test]
    fn a_json_file_loads_and_asks_nothing_of_the_host() {
        let mut shelf = Shelf::default();
        let text = one("Cube", "a").to_json();
        assert_eq!(shelf.load("x.mdix", &text), Ok("Cube".to_string()));
        assert_eq!(shelf.file_of("Cube"), Some("x.mdix"));
        assert_eq!(drain(&mut shelf), []);
        // Replacing it keeps the host's file.
        shelf.keep(one("Cube", "b")).unwrap();
        assert!(
            matches!(drain(&mut shelf)[..], [HostRequest::Write { ref file, .. }] if file == "x.mdix")
        );
    }

    #[test]
    fn a_file_the_host_cannot_read_keeps_its_name_taken() {
        let mut shelf = Shelf::default();
        shelf.leave_alone("Cube.prefab.mdix");
        assert_eq!(shelf.free_name("Cube"), "Cube.001");
        assert!(shelf.keep(one("Cube", "a")).is_err());
        // Said of a file a prefab is in, it changes nothing.
        shelf.keep(one("Ball", "a")).unwrap();
        shelf.leave_alone("Ball.prefab.mdix");
        shelf.remove("Ball");
        assert_eq!(shelf.free_name("Ball"), "Ball");
    }

    #[test]
    fn a_second_file_of_the_same_name_is_refused_and_left_alone() {
        let mut shelf = Shelf::default();
        shelf
            .load("a.prefab.mdix", &one("Cube", "a").to_json())
            .unwrap();
        assert!(shelf
            .load("b.prefab.mdix", &one("Cube", "b").to_json())
            .is_err());
        assert_eq!(shelf.get("Cube"), Some(&one("Cube", "a")));
        assert_eq!(shelf.free_name("b"), "b.001");
        // The same file again, with another name in it, replaces what it gave.
        shelf
            .load("a.prefab.mdix", &one("Ball", "a").to_json())
            .unwrap();
        assert_eq!(shelf.names().collect::<Vec<_>>(), ["Ball"]);
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn what_is_written_loads_again() {
        let mut shelf = Shelf::default();
        shelf.keep(one("Cube", "a")).unwrap();
        let Some(HostRequest::Write { file, text }) = shelf.next_request() else {
            panic!("a write was asked for");
        };
        let mut again = Shelf::default();
        assert_eq!(again.load(&file, &text), Ok("Cube".to_string()));
        assert_eq!(again.get("Cube"), shelf.get("Cube"));
    }

    #[test]
    fn a_file_that_holds_something_else_is_never_written_over() {
        let mut shelf = Shelf::default();
        shelf
            .load("Cube.prefab.mdix", &one("Ball", "a").to_json())
            .unwrap();
        assert!(shelf.load("Lamp.prefab.mdix", "{ nonsense").is_err());
        for name in ["Cube", "cube", "Lamp"] {
            assert!(shelf.keep(one(name, "a")).is_err(), "{name}");
        }
        assert_eq!(drain(&mut shelf), []);
        assert_eq!(shelf.names().collect::<Vec<_>>(), ["Ball"]);
        // The free name is accepted.
        let name = shelf.free_name("Lamp");
        shelf.keep(one(&name, "a")).unwrap();
    }

    #[test]
    fn a_file_without_an_id_is_given_one_and_written_back_in_its_form() {
        let mut bare = one("Cube", "a");
        bare.id = None;
        let mut shelf = Shelf::default();
        shelf.load("x.mdix", &bare.to_json()).unwrap();
        let id = shelf.get("Cube").unwrap().id.expect("given one");
        let text = shelf.get("Cube").unwrap().to_json();
        assert_eq!(
            drain(&mut shelf),
            [HostRequest::Write {
                file: "x.mdix".into(),
                text: text.clone()
            }]
        );
        // Reading what was written asks for nothing, and keeps the ID.
        shelf.load("x.mdix", &text).unwrap();
        assert_eq!(drain(&mut shelf), []);
        assert_eq!(shelf.get("Cube").unwrap().id, Some(id));
        // Making it again over the same name keeps the ID too.
        shelf.keep(bare).unwrap();
        assert_eq!(shelf.get("Cube").unwrap().id, Some(id));
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn an_mdix_file_without_an_id_is_written_back_as_mdix() {
        let mut bare = one("Cube", "a");
        bare.id = None;
        let mut shelf = Shelf::default();
        shelf.load("x.mdix", &bare.to_mdix()).unwrap();
        let text = shelf.get("Cube").unwrap().to_mdix();
        assert_eq!(
            drain(&mut shelf),
            [HostRequest::Write {
                file: "x.mdix".into(),
                text
            }]
        );
    }

    #[test]
    fn a_reference_by_name_is_completed_and_both_files_are_written() {
        let mut shelf = Shelf::default();
        // The user comes first: nothing to complete yet.
        shelf
            .load("tank.mdix", &nesting("tank", "gun").to_json())
            .unwrap();
        assert_eq!(drain(&mut shelf), []);
        assert_eq!(reference(&shelf, "tank").id, None);
        shelf.load("gun.mdix", &one("gun", "x").to_json()).unwrap();
        assert_eq!(written(&drain(&mut shelf)), ["tank.mdix"]);
        assert_eq!(reference(&shelf, "tank").id, shelf.get("gun").unwrap().id);
        // The user comes second: its own file is completed.
        shelf
            .load("lamp.mdix", &nesting("lamp", "gun").to_json())
            .unwrap();
        assert_eq!(written(&drain(&mut shelf)), ["lamp.mdix"]);
        assert_eq!(shelf.library().dependants("gun"), ["lamp", "tank"]);

        // Gone, it is still named; back with its ID, all is well again.
        let gun = shelf.get("gun").unwrap().clone();
        assert!(shelf.remove("gun"));
        assert_eq!(
            drain(&mut shelf),
            [HostRequest::Remove {
                file: "gun.mdix".into()
            }]
        );
        shelf.keep(gun).unwrap();
        assert_eq!(written(&drain(&mut shelf)), ["gun.prefab.mdix"]);
    }

    #[test]
    fn a_file_with_a_taken_id_or_a_cycle_is_left_alone() {
        let mut shelf = Shelf::default();
        shelf
            .load("tank.mdix", &nesting("tank", "gun").to_json())
            .unwrap();
        let back = nesting("gun", "tank").to_json();
        let error = shelf.load("gun.prefab.mdix", &back).unwrap_err();
        assert!(error.to_string().contains("contain itself"), "{error}");
        let mut copy = one("other", "a");
        copy.id = shelf.get("tank").unwrap().id;
        let error = shelf
            .load("other.prefab.mdix", &copy.to_json())
            .unwrap_err();
        assert!(error.to_string().contains("carries the ID"), "{error}");
        assert_eq!(shelf.names().collect::<Vec<_>>(), ["tank"]);
        assert_eq!(drain(&mut shelf), []);
        assert_eq!(shelf.free_name("gun"), "gun.001");
        assert_eq!(shelf.free_name("other"), "other.001");

        // A file that changes to something refused keeps what it gave before.
        assert!(shelf.load("tank.mdix", "{ nonsense").is_err());
        assert_eq!(shelf.names().collect::<Vec<_>>(), ["tank"]);
        let lamp = nesting("lamp", "lamp").to_json();
        assert!(shelf.load("tank.mdix", &lamp).is_err());
        assert_eq!(shelf.names().collect::<Vec<_>>(), ["tank"]);

        // Refused after what the file gave before had been taken out to make
        // room for it: that comes back.
        shelf
            .load("ball.mdix", &one("ball", "a").to_json())
            .unwrap();
        let mut renamed = one("bat", "a");
        renamed.id = shelf.get("ball").unwrap().id;
        assert!(shelf.load("tank.mdix", &renamed.to_json()).is_err());
        assert_eq!(shelf.names().collect::<Vec<_>>(), ["ball", "tank"]);
        assert_eq!(drain(&mut shelf), []);
    }

    #[test]
    fn an_edit_writes_what_it_changes_and_a_failed_one_nothing() {
        let mut shelf = Shelf::default();
        shelf.keep(one("Cube", "a")).unwrap();
        shelf.keep(one("Ball", "a")).unwrap();
        drain(&mut shelf);

        let refused = shelf.edit(|library| {
            library.insert(one("Cube", "b"))?;
            library.insert(one("", "x"))
        });
        assert!(refused.is_err());
        assert_eq!(shelf.get("Cube"), Some(&one("Cube", "a")));
        assert_eq!(drain(&mut shelf), []);

        shelf
            .edit(|library| {
                library.insert(one("Cube", "b"))?;
                library.insert(one("Lamp", "a"))?;
                library.remove("Ball");
                Ok(())
            })
            .unwrap();
        let requests = drain(&mut shelf);
        assert_eq!(
            requests[0],
            HostRequest::Remove {
                file: "Ball.prefab.mdix".into()
            }
        );
        assert_eq!(
            written(&requests[1..]),
            ["Cube.prefab.mdix", "Lamp.prefab.mdix"]
        );
        assert_eq!(shelf.names().collect::<Vec<_>>(), ["Cube", "Lamp"]);
        assert_eq!(shelf.name_of(shelf.key_of("Lamp").unwrap()), Some("Lamp"));

        // A new prefab whose file holds something else gets another file.
        shelf.leave_alone("Door.prefab.mdix");
        shelf
            .edit(|library| library.insert(one("Door", "a")))
            .unwrap();
        assert_eq!(written(&drain(&mut shelf)), ["Door.001.prefab.mdix"]);
    }

    /// Files as a host would hold them, driven only by the shelf's requests,
    /// stay a faithful copy of the shelf, and files the shelf could not read
    /// keep their bytes.
    #[test]
    fn a_hosts_files_follow_the_shelf_and_unread_ones_are_untouched() {
        const NAMES: [&str; 8] = [
            "Cube", "cube", "Cube.001", "Lamp", "a/b", ".dot", "Ball", "x y",
        ];
        for seed in 1..=400_u64 {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut next = move |n: usize| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % n as u64) as usize
            };

            // What the host holds at start: good files, some under names that
            // are not their prefab's, broken ones and a second of a name.
            let mut disk: BTreeMap<String, String> = BTreeMap::new();
            for _ in 0..next(5) {
                let file = file_name(NAMES[next(NAMES.len())]);
                let (name, other) = (NAMES[next(NAMES.len())], NAMES[next(NAMES.len())]);
                let mut prefab = match next(3) {
                    0 => nesting(name, other),
                    _ => one(name, "old"),
                };
                if next(3) == 0 {
                    prefab.id = None;
                }
                let text = match next(4) {
                    0 => "{ broken".to_string(),
                    _ => prefab.to_json(),
                };
                disk.insert(file, text);
            }
            let mut shelf = Shelf::default();
            let mut untouched: BTreeMap<String, String> = BTreeMap::new();
            for (file, text) in &disk {
                if shelf.load(file, text).is_err() {
                    untouched.insert(file.clone(), text.clone());
                }
            }
            // Reading only writes over files it read.
            for request in drain(&mut shelf) {
                let HostRequest::Write { file, text } = request else {
                    panic!("seed {seed}: {request:?}");
                };
                assert!(!untouched.contains_key(&file), "seed {seed}: {file}");
                assert!(disk.insert(file, text).is_some(), "seed {seed}");
            }

            for step in 0..40 {
                let name = NAMES[next(NAMES.len())];
                match next(5) {
                    0 => {
                        let free = shelf.free_name(name);
                        shelf.keep(one(&free, &format!("n{step}"))).unwrap();
                    }
                    1 => {
                        // Without asking for a free name: it may be refused.
                        let _ = shelf.keep(one(name, &format!("k{step}")));
                    }
                    2 => {
                        shelf.remove(name);
                    }
                    3 => {
                        // May be refused: a cycle, or a taken file.
                        let other = NAMES[next(NAMES.len())];
                        let _ = shelf.keep(nesting(name, other));
                    }
                    _ => {
                        shelf.copy(name);
                    }
                }
                for request in drain(&mut shelf) {
                    match request {
                        HostRequest::Write { file, text } => {
                            assert!(!file.contains('/') && !file.starts_with('.'), "{file}");
                            // A new file differs from every other one in more
                            // than case.
                            let new_clash = !disk.contains_key(&file)
                                && disk.keys().any(|f| f.eq_ignore_ascii_case(&file));
                            assert!(!new_clash, "seed {seed}: {file}");
                            disk.insert(file, text);
                        }
                        HostRequest::Remove { file } => {
                            assert!(disk.remove(&file).is_some(), "{seed}: {file}");
                        }
                        HostRequest::Copy { .. } => {}
                        HostRequest::Save { path, .. } => panic!("the shelf saved {path}"),
                    }
                }

                for (file, text) in &untouched {
                    assert_eq!(disk.get(file), Some(text), "seed {seed}");
                }
                let mut files = BTreeSet::new();
                for name in shelf.names() {
                    let file = shelf.file_of(name).expect("every prefab has a file");
                    assert!(files.insert(file.to_string()), "seed {seed}");
                    let prefab = shelf.get(name).expect("named");
                    let text = &disk[file];
                    assert!(
                        *text == prefab.to_mdix() || read(text).as_ref() == Ok(prefab),
                        "seed {seed}: {file} does not hold {name}"
                    );
                }
                // Nothing on the host that the shelf does not know of.
                for file in disk.keys() {
                    assert!(
                        files.contains(file) || untouched.contains_key(file),
                        "seed {seed}: {file} is left over"
                    );
                }
            }

            // A new start from those files finds the same prefabs.
            #[cfg(feature = "mdix")]
            {
                let mut again = Shelf::default();
                for (file, text) in &disk {
                    if !untouched.contains_key(file) {
                        again.load(file, text).unwrap();
                    }
                }
                assert_eq!(
                    again.names().collect::<Vec<_>>(),
                    shelf.names().collect::<Vec<_>>()
                );
                for name in shelf.names() {
                    assert_eq!(again.get(name), shelf.get(name), "seed {seed}");
                }
            }
        }
    }

    #[test]
    fn removing_and_copying_ask_the_host() {
        let mut shelf = Shelf::default();
        assert!(!shelf.remove("Cube"));
        assert!(!shelf.copy("Cube"));
        shelf.keep(one("Cube", "a")).unwrap();
        drain(&mut shelf);
        assert!(shelf.copy("Cube"));
        assert!(shelf.remove("Cube"));
        assert!(shelf.is_empty());
        assert_eq!(shelf.key_of("Cube"), None);
        assert_eq!(
            drain(&mut shelf),
            [
                HostRequest::Copy {
                    text: one("Cube", "a").to_mdix()
                },
                HostRequest::Remove {
                    file: "Cube.prefab.mdix".into()
                },
            ]
        );
    }
}
