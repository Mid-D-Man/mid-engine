// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "prefabs.rs"
// ============================================================================
//! The editor's [`Shelf`] of prefabs, and what it asks of its host about them.
//!
//! The editor core does no I/O. It keeps the prefabs in memory and queues
//! [`HostRequest`]s: a host writes and deletes the files, puts copied text on
//! the clipboard, and at start hands every file it holds to [`Shelf::load`].
//! The shelf is not part of the world, so resetting the scene keeps it.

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
}

/// The prefabs the editor holds, and the file each is kept in.
#[derive(Debug, Default)]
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

    /// Takes `prefab` in under its name and asks the host to keep it. One of
    /// the same name is replaced, in the file it was in.
    ///
    /// # Errors
    /// [`PrefabError::Invalid`] if it is not well formed, or if it is new and
    /// the file its name gives holds something else (see [`Self::free_name`]).
    /// Nothing changes.
    pub fn keep(&mut self, prefab: Prefab) -> Result<(), PrefabError> {
        let name = prefab.name.clone();
        let file = match self.kept.get(&name) {
            Some(kept) => kept.file.clone(),
            None => {
                let file = file_name(&name);
                if self.taken(&file) {
                    return Err(PrefabError::Invalid(format!("{file} holds something else")));
                }
                file
            }
        };
        let text = prefab.to_mdix();
        self.library.insert(prefab)?;
        self.hold(name, file.clone());
        self.requests.push_back(HostRequest::Write { file, text });
        Ok(())
    }

    /// Takes in the prefab the host's file `file` holds as `text`: `.mdix`,
    /// or JSON if it begins with `{`. Returns its name. Nothing is asked of
    /// the host.
    ///
    /// # Errors
    /// [`PrefabError`] if it cannot be read, or another file already holds a
    /// prefab of the same name. The file is remembered as one to leave alone.
    pub fn load(&mut self, file: &str, text: &str) -> Result<String, PrefabError> {
        let read = read(text).and_then(|prefab| {
            prefab.validate()?;
            match self.kept.get(&prefab.name) {
                Some(other) if other.file != file => Err(PrefabError::Invalid(format!(
                    "`{}` is already read from {}",
                    prefab.name, other.file
                ))),
                _ => Ok(prefab),
            }
        });
        let prefab = match read {
            Ok(prefab) => prefab,
            Err(e) => {
                self.leave_alone(file);
                return Err(e);
            }
        };
        let name = prefab.name.clone();
        // The file may have held a prefab of another name before.
        let old: Vec<String> = self
            .kept
            .iter()
            .filter(|(n, k)| k.file == file && **n != name)
            .map(|(n, _)| n.clone())
            .collect();
        for gone in old {
            self.kept.remove(&gone);
            self.library.remove(&gone);
        }
        self.library.insert(prefab)?;
        self.hold(name.clone(), file.to_string());
        self.unread.remove(file);
        Ok(name)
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
    /// Whether there was one.
    pub fn remove(&mut self, name: &str) -> bool {
        self.library.remove(name);
        match self.kept.remove(name) {
            Some(kept) => {
                self.requests
                    .push_back(HostRequest::Remove { file: kept.file });
                true
            }
            None => false,
        }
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

    fn hold(&mut self, name: String, file: String) {
        let next = &mut self.next_key;
        self.kept
            .entry(name)
            .and_modify(|kept| kept.file.clone_from(&file))
            .or_insert_with(|| {
                *next = next.wrapping_add(1);
                Kept { file, key: *next }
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
    use mid_prefab::Node;

    fn one(name: &str, id: &str) -> Prefab {
        Prefab {
            name: name.into(),
            nodes: vec![Node {
                id: id.into(),
                ..Node::default()
            }],
        }
    }

    fn drain(shelf: &mut Shelf) -> Vec<HostRequest> {
        std::iter::from_fn(|| shelf.next_request()).collect()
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
                let text = match next(3) {
                    0 => "{ broken".to_string(),
                    _ => one(NAMES[next(NAMES.len())], "old").to_json(),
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
            assert_eq!(drain(&mut shelf), []);

            for step in 0..40 {
                let name = NAMES[next(NAMES.len())];
                match next(4) {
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
