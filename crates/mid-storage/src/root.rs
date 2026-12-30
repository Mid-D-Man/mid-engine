// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "root.rs"
// ============================================================================
//! [`ProjectRoot`], the folder of a project.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::atomic::write_atomic;
use crate::error::StorageError;
use crate::path::ProjectPath;
use crate::project::Project;

/// The file that makes a folder a project.
pub const PROJECT_FILE: &str = "project.mdix";

/// The folder of what can be rebuilt. It is not committed.
pub const CACHE_DIR: &str = ".mid";

/// A folder that holds a [`PROJECT_FILE`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectRoot {
    dir: PathBuf,
}

impl ProjectRoot {
    /// Makes `dir` a project: writes [`PROJECT_FILE`] and lists [`CACHE_DIR`] in `.gitignore`,
    /// keeping what that file already says.
    ///
    /// # Errors
    /// [`StorageError::Exists`] if it is one already, as [`Project::validate`], or
    /// [`StorageError::Io`].
    pub fn create(dir: impl Into<PathBuf>, project: &Project) -> Result<Self, StorageError> {
        let root = Self { dir: dir.into() };
        let file = root.dir.join(PROJECT_FILE);
        if file.exists() {
            return Err(StorageError::Exists(root.dir));
        }
        let text = project.to_mdix()?;
        root.ignore_cache()?;
        // Last, so that a failure leaves no half-made project.
        write_atomic(&file, text.as_bytes()).map_err(|e| StorageError::io(file, e))?;
        Ok(root)
    }

    /// The project in `dir`.
    ///
    /// # Errors
    /// [`StorageError::Io`] if there is no [`PROJECT_FILE`] in it.
    pub fn open(dir: impl Into<PathBuf>) -> Result<Self, StorageError> {
        let root = Self { dir: dir.into() };
        let file = root.dir.join(PROJECT_FILE);
        match fs::metadata(&file) {
            Ok(meta) if meta.is_file() => Ok(root),
            Ok(_) => Err(StorageError::invalid(format!(
                "{} is not a file",
                file.display()
            ))),
            Err(e) => Err(StorageError::io(file, e)),
        }
    }

    /// The project that holds `start`: the first folder from `start` upwards with a
    /// [`PROJECT_FILE`]. `None` if there is none or `start` does not exist.
    #[must_use]
    pub fn find(start: &Path) -> Option<Self> {
        let start = start.canonicalize().ok()?;
        start
            .ancestors()
            .find(|dir| dir.join(PROJECT_FILE).is_file())
            .map(|dir| Self { dir: dir.into() })
    }

    /// The project folder.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Where `path` is on disk.
    #[must_use]
    pub fn file(&self, path: &ProjectPath) -> PathBuf {
        path.under(&self.dir)
    }

    /// Where [`CACHE_DIR`] is on disk. It may not exist.
    #[must_use]
    pub fn cache_dir(&self) -> PathBuf {
        self.dir.join(CACHE_DIR)
    }

    /// Reads [`PROJECT_FILE`].
    ///
    /// # Errors
    /// [`StorageError::Io`], and as [`Project::from_mdix`].
    #[cfg(feature = "dixscript")]
    pub fn load(&self) -> Result<Project, StorageError> {
        let file = self.dir.join(PROJECT_FILE);
        let text = fs::read_to_string(&file).map_err(|e| StorageError::io(file, e))?;
        Project::from_mdix(&text)
    }

    /// Writes [`PROJECT_FILE`]. Comments a person put in it are not kept.
    ///
    /// # Errors
    /// As [`Project::validate`], or [`StorageError::Io`].
    pub fn save(&self, project: &Project) -> Result<(), StorageError> {
        let text = project.to_mdix()?;
        let file = self.dir.join(PROJECT_FILE);
        write_atomic(&file, text.as_bytes()).map_err(|e| StorageError::io(file, e))
    }

    fn ignore_cache(&self) -> Result<(), StorageError> {
        let file = self.dir.join(".gitignore");
        let mut text = match fs::read_to_string(&file) {
            Ok(text) => text,
            Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(StorageError::io(file, e)),
        };
        let listed = text
            .lines()
            .any(|line| matches!(line.trim(), ".mid" | ".mid/" | "/.mid" | "/.mid/"));
        if listed {
            return Ok(());
        }
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(CACHE_DIR);
        text.push_str("/\n");
        write_atomic(&file, text.as_bytes()).map_err(|e| StorageError::io(file, e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{names, TempDir};

    fn project() -> Project {
        Project::new("game").unwrap()
    }

    #[test]
    fn create_writes_the_project_and_ignores_the_cache() {
        let temp = TempDir::new();
        let dir = temp.path().join("game");
        let root = ProjectRoot::create(&dir, &project()).unwrap();
        assert_eq!(names(&dir), [".gitignore", PROJECT_FILE]);
        assert_eq!(
            fs::read_to_string(dir.join(".gitignore")).unwrap(),
            ".mid/\n"
        );
        assert_eq!(root.cache_dir(), dir.join(".mid"));
        assert!(ProjectRoot::open(&dir).is_ok());
    }

    #[test]
    fn create_keeps_a_gitignore_and_adds_the_line_once() {
        for (before, after) in [
            ("target", "target\n.mid/\n"),
            ("target\n", "target\n.mid/\n"),
            ("/.mid\n", "/.mid\n"),
        ] {
            let temp = TempDir::new();
            fs::write(temp.path().join(".gitignore"), before).unwrap();
            ProjectRoot::create(temp.path(), &project()).unwrap();
            let got = fs::read_to_string(temp.path().join(".gitignore")).unwrap();
            assert_eq!(got, after);
        }
    }

    #[test]
    fn create_does_not_overwrite_a_project() {
        let temp = TempDir::new();
        ProjectRoot::create(temp.path(), &project()).unwrap();
        let before = fs::read(temp.path().join(PROJECT_FILE)).unwrap();
        let other = Project::new("other").unwrap();
        assert!(matches!(
            ProjectRoot::create(temp.path(), &other),
            Err(StorageError::Exists(_))
        ));
        assert_eq!(fs::read(temp.path().join(PROJECT_FILE)).unwrap(), before);
    }

    #[test]
    fn a_folder_without_a_project_file_does_not_open() {
        let temp = TempDir::new();
        assert!(matches!(
            ProjectRoot::open(temp.path()),
            Err(StorageError::Io { .. })
        ));
    }

    #[test]
    fn find_looks_upwards() {
        let temp = TempDir::new();
        ProjectRoot::create(temp.path(), &project()).unwrap();
        let deep = temp.path().join("assets").join("a");
        fs::create_dir_all(&deep).unwrap();
        let found = ProjectRoot::find(&deep).unwrap();
        assert_eq!(found.dir(), temp.path().canonicalize().unwrap());
        assert!(ProjectRoot::find(&temp.path().join("missing")).is_none());
    }

    #[cfg(feature = "dixscript")]
    #[test]
    fn save_then_load() {
        let temp = TempDir::new();
        let root = ProjectRoot::create(temp.path(), &project()).unwrap();
        let mut changed = root.load().unwrap();
        assert_eq!(changed, project());
        changed.start_scene = Some(ProjectPath::new("scenes/a.scene.mdix").unwrap());
        root.save(&changed).unwrap();
        assert_eq!(root.load().unwrap(), changed);
    }
}
