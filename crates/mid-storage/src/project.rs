// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-storage.md, section "project.rs"
// ============================================================================
//! [`Project`], the contents of `project.mdix`.

use std::fmt::Write as _;

use crate::error::StorageError;
use crate::mdix::{quote, HEADER};
use crate::path::ProjectPath;

/// The version of the saved form, written as `format_version`. Raise it when a file of the new form
/// would be read wrongly by the old code.
pub const FORMAT_VERSION: i64 = 1;

/// What the name of a scene file ends with.
pub const SCENE_SUFFIX: &str = ".scene.mdix";

/// The settings of a project.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Project {
    /// Shown to people. Not a file name.
    pub name: String,
    /// The scene a run of the project opens.
    pub start_scene: Option<ProjectPath>,
}

impl Project {
    /// A project with no start scene.
    ///
    /// # Errors
    /// As [`Project::validate`].
    pub fn new(name: impl Into<String>) -> Result<Self, StorageError> {
        let project = Self {
            name: name.into(),
            start_scene: None,
        };
        project.validate()?;
        Ok(project)
    }

    /// # Errors
    /// [`StorageError::Invalid`] if the name is blank or has a control character, or the start
    /// scene is not a [`SCENE_SUFFIX`] file.
    pub fn validate(&self) -> Result<(), StorageError> {
        if self.name.trim().is_empty() {
            return Err(StorageError::invalid("the project has no name"));
        }
        if self.name.chars().any(char::is_control) {
            return Err(StorageError::invalid(
                "the project name has a control character",
            ));
        }
        if let Some(scene) = &self.start_scene {
            if !scene.as_str().ends_with(SCENE_SUFFIX) {
                return Err(StorageError::invalid(format!(
                    "the start scene `{scene}` does not end in {SCENE_SUFFIX}"
                )));
            }
        }
        Ok(())
    }

    /// The text of `project.mdix`.
    ///
    /// # Errors
    /// As [`Project::validate`], so that a file that would not load is never written.
    pub fn to_mdix(&self) -> Result<String, StorageError> {
        self.validate()?;
        let mut out = String::from(HEADER);
        let _ = write!(
            out,
            "@DATA(\n  format_version = {FORMAT_VERSION}\n  name = "
        );
        quote(&mut out, &self.name);
        out.push('\n');
        if let Some(scene) = &self.start_scene {
            out.push_str("  start_scene = ");
            quote(&mut out, scene.as_str());
            out.push('\n');
        }
        out.push_str(")\n");
        Ok(out)
    }

    /// Reads the text of `project.mdix`.
    ///
    /// # Errors
    /// As `mdix::read`; [`StorageError::Newer`] for a later `format_version`;
    /// [`StorageError::Invalid`] for a missing, unknown or wrong key.
    #[cfg(feature = "dixscript")]
    pub fn from_mdix(source: &str) -> Result<Self, StorageError> {
        use crate::mdix::{read, DixValue};

        fn text(key: &str, value: &DixValue) -> Result<String, StorageError> {
            match value {
                // DixScript types a string by what it looks like.
                DixValue::String(s)
                | DixValue::Date(s)
                | DixValue::Timestamp(s)
                | DixValue::HexColor(s)
                | DixValue::Blob(s)
                | DixValue::Regex(s) => Ok(s.clone()),
                _ => Err(StorageError::invalid(format!("`{key}` is not a string"))),
            }
        }

        let data = read(source)?;
        // DixScript answers most syntax errors in `@DATA` with no data and no error.
        if data.is_empty() {
            return Err(StorageError::invalid(
                "nothing could be read from @DATA: look for a syntax error",
            ));
        }
        // Looked at first: a newer file may have keys this code does not know.
        let version = match data.get("format_version") {
            Some(DixValue::Int(v)) => i64::from(*v),
            Some(DixValue::Long(v)) => *v,
            Some(_) => return Err(StorageError::invalid("`format_version` is not a number")),
            None => return Err(StorageError::invalid("there is no `format_version`")),
        };
        if version > FORMAT_VERSION {
            return Err(StorageError::Newer(version));
        }
        if version != FORMAT_VERSION {
            return Err(StorageError::invalid(format!(
                "there is no format_version {version}"
            )));
        }

        let mut name = None;
        let mut start_scene = None;
        for (key, value) in &data {
            match key.as_str() {
                "format_version" => {}
                "name" => name = Some(text(key, value)?),
                "start_scene" => start_scene = Some(ProjectPath::new(text(key, value)?)?),
                _ => return Err(StorageError::invalid(format!("unknown key `{key}`"))),
            }
        }
        let project = Self {
            name: name.ok_or_else(|| StorageError::invalid("there is no `name`"))?,
            start_scene,
        };
        project.validate()?;
        Ok(project)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn main_scene() -> Option<ProjectPath> {
        Some(ProjectPath::new("scenes/main.scene.mdix").unwrap())
    }

    #[test]
    fn the_text_is_fixed() {
        let project = Project {
            name: "My \"Game\"".into(),
            start_scene: main_scene(),
        };
        assert_eq!(
            project.to_mdix().unwrap(),
            "// Brought to u by MidManStudio\n@CONFIG(\n  version -> \"1.0.0\"\n  features -> \"data\"\n)\n\n\
             @DATA(\n  format_version = 1\n  name = \"My \\\"Game\\\"\"\n  start_scene = \"scenes/main.scene.mdix\"\n)\n"
        );
    }

    #[test]
    fn a_project_that_would_not_load_is_not_written() {
        for name in ["", "   ", "a\nb", "a\0"] {
            assert!(Project::new(name).is_err(), "{name:?}");
        }
        let mut project = Project::new("a").unwrap();
        project.start_scene = Some(ProjectPath::new("scenes/main.prefab.mdix").unwrap());
        assert!(project.to_mdix().is_err());
    }

    #[cfg(feature = "dixscript")]
    fn file(data: &str) -> String {
        format!("{HEADER}@DATA(\n{data}\n)\n")
    }

    #[cfg(feature = "dixscript")]
    #[test]
    fn projects_round_trip_through_dixscript() {
        let names = [
            "a",
            "My Game",
            "q\"uote \\ back\\slash\\",
            "2025-12-31",
            "#FF00FF",
            "true",
            "null",
            "42",
            "{a} $ 'x' :: // /* @DATA( @IMPORTS(",
            "é 𝕏",
        ];
        for name in names {
            for start_scene in [None, main_scene()] {
                let project = Project {
                    name: name.into(),
                    start_scene,
                };
                let text = project.to_mdix().unwrap();
                let back = Project::from_mdix(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
                assert_eq!(back, project, "{text}");
            }
        }
    }

    #[cfg(feature = "dixscript")]
    #[test]
    fn wrong_files_are_errors() {
        for data in [
            "  name = \"a\"",
            "  format_version = 1",
            "  format_version = \"1\"\n  name = \"a\"",
            "  format_version = 0\n  name = \"a\"",
            "  format_version = 1\n  name = 3",
            "  format_version = 1\n  name = \"\"",
            "  format_version = 1\n  name = \"a\"\n  extra = 1",
            "  format_version = 1\n  name = \"a\"\n  start_scene = \"../x.scene.mdix\"",
            "  format_version = 1\n  name = \"a\"\n  start_scene = \"x.mdix\"",
        ] {
            let text = file(data);
            assert!(Project::from_mdix(&text).is_err(), "{text}");
        }
        assert!(Project::from_mdix("").is_err());
        assert!(Project::from_mdix("not dixscript {{{").is_err());
    }

    #[cfg(feature = "dixscript")]
    #[test]
    fn a_syntax_slip_is_reported_as_one() {
        for data in [
            "  format_version = 1\n  name = x y z",
            "  format_version = 1\n  name = \"a\nb\"",
            "  format_version = 1\n  name = \"a\"\n  start_scene = ",
        ] {
            let error = Project::from_mdix(&file(data)).unwrap_err().to_string();
            assert!(error.contains("syntax error"), "{data:?}: {error}");
        }
    }

    #[cfg(feature = "dixscript")]
    #[test]
    fn a_newer_file_is_named_as_such_even_with_unknown_keys() {
        let text = file("  format_version = 2\n  name = \"a\"\n  extra = 1");
        assert!(matches!(
            Project::from_mdix(&text),
            Err(StorageError::Newer(2))
        ));
    }
}
