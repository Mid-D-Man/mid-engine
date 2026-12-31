// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "level.rs"
// ============================================================================
//! The editor's scene file: what it holds, and what the host is asked to write.

use std::collections::VecDeque;

use mid_storage::{Project, ProjectPath, PROJECT_FILE};

use crate::prefabs::HostRequest;

/// Where in the project the editor's one scene is.
pub const SCENE_PATH: &str = "scenes/main.scene.mdix";
/// What the scene is called inside its file.
pub(crate) const SCENE_NAME: &str = "main";
const PROJECT_NAME: &str = "Mid Editor";

/// The scene file as the editor knows it. The host holds the file itself.
#[derive(Debug, Default)]
pub(crate) struct LevelFile {
    /// Its text, as last written or read.
    saved: Option<String>,
    /// There is a file that could not be read. It is not replaced unasked.
    unreadable: bool,
    requests: VecDeque<HostRequest>,
}

impl LevelFile {
    pub(crate) fn saved(&self) -> Option<&str> {
        self.saved.as_deref()
    }

    pub(crate) fn unreadable(&self) -> bool {
        self.unreadable
    }

    /// The host's file holds `text`, which was read.
    pub(crate) fn holds(&mut self, text: &str) {
        self.saved = Some(text.to_string());
        self.unreadable = false;
    }

    /// The host has a file and nothing could be made of it.
    pub(crate) fn leave_alone(&mut self) {
        self.saved = None;
        self.unreadable = true;
    }

    /// Asks the host to write `text` as the scene, and the project file that
    /// names it, so that the folder is a project other tools can open.
    pub(crate) fn save(&mut self, text: String) {
        self.holds(&text);
        self.requests.push_back(HostRequest::Save {
            path: SCENE_PATH.to_string(),
            text,
        });
        // After the scene, so that the project never names a missing file.
        self.requests.push_back(HostRequest::Save {
            path: PROJECT_FILE.to_string(),
            text: project_text(),
        });
    }

    /// Asks the host to put `text` on the clipboard.
    pub(crate) fn copy(&mut self, text: String) {
        self.requests.push_back(HostRequest::Copy { text });
    }

    pub(crate) fn next_request(&mut self) -> Option<HostRequest> {
        self.requests.pop_front()
    }
}

fn project_text() -> String {
    let scene = ProjectPath::new(SCENE_PATH).expect("the scene's path is a plain relative one");
    Project {
        name: PROJECT_NAME.to_string(),
        start_scene: Some(scene),
    }
    .to_mdix()
    .expect("the name is not blank and the start scene ends as one must")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_writes_the_scene_and_then_the_project() {
        let mut file = LevelFile::default();
        file.save("a scene".to_string());
        assert_eq!(file.saved(), Some("a scene"));
        let paths: Vec<String> = std::iter::from_fn(|| file.next_request())
            .map(|r| match r {
                HostRequest::Save { path, .. } => path,
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(paths, [SCENE_PATH, PROJECT_FILE]);
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn the_project_file_names_the_scene() {
        let project = Project::from_mdix(&project_text()).unwrap();
        assert_eq!(project.start_scene.unwrap().as_str(), SCENE_PATH);
    }

    #[test]
    fn an_unreadable_file_is_remembered_until_it_is_replaced() {
        let mut file = LevelFile::default();
        file.leave_alone();
        assert!(file.unreadable() && file.saved().is_none());
        file.save("new".to_string());
        assert!(!file.unreadable());
    }
}
