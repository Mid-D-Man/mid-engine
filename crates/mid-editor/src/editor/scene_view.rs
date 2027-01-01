// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "editor/scene_view.rs"
// ============================================================================
//! Saving and loading the scene, and the SCENE view of the project tab.

use mid_prefab::{PrefabError, Scene};

use super::{Action, Editor, Mode, Ui, DIM, TEXT};
use crate::camera::Area;
use crate::level::{LevelFile, SCENE_NAME, SCENE_PATH};
use crate::world::EditorWorld;

impl Editor {
    /// Takes in the scene file the host holds, at start: the world becomes what
    /// it describes. `false` if it cannot be read, with the reason in the log,
    /// and the file is then not replaced without asking.
    pub fn load_scene(&mut self, text: &str) -> bool {
        let shown = read(text).and_then(|scene| self.show(&scene));
        match shown {
            Ok(count) => {
                self.level.holds(text);
                self.log(format!("loaded the scene: {count} entities"));
                true
            }
            Err(e) => {
                self.level.leave_alone();
                self.log(format!("{SCENE_PATH}: {e}"));
                false
            }
        }
    }

    /// The host has a scene file that it cannot read itself.
    pub fn leave_scene_file(&mut self) {
        self.level.leave_alone();
        self.log(format!("{SCENE_PATH}: cannot be read"));
    }

    /// Makes `scene` the world. On an error the world is as it was.
    fn show(&mut self, scene: &Scene) -> Result<usize, PrefabError> {
        self.world = EditorWorld::from_scene(scene)?;
        self.selected = None;
        // Its items name entities of the world that has gone.
        self.choices = None;
        self.scroll.scroll_to(0.0);
        Ok(self.world.entity_count())
    }

    /// The world as a scene and its text, or why there is none to give.
    fn scene_text(&mut self) -> Result<(usize, String), String> {
        // What play moved is not what was made.
        if self.mode == Mode::Play {
            return Err("stop playing first".to_string());
        }
        let (scene, left_out) = self
            .world
            .capture_scene(SCENE_NAME)
            .map_err(|e| e.to_string())?;
        if left_out > 0 {
            return Err(format!("{left_out} components are not registered"));
        }
        let text = scene.to_mdix();
        read_back(&scene, &text)?;
        Ok((scene.nodes.len(), text))
    }

    pub(super) fn save_scene(&mut self) {
        match self.scene_text() {
            Ok((count, text)) => {
                self.level.save(text);
                self.log(format!("saved the scene: {count} entities"));
            }
            Err(e) => self.log(format!("the scene is not saved: {e}")),
        }
    }

    pub(super) fn load_saved_scene(&mut self) {
        if self.mode == Mode::Play {
            self.log("stop playing first".to_string());
            return;
        }
        let Some(text) = self.level.saved().map(str::to_string) else {
            return;
        };
        match read(&text).and_then(|scene| self.show(&scene)) {
            Ok(count) => self.log(format!("loaded the scene: {count} entities")),
            Err(e) => self.log(format!("cannot load the scene: {e}")),
        }
    }

    pub(super) fn copy_scene(&mut self) {
        match self.scene_text() {
            Ok((_, text)) => {
                self.level.copy(text);
                self.log("copied the scene".to_string());
            }
            Err(e) => self.log(format!("the scene is not copied: {e}")),
        }
    }
}

fn read(text: &str) -> Result<Scene, PrefabError> {
    #[cfg(feature = "mdix")]
    {
        Scene::from_mdix(text)
    }
    #[cfg(not(feature = "mdix"))]
    {
        let _ = text;
        Err(PrefabError::Source(
            "this build cannot read .mdix".to_string(),
        ))
    }
}

/// Reads what is about to replace the only saved copy. DixScript can answer a
/// text it does not like with no data at all.
fn read_back(scene: &Scene, text: &str) -> Result<(), String> {
    if cfg!(not(feature = "mdix")) {
        return Ok(());
    }
    match read(text) {
        Ok(back) if back.nodes.len() == scene.nodes.len() => Ok(()),
        Ok(back) => Err(format!(
            "it would read back as {} of {} entities",
            back.nodes.len(),
            scene.nodes.len()
        )),
        Err(e) => Err(format!("it would not read back: {e}")),
    }
}

/// The file's name and state, and the three buttons.
pub(super) fn paint(ui: &mut Ui<'_>, level: &LevelFile, inner: Area) {
    let u = ui.unit;
    let top = inner.y + 36.0 * u;
    ui.text_fit(inner.x, top, 15.0 * u, TEXT, inner.w, SCENE_PATH);
    let state = if level.unreadable() {
        "the file cannot be read"
    } else if level.saved().is_some() {
        "saved on this device"
    } else {
        "not saved yet"
    };
    ui.text_fit(inner.x, top + 24.0 * u, 13.0 * u, DIM, inner.w, state);

    let (h, gap) = (44.0 * u, 8.0 * u);
    let save = Area {
        x: inner.x,
        y: top + 50.0 * u,
        w: inner.w,
        h,
    };
    ui.button(None, save, "Save scene", false, Action::SaveScene);
    let half = (inner.w - gap) * 0.5;
    let load = Area {
        x: inner.x,
        y: save.y + h + gap,
        w: half,
        h,
    };
    ui.button(None, load, "Load saved", false, Action::AskLoadScene);
    let copy = Area {
        x: load.x + half + gap,
        ..load
    };
    ui.button(None, copy, "Copy text", false, Action::CopyScene);
}

#[cfg(test)]
mod tests {
    use mid_prefab::PrefabMember;

    use super::*;
    use crate::editor::{Confirm, Tab, Widget};
    use crate::input::Phase;
    use crate::prefabs::HostRequest;
    use crate::text::FixedWidth;

    use crate::editor::prefab_view::ProjectView;

    fn editor() -> Editor {
        Editor::new(1080.0, 2408.0, Box::new(FixedWidth(0.5)))
    }

    fn requests(e: &mut Editor) -> Vec<HostRequest> {
        std::iter::from_fn(|| e.next_request()).collect()
    }

    /// Saves and returns the scene's text as the host is asked to write it.
    #[cfg(feature = "mdix")]
    fn save(e: &mut Editor) -> String {
        e.perform(Action::SaveScene);
        match requests(e).into_iter().next() {
            Some(HostRequest::Save { path, text }) if path == SCENE_PATH => text,
            other => panic!("{other:?}, log {:?}", e.log),
        }
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn load_puts_the_saved_scene_back() {
        let mut e = editor();
        let text = save(&mut e);
        let count = e.world.entity_count();

        e.perform(Action::Add {
            shape: crate::world::NewShape::Sphere,
            child: false,
        });
        e.perform(Action::Add {
            shape: crate::world::NewShape::Cube,
            child: false,
        });
        let gone = e.world.find("Cube.001").unwrap();
        e.perform(Action::Delete(gone));
        assert!(e.world.find("Sphere").is_some());
        assert!(e.world.find("Cube.001").is_none() || e.world.entity_count() != count);

        e.perform(Action::AskLoadScene);
        assert_eq!(e.confirm, Some(Confirm::LoadScene));
        e.perform(Action::LoadScene);
        assert_eq!(e.confirm, None);
        assert_eq!(e.selected, None);
        assert_eq!(e.world.entity_count(), count);
        // Saving what was loaded gives the same file.
        assert_eq!(save(&mut e), text);
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn a_new_editor_opens_the_saved_scene() {
        let mut first = editor();
        first.perform(Action::Add {
            shape: crate::world::NewShape::Capsule,
            child: false,
        });
        let text = save(&mut first);

        let mut next = editor();
        assert!(next.load_scene(&text), "{:?}", next.log);
        assert_eq!(next.world.entity_count(), first.world.entity_count());
        assert!(next.world.find("Capsule").is_some());
        assert!(requests(&mut next).is_empty());
        assert_eq!(save(&mut next), text);
        // And it runs.
        next.perform(Action::SetMode(Mode::Play));
        for _ in 0..30 {
            next.frame(0.016);
        }
        next.perform(Action::SetMode(Mode::Edit));
        assert_eq!(save(&mut next), text);
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn what_was_switched_off_stays_off() {
        let mut e = editor();
        let parent = e.world.find("Cube").unwrap();
        e.world.set_disabled(parent, true);
        let other = e.world.find("Cube.001").unwrap();
        let bob = std::any::TypeId::of::<crate::components::Bob>();
        e.world.set_component_enabled(other, bob, false).unwrap();
        let text = save(&mut e);

        assert!(e.load_scene(&text), "{:?}", e.log);
        let parent = e.world.find("Cube").unwrap();
        let other = e.world.find("Cube.001").unwrap();
        assert!(e.world.is_disabled(parent));
        assert_eq!(
            e.world.world().is_component_enabled_by_type(other, bob),
            Some(false)
        );
        let children = e.world.world().children(parent).to_vec();
        assert!(!children.is_empty(), "the demo scene has a tree");
        assert!(e.world.is_effectively_disabled(children[0]));
        // What a child had from its parent did not become its own.
        e.world.set_disabled(parent, false);
        assert!(!e.world.is_effectively_disabled(children[0]));
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn a_placed_prefab_is_still_one_after_loading() {
        let mut e = editor();
        let cube = e.world.find("Cube.001").unwrap();
        e.perform(Action::MakePrefab(cube));
        let key = e.shelf.key_of("Cube.001").unwrap();
        e.perform(Action::PlacePrefab(key));
        requests(&mut e);
        let marked = |e: &Editor| {
            let world = e.world.world();
            world
                .entities()
                .filter(|&x| world.get::<PrefabMember>(x).is_some())
                .count()
        };
        let before = marked(&e);
        assert!(before > 0);
        let text = save(&mut e);
        assert!(e.load_scene(&text), "{:?}", e.log);
        assert_eq!(marked(&e), before);
    }

    #[cfg(feature = "mdix")]
    #[test]
    fn loading_a_scene_closes_a_prefab_menu() {
        let mut e = editor();
        let text = save(&mut e);
        let cube = e.world.find("Cube.001").unwrap();
        e.perform(Action::MakePrefab(cube));
        let key = e.shelf.key_of("Cube.001").unwrap();
        e.perform(Action::PlacePrefab(key));
        let copy = e.selected.unwrap();
        e.perform(Action::PrefabMenu(copy));
        assert!(e.choices.is_some());
        assert!(e.load_scene(&text), "{:?}", e.log);
        assert!(e.choices.is_none());
    }

    #[test]
    fn nothing_is_saved_or_loaded_while_playing() {
        let mut e = editor();
        e.perform(Action::SetMode(Mode::Play));
        e.perform(Action::SaveScene);
        e.perform(Action::CopyScene);
        assert!(requests(&mut e).is_empty());
        assert!(
            e.log.iter().any(|l| l.contains("stop playing")),
            "{:?}",
            e.log
        );
    }

    #[test]
    fn a_file_that_cannot_be_read_is_replaced_only_after_asking() {
        let mut e = editor();
        let count = e.world.entity_count();
        assert!(!e.load_scene("not a scene {"));
        assert_eq!(e.world.entity_count(), count);
        e.perform(Action::SaveScene);
        assert_eq!(e.confirm, Some(Confirm::ReplaceSceneFile));
        assert!(requests(&mut e).is_empty());
        e.perform(Action::ReplaceSceneFile);
        assert_eq!(e.confirm, None);
        assert_eq!(requests(&mut e).len(), 2);
        // It is an ordinary file from now on.
        e.perform(Action::SaveScene);
        assert_eq!(e.confirm, None);
    }

    #[test]
    fn load_with_nothing_saved_says_so() {
        let mut e = editor();
        e.perform(Action::AskLoadScene);
        assert_eq!(e.confirm, None);
        assert!(e.log.iter().any(|l| l.contains("no saved scene")));
    }

    #[test]
    fn the_scene_view_has_buttons_a_finger_can_reach() {
        let mut e = editor();
        e.perform(Action::SetTab(Tab::Project));
        e.perform(Action::ShowProject(ProjectView::Scene));
        e.frame(0.016);
        let panel = e.areas().panel;
        for action in [Action::SaveScene, Action::AskLoadScene, Action::CopyScene] {
            let area = e
                .hot
                .areas()
                .find_map(|(w, a)| (*w == Widget::Button(action)).then_some(a))
                .unwrap_or_else(|| panic!("{action:?} is not on screen"));
            assert!(
                area.y + area.h <= panel.y + panel.h,
                "{action:?} is cut off"
            );
        }
        let save = e
            .hot
            .areas()
            .find_map(|(w, a)| (*w == Widget::Button(Action::SaveScene)).then_some(a))
            .unwrap();
        let (x, y) = (save.x + save.w * 0.5, save.y + save.h * 0.5);
        e.pointer(Phase::Down, 0, x, y);
        e.pointer(Phase::Up, 0, x, y);
        assert_eq!(requests(&mut e).len(), 2, "{:?}", e.log);
    }
}
