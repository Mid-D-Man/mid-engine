// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-cli.md, section "cmds/new.rs"
// ============================================================================
//! `mid new`: a new project folder.

use std::path::Path;

use mid_reflect::Value;
use mid_storage::{mdix, write_atomic, Project, ProjectPath, ProjectRoot, PROJECT_FILE};

use crate::args::{parse, Flag};
use crate::cmds::usage;
use crate::report::{strings, Report, EXIT_FAILED, EXIT_OK};

const NAME: &str = "new";

/// The scene a new project starts with.
pub const START_SCENE: &str = "scenes/main.scene.mdix";

/// The text of a scene with nothing in it, as `mid_prefab::Scene::to_mdix` writes it. Written here
/// so that `mid new` needs no more of the engine than `mid-storage`; a test compares the two.
pub fn empty_scene() -> String {
    let mut out = String::from(mdix::HEADER);
    out.push_str("@DATA(\n  format_version = 1\n  name = \"main\"\n  nodes = []\n)\n");
    out
}

fn failed(kind: &str, message: &str) -> Report {
    Report::error(NAME, EXIT_FAILED, kind, message)
}

/// Runs `mid new <dir> [--name NAME] [--dry-run]`. `base` is what `dir` is relative to.
pub fn run(args: &[String], base: &Path) -> Report {
    let parsed = match parse(
        args,
        &[("name", Flag::Value, None), ("dry-run", Flag::Switch, None)],
    ) {
        Ok(parsed) => parsed,
        Err(message) => return usage(NAME, &message),
    };
    let [target] = parsed.positional.as_slice() else {
        return usage(NAME, "give one folder: `mid new <dir>`");
    };
    if !parsed.passthrough.is_empty() {
        return usage(NAME, "nothing may follow `--`");
    }
    let dir = base.join(target);
    let given = parsed.value("name");
    let Some(name) = given.or_else(|| dir.file_name().and_then(|n| n.to_str())) else {
        return usage(
            NAME,
            "the folder does not say what the project is called: add `--name`",
        );
    };
    let mut project = match Project::new(name) {
        Ok(project) => project,
        Err(e) => return usage(NAME, &e.to_string()),
    };
    let scene = ProjectPath::new(START_SCENE).expect("a plain relative path");
    project.start_scene = Some(scene.clone());

    if dir.join(PROJECT_FILE).exists() {
        return failed(
            "exists",
            &format!("`{}` is already a project", dir.display()),
        );
    }
    if dir.exists() && !dir.is_dir() {
        return failed("not-a-folder", &format!("`{}` is a file", dir.display()));
    }

    // A scene that is already there is someone's work.
    let scene_file = scene.under(&dir);
    let keep_scene = scene_file.exists();
    let had_ignore = dir.join(".gitignore").exists();
    let mut written = vec![PROJECT_FILE.to_string()];
    if !keep_scene {
        written.push(START_SCENE.to_string());
    }
    if !had_ignore {
        written.push(".gitignore".to_string());
    }
    let kept: Vec<String> = keep_scene
        .then(|| START_SCENE.to_string())
        .into_iter()
        .collect();

    let dry_run = parsed.has("dry-run");
    if !dry_run {
        // Before the project file, so that the project never names a missing scene.
        if !keep_scene {
            if let Err(e) = write_atomic(&scene_file, empty_scene().as_bytes()) {
                return failed("io", &format!("{}: {e}", scene_file.display()));
            }
        }
        if let Err(e) = ProjectRoot::create(&dir, &project) {
            return failed("io", &e.to_string());
        }
    }

    let verb = if dry_run { "would write" } else { "wrote" };
    let mut report = Report::new(NAME, true, EXIT_OK)
        .field("dir", Value::from(dir.display().to_string().as_str()))
        .field("name", Value::from(name))
        .field("written", strings(&written))
        .field("kept", strings(&kept))
        .field("dry_run", Value::Bool(dry_run))
        .line(format!("project \"{name}\" in {}", dir.display()));
    for file in &written {
        report = report.line(format!("  {verb} {file}"));
    }
    for file in &kept {
        report = report.line(format!("  kept {file}, which was already there"));
    }
    report
}
