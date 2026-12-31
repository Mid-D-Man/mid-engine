// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-cli.md, section "cmds/project.rs"
// ============================================================================
//! `mid project check`: does every file of a project load.

use std::path::Path;

use crate::args::{parse, Flag};
use crate::cmds::usage;
use crate::report::Report;

const NAME: &str = "project check";
/// How many problems are listed unless `--limit` says otherwise.
const DEFAULT_LIMIT: usize = 20;

/// Runs `mid project check [dir] [--limit N]`. `base` is what `dir` is relative to.
pub fn run(args: &[String], base: &Path) -> Report {
    let parsed = match parse(args, &[("limit", Flag::Value, None)]) {
        Ok(parsed) => parsed,
        Err(message) => return usage(NAME, &message),
    };
    if parsed.positional.len() > 1 || !parsed.passthrough.is_empty() {
        return usage(NAME, "give at most one folder: `mid project check [dir]`");
    }
    let limit = match parsed.value("limit").map(str::parse) {
        None => DEFAULT_LIMIT,
        Some(Ok(limit)) => limit,
        Some(Err(_)) => return usage(NAME, "`--limit` takes a number"),
    };
    let start = base.join(parsed.positional.first().map_or(".", String::as_str));
    check(&start, limit)
}

#[cfg(not(feature = "project"))]
fn check(_start: &Path, _limit: usize) -> Report {
    Report::error(
        NAME,
        crate::report::EXIT_ENV,
        "feature",
        "this `mid` cannot read project files: build it with `--features project` (rustc 1.85 or later)",
    )
}

#[cfg(feature = "project")]
use with_project::check;

#[cfg(feature = "project")]
mod with_project {
    use std::fs;
    use std::path::{Path, PathBuf};

    use mid_prefab::{Prefab, Scene};
    use mid_reflect::Value;
    use mid_storage::{ProjectPath, ProjectRoot, PROJECT_FILE, SCENE_SUFFIX};

    use super::NAME;
    use crate::report::{count, Report, EXIT_ENV, EXIT_FAILED, EXIT_OK};

    const PREFAB_SUFFIX: &str = ".prefab.mdix";

    #[derive(Clone, Copy)]
    enum Kind {
        Scene,
        Prefab,
    }

    /// A file of the project that did not pass, and why.
    struct Problem {
        file: String,
        message: String,
    }

    /// One line of bounded length: a parser's message can run to pages.
    fn short(message: &str) -> String {
        let line = message.lines().next().unwrap_or("");
        match line.char_indices().nth(200) {
            Some((at, _)) => format!("{}...", &line[..at]),
            None => line.to_string(),
        }
    }

    /// The scene and prefab files under `root`, as paths from it, in order. Hidden folders,
    /// `target`, links to folders and projects inside this one are not looked into.
    fn files(root: &Path, problems: &mut Vec<Problem>) -> Vec<(String, Kind)> {
        let mut found = Vec::new();
        let mut folders = vec![(root.to_path_buf(), String::new())];
        while let Some((folder, prefix)) = folders.pop() {
            let entries =
                fs::read_dir(&folder).and_then(|entries| entries.collect::<Result<Vec<_>, _>>());
            let entries = match entries {
                Ok(entries) => entries,
                Err(e) => {
                    problems.push(Problem {
                        file: prefix,
                        message: short(&e.to_string()),
                    });
                    continue;
                }
            };
            for entry in entries {
                let name = entry.file_name();
                let rel = format!("{prefix}{}", name.to_string_lossy());
                let path: PathBuf = entry.path();
                // Of the entry itself: a link is not followed.
                if entry.file_type().is_ok_and(|t| t.is_dir()) {
                    let hidden = name.to_string_lossy().starts_with('.');
                    if !hidden && name != "target" && !path.join(PROJECT_FILE).is_file() {
                        folders.push((path, format!("{rel}/")));
                    }
                    continue;
                }
                let kind = if rel.ends_with(SCENE_SUFFIX) {
                    Kind::Scene
                } else if rel.ends_with(PREFAB_SUFFIX) {
                    Kind::Prefab
                } else {
                    continue;
                };
                if path.is_file() {
                    found.push((rel, kind));
                }
            }
        }
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    }

    /// How many entities the file describes.
    fn entities(root: &Path, rel: &str, kind: Kind) -> Result<usize, String> {
        // A name the engine could not write is one it cannot refer to on every system.
        let path = ProjectPath::new(rel).map_err(|e| e.to_string())?;
        let text = fs::read_to_string(path.under(root)).map_err(|e| e.to_string())?;
        match kind {
            Kind::Scene => Scene::from_mdix(&text).map(|s| s.nodes.len()),
            Kind::Prefab => Prefab::from_mdix(&text).map(|p| p.nodes.len()),
        }
        .map_err(|e| e.to_string())
    }

    pub(super) fn check(start: &Path, limit: usize) -> Report {
        let Some(root) = ProjectRoot::find(start) else {
            return Report::error(
                NAME,
                EXIT_ENV,
                "no-project",
                &format!(
                    "there is no {PROJECT_FILE} in `{}` or above it",
                    start.display()
                ),
            );
        };
        let mut problems = Vec::new();
        let project = match root.load() {
            Ok(project) => Some(project),
            Err(e) => {
                problems.push(Problem {
                    file: PROJECT_FILE.to_string(),
                    message: short(&e.to_string()),
                });
                None
            }
        };

        let (mut scenes, mut prefabs, mut total) = (0, 0, 0);
        for (rel, kind) in files(root.dir(), &mut problems) {
            match kind {
                Kind::Scene => scenes += 1,
                Kind::Prefab => prefabs += 1,
            }
            match entities(root.dir(), &rel, kind) {
                Ok(n) => total += n,
                Err(e) => problems.push(Problem {
                    file: rel,
                    message: short(&e),
                }),
            }
        }

        let start_scene = project.as_ref().and_then(|p| p.start_scene.clone());
        if let Some(scene) = &start_scene {
            if !root.file(scene).is_file() {
                problems.push(Problem {
                    file: PROJECT_FILE.to_string(),
                    message: format!("the start scene `{scene}` is not there"),
                });
            }
        }

        let ok = problems.is_empty();
        let text = |s: Option<&str>| s.map_or(Value::Null, Value::from);
        let listed = problems
            .iter()
            .take(limit)
            .map(|p| {
                Value::map([
                    ("file", Value::from(p.file.as_str())),
                    ("message", Value::from(p.message.as_str())),
                ])
            })
            .collect();
        let dir = root.dir().display().to_string();
        let name = project.as_ref().map(|p| p.name.as_str());
        let mut report = Report::new(NAME, ok, if ok { EXIT_OK } else { EXIT_FAILED })
            .field("project", Value::from(dir.as_str()))
            .field("name", text(name))
            .field(
                "start_scene",
                text(start_scene.as_ref().map(|s| s.as_str())),
            )
            .field("scenes", count(scenes))
            .field("prefabs", count(prefabs))
            .field("entities", count(total))
            .field("problem_count", count(problems.len()))
            .field("problems", Value::List(listed))
            .line(format!("{}: {dir}", name.unwrap_or("(unreadable project)")))
            .line(format!(
                "{scenes} scene(s), {prefabs} prefab(s), {total} entities"
            ));
        for problem in problems.iter().take(limit) {
            report = report.line(format!("  {}: {}", problem.file, problem.message));
        }
        if problems.len() > limit {
            report = report.line(format!("  and {} more", problems.len() - limit));
        }
        report.line(if ok {
            "ok".to_string()
        } else {
            format!("{} problem(s)", problems.len())
        })
    }
}
