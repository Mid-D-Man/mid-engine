//! `mid new` and `mid project check`.

mod common;
use common::*;

use mid_reflect::Value;

fn setup(label: &str) -> (TempDir, mid_cli::Env) {
    let t = TempDir::new(label);
    let e = env_in(t.path(), t.path());
    (t, e)
}

fn mid(list: &[&str], env: &mid_cli::Env) -> (i32, Value) {
    json(list, &Scripted::closed(), env)
}

fn text<'v>(v: &'v Value, key: &str) -> &'v str {
    v.get(key).and_then(Value::as_str).unwrap_or_default()
}

#[test]
fn new_makes_a_project_with_an_empty_start_scene() {
    let (t, e) = setup("new");
    let (code, v) = mid(&["new", "my-game"], &e);
    assert_eq!(code, 0, "{v:?}");
    assert_eq!(text(&v, "name"), "my-game");
    assert_eq!(
        strings(&v, "written"),
        ["project.mdix", "scenes/main.scene.mdix", ".gitignore"]
    );
    let project = t.read("my-game/project.mdix");
    assert!(project.contains("name = \"my-game\""), "{project}");
    assert!(project.contains("start_scene = \"scenes/main.scene.mdix\""));
    assert_eq!(
        t.read("my-game/scenes/main.scene.mdix"),
        mid_cli::cmds::new::empty_scene()
    );
    assert_eq!(t.read("my-game/.gitignore"), ".mid/\n");
}

#[test]
fn new_takes_a_name_and_works_in_the_folder_itself() {
    let (t, e) = setup("new-name");
    let (code, v) = mid(&["new", ".", "--name", "The Game"], &e);
    assert_eq!(code, 0, "{v:?}");
    assert!(t.read("project.mdix").contains("name = \"The Game\""));
    let (code, v) = mid(&["--repo", "other", "new", "."], &e);
    assert_eq!(code, 0, "{v:?}");
    assert_eq!(text(&v, "name"), "other");
    assert!(t.exists("other/project.mdix"));
}

#[test]
fn new_never_replaces_a_project_or_a_scene() {
    let (t, e) = setup("new-keep");
    t.write("g/scenes/main.scene.mdix", "my work");
    t.write("g/.gitignore", "target\n");
    let (code, v) = mid(&["new", "g"], &e);
    assert_eq!(code, 0, "{v:?}");
    assert_eq!(strings(&v, "kept"), ["scenes/main.scene.mdix"]);
    assert_eq!(strings(&v, "written"), ["project.mdix"]);
    assert_eq!(t.read("g/scenes/main.scene.mdix"), "my work");
    assert_eq!(t.read("g/.gitignore"), "target\n.mid/\n");

    let before = t.read("g/project.mdix");
    let (code, _) = mid(&["new", "g", "--name", "x"], &e);
    assert_eq!(code, 1);
    assert_eq!(t.read("g/project.mdix"), before);
}

#[test]
fn new_dry_run_writes_nothing() {
    let (t, e) = setup("new-dry");
    let (code, v) = mid(&["new", "g", "--dry-run"], &e);
    assert_eq!(code, 0, "{v:?}");
    assert_eq!(v.get("dry_run"), Some(&Value::Bool(true)));
    assert!(!t.exists("g"));
}

#[test]
fn wrong_command_lines_are_usage_errors() {
    let (t, e) = setup("new-usage");
    for list in [
        &["new"][..],
        &["new", "a", "b"],
        &["new", "a", "--force"],
        &["new", "a", "--name", " "],
        &["project"],
        &["project", "open"],
        &["project", "check", "a", "b"],
        &["project", "check", "--limit", "many"],
    ] {
        let (code, v) = mid(list, &e);
        assert_eq!(code, 2, "{list:?}: {v:?}");
    }
    // The `json` helper adds its flag at the end, where `--` would swallow it.
    let passed = mid_cli::run(&args(&["new", "a", "--", "x"]), &Scripted::closed(), &e);
    assert_eq!(passed.code, 2, "{passed:?}");
    assert!(!t.exists("a"));
    t.write("file", "x");
    let (code, _) = mid(&["new", "file"], &e);
    assert_eq!(code, 1);
}

#[cfg(not(feature = "project"))]
#[test]
fn check_says_which_build_it_needs() {
    let (_t, e) = setup("check-off");
    let (code, v) = mid(&["project", "check"], &e);
    assert_eq!(code, 3);
    let message = v.get("error").and_then(|e| e.get("message")).unwrap();
    assert!(message.as_str().unwrap().contains("--features project"));
}

#[cfg(feature = "project")]
mod with_project {
    use super::*;
    use std::process::Command;

    fn scene(name: &str, nodes: &[&str]) -> String {
        let scene = mid_prefab::Scene {
            name: name.to_string(),
            nodes: nodes
                .iter()
                .map(|id| mid_prefab::Node {
                    id: (*id).to_string(),
                    ..Default::default()
                })
                .collect(),
        };
        scene.to_mdix()
    }

    fn problems(v: &Value) -> Vec<(String, String)> {
        v.get("problems")
            .and_then(Value::as_list)
            .unwrap()
            .iter()
            .map(|p| (text(p, "file").to_string(), text(p, "message").to_string()))
            .collect()
    }

    #[test]
    fn the_empty_scene_is_the_one_the_engine_writes() {
        assert_eq!(mid_cli::cmds::new::empty_scene(), scene("main", &[]));
    }

    #[test]
    fn a_new_project_checks_clean_from_any_folder_in_it() {
        let (t, e) = setup("check-new");
        mid(&["new", "g"], &e);
        t.write("g/scenes/two.scene.mdix", &scene("two", &["a", "b"]));
        for dir in ["g", "g/scenes"] {
            let (code, v) = mid(&["project", "check", dir], &e);
            assert_eq!(code, 0, "{v:?}");
            assert_eq!(v.get("scenes"), Some(&Value::Int(2)));
            assert_eq!(v.get("entities"), Some(&Value::Int(2)));
            assert_eq!(text(&v, "name"), "g");
        }
    }

    #[test]
    fn every_bad_file_is_named() {
        let (t, e) = setup("check-bad");
        mid(&["new", "g"], &e);
        t.write("g/a.prefab.mdix", &scene("two roots", &["a", "b"]));
        t.write("g/sub/broken.scene.mdix", "@DATA(\n  name = x y\n)\n");
        t.write(
            "g/reach.scene.mdix",
            "@IMPORTS(\n  other from \"./x.mdix\"\n)\n@DATA(\n  a = 1\n)\n",
        );
        // None of these are the project's.
        t.write("g/.mid/cache.scene.mdix", "nonsense");
        t.write("g/target/t.scene.mdix", "nonsense");
        t.write("g/inner/project.mdix", "nonsense");
        t.write("g/inner/i.scene.mdix", "nonsense");
        t.write("g/notes.mdix", "nonsense");
        std::fs::remove_file(t.path().join("g/scenes/main.scene.mdix")).unwrap();

        let (code, v) = mid(&["project", "check", "g"], &e);
        assert_eq!(code, 1, "{v:?}");
        let found = problems(&v);
        let files: Vec<&str> = found.iter().map(|(f, _)| f.as_str()).collect();
        assert_eq!(
            files,
            [
                "a.prefab.mdix",
                "reach.scene.mdix",
                "sub/broken.scene.mdix",
                "project.mdix"
            ]
        );
        assert!(found[0].1.contains("root"), "{found:?}");
        assert!(found[1].1.contains("@IMPORTS"), "{found:?}");
        assert!(found[3].1.contains("start scene"), "{found:?}");
        assert!(found
            .iter()
            .all(|(_, m)| !m.contains('\n') && m.len() <= 210));

        let (_, v) = mid(&["project", "check", "g", "--limit", "1"], &e);
        assert_eq!(problems(&v).len(), 1);
        assert_eq!(v.get("problem_count"), Some(&Value::Int(4)));
    }

    #[test]
    fn a_broken_project_file_still_checks_the_rest() {
        let (t, e) = setup("check-project");
        t.write("project.mdix", "nonsense {");
        t.write("a.scene.mdix", &scene("a", &["x"]));
        let (code, v) = mid(&["project", "check"], &e);
        assert_eq!(code, 1, "{v:?}");
        assert_eq!(v.get("name"), Some(&Value::Null));
        assert_eq!(v.get("entities"), Some(&Value::Int(1)));
        assert_eq!(problems(&v)[0].0, "project.mdix");
    }

    #[test]
    fn a_folder_with_no_project_is_an_environment_error() {
        let (_t, e) = setup("check-none");
        let (code, _) = mid(&["project", "check"], &e);
        assert_eq!(code, 3);
    }

    /// Runs the real binary: a library that prints for itself would break `--json`.
    #[test]
    fn json_output_is_one_line_whatever_the_files_hold() {
        let (t, _e) = setup("check-stdout");
        t.write("project.mdix", "nonsense {");
        for (i, bad) in [
            "",
            "@DATA(",
            "@DATA(\n  a = \"\n)\n",
            "@CONFIG(\n  debug_mode -> \"verbose\"\n)\n@DATA(\n  a = 1\n)\n",
            "@QUICKFUNCS(\n)\n@DATA(\n  a = f(1)\n)\n",
            "@ENUMS(\n  K { A }\n)\n@DATA(\n  a = K.B\n)\n",
            "}}}]]] @@@ ~~~",
        ]
        .iter()
        .enumerate()
        {
            t.write(&format!("{i}.scene.mdix"), bad);
        }
        let out = Command::new(env!("CARGO_BIN_EXE_mid"))
            .args(["--json", "project", "check"])
            .current_dir(t.path())
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(out.status.code(), Some(1), "{stdout}");
        assert_eq!(stdout.lines().count(), 1, "{stdout}");
        assert!(stdout.starts_with("{\"schema\":1"), "{stdout}");
        assert!(
            out.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}
