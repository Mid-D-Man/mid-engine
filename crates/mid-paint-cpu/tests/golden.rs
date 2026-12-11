// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu.md, section "render.rs"
// ============================================================================
//! Golden images of the real editor scenes, hashed. The hashes must be the same
//! on every target; `tools/wasm-hash` checks them under wasm32.

#[path = "golden/scenes.rs"]
mod scenes;

use scenes::{close, draw, fnv1a, scenes as all, signature, EXACT, HASHES, SIGNATURES};

/// Whether this run must match the pinned hash exactly: only for the scenes whose
/// paint list is the same on every target (`scenes::EXACT`). The 3D scenes are
/// held to their pinned signature on every platform, this one included, so a change
/// of compiler or of float code generation does not fail them; a changed scene still
/// does, see `the_signature_check_notices_a_real_change`.
fn needs_exact(i: usize) -> bool {
    EXACT[i]
}

#[test]
fn every_scene_renders_to_its_pinned_hash_or_signature() {
    let got: Vec<(&str, u64, [u64; 4])> = all()
        .into_iter()
        .map(|(name, build)| {
            let (s, _) = draw(&build());
            (name, fnv1a(s.bytes()), signature(s.bytes()))
        })
        .collect();
    for (i, (name, h, sig)) in got.iter().enumerate() {
        eprintln!("golden {i} {name:<11} {h:#018x} {sig:?}");
    }
    for (i, (name, h, sig)) in got.iter().enumerate() {
        if needs_exact(i) {
            assert_eq!(*h, HASHES[i], "scene {name}");
        } else {
            assert!(
                close(sig, &SIGNATURES[i]),
                "scene {name}: {sig:?} against {:?}",
                SIGNATURES[i]
            );
        }
    }
}

#[test]
fn the_signature_check_notices_a_real_change() {
    let (s, _) = draw(&scenes::cubes_200());
    let sig = signature(s.bytes());
    // A different scene is well outside the tolerance.
    let (other, _) = draw(&scenes::cubes_1000());
    assert!(!close(&signature(other.bytes()), &sig));
    assert!(close(&sig, &sig));
}

#[test]
fn rendering_a_scene_twice_gives_the_same_pixels() {
    for (name, build) in all() {
        let (a, ra) = draw(&build());
        let (b, rb) = draw(&build());
        assert_eq!(a, b, "scene {name}");
        assert_eq!(ra, rb, "scene {name}");
    }
}

#[test]
fn the_scenes_differ_from_each_other_and_draw_something() {
    let hashes: Vec<u64> = all()
        .into_iter()
        .map(|(_, b)| fnv1a(draw(&b()).0.bytes()))
        .collect();
    for i in 0..hashes.len() {
        for j in i + 1..hashes.len() {
            assert_ne!(hashes[i], hashes[j], "scenes {i} and {j} rendered the same");
        }
    }
    let (s, r) = draw(&scenes::default_scene());
    assert!(r.drawn > 100, "drew {} items", r.drawn);
    assert!(s.bytes().iter().any(|&b| b != 0));
}

#[test]
fn the_editor_scenes_leave_out_text_and_report_it_without_other_trouble() {
    for (name, build) in all() {
        let (_, r) = draw(&build());
        assert!(r.skipped_text > 0, "{name}: the editor has labels");
        assert_eq!(r.skipped_unknown, 0, "{name}");
        assert_eq!(r.skipped_glyphs, 0, "{name}");
        assert!(r.slots.is_empty(), "{name}");
        assert_eq!(r.canvas.ignored_pops, 0, "{name}");
        assert_eq!(
            r.canvas.closed_clips, 0,
            "{name}: the editor's clips are balanced"
        );
        assert_eq!(r.canvas.skipped_shapes, 0, "{name}");
    }
}
