// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu-ffi.md, section "mdix.rs"
// ============================================================================
#![cfg(feature = "mdix-core")]
//! `load_font_file`: the fonts of a read `.mdix` file become the whole set of a text handle. Fonts are written for the test, each with its
//! own advance, so a width says which font drew; the oracle for every result is a handle filled by `mid_cpu_text_add_font` and the
//! fallback calls of the C interface, the way a host did it before this existed.

use std::ptr::{null, null_mut};

use mid_paint_cpu::{PaintItem, KIND_TEXT};
use mid_paint_cpu_ffi::mdix::{load_font_file, Adopted};
use mid_paint_cpu_ffi::*;
use mid_text_mdix::{FontFile, Value};

#[path = "../../mid-text/tests/synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

// A font of boxes for `chars`, each `advance` wide (1000 units to the em).
fn font(chars: &str, advance: u16) -> Vec<u8> {
    let sq = vec![(50i16, 0i16, true), (50, 700, true), (550, 700, true), (550, 0, true)];
    let mut glyphs = vec![glyph(500, 0, Vec::new())];
    let mut cmap = Vec::new();
    for (i, c) in chars.chars().enumerate() {
        glyphs.push(glyph(advance, 50, simple_glyph(std::slice::from_ref(&sq))));
        cmap.push((c as u32, i as u16 + 1));
    }
    Spec::new(glyphs, cmap).build()
}

fn rec(id: &str, source: (&str, &str), fallbacks: &[&str]) -> Value {
    let mut fields = vec![("id", Value::str(id)), (source.0, Value::str(source.1))];
    if !fallbacks.is_empty() {
        fields.push(("fallbacks", Value::strs(fallbacks)));
    }
    Value::object(fields)
}

fn file(records: Vec<Value>, general: &[&str]) -> FontFile {
    let mut root = vec![("fonts", Value::Array(records))];
    if !general.is_empty() {
        root.push(("general_fallbacks", Value::strs(general)));
    }
    FontFile::from_value(&Value::object(root))
}

fn handle_with(fonts: &[&[u8]]) -> *mut MidCpuText {
    let t = mid_cpu_text_new(0);
    assert!(!t.is_null());
    for f in fonts {
        assert_eq!(unsafe { mid_cpu_text_add_font(t, f.as_ptr(), f.len(), null_mut()) }, MID_CPU_OK);
    }
    t
}

fn width(t: *mut MidCpuText, s: &str, font: u32) -> f32 {
    let mut w = -1.0f32;
    assert_eq!(unsafe { mid_cpu_text_measure(t, s.as_ptr(), s.len(), 100.0, font, &mut w) }, MID_CPU_OK);
    w
}

fn load(t: *mut MidCpuText, f: FontFile, bytes: impl FnMut(&str) -> Option<Vec<u8>>) -> Adopted {
    // SAFETY: `t` is a live handle made by the test.
    load_font_file(unsafe { &mut *t }, f, bytes)
}

fn cache_entries(t: *mut MidCpuText) -> u64 {
    let mut st = MidCpuTextStats::default();
    assert_eq!(unsafe { mid_cpu_text_stats(t, &mut st) }, MID_CPU_OK);
    st.cache_entries
}

#[test]
fn the_fonts_of_the_file_replace_the_handles_fonts_and_get_ids_in_file_order() {
    let (a, b) = (font("AB", 600), font("AB", 700));
    let t = handle_with(&[&font("AB", 500)]);
    let before = width(t, "A", 0);
    let mut asked = Vec::new();
    let got = load(t, file(vec![rec("a", ("source_ref", "a.ttf"), &[]), rec("b", ("source_ref", "fonts/b.ttf"), &[])], &[]), |name| {
        asked.push(name.to_string());
        Some(if name == "a.ttf" { a.clone() } else { b.clone() })
    });
    assert_eq!(got, Adopted { code: MID_CPU_OK, listed: 2, loaded: 2, messages: vec![] });
    assert_eq!(asked, ["a.ttf", "fonts/b.ttf"], "once for each definition, in file order, with the path as written");
    let oracle = handle_with(&[&a, &b]);
    for (s, f) in [("A", 0), ("AB", 0), ("A", 1), ("AB", 1)] {
        assert_eq!(width(t, s, f), width(oracle, s, f), "{s:?} in font {f}");
    }
    assert_ne!(width(t, "A", 0), before, "font 0 is the file's first font, not the one the handle had");
    // Ids go on from the loaded count.
    let mut id = 0u32;
    assert_eq!(unsafe { mid_cpu_text_add_font(t, a.as_ptr(), a.len(), &mut id) }, MID_CPU_OK);
    assert_eq!(id, 2);
    unsafe {
        mid_cpu_text_free(t);
        mid_cpu_text_free(oracle);
    }
}

#[test]
fn a_fallback_and_a_general_fallback_of_the_file_work_like_the_calls_of_the_interface() {
    let (fa, fb, fc) = (font("A", 600), font("B", 700), font("C", 800));
    let f = file(vec![rec("a", ("source_ref", "a"), &["b"]), rec("b", ("source_ref", "b"), &[]), rec("c", ("source_ref", "c"), &[])], &["c"]);
    let t = handle_with(&[]);
    let got = load(t, f, |n| Some(match n { "a" => fa.clone(), "b" => fb.clone(), _ => fc.clone() }));
    assert_eq!((got.code, got.loaded), (MID_CPU_OK, 3), "{:?}", got.messages);
    let oracle = handle_with(&[&fa, &fb, &fc]);
    unsafe {
        assert_eq!(mid_cpu_text_set_fallbacks(oracle, 0, [1u32].as_ptr(), 1), MID_CPU_OK);
        assert_eq!(mid_cpu_text_set_general_fallbacks(oracle, [2u32].as_ptr(), 1), MID_CPU_OK);
    }
    let bare = handle_with(&[&fa, &fb, &fc]);
    // "A" is in font 0; "B" comes from its fallback (700); "C" from the general list (800).
    for s in ["A", "AB", "ABC", "CB"] {
        assert_eq!(width(t, s, 0), width(oracle, s, 0), "{s:?}");
    }
    assert_ne!(width(t, "ABC", 0), width(bare, "ABC", 0), "without the lists the oracle would draw missing glyphs, so the lists did something");
    unsafe {
        mid_cpu_text_free(t);
        mid_cpu_text_free(oracle);
        mid_cpu_text_free(bare);
    }
}

#[test]
fn a_source_with_no_bytes_leaves_its_font_out_and_the_next_font_takes_id_zero() {
    let b = font("B", 700);
    let t = handle_with(&[&font("A", 500)]);
    let got = load(t, file(vec![rec("a", ("source_ref", "a.ttf"), &[]), rec("b", ("source_ref", "b.ttf"), &[])], &[]), |n| (n == "b.ttf").then(|| b.clone()));
    assert_eq!((got.code, got.listed, got.loaded), (MID_CPU_OK, 2, 1));
    assert_eq!(got.messages.len(), 1);
    assert!(got.messages[0].contains("'a'") && got.messages[0].contains("not found"), "{:?}", got.messages);
    let oracle = handle_with(&[&b]);
    assert_eq!(width(t, "B", 0), width(oracle, "B", 0));
    unsafe {
        mid_cpu_text_free(t);
        mid_cpu_text_free(oracle);
    }
}

#[test]
fn when_nothing_loads_the_handle_is_as_it_was_and_the_codes_and_messages_say_why() {
    let t = handle_with(&[&font("A", 500)]);
    let before = width(t, "A", 0);
    let none = load(t, file(vec![rec("a", ("source_ref", "a.ttf"), &[])], &[]), |_| None);
    assert_eq!((none.code, none.listed, none.loaded), (MID_CPU_NO_FONTS, 1, 0));
    assert!(none.messages.iter().any(|m| m.contains("'a'")) && none.messages.last().unwrap().contains("no font could be loaded"), "{:?}", none.messages);
    let junk = load(t, file(vec![rec("a", ("source_ref", "a.ttf"), &[])], &[]), |_| Some(b"not a font".to_vec()));
    assert_eq!((junk.code, junk.loaded), (MID_CPU_NO_FONTS, 0));
    assert!(junk.messages.iter().any(|m| m.contains("'a'")), "{:?}", junk.messages);
    let empty = load(t, file(vec![], &[]), |_| panic!("nothing to ask for"));
    assert_eq!((empty.code, empty.listed, empty.loaded, empty.messages.as_slice()), (MID_CPU_NO_FONTS, 0, 0, &["the file lists no fonts".to_string()][..]));
    assert_eq!(width(t, "A", 0), before, "the handle kept its font through all three");
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn a_path_that_leaves_the_files_directory_is_refused_with_a_message_and_never_asked_for() {
    let ok = font("A", 600);
    let t = handle_with(&[]);
    let mut asked = Vec::new();
    let got = load(
        t,
        file(vec![rec("up", ("source_ref", "../evil.ttf"), &[]), rec("abs", ("source_ref", "/data/evil.ttf"), &[]), rec("ok", ("source_ref", "ok.ttf"), &[])], &[]),
        |n| {
            asked.push(n.to_string());
            Some(ok.clone())
        },
    );
    assert_eq!(asked, ["ok.ttf"]);
    assert_eq!((got.code, got.listed, got.loaded), (MID_CPU_OK, 3, 1));
    let refused: Vec<&String> = got.messages.iter().filter(|m| m.contains("not beside")).collect();
    assert_eq!(refused.len(), 2, "{:?}", got.messages);
    assert!(refused[0].contains("../evil.ttf") && refused[1].contains("/data/evil.ttf"));
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn a_raw_block_id_is_asked_for_by_its_name() {
    let ok = font("A", 600);
    let t = handle_with(&[]);
    let mut asked = Vec::new();
    let got = load(t, file(vec![rec("a", ("source_raw", "DejaVuSans"), &[])], &[]), |n| {
        asked.push(n.to_string());
        Some(ok.clone())
    });
    assert_eq!((got.code, got.loaded, asked.as_slice()), (MID_CPU_OK, 1, &["DejaVuSans".to_string()][..]));
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn bytes_that_are_not_a_font_leave_that_font_out_and_the_others_load() {
    let good = font("B", 700);
    let t = handle_with(&[]);
    let got = load(t, file(vec![rec("bad", ("source_ref", "bad"), &[]), rec("good", ("source_ref", "good"), &[])], &[]), |n| Some(if n == "bad" { b"junk".to_vec() } else { good.clone() }));
    assert_eq!((got.code, got.listed, got.loaded), (MID_CPU_OK, 2, 1));
    assert!(got.messages.iter().any(|m| m.contains("'bad'")), "{:?}", got.messages);
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn a_load_empties_the_glyph_cache_and_a_failed_load_does_not() {
    let fa = font("A", 600);
    let t = handle_with(&[&fa]);
    let item = PaintItem { kind: KIND_TEXT, color: 0xFFFFFFFF, a: 2.0, b: 30.0, extra: 24.0, text_start: 0, text_len: 1, ..Default::default() };
    let mut px = vec![0u8; 40 * 40 * 4];
    let mut report = MidCpuTextReport::default();
    let code = unsafe { mid_cpu_render_text(t, &item, 1, b"A".as_ptr(), 1, 0, null(), 0, px.as_mut_ptr(), px.len(), 40, 40, 160, 0x000000FF, 0, null_mut(), 0, &mut report) };
    assert_eq!(code, MID_CPU_OK);
    assert!(cache_entries(t) >= 1, "a mask is held after drawing");
    let failed = load(t, file(vec![rec("a", ("source_ref", "a"), &[])], &[]), |_| None);
    assert_eq!(failed.code, MID_CPU_NO_FONTS);
    assert!(cache_entries(t) >= 1, "a failed load leaves the cache alone");
    let fb = font("A", 700);
    assert_eq!(load(t, file(vec![rec("a", ("source_ref", "a"), &[])], &[]), |_| Some(fb.clone())).code, MID_CPU_OK);
    assert_eq!(cache_entries(t), 0, "a load that took empties it");
    unsafe { mid_cpu_text_free(t) };
}
