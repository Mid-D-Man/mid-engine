// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "defs.rs"
// ============================================================================
//! Font definitions and the library: loading by id, fallbacks by name, partners, and what happens when a definition cannot load.

use mid_text::{FontDef, FontError, FontId, FontLibrary, FontSource, LoadEvent, TextMeasure, TextStyle};

#[path = "synth/mod.rs"]
mod synth;
use synth::{glyph, simple_glyph, Spec};

// A font of boxes with the given characters, 1000 units to the em, each 600 wide.
fn bytes_of(chars: &str) -> Vec<u8> {
    let sq = vec![(50i16, 0i16, true), (50, 700, true), (550, 700, true), (550, 0, true)];
    let mut glyphs = vec![glyph(500, 0, Vec::new())];
    let mut cmap = Vec::new();
    for (i, c) in chars.chars().enumerate() {
        glyphs.push(glyph(600, 50, simple_glyph(std::slice::from_ref(&sq))));
        cmap.push((c as u32, i as u16 + 1));
    }
    Spec::new(glyphs, cmap).build()
}

fn path(p: &str) -> FontSource {
    FontSource::Path(p.to_string())
}

fn embedded(id: &str) -> FontSource {
    FontSource::Embedded(id.to_string())
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

// A store of bytes by source, as a host would have: files by path and raw blocks by id.
fn store() -> Vec<(FontSource, Vec<u8>)> {
    vec![(path("fonts/body.ttf"), bytes_of("ab")), (path("fonts/symbols.ttf"), bytes_of("xy")), (embedded("kana"), bytes_of("k"))]
}

fn lookup(store: &[(FontSource, Vec<u8>)], s: &FontSource) -> Option<Vec<u8>> {
    store.iter().find(|(k, _)| k == s).map(|(_, v)| v.clone())
}

fn def(id: &str, source: FontSource, fallbacks: &[&str]) -> FontDef {
    FontDef { fallbacks: names(fallbacks), ..FontDef::new(id, source) }
}

#[test]
fn definitions_load_in_order_get_ids_in_order_and_are_found_by_name() {
    let st = store();
    let defs = [def("body", path("fonts/body.ttf"), &[]), def("symbols", path("fonts/symbols.ttf"), &[]), def("kana", embedded("kana"), &[])];
    let (lib, events) = FontLibrary::build(&defs, &[], |s| lookup(&st, s));
    assert!(events.is_empty(), "{events:?}");
    assert_eq!((lib.id("body"), lib.id("symbols"), lib.id("kana"), lib.id("nope")), (Some(FontId(0)), Some(FontId(1)), Some(FontId(2)), None));
    assert_eq!((lib.len(), lib.is_empty()), (3, false));
    assert_eq!(lib.fonts().get(FontId(0)).unwrap().glyph_id('a').0, 1);
    assert_eq!(lib.fonts().get(FontId(1)).unwrap().glyph_id('x').0, 1);
    assert_eq!(lib.fonts().get(FontId(2)).unwrap().glyph_id('k').0, 1);
}

#[test]
fn the_bytes_function_is_asked_once_for_each_definition_with_its_source_as_written() {
    let st = store();
    let defs = [def("a", path("fonts/body.ttf"), &[]), def("b", embedded("kana"), &[]), def("a", path("fonts/symbols.ttf"), &[])];
    let mut asked: Vec<FontSource> = Vec::new();
    let (_, events) = FontLibrary::build(&defs, &[], |s| {
        asked.push(s.clone());
        lookup(&st, s)
    });
    assert_eq!(asked, vec![path("fonts/body.ttf"), embedded("kana")], "the second 'a' is not asked for: its id is taken");
    assert_eq!(events, vec![LoadEvent::DuplicateId { id: "a".into() }]);
}

#[test]
fn fallbacks_are_by_name_may_name_later_definitions_and_are_used_by_the_search() {
    let st = store();
    // body falls back to symbols, which is defined after it, then to kana.
    let defs = [def("body", path("fonts/body.ttf"), &["symbols", "kana"]), def("symbols", path("fonts/symbols.ttf"), &[]), def("kana", embedded("kana"), &[])];
    let (lib, events) = FontLibrary::build(&defs, &[], |s| lookup(&st, s));
    assert!(events.is_empty(), "{events:?}");
    let body = lib.id("body").unwrap();
    assert_eq!(lib.fonts().fallbacks(body), &[lib.id("symbols").unwrap(), lib.id("kana").unwrap()]);
    assert_eq!(lib.fonts().resolve(body, 'a').map(|x| x.0), Some(body));
    assert_eq!(lib.fonts().resolve(body, 'y').map(|x| x.0), lib.id("symbols"));
    assert_eq!(lib.fonts().resolve(body, 'k').map(|x| x.0), lib.id("kana"));
    // The measure sees the chain: x is in symbols, 600 units at 10 pixels to the em of 1000.
    let w = lib.fonts().line_width("ax", &TextStyle::new(body, 10.0));
    assert_eq!(w, 2.0 * (600.0 * (10.0 / 1000.0)));
}

#[test]
fn two_fonts_may_name_each_other() {
    let st = store();
    let defs = [def("a", path("fonts/body.ttf"), &["b", "a"]), def("b", path("fonts/symbols.ttf"), &["a"])];
    let (lib, events) = FontLibrary::build(&defs, &[], |s| lookup(&st, s));
    assert!(events.is_empty());
    assert_eq!(lib.fonts().resolve(lib.id("a").unwrap(), 'z'), None, "the search ends");
    assert_eq!(lib.fonts().resolve(lib.id("b").unwrap(), 'a').map(|x| x.0), lib.id("a"));
}

#[test]
fn a_definition_that_cannot_load_is_left_out_reported_and_does_not_stop_the_rest() {
    let st = store();
    let defs = [
        def("missing", path("fonts/nowhere.ttf"), &[]),
        def("body", path("fonts/body.ttf"), &["missing", "symbols"]),
        def("symbols", path("fonts/symbols.ttf"), &[]),
    ];
    let (lib, events) = FontLibrary::build(&defs, &[], |s| lookup(&st, s));
    assert_eq!(
        events,
        vec![
            LoadEvent::SourceMissing { id: "missing".into() },
            LoadEvent::UnknownFallback { font: "body".into(), fallback: "missing".into() },
        ]
    );
    assert_eq!((lib.id("missing"), lib.id("body"), lib.id("symbols")), (None, Some(FontId(0)), Some(FontId(1))), "ids are for loaded fonts only");
    let body = lib.id("body").unwrap();
    assert_eq!(lib.fonts().fallbacks(body), &[lib.id("symbols").unwrap()], "the good fallback is kept");
}

#[test]
fn bytes_that_are_not_a_font_are_reported_with_the_reason() {
    let good = bytes_of("ab");
    let mut cff = b"OTTO".to_vec();
    cff.extend_from_slice(&[0; 64]);
    let all: Vec<(FontSource, Vec<u8>)> = vec![
        (path("junk"), b"this is not a font at all".to_vec()),
        (path("short"), good[..6].to_vec()),
        (path("cff"), cff),
        (path("empty"), Vec::new()),
        (path("good"), good),
    ];
    let defs = [def("junk", path("junk"), &[]), def("short", path("short"), &[]), def("cff", path("cff"), &[]), def("empty", path("empty"), &[]), def("good", path("good"), &[])];
    let (lib, events) = FontLibrary::build(&defs, &[], |s| lookup(&all, s));
    assert_eq!(lib.len(), 1);
    assert_eq!(lib.id("good"), Some(FontId(0)));
    let ids: Vec<&str> = events.iter().map(|e| if let LoadEvent::BadFont { id, .. } = e { id.as_str() } else { "?" }).collect();
    assert_eq!(ids, vec!["junk", "short", "cff", "empty"]);
    assert!(matches!(events[0], LoadEvent::BadFont { error: FontError::NotTrueType, .. }), "{:?}", events[0]);
    assert!(matches!(events[2], LoadEvent::BadFont { error: FontError::Unsupported(_), .. }), "{:?}", events[2]);
}

#[test]
fn the_first_of_two_definitions_with_one_id_is_used() {
    let st = store();
    let defs = [def("body", path("fonts/body.ttf"), &[]), def("body", path("fonts/symbols.ttf"), &[])];
    let (lib, events) = FontLibrary::build(&defs, &[], |s| lookup(&st, s));
    assert_eq!(events, vec![LoadEvent::DuplicateId { id: "body".into() }]);
    assert_eq!(lib.len(), 1);
    assert_eq!(lib.fonts().get(lib.id("body").unwrap()).unwrap().glyph_id('a').0, 1, "the first definition's font");
}

#[test]
fn bold_and_italic_partners_resolve_by_name_and_unknown_ones_are_reported() {
    let st = store();
    let mut body = def("body", path("fonts/body.ttf"), &[]);
    body.bold = Some("bold".into());
    body.italic = Some("ghost".into());
    let bold = def("bold", path("fonts/symbols.ttf"), &[]);
    let (lib, events) = FontLibrary::build(&[body, bold], &[], |s| lookup(&st, s));
    let (b, bo) = (lib.id("body").unwrap(), lib.id("bold").unwrap());
    assert_eq!((lib.bold_of(b), lib.italic_of(b), lib.bold_of(bo)), (Some(bo), None, None));
    assert_eq!(events, vec![LoadEvent::UnknownPartner { font: "body".into(), partner: "ghost".into() }]);
    // An italic partner is kept apart from the bold one.
    let mut f = def("f", path("fonts/body.ttf"), &[]);
    f.italic = Some("g".into());
    let (lib, events) = FontLibrary::build(&[f, def("g", path("fonts/symbols.ttf"), &[])], &[], |s| lookup(&st, s));
    assert!(events.is_empty());
    assert_eq!((lib.bold_of(FontId(0)), lib.italic_of(FontId(0))), (None, Some(FontId(1))));
}

#[test]
fn general_fallbacks_are_by_name_in_order_and_unknown_names_are_reported_last() {
    let st = store();
    let defs = [def("body", path("fonts/body.ttf"), &["nope"]), def("symbols", path("fonts/symbols.ttf"), &[]), def("kana", embedded("kana"), &[])];
    let (lib, events) = FontLibrary::build(&defs, &names(&["kana", "gone", "symbols"]), |s| lookup(&st, s));
    assert_eq!(
        events,
        vec![
            LoadEvent::UnknownFallback { font: "body".into(), fallback: "nope".into() },
            LoadEvent::UnknownGeneralFallback { name: "gone".into() },
        ],
        "the fallbacks of the definitions come before the general list"
    );
    assert_eq!(lib.fonts().general_fallbacks(), &[lib.id("kana").unwrap(), lib.id("symbols").unwrap()]);
    assert_eq!(lib.fonts().resolve(lib.id("body").unwrap(), 'x').map(|x| x.0), lib.id("symbols"), "a character no own font has comes from the general list");
}

#[test]
fn nothing_to_load_is_an_empty_library_and_the_fonts_can_be_taken_out() {
    let (lib, events) = FontLibrary::build(&[], &[], |_| None);
    assert!(events.is_empty() && lib.is_empty());
    let st = store();
    let (lib, _) = FontLibrary::build(&[def("body", path("fonts/body.ttf"), &[])], &[], |s| lookup(&st, s));
    let fonts = lib.into_fonts();
    assert_eq!(fonts.len(), 1);
}

#[test]
fn every_event_reads_as_a_sentence_naming_what_it_is_about() {
    let events = [
        LoadEvent::DuplicateId { id: "body".into() },
        LoadEvent::SourceMissing { id: "body".into() },
        LoadEvent::BadFont { id: "body".into(), error: FontError::Truncated },
        LoadEvent::UnknownFallback { font: "body".into(), fallback: "sym".into() },
        LoadEvent::UnknownPartner { font: "body".into(), partner: "bd".into() },
        LoadEvent::UnknownGeneralFallback { name: "gen".into() },
    ];
    let texts: Vec<String> = events.iter().map(|e| e.to_string()).collect();
    for (t, needle) in texts.iter().zip(["body", "body", "truncated", "sym", "bd", "gen"]) {
        assert!(t.contains(needle), "{t:?} should mention {needle:?}");
    }
    assert!(texts[0].contains("twice") && texts[1].contains("not found") && texts[3].contains("fallback") && texts[4].contains("partner"));
}
