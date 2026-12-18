// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text.md, section "styles.rs"
// ============================================================================
//! Style sheets and the resolution of spans: what a style changes, what it leaves, and every way a name or a number can be wrong.

mod synth;

use mid_text::{Align, FontDef, FontId, FontLibrary, FontSource, Look, Span, SpanDef, StyleDef, StyleEvent, StyleSheet, TextStyle};
use synth::*;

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

// body (id 0) with bold and italic partners, body_bold (1) with an italic partner of its own, body_italic (2), mono (3) with no partners.
fn lib() -> FontLibrary {
    let path = |p: &str| FontSource::Path(p.to_string());
    let defs = [
        FontDef { bold: Some("body_bold".to_string()), italic: Some("body_italic".to_string()), ..FontDef::new("body", path("body")) },
        FontDef { italic: Some("body_italic".to_string()), ..FontDef::new("body_bold", path("body_bold")) },
        FontDef::new("body_italic", path("body_italic")),
        FontDef::new("mono", path("mono")),
    ];
    let (lib, events) = FontLibrary::build(&defs, &[], |_| Some(bytes_of("ab")));
    assert!(events.is_empty(), "{events:?}");
    lib
}

const BASE: Look = Look::new(0x1122_33FF);

fn base() -> TextStyle {
    TextStyle::new(FontId(0), 16.0)
}

fn resolve(sheet: &StyleSheet, lib: &FontLibrary, spans: &[SpanDef]) -> (Vec<Span>, Vec<StyleEvent>) {
    sheet.resolve(lib, base(), BASE, spans)
}

fn sheet(defs: &[StyleDef]) -> (StyleSheet, FontLibrary) {
    let l = lib();
    let (s, events) = StyleSheet::build(defs, &l);
    assert!(events.is_empty(), "{events:?}");
    (s, l)
}

fn def(id: &str) -> StyleDef {
    StyleDef::new(id)
}

#[test]
fn a_span_with_no_style_and_a_style_that_changes_nothing_take_the_text_as_it_is() {
    let (s, l) = sheet(&[def("plain")]);
    let (out, ev) = resolve(&s, &l, &[SpanDef::new("a"), SpanDef::new("b").style("plain")]);
    assert!(ev.is_empty());
    assert_eq!(out, vec![Span::new("a", base(), BASE), Span::new("b", base(), BASE)]);
}

#[test]
fn a_style_changes_only_what_it_says() {
    let (s, l) = sheet(&[
        StyleDef { color: Some(0xFF00_00FF), ..def("red") },
        StyleDef { font: Some("mono".to_string()), ..def("code") },
        StyleDef { size: Some(24.0), ..def("big") },
        StyleDef { scale: Some(0.5), ..def("small") },
        StyleDef { highlight: Some(0x0000_0080), ..def("mark") },
    ]);
    let get = |name: &str| resolve(&s, &l, &[SpanDef::new("x").style(name)]).0.remove(0);
    let red = get("red");
    assert_eq!((red.style, red.look), (base(), Look { color: 0xFF00_00FF, ..BASE }));
    let code = get("code");
    assert_eq!((code.style, code.look), (TextStyle::new(FontId(3), 16.0), BASE));
    assert_eq!(get("big").style, TextStyle::new(FontId(0), 24.0));
    assert_eq!(get("small").style, TextStyle::new(FontId(0), 8.0));
    let mark = get("mark");
    assert_eq!((mark.style, mark.look), (base(), Look { highlight: Some(0x0000_0080), ..BASE }));
}

#[test]
fn underline_and_strike_are_added_to_the_text_s_own_and_never_taken_away() {
    let (s, l) = sheet(&[StyleDef { underline: true, ..def("u") }, StyleDef { strike: true, ..def("s") }, def("none")]);
    let underlined = Look { underline: true, ..BASE };
    let one = |name: &str, look: Look| s.resolve(&l, base(), look, &[SpanDef::new("x").style(name)]).0.remove(0).look;
    assert_eq!(one("u", BASE), underlined);
    assert_eq!(one("s", BASE), Look { strike: true, ..BASE });
    assert_eq!(one("u", Look { strike: true, ..BASE }), Look { underline: true, strike: true, ..BASE });
    assert_eq!(one("none", underlined), underlined, "a style that says nothing keeps the text's underline");
    let highlighted = Look { highlight: Some(1), ..BASE };
    assert_eq!(one("u", highlighted).highlight, Some(1), "a style without a highlight keeps the text's");
}

#[test]
fn size_in_pixels_beats_scale_and_scale_multiplies_the_text_s_size() {
    let l = lib();
    let (s, events) = StyleSheet::build(&[StyleDef { size: Some(30.0), scale: Some(2.0), ..def("both") }, StyleDef { scale: Some(1.5), ..def("grow") }], &l);
    assert_eq!(events, vec![StyleEvent::SizeAndScale { style: "both".to_string() }]);
    let (out, _) = s.resolve(&l, TextStyle::new(FontId(0), 10.0), BASE, &[SpanDef::new("a").style("both"), SpanDef::new("b").style("grow")]);
    assert_eq!((out[0].style.size, out[1].style.size), (30.0, 15.0));
}

#[test]
fn bold_and_italic_take_the_partner_of_the_spans_font_in_that_order() {
    let (s, l) = sheet(&[
        StyleDef { bold: true, ..def("b") },
        StyleDef { italic: true, ..def("i") },
        StyleDef { bold: true, italic: true, ..def("bi") },
        StyleDef { font: Some("mono".to_string()), bold: true, ..def("mono_b") },
    ]);
    let font = |name: &str| resolve(&s, &l, &[SpanDef::new("x").style(name)]);
    assert_eq!(font("b").0[0].style.font, FontId(1));
    assert_eq!(font("i").0[0].style.font, FontId(2));
    // Bold, then the italic partner of the bold font, which has one of its own.
    assert_eq!(font("bi").0[0].style.font, FontId(2));
    let (out, ev) = font("mono_b");
    assert_eq!(out[0].style.font, FontId(3), "mono has no bold partner and keeps its font");
    assert_eq!(ev, vec![StyleEvent::NoPartner { style: "mono_b".to_string(), wanted: "bold" }]);
}

#[test]
fn bold_then_italic_where_the_bold_font_has_no_italic_keeps_the_bold_font_and_says_so() {
    let l = lib();
    let defs = [FontDef { bold: Some("b".to_string()), ..FontDef::new("a", FontSource::Path("a".to_string())) }, FontDef::new("b", FontSource::Path("b".to_string()))];
    let (lib2, events) = FontLibrary::build(&defs, &[], |_| Some(bytes_of("ab")));
    assert!(events.is_empty());
    let (s, ev) = StyleSheet::build(&[StyleDef { bold: true, italic: true, ..def("bi") }], &l);
    assert!(ev.is_empty());
    let (out, ev) = s.resolve(&lib2, TextStyle::new(FontId(0), 10.0), BASE, &[SpanDef::new("x").style("bi")]);
    assert_eq!(out[0].style.font, FontId(1));
    assert_eq!(ev, vec![StyleEvent::NoPartner { style: "bi".to_string(), wanted: "italic" }]);
}

#[test]
fn a_style_that_gives_a_font_and_a_partner_applies_the_partner_to_that_font() {
    let (s, l) = sheet(&[StyleDef { font: Some("body_bold".to_string()), italic: true, ..def("x") }]);
    let (out, ev) = resolve(&s, &l, &[SpanDef::new("a").style("x")]);
    assert!(ev.is_empty());
    assert_eq!(out[0].style.font, FontId(2));
}

#[test]
fn an_unknown_style_is_reported_once_and_the_span_takes_the_text_s_own() {
    let (s, l) = sheet(&[def("a")]);
    let (out, ev) = resolve(&s, &l, &[SpanDef::new("1").style("nope"), SpanDef::new("2").style("nope"), SpanDef::new("3").style("other")]);
    assert_eq!(ev, vec![StyleEvent::UnknownStyle { name: "nope".to_string() }, StyleEvent::UnknownStyle { name: "other".to_string() }]);
    assert!(out.iter().all(|sp| sp.style == base() && sp.look == BASE));
}

#[test]
fn a_missing_partner_is_reported_once_however_many_spans_use_the_style() {
    let (s, l) = sheet(&[StyleDef { font: Some("mono".to_string()), bold: true, ..def("mb") }]);
    let spans: Vec<SpanDef> = (0..5).map(|_| SpanDef::new("x").style("mb")).collect();
    let (out, ev) = resolve(&s, &l, &spans);
    assert_eq!(out.len(), 5);
    assert_eq!(ev.len(), 1);
}

#[test]
fn text_and_order_are_kept_and_the_builder_names_a_style() {
    let (s, l) = sheet(&[def("k")]);
    let spans = [SpanDef::new("Press "), SpanDef::new("Play").style("k"), SpanDef::new("")];
    assert_eq!((spans[0].style.clone(), spans[1].style.clone()), (None, Some("k".to_string())));
    let (out, _) = resolve(&s, &l, &spans);
    let texts: Vec<&str> = out.iter().map(|o| o.text.as_str()).collect();
    assert_eq!(texts, ["Press ", "Play", ""]);
    assert_eq!(resolve(&s, &l, &[]).0.len(), 0);
}

#[test]
fn building_reports_a_second_style_with_one_id_and_keeps_the_first() {
    let l = lib();
    let (s, ev) = StyleSheet::build(&[StyleDef { color: Some(1), ..def("a") }, StyleDef { color: Some(2), ..def("a") }, def("b")], &l);
    assert_eq!(ev, vec![StyleEvent::DuplicateStyle { id: "a".to_string() }]);
    assert_eq!((s.len(), s.is_empty(), s.contains("a"), s.contains("b"), s.contains("c")), (2, false, true, true, false));
    let (out, _) = s.resolve(&l, base(), BASE, &[SpanDef::new("x").style("a")]);
    assert_eq!(out[0].look.color, 1);
    assert!(StyleSheet::default().is_empty());
}

#[test]
fn building_reports_an_unknown_font_and_the_style_keeps_the_text_s_font() {
    let l = lib();
    let (s, ev) = StyleSheet::build(&[StyleDef { font: Some("ghost".to_string()), color: Some(5), ..def("a") }], &l);
    assert_eq!(ev, vec![StyleEvent::UnknownFont { style: "a".to_string(), font: "ghost".to_string() }]);
    let (out, _) = s.resolve(&l, base(), BASE, &[SpanDef::new("x").style("a")]);
    assert_eq!((out[0].style.font, out[0].look.color), (FontId(0), 5));
}

#[test]
fn building_ignores_a_size_or_scale_that_is_not_a_positive_number() {
    let l = lib();
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let (s, ev) = StyleSheet::build(&[StyleDef { size: Some(bad), ..def("a") }, StyleDef { scale: Some(bad), ..def("b") }], &l);
        assert_eq!(ev, vec![StyleEvent::BadSize { style: "a".to_string(), field: "size" }, StyleEvent::BadSize { style: "b".to_string(), field: "scale" }], "{bad}");
        let (out, _) = s.resolve(&l, base(), BASE, &[SpanDef::new("x").style("a"), SpanDef::new("y").style("b")]);
        assert!(out.iter().all(|o| o.style.size == 16.0), "{bad}");
    }
    // A bad size next to a good scale leaves the scale, and no conflict is reported.
    let (s, ev) = StyleSheet::build(&[StyleDef { size: Some(f32::NAN), scale: Some(2.0), ..def("a") }], &l);
    assert_eq!(ev, vec![StyleEvent::BadSize { style: "a".to_string(), field: "size" }]);
    assert_eq!(s.resolve(&l, base(), BASE, &[SpanDef::new("x").style("a")]).0[0].style.size, 32.0);
}

#[test]
fn every_event_says_the_style_and_what_it_is_about() {
    let all = [
        (StyleEvent::DuplicateStyle { id: "a".to_string() }, vec!["'a'", "twice"]),
        (StyleEvent::UnknownFont { style: "a".to_string(), font: "f".to_string() }, vec!["'a'", "'f'", "not loaded"]),
        (StyleEvent::BadSize { style: "a".to_string(), field: "scale" }, vec!["'a'", "'scale'", "positive"]),
        (StyleEvent::SizeAndScale { style: "a".to_string() }, vec!["'a'", "'size'", "'scale'"]),
        (StyleEvent::UnknownStyle { name: "n".to_string() }, vec!["'n'", "no style"]),
        (StyleEvent::NoPartner { style: "a".to_string(), wanted: "italic" }, vec!["'a'", "italic", "partner"]),
    ];
    for (event, words) in all {
        let text = event.to_string();
        for w in words {
            assert!(text.contains(w), "'{text}' lacks '{w}'");
        }
    }
}

#[test]
fn alignment_is_two_fractions_that_default_to_the_start() {
    assert_eq!((Align::START.h, Align::START.v), (0.0, 0.0));
    assert_eq!((Align::CENTER.h, Align::CENTER.v), (0.5, 0.5));
    assert_eq!(Align::default(), Align::START);
    assert_eq!(Align::new(0.25, 0.75), Align { h: 0.25, v: 0.75 });
}

#[test]
fn clamping_holds_each_fraction_to_zero_and_one_and_makes_a_nan_zero() {
    assert_eq!(Align::new(0.3, 0.9).clamped(), Align::new(0.3, 0.9), "a fraction in range is kept");
    assert_eq!(Align::new(0.0, 1.0).clamped(), Align::new(0.0, 1.0), "and so are the ends");
    assert_eq!(Align::new(1.5, 7.0).clamped(), Align::new(1.0, 1.0));
    assert_eq!(Align::new(-0.5, -9.0).clamped(), Align::new(0.0, 0.0));
    assert_eq!(Align::new(f32::NAN, 0.5).clamped(), Align::new(0.0, 0.5), "each axis on its own");
    assert_eq!(Align::new(0.5, f32::NAN).clamped(), Align::new(0.5, 0.0));
    assert_eq!(Align::new(f32::INFINITY, f32::NEG_INFINITY).clamped(), Align::new(1.0, 0.0));
}
