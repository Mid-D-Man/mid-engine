// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu-ffi.md, section "mdix.rs"
// ============================================================================
#![cfg(feature = "mdix")]
//! `mid_cpu_text_load_fonts` as a C host calls it: the text of a `.mdix` file, a callback for the bytes, a report and a message buffer.
//! The file is the one the Android host ships, read by the real DixScript reader, and the fonts are the bundled DejaVu files.

use std::ffi::{c_char, c_void, CStr};
use std::ptr::{null, null_mut};

use mid_paint_cpu_ffi::*;

const FONTS_MDIX: &str = include_str!("../../../apps/editor-android/assets/fonts/fonts.mdix");
const SANS: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans.ttf");
const BOLD: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans-Bold.ttf");
const OBLIQUE: &[u8] = include_bytes!("../../../apps/editor-android/assets/fonts/DejaVuSans-Oblique.ttf");

// The host's side: it keeps ONE buffer and overwrites it on every call, which the contract allows (the bytes are copied before the next call).
struct Host {
    asked: Vec<String>,
    refuse: Vec<&'static str>,
    buffer: Vec<u8>,
}

impl Host {
    fn new() -> Host {
        Host { asked: Vec::new(), refuse: Vec::new(), buffer: Vec::new() }
    }
}

unsafe extern "C" fn bytes_cb(user: *mut c_void, name: *const c_char, out_len: *mut usize) -> *const u8 {
    let host = &mut *(user as *mut Host);
    let name = CStr::from_ptr(name).to_str().unwrap().to_string();
    host.asked.push(name.clone());
    if host.refuse.contains(&name.as_str()) {
        return null();
    }
    let data = match name.as_str() {
        "DejaVuSans.ttf" => SANS,
        "DejaVuSans-Bold.ttf" => BOLD,
        "DejaVuSans-Oblique.ttf" => OBLIQUE,
        _ => return null(),
    };
    host.buffer.clear();
    host.buffer.extend_from_slice(data);
    out_len.write(host.buffer.len());
    host.buffer.as_ptr()
}

struct Out {
    code: i32,
    report: MidCpuFontsReport,
    messages: String,
}

fn load(t: *mut MidCpuText, source: &[u8], host: &mut Host, cap: usize) -> Out {
    let mut report = MidCpuFontsReport { listed: 77, loaded: 77, events: 77, messages_len: 77 };
    let mut buf = vec![0xAAu8; cap.max(1)];
    let code = unsafe {
        mid_cpu_text_load_fonts(
            t,
            if source.is_empty() { null() } else { source.as_ptr() },
            source.len(),
            Some(bytes_cb),
            host as *mut Host as *mut c_void,
            &mut report,
            if cap == 0 { null_mut() } else { buf.as_mut_ptr() },
            cap,
        )
    };
    let messages = if cap == 0 { String::new() } else { CStr::from_bytes_until_nul(&buf).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default() };
    Out { code, report, messages }
}

fn handle_with(fonts: &[&[u8]]) -> *mut MidCpuText {
    let t = mid_cpu_text_new(0);
    for f in fonts {
        assert_eq!(unsafe { mid_cpu_text_add_font(t, f.as_ptr(), f.len(), null_mut()) }, MID_CPU_OK);
    }
    t
}

fn width(t: *mut MidCpuText, s: &str, font: u32) -> f32 {
    let mut w = -1.0f32;
    assert_eq!(unsafe { mid_cpu_text_measure(t, s.as_ptr(), s.len(), 16.0, font, &mut w) }, MID_CPU_OK);
    w
}

#[test]
fn the_shipped_fonts_file_loads_all_three_fonts_in_file_order_with_no_messages() {
    let t = handle_with(&[]);
    let mut host = Host::new();
    let out = load(t, FONTS_MDIX.as_bytes(), &mut host, 256);
    assert_eq!(out.code, MID_CPU_OK, "{}", out.messages);
    assert_eq!(out.report, MidCpuFontsReport { listed: 3, loaded: 3, events: 0, messages_len: 0 });
    assert_eq!(out.messages, "");
    assert_eq!(host.asked, ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"], "file order, the path as written");
    let oracle = handle_with(&[SANS, BOLD, OBLIQUE]);
    for (s, f) in [("Engine text", 0), ("Engine text", 1), ("Engine text", 2), ("Hamburgefonstiv", 1)] {
        assert_eq!(width(t, s, f), width(oracle, s, f), "{s:?} in font {f}");
    }
    assert_ne!(width(t, "Engine text", 0), width(t, "Engine text", 1), "regular and bold are different fonts");
    unsafe {
        mid_cpu_text_free(t);
        mid_cpu_text_free(oracle);
    }
}

#[test]
fn a_load_replaces_the_fonts_the_handle_had() {
    let t = handle_with(&[BOLD]);
    let bold_first = width(t, "Engine text", 0);
    let out = load(t, FONTS_MDIX.as_bytes(), &mut Host::new(), 0);
    assert_eq!((out.code, out.report.loaded), (MID_CPU_OK, 3));
    assert_ne!(width(t, "Engine text", 0), bold_first, "font 0 is the file's regular font now");
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn a_font_the_host_has_no_bytes_for_is_a_message_and_the_rest_load() {
    let t = handle_with(&[]);
    let mut host = Host::new();
    host.refuse.push("DejaVuSans-Bold.ttf");
    let out = load(t, FONTS_MDIX.as_bytes(), &mut host, 512);
    assert_eq!((out.code, out.report.listed, out.report.loaded, out.report.events), (MID_CPU_OK, 3, 2, out.messages.lines().count() as u32));
    assert!(out.messages.contains("'ui_bold'"), "{}", out.messages);
    assert_eq!(out.report.messages_len, out.messages.len());
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn a_short_message_buffer_is_cut_with_a_nul_and_the_report_has_the_whole_length() {
    let t = handle_with(&[]);
    let mut host = Host::new();
    host.refuse.push("DejaVuSans-Bold.ttf");
    let whole = load(t, FONTS_MDIX.as_bytes(), &mut host, 512).messages;
    assert!(whole.len() > 12);
    let cut = load(t, FONTS_MDIX.as_bytes(), &mut host, 12);
    assert_eq!(cut.messages, whole[..11], "11 bytes and the NUL");
    assert_eq!(cut.report.messages_len, whole.len(), "the length of the whole text");
    let none = load(t, FONTS_MDIX.as_bytes(), &mut host, 0);
    assert_eq!(none.report.messages_len, whole.len(), "no buffer is fine");
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn nothing_loading_is_no_fonts_and_leaves_the_handle_alone() {
    let t = handle_with(&[BOLD]);
    let before = width(t, "Engine text", 0);
    let mut host = Host::new();
    host.refuse.extend(["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"]);
    let out = load(t, FONTS_MDIX.as_bytes(), &mut host, 512);
    assert_eq!((out.code, out.report.listed, out.report.loaded), (MID_CPU_NO_FONTS, 3, 0));
    assert!(out.messages.contains("no font could be loaded"), "{}", out.messages);
    assert_eq!(width(t, "Engine text", 0), before);
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn text_dixscript_will_not_read_is_refused_with_its_own_code_and_a_message() {
    let t = handle_with(&[BOLD]);
    let before = width(t, "Engine text", 0);
    for src in [&b"this is not a mdix file"[..], &b""[..]] {
        let out = load(t, src, &mut Host::new(), 512);
        assert_eq!((out.code, out.report.loaded, out.report.events), (MID_CPU_BAD_FONTS_SOURCE, 0, 1), "{:?}", String::from_utf8_lossy(src));
        assert!(!out.messages.is_empty());
    }
    let not_utf8 = load(t, &[0xFF, 0xFE, b'a'], &mut Host::new(), 512);
    assert_eq!(not_utf8.code, MID_CPU_BAD_FONTS_SOURCE);
    assert!(not_utf8.messages.contains("UTF-8"), "{}", not_utf8.messages);
    assert_eq!(width(t, "Engine text", 0), before, "the handle is as it was");
    unsafe { mid_cpu_text_free(t) };
}

#[test]
fn null_arguments_are_bad_arguments() {
    let t = handle_with(&[]);
    let mut host = Host::new();
    let user = &mut host as *mut Host as *mut c_void;
    unsafe {
        let src = FONTS_MDIX.as_bytes();
        assert_eq!(mid_cpu_text_load_fonts(null_mut(), src.as_ptr(), src.len(), Some(bytes_cb), user, null_mut(), null_mut(), 0), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_load_fonts(t, src.as_ptr(), src.len(), None, user, null_mut(), null_mut(), 0), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_load_fonts(t, null(), 10, Some(bytes_cb), user, null_mut(), null_mut(), 0), MID_CPU_BAD_ARGUMENT);
        assert_eq!(mid_cpu_text_load_fonts(t, src.as_ptr(), usize::MAX, Some(bytes_cb), user, null_mut(), null_mut(), 0), MID_CPU_BAD_ARGUMENT);
        mid_cpu_text_free(t);
    }
    assert!(host.asked.is_empty(), "the host is not called for a bad argument");
}
