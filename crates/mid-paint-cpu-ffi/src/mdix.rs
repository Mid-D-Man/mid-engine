// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-paint-cpu-ffi.md, section "mdix.rs"
// ============================================================================
//! The load of a `.mdix` fonts file into a text handle, for a host that has the file's text and its own way to the bytes of each font.
//!
//! [`load_font_file`] is the whole of it as a Rust function over a [`FontFile`] (feature `mdix-core`, no DixScript). `mid_cpu_text_load_fonts`
//! (feature `mdix`) reads the text with DixScript and calls it, asking the host for the bytes of every source through a callback, as
//! `FontFile::load_with` does.

use mid_text::FontSource;
use mid_text_mdix::{source_path_stays_beside, FontFile};

use crate::MidCpuText;

/// What a load of a fonts file did, as plain numbers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MidCpuFontsReport {
    /// Definitions the reader took from the file's `fonts` list (whether or not their fonts loaded).
    pub listed: u32,
    /// Fonts now in the handle. Ids are 0 to this minus 1, in the order of the file; the first font that loaded is 0.
    pub loaded: u32,
    /// Lines in the messages, one for everything that was left out or could not be done.
    pub events: u32,
    /// The length in bytes of the whole message text (lines joined with `\n`), which can exceed the room given.
    pub messages_len: usize,
}

/// What [`load_font_file`] made.
#[derive(Debug, PartialEq, Eq)]
pub struct Adopted {
    /// `MID_CPU_OK`, or `MID_CPU_NO_FONTS` when no font loaded (the handle is then as it was).
    pub code: i32,
    /// Definitions read from the file.
    pub listed: u32,
    /// Fonts in the handle after the call (0 when none loaded and the handle was left alone).
    pub loaded: u32,
    /// What was left out or failed, one line each: what the reader left out, sources the rule refused, then what could not load.
    pub messages: Vec<String>,
}

// What the host is asked for: the path as written, or the block id.
fn name_of(source: &FontSource) -> &str {
    match source {
        FontSource::Path(p) => p,
        FontSource::Embedded(b) => b,
    }
}

/// Loads the fonts of `file` with the bytes `bytes` gives for each source name, and, if at least one font loaded, makes them the handle's
/// whole set of fonts (with the fallback lists and general fallbacks the file gave) and empties its glyph cache. When no font loaded the
/// handle is not touched, so a host can go on with the fonts it had.
///
/// `bytes` is asked once for each definition, in the order of the file, except a definition whose id is already taken, with the path as
/// written or the block id of a `source_raw`. A path that leaves the file's directory (`..`, an absolute path) is refused here with a
/// message and `bytes` is not asked for it, since `load_with` hands the path over as written.
pub fn load_font_file(text: &mut MidCpuText, file: FontFile, mut bytes: impl FnMut(&str) -> Option<Vec<u8>>) -> Adopted {
    let listed = file.defs().len() as u32;
    let mut refused: Vec<String> = Vec::new();
    let load = file.load_with(|source| {
        if let FontSource::Path(p) = source {
            if !source_path_stays_beside(p) {
                refused.push(format!("font source '{p}' is not beside the fonts file; it was not asked for"));
                return None;
            }
        }
        bytes(name_of(source))
    });
    let mut messages: Vec<String> = load.read_events.iter().map(ToString::to_string).collect();
    messages.extend(refused);
    messages.extend(load.load_events.iter().map(ToString::to_string));
    let loaded = load.library.len() as u32;
    if load.library.is_empty() {
        let why = if messages.is_empty() { "the file lists no fonts".to_string() } else { "no font could be loaded".to_string() };
        messages.push(why);
        return Adopted { code: crate::MID_CPU_NO_FONTS, listed, loaded: 0, messages };
    }
    text.ctx.replace_fonts(load.library.into_fonts());
    Adopted { code: crate::MID_CPU_OK, listed, loaded, messages }
}

#[cfg(feature = "mdix")]
mod entry {
    use std::ffi::{c_char, c_void, CString};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use mid_text_mdix::fonts_from_str;

    use super::{load_font_file, MidCpuFontsReport};
    use crate::{too_big, MidCpuText, MID_CPU_BAD_ARGUMENT, MID_CPU_BAD_FONTS_SOURCE, MID_CPU_PANIC};

    /// The host's way to a font's bytes: `name` is the path as written in the file (a plain file name beside it) or the block id of a
    /// `source_raw`, NUL-terminated. Return a pointer to the bytes and write their count to `out_len`, or return NULL for no bytes. The
    /// bytes are copied before the next call, so they need to stay valid only until the callback is called again or the load returns.
    pub type MidCpuFontBytes = unsafe extern "C" fn(user: *mut c_void, name: *const c_char, out_len: *mut usize) -> *const u8;

    // Writes `lines` joined with '\n' into the caller's buffer, cut at a character boundary, with a closing NUL when there is room for one.
    // Returns the length of the whole text.
    fn write_messages(lines: &[String], out: *mut u8, cap: usize) -> usize {
        let whole = lines.join("\n");
        if !out.is_null() && cap > 0 {
            let mut n = whole.len().min(cap - 1);
            while !whole.is_char_boundary(n) {
                n -= 1;
            }
            // SAFETY: `out` is writable for `cap` bytes by the contract, and `n + 1 <= cap`.
            unsafe {
                std::ptr::copy_nonoverlapping(whole.as_ptr(), out, n);
                out.add(n).write(0);
            }
        }
        whole.len()
    }

    fn report(out: *mut MidCpuFontsReport, r: MidCpuFontsReport) {
        if !out.is_null() {
            // SAFETY: `out` is writable for one report by the contract.
            unsafe { out.write(r) };
        }
    }

    /// Reads the `fonts::` list of a `.mdix` text and loads the fonts, asking the host for each font's bytes with `bytes`. When at least
    /// one font loads they replace every font of the handle (ids start again at 0, in the order of the file, with the fallback lists and
    /// the general fallbacks the file gave) and the glyph cache is emptied. The first font that loads is 0.
    ///
    /// What was left out comes back as lines in `out_messages` (`messages_cap` bytes, NUL-terminated, cut at a character boundary; NULL or 0
    /// for none) and as counts in `out_report` (NULL allowed). A line can be a bad record, a path outside the file's directory (not asked
    /// for), a font the host had no bytes for, or bytes that are not a font. Returns `MID_CPU_OK` when at least one font loaded,
    /// `MID_CPU_BAD_FONTS_SOURCE` when the text is not UTF-8 or DixScript refused it, `MID_CPU_NO_FONTS` when nothing loaded, and
    /// `MID_CPU_BAD_ARGUMENT` for a NULL handle, callback or text (with a length above zero). On every code but OK the handle is as it was,
    /// and the report and the messages are still written.
    ///
    /// # Safety
    /// `text` must be a live handle, `source` readable for `source_len` bytes, `bytes` a function that honours its contract with `user`,
    /// `out_report` NULL or writable for one report, `out_messages` NULL or writable for `messages_cap` bytes.
    #[no_mangle]
    pub unsafe extern "C" fn mid_cpu_text_load_fonts(
        text: *mut MidCpuText,
        source: *const u8,
        source_len: usize,
        bytes: Option<MidCpuFontBytes>,
        user: *mut c_void,
        out_report: *mut MidCpuFontsReport,
        out_messages: *mut u8,
        messages_cap: usize,
    ) -> i32 {
        let run = || -> i32 {
            let Some(bytes) = bytes else {
                return MID_CPU_BAD_ARGUMENT;
            };
            if text.is_null() || (source.is_null() && source_len > 0) || too_big(source_len, 1) {
                return MID_CPU_BAD_ARGUMENT;
            }
            // SAFETY: `source` is readable for `source_len` bytes by the contract; a zero length gives an empty slice.
            let raw: &[u8] = if source_len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(source, source_len) } };
            let refused = |why: String, out_report: *mut MidCpuFontsReport| {
                let lines = [why];
                let len = write_messages(&lines, out_messages, messages_cap);
                report(out_report, MidCpuFontsReport { listed: 0, loaded: 0, events: 1, messages_len: len });
                MID_CPU_BAD_FONTS_SOURCE
            };
            let Ok(src) = std::str::from_utf8(raw) else {
                return refused("the fonts file is not UTF-8".to_string(), out_report);
            };
            let file = match fonts_from_str(src) {
                Ok(f) => f,
                Err(e) => return refused(e.to_string(), out_report),
            };
            let mut ask = |name: &str| -> Option<Vec<u8>> {
                // A name with a NUL inside cannot be handed to C as a string: no bytes.
                let c = CString::new(name).ok()?;
                let mut len = 0usize;
                // SAFETY: the callback honours its contract by the contract of this function.
                let p = unsafe { bytes(user, c.as_ptr(), &mut len) };
                if p.is_null() || too_big(len, 1) {
                    return None;
                }
                // SAFETY: the callback gave `len` readable bytes at `p`, valid until it is called again.
                Some(if len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(p, len) }.to_vec() })
            };
            // SAFETY: `text` is a live handle by the contract.
            let done = load_font_file(unsafe { &mut *text }, file, &mut ask);
            let len = write_messages(&done.messages, out_messages, messages_cap);
            report(out_report, MidCpuFontsReport { listed: done.listed, loaded: done.loaded, events: done.messages.len() as u32, messages_len: len });
            done.code
        };
        catch_unwind(AssertUnwindSafe(run)).unwrap_or(MID_CPU_PANIC)
    }

    #[cfg(test)]
    mod tests {
        use super::write_messages;

        fn lines(items: &[&str]) -> Vec<String> {
            items.iter().map(|s| s.to_string()).collect()
        }

        #[test]
        fn the_lines_are_joined_with_a_newline_and_closed_with_a_nul() {
            let mut buf = [0xAAu8; 16];
            assert_eq!(write_messages(&lines(&["ab", "cd"]), buf.as_mut_ptr(), buf.len()), 5);
            assert_eq!(&buf[..6], b"ab\ncd\0");
            assert_eq!(buf[6], 0xAA, "nothing past the NUL is touched");
        }

        #[test]
        fn a_short_buffer_gets_what_fits_and_the_whole_length_is_still_returned() {
            let mut buf = [0xAAu8; 4];
            assert_eq!(write_messages(&lines(&["ab", "cd"]), buf.as_mut_ptr(), 4), 5);
            assert_eq!(&buf, b"ab\n\0");
            let mut one = [0xAAu8; 2];
            assert_eq!(write_messages(&lines(&["ab"]), one.as_mut_ptr(), 1), 2);
            assert_eq!(one, [0, 0xAA], "a buffer of one byte holds only the NUL");
        }

        #[test]
        fn the_cut_never_splits_a_character() {
            // "aé" is 61 C3 A9: room for 2 bytes before the NUL would end inside the é.
            let mut buf = [0xAAu8; 3];
            assert_eq!(write_messages(&lines(&["a\u{e9}"]), buf.as_mut_ptr(), 3), 3);
            assert_eq!(&buf, b"a\0\xAA");
            let mut wide = [0xAAu8; 4];
            assert_eq!(write_messages(&lines(&["a\u{e9}"]), wide.as_mut_ptr(), 4), 3);
            assert_eq!(&wide, b"a\xC3\xA9\0");
        }

        #[test]
        fn no_buffer_or_no_room_writes_nothing_and_still_returns_the_length() {
            assert_eq!(write_messages(&lines(&["abc"]), std::ptr::null_mut(), 10), 3);
            let mut buf = [0xAAu8; 2];
            assert_eq!(write_messages(&lines(&["abc"]), buf.as_mut_ptr(), 0), 3);
            assert_eq!(buf, [0xAA, 0xAA]);
            assert_eq!(write_messages(&[], std::ptr::null_mut(), 0), 0);
        }
    }
}

#[cfg(feature = "mdix")]
pub use entry::{mid_cpu_text_load_fonts, MidCpuFontBytes};
