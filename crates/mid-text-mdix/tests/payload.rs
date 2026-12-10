// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "raw.rs"
// ============================================================================
//! The rule for the exact bytes of a raw block, from the range DixScript gives and the size the block declares.

use mid_text_mdix::{raw_payload, PayloadError};

#[test]
fn without_a_size_one_closing_line_break_is_taken_off() {
    assert_eq!(raw_payload(b"abc\n", None), Ok(&b"abc"[..]));
    assert_eq!(raw_payload(b"abc\r\n", None), Ok(&b"abc"[..]));
    assert_eq!(raw_payload(b"abc", None), Ok(&b"abc"[..]));
    // Only one is taken: a payload that ends in a line break of its own keeps it.
    assert_eq!(raw_payload(b"abc\n\n", None), Ok(&b"abc\n"[..]));
    assert_eq!(raw_payload(b"\n", None), Ok(&b""[..]));
    assert_eq!(raw_payload(b"", None), Ok(&b""[..]));
    // A lone carriage return is a byte, not a line break.
    assert_eq!(raw_payload(b"abc\r", None), Ok(&b"abc\r"[..]));
}

#[test]
fn with_a_size_the_payload_is_exactly_that_long_and_may_end_in_anything() {
    assert_eq!(raw_payload(b"abc\n", Some(3)), Ok(&b"abc"[..]));
    assert_eq!(raw_payload(b"abc\r\n", Some(3)), Ok(&b"abc"[..]));
    assert_eq!(raw_payload(b"abc", Some(3)), Ok(&b"abc"[..]));
    // The size is what lets a payload end in a line break and come out whole.
    assert_eq!(raw_payload(b"ab\n\n", Some(3)), Ok(&b"ab\n"[..]));
    assert_eq!(raw_payload(b"ab\r\n\r\n", Some(4)), Ok(&b"ab\r\n"[..]));
    assert_eq!(raw_payload(b"\n", Some(0)), Ok(&b""[..]));
    assert_eq!(raw_payload(b"", Some(0)), Ok(&b""[..]));
}

#[test]
fn a_range_shorter_than_the_size_is_an_error() {
    assert_eq!(raw_payload(b"ab\n", Some(4)), Err(PayloadError::TooShort { declared: 4, found: 3 }));
    assert_eq!(raw_payload(b"", Some(1)), Err(PayloadError::TooShort { declared: 1, found: 0 }));
    assert_eq!(raw_payload(b"abc", Some(u64::MAX)), Err(PayloadError::TooShort { declared: u64::MAX, found: 3 }));
}

#[test]
fn a_range_with_more_than_a_line_break_past_the_size_is_an_error() {
    assert_eq!(raw_payload(b"abxx", Some(2)), Err(PayloadError::TooLong { declared: 2, found: 4 }));
    assert_eq!(raw_payload(b"ab\nxx", Some(2)), Err(PayloadError::TooLong { declared: 2, found: 5 }));
    assert_eq!(raw_payload(b"ab\n\n", Some(2)), Err(PayloadError::TooLong { declared: 2, found: 4 }));
    assert_eq!(raw_payload(b"ab\r", Some(2)), Err(PayloadError::TooLong { declared: 2, found: 3 }));
    assert_eq!(raw_payload(b"ab\r\n\n", Some(2)), Err(PayloadError::TooLong { declared: 2, found: 5 }));
}

#[test]
fn the_errors_say_the_declared_size_and_what_was_found() {
    let short = PayloadError::TooShort { declared: 10, found: 4 }.to_string();
    assert!(short.contains("10") && short.contains('4'), "{short}");
    let long = PayloadError::TooLong { declared: 10, found: 40 }.to_string();
    assert!(long.contains("10") && long.contains("40"), "{long}");
    let boxed: Box<dyn std::error::Error> = Box::new(PayloadError::TooShort { declared: 1, found: 0 });
    assert!(!boxed.to_string().is_empty());
}
