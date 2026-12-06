// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "ffi.rs"
// ============================================================================
//! The C API: a session handle used with a `mid_ecs` world handle. A host in
//! another language brings the transport and passes the text through.
//!
//! The call that runs a request and the call that reads its reply are
//! separate, so that asking for the reply's length, or giving a buffer that
//! is too small, never runs the request a second time.
//!
//! A program links this library alone: it carries `mid_ecs`'s C functions
//! with it.
#![allow(unsafe_code)]

use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use mid_ecs::ffi::{MidEcsStatus, MidEcsWorld};

use crate::jsonrpc::code;
use crate::session::{error_reply, Session};

/// A session and the text its last call produced.
pub struct MidRemoteSession {
    session: Session,
    reply: String,
}

fn guard(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(MidEcsStatus::InternalPanic as i32)
}

/// Keeps `text` as the reply and returns its length.
fn store(session: &mut MidRemoteSession, text: String) -> i32 {
    match i32::try_from(text.len()) {
        Ok(length) => {
            session.reply = text;
            length
        }
        // The request has run; only its answer is lost.
        Err(_) => MidEcsStatus::InvalidArgument as i32,
    }
}

/// A new session. Free it with [`mid_remote_session_free`].
#[no_mangle]
pub extern "C" fn mid_remote_session_new() -> *mut MidRemoteSession {
    Box::into_raw(Box::new(MidRemoteSession {
        session: Session::new(),
        reply: String::new(),
    }))
}

/// Frees a session. NULL is a no-op.
///
/// # Safety
/// `session` must be NULL or a handle from [`mid_remote_session_new`] that
/// has not been freed.
#[no_mangle]
pub unsafe extern "C" fn mid_remote_session_free(session: *mut MidRemoteSession) {
    if session.is_null() {
        return;
    }
    // SAFETY: the caller passes a live handle from `mid_remote_session_new`.
    drop(unsafe { Box::from_raw(session) });
}

/// Runs one message against `world` and keeps the reply. Returns the reply's
/// length in bytes without a NUL, 0 when there is nothing to send, or a
/// negative status: `NullPointer`, `InternalPanic`, or `InvalidArgument` for
/// a reply over 2 GiB (the message did run). A message that is not UTF-8 gets
/// a parse error reply, like one that is not JSON.
///
/// # Safety
/// `session` and `world` must be live handles, and `request` a NUL-terminated
/// string. No other thread may use `session` or `world` during the call.
#[no_mangle]
pub unsafe extern "C" fn mid_remote_session_handle(
    session: *mut MidRemoteSession,
    world: *mut MidEcsWorld,
    request: *const c_char,
) -> i32 {
    if session.is_null() || world.is_null() || request.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: both handles are live and not shared during the call.
        let (session, world) = unsafe { (&mut *session, &mut *world) };
        // SAFETY: `request` is NUL-terminated.
        let request = unsafe { CStr::from_ptr(request) };
        session.reply.clear();
        let reply = match request.to_str() {
            Ok(text) => session.session.handle(world.world_mut(), text),
            Err(_) => Some(error_reply(code::PARSE_ERROR, "not UTF-8".to_string())),
        };
        store(session, reply.unwrap_or_default())
    })
}

/// Looks at the session's watches and keeps their notifications as the reply,
/// one JSON object per line, each line ending in `\n`. Returns the length, 0
/// when nothing changed, or a negative status as
/// [`mid_remote_session_handle`] does.
///
/// # Safety
/// `session` and `world` must be live handles that no other thread is using.
#[no_mangle]
pub unsafe extern "C" fn mid_remote_session_poll(
    session: *mut MidRemoteSession,
    world: *const MidEcsWorld,
) -> i32 {
    if session.is_null() || world.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: both handles are live and not shared during the call.
        let (session, world) = unsafe { (&mut *session, &*world) };
        let mut text = String::new();
        for event in session.session.poll(world.world()) {
            text.push_str(&event);
            text.push('\n');
        }
        store(session, text)
    })
}

/// Copies the reply kept by the last [`mid_remote_session_handle`] or
/// [`mid_remote_session_poll`] into `out`, with a NUL. Returns its length
/// without the NUL, or `NullPointer`, or `BufferTooSmall` when `capacity` is
/// less than length + 1 (nothing is written). The reply is kept, so a second
/// call returns it again.
///
/// # Safety
/// `session` must be a live handle, and `out` valid for `capacity` bytes.
#[no_mangle]
pub unsafe extern "C" fn mid_remote_session_reply(
    session: *const MidRemoteSession,
    out: *mut c_char,
    capacity: usize,
) -> i32 {
    if session.is_null() || out.is_null() {
        return MidEcsStatus::NullPointer as i32;
    }
    guard(|| {
        // SAFETY: the handle is live.
        let reply = unsafe { &*session }.reply.as_bytes();
        if reply.len() >= capacity {
            return MidEcsStatus::BufferTooSmall as i32;
        }
        // SAFETY: `out` holds `capacity` bytes, more than `reply.len()`.
        let out = unsafe { slice::from_raw_parts_mut(out.cast::<u8>(), reply.len() + 1) };
        out[..reply.len()].copy_from_slice(reply);
        out[reply.len()] = 0;
        reply.len() as i32
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mid_ecs::ffi::{mid_ecs_test_reflect_fixture_world_new, mid_ecs_world_free};
    use std::ffi::CString;
    use std::ptr;

    struct Handles {
        session: *mut MidRemoteSession,
        world: *mut MidEcsWorld,
    }

    impl Handles {
        fn new() -> Self {
            Self {
                session: mid_remote_session_new(),
                world: mid_ecs_test_reflect_fixture_world_new(),
            }
        }

        fn handle(&self, request: &[u8]) -> i32 {
            let request = CString::new(request).unwrap();
            // SAFETY: live handles and a NUL-terminated string.
            unsafe { mid_remote_session_handle(self.session, self.world, request.as_ptr()) }
        }

        fn poll(&self) -> i32 {
            // SAFETY: live handles.
            unsafe { mid_remote_session_poll(self.session, self.world) }
        }

        /// `(status, text)` from a buffer of `capacity` bytes pre-filled with
        /// `#`, so that an unwanted write shows.
        fn reply(&self, capacity: usize) -> (i32, Vec<u8>) {
            let mut out = vec![b'#'; capacity.max(1)];
            // SAFETY: `out` holds at least `capacity` bytes.
            let status = unsafe {
                mid_remote_session_reply(self.session, out.as_mut_ptr().cast(), capacity)
            };
            (status, out)
        }

        fn text(&self, length: i32) -> String {
            let (status, out) = self.reply(length as usize + 1);
            assert_eq!(status, length);
            assert_eq!(out[length as usize], 0);
            String::from_utf8(out[..length as usize].to_vec()).unwrap()
        }
    }

    impl Drop for Handles {
        fn drop(&mut self) {
            // SAFETY: each handle is freed once.
            unsafe {
                mid_remote_session_free(self.session);
                mid_ecs_world_free(self.world);
            }
        }
    }

    const SPAWN: &[u8] = br#"{"jsonrpc":"2.0","id":1,"method":"world.spawn_entity"}"#;

    fn entity_count(handles: &Handles) -> usize {
        // SAFETY: the world handle is live.
        unsafe { &*handles.world }.world().entity_count()
    }

    #[test]
    fn a_request_runs_once_however_often_its_reply_is_read() {
        let handles = Handles::new();
        let before = entity_count(&handles);
        let length = handles.handle(SPAWN);
        assert!(length > 0);
        let (status, out) = handles.reply(length as usize);
        assert_eq!(status, MidEcsStatus::BufferTooSmall as i32);
        assert!(out.iter().all(|&b| b == b'#'), "nothing was written");
        let first = handles.text(length);
        assert_eq!(handles.text(length), first);
        assert!(first.starts_with(r#"{"jsonrpc":"2.0","id":1,"result":{"entity":"#));
        assert_eq!(entity_count(&handles), before + 1);
    }

    #[test]
    fn a_notification_leaves_no_reply_and_clears_the_last_one() {
        let handles = Handles::new();
        assert!(handles.handle(SPAWN) > 0);
        assert_eq!(
            handles.handle(br#"{"jsonrpc":"2.0","method":"world.spawn_entity"}"#),
            0
        );
        assert_eq!(handles.text(0), "");
    }

    #[test]
    fn bytes_that_are_not_utf8_get_a_parse_error() {
        let handles = Handles::new();
        let length = handles.handle(b"\xff");
        assert!(handles.text(length).contains(r#""code":-32700"#));
    }

    #[test]
    fn poll_returns_each_notification_on_a_line_of_its_own() {
        let handles = Handles::new();
        for id in [1, 2] {
            let request = format!(
                r#"{{"jsonrpc":"2.0","id":{id},"method":"world.query+watch","params":{{}}}}"#
            );
            assert!(handles.handle(request.as_bytes()) > 0);
        }
        assert_eq!(handles.poll(), 0);
        assert!(handles.handle(SPAWN) > 0);
        let length = handles.poll();
        let text = handles.text(length);
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        assert_eq!(lines.len(), 2);
        for line in lines {
            assert!(line.ends_with("}\n"), "{line:?}");
            assert!(line.contains(r#""method":"world.watch.event""#));
        }
    }

    #[test]
    fn null_pointers_are_refused() {
        let handles = Handles::new();
        let request = CString::new(SPAWN).unwrap();
        let null = MidEcsStatus::NullPointer as i32;
        // SAFETY: NULL is a documented input; the other pointers are live.
        unsafe {
            assert_eq!(
                mid_remote_session_handle(ptr::null_mut(), handles.world, request.as_ptr()),
                null
            );
            assert_eq!(
                mid_remote_session_handle(handles.session, ptr::null_mut(), request.as_ptr()),
                null
            );
            assert_eq!(
                mid_remote_session_handle(handles.session, handles.world, ptr::null()),
                null
            );
            assert_eq!(
                mid_remote_session_poll(ptr::null_mut(), handles.world),
                null
            );
            assert_eq!(mid_remote_session_poll(handles.session, ptr::null()), null);
            let mut out = [0 as c_char; 4];
            assert_eq!(
                mid_remote_session_reply(ptr::null(), out.as_mut_ptr(), out.len()),
                null
            );
            assert_eq!(
                mid_remote_session_reply(handles.session, ptr::null_mut(), 4),
                null
            );
            mid_remote_session_free(ptr::null_mut());
        }
    }
}
