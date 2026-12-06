// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "server.rs"
// ============================================================================
//! A [`Session`] joined to a [`Transport`]: [`Server`] for a program with
//! frames, [`serve`] for one without.

use std::io::{self, BufRead, Write};

use mid_ecs::World;

use crate::jsonrpc::code;
use crate::session::{error_reply, Session};
use crate::transport::{read_line, write_line, Incoming, Rejection, Transport, MAX_MESSAGE_BYTES};

/// The most messages one [`Server::pump`] handles, so a client that never
/// stops sending cannot hold a frame for ever.
pub const MAX_MESSAGES_PER_PUMP: usize = 256;

fn rejection_reply(why: Rejection) -> String {
    match why {
        Rejection::TooLong => error_reply(
            code::INVALID_REQUEST,
            format!("a message is at most {MAX_MESSAGE_BYTES} bytes"),
        ),
        Rejection::NotUtf8 => error_reply(code::PARSE_ERROR, "not UTF-8".to_string()),
    }
}

/// One client over one transport, served a frame at a time.
pub struct Server<T> {
    session: Session,
    transport: T,
    open: bool,
}

impl<T: Transport> Server<T> {
    /// A server waiting for `transport`'s first message.
    pub fn new(transport: T) -> Self {
        Self {
            session: Session::new(),
            transport,
            open: true,
        }
    }

    /// `false` once the transport has closed or failed.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// The client's session.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// One frame's work, without blocking on input: first the watch
    /// notifications, then the waiting messages, at most
    /// [`MAX_MESSAGES_PER_PUMP`] of them.
    ///
    /// A `world.step` request ends the call early, so that the messages after
    /// it are read once the stepped frame has run.
    ///
    /// # Errors
    /// A send failed. The server is closed from then on.
    pub fn pump(&mut self, world: &mut World) -> io::Result<()> {
        if !self.open {
            return Ok(());
        }
        for event in self.session.poll(world) {
            self.send(&event)?;
        }
        for _ in 0..MAX_MESSAGES_PER_PUMP {
            match self.transport.try_receive() {
                Incoming::Message(message) => {
                    if let Some(reply) = self.session.handle(world, &message) {
                        self.send(&reply)?;
                    }
                    if self.session.take_yield() {
                        break;
                    }
                }
                Incoming::Rejected(why) => self.send(&rejection_reply(why))?,
                Incoming::Empty => break,
                Incoming::Closed => {
                    self.close();
                    break;
                }
            }
        }
        Ok(())
    }

    fn close(&mut self) {
        self.open = false;
        self.session.clear_watches();
    }

    fn send(&mut self, message: &str) -> io::Result<()> {
        let sent = self.transport.send(message);
        if sent.is_err() {
            self.close();
        }
        sent
    }
}

/// Serves one client until its input ends, blocking while it waits: for a
/// world that nothing else is running. After each message come the watch
/// notifications it caused.
///
/// ```
/// use mid_ecs::World;
///
/// let input = b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"world.spawn_entity\"}\n";
/// let mut output = Vec::new();
/// let mut world = World::new();
/// mid_remote::serve(&mut world, &input[..], &mut output).unwrap();
/// assert_eq!(world.entity_count(), 1);
/// assert!(output.ends_with(b"}}\n"));
/// ```
///
/// # Errors
/// Reading or writing failed.
pub fn serve<R: BufRead, W: Write>(
    world: &mut World,
    mut reader: R,
    mut writer: W,
) -> io::Result<()> {
    let mut session = Session::new();
    while let Some(line) = read_line(&mut reader, MAX_MESSAGE_BYTES)? {
        let reply = match line {
            Ok(message) => session.handle(world, &message),
            Err(why) => Some(rejection_reply(why)),
        };
        if let Some(reply) = reply {
            write_line(&mut writer, &reply)?;
        }
        for event in session.poll(world) {
            write_line(&mut writer, &event)?;
        }
        writer.flush()?;
    }
    Ok(())
}
