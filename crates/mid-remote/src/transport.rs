// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "transport.rs"
// ============================================================================
//! How messages get in and out: one message per line.

use std::io::{self, BufRead, Write};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};

/// The longest message accepted, in bytes, without its line ending.
pub const MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;

/// Messages the reader thread holds before it stops reading, which holds the
/// sender back through the pipe.
#[cfg(not(target_arch = "wasm32"))]
const QUEUE: usize = 256;

/// Why a line was not taken as a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    /// Longer than [`MAX_MESSAGE_BYTES`].
    TooLong,
    /// Not UTF-8.
    NotUtf8,
}

/// What [`Transport::try_receive`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Incoming {
    /// A message.
    Message(String),
    /// A line that cannot be a message. The sender is owed an error.
    Rejected(Rejection),
    /// Nothing for now.
    Empty,
    /// Nothing ever again.
    Closed,
}

/// A way messages arrive and replies leave.
pub trait Transport {
    /// The next waiting message, without blocking.
    fn try_receive(&mut self) -> Incoming;

    /// Sends one message, which holds no line break.
    ///
    /// # Errors
    /// The other end is gone, or the write failed.
    fn send(&mut self, message: &str) -> io::Result<()>;
}

impl<T: Transport + ?Sized> Transport for Box<T> {
    fn try_receive(&mut self) -> Incoming {
        (**self).try_receive()
    }

    fn send(&mut self, message: &str) -> io::Result<()> {
        (**self).send(message)
    }
}

/// Reads the next line that is not blank. `None` at the end of the input.
/// A last line with no line break counts.
///
/// A line over `max` bytes is read to its end and dropped, holding no more
/// than `max` of it.
pub(crate) fn read_line<R: BufRead + ?Sized>(
    reader: &mut R,
    max: usize,
) -> io::Result<Option<Result<String, Rejection>>> {
    let mut line = Vec::new();
    let mut too_long = false;
    loop {
        let buffer = match reader.fill_buf() {
            Ok(buffer) => buffer,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        let ended = buffer.is_empty();
        let (chunk, used, newline) = match buffer.iter().position(|&b| b == b'\n') {
            Some(at) => (&buffer[..at], at + 1, true),
            None => (buffer, buffer.len(), false),
        };
        // One byte over is allowed here for the `\r` of a `\r\n`.
        if !too_long && line.len() + chunk.len() <= max.saturating_add(1) {
            line.extend_from_slice(chunk);
        } else {
            too_long = true;
            line.clear();
        }
        reader.consume(used);
        if !newline && !ended {
            continue;
        }
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        if too_long || line.len() > max {
            return Ok(Some(Err(Rejection::TooLong)));
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            if ended {
                return Ok(None);
            }
            line.clear();
            continue;
        }
        return Ok(Some(
            String::from_utf8(line).map_err(|_| Rejection::NotUtf8),
        ));
    }
}

pub(crate) fn write_line<W: Write + ?Sized>(writer: &mut W, message: &str) -> io::Result<()> {
    writer.write_all(message.as_bytes())?;
    writer.write_all(b"\n")
}

/// Lines from a reader, read on a thread of its own so that a frame never
/// waits for input, and replies to a writer. Writing does block: a client
/// that stops reading stops the program once the pipe is full.
///
/// The thread ends with its input. Dropping the transport does not interrupt
/// a read that is waiting.
#[cfg(not(target_arch = "wasm32"))]
pub struct LineTransport<W> {
    incoming: Receiver<Result<String, Rejection>>,
    writer: W,
}

#[cfg(not(target_arch = "wasm32"))]
impl<W: Write> LineTransport<W> {
    /// Starts reading `reader`.
    ///
    /// # Panics
    /// If the thread cannot be started.
    pub fn spawn<R: BufRead + Send + 'static>(mut reader: R, writer: W) -> Self {
        let (sender, incoming) = std::sync::mpsc::sync_channel(QUEUE);
        std::thread::Builder::new()
            .name("mid-remote-reader".to_string())
            .spawn(move || {
                // A read error ends the input like its end does.
                while let Ok(Some(line)) = read_line(&mut reader, MAX_MESSAGE_BYTES) {
                    if sender.send(line).is_err() {
                        break;
                    }
                }
            })
            .expect("the reader thread starts");
        Self { incoming, writer }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl LineTransport<io::Stdout> {
    /// Standard input and output. The program must print nothing else to
    /// standard output.
    pub fn stdio() -> Self {
        Self::spawn(io::BufReader::new(io::stdin()), io::stdout())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<W: Write> Transport for LineTransport<W> {
    fn try_receive(&mut self) -> Incoming {
        match self.incoming.try_recv() {
            Ok(Ok(message)) => Incoming::Message(message),
            Ok(Err(why)) => Incoming::Rejected(why),
            Err(TryRecvError::Empty) => Incoming::Empty,
            Err(TryRecvError::Disconnected) => Incoming::Closed,
        }
    }

    fn send(&mut self, message: &str) -> io::Result<()> {
        write_line(&mut self.writer, message)?;
        self.writer.flush()
    }
}

/// The program's end of an in-process connection, made by
/// [`channel_transport`].
pub struct ChannelTransport {
    incoming: Receiver<String>,
    outgoing: Sender<String>,
}

/// The client's end of an in-process connection. Dropping it closes the
/// connection.
pub struct ChannelClient {
    sender: Sender<String>,
    replies: Receiver<String>,
}

/// A connection inside one process, for a tool built into the program and for
/// tests. Unbounded, and with no length limit.
pub fn channel_transport() -> (ChannelTransport, ChannelClient) {
    let (sender, incoming) = channel();
    let (outgoing, replies) = channel();
    (
        ChannelTransport { incoming, outgoing },
        ChannelClient { sender, replies },
    )
}

impl Transport for ChannelTransport {
    fn try_receive(&mut self) -> Incoming {
        match self.incoming.try_recv() {
            Ok(message) => Incoming::Message(message),
            Err(TryRecvError::Empty) => Incoming::Empty,
            Err(TryRecvError::Disconnected) => Incoming::Closed,
        }
    }

    fn send(&mut self, message: &str) -> io::Result<()> {
        self.outgoing
            .send(message.to_string())
            .map_err(|_| io::Error::from(io::ErrorKind::BrokenPipe))
    }
}

impl ChannelClient {
    /// Sends a message; `false` if the program's end is gone.
    pub fn send(&self, message: impl Into<String>) -> bool {
        self.sender.send(message.into()).is_ok()
    }

    /// The next reply or notification, if one is waiting.
    pub fn try_receive(&self) -> Option<String> {
        self.replies.try_recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    /// Every line of `input`, read through a buffer of `capacity` bytes.
    fn lines(input: &[u8], capacity: usize, max: usize) -> Vec<Result<String, Rejection>> {
        let mut reader = BufReader::with_capacity(capacity, Cursor::new(input.to_vec()));
        let mut out = Vec::new();
        while let Some(line) = read_line(&mut reader, max).unwrap() {
            out.push(line);
        }
        out
    }

    fn ok(text: &str) -> Result<String, Rejection> {
        Ok(text.to_string())
    }

    #[test]
    fn splits_on_line_breaks_and_drops_the_carriage_return() {
        for capacity in [1, 2, 3, 64] {
            assert_eq!(
                lines(b"one\ntwo\r\nthree", capacity, 100),
                [ok("one"), ok("two"), ok("three")],
                "buffer of {capacity}"
            );
        }
    }

    #[test]
    fn blank_lines_are_skipped() {
        assert_eq!(lines(b"\n  \r\n\na\n\n \t", 4, 100), [ok("a")]);
        assert_eq!(lines(b"", 4, 100), []);
        assert_eq!(lines(b"\n\n", 4, 100), []);
    }

    #[test]
    fn the_limit_is_exact_and_the_line_after_a_long_one_survives() {
        for capacity in [1, 3, 64] {
            assert_eq!(
                lines(b"1234\n12345\r\n12345\nabc\n123456789012\nz\n", capacity, 5),
                [
                    ok("1234"),
                    ok("12345"),
                    ok("12345"),
                    ok("abc"),
                    Err(Rejection::TooLong),
                    ok("z")
                ],
                "buffer of {capacity}"
            );
            assert_eq!(
                lines(b"123456\nz", capacity, 5),
                [Err(Rejection::TooLong), ok("z")]
            );
            assert_eq!(lines(b"123456", capacity, 5), [Err(Rejection::TooLong)]);
            assert_eq!(
                lines(b"1234567890123", capacity, 5),
                [Err(Rejection::TooLong)]
            );
        }
    }

    #[test]
    fn a_line_that_is_not_utf8_is_rejected_and_reading_goes_on() {
        assert_eq!(
            lines(b"\xff\xfe\nok\n", 8, 100),
            [Err(Rejection::NotUtf8), ok("ok")]
        );
    }

    #[test]
    fn a_channel_carries_both_ways_and_closes_with_its_client() {
        let (mut server, client) = channel_transport();
        assert_eq!(server.try_receive(), Incoming::Empty);
        assert!(client.send("in"));
        assert_eq!(server.try_receive(), Incoming::Message("in".to_string()));
        server.send("out").unwrap();
        assert_eq!(client.try_receive().as_deref(), Some("out"));
        assert_eq!(client.try_receive(), None);
        drop(client);
        assert_eq!(server.try_receive(), Incoming::Closed);
        assert!(server.send("late").is_err());
    }

    #[test]
    fn a_dropped_server_end_refuses_the_client() {
        let (server, client) = channel_transport();
        drop(server);
        assert!(!client.send("in"));
    }
}
