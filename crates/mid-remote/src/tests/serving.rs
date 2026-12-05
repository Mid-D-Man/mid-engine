//! The session behind a transport, with and without frames.

use std::io::{self, Cursor};

use super::{json, Fixture};
use crate::{
    channel_transport, serve, Incoming, Rejection, Server, Transport, MAX_MESSAGES_PER_PUMP,
};

fn request(id: u32, method: &str) -> String {
    format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}"}}"#)
}

fn drain(client: &crate::ChannelClient) -> Vec<String> {
    std::iter::from_fn(|| client.try_receive()).collect()
}

#[test]
fn a_pump_sends_events_first_and_then_the_replies() {
    let mut f = Fixture::new();
    let (transport, client) = channel_transport();
    let mut server = Server::new(transport);
    client.send(request(1, "world.query+watch"));
    server.pump(&mut f.world).unwrap();
    assert_eq!(drain(&client).len(), 1);
    assert_eq!(server.session().watch_count(), 1);

    f.world.spawn();
    client.send(request(2, "world.stats"));
    client.send(r#"{"jsonrpc":"2.0","method":"world.spawn_entity"}"#);
    server.pump(&mut f.world).unwrap();
    let sent = drain(&client);
    assert_eq!(sent.len(), 2, "the notification has no reply: {sent:?}");
    assert!(sent[0].contains("world.watch.event"), "{}", sent[0]);
    assert!(sent[1].contains(r#""id":2"#), "{}", sent[1]);
    assert_eq!(f.world.entity_count(), 2);
    assert!(server.is_open());
}

#[test]
fn one_pump_takes_a_bounded_number_of_messages() {
    let mut f = Fixture::new();
    let (transport, client) = channel_transport();
    let mut server = Server::new(transport);
    for _ in 0..MAX_MESSAGES_PER_PUMP + 3 {
        client.send(r#"{"jsonrpc":"2.0","method":"world.spawn_entity"}"#);
    }
    server.pump(&mut f.world).unwrap();
    assert_eq!(f.world.entity_count(), MAX_MESSAGES_PER_PUMP);
    server.pump(&mut f.world).unwrap();
    assert_eq!(f.world.entity_count(), MAX_MESSAGES_PER_PUMP + 3);
}

#[test]
fn a_closed_client_closes_the_server_after_its_last_messages() {
    let mut f = Fixture::new();
    let (transport, client) = channel_transport();
    let mut server = Server::new(transport);
    client.send(request(1, "world.query+watch"));
    server.pump(&mut f.world).unwrap();
    client.send(r#"{"jsonrpc":"2.0","method":"world.spawn_entity"}"#);
    drop(client);
    // The watch has nothing to say, so nothing fails to send.
    f.world.remove_resource::<mid_reflect::TypeRegistry>();
    f.world.set_type_registry(super::registry());
    server.pump(&mut f.world).unwrap();
    assert_eq!(f.world.entity_count(), 1);
    assert!(!server.is_open());
    assert_eq!(server.session().watch_count(), 0);
    // A closed server does nothing.
    server.pump(&mut f.world).unwrap();
}

/// Delivers `incoming`, then nothing; sends fail when `broken`.
struct Script {
    incoming: Vec<Incoming>,
    sent: Vec<String>,
    broken: bool,
}

impl Script {
    fn new(incoming: Vec<Incoming>, broken: bool) -> Self {
        Self {
            incoming,
            sent: Vec::new(),
            broken,
        }
    }
}

impl Transport for &mut Script {
    fn try_receive(&mut self) -> Incoming {
        if self.incoming.is_empty() {
            Incoming::Empty
        } else {
            self.incoming.remove(0)
        }
    }

    fn send(&mut self, message: &str) -> io::Result<()> {
        if self.broken {
            return Err(io::Error::from(io::ErrorKind::BrokenPipe));
        }
        self.sent.push(message.to_string());
        Ok(())
    }
}

#[test]
fn rejected_lines_are_answered_and_the_rest_still_runs() {
    let mut f = Fixture::new();
    let mut script = Script::new(
        vec![
            Incoming::Rejected(Rejection::TooLong),
            Incoming::Rejected(Rejection::NotUtf8),
            Incoming::Message(request(1, "world.spawn_entity")),
        ],
        false,
    );
    Server::new(&mut script).pump(&mut f.world).unwrap();
    assert_eq!(script.sent.len(), 3);
    assert!(script.sent[0].contains(r#""id":null"#) && script.sent[0].contains("-32600"));
    assert!(script.sent[1].contains(r#""id":null"#) && script.sent[1].contains("-32700"));
    assert_eq!(f.world.entity_count(), 1);
}

#[test]
fn a_failed_send_closes_the_server_and_stops_it_reading() {
    let mut f = Fixture::new();
    let mut script = Script::new(
        vec![
            Incoming::Message(request(1, "world.query+watch")),
            Incoming::Message(request(2, "world.spawn_entity")),
        ],
        true,
    );
    let mut server = Server::new(&mut script);
    let error = server.pump(&mut f.world).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    assert!(!server.is_open());
    assert_eq!(server.session().watch_count(), 0);
    server.pump(&mut f.world).unwrap();
    assert_eq!(f.world.entity_count(), 0);
}

#[test]
fn a_failed_event_send_is_reported_too() {
    let mut f = Fixture::new();
    let mut script = Script::new(
        vec![Incoming::Message(request(1, "world.query+watch"))],
        false,
    );
    // The first pump works, then the pipe breaks.
    struct Breaking<'a> {
        inner: &'a mut Script,
        sends: usize,
    }
    impl Transport for Breaking<'_> {
        fn try_receive(&mut self) -> Incoming {
            (&mut *self.inner).try_receive()
        }
        fn send(&mut self, message: &str) -> io::Result<()> {
            self.sends += 1;
            self.inner.broken = self.sends > 1;
            (&mut *self.inner).send(message)
        }
    }
    let mut server = Server::new(Breaking {
        inner: &mut script,
        sends: 0,
    });
    server.pump(&mut f.world).unwrap();
    f.world.spawn();
    assert!(server.pump(&mut f.world).is_err());
    assert!(!server.is_open());
}

#[test]
fn serve_answers_each_line_and_reports_watches_after_it() {
    let mut f = Fixture::new();
    let input = [
        request(1, "world.query+watch"),
        String::new(),
        request(2, "world.spawn_entity"),
        "junk".to_string(),
        r#"{"jsonrpc":"2.0","method":"world.spawn_entity"}"#.to_string(),
    ]
    .join("\n");
    let mut output = Vec::new();
    serve(&mut f.world, Cursor::new(input), &mut output).unwrap();
    let lines: Vec<mid_reflect::Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(json)
        .collect();
    let kinds: Vec<&str> = lines
        .iter()
        .map(|line| {
            if line.get("method").is_some() {
                "event"
            } else if line.get("error").is_some() {
                "error"
            } else {
                "result"
            }
        })
        .collect();
    assert_eq!(kinds, ["result", "result", "event", "error", "event"]);
    assert_eq!(f.world.entity_count(), 2);
}

#[test]
fn serve_reports_a_failed_write() {
    struct Closed;
    impl io::Write for Closed {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut f = Fixture::new();
    let input = request(1, "world.stats");
    assert!(serve(&mut f.world, Cursor::new(input), Closed).is_err());
}

#[cfg(not(target_arch = "wasm32"))]
mod lines {
    use std::io::{BufReader, Cursor};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use super::*;
    use crate::LineTransport;

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Shared {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Waits for the reader thread.
    fn next(transport: &mut impl Transport) -> Incoming {
        let started = Instant::now();
        loop {
            match transport.try_receive() {
                Incoming::Empty if started.elapsed() < Duration::from_secs(10) => {
                    std::thread::yield_now();
                }
                other => return other,
            }
        }
    }

    #[test]
    fn lines_arrive_from_the_reader_and_leave_through_the_writer() {
        // More lines than the queue holds, so the reader has to wait.
        let count = 600;
        let input: String = (0..count).map(|i| format!("{i}\n")).collect();
        let output = Shared::default();
        let mut transport =
            LineTransport::spawn(BufReader::new(Cursor::new(input)), output.clone());
        for i in 0..count {
            assert_eq!(next(&mut transport), Incoming::Message(i.to_string()));
        }
        assert_eq!(next(&mut transport), Incoming::Closed);
        assert_eq!(transport.try_receive(), Incoming::Closed);
        transport.send("a").unwrap();
        transport.send("b").unwrap();
        assert_eq!(output.0.lock().unwrap().as_slice(), b"a\nb\n");
    }

    #[test]
    fn a_bad_line_arrives_as_a_rejection() {
        let input = Cursor::new(b"\xff\nok\n".to_vec());
        let mut transport = LineTransport::spawn(BufReader::new(input), Shared::default());
        assert_eq!(next(&mut transport), Incoming::Rejected(Rejection::NotUtf8));
        assert_eq!(next(&mut transport), Incoming::Message("ok".to_string()));
    }
}

#[cfg(feature = "app")]
mod app {
    use mid_app::{App, PauseControl, Physics, Update};
    use mid_ecs::ResMut;

    use super::*;
    use crate::tests::{registry, Score};
    use crate::{code, Remote, RemotePlugin};

    fn count_physics(mut score: ResMut<Score>) {
        score.points += 1;
    }

    fn app() -> (App, crate::ChannelClient) {
        let (transport, client) = channel_transport();
        let mut app = App::new();
        app.insert_resource(Score { points: 0 })
            .add_systems(Physics, count_physics)
            .add_plugin(RemotePlugin::new(transport));
        app.world.set_type_registry(registry());
        (app, client)
    }

    const FRAME: std::time::Duration = std::time::Duration::ZERO;

    fn points(app: &App) -> u32 {
        app.world.get_resource::<Score>().unwrap().points
    }

    fn call(id: u32, method: &str, params: &str) -> String {
        format!(r#"{{"jsonrpc":"2.0","id":{id},"method":"{method}","params":{params}}}"#)
    }

    fn results(client: &crate::ChannelClient) -> Vec<mid_reflect::Value> {
        drain(client)
            .iter()
            .map(|line| {
                let reply = json(line);
                reply
                    .get("result")
                    .unwrap_or_else(|| panic!("{line}"))
                    .clone()
            })
            .collect()
    }

    #[test]
    fn pause_resume_and_step_answer_with_the_state() {
        let (mut app, client) = app();
        client.send(call(1, "world.pause", "{}"));
        app.update_with(FRAME);
        assert_eq!(
            results(&client),
            [json(r#"{"paused":true,"pending_steps":0}"#)]
        );
        assert!(app.is_paused());

        client.send(call(2, "world.step", r#"{"frames":3}"#));
        app.update_with(FRAME);
        // Asked for during `PreUpdate`, so the first of the three is this one.
        assert_eq!(
            results(&client),
            [json(r#"{"paused":true,"pending_steps":3}"#)]
        );
        assert_eq!(points(&app), 1);

        client.send(call(3, "world.stats", "{}"));
        app.update_with(FRAME);
        let stats = results(&client);
        assert_eq!(
            stats[0].get("pause"),
            Some(&json(r#"{"paused":true,"pending_steps":2}"#))
        );

        client.send(call(4, "world.resume", "{}"));
        app.update_with(FRAME);
        assert_eq!(
            results(&client),
            [json(r#"{"paused":false,"pending_steps":0}"#)]
        );
        assert!(!app.is_paused());
    }

    #[test]
    fn what_follows_a_step_reads_the_stepped_world() {
        let (mut app, client) = app();
        let read = r#"{"resource":"test::Score"}"#;
        client.send(call(1, "world.pause", "{}"));
        client.send(call(2, "world.get_resources", read));
        client.send(call(3, "world.step", "{}"));
        client.send(call(4, "world.get_resources", read));

        app.update_with(FRAME);
        let first = results(&client);
        assert_eq!(first.len(), 3, "the read after the step waits");
        assert_eq!(first[1], json(r#"{"value":{"points":0}}"#));

        app.update_with(FRAME);
        assert_eq!(results(&client), [json(r#"{"value":{"points":1}}"#)]);

        // Only the step held anything back: later messages share a frame.
        client.send(call(5, "world.get_resources", read));
        client.send(call(6, "world.get_resources", read));
        app.update_with(FRAME);
        assert_eq!(results(&client).len(), 2);
    }

    #[test]
    fn a_step_of_nothing_only_pauses_and_holds_nothing_back() {
        let (mut app, client) = app();
        client.send(call(1, "world.step", r#"{"frames":0}"#));
        client.send(call(2, "world.stats", "{}"));
        app.update_with(FRAME);
        assert_eq!(results(&client).len(), 2);
        assert!(app.is_paused());
        assert_eq!(points(&app), 0);
    }

    #[test]
    fn step_refuses_what_is_not_a_frame_count() {
        let mut f = Fixture::new();
        f.world.insert_resource(PauseControl::default());
        for frames in ["-1", "1.5", "4294967296", "\"1\""] {
            assert_eq!(
                f.code("world.step", &format!(r#"{{"frames":{frames}}}"#)),
                code::INVALID_PARAMS,
                "{frames}"
            );
        }
        assert!(!f.world.get_resource::<PauseControl>().unwrap().is_paused());
        let most = f.ok("world.step", r#"{"frames":4294967295}"#);
        assert_eq!(most.get("pending_steps"), Some(&json("4294967295")));
    }

    #[test]
    fn a_world_with_no_pause_control_says_so() {
        let mut f = Fixture::new();
        for method in ["world.pause", "world.resume", "world.step"] {
            assert_eq!(f.code(method, "{}"), code::NO_PAUSE_CONTROL, "{method}");
        }
        let stats = f.ok("world.stats", "{}");
        assert_eq!(stats.get("pause"), None);
    }

    #[test]
    fn a_watch_reports_what_the_previous_frame_did() {
        let (mut app, client) = app();
        app.add_systems(Update, |world: &mut mid_ecs::World| {
            world.spawn();
        });
        client.send(call(1, "world.query+watch", "{}"));
        app.update_with(FRAME);
        let started = results(&client);
        assert_eq!(started[0].get("total"), Some(&json("0")));
        assert_eq!(app.world.get_resource::<Remote>().unwrap().watch_count(), 1);

        app.update_with(FRAME);
        let events = drain(&client);
        assert_eq!(events.len(), 1);
        let params = json(&events[0]).get("params").unwrap().clone();
        assert_eq!(params.get("added").unwrap().as_list().unwrap().len(), 1);
    }

    #[test]
    fn the_remote_closes_with_its_client() {
        let (mut app, client) = app();
        app.update_with(FRAME);
        assert!(app.world.get_resource::<Remote>().unwrap().is_open());
        drop(client);
        app.update_with(FRAME);
        let remote = app.world.get_resource::<Remote>().unwrap();
        assert!(!remote.is_open());
        assert!(remote.last_error().is_none());
    }

    #[test]
    fn a_send_that_fails_is_kept_for_the_program() {
        struct Deaf(bool);
        impl Transport for Deaf {
            fn try_receive(&mut self) -> Incoming {
                if std::mem::replace(&mut self.0, true) {
                    Incoming::Empty
                } else {
                    Incoming::Message(request(1, "world.stats"))
                }
            }
            fn send(&mut self, _: &str) -> io::Result<()> {
                Err(io::Error::from(io::ErrorKind::BrokenPipe))
            }
        }
        let mut app = App::new();
        app.add_plugin(RemotePlugin::new(Deaf(false)));
        app.update_with(FRAME);
        let remote = app.world.get_resource::<Remote>().unwrap();
        assert!(!remote.is_open());
        assert_eq!(
            remote.last_error().unwrap().kind(),
            io::ErrorKind::BrokenPipe
        );
    }

    #[test]
    fn a_second_plugin_replaces_the_client_and_adds_no_second_system() {
        let (mut app, first) = app();
        let (transport, second) = channel_transport();
        app.add_plugin(RemotePlugin::new(transport));
        let spawn = r#"{"jsonrpc":"2.0","method":"world.spawn_entity"}"#;
        assert!(!first.send(spawn), "the first transport was dropped");
        for _ in 0..MAX_MESSAGES_PER_PUMP + 1 {
            second.send(spawn);
        }
        app.update_with(FRAME);
        assert_eq!(app.world.entity_count(), MAX_MESSAGES_PER_PUMP);
    }
}
