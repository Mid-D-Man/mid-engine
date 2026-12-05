// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "plugin.rs"
// ============================================================================
//! [`RemotePlugin`]: the protocol inside a `mid_app::App` (feature `app`).

use std::cell::Cell;
use std::io;

use mid_app::{App, Plugin, PreUpdate};
use mid_ecs::World;

use crate::server::Server;
use crate::transport::Transport;

/// Serves one client from inside an [`App`]: once a frame, in
/// [`PreUpdate`], it sends the watch notifications and then handles the
/// waiting messages. It runs while the app is paused, so a paused program can
/// still be inspected and stepped.
///
/// What a watch reports is therefore the world as the previous frame left it.
/// Systems added to `PreUpdate` before the plugin run before it.
///
/// Methods that go by name need a type registry
/// ([`World::set_type_registry`](mid_ecs::World::set_type_registry)).
///
/// ```
/// use mid_app::App;
/// use mid_remote::{channel_transport, RemotePlugin};
///
/// let (transport, client) = channel_transport();
/// let mut app = App::new();
/// app.add_plugin(RemotePlugin::new(transport));
///
/// client.send(r#"{"jsonrpc":"2.0","id":1,"method":"world.pause"}"#);
/// app.update();
/// assert!(client.try_receive().unwrap().contains(r#""paused":true"#));
/// assert!(app.is_paused());
/// ```
pub struct RemotePlugin<T> {
    transport: Cell<Option<T>>,
}

impl<T: Transport + 'static> RemotePlugin<T> {
    /// A plugin serving the client at the other end of `transport`.
    pub fn new(transport: T) -> Self {
        Self {
            transport: Cell::new(Some(transport)),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl RemotePlugin<crate::transport::LineTransport<io::Stdout>> {
    /// A plugin serving standard input and output. The program must print
    /// nothing else to standard output.
    pub fn stdio() -> Self {
        Self::new(crate::transport::LineTransport::stdio())
    }
}

/// The resource [`RemotePlugin`] keeps its server in.
pub struct Remote {
    // `None` only while the server is borrowing the world.
    server: Option<Server<Box<dyn Transport>>>,
    error: Option<io::Error>,
}

impl Remote {
    /// `false` once the client has gone or a send has failed. A program that
    /// exists to be driven by the client can stop then.
    pub fn is_open(&self) -> bool {
        match &self.server {
            Some(server) => server.is_open(),
            None => true,
        }
    }

    /// How many watches the client has running.
    pub fn watch_count(&self) -> usize {
        self.server
            .as_ref()
            .map_or(0, |s| s.session().watch_count())
    }

    /// The send that closed the connection, if one did.
    pub fn last_error(&self) -> Option<&io::Error> {
        self.error.as_ref()
    }
}

fn serve_frame(world: &mut World) {
    // Taken out so the server can have the whole world.
    let Some(mut server) = world
        .get_resource_mut::<Remote>()
        .and_then(|remote| remote.server.take())
    else {
        return;
    };
    let result = server.pump(world);
    if let Some(remote) = world.get_resource_mut::<Remote>() {
        remote.server = Some(server);
        if let Err(error) = result {
            remote.error = Some(error);
        }
    }
}

impl<T: Transport + 'static> Plugin for RemotePlugin<T> {
    /// Adding a second `RemotePlugin` replaces the client: there is one
    /// [`Remote`] per app.
    fn build(&self, app: &mut App) {
        let Some(transport) = self.transport.take() else {
            return;
        };
        let installed = app.world.contains_resource::<Remote>();
        app.world.insert_resource(Remote {
            server: Some(Server::new(Box::new(transport))),
            error: None,
        });
        if !installed {
            app.add_systems(PreUpdate, serve_frame);
        }
    }
}
