// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "lib.rs"
// ============================================================================
//! A remote protocol for Mid Engine: [JSON-RPC 2.0](https://www.jsonrpc.org/specification)
//! over a [`World`](mid_ecs::World)'s reflection layer. An editor, a console,
//! a test script or an agent can list, read and change what a running program
//! holds, by name, without being compiled with it.
//!
//! - [`Session`] is the whole protocol as text in, text out.
//! - [`Server`] joins a session to a [`Transport`] for a program with frames,
//!   and [`serve`] serves one without.
//! - `RemotePlugin` (feature `app`) puts a server inside a `mid_app::App`,
//!   and adds `world.pause`, `world.resume` and `world.step`.
//! - A C API wraps [`Session`] for hosts in other languages.
//!
//! Method names follow Bevy's remote protocol; the parameter and result
//! shapes are Mid's own (`docs/mid-remote.md` lists them). Only types in the
//! world's type registry can be named. `rpc.discover` lists the methods of
//! the running build.
//!
//! ```
//! use mid_ecs::reflect_resource::register_resource;
//! use mid_ecs::World;
//! use mid_reflect::{impl_reflect_struct, TypeRegistry};
//! use mid_remote::Session;
//!
//! struct Score {
//!     points: u32,
//! }
//! impl_reflect_struct!("game::Score" => Score { points: u32 });
//!
//! let mut registry = TypeRegistry::new();
//! register_resource::<Score>(&mut registry).unwrap();
//! let mut world = World::new();
//! world.insert_resource(Score { points: 1 });
//! world.set_type_registry(registry);
//!
//! let mut session = Session::new();
//! let reply = session.handle(
//!     &mut world,
//!     r#"{"jsonrpc":"2.0","id":1,"method":"world.mutate_resources",
//!         "params":{"resource":"game::Score","path":"points","value":7}}"#,
//! );
//! assert_eq!(reply.unwrap(), r#"{"jsonrpc":"2.0","id":1,"result":null}"#);
//! assert_eq!(world.get_resource::<Score>().unwrap().points, 7);
//! ```

mod bridge;
pub mod ffi;
mod jsonrpc;
mod methods;
mod params;
#[cfg(feature = "app")]
mod plugin;
mod server;
mod session;
mod transport;
mod watch;

pub use jsonrpc::code;
#[cfg(feature = "app")]
pub use plugin::{Remote, RemotePlugin};
pub use server::{serve, Server, MAX_MESSAGES_PER_PUMP};
pub use session::Session;
#[cfg(not(target_arch = "wasm32"))]
pub use transport::LineTransport;
pub use transport::{
    channel_transport, ChannelClient, ChannelTransport, Incoming, Rejection, Transport,
    MAX_MESSAGE_BYTES,
};
pub use watch::{MAX_WATCHES, WATCH_EVENT};

#[cfg(test)]
mod tests;
