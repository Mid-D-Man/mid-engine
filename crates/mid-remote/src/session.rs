// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "session.rs"
// ============================================================================
//! [`Session`]: one client's conversation with a world.

use mid_ecs::World;
use mid_reflect::Value;

use crate::jsonrpc::{self, code, RpcError};
use crate::methods;
use crate::params::{Context, Params};
use crate::watch::{Watches, WATCH_EVENT};

/// What a session keeps between requests.
#[derive(Default)]
pub(crate) struct State {
    pub watches: Watches,
    /// Set by a request whose effect needs a frame to happen.
    pub yield_requested: bool,
}

/// One client's conversation with a world: text in, text out, no input or
/// output of its own.
///
/// [`handle`](Self::handle) answers one message and [`poll`](Self::poll)
/// reports what changed for the client's watches. The world is passed to each
/// call and not held, so the program decides when the protocol may touch it.
///
/// ```
/// use mid_ecs::reflect::register_core_components;
/// use mid_ecs::World;
/// use mid_reflect::TypeRegistry;
/// use mid_remote::Session;
///
/// let mut registry = TypeRegistry::new();
/// register_core_components(&mut registry).unwrap();
/// let mut world = World::new();
/// world.set_type_registry(registry);
///
/// let mut session = Session::new();
/// let reply = session
///     .handle(&mut world, r#"{"jsonrpc":"2.0","id":1,"method":"world.spawn_entity"}"#)
///     .unwrap();
/// assert!(reply.starts_with(r#"{"jsonrpc":"2.0","id":1,"result":{"entity":"#));
/// assert_eq!(world.entity_count(), 1);
/// ```
#[derive(Default)]
pub struct Session {
    state: State,
}

impl Session {
    /// A session with no watches.
    pub fn new() -> Self {
        Self::default()
    }

    /// Answers one message: a request, a notification or a batch of them.
    /// `None` when there is nothing to send back (notifications only).
    ///
    /// The reply is one line of JSON.
    pub fn handle(&mut self, world: &mut World, message: &str) -> Option<String> {
        let value = match Value::from_json(message) {
            Ok(value) => value,
            Err(e) => return Some(error_reply(code::PARSE_ERROR, e.to_string())),
        };
        let reply = match value {
            Value::List(items) if items.is_empty() => {
                return Some(error_reply(
                    code::INVALID_REQUEST,
                    "an empty batch".to_string(),
                ))
            }
            Value::List(items) => {
                let replies: Vec<Value> = items
                    .into_iter()
                    .filter_map(|item| self.one(world, item))
                    .collect();
                (!replies.is_empty()).then_some(Value::List(replies))
            }
            single => self.one(world, single),
        };
        reply.map(|value| value.to_json())
    }

    /// The notifications owed to this client's watches since the last call,
    /// each one line of JSON. Call it once per frame, or after anything that
    /// may have changed the world.
    pub fn poll(&mut self, world: &World) -> Vec<String> {
        self.state
            .watches
            .look(world)
            .into_iter()
            .map(|params| jsonrpc::notification(WATCH_EVENT, params).to_json())
            .collect()
    }

    /// How many watches are running.
    pub fn watch_count(&self) -> usize {
        self.state.watches.len()
    }

    /// Stops every watch, silently.
    pub fn clear_watches(&mut self) {
        self.state.watches.clear();
    }

    /// Whether a request since the last call asked for a frame to run before
    /// more is read.
    pub(crate) fn take_yield(&mut self) -> bool {
        std::mem::take(&mut self.state.yield_requested)
    }

    fn one(&mut self, world: &mut World, value: Value) -> Option<Value> {
        let request = match jsonrpc::parse(value) {
            Ok(request) => request,
            Err((id, error)) => return Some(jsonrpc::failure(id, &error)),
        };
        // A watch nobody can learn the number of could never be stopped.
        if request.id.is_none() && request.method.ends_with("+watch") {
            return None;
        }
        let outcome = self.call(world, &request.method, request.params);
        // A notification gets no answer, whatever happened.
        request.id.map(|id| match outcome {
            Ok(result) => jsonrpc::success(id, result),
            Err(error) => jsonrpc::failure(id, &error),
        })
    }

    fn call(
        &mut self,
        world: &mut World,
        name: &str,
        params: Option<Value>,
    ) -> Result<Value, RpcError> {
        let method = methods::find(name)
            .ok_or_else(|| RpcError::new(code::METHOD_NOT_FOUND, format!("no method `{name}`")))?;
        let params = Params::check(method, params)?;
        let mut context = Context {
            world,
            state: &mut self.state,
        };
        (method.run)(&mut context, &params)
    }
}

/// A reply to a message that never became a request.
pub(crate) fn error_reply(code: i64, message: String) -> String {
    jsonrpc::failure(Value::Null, &RpcError::new(code, message)).to_json()
}
