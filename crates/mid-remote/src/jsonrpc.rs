// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "jsonrpc.rs"
// ============================================================================
//! JSON-RPC 2.0 framing: what a request is, and what goes back.

use mid_reflect::Value;

/// The error codes a response can carry. `-32700` to `-32603` are JSON-RPC's
/// own; `-32001` and below are this protocol's.
pub mod code {
    /// The message is not JSON.
    pub const PARSE_ERROR: i64 = -32700;
    /// The JSON is not a request object.
    pub const INVALID_REQUEST: i64 = -32600;
    /// No method has this name.
    pub const METHOD_NOT_FOUND: i64 = -32601;
    /// The parameters do not fit the method.
    pub const INVALID_PARAMS: i64 = -32602;
    /// Something failed that no request should be able to cause.
    pub const INTERNAL_ERROR: i64 = -32603;
    /// An entity id names no live entity.
    pub const ENTITY_NOT_ALIVE: i64 = -32001;
    /// A name is not in the world's type registry.
    pub const UNKNOWN_TYPE: i64 = -32002;
    /// The name is registered, but not as the kind asked for (component or
    /// resource).
    pub const WRONG_KIND: i64 = -32003;
    /// The entity lacks the component, or the world lacks the resource.
    pub const NOT_PRESENT: i64 = -32004;
    /// The operation is not allowed: a hierarchy cycle, a read-only type, a
    /// storage conflict.
    pub const REFUSED: i64 = -32005;
    /// A value does not fit its type, or a field path does not exist.
    pub const BAD_VALUE: i64 = -32006;
    /// The world holds no type registry.
    pub const NO_REGISTRY: i64 = -32007;
    /// The session already has as many watches as it allows.
    pub const WATCH_LIMIT: i64 = -32008;
    /// The world has no pause control (it is not driven by a `mid_app::App`).
    pub const NO_PAUSE_CONTROL: i64 = -32009;
    /// A path of names leads to no entity.
    pub const PATH_NOT_FOUND: i64 = -32010;
}

/// A JSON-RPC error object.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    pub(crate) fn new(code: i64, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            data: None,
        }
    }

    pub(crate) fn with_data(mut self, data: Value) -> Self {
        self.data = Some(data);
        self
    }

    pub(crate) fn invalid_params(message: impl Into<String>) -> Self {
        Self::new(code::INVALID_PARAMS, message)
    }

    pub(crate) fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(code::INVALID_REQUEST, message)
    }

    /// `{"code": .., "message": .., "data": ..}`, `data` only when set.
    pub(crate) fn to_value(&self) -> Value {
        let mut entries = vec![
            ("code".to_string(), Value::Int(self.code)),
            ("message".to_string(), Value::from(self.message.as_str())),
        ];
        if let Some(data) = &self.data {
            entries.push(("data".to_string(), data.clone()));
        }
        Value::Map(entries)
    }
}

/// One request object, checked as far as JSON-RPC itself goes.
#[derive(Debug)]
pub(crate) struct Request {
    /// `None` for a notification, which gets no response.
    pub id: Option<Value>,
    pub method: String,
    /// `params` as sent; `None` when there were none. An array is a valid
    /// request that no method here accepts.
    pub params: Option<Value>,
}

/// Reads a request object. The error comes with the id the response must
/// carry: the request's own when it could be read, `null` otherwise.
pub(crate) fn parse(value: Value) -> Result<Request, (Value, RpcError)> {
    let Value::Map(entries) = value else {
        return Err((
            Value::Null,
            RpcError::invalid_request("a request is an object"),
        ));
    };
    let mut version = None;
    let mut method = None;
    let mut params = None;
    let mut id = None;
    for (key, value) in entries {
        match key.as_str() {
            "jsonrpc" => version = Some(value),
            "method" => method = Some(value),
            "params" => params = Some(value),
            "id" => id = Some(value),
            _ => {}
        }
    }
    if let Some(id) = &id {
        if !matches!(
            id,
            Value::Null | Value::Int(_) | Value::UInt(_) | Value::Float(_) | Value::Str(_)
        ) {
            return Err((
                Value::Null,
                RpcError::invalid_request("`id` must be a string, a number or null"),
            ));
        }
    }
    let reply_id = || id.clone().unwrap_or(Value::Null);
    if version.as_ref().and_then(Value::as_str) != Some("2.0") {
        return Err((
            reply_id(),
            RpcError::invalid_request("`jsonrpc` must be \"2.0\""),
        ));
    }
    let Some(Value::Str(method)) = method else {
        return Err((
            reply_id(),
            RpcError::invalid_request("`method` must be a string"),
        ));
    };
    if !matches!(params, None | Some(Value::Map(_)) | Some(Value::List(_))) {
        return Err((
            reply_id(),
            RpcError::invalid_request("`params` must be an object or an array"),
        ));
    }
    Ok(Request { id, method, params })
}

pub(crate) fn success(id: Value, result: Value) -> Value {
    Value::map([
        ("jsonrpc", Value::from("2.0")),
        ("id", id),
        ("result", result),
    ])
}

pub(crate) fn failure(id: Value, error: &RpcError) -> Value {
    Value::map([
        ("jsonrpc", Value::from("2.0")),
        ("id", id),
        ("error", error.to_value()),
    ])
}

/// A server-to-client notification: no id, so nothing answers it.
pub(crate) fn notification(method: &str, params: Value) -> Value {
    Value::map([
        ("jsonrpc", Value::from("2.0")),
        ("method", Value::from(method)),
        ("params", params),
    ])
}
