// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "params.rs"
// ============================================================================
//! The method table entry type, and strict by-name parameter reading.

use mid_ecs::{Entity, World};
use mid_reflect::Value;

use crate::jsonrpc::RpcError;
use crate::session::State;

/// A parameter a method accepts.
pub(crate) struct Param {
    pub name: &'static str,
    pub required: bool,
}

pub(crate) const fn required(name: &'static str) -> Param {
    Param {
        name,
        required: true,
    }
}

pub(crate) const fn optional(name: &'static str) -> Param {
    Param {
        name,
        required: false,
    }
}

/// What a method runs against.
pub(crate) struct Context<'a> {
    pub world: &'a mut World,
    pub state: &'a mut State,
}

/// One method: its name, what it takes and what runs it. The table is also
/// what `rpc.discover` describes, so the two cannot drift apart.
pub(crate) struct Method {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: &'static [Param],
    pub run: fn(&mut Context<'_>, &Params) -> Result<Value, RpcError>,
}

/// A request's parameters, already checked against the method's table: no
/// unknown names, every required one present.
pub(crate) struct Params(Vec<(String, Value)>);

impl Params {
    pub(crate) fn check(method: &Method, params: Option<Value>) -> Result<Self, RpcError> {
        let entries = match params {
            None => Vec::new(),
            Some(Value::Map(entries)) => entries,
            Some(_) => {
                return Err(RpcError::invalid_params(
                    "parameters are named: `params` must be an object",
                ))
            }
        };
        for (key, _) in &entries {
            if !method.params.iter().any(|p| p.name == key) {
                return Err(RpcError::invalid_params(format!(
                    "unknown parameter `{key}` for {}",
                    method.name
                )));
            }
        }
        for param in method.params.iter().filter(|p| p.required) {
            if !entries.iter().any(|(key, _)| key == param.name) {
                return Err(RpcError::invalid_params(format!(
                    "missing parameter `{}`",
                    param.name
                )));
            }
        }
        Ok(Self(entries))
    }

    /// The parameters as one object, for a method whose parameters are a
    /// request type of their own.
    pub(crate) fn to_value(&self) -> Value {
        Value::Map(self.0.clone())
    }

    fn get(&self, name: &str) -> Option<&Value> {
        self.0.iter().find(|(key, _)| key == name).map(|(_, v)| v)
    }

    /// A required parameter, `null` included: for `value`, `null` is data.
    pub(crate) fn value(&self, name: &str) -> Result<&Value, RpcError> {
        self.get(name)
            .ok_or_else(|| RpcError::invalid_params(format!("missing parameter `{name}`")))
    }

    /// An optional parameter; `null` counts as not given.
    pub(crate) fn optional(&self, name: &str) -> Option<&Value> {
        self.get(name).filter(|v| **v != Value::Null)
    }

    pub(crate) fn string(&self, name: &str) -> Result<&str, RpcError> {
        let value = self.value(name)?;
        value
            .as_str()
            .ok_or_else(|| wrong_kind(name, "a string", value))
    }

    pub(crate) fn entity(&self, name: &str) -> Result<Entity, RpcError> {
        entity_from(name, self.value(name)?)
    }

    pub(crate) fn entity_list(&self, name: &str) -> Result<Vec<Entity>, RpcError> {
        let value = self.value(name)?;
        let items = value
            .as_list()
            .ok_or_else(|| wrong_kind(name, "a list of entities", value))?;
        items.iter().map(|item| entity_from(name, item)).collect()
    }

    /// A list of type names, repeats dropped.
    pub(crate) fn names(&self, name: &str) -> Result<Vec<String>, RpcError> {
        names_from(name, self.value(name)?)
    }

    pub(crate) fn optional_names(&self, name: &str) -> Result<Option<Vec<String>>, RpcError> {
        self.optional(name)
            .map(|value| names_from(name, value))
            .transpose()
    }

    pub(crate) fn bool_or(&self, name: &str, default: bool) -> Result<bool, RpcError> {
        match self.optional(name) {
            None => Ok(default),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| wrong_kind(name, "a boolean", value)),
        }
    }

    pub(crate) fn u64_value(&self, name: &str) -> Result<u64, RpcError> {
        let value = self.value(name)?;
        value
            .as_u64()
            .ok_or_else(|| wrong_kind(name, "a non-negative integer", value))
    }

    /// A `{name: value}` object.
    pub(crate) fn object<'a>(
        name: &str,
        value: &'a Value,
    ) -> Result<&'a [(String, Value)], RpcError> {
        value
            .as_map()
            .ok_or_else(|| wrong_kind(name, "an object", value))
    }
}

pub(crate) fn wrong_kind(name: &str, expected: &str, found: &Value) -> RpcError {
    RpcError::invalid_params(format!(
        "`{name}` must be {expected}, found {}",
        found.kind_name()
    ))
}

/// An entity id: a number. A string or an array is how a path will be
/// written (roadmap gap 4), and says so rather than "wrong kind".
fn entity_from(name: &str, value: &Value) -> Result<Entity, RpcError> {
    match value {
        Value::Str(_) | Value::List(_) => Err(RpcError::invalid_params(format!(
            "`{name}`: entity paths are not supported yet, use the entity's number"
        ))),
        _ => value
            .as_u64()
            .map(Entity::from_ffi)
            .ok_or_else(|| wrong_kind(name, "an entity number", value)),
    }
}

fn names_from(name: &str, value: &Value) -> Result<Vec<String>, RpcError> {
    let items = value
        .as_list()
        .ok_or_else(|| wrong_kind(name, "a list of type names", value))?;
    let mut names: Vec<String> = Vec::with_capacity(items.len());
    for item in items {
        let text = item
            .as_str()
            .ok_or_else(|| wrong_kind(name, "a list of type names", item))?;
        if !names.iter().any(|n| n == text) {
            names.push(text.to_string());
        }
    }
    Ok(names)
}
