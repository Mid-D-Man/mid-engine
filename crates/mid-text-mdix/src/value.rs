// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-text-mdix.md, section "value.rs"
// ============================================================================
//! The source-neutral value tree the schema reader consumes.

/// A parsed value, independent of where it came from. The DixScript adapter produces these from `DixValue`; a host can also build them
/// by hand.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Absent or an explicit null. The reader treats a null field as not given.
    Null,
    /// A boolean.
    Bool(bool),
    /// An integer of any width.
    Int(i64),
    /// A floating-point number of any width.
    Float(f64),
    /// A string.
    Str(String),
    /// An ordered list.
    Array(Vec<Value>),
    /// Named fields in source order.
    Object(Vec<(String, Value)>),
}

impl Value {
    /// Builds a [`Value::Object`] from `(name, value)` pairs.
    pub fn object<I, K>(entries: I) -> Self
    where
        I: IntoIterator<Item = (K, Value)>,
        K: Into<String>,
    {
        Value::Object(entries.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    /// Builds a [`Value::Str`].
    pub fn str(s: &str) -> Self {
        Value::Str(s.to_string())
    }

    /// Builds a [`Value::Array`] of strings.
    pub fn strs(items: &[&str]) -> Self {
        Value::Array(items.iter().map(|s| Value::str(s)).collect())
    }

    /// Short lower-case name of this value's type, used in events.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "null",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "string",
            Value::Array(_) => "list",
            Value::Object(_) => "record",
        }
    }

    /// The field called `key` when this is an object. Of two fields with one name the first is returned.
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}
