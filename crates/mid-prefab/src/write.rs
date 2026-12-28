// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "write.rs"
// ============================================================================
//! [`Prefab::to_mdix`]: the `.mdix` form, written here rather than by
//! DixScript so that the same prefab is always the same text (DixScript keeps
//! object fields in a hash map).
//!
//! DixScript's data section refuses some values: mixed-type arrays, numbers
//! above `i64::MAX`, more than a few levels of nesting, and keys that are not
//! words. A component value like that is written as JSON text under `json`
//! instead of `value`, so every prefab can be saved.

use std::fmt::Write as _;

use mid_reflect::Value;

use crate::prefab::{Node, Prefab, FORMAT_VERSION};

const HEADER: &str = "// Brought to u by MidManStudio\n\
@CONFIG(\n  version -> \"1.0.0\"\n  features -> \"data\"\n)\n\n";

/// How many lists and maps may sit inside one another in a `value`. DixScript
/// allows twelve levels, and a node's own wrapping uses three.
const MAX_NESTING: usize = 9;

/// `text` as a `.mdix` string. A raw newline must not appear in one: DixScript
/// drops the whole property without an error.
fn quote(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
}

/// A key DixScript reads back. A quoted key parses and then loses the value.
fn is_word(key: &str) -> bool {
    let mut chars = key.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
        // DixScript reads these two as booleans wherever they stand.
        && key != "true"
        && key != "false"
}

/// What DixScript counts as an element's type. `None` for null, which goes
/// with anything.
fn kind(value: &Value) -> Option<u8> {
    match value {
        Value::Null => None,
        Value::Bool(_) => Some(0),
        Value::Int(_) | Value::UInt(_) => Some(1),
        Value::Float(f) if f.is_finite() => Some(2),
        // NaN and the infinities are written as text.
        Value::Float(_) | Value::Str(_) => Some(3),
        Value::List(_) => Some(4),
        Value::Map(_) => Some(5),
    }
}

/// Whether `value`, already `depth` containers deep, can be written as `.mdix`
/// data and read back as itself.
fn fits(value: &Value, depth: usize) -> bool {
    match value {
        Value::Null | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Str(_) => true,
        Value::UInt(_) => false,
        Value::List(items) => {
            let mut kinds = items.iter().filter_map(kind);
            let first = kinds.next();
            depth < MAX_NESTING
                && kinds.all(|k| Some(k) == first)
                && items.iter().all(|item| fits(item, depth + 1))
        }
        Value::Map(entries) => {
            depth < MAX_NESTING
                && entries.iter().enumerate().all(|(i, (key, item))| {
                    is_word(key)
                        && entries[..i].iter().all(|(earlier, _)| earlier != key)
                        && fits(item, depth + 1)
                })
        }
    }
}

fn is_long(n: i64) -> bool {
    i32::try_from(n).is_err()
}

/// Writes a value that [`fits`]. `long` marks integers as 64 bit: DixScript
/// refuses a list that mixes the two widths.
fn write_value(out: &mut String, value: &Value, long: bool) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => {
            let _ = write!(out, "{b}");
        }
        Value::Int(i) => {
            let _ = write!(out, "{i}");
            if long || is_long(*i) {
                out.push('L');
            }
        }
        // `fits` keeps these out.
        Value::UInt(u) => {
            let _ = write!(out, "{u}");
        }
        // Debug always has a `.` or an exponent, so it reads back as a float.
        Value::Float(f) if f.is_finite() => {
            let _ = write!(out, "{f:?}");
        }
        // The names `mid-reflect`'s JSON uses, which the float types read.
        Value::Float(f) if f.is_nan() => out.push_str("\"NaN\""),
        Value::Float(f) if *f > 0.0 => out.push_str("\"Infinity\""),
        Value::Float(_) => out.push_str("\"-Infinity\""),
        Value::Str(s) => quote(out, s),
        Value::List(items) => {
            let long = items
                .iter()
                .any(|item| matches!(item, Value::Int(i) if is_long(*i)));
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(out, item, long);
            }
            out.push(']');
        }
        Value::Map(entries) => {
            // Sorted, so that a value read from a file, whose order DixScript
            // does not keep, writes the same as one captured from a world.
            let mut sorted: Vec<&(String, Value)> = entries.iter().collect();
            sorted.sort_by(|a, b| a.0.cmp(&b.0));
            if sorted.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{ ");
            for (i, (key, item)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(key);
                out.push_str(" = ");
                write_value(out, item, false);
            }
            out.push_str(" }");
        }
    }
}

fn write_names(out: &mut String, key: &str, names: &[String]) {
    if names.is_empty() {
        return;
    }
    let _ = write!(out, ", {key} = [");
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        quote(out, name);
    }
    out.push(']');
}

fn write_node(out: &mut String, node: &Node) {
    out.push_str("    { id = ");
    quote(out, &node.id);
    if let Some(parent) = &node.parent {
        out.push_str(", parent = ");
        quote(out, parent);
    }
    write_names(out, "off", &node.off);
    write_names(out, "removed", &node.removed);
    out.push_str(", components = [");
    for (i, (name, value)) in node.components.iter().enumerate() {
        out.push_str(if i > 0 { ",\n      " } else { "\n      " });
        out.push_str("{ type = ");
        quote(out, name);
        match value {
            None => {}
            Some(value) if fits(value, 0) => {
                out.push_str(", value = ");
                write_value(out, value, false);
            }
            Some(value) => {
                out.push_str(", json = ");
                quote(out, &value.to_json());
            }
        }
        out.push_str(" }");
    }
    if !node.components.is_empty() {
        out.push_str("\n    ");
    }
    out.push_str("] }\n");
}

impl Prefab {
    /// The prefab as `.mdix` text. The same prefab always gives the same text.
    #[must_use]
    pub fn to_mdix(&self) -> String {
        let mut out = String::from(HEADER);
        let _ = write!(
            out,
            "@DATA(\n  format_version = {FORMAT_VERSION}\n  name = "
        );
        quote(&mut out, &self.name);
        out.push_str("\n\n  nodes::\n");
        for node in &self.nodes {
            write_node(&mut out, node);
        }
        out.push_str(")\n");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn written(value: Value) -> String {
        let prefab = Prefab {
            name: "p".into(),
            nodes: vec![Node {
                id: "n".into(),
                components: vec![("t".into(), Some(value))],
                ..Node::default()
            }],
        };
        let text = prefab.to_mdix();
        let start = text.find("type = \"t\", ").unwrap() + "type = \"t\", ".len();
        let end = text[start..].rfind(" }\n    ] }").unwrap() + start;
        text[start..end].to_string()
    }

    fn nested(levels: usize) -> Value {
        (0..levels).fold(Value::Int(1), |v, _| Value::List(vec![v]))
    }

    #[test]
    fn a_whole_file_reads_like_this() {
        let prefab = Prefab {
            name: "Orc".into(),
            nodes: vec![
                Node {
                    id: "Orc".into(),
                    components: vec![("a::Tag".into(), None)],
                    ..Node::default()
                },
                Node {
                    id: "Axe".into(),
                    parent: Some("Orc".into()),
                    off: vec!["x".into()],
                    removed: vec!["y".into(), "z".into()],
                    ..Node::default()
                },
            ],
        };
        let expected = concat!(
            "// Brought to u by MidManStudio\n",
            "@CONFIG(\n  version -> \"1.0.0\"\n  features -> \"data\"\n)\n\n",
            "@DATA(\n  format_version = 1\n  name = \"Orc\"\n\n  nodes::\n",
            "    { id = \"Orc\", components = [\n",
            "      { type = \"a::Tag\" }\n",
            "    ] }\n",
            "    { id = \"Axe\", parent = \"Orc\", off = [\"x\"], removed = [\"y\", \"z\"], components = [] }\n",
            ")\n",
        );
        assert_eq!(prefab.to_mdix(), expected);
    }

    #[test]
    fn scalars_keep_their_kind() {
        assert_eq!(written(Value::Null), "value = null");
        assert_eq!(written(Value::Bool(true)), "value = true");
        assert_eq!(written(Value::Int(-5)), "value = -5");
        assert_eq!(written(Value::Int(3_000_000_000)), "value = 3000000000L");
        assert_eq!(written(Value::Float(2.0)), "value = 2.0");
        assert_eq!(written(Value::Float(f64::NAN)), "value = \"NaN\"");
        assert_eq!(written(Value::Float(f64::INFINITY)), "value = \"Infinity\"");
        assert_eq!(
            written(Value::Float(f64::NEG_INFINITY)),
            "value = \"-Infinity\""
        );
        assert_eq!(
            written(Value::Str("a\"\\\n\r\tb".into())),
            r#"value = "a\"\\\n\r\tb""#
        );
    }

    #[test]
    fn map_keys_are_sorted_and_a_list_takes_one_integer_width() {
        let map = Value::map([("y", Value::Int(2)), ("x", Value::Int(1))]);
        assert_eq!(written(map), "value = { x = 1, y = 2 }");
        assert_eq!(written(Value::Map(Vec::new())), "value = {}");
        let list = Value::List(vec![Value::Int(1), Value::Int(3_000_000_000), Value::Null]);
        assert_eq!(written(list), "value = [1L, 3000000000L, null]");
    }

    #[test]
    fn what_dixscript_refuses_is_written_as_json() {
        let cases = [
            Value::UInt(u64::MAX),
            Value::List(vec![Value::Float(1.0), Value::Float(f64::NAN)]),
            Value::List(vec![Value::Int(1), Value::Str("a".into())]),
            Value::map([("a b", Value::Int(1))]),
            Value::map([("1a", Value::Int(1))]),
            Value::map([("", Value::Int(1))]),
            Value::map([("a", Value::Int(1)), ("a", Value::Int(2))]),
            nested(MAX_NESTING + 1),
        ];
        for value in cases {
            let text = written(value.clone());
            assert!(text.starts_with("json = \""), "{value:?} gave {text}");
        }
        assert!(written(nested(MAX_NESTING)).starts_with("value = [[["));
    }
}
