// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "load.rs"
// ============================================================================
//! [`Prefab::from_mdix`] (feature `dixscript`).

use mid_reflect::Value;
use mid_storage::mdix::{read, DixValue};
use mid_storage::StorageError;

use crate::prefab::{Prefab, PrefabError};

/// DixScript keeps object fields in a hash map, so they are sorted here to
/// make a load the same every time.
fn from_dix(value: &DixValue) -> Value {
    match value {
        DixValue::Null => Value::Null,
        DixValue::Bool(b) => Value::Bool(*b),
        DixValue::Int(i) => Value::Int(i64::from(*i)),
        DixValue::Long(l) => Value::Int(*l),
        DixValue::Float(f) => Value::Float(f64::from(*f)),
        DixValue::Double(d) => Value::Float(*d),
        DixValue::String(s)
        | DixValue::Date(s)
        | DixValue::Timestamp(s)
        | DixValue::HexColor(s)
        | DixValue::Blob(s)
        | DixValue::Regex(s) => Value::Str(s.clone()),
        DixValue::Enum { field_name, .. } => Value::Str(field_name.clone()),
        DixValue::Array(items) | DixValue::Tuple(items) => {
            Value::List(items.iter().map(from_dix).collect())
        }
        DixValue::Object(map) => {
            let mut entries: Vec<(String, Value)> =
                map.iter().map(|(k, v)| (k.clone(), from_dix(v))).collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Map(entries)
        }
    }
}

/// The `@DATA` of a prefab or scene file as a [`Value`]. Reading is `mid_storage::mdix::read`, so a
/// file that reaches outside its own text is refused.
pub(crate) fn read_value(source: &str) -> Result<Value, PrefabError> {
    let data = read(source).map_err(|e| match e {
        // Says "cannot read the file" itself.
        StorageError::Source(why) => PrefabError::Source(why),
        other => PrefabError::Source(other.to_string()),
    })?;
    Ok(Value::Map(
        data.iter().map(|(k, v)| (k.clone(), from_dix(v))).collect(),
    ))
}

impl Prefab {
    /// Reads `.mdix` text. A component's value may be written by hand in any
    /// way DixScript accepts, or as JSON text under `json`. `@IMPORTS`, `@DLM`
    /// and `@SECURITY` are refused.
    ///
    /// # Errors
    /// [`PrefabError::Source`] if the text is refused or cannot be read, and as
    /// [`Prefab::from_value`].
    pub fn from_mdix(source: &str) -> Result<Self, PrefabError> {
        Self::from_value(&read_value(source)?)
    }
}

#[cfg(test)]
mod tests {
    use mid_storage::AssetId;

    use super::*;
    use crate::prefab::Node;
    use crate::reference::{Change, Override, PrefabRef};

    #[test]
    fn an_unreadable_file_is_said_to_be_one_once() {
        let error = crate::Prefab::from_mdix("@DATA(\n  name = x y\n)\n")
            .unwrap_err()
            .to_string();
        assert_eq!(error.matches("cannot read the file").count(), 1, "{error}");
    }

    fn one(value: Value) -> Prefab {
        Prefab::new(
            "p",
            vec![Node {
                id: "n".into(),
                components: vec![("t".into(), Some(value))],
                ..Node::default()
            }],
        )
    }

    /// Equal, except that the order of map entries does not count.
    fn same(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::List(a), Value::List(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
            }
            (Value::Map(a), Value::Map(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .all(|(k, v)| b.iter().any(|(j, w)| j == k && same(v, w)))
            }
            (Value::Float(a), Value::Float(b)) => a.to_bits() == b.to_bits(),
            // A float that is not finite is written as its name.
            (Value::Float(f), Value::Str(s)) => {
                (f.is_nan() && s == "NaN")
                    || (*f == f64::INFINITY && s == "Infinity")
                    || (*f == f64::NEG_INFINITY && s == "-Infinity")
            }
            (a, b) => a == b,
        }
    }

    fn round_trip(value: Value) {
        let prefab = one(value.clone());
        let text = prefab.to_mdix();
        let back = Prefab::from_mdix(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let read = back.nodes[0].components[0].1.as_ref();
        // A component value of null is the one thing told apart from no value.
        assert!(
            read.is_some_and(|read| same(&value, read)),
            "{value:?}\n{read:?}\n{text}"
        );
        assert_eq!(
            back.to_mdix(),
            Prefab::from_mdix(&back.to_mdix()).unwrap().to_mdix()
        );
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }

        fn text(&mut self) -> String {
            const PIECES: [&str; 20] = [
                "a", " ", "\"", "\\", "\n", "\r", "\t", "{", "}", "[", "]", "//", "/*", "@DATA(",
                "é", "𝕏", "\0", "$", "'", "::",
            ];
            (0..self.below(8))
                .map(|_| PIECES[self.below(PIECES.len() as u64) as usize])
                .collect()
        }

        fn key(&mut self) -> String {
            const KEYS: [&str; 16] = [
                "x",
                "y",
                "translation",
                "_a",
                "A1",
                "type",
                "value",
                "from",
                "date",
                "int",
                "string",
                "object",
                "global",
                "enum",
                "id",
                "components",
            ];
            KEYS[self.below(KEYS.len() as u64) as usize].to_string()
        }

        fn float(&mut self) -> f64 {
            const EDGES: [f64; 10] = [
                0.0,
                -0.0,
                1.0,
                -1.5,
                1e-7,
                1.5e300,
                5e-324,
                f64::MAX,
                f64::INFINITY,
                f64::NAN,
            ];
            if self.below(2) == 0 {
                EDGES[self.below(EDGES.len() as u64) as usize]
            } else {
                let f = f64::from_bits(self.below(u64::MAX));
                if f.is_nan() {
                    f64::NAN
                } else {
                    f
                }
            }
        }

        fn int(&mut self) -> Value {
            const EDGES: [i64; 8] = [
                0,
                -1,
                i32::MAX as i64,
                i32::MIN as i64,
                i32::MAX as i64 + 1,
                i64::MAX,
                i64::MIN,
                42,
            ];
            match self.below(10) {
                0 => Value::UInt(u64::MAX - self.below(5)),
                _ => Value::Int(EDGES[self.below(EDGES.len() as u64) as usize]),
            }
        }

        fn scalar(&mut self) -> Value {
            match self.below(5) {
                0 => Value::Null,
                1 => Value::Bool(self.below(2) == 0),
                2 => self.int(),
                3 => Value::Float(self.float()),
                _ => Value::Str(self.text()),
            }
        }

        fn value(&mut self, depth: usize) -> Value {
            if depth == 0 || self.below(3) == 0 {
                return self.scalar();
            }
            if self.below(2) == 0 {
                // Lists mostly of one shape, as a typed Vec is.
                let first = self.value(depth - 1);
                let mut items = vec![first.clone()];
                for _ in 0..self.below(4) {
                    items.push(if self.below(4) == 0 {
                        self.value(depth - 1)
                    } else {
                        first.clone()
                    });
                }
                if self.below(6) == 0 {
                    items.clear();
                }
                Value::List(items)
            } else {
                let mut entries: Vec<(String, Value)> = Vec::new();
                for _ in 0..self.below(5) {
                    let key = self.key();
                    if entries.iter().all(|(k, _)| *k != key) {
                        entries.push((key, self.value(depth - 1)));
                    }
                }
                Value::Map(entries)
            }
        }
    }

    #[test]
    fn a_thousand_random_values_round_trip_through_dixscript() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for _ in 0..1000 {
            let depth = 1 + rng.below(12) as usize;
            round_trip(rng.value(depth));
        }
    }

    #[test]
    fn every_nesting_depth_round_trips() {
        for levels in 0..20 {
            round_trip((0..levels).fold(Value::Int(1), |v, _| Value::List(vec![v])));
            round_trip((0..levels).fold(Value::Int(1), |v, _| Value::map([("a", v)])));
        }
    }

    #[test]
    fn every_reserved_word_works_as_a_field_name() {
        let words = [
            "if",
            "or",
            "and",
            "not",
            "int",
            "hex",
            "chk",
            "let",
            "mut",
            "any",
            "true",
            "null",
            "else",
            "elif",
            "then",
            "enum",
            "date",
            "bool",
            "blob",
            "miss",
            "from",
            "long",
            "false",
            "float",
            "tuple",
            "regex",
            "array",
            "const",
            "string",
            "double",
            "object",
            "return",
            "global",
            "verify",
            "timestamp",
            "from_cloud",
        ];
        for word in words {
            round_trip(Value::map([(word, Value::Int(1))]));
        }
    }

    #[test]
    fn strings_that_look_like_other_things_stay_strings() {
        for text in [
            "2025-12-31",
            "#FF00FF",
            "{a}",
            "$\"a\"",
            "1",
            "true",
            "null",
            "",
        ] {
            round_trip(Value::Str(text.into()));
            round_trip(Value::map([("a", Value::Str(text.into()))]));
        }
    }

    #[test]
    fn a_whole_prefab_round_trips_with_odd_names() {
        let name = "Bad \"name\" \\ with\nlines";
        let prefab = Prefab::new(
            name,
            vec![
                Node {
                    id: name.into(),
                    components: vec![("a::Tag".into(), None)],
                    off: vec!["a::Tag".into()],
                    removed: vec!["b::Gone".into()],
                    ..Node::default()
                },
                Node {
                    id: "child".into(),
                    parent: Some(name.into()),
                    ..Node::default()
                },
            ],
        );
        assert_eq!(Prefab::from_mdix(&prefab.to_mdix()), Ok(prefab));
    }

    #[test]
    fn a_file_written_by_hand_loads() {
        let text = "@DATA(\n  name = \"Orc\"\n  nodes::\n    { id = \"Orc\" }\n    { id = \"Axe\", parent = \"Orc\",\n      components = [ { type = \"t\", value = { b = 2, a = 1 } } ] }\n)\n";
        let prefab = Prefab::from_mdix(text).unwrap();
        assert_eq!(prefab.nodes.len(), 2);
        assert_eq!(
            prefab.nodes[1].components[0].1,
            Some(Value::map([("a", Value::Int(1)), ("b", Value::Int(2))]))
        );
    }

    #[test]
    fn bad_files_are_errors() {
        for text in [
            "",
            "not dixscript {{{",
            "@DATA(\n  name = \"a\"\n)\n",
            "@DATA(\n  name = \"a\"\n  extra = 1\n  nodes::\n    { id = \"a\" }\n)\n",
        ] {
            assert!(Prefab::from_mdix(text).is_err(), "{text:?}");
        }
    }

    #[test]
    fn a_file_that_reaches_outside_its_text_is_refused() {
        for section in ["@IMPORTS", "@DLM", "@SECURITY"] {
            let text = format!(
                "{section}(\n)\n@DATA(\n  name = \"a\"\n  nodes::\n    {{ id = \"a\" }}\n)\n"
            );
            let error = Prefab::from_mdix(&text).unwrap_err().to_string();
            assert!(error.contains(section), "{error}");
        }
    }

    #[test]
    fn variants_and_nested_prefabs_round_trip_through_dixscript() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for _ in 0..300 {
            let prefab = linked(&mut rng);
            prefab
                .validate()
                .unwrap_or_else(|e| panic!("{e}\n{prefab:?}"));
            let text = prefab.to_mdix();
            let back = Prefab::from_mdix(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
            assert_eq!(back.to_mdix(), text);
            assert_eq!(back.id, prefab.id);
            assert_eq!(back.name, prefab.name);
            assert_eq!(back.base, prefab.base);
            assert_eq!(back.nodes, prefab.nodes);
            assert_eq!(back.overrides.len(), prefab.overrides.len());
            for (a, b) in prefab.overrides.iter().zip(&back.overrides) {
                assert_eq!(a.node, b.node, "{text}");
                assert!(same(&a.to_value(), &b.to_value()), "{a:?}\n{b:?}\n{text}");
            }
        }
    }

    fn reference(rng: &mut Rng, name: &str) -> PrefabRef {
        PrefabRef {
            id: (rng.below(2) == 0)
                .then(|| AssetId::from_u128(u128::from(rng.below(u64::MAX - 8)) + 8).unwrap()),
            name: format!("{name}{}", rng.text()),
        }
    }

    /// A variant, or a plain prefab with a nested one, with any of the kinds
    /// of override.
    fn linked(rng: &mut Rng) -> Prefab {
        let variant = rng.below(2) == 0;
        let base = variant.then(|| reference(rng, "base"));
        let mut nodes = Vec::new();
        if !variant {
            nodes.push(Node {
                id: "root".into(),
                ..Node::default()
            });
        }
        if !variant || rng.below(2) == 0 {
            nodes.push(Node {
                id: "inner".into(),
                parent: Some("root".into()),
                prefab: Some(reference(rng, "nested")),
                ..Node::default()
            });
        }
        let overrides = (0..rng.below(5))
            .map(|_| {
                let component = format!("c{}", rng.below(3));
                let change = match rng.below(5) {
                    0 => Change::Field {
                        component,
                        path: "a.b".into(),
                        value: rng.value(4),
                    },
                    1 => Change::Set {
                        component,
                        value: (rng.below(3) > 0).then(|| rng.value(4)),
                    },
                    2 => Change::Remove { component },
                    3 => Change::Switch {
                        component,
                        on: rng.below(2) == 0,
                    },
                    _ => Change::RemoveNode,
                };
                Override::new("inner/deep", change)
            })
            .collect::<Vec<_>>();
        // A plain prefab may only override what it nests.
        let overrides = if variant || nodes.iter().any(|n| n.prefab.is_some()) {
            overrides
        } else {
            Vec::new()
        };
        Prefab {
            name: "p".into(),
            id: (rng.below(2) == 0).then(|| AssetId::from_u128(1).unwrap()),
            base,
            overrides,
            nodes,
        }
    }
}
