// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-name.md, section "reflect.rs"
// ============================================================================
//! [`Name`] as a reflected Sparse Shell component, so that the remote protocol,
//! an inspector and a scene file can read and write it.

use mid_ecs::reflect::register_shell_component;
use mid_reflect::{
    private, ErrorKind, Field, Kind, Reflect, ReflectError, RegistryError, Ty, TypeInfo,
    TypeRegistry, Value,
};

use crate::name::Name;

/// The name `Name` is registered under.
pub const NAME_TYPE: &str = "mid_name::Name";

/// The one field of the reflected form.
const FIELD: &str = "name";

/// A hand-written implementation: the struct keeps a hash that the reflected
/// form leaves out, and building one from a value must refuse the empty
/// string, which the field-by-field macro cannot do.
impl Reflect for Name {
    fn ty() -> Ty {
        Ty::Named(NAME_TYPE.to_string())
    }

    fn info() -> Option<TypeInfo> {
        Some(TypeInfo {
            name: NAME_TYPE.to_string(),
            kind: Kind::Struct(vec![Field {
                name: FIELD.to_string(),
                ty: Ty::Str,
            }]),
        })
    }

    fn register_types(registry: &mut TypeRegistry) {
        // Its only field is a `String`, which has nothing to register.
        registry.insert_named::<Self>();
    }

    /// `{"name": "Arm"}`.
    fn to_value(&self) -> Value {
        Value::map([(FIELD, Value::from(self.as_str()))])
    }

    /// # Errors
    /// The usual shape errors, and an out-of-range error at `name` for the
    /// empty string.
    fn from_value(value: &Value) -> Result<Self, ReflectError> {
        let entries = private::expect_map(value, NAME_TYPE)?;
        private::check_fields(entries, &[FIELD])?;
        let text =
            String::from_value(private::field(entries, FIELD)?).map_err(|e| e.at_field(FIELD))?;
        Name::new(text).map_err(|_| {
            ReflectError::new(ErrorKind::OutOfRange {
                expected: "a non-empty name",
                found: "\"\"".to_string(),
            })
            .at_field(FIELD)
        })
    }
}

/// Registers [`Name`] in `registry` as a Sparse Shell component, under
/// [`NAME_TYPE`]. Registering it again changes nothing.
///
/// # Errors
/// [`RegistryError`] if another type already holds the name.
pub fn register_name(registry: &mut TypeRegistry) -> Result<(), RegistryError> {
    register_shell_component::<Name>(registry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mid_ecs::World;

    fn value(json: &str) -> Value {
        Value::from_json(json).unwrap()
    }

    #[test]
    fn the_value_is_an_object_with_one_field() {
        let name = Name::new("Arm").unwrap();
        assert_eq!(name.to_value().to_json(), r#"{"name":"Arm"}"#);
        assert_eq!(Name::from_value(&name.to_value()).unwrap(), name);
    }

    #[test]
    fn the_hash_is_not_in_the_value() {
        let text = Name::new("Arm").unwrap().to_value().to_json();
        assert!(!text.contains("hash"), "{text}");
    }

    #[test]
    fn a_value_with_the_wrong_shape_is_refused() {
        for json in [
            r#""Arm""#,
            r#"{}"#,
            r#"{"name":1}"#,
            r#"{"name":"Arm","extra":1}"#,
            r#"[]"#,
            r#"null"#,
        ] {
            assert!(Name::from_value(&value(json)).is_err(), "{json}");
        }
    }

    #[test]
    fn an_empty_name_is_refused_at_the_field() {
        let error = Name::from_value(&value(r#"{"name":""}"#)).unwrap_err();
        assert_eq!(error.path_string(), "name");
        assert!(matches!(error.kind, ErrorKind::OutOfRange { .. }));
        assert!(error.to_string().contains("non-empty"), "{error}");
    }

    #[test]
    fn a_missing_field_and_an_unknown_one_are_named() {
        let missing = Name::from_value(&value("{}")).unwrap_err();
        assert!(matches!(missing.kind, ErrorKind::MissingField(ref f) if f == "name"));
        let unknown = Name::from_value(&value(r#"{"name":"a","x":1}"#)).unwrap_err();
        assert!(matches!(unknown.kind, ErrorKind::UnknownField(ref f) if f == "x"));
    }

    #[test]
    fn the_schema_says_struct_with_a_string_field() {
        let mut registry = TypeRegistry::new();
        register_name(&mut registry).unwrap();
        let schema = registry.get(NAME_TYPE).unwrap().info().to_value();
        assert_eq!(
            schema.to_json(),
            r#"{"kind":"struct","fields":[{"name":"name","type":"String"}]}"#
        );
    }

    #[test]
    fn registering_twice_changes_nothing() {
        let mut registry = TypeRegistry::new();
        register_name(&mut registry).unwrap();
        register_name(&mut registry).unwrap();
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn a_registered_name_reads_and_writes_through_the_world() {
        let mut registry = TypeRegistry::new();
        register_name(&mut registry).unwrap();
        let data = registry
            .get(NAME_TYPE)
            .unwrap()
            .data::<mid_ecs::ReflectComponent>()
            .unwrap();

        let mut world = World::new();
        let e = world.spawn();
        assert_eq!(data.get(&world, e), None);
        data.insert(&mut world, e, &value(r#"{"name":"Arm"}"#))
            .unwrap();
        assert_eq!(world.get::<Name>(e).unwrap().as_str(), "Arm");
        assert_eq!(data.get(&world, e).unwrap().to_json(), r#"{"name":"Arm"}"#);

        // An empty name through the bridge changes nothing.
        assert!(data.apply(&mut world, e, &value(r#"{"name":""}"#)).is_err());
        assert_eq!(world.get::<Name>(e).unwrap().as_str(), "Arm");

        // A rename through a field path keeps the cached hash in step.
        data.set_path(&mut world, e, "name", Value::from("Leg"))
            .unwrap();
        let name = world.get::<Name>(e).unwrap();
        assert_eq!(name.as_str(), "Leg");
        assert_eq!(name.hash_value(), Name::hash_of("Leg"));
    }
}
