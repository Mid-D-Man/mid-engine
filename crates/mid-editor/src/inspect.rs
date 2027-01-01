// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "inspect.rs"
// ============================================================================
//! The inspector's rows: an entity's components and their fields, read
//! through reflection and turned into lines of text. On a prefab instance, one
//! line names the prefab, and the components that differ from what was spawned
//! are marked.

use std::any::TypeId;

use mid_ecs::{Entity, World};
use mid_name::WorldNames;
use mid_prefab::{Change, Changes, INSTANCE_TYPE, MEMBER_TYPE};
use mid_reflect::{Kind, Reflect, Registration, Ty, TypeRegistry, Value};

/// How deep fields are followed before a value is shown as it is.
const MAX_DEPTH: u8 = 6;
/// How many list items one line shows.
const MAX_ITEMS: usize = 8;
/// Components that are results of others, so read only and large: they show as
/// one line, the position they put the entity at.
const COLLAPSED: [&str; 2] = ["mid_ecs::GlobalTransform", "mid_ecs::GlobalTransformLWC"];

/// The widest range a number can be typed or dragged to. It keeps a value the
/// component holds as `f32` finite.
const LIMIT: f64 = 1.0e9;

/// A number in a line that the inspector can write back.
#[derive(Clone, Debug, PartialEq)]
pub struct Number {
    /// Where it is inside the component (`translation.x`).
    pub path: String,
    /// What it holds now.
    pub value: f64,
    /// The least it can be set to.
    pub min: f64,
    /// The most it can be set to.
    pub max: f64,
}

/// One line of the inspector.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    /// How far the line is indented, in levels.
    pub indent: u8,
    /// The component or field name.
    pub label: String,
    /// The value, or empty when the line only introduces fields below it.
    pub text: String,
    /// Whether the line names a component rather than a field.
    pub header: bool,
    /// For the line of a component that can be switched off and on (its type
    /// was opted in with `World::register_toggleable`), the type and whether
    /// the component is on; `None` for any other line.
    pub toggle: Option<Toggle>,
    /// The registered name of the component the line belongs to; empty for a
    /// line that belongs to none.
    pub component: String,
    /// The numbers of the line that can be edited, in the order `text` shows
    /// them. Empty for a line that is read only.
    pub numbers: Vec<Number>,
    /// On the line of a component of a prefab instance that differs from what
    /// was spawned, or that was taken away, the component's type.
    pub changed: Option<TypeId>,
}

/// The state of a component that can be switched off, as a line shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Toggle {
    /// The component's type, what `World::set_component_enabled_by_type` takes.
    pub type_id: TypeId,
    /// Whether the component is on. An off component is still listed, with
    /// its value, because by handle it is still there.
    pub on: bool,
}

/// The toggle state of `entity`'s component registered as `name`, if its
/// type can be switched.
fn toggle_of(world: &World, registry: &TypeRegistry, name: &str, entity: Entity) -> Option<Toggle> {
    let type_id = registry.get(name)?.type_id();
    if !world.is_toggleable_type(type_id) {
        return None;
    }
    Some(Toggle {
        type_id,
        on: world.is_component_enabled_by_type(entity, type_id)?,
    })
}

/// The name a component is shown under: the registered name without its
/// namespace.
fn short(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

/// The rows for `entity`: every registered component it holds, then a line
/// counting the ones that are not registered. Empty if it is not alive.
pub fn rows(
    world: &World,
    registry: &TypeRegistry,
    entity: Entity,
    changes: Option<&Changes>,
) -> Vec<Row> {
    let Some(reflection) = world.reflect_entity(registry, entity) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (name, value) in &reflection.components {
        // The engine's own notes on a prefab instance: `mark` says what they
        // mean in one line.
        if name == MEMBER_TYPE || name == INSTANCE_TYPE {
            continue;
        }
        let ty = Ty::Named(name.clone());
        if COLLAPSED.contains(&name.as_str()) {
            if let Some(text) = translation_text(world, registry, &ty, value) {
                out.push(Row {
                    indent: 0,
                    label: short(name).to_string(),
                    text: format!("pos {text}"),
                    header: true,
                    toggle: toggle_of(world, registry, name, entity),
                    component: name.clone(),
                    numbers: Vec::new(),
                    changed: None,
                });
                continue;
            }
        }
        // A derived component is rewritten from others, so nothing typed into
        // it would stay.
        let derived = COLLAPSED.contains(&name.as_str());
        match inline(world, registry, &ty, value) {
            Some(text) => out.push(Row {
                indent: 0,
                label: short(name).to_string(),
                text,
                header: true,
                toggle: toggle_of(world, registry, name, entity),
                component: name.clone(),
                numbers: if derived {
                    Vec::new()
                } else {
                    numbers(registry, name, &ty, value, "")
                },
                changed: None,
            }),
            None => {
                out.push(Row {
                    indent: 0,
                    label: short(name).to_string(),
                    text: String::new(),
                    header: true,
                    toggle: toggle_of(world, registry, name, entity),
                    component: name.clone(),
                    numbers: Vec::new(),
                    changed: None,
                });
                let at = Part {
                    component: name,
                    editable: !derived,
                };
                fields(world, registry, &at, &ty, value, "", 1, &mut out);
            }
        }
    }
    if reflection.unreflected > 0 {
        out.push(Row {
            indent: 0,
            label: format!("{} more not shown", reflection.unreflected),
            text: String::new(),
            header: false,
            toggle: None,
            component: String::new(),
            numbers: Vec::new(),
            changed: None,
        });
    }
    if let Some(changes) = changes {
        mark(registry, entity, changes, &mut out);
    }
    out
}

/// On an entity of a prefab instance, `changes` being what differs from what
/// was spawned: puts a line naming the prefab at the
/// head of `rows`, marks the lines of the components that differ from what was
/// spawned, and adds a line for each one that was taken away.
fn mark(registry: &TypeRegistry, entity: Entity, changes: &Changes, rows: &mut Vec<Row>) {
    let address = changes
        .nodes
        .iter()
        .find(|(_, e)| *e == entity)
        .map(|(address, _)| address.as_str());
    let type_of = |name: &str| registry.get(name).map(|r| r.type_id());
    let mine = changes
        .overrides
        .iter()
        .filter(|o| Some(o.node.as_str()) == address);
    for change in mine {
        let Some(component) = change.change.component() else {
            continue;
        };
        let header = rows
            .iter_mut()
            .find(|r| r.header && r.component == component);
        if let Some(row) = header {
            row.changed = type_of(component);
        } else if matches!(change.change, Change::Remove { .. }) {
            rows.push(Row {
                indent: 0,
                label: short(component).to_string(),
                text: "removed".to_string(),
                header: true,
                toggle: None,
                component: component.to_string(),
                numbers: Vec::new(),
                changed: type_of(component),
            });
        }
    }
    let head = Row {
        indent: 0,
        label: "Prefab".to_string(),
        text: summary(changes, entity, address.is_none()),
        header: true,
        toggle: None,
        component: String::new(),
        numbers: Vec::new(),
        changed: None,
    };
    rows.insert(0, head);
}

/// What the prefab line says: the prefab, and on its root how much of the
/// instance was changed.
fn summary(changes: &Changes, entity: Entity, added: bool) -> String {
    let mut text = changes.prefab.clone();
    if added {
        text.push_str(", added");
    } else if changes.root == entity {
        if !changes.overrides.is_empty() {
            text.push_str(&format!(", {} changed", changes.overrides.len()));
        }
        if !changes.added.is_empty() {
            text.push_str(&format!(", {} added", changes.added.len()));
        }
    }
    text
}

/// `field` under `path`.
fn join(path: &str, field: &str) -> String {
    if path.is_empty() {
        field.to_string()
    } else {
        format!("{path}.{field}")
    }
}

/// The range of the number at `path` of `component`.
fn range(component: &str, path: &str) -> (f64, f64) {
    match component {
        // A shape cannot be less than nothing across.
        "mid_editor::BoxShape" if path.starts_with("half") => (0.0, LIMIT),
        "mid_editor::SphereShape" | "mid_editor::CapsuleShape" => (0.0, LIMIT),
        // A body weighs something, and keeps none to all of its speed.
        "mid_editor::PhysicsBody" if path == "mass" => (0.01, LIMIT),
        "mid_editor::PhysicsBody" if path == "bounce" => (0.0, 1.0),
        _ => (-LIMIT, LIMIT),
    }
}

/// The numbers of `value` that can be edited one by one, when all of it is
/// numbers: a float, or a struct of up to four floats. A quaternion is left
/// out, because changing one of its parts alone leaves it not a rotation.
fn numbers(
    registry: &TypeRegistry,
    component: &str,
    ty: &Ty,
    value: &Value,
    path: &str,
) -> Vec<Number> {
    let number = |path: String, value: &Value| {
        let value = value.as_f64().filter(|v| v.is_finite())?;
        let (min, max) = range(component, &path);
        Some(Number {
            path,
            value,
            min,
            max,
        })
    };
    match ty {
        Ty::Float { .. } => number(path.to_string(), value).into_iter().collect(),
        Ty::Named(name) if name != "mid_math::Quat" && name != "mid_math::DQuat" => {
            match registry.get(name).map(|r| &r.info().kind) {
                Some(Kind::Newtype(inner)) => numbers(registry, component, inner, value, path),
                Some(Kind::Struct(list))
                    if list.len() <= 4 && list.iter().all(|f| matches!(f.ty, Ty::Float { .. })) =>
                {
                    let all: Option<Vec<Number>> = list
                        .iter()
                        .map(|f| number(join(path, &f.name), value.get(&f.name)?))
                        .collect();
                    all.unwrap_or_default()
                }
                _ => Vec::new(),
            }
        }
        _ => Vec::new(),
    }
}

/// The `translation` of a newtype around a transform struct, as one line.
fn translation_text(
    world: &World,
    registry: &TypeRegistry,
    ty: &Ty,
    value: &Value,
) -> Option<String> {
    let Kind::Newtype(inner) = &registration(registry, ty)?.info().kind else {
        return None;
    };
    let Kind::Struct(list) = &registration(registry, inner)?.info().kind else {
        return None;
    };
    let field = list.iter().find(|f| f.name == "translation")?;
    inline(world, registry, &field.ty, value.get("translation")?)
}

fn registration<'r>(registry: &'r TypeRegistry, ty: &Ty) -> Option<&'r Registration> {
    match ty {
        Ty::Named(name) => registry.get(name),
        _ => None,
    }
}

/// The component whose fields are being listed.
struct Part<'a> {
    component: &'a str,
    editable: bool,
}

/// Adds a line for each field of the struct `ty` (through newtypes), at
/// `indent`; `path` is where `value` is inside the component.
#[allow(clippy::too_many_arguments)]
fn fields(
    world: &World,
    registry: &TypeRegistry,
    part: &Part<'_>,
    ty: &Ty,
    value: &Value,
    path: &str,
    indent: u8,
    out: &mut Vec<Row>,
) {
    if indent > MAX_DEPTH {
        return;
    }
    let Some(reg) = registration(registry, ty) else {
        return;
    };
    match &reg.info().kind {
        Kind::Newtype(inner) => fields(world, registry, part, inner, value, path, indent, out),
        Kind::Struct(list) => {
            for field in list {
                let Some(v) = value.get(&field.name) else {
                    continue;
                };
                let at = join(path, &field.name);
                match inline(world, registry, &field.ty, v) {
                    Some(text) => out.push(Row {
                        indent,
                        label: field.name.clone(),
                        text,
                        header: false,
                        toggle: None,
                        component: part.component.to_string(),
                        numbers: if part.editable {
                            numbers(registry, part.component, &field.ty, v, &at)
                        } else {
                            Vec::new()
                        },
                        changed: None,
                    }),
                    None => {
                        out.push(Row {
                            indent,
                            label: field.name.clone(),
                            text: String::new(),
                            header: false,
                            toggle: None,
                            component: part.component.to_string(),
                            numbers: Vec::new(),
                            changed: None,
                        });
                        fields(world, registry, part, &field.ty, v, &at, indent + 1, out);
                    }
                }
            }
        }
        Kind::Enum(_) => {}
    }
}

fn is_primitive(ty: &Ty) -> bool {
    matches!(ty, Ty::Bool | Ty::Int { .. } | Ty::Float { .. } | Ty::Str)
}

fn float_text(f: f64) -> String {
    if f.is_finite() {
        format!("{f:.2}")
    } else {
        "nan".to_string()
    }
}

/// An entity value as the name of the entity it stands for.
fn entity_text(world: &World, value: &Value) -> String {
    match Entity::from_value(value) {
        Ok(e) if world.is_alive(e) => match world.name_of(e) {
            Some(name) => name.to_string(),
            None => format!("Entity {}", e.as_ffi() & 0xFFFF_FFFF),
        },
        Ok(_) => "dead".to_string(),
        Err(_) => "?".to_string(),
    }
}

/// `value` as one line of text, or `None` when it has parts that need their
/// own lines.
fn inline(world: &World, registry: &TypeRegistry, ty: &Ty, value: &Value) -> Option<String> {
    match ty {
        Ty::Bool => value.as_bool().map(|b| b.to_string()),
        Ty::Int { .. } => value
            .as_i64()
            .map(|n| n.to_string())
            .or_else(|| value.as_u64().map(|n| n.to_string())),
        Ty::Float { .. } => value.as_f64().map(float_text),
        Ty::Str => value.as_str().map(str::to_string),
        Ty::Option(inner) => match value {
            Value::Null => Some("none".to_string()),
            other => inline(world, registry, inner, other),
        },
        Ty::List(inner) | Ty::Array(inner, _) => {
            let items = value.as_list()?;
            if items.is_empty() {
                return Some("empty".to_string());
            }
            let mut parts = Vec::new();
            for item in items.iter().take(MAX_ITEMS) {
                parts.push(inline(world, registry, inner, item)?);
            }
            let mut text = parts.join(", ");
            if items.len() > MAX_ITEMS {
                text.push_str(&format!(", and {} more", items.len() - MAX_ITEMS));
            }
            Some(text)
        }
        Ty::Named(name) => match name.as_str() {
            "mid_ecs::Entity" => Some(entity_text(world, value)),
            "mid_editor::Rgba" => value.as_u64().map(|n| format!("#{n:08X}")),
            _ => {
                let reg = registry.get(name)?;
                match &reg.info().kind {
                    Kind::Newtype(inner) => inline(world, registry, inner, value),
                    Kind::Enum(_) => value.as_str().map(str::to_string),
                    Kind::Struct(list) => {
                        if list.len() > 4 || !list.iter().all(|f| is_primitive(&f.ty)) {
                            return None;
                        }
                        let mut parts = Vec::new();
                        for f in list {
                            parts.push(inline(world, registry, &f.ty, value.get(&f.name)?)?);
                        }
                        Some(parts.join("  "))
                    }
                }
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::registry;
    use crate::scene::spawn_demo;
    use mid_name::Name;

    const DERIVED_PART: Part<'static> = Part {
        component: "mid_ecs::GlobalTransform",
        editable: false,
    };

    fn demo() -> (World, TypeRegistry) {
        let mut w = World::new();
        w.enable_hierarchy();
        spawn_demo(&mut w, 9);
        w.propagate_transforms();
        (w, registry())
    }

    fn find(w: &World, name: &str) -> Entity {
        w.query::<Name>()
            .find(|(_, n)| n.as_str() == name)
            .map(|(e, _)| e)
            .unwrap()
    }

    fn text_of(rows: &[Row], label: &str) -> String {
        rows.iter()
            .find(|r| r.label == label)
            .unwrap_or_else(|| panic!("no row {label} in {rows:?}"))
            .text
            .clone()
    }

    #[test]
    fn a_dead_entity_has_no_rows() {
        let (mut w, r) = demo();
        let e = find(&w, "Cube");
        w.despawn(e);
        assert!(rows(&w, &r, e, None).is_empty());
    }

    #[test]
    fn components_are_headers_and_their_fields_are_not() {
        let (w, r) = demo();
        let rows = rows(&w, &r, find(&w, "Cube.001"), None);
        let headers: Vec<&str> = rows
            .iter()
            .filter(|r| r.header)
            .map(|r| r.label.as_str())
            .collect();
        for want in [
            "Name",
            "LocalTransform",
            "GlobalTransform",
            "ChildOf",
            "BoxShape",
            "Bob",
        ] {
            assert!(headers.contains(&want), "{want} in {headers:?}");
        }
        assert!(rows
            .iter()
            .filter(|r| !r.header)
            .all(|r| r.indent >= 1 || r.label.contains("not shown")));
    }

    #[test]
    fn simple_components_fit_on_their_header_line() {
        let (w, r) = demo();
        let rows = rows(&w, &r, find(&w, "Cube.003"), None);
        assert_eq!(text_of(&rows, "Name"), "Cube.003");
        assert_eq!(
            text_of(&rows, "ChildOf"),
            "Cube.002",
            "a parent shows as its name"
        );
    }

    #[test]
    fn a_parent_lists_its_children_by_name() {
        let (w, r) = demo();
        let rows = rows(&w, &r, find(&w, "Cube"), None);
        assert_eq!(text_of(&rows, "Children"), "Cube.001, Cube.002");
    }

    #[test]
    fn vectors_and_quaternions_are_one_line_of_numbers() {
        let (w, r) = demo();
        let rows = rows(&w, &r, find(&w, "Cube.004"), None);
        assert_eq!(text_of(&rows, "translation"), "0.00  0.50  0.00");
        assert_eq!(text_of(&rows, "rotation"), "0.00  0.00  0.00  1.00");
        assert_eq!(text_of(&rows, "scale"), "1.00  1.00  1.00");
        let local = rows
            .iter()
            .position(|r| r.label == "LocalTransform")
            .unwrap();
        let translation = rows.iter().position(|r| r.label == "translation").unwrap();
        assert!(translation > local);
        assert_eq!(rows[translation].indent, 1);
    }

    #[test]
    fn nested_structs_get_their_own_lines_one_level_deeper() {
        let (w, r) = demo();
        let value = w
            .get_static::<mid_ecs::GlobalTransform>(find(&w, "Cube"))
            .unwrap()
            .to_value();
        let mut out = Vec::new();
        fields(
            &w,
            &r,
            &DERIVED_PART,
            &Ty::Named("mid_ecs::GlobalTransform".into()),
            &value,
            "",
            1,
            &mut out,
        );
        let labels: Vec<&str> = out.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(labels, vec!["x_axis", "y_axis", "z_axis", "translation"]);
        assert!(out.iter().all(|r| r.indent == 1 && !r.header));
        assert_eq!(out[0].text, "1.00  0.00  0.00");
    }

    #[test]
    fn a_derived_transform_is_one_line_with_its_position() {
        let (w, r) = demo();
        let rows = rows(&w, &r, find(&w, "Cube.004"), None);
        assert_eq!(text_of(&rows, "GlobalTransform"), "pos 0.00  0.50  0.00");
        assert!(
            rows.iter().all(|r| r.label != "x_axis"),
            "its matrix is not listed"
        );
        assert!(
            rows.iter()
                .find(|r| r.label == "GlobalTransform")
                .unwrap()
                .header
        );
    }

    #[test]
    fn the_floats_of_a_component_can_be_edited_and_nothing_else() {
        let (w, r) = demo();
        let rows = rows(&w, &r, find(&w, "Cube.001"), None);
        let paths = |label: &str| -> Vec<String> {
            rows.iter()
                .find(|r| r.label == label)
                .unwrap_or_else(|| panic!("no row {label}"))
                .numbers
                .iter()
                .map(|n| n.path.clone())
                .collect()
        };
        assert_eq!(
            paths("translation"),
            ["translation.x", "translation.y", "translation.z"]
        );
        assert_eq!(paths("scale"), ["scale.x", "scale.y", "scale.z"]);
        assert_eq!(paths("half"), ["half.x", "half.y", "half.z"]);
        assert_eq!(paths("Bob"), ["base_y", "phase"]);
        // A quaternion, a color, a name, an entity, a derived transform.
        for label in ["rotation", "color", "Name", "ChildOf", "GlobalTransform"] {
            assert!(paths(label).is_empty(), "{label}");
        }
        for row in &rows {
            for n in &row.numbers {
                assert!(n.min <= n.value && n.value <= n.max, "{n:?}");
                assert!((n.min as f32).is_finite() && (n.max as f32).is_finite());
            }
        }
        let half = rows.iter().find(|r| r.label == "half").unwrap();
        assert_eq!(half.component, "mid_editor::BoxShape");
        assert_eq!(half.numbers[0].min, 0.0, "a box is not less than nothing");
    }

    #[test]
    fn colors_show_as_hex() {
        let (w, r) = demo();
        let rows = rows(&w, &r, find(&w, "Cube"), None);
        assert_eq!(text_of(&rows, "color"), "#E57373FF");
    }

    #[test]
    fn a_component_without_registration_is_counted_not_listed() {
        struct Hidden;
        let (mut w, r) = demo();
        let e = find(&w, "Cube");
        w.insert_static(e, Hidden);
        let rows = rows(&w, &r, e, None);
        assert_eq!(rows.last().unwrap().label, "1 more not shown");
    }

    #[test]
    fn a_dead_parent_shows_as_dead_not_as_a_number() {
        let (mut w, r) = demo();
        let child = find(&w, "Cube.003");
        let two = find(&w, "Cube.002");
        // Keep the component but point it at a stale handle.
        let stale = w.spawn();
        w.despawn(stale);
        w.get_static_mut::<mid_ecs::ChildOf>(child).unwrap().0 = stale;
        let rows = rows(&w, &r, child, None);
        assert_eq!(text_of(&rows, "ChildOf"), "dead");
        let _ = two;
    }

    #[test]
    fn long_lists_are_cut_with_a_count() {
        let (w, r) = demo();
        let value = Value::List((0..12).map(|n| Value::Int(n)).collect());
        let ty = Ty::List(Box::new(Ty::Int {
            bits: 32,
            signed: true,
        }));
        let text = inline(&w, &r, &ty, &value).unwrap();
        assert!(text.starts_with("0, 1, 2"));
        assert!(text.ends_with("and 4 more"), "{text}");
        let empty = inline(&w, &r, &ty, &Value::List(vec![])).unwrap();
        assert_eq!(empty, "empty");
    }

    #[test]
    fn depth_is_bounded() {
        let (w, r) = demo();
        let mut out = Vec::new();
        fields(
            &w,
            &r,
            &DERIVED_PART,
            &Ty::Named("mid_ecs::GlobalTransform".into()),
            &w.get_static::<mid_ecs::GlobalTransform>(find(&w, "Cube"))
                .unwrap()
                .to_value(),
            "",
            MAX_DEPTH + 1,
            &mut out,
        );
        assert!(out.is_empty());
    }
}
