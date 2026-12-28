// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-editor.md, section "components.rs"
// ============================================================================
//! The components the editor's own scenes are made of, and the reflection
//! registry that knows them and the engine's.

use mid_ecs::reflect::{register_component, register_core_components};
use mid_math::Vec3;
use mid_name::register_name;
use mid_reflect::{impl_reflect_newtype, impl_reflect_struct, TypeRegistry};

/// A color, `0xRRGGBBAA`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rgba(pub u32);
impl_reflect_newtype!("mid_editor::Rgba" => Rgba(u32));

/// A box the viewport draws as a wireframe, around the entity's origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxShape {
    /// Half the box's size on each axis, before the entity's own scale.
    pub half: Vec3,
    /// The outline color.
    pub color: Rgba,
}
impl_reflect_struct!("mid_editor::BoxShape" => BoxShape { half: Vec3, color: Rgba });

/// A sphere to draw, around the entity's origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereShape {
    /// The radius, before the entity's own scale.
    pub radius: f32,
    /// The outline color.
    pub color: Rgba,
}
impl_reflect_struct!("mid_editor::SphereShape" => SphereShape { radius: f32, color: Rgba });

/// A capsule to draw: a cylinder along the entity's own up axis with a half
/// sphere on each end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapsuleShape {
    /// The radius of the cylinder and its ends, before the entity's scale.
    pub radius: f32,
    /// Half the length of the cylinder: from the origin to an end's center.
    pub half_height: f32,
    /// The outline color.
    pub color: Rgba,
}
impl_reflect_struct!("mid_editor::CapsuleShape" => CapsuleShape { radius: f32, half_height: f32, color: Rgba });

/// Makes a top level shape fall and collide while playing. Without one, or
/// switched off, a shape stays where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsBody {
    /// How much it weighs. Above zero.
    pub mass: f32,
    /// How much of its speed it keeps when it hits something, 0 to 1.
    pub bounce: f32,
}
impl_reflect_struct!("mid_editor::PhysicsBody" => PhysicsBody { mass: f32, bounce: f32 });

/// Makes an entity bob and turn while the world is playing: its local height
/// follows `base_y` plus a sine, its local yaw follows time, out of step with
/// other entities by `phase`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bob {
    /// The local height the bob is around.
    pub base_y: f32,
    /// Offset in radians, so neighbours move out of step.
    pub phase: f32,
}
impl_reflect_struct!("mid_editor::Bob" => Bob { base_y: f32, phase: f32 });

/// A registry that knows the engine's own components and the editor's.
pub fn registry() -> TypeRegistry {
    let mut registry = TypeRegistry::new();
    // The names are distinct and these types register once, so none of these
    // can fail; `expect` states that.
    register_core_components(&mut registry).expect("core component names are distinct");
    // The name an entity shows in the hierarchy is `mid_name::Name`, a Sparse
    // Shell component, so it is registered by that crate.
    register_name(&mut registry).expect("the name component is registered once");
    register_component::<BoxShape>(&mut registry).expect("editor component names are distinct");
    register_component::<SphereShape>(&mut registry).expect("editor component names are distinct");
    register_component::<CapsuleShape>(&mut registry).expect("editor component names are distinct");
    register_component::<PhysicsBody>(&mut registry).expect("editor component names are distinct");
    register_component::<Bob>(&mut registry).expect("editor component names are distinct");
    // Where a placed prefab's entities came from.
    mid_prefab::register(&mut registry).expect("the prefab component is registered once");
    registry
}

#[cfg(test)]
mod tests {
    use super::*;
    use mid_name::Name;
    use mid_reflect::{Reflect, Value};

    #[test]
    fn the_registry_knows_every_component_by_name() {
        let r = registry();
        for name in [
            "mid_ecs::LocalTransform",
            "mid_ecs::GlobalTransform",
            "mid_ecs::ChildOf",
            "mid_ecs::Children",
            "mid_name::Name",
            "mid_editor::BoxShape",
            "mid_editor::Bob",
        ] {
            assert!(
                r.data_by_name::<mid_ecs::ReflectComponent>(name).is_some(),
                "{name}"
            );
        }
        assert!(r.get("mid_editor::Rgba").is_some());
    }

    #[test]
    fn components_round_trip_through_values() {
        let shape = BoxShape {
            half: Vec3::new(0.5, 1.0, 0.25),
            color: Rgba(0x11223344),
        };
        assert_eq!(BoxShape::from_value(&shape.to_value()).unwrap(), shape);
        let name = Name::new("Cube").unwrap();
        assert_eq!(name.to_value(), Value::map([("name", Value::from("Cube"))]));
        assert_eq!(Name::from_value(&name.to_value()).unwrap(), name);
        let bob = Bob {
            base_y: 0.5,
            phase: 1.4,
        };
        assert_eq!(Bob::from_value(&bob.to_value()).unwrap(), bob);
    }
}
