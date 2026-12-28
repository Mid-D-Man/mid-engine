// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-prefab.md, section "testing.rs"
// ============================================================================
//! Test components, a world that knows them, and a small random source.

use mid_ecs::reflect::{register_component, register_core_components, register_shell_component};
use mid_ecs::{register_map_entities, Entity, EntityMapper, MapEntities, World};
use mid_name::register_name;
use mid_reflect::{impl_reflect_newtype, impl_reflect_struct, TypeRegistry};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Health {
    pub current: i32,
    pub max: i32,
}
impl_reflect_struct!("test::Health" => Health { current: i32, max: i32 });

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target(pub Entity);
impl_reflect_newtype!("test::Target" => Target(Entity));

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Follow {
    pub leader: Option<Entity>,
    pub buddies: Vec<Entity>,
    pub speed: f32,
}
impl_reflect_struct!("test::Follow" => Follow {
    leader: Option<Entity>,
    buddies: Vec<Entity>,
    speed: f32
});

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Tag {}
impl_reflect_struct!("test::Tag" => Tag {});

/// What a `.mdix` file finds hard: text, floats and integers past `i64`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stats {
    pub title: String,
    pub ratio: f64,
    pub big: u64,
    pub values: Vec<i64>,
}
impl_reflect_struct!("test::Stats" => Stats {
    title: String,
    ratio: f64,
    big: u64,
    values: Vec<i64>
});

/// A handle kept as a number, which only the type's own mapping finds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawLink(pub u64);
impl_reflect_newtype!("test::RawLink" => RawLink(u64));
impl MapEntities for RawLink {
    fn map_entities(&mut self, mapper: &mut dyn EntityMapper) {
        self.0 = mapper.map_entity(Entity::from_ffi(self.0)).as_ffi();
    }
}

/// Not in the registry.
#[allow(dead_code)]
pub struct Unregistered(pub u8);

/// The core components, `Name`, the member mark and the types above.
pub fn registry() -> TypeRegistry {
    let mut registry = TypeRegistry::new();
    register_core_components(&mut registry).unwrap();
    register_name(&mut registry).unwrap();
    crate::register(&mut registry).unwrap();
    register_component::<Health>(&mut registry).unwrap();
    register_component::<Target>(&mut registry).unwrap();
    register_shell_component::<Follow>(&mut registry).unwrap();
    register_shell_component::<Tag>(&mut registry).unwrap();
    register_shell_component::<Stats>(&mut registry).unwrap();
    register_component::<RawLink>(&mut registry).unwrap();
    register_map_entities::<RawLink>(&mut registry);
    registry
}

pub fn world() -> World {
    let mut world = World::new();
    world.set_type_registry(registry());
    world
}

/// xorshift64*, so that a failing case is the same on every run.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    pub fn chance(&mut self, in_100: u64) -> bool {
        self.next() % 100 < in_100
    }
}
