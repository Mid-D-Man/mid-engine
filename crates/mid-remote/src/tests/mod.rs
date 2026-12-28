// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "tests/"
// ============================================================================
//! The protocol driven as a client would: JSON text in, JSON text out.

mod clone;
mod components;
mod disabled;
mod framing;
mod names;
mod prefabs;
mod resources;
mod serving;
mod tables;
mod toggled;
mod watching;

use mid_ecs::reflect::{
    register_component, register_component_with, register_core_components, register_shell_component,
};
use mid_ecs::reflect_resource::{register_resource, register_resource_with};
use mid_ecs::ResourceReflectError;
use mid_ecs::{ComponentReflectError, Entity, ReflectComponent, ReflectResource, World};
use mid_name::WorldNames;
use mid_reflect::{impl_reflect_newtype, impl_reflect_struct, Reflect, TypeRegistry, Value};

use crate::Session;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Health {
    pub current: u32,
    pub max: u32,
}
impl_reflect_struct!("test::Health" => Health { current: u32, max: u32 });

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Nick {
    pub name: Option<String>,
}
impl_reflect_struct!("test::Nick" => Nick { name: Option<String> });

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Speed(pub f32);
impl_reflect_newtype!("test::Speed" => Speed(f32));

/// A Sparse Shell component.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Mood(pub u8);
impl_reflect_newtype!("test::Mood" => Mood(u8));

/// A component whose registration lets nothing change it once it is there.
#[derive(Debug)]
pub(crate) struct Locked(pub u8);
impl_reflect_newtype!("test::Locked" => Locked(u8));

/// Registered as a type, neither component nor resource.
#[derive(Debug)]
pub(crate) struct Plain {
    pub n: u32,
}
impl_reflect_struct!("test::Plain" => Plain { n: u32 });

/// Not registered at all.
#[derive(Debug)]
pub(crate) struct Hidden;

#[derive(Debug, PartialEq)]
pub(crate) struct Score {
    pub points: u32,
}
impl_reflect_struct!("test::Score" => Score { points: u32 });

/// A resource whose registration refuses removal.
#[derive(Debug, PartialEq)]
pub(crate) struct Fixed {
    pub v: u32,
}
impl_reflect_struct!("test::Fixed" => Fixed { v: u32 });

fn locked_data() -> ReflectComponent {
    fn refused() -> ComponentReflectError {
        ComponentReflectError::Refused {
            component: "test::Locked".to_string(),
            reason: "it is locked",
        }
    }
    ReflectComponent::new(
        "test::Locked",
        |world, entity| world.has_static::<Locked>(entity),
        |world, entity| world.get_static::<Locked>(entity).map(Locked::to_value),
        |_, _, _| Err(refused()),
        |_, _, _| Err(refused()),
        |_, _| Err(refused()),
    )
}

fn fixed_data() -> ReflectResource {
    ReflectResource::new(
        "test::Fixed",
        |world| world.contains_resource::<Fixed>(),
        |world| world.get_resource::<Fixed>().map(Fixed::to_value),
        |world, value| {
            let new = Fixed::from_value(value)?;
            world.insert_resource(new);
            Ok(())
        },
        |world, value| {
            let new = Fixed::from_value(value)?;
            world.insert_resource(new);
            Ok(())
        },
        |_| {
            Err(ResourceReflectError::Refused {
                resource: "test::Fixed".to_string(),
                reason: "the program needs it",
            })
        },
    )
}

pub(crate) fn registry() -> TypeRegistry {
    let mut registry = TypeRegistry::new();
    register_core_components(&mut registry).unwrap();
    register_component::<Health>(&mut registry).unwrap();
    register_component::<Nick>(&mut registry).unwrap();
    register_component::<Speed>(&mut registry).unwrap();
    register_shell_component::<Mood>(&mut registry).unwrap();
    mid_name::register_name(&mut registry).unwrap();
    register_component_with::<Locked>(&mut registry, locked_data()).unwrap();
    registry.register::<Plain>().unwrap();
    register_resource::<Score>(&mut registry).unwrap();
    register_resource_with::<Fixed>(&mut registry, fixed_data()).unwrap();
    registry
}

/// Parses JSON written in a test.
pub(crate) fn json(text: &str) -> Value {
    Value::from_json(text).unwrap_or_else(|e| panic!("bad test JSON {text}: {e}"))
}

/// The error object of a failed call.
#[derive(Debug)]
pub(crate) struct Failure {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

pub(crate) fn keys(value: &Value) -> Vec<&str> {
    value
        .as_map()
        .unwrap_or_else(|| panic!("not an object: {}", value.to_json()))
        .iter()
        .map(|(k, _)| k.as_str())
        .collect()
}

pub(crate) fn failure(reply: &Value) -> Failure {
    let error = reply
        .get("error")
        .unwrap_or_else(|| panic!("not an error: {}", reply.to_json()));
    Failure {
        code: error.get("code").and_then(Value::as_i64).unwrap(),
        message: error
            .get("message")
            .and_then(Value::as_str)
            .unwrap()
            .to_string(),
        data: error.get("data").cloned(),
    }
}

/// A world with the test registry, and one client of it.
pub(crate) struct Fixture {
    pub world: World,
    pub session: Session,
}

impl Fixture {
    pub(crate) fn new() -> Self {
        let mut world = World::new();
        world.set_type_registry(registry());
        Self {
            world,
            session: Session::new(),
        }
    }

    /// Sends `text` as it is and parses the reply.
    pub(crate) fn raw(&mut self, text: &str) -> Option<Value> {
        self.session
            .handle(&mut self.world, text)
            .map(|reply| json(&reply))
    }

    fn reply(&mut self, method: &str, params: &str) -> Value {
        let request =
            format!(r#"{{"jsonrpc":"2.0","id":7,"method":"{method}","params":{params}}}"#);
        let reply = self.raw(&request).expect("a request is answered");
        assert_eq!(reply.get("jsonrpc"), Some(&Value::from("2.0")));
        assert_eq!(reply.get("id"), Some(&Value::Int(7)));
        reply
    }

    /// The result of a call that must succeed.
    #[track_caller]
    pub(crate) fn ok(&mut self, method: &str, params: &str) -> Value {
        let reply = self.reply(method, params);
        assert_eq!(
            keys(&reply),
            ["jsonrpc", "id", "result"],
            "{}",
            reply.to_json()
        );
        reply.get("result").unwrap().clone()
    }

    /// The error of a call that must fail.
    #[track_caller]
    pub(crate) fn err(&mut self, method: &str, params: &str) -> Failure {
        let reply = self.reply(method, params);
        assert_eq!(
            keys(&reply),
            ["jsonrpc", "id", "error"],
            "{}",
            reply.to_json()
        );
        failure(&reply)
    }

    /// The error code of a call that must fail.
    #[track_caller]
    pub(crate) fn code(&mut self, method: &str, params: &str) -> i64 {
        self.err(method, params).code
    }

    /// The parameters of each notification waiting.
    pub(crate) fn events(&mut self) -> Vec<Value> {
        self.session
            .poll(&self.world)
            .iter()
            .map(|line| {
                let event = json(line);
                assert_eq!(keys(&event), ["jsonrpc", "method", "params"]);
                assert_eq!(event.get("method"), Some(&Value::from("world.watch.event")));
                event.get("params").unwrap().clone()
            })
            .collect()
    }

    /// An entity holding `Health`.
    pub(crate) fn healthy(&mut self, current: u32) -> Entity {
        let entity = self.world.spawn();
        self.world
            .insert_static(entity, Health { current, max: 10 });
        entity
    }

    /// An entity named `name`, a child of `parent` when there is one.
    pub(crate) fn named(&mut self, name: &str, parent: Option<Entity>) -> Entity {
        let entity = self.world.spawn_named(name).unwrap();
        if let Some(parent) = parent {
            self.world.set_parent(entity, parent).unwrap();
        }
        entity
    }

    pub(crate) fn current(&self, entity: Entity) -> u32 {
        self.world.get_static::<Health>(entity).unwrap().current
    }
}

pub(crate) fn id(entity: Entity) -> u64 {
    entity.as_ffi()
}
