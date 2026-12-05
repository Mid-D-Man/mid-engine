//! A small program with no window, to try the protocol against. It serves
//! standard input and output and exits when the input ends.
//!
//! ```text
//! cargo run -p mid-remote --features app --example headless
//! {"jsonrpc":"2.0","id":1,"method":"rpc.discover"}
//! {"jsonrpc":"2.0","id":2,"method":"world.query","params":{"select":["demo::Spin","mid_ecs::LocalTransform"]}}
//! ```

use std::thread;
use std::time::Duration;

use mid_app::{App, HierarchyPlugin, Physics, TransformPlugin};
use mid_ecs::reflect::{register_component, register_core_components, register_shell_component};
use mid_ecs::reflect_resource::register_resource;
use mid_ecs::{LocalTransform, Mut, Query, Res, ResMut};
use mid_math::{Quat, Vec3};
use mid_reflect::{impl_reflect_struct, RegistryError, TypeRegistry};
use mid_remote::{Remote, RemotePlugin};

/// Turns its entity about the vertical axis.
struct Spin {
    radians_per_second: f32,
}
impl_reflect_struct!("demo::Spin" => Spin { radians_per_second: f32 });

struct Health {
    current: u32,
    max: u32,
}
impl_reflect_struct!("demo::Health" => Health { current: u32, max: u32 });

/// A Sparse Shell component.
struct Selected {
    by: String,
}
impl_reflect_struct!("demo::Selected" => Selected { by: String });

/// How many fixed steps have run: watch it while pausing and stepping.
struct Steps {
    count: u64,
}
impl_reflect_struct!("demo::Steps" => Steps { count: u64 });

fn registry() -> Result<TypeRegistry, RegistryError> {
    let mut registry = TypeRegistry::new();
    register_core_components(&mut registry)?;
    register_component::<Spin>(&mut registry)?;
    register_component::<Health>(&mut registry)?;
    register_shell_component::<Selected>(&mut registry)?;
    register_resource::<Steps>(&mut registry)?;
    Ok(registry)
}

fn spin(
    mut spinning: Query<(Mut<LocalTransform>, &Spin)>,
    step: Res<mid_app::mid_time::FixedTimestep>,
    mut steps: ResMut<Steps>,
) {
    for (mut transform, spin) in spinning.iter_mut() {
        let turn = Quat::from_axis_angle(Vec3::Y, spin.radians_per_second * step.step_secs());
        transform.rotation = (turn * transform.rotation).normalize();
    }
    steps.count += 1;
}

fn main() -> Result<(), RegistryError> {
    let mut app = App::new();
    app.add_plugin(HierarchyPlugin)
        .add_plugin(TransformPlugin)
        .add_plugin(RemotePlugin::stdio())
        .insert_resource(Steps { count: 0 })
        .add_systems(Physics, spin);
    app.world.set_type_registry(registry()?);

    let root = app.world.spawn();
    app.world.insert_static(
        root,
        LocalTransform::from_translation(Vec3::new(1.0, 0.0, 0.0)),
    );
    app.world.insert_static(
        root,
        Spin {
            radians_per_second: 1.0,
        },
    );
    app.world.insert_static(
        root,
        Health {
            current: 8,
            max: 10,
        },
    );
    app.world.insert(
        root,
        Selected {
            by: "nobody".to_string(),
        },
    );
    let child = app.world.spawn();
    app.world.insert_static(
        child,
        LocalTransform::from_translation(Vec3::new(0.0, 2.0, 0.0)),
    );
    app.world
        .set_parent(child, root)
        .expect("two new entities can be parent and child");

    eprintln!(
        "mid-remote headless demo: entities {} and {}. One JSON-RPC message per line.",
        root.as_ffi(),
        child.as_ffi()
    );
    app.run_until(|app| {
        let open = app
            .world
            .get_resource::<Remote>()
            .is_some_and(Remote::is_open);
        if open {
            thread::sleep(Duration::from_millis(16));
        }
        !open
    });
    Ok(())
}
