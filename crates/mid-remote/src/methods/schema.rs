// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! `registry.schema`: every registered type, its shape, and what it can be
//! used as.

use mid_ecs::{ReflectComponent, ReflectResource, Storage};
use mid_reflect::Value;

use crate::bridge;
use crate::jsonrpc::RpcError;
use crate::params::{Context, Method, Params};

pub(super) const METHODS: &[Method] = &[Method {
    name: "registry.schema",
    summary: "Every registered type: its shape, and whether it is a component or a resource.",
    params: &[],
    run: schema,
}];

fn schema(context: &mut Context<'_>, _: &Params) -> Result<Value, RpcError> {
    let types = bridge::registry(context.world)?
        .iter()
        .map(|registration| {
            let mut entry = match registration.info().to_value() {
                Value::Map(entries) => entries,
                other => vec![("type".to_string(), other)],
            };
            let component = match registration.data::<ReflectComponent>().map(|d| d.storage()) {
                Some(Storage::Core) => Value::from("core"),
                Some(Storage::Shell) => Value::from("shell"),
                None => Value::Null,
            };
            entry.push(("component".to_string(), component));
            entry.push((
                "resource".to_string(),
                Value::Bool(registration.data::<ReflectResource>().is_some()),
            ));
            (registration.name().to_string(), Value::Map(entry))
        })
        .collect();
    Ok(Value::Map(types))
}
