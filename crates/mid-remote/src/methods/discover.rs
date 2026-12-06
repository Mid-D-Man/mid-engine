// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! `rpc.discover`: the methods this build answers, as an OpenRPC document.

use mid_reflect::Value;

use crate::jsonrpc::RpcError;
use crate::params::{Context, Method, Params};

pub(super) const METHODS: &[Method] = &[Method {
    name: "rpc.discover",
    summary: "Lists the methods, as an OpenRPC document.",
    params: &[],
    run: discover,
}];

fn any_schema() -> Value {
    Value::Map(Vec::new())
}

fn discover(_: &mut Context<'_>, _: &Params) -> Result<Value, RpcError> {
    let methods = super::all()
        .map(|method| {
            let params = method
                .params
                .iter()
                .map(|param| {
                    Value::map([
                        ("name", Value::from(param.name)),
                        ("required", Value::Bool(param.required)),
                        ("schema", any_schema()),
                    ])
                })
                .collect();
            Value::map([
                ("name", Value::from(method.name)),
                ("summary", Value::from(method.summary)),
                ("paramStructure", Value::from("by-name")),
                ("params", Value::List(params)),
                (
                    "result",
                    Value::map([("name", Value::from("result")), ("schema", any_schema())]),
                ),
            ])
        })
        .collect();
    Ok(Value::map([
        ("openrpc", Value::from("1.3.2")),
        (
            "info",
            Value::map([
                ("title", Value::from("mid-remote")),
                ("version", Value::from(env!("CARGO_PKG_VERSION"))),
            ]),
        ),
        ("methods", Value::List(methods)),
    ]))
}
