// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-remote.md, section "methods/"
// ============================================================================
//! Pause, resume and step, through mid-app's
//! [`PauseControl`](mid_app::PauseControl) (feature `app`).

use mid_app::PauseControl;
use mid_ecs::World;
use mid_reflect::Value;

use crate::jsonrpc::{code, RpcError};
use crate::params::{optional, Context, Method, Params};

pub(super) const METHODS: &[Method] = &[
    Method {
        name: "world.pause",
        summary: "Pauses the simulation stages.",
        params: &[],
        run: pause,
    },
    Method {
        name: "world.resume",
        summary: "Runs the simulation again.",
        params: &[],
        run: resume,
    },
    Method {
        name: "world.step",
        summary: "Runs a number of frames, one unless told otherwise, then stays paused.",
        params: &[optional("frames")],
        run: step,
    },
];

pub(super) fn state(control: &PauseControl) -> Value {
    Value::map([
        ("paused", Value::Bool(control.is_paused())),
        (
            "pending_steps",
            Value::from_u64(u64::from(control.pending_steps())),
        ),
    ])
}

fn control(world: &mut World) -> Result<&mut PauseControl, RpcError> {
    world.get_resource_mut::<PauseControl>().ok_or_else(|| {
        RpcError::new(
            code::NO_PAUSE_CONTROL,
            "the world has no pause control: it is not run by a mid_app::App",
        )
    })
}

fn pause(context: &mut Context<'_>, _: &Params) -> Result<Value, RpcError> {
    let control = control(context.world)?;
    control.pause();
    Ok(state(control))
}

fn resume(context: &mut Context<'_>, _: &Params) -> Result<Value, RpcError> {
    let control = control(context.world)?;
    control.resume();
    Ok(state(control))
}

fn step(context: &mut Context<'_>, params: &Params) -> Result<Value, RpcError> {
    let frames = match params.optional("frames") {
        None => 1,
        Some(_) => u32::try_from(params.u64_value("frames")?).map_err(|_| {
            RpcError::invalid_params(format!("`frames` must be at most {}", u32::MAX))
        })?,
    };
    let control = control(context.world)?;
    control.step(frames);
    let result = state(control);
    // Messages after this one wait for the frame that makes the step, so
    // that what they read is the stepped world.
    context.state.yield_requested |= frames > 0;
    Ok(result)
}
