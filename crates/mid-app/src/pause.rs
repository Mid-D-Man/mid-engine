// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-app.md, section "pause.rs"
// ============================================================================
//! [`PauseControl`]: stopping the simulation without stopping the program.

/// Whether the app's simulation is paused, and how many single frames it
/// still owes. A resource every [`App`](crate::App) has; the `Main` schedule
/// reads it each frame, right after [`PreUpdate`](crate::PreUpdate).
///
/// While paused, `PreUpdate` and `PostUpdate` still run, so input and tools
/// keep working and what they change is still propagated. `StateTransition`,
/// `Update`, `Net` and `Physics` wait.
///
/// A *stepped* frame runs every stage, with the clock's delta set to one
/// fixed timestep, so that `Physics` runs exactly once and the same step
/// gives the same result however long the pause was.
///
/// The control works from inside a system too, which is how a tool or the
/// remote protocol uses it:
///
/// ```
/// use mid_app::{App, PauseControl, PreUpdate, Update};
/// use mid_app::mid_ecs::World;
///
/// struct Frames(u32);
///
/// let mut app = App::new();
/// app.insert_resource(Frames(0));
/// app.add_systems(Update, |world: &mut World| {
///     world.get_resource_mut::<Frames>().unwrap().0 += 1;
/// });
///
/// app.pause();
/// app.update();
/// assert_eq!(app.world.get_resource::<Frames>().unwrap().0, 0);
///
/// app.step(2);
/// for _ in 0..5 {
///     app.update();
/// }
/// assert_eq!(app.world.get_resource::<Frames>().unwrap().0, 2);
/// assert!(app.world.get_resource::<PauseControl>().unwrap().is_paused());
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PauseControl {
    paused: bool,
    steps: u32,
}

/// What the current frame is to the simulation stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Frame {
    /// Not paused.
    Run,
    /// Paused, with a step owed: run this one.
    Step,
    /// Paused: the simulation waits.
    Skip,
}

impl PauseControl {
    /// Pauses from the next simulation stage on. Steps already owed stay owed.
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Runs normally again, and forgets any steps still owed.
    pub fn resume(&mut self) {
        self.paused = false;
        self.steps = 0;
    }

    /// Owes `frames` more stepped frames, pausing first if the app is
    /// running. The count saturates at `u32::MAX`.
    pub fn step(&mut self, frames: u32) {
        self.paused = true;
        self.steps = self.steps.saturating_add(frames);
    }

    /// Whether the simulation is paused. `true` during a stepped frame too.
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    /// Stepped frames still to run.
    pub fn pending_steps(&self) -> u32 {
        self.steps
    }

    /// What the frame about to run is. Does not use up the step.
    pub(crate) fn next_frame(&self) -> Frame {
        match (self.paused, self.steps) {
            (false, _) => Frame::Run,
            (true, 0) => Frame::Skip,
            (true, _) => Frame::Step,
        }
    }

    /// Uses up one owed step.
    pub(crate) fn take_step(&mut self) {
        self.steps = self.steps.saturating_sub(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_by_default() {
        let control = PauseControl::default();
        assert!(!control.is_paused());
        assert_eq!(control.pending_steps(), 0);
        assert_eq!(control.next_frame(), Frame::Run);
    }

    #[test]
    fn step_pauses_and_counts_down() {
        let mut control = PauseControl::default();
        control.step(2);
        assert!(control.is_paused());
        assert_eq!(control.next_frame(), Frame::Step);
        control.take_step();
        assert_eq!(control.next_frame(), Frame::Step);
        control.take_step();
        assert_eq!(control.next_frame(), Frame::Skip);
        control.take_step();
        assert_eq!(control.pending_steps(), 0);
    }

    #[test]
    fn steps_add_up_and_saturate() {
        let mut control = PauseControl::default();
        control.step(1);
        control.step(2);
        assert_eq!(control.pending_steps(), 3);
        control.step(u32::MAX);
        assert_eq!(control.pending_steps(), u32::MAX);
    }

    #[test]
    fn pause_keeps_owed_steps_and_resume_drops_them() {
        let mut control = PauseControl::default();
        control.step(2);
        control.pause();
        assert_eq!(control.pending_steps(), 2);
        control.resume();
        assert!(!control.is_paused());
        assert_eq!(control.pending_steps(), 0);
        control.pause();
        assert_eq!(control.next_frame(), Frame::Skip);
    }
}
