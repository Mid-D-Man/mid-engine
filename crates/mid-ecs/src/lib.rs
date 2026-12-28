// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/mid-ecs.md, section "lib.rs"
// ============================================================================
//! mid-ecs — Data-oriented ECS (Structure of Arrays layout)
//!
//! Target: 100 000+ entities per core at 60 Hz physics frequency.
//! Queries parallelised via rayon (`Query::par_iter`, `QueryBatch`); on
//! wasm32 the same batches run on the calling thread.
//!
//! Multiplayer-first: the sync module marks components for
//! mid-net replication from day one.

pub mod access;
pub mod archetype;
pub mod batching;
pub mod commands;
pub mod component;
pub mod data_filter;
pub mod disabled;
pub mod dyn_query;
mod entity_alloc;
pub mod entity_map;
pub mod ffi;
pub mod filter;
mod hash;
pub mod hierarchy;
pub mod hooks;
mod interior;
pub mod message;
pub mod observer;
pub mod query;
pub mod query_data;
#[cfg(feature = "reflect")]
pub mod reflect;
#[cfg(feature = "reflect")]
pub mod reflect_clone;
#[cfg(feature = "reflect")]
pub mod reflect_query;
#[cfg(feature = "reflect")]
pub mod reflect_resource;
pub mod relationship;
mod removal;
pub mod required;
pub mod resource;
pub mod schedule;
mod scratch;
pub mod state;
pub mod stats;
pub mod sync;
pub mod system;
pub mod system_param;
mod table_changes;
pub mod tick;
pub mod toggle;
pub mod transform;
pub mod world;
pub mod world_cell;

// Restored: world.rs now actually defines World (and Entity), as of the
// generational-arena/entity-allocation pass -- see world.rs's own doc
// comment. The comment that used to be here explained why this line was
// deliberately absent (it pointed at nothing, and that broke every build
// depending on this crate, including examples/headless-server, before
// that was caught); kept as a note for anyone re-deriving this crate's
// history, not because the bug risk still applies now that the type is
// real.
pub use access::{Access, AccessConflicts, FilteredAccess, FilteredAccessSet};
pub use archetype::{
    ArchetypeId, ColumnStamps, ComponentFfiError, FfiSpanMut, QueryBatch, TableStamps,
};
pub use batching::BatchingStrategy;
pub use commands::{ChildSpawner, CommandQueue, Commands, EntityCommands};
pub use component::{ComponentId, SparseShell};
pub use data_filter::DataFilter;
pub use disabled::{Disabled, InheritedDisabled};
pub use dyn_query::{DynQuery, DynQueryError, DynResult, DynRow, DynTerm, Storage};
pub use entity_alloc::{RemoteAllocator, ReservedEntity};
pub use entity_map::{EntityMap, EntityMapper, MapEntities, Outside};
pub use filter::{IncludeDisabled, IncludeToggled, Or, QueryFilter, With, Without};
pub use hierarchy::{Ancestors, ChildOf, Children, Descendants, HierarchyError};
pub use hooks::{ComponentHook, ComponentHooks, DeferredWorld, HookContext};
pub use message::{MessageReader, MessageWriter, Messages};
pub use observer::{Event, ObserverId, On};
pub use query_data::{
    Added, Changed, Has, QueryData, QueryEntityError, QuerySingleError, ReadOnlyQueryData,
};
#[cfg(feature = "reflect")]
pub use reflect::{ComponentReflectError, EntityReflection, ReflectComponent};
#[cfg(feature = "reflect")]
pub use reflect_clone::{
    described_handle, register_map_entities, CloneError, CloneOptions, ClonePlan, CloneReport,
    DescribedEntity, EntitySchema, HandleVisitor, ReflectMapEntities, SkipReason, Skipped,
};
#[cfg(feature = "reflect")]
pub use reflect_query::{QueryError, QueryResponse, QueryRow, ReflectQuery};
#[cfg(feature = "reflect")]
pub use reflect_resource::{ReflectResource, ResourceReflectError};
pub use relationship::{Internal, Relationship, RelationshipError, RelationshipTarget};
pub use required::RequireError;
pub use resource::{ResourceFfiError, ResourceId};
pub use state::{NextState, State, States};
pub use stats::{ArchetypeStats, ShellComponentStats, WorldStats};
pub use system::{
    ExclusiveFunctionSystem, FunctionSystem, IntoSystem, System, SystemParamFunction,
};
pub use system_param::{
    Local, Query, QueryParIter, RemovedComponents, Res, ResMut, SystemMeta, SystemParam,
    SystemParamItem, SystemState,
};
pub use tick::{ChangeTracker, Mut, Ref, Tick, CHECK_TICK_THRESHOLD, MAX_CHANGE_AGE};
pub use toggle::ToggleError;
pub use transform::{GlobalTransform, GlobalTransformLWC, LocalTransform};
pub use world::{Entity, World};
pub use world_cell::WorldCell;
