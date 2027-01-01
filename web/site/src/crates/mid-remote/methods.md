# methods

The operations a client can ask for.

## What it does

| Method | Does |
|---|---|
| `rpc.discover` | Lists the methods and their parameter names |
| `registry.schema` | Describes every registered type |
| `world.stats` | Entity, table, Sparse Shell, observer and resource counts, each table's change stamps, and the pause state |
| `world.changed_tables` | The tables where a row entered or left, or a column was added to or changed, after a tick; `since` defaults to 0 |
| `world.query` | Entities by component names, with values; `name` keeps one exact name, `with_path` adds each path; disabled entities are skipped unless `include_disabled` is true, and a switched-off component is absent unless `include_toggled` names it |
| `world.get_components`, `world.list_components` | Read an entity |
| `world.insert_components`, `world.remove_components`, `world.mutate_components` | Change an entity |
| `world.spawn_entity`, `world.despawn_entity`, `world.reparent_entities` | Create, destroy and move entities |
| `world.clone_entity` | Copy an entity, optionally with everything below it and under a new parent; the answer lists each original and its copy and anything left out |
| `world.set_disabled` | Disable or enable an entity; queries skip it, and everything below it, unless asked not to |
| `world.set_component_enabled` | Switch one component of an entity off or on without removing it; queries read it as absent unless `include_toggled` names it |
| `world.capture_prefab`, `world.add_prefab`, `world.spawn_prefab` | Keep an entity tree as a prefab, take one as JSON, and spawn one |
| `world.list_prefabs`, `world.get_prefab`, `world.remove_prefab` | The prefabs kept, one of them as JSON and `.mdix`, and forgetting one |
| `world.set_prefab_recording` | Keep what is spawned on each instance, which the four rows below need; off at first |
| `world.prefab_changes`, `world.revert_prefab` | What a spawned instance changed, and putting it back |
| `world.prefab_apply_targets`, `world.apply_prefab` | Which prefab the changes fit, and writing them into it |
| `world.unpack_prefab`, `world.save_prefab_variant` | Turning an instance into ordinary entities, or into a variant |
| `world.resolve_path`, `world.entity_path` | The entity at a path, and the path of an entity |
| `world.list_resources`, `world.get_resources`, `world.insert_resources`, `world.remove_resources`, `world.mutate_resources` | Resources |
| `world.get_components+watch`, `world.query+watch`, `world.unwatch` | Change notifications |
| `world.pause`, `world.resume`, `world.step` | Pause and single frames (an app only) |

Parameters are named and checked strictly. An entity is its number
(`Entity::as_ffi`) or a path, a string like `"Player/Arm"` or a list of names. A type is its registered name. A write checks every name and
value before changing anything.

## Example usage

```text
{"jsonrpc":"2.0","id":1,"method":"world.spawn_entity","params":{"components":{"demo::Health":{"current":5,"max":10}}}}
{"jsonrpc":"2.0","id":2,"method":"world.query","params":{"with":["demo::Health"],"select":["demo::Health"]}}
{"jsonrpc":"2.0","id":3,"method":"world.mutate_components","params":{"entity":4294967296,"component":"demo::Health","path":"current","value":3}}
{"jsonrpc":"2.0","id":4,"method":"world.resolve_path","params":{"path":"Player/Arm"}}
{"jsonrpc":"2.0","id":5,"method":"world.get_components","params":{"entity":["Player","Arm"],"components":["demo::Health"]}}
{"jsonrpc":"2.0","id":6,"method":"world.clone_entity","params":{"entity":["Player"],"subtree":true}}
```

## Status

Done. Parameters, results and error codes: `docs/mid-remote.md`, "Protocol".
