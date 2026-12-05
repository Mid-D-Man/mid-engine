# watches

Notifications when an entity or a query's results change.

## What it does

`world.get_components+watch` and `world.query+watch` answer with the current
values and a watch number. After that, each look compares values and sends a
`world.watch.event` notification only when something differs: components changed
or removed, rows added, changed or removed, or the entity despawned. It sees
writes in both storages and ignores writes that leave a value as it was. A session
holds at most 64 watches, and each look reads everything its watches cover.
`world.unwatch` ends one.

## Example usage

```text
{"jsonrpc":"2.0","id":5,"method":"world.get_components+watch","params":{"entity":4294967296,"components":["demo::Health"]}}
{"jsonrpc":"2.0","id":5,"result":{"watch":1,"components":{"demo::Health":{"current":8,"max":10}},"missing":[]}}
{"jsonrpc":"2.0","method":"world.watch.event","params":{"watch":1,"changed":{"demo::Health":{"current":3,"max":10}},"removed":[]}}
```

## Status

Done. Design write-up: `docs/mid-remote.md`, "Watches".
