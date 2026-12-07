# mid-name

Names for entities, and lookup by path. A `Name` is a component that is never empty;
a path such as `Player/Arm/Hand` leads from a root entity down through its children.
Built on `mid-ecs`, with a C API and a hook into `mid-remote`, so an editor or a
script can say "the entity at `Player/Arm`" instead of a number.

**Modules:**

- [`name`](mid-name/name.md): `Name`, `NameError`
- [`path`](mid-name/path.md): `EntityPath`, `PathError`
- [`world`](mid-name/world.md): `WorldNames`, the methods on `World`
- [`reflect`](mid-name/reflect.md): `register_name`, `Name` as `mid_name::Name`
- [`ffi`](mid-name/ffi.md): the C functions

**Lookup in short:** the first name is matched among the entities that have no
parent, the lowest entity index winning a tie; every later name is matched among the
children in order, the first match winning. There is no backtracking. A name that
contains `/` is written as a list of names.

**Status:** built and tested in the sandbox; no CI run yet. Full write-up:
`docs/mid-name.md`.
