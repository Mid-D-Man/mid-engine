# scripts/bench_mid_geom.py
# ============================================================================
# NOTICE: Full documentation, design decisions, and results for this file
# live in docs/mid-geom.md, section "scripts/bench_mid_geom.py"
# ============================================================================
#
# Reads criterion output from one of the three mid-geom mesh bench suites and
# prints a markdown summary: one table per group, then a ratio table that pairs
# variants worth comparing. Called from the three bench-mid-geom-*.yml
# workflows.
#
#   python3 scripts/bench_mid_geom.py report   <suite> <raw-file>
#   python3 scripts/bench_mid_geom.py check    <suite> <raw-file>
#   python3 scripts/bench_mid_geom.py selftest
#
# suite:
#   mesh  crates/mid-geom/benches/mesh.rs
#   ffi   crates/mid-geom/benches/ffi_mesh_overhead.rs
#   vs    benches/mesh-vs-crates/benches/vs_crates.rs
#
# `report` always exits 0, so a bad run still publishes whatever it has.
# `check` exits 1 when the log is missing, or when any expected group, variant
# or size has no result: a group that silently stopped running, or a log that
# was cut short, fails the run instead of showing as a shorter table. The
# expected sizes are the triangle counts of the bench's UV spheres (segments x
# (2 x rings - 2): 16x8 = 224, 64x32 = 3,968, 128x64 = 16,128, 256x128 =
# 65,024) and the fixed instance and polygon counts in the bench files; if a
# bench's sizes change, the tables below change with them.
#
# No pass/fail thresholds on any ratio. There is no real-CI history yet to set
# one against, and a number invented now would be a guess dressed as a guard
# (same reasoning as scripts/bench_mid_ecs_ffi.py). Once a few real runs
# exist, thresholds belong here, set from those numbers.
#
# Same RE_ANSI/RE_RESULT shape as scripts/bench_mid_ecs_ffi.py. Ids come in
# three layouts, and all three are read: `group/variant/N` (a variant swept
# over a size), `group/N` (one unnamed variant swept over a size, which is how
# criterion names `BenchmarkId::from_parameter`), and `group/variant` (not
# swept). Unlike that script this one is importable: nothing runs at import.

import re
import sys
from collections import OrderedDict

RE_ANSI = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
RE_RESULT = re.compile(
    r'^(\S[^\n]+?)\s+time:\s+\[\s*([\d.]+\s+\S+)\s+([\d.]+\s+\S+)\s+([\d.]+\s+\S+)\s*\]',
    re.MULTILINE,
)

NO_VARIANT = '-'

SPHERES_4 = [224, 3968, 16128, 65024]
SPHERES_3 = [224, 3968, 16128]
INSTANCES = [1000, 10000, 100000]
POLYGONS = [16, 64, 256, 1024]

# suite -> group -> (label of the swept size, expected sizes, expected variants)
# `None` for the sizes means the group is not swept.
EXPECTED = {
    'mesh': OrderedDict([
        ('mesh_generate', ('tris', SPHERES_4 + [None], ['cuboid', 'uv_sphere'])),
        ('mesh_triangulate', ('tris', SPHERES_4, [NO_VARIANT])),
        ('mesh_normals', ('tris', SPHERES_4, ['face', 'vertex', 'corner'])),
        ('mesh_bounds', ('tris', SPHERES_4, [NO_VARIANT])),
        ('mesh_gpu_streams', ('tris', SPHERES_4, [NO_VARIANT])),
        ('mesh_clone', ('tris', SPHERES_4, ['share', 'edit'])),
        ('mesh_raycast', ('tris', SPHERES_4, ['hit', 'miss_box', 'mixed', 'with_triangulate'])),
        ('instances', ('n', INSTANCES, ['visible', 'bounds', 'matrices_flat', 'clone_share', 'clone_edit'])),
    ]),
    'ffi': OrderedDict([
        ('ffi_mesh_lifecycle', ('tris', SPHERES_3, ['rust_create', 'ffi_create', 'rust_clone', 'ffi_clone'])),
        ('ffi_mesh_copy_positions', ('tris', SPHERES_3, ['rust_copy', 'ffi_fill_only', 'ffi_count_then_fill', 'ffi_count_only'])),
        ('ffi_mesh_vertex_normals', ('tris', SPHERES_3, ['rust', 'ffi'])),
        ('ffi_mesh_triangulate', ('tris', SPHERES_3, ['rust_cold', 'ffi_cold', 'ffi_cached'])),
        ('ffi_mesh_raycast_hit', ('tris', SPHERES_3, ['rust', 'ffi'])),
        ('ffi_mesh_raycast_miss_box', ('tris', SPHERES_3, ['rust', 'ffi'])),
        ('ffi_mesh_gpu_streams', ('tris', SPHERES_3, ['rust', 'ffi', 'ffi_view_only'])),
        ('ffi_mesh_small_calls', ('', [None], ['rust_vert_count', 'ffi_vert_count', 'rust_version', 'ffi_version',
                                                'rust_bounds_cuboid', 'ffi_bounds_cuboid'])),
        ('ffi_instances_visible', ('n', INSTANCES, ['rust', 'ffi_fill_only', 'ffi_count_then_fill'])),
        ('ffi_instances_matrices', ('n', INSTANCES, ['rust_flat', 'rust_flat_into', 'ffi_copy'])),
    ]),
    'vs': OrderedDict([
        ('tri_convex', ('corners', POLYGONS, ['mid_geom', 'earcutr', 'earcut'])),
        ('tri_star', ('corners', POLYGONS, ['mid_geom', 'earcutr', 'earcut'])),
        ('tri_hexagons', ('polygons', [1000], ['mid_geom', 'earcutr', 'earcut'])),
        ('ray_hit', ('tris', SPHERES_4, ['mid_geom_brute', 'parry3d_bvh'])),
        ('ray_miss', ('tris', SPHERES_4, ['mid_geom_brute', 'parry3d_bvh'])),
        ('ray_build', ('tris', SPHERES_4, ['mid_geom_triangulate', 'parry3d_trimesh_new'])),
        ('ray_triangle', ('rays', [256], ['mid_geom', 'parry3d'])),
    ]),
}

# suite -> (title, how to read the ratio, [(group or None for every group that has both, a, b)])
# The ratio shown is b / a, so `a` is the baseline.
PAIRS = {
    'mesh': None,
    'ffi': (
        'FFI vs Rust',
        '`ffi` ÷ `rust` at the same size, both driving the same mesh or list in the same '
        'process. The `ffi` side is the `extern "C"` function called from Rust, so it includes '
        'its null checks, `catch_unwind` and status plumbing but not the ABI crossing from a '
        'separately compiled C program: read it as a lower bound on FFI overhead. Under 1.00× '
        'means the `ffi` side was faster (see the notes in the bench file for why that happens). '
        'No thresholds yet, see this script\'s header.',
        [
            ('ffi_mesh_lifecycle', 'rust_create', 'ffi_create'),
            ('ffi_mesh_lifecycle', 'rust_clone', 'ffi_clone'),
            ('ffi_mesh_copy_positions', 'rust_copy', 'ffi_fill_only'),
            ('ffi_mesh_copy_positions', 'rust_copy', 'ffi_count_then_fill'),
            ('ffi_mesh_vertex_normals', 'rust', 'ffi'),
            ('ffi_mesh_triangulate', 'rust_cold', 'ffi_cold'),
            ('ffi_mesh_triangulate', 'rust_cold', 'ffi_cached'),
            ('ffi_mesh_raycast_hit', 'rust', 'ffi'),
            ('ffi_mesh_raycast_miss_box', 'rust', 'ffi'),
            ('ffi_mesh_gpu_streams', 'rust', 'ffi'),
            ('ffi_mesh_small_calls', 'rust_vert_count', 'ffi_vert_count'),
            ('ffi_mesh_small_calls', 'rust_version', 'ffi_version'),
            ('ffi_mesh_small_calls', 'rust_bounds_cuboid', 'ffi_bounds_cuboid'),
            ('ffi_instances_visible', 'rust', 'ffi_fill_only'),
            ('ffi_instances_visible', 'rust', 'ffi_count_then_fill'),
            ('ffi_instances_matrices', 'rust_flat_into', 'ffi_copy'),
            ('ffi_instances_matrices', 'rust_flat', 'ffi_copy'),
        ],
    ),
    'vs': (
        'mid-geom vs other crates',
        'other crate ÷ `mid_geom` at the same size: above 1.00× means mid-geom was faster, below '
        '1.00× means it was slower. The ray-vs-mesh pair is not a like-for-like algorithm: '
        'mid-geom tests every triangle, `parry3d` walks a bounding-volume hierarchy it built '
        'beforehand (see `ray_build` for what that costs). No thresholds yet, see this '
        'script\'s header.',
        [
            ('tri_convex', 'mid_geom', 'earcutr'),
            ('tri_convex', 'mid_geom', 'earcut'),
            ('tri_star', 'mid_geom', 'earcutr'),
            ('tri_star', 'mid_geom', 'earcut'),
            ('tri_hexagons', 'mid_geom', 'earcutr'),
            ('tri_hexagons', 'mid_geom', 'earcut'),
            ('ray_hit', 'mid_geom_brute', 'parry3d_bvh'),
            ('ray_miss', 'mid_geom_brute', 'parry3d_bvh'),
            ('ray_build', 'mid_geom_triangulate', 'parry3d_trimesh_new'),
            ('ray_triangle', 'mid_geom', 'parry3d'),
        ],
    ),
}

RAYS_PER_ITERATION = 256


def to_ns(s):
    """'12.5 µs' -> nanoseconds, or None if it cannot be read."""
    try:
        val, unit = s.strip().split()
        val = float(val)
        if 'µs' in unit or 'us' in unit:
            return val * 1_000
        if 'ms' in unit:
            return val * 1_000_000
        if unit == 'ps':
            return val / 1_000
        if unit == 's':
            return val * 1_000_000_000
        return val  # ns
    except Exception:
        return None


def fmt_ns(ns):
    if ns is None:
        return '—'
    if ns >= 1_000_000_000:
        return f'{ns / 1_000_000_000:,.2f} s'
    if ns >= 1_000_000:
        return f'{ns / 1_000_000:,.2f} ms'
    if ns >= 1_000:
        return f'{ns / 1_000:,.2f} µs'
    if ns >= 1:
        return f'{ns:,.2f} ns'
    return f'{ns * 1_000:,.0f} ps'


def parse(raw_text):
    """Criterion output -> results[group][variant][size] = (text, ns); size is an int or None."""
    text = RE_ANSI.sub('', raw_text)
    results = OrderedDict()
    for m in RE_RESULT.finditer(text):
        parts = m.group(1).strip().split('/')
        if len(parts) >= 2 and parts[-1].isdigit():
            size = int(parts[-1])
            parts = parts[:-1]
        else:
            size = None
        if len(parts) == 2:
            group, variant = parts
        elif len(parts) == 1 and size is not None:
            group, variant = parts[0], NO_VARIANT
        else:
            continue
        estimate = m.group(3).strip()
        results.setdefault(group, OrderedDict()).setdefault(variant, {})[size] = (estimate, to_ns(estimate))
    return results


# A variant that is not swept even though its group is: `mesh_generate/cuboid`.
UNSWEPT_VARIANTS = {'cuboid'}


def _wanted_sizes(sizes, variant):
    """The sizes a variant must have a result for."""
    if variant in UNSWEPT_VARIANTS:
        return [None]
    return [s for s in sizes if s is not None] or [None]


def problems(suite, results):
    """Every expected group, variant and size that has no result, as readable lines."""
    out = []
    for group, (_label, sizes, variants) in EXPECTED[suite].items():
        got = results.get(group)
        if not got:
            out.append(f'no results for group `{group}`')
            continue
        for variant in variants:
            by_size = got.get(variant)
            if not by_size:
                out.append(f'`{group}`: no results for variant `{variant}`')
                continue
            for s in _wanted_sizes(sizes, variant):
                if s not in by_size:
                    shown = 'the unswept id' if s is None else f'size {s:,}'
                    out.append(f'`{group}`/`{variant}`: no result for {shown}')
    return out


def _sizes_in_order(variants):
    return sorted({s for by_size in variants.values() for s in by_size}, key=lambda s: (s is None, s))


def report(suite, results):
    lines = []
    out = lines.append
    for group, (label, _sizes, _variants) in EXPECTED[suite].items():
        variants = results.get(group)
        if not variants:
            continue
        out(f'#### {group}')
        out('')
        sizes = _sizes_in_order(variants)
        swept = [s for s in sizes if s is not None]
        if not swept:
            out('| Variant | Time |')
            out('|---|---|')
            for variant, by_size in variants.items():
                out(f'| {variant} | {by_size[None][0]} |')
        else:
            heads = [f'{label}={s:,}' for s in swept]
            if None in sizes:
                heads.append('(unswept)')
            out('| Variant | ' + ' | '.join(heads) + ' |')
            out('|---|' + '---|' * len(heads))
            for variant, by_size in variants.items():
                shown = NO_VARIANT if variant == NO_VARIANT else variant
                cells = [by_size[s][0] if s in by_size else '—' for s in swept]
                if None in sizes:
                    cells.append(by_size[None][0] if None in by_size else '—')
                out(f'| {shown} | ' + ' | '.join(cells) + ' |')
        out('')

    pairs = PAIRS[suite]
    rows = 0
    if pairs:
        title, how, spec = pairs
        out(f'#### {title}')
        out('')
        out(how)
        out('')
        out('| Group | Pair | Size | Baseline | Other | Other ÷ baseline |')
        out('|---|---|---|---|---|---|')
        for group, a, b in spec:
            label = EXPECTED[suite][group][0]
            va = results.get(group, {}).get(a, {})
            vb = results.get(group, {}).get(b, {})
            for s in sorted(set(va) & set(vb), key=lambda s: (s is None, s)):
                na, nb = va[s][1], vb[s][1]
                if not na or not nb:
                    continue
                size = '—' if s is None else f'{label}={s:,}'
                out(f'| {group} | `{a}` → `{b}` | {size} | {fmt_ns(na)} | {fmt_ns(nb)} | {nb / na:.2f}× |')
                rows += 1
        out('')

    if suite == 'vs':
        rows += _break_even(results, out)

    missing = problems(suite, results)
    if missing:
        out('> 🔴 **Missing results:**')
        for p in missing[:40]:
            out(f'> - {p}')
        if len(missing) > 40:
            out(f'> - … and {len(missing) - 40} more')
        out('> The bench file defines these, so they failed before producing output or the raw '
            'log is cut short. Check the raw output below and the diagnostics step.')
    elif pairs and rows == 0:
        out('> 🔴 No pairs could be matched. The log parsed, but no variant pair shared a size, '
            'which points at a naming change in the bench file, not a slow run.')
    else:
        n = len(EXPECTED[suite])
        extra = f' ({rows} pairs compared)' if pairs else ''
        out(f'> ✅ All {n} groups produced every expected variant and size{extra}.')
    return '\n'.join(lines) + '\n'


def _break_even(results, out):
    """How many rays before building parry3d's BVH pays for itself, from the `hit` set."""
    mid = results.get('ray_hit', {}).get('mid_geom_brute', {})
    par = results.get('ray_hit', {}).get('parry3d_bvh', {})
    prep_mid = results.get('ray_build', {}).get('mid_geom_triangulate', {})
    prep_par = results.get('ray_build', {}).get('parry3d_trimesh_new', {})
    sizes = sorted(set(mid) & set(par) & set(prep_mid) & set(prep_par))
    if not sizes:
        return 0
    out('#### Break-even rays')
    out('')
    out('How many rays it takes before building the BVH pays for itself, worked out from the '
        '`ray_hit` and `ray_build` rows above: (`parry3d_trimesh_new` − `mid_geom_triangulate`) '
        f'÷ (per-ray saving, where a ray set of {RAYS_PER_ITERATION} is one `ray_hit` iteration). '
        'A derived figure from one machine\'s run, not a measurement of its own.')
    out('')
    out('| tris | Extra build cost | Saving per ray | Break-even |')
    out('|---|---|---|---|')
    rows = 0
    for s in sizes:
        extra = prep_par[s][1] - prep_mid[s][1]
        saving = (mid[s][1] - par[s][1]) / RAYS_PER_ITERATION
        if saving <= 0:
            be = 'never (no saving)'
        elif extra <= 0:
            be = 'immediately'
        else:
            be = f'{extra / saving:,.0f} rays'
        out(f'| {s:,} | {fmt_ns(extra)} | {fmt_ns(saving)} | {be} |')
        rows += 1
    out('')
    return rows


# ── self-test ─────────────────────────────────────────────────────────────────────────────────

_SAMPLE = """\
Benchmarking mesh_triangulate/224
Benchmarking mesh_triangulate/224: Warming up for 3.0000 s
Benchmarking mesh_triangulate/224: Analyzing
mesh_triangulate/224    time:   [24.2 µs 24.4 µs 24.5 µs]
                        thrpt:  [9.1 Melem/s 9.2 Melem/s 9.3 Melem/s]

\x1b[1mmesh_generate/cuboid\x1b[0m
                        time:   [1.3 µs 1.37 µs 1.4 µs]

mesh_raycast/with_triangulate/65024
                        time:   [4.5 ms 4.62 ms 4.7 ms]

ffi_mesh_small_calls/ffi_vert_count
                        time:   [700.0 ps 750.7 ps 800.0 ps]

not_a_result_line
"""


def selftest():
    r = parse(_SAMPLE)
    checks = [
        (r['mesh_triangulate'][NO_VARIANT][224][1], 24_400.0),
        (r['mesh_generate']['cuboid'][None][1], 1_370.0),
        (r['mesh_raycast']['with_triangulate'][65024][1], 4_620_000.0),
        (r['ffi_mesh_small_calls']['ffi_vert_count'][None][1], 0.7507),
    ]
    for got, want in checks:
        assert abs(got - want) < 1e-6, (got, want)
    assert len(r) == 4, list(r)
    # An empty log has every group missing, and `check` must say so.
    assert len(problems('mesh', parse(''))) == len(EXPECTED['mesh'])
    # One group present, with a size missing, is reported by size.
    partial = parse('mesh_triangulate/224 time: [1 µs 1 µs 1 µs]\n')
    assert any('mesh_triangulate' in p for p in problems('mesh', partial)) is True
    assert any('size 3,968' in p for p in problems('mesh', partial))
    # A ratio row is produced when both sides exist.
    two = parse('tri_convex/mid_geom/16 time: [2 µs 2 µs 2 µs]\ntri_convex/earcut/16 time: [1 µs 1 µs 1 µs]\n')
    text = report('vs', two)
    assert '0.50×' in text, text
    # Unit formatting.
    assert fmt_ns(750.7e-3) == '751 ps' and fmt_ns(1500) == '1.50 µs' and fmt_ns(2e6) == '2.00 ms'
    print('selftest: ok')


def main(argv):
    if len(argv) >= 2 and argv[1] == 'selftest':
        selftest()
        return 0
    if len(argv) != 4 or argv[1] not in ('report', 'check') or argv[2] not in EXPECTED:
        print('usage: bench_mid_geom.py report|check <mesh|ffi|vs> <raw-file> | selftest', file=sys.stderr)
        return 2
    command, suite, path = argv[1], argv[2], argv[3]
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            raw = f.read()
    except FileNotFoundError:
        if command == 'report':
            print(f'*({path} not found)*')
            return 0
        print(f'{path} not found', file=sys.stderr)
        return 1
    results = parse(raw)
    if command == 'report':
        sys.stdout.write(report(suite, results))
        return 0
    found = problems(suite, results)
    for p in found:
        print(p)
    if found:
        print(f'{len(found)} expected result(s) missing', file=sys.stderr)
        return 1
    print(f'all expected results present for suite {suite}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
