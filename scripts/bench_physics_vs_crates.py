#!/usr/bin/env python3
# scripts/bench_physics_vs_crates.py
#
# Reads Criterion output from `benches/physics-vs-crates` and prints a markdown
# summary table per benchmark group with ratio-vs-mid-engine comparisons.
# Follows docs/benching-standards.md (same RE_ANSI/RE_RESULT shape as
# scripts/bench_mid_geom.py).
#
# Usage:
#   python3 scripts/bench_physics_vs_crates.py report vs    <raw-file>
#   python3 scripts/bench_physics_vs_crates.py check  vs    <raw-file>
#   python3 scripts/bench_physics_vs_crates.py report avian <raw-file>
#   python3 scripts/bench_physics_vs_crates.py check  avian <raw-file>
#   python3 scripts/bench_physics_vs_crates.py selftest

import re
import sys
from collections import OrderedDict

RE_ANSI = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
RE_RESULT = re.compile(
    r"^(\S[^\n]+?)\s+time:\s+\[\s*([\d.]+\s+\S+)\s+([\d.]+\s+\S+)\s+([\d.]+\s+\S+)\s*\]",
    re.MULTILINE,
)

UNIT_NS = {
    "ps": 1e-3,
    "ns": 1.0,
    "µs": 1e3,
    "us": 1e3,
    "ms": 1e6,
    "s": 1e9,
}

EXPECTED = {
    "vs": {
        "broadphase_dynamic_overlap": (
            "bodies",
            [256, 1024],
            ["mid_geom_bvh", "parry3d_bvh", "rstar_rtree"],
        ),
        "rigid_body_step_stack": (
            "ticks",
            [60],
            ["mid_physics_tgs", "mid_physics_pgs", "rapier3d"],
        ),
        "rigid_body_step_shower": (
            "bodies",
            [64, 256],
            ["mid_physics_tgs", "mid_physics_pgs", "rapier3d"],
        ),
        "narrowphase_manifold": (
            "pairs",
            [256],
            ["sphere_sphere", "sphere_obb", "obb_obb"],
        ),
        "joints_step": (
            "ticks",
            [60],
            ["mid_physics_chain", "mid_physics_mixed", "rapier3d_chain"],
        ),
        "ccd_bullet_sweep": (
            "ticks",
            [60],
            ["mid_physics_ccd", "rapier3d_ccd"],
        ),
        "character_controller": (
            "ticks",
            [60],
            ["mid_physics", "rapier3d"],
        ),
    },
    "avian": {
        "avian_step_stack": ("ticks", [60], ["avian3d"]),
        "avian_step_shower": ("bodies", [64], ["avian3d"]),
    },
}

BASELINE_VARIANT = {
    "broadphase_dynamic_overlap": "mid_geom_bvh",
    "rigid_body_step_stack": "mid_physics_tgs",
    "rigid_body_step_shower": "mid_physics_tgs",
    "joints_step": "mid_physics_chain",
    "ccd_bullet_sweep": "mid_physics_ccd",
    "character_controller": "mid_physics",
}


def to_ns(value_str: str) -> float:
    parts = value_str.strip().split()
    if len(parts) != 2 or parts[1] not in UNIT_NS:
        raise ValueError(f"Unrecognized time string: {value_str!r}")
    return float(parts[0]) * UNIT_NS[parts[1]]


def parse_results(raw_text: str) -> dict:
    clean = RE_ANSI.sub("", raw_text)
    parsed = OrderedDict()
    for match in RE_RESULT.finditer(clean):
        bench_id, low, mid, high = match.groups()
        parts = bench_id.strip().split("/")
        if len(parts) == 3:
            group, variant, size = parts[0], parts[1], parts[2]
        elif len(parts) == 2:
            group, variant, size = parts[0], parts[1], "-"
        else:
            continue
        parsed.setdefault(group, OrderedDict()).setdefault(size, OrderedDict())[variant] = (
            low.strip(),
            mid.strip(),
            high.strip(),
        )
    return parsed


def format_report(suite: str, parsed: dict) -> str:
    spec = EXPECTED[suite]
    lines = []
    for group, (size_label, sizes, variants) in spec.items():
        lines.append(f"#### `{group}`")
        lines.append("")
        base = BASELINE_VARIANT.get(group)
        if base:
            lines.append(f"| {size_label} | variant | median | range | vs `{base}` |")
            lines.append("|---:|---|---:|---:|---:|")
        else:
            lines.append(f"| {size_label} | variant | median | range |")
            lines.append("|---:|---|---:|---:|")

        grp_data = parsed.get(group, {})
        for sz in sizes:
            sz_key = str(sz)
            row_map = grp_data.get(sz_key, {})
            base_ns = None
            if base and base in row_map:
                base_ns = to_ns(row_map[base][1])
            for var in variants:
                if var not in row_map:
                    cols = [sz_key, f"`{var}`", "_missing_", "-"]
                    if base:
                        cols.append("-")
                else:
                    low, mid, high = row_map[var]
                    cols = [sz_key, f"`{var}`", f"**{mid}**", f"{low} .. {high}"]
                    if base:
                        if base_ns and base_ns > 0:
                            ratio = to_ns(mid) / base_ns
                            cols.append(f"{ratio:.2f}x")
                        else:
                            cols.append("-")
                lines.append("| " + " | ".join(cols) + " |")
        lines.append("")
    return "\n".join(lines)


def check_missing(suite: str, parsed: dict) -> list:
    missing = []
    for group, (_label, sizes, variants) in EXPECTED[suite].items():
        grp_data = parsed.get(group, {})
        for sz in sizes:
            sz_key = str(sz)
            row_map = grp_data.get(sz_key, {})
            for var in variants:
                if var not in row_map:
                    missing.append(f"{group}/{var}/{sz_key}")
    return missing


def run_selftest() -> int:
    sample = "\n".join(
        [
            "broadphase_dynamic_overlap/mid_geom_bvh/256 time: [42.10 µs 43.00 µs 44.20 µs]",
            "broadphase_dynamic_overlap/parry3d_bvh/256 time: [58.00 µs 60.20 µs 61.80 µs]",
            "broadphase_dynamic_overlap/rstar_rtree/256 time: [90.10 µs 92.40 µs 95.00 µs]",
            "broadphase_dynamic_overlap/mid_geom_bvh/1024 time: [190.0 µs 195.0 µs 201.0 µs]",
            "broadphase_dynamic_overlap/parry3d_bvh/1024 time: [250.0 µs 260.0 µs 270.0 µs]",
            "broadphase_dynamic_overlap/rstar_rtree/1024 time: [410.0 µs 420.0 µs 430.0 µs]",
            "rigid_body_step_stack/mid_physics_tgs/60 time: [310.0 µs 320.0 µs 335.0 µs]",
            "rigid_body_step_stack/mid_physics_pgs/60 time: [210.0 µs 220.0 µs 230.0 µs]",
            "rigid_body_step_stack/rapier3d/60 time: [400.0 µs 410.0 µs 420.0 µs]",
            "rigid_body_step_shower/mid_physics_tgs/64 time: [1.10 ms 1.15 ms 1.20 ms]",
            "rigid_body_step_shower/mid_physics_pgs/64 time: [0.80 ms 0.85 ms 0.90 ms]",
            "rigid_body_step_shower/rapier3d/64 time: [1.40 ms 1.45 ms 1.50 ms]",
            "rigid_body_step_shower/mid_physics_tgs/256 time: [5.10 ms 5.20 ms 5.40 ms]",
            "rigid_body_step_shower/mid_physics_pgs/256 time: [3.90 ms 4.00 ms 4.10 ms]",
            "rigid_body_step_shower/rapier3d/256 time: [6.20 ms 6.30 ms 6.50 ms]",
            "narrowphase_manifold/sphere_sphere/256 time: [1.20 µs 1.25 µs 1.30 µs]",
            "narrowphase_manifold/sphere_obb/256 time: [3.10 µs 3.20 µs 3.30 µs]",
            "narrowphase_manifold/obb_obb/256 time: [8.40 µs 8.60 µs 8.90 µs]",
            "joints_step/mid_physics_chain/60 time: [900.0 µs 920.0 µs 940.0 µs]",
            "joints_step/mid_physics_mixed/60 time: [410.0 µs 420.0 µs 430.0 µs]",
            "joints_step/rapier3d_chain/60 time: [500.0 µs 510.0 µs 520.0 µs]",
            "ccd_bullet_sweep/mid_physics_ccd/60 time: [350.0 µs 360.0 µs 370.0 µs]",
            "ccd_bullet_sweep/rapier3d_ccd/60 time: [290.0 µs 300.0 µs 310.0 µs]",
            "character_controller/mid_physics/60 time: [220.0 µs 230.0 µs 240.0 µs]",
            "character_controller/rapier3d/60 time: [180.0 µs 190.0 µs 200.0 µs]",
        ]
    )
    parsed = parse_results(sample)
    missing = check_missing("vs", parsed)
    if missing:
        print(f"selftest FAILED: missing {missing}", file=sys.stderr)
        return 1
    out = format_report("vs", parsed)
    assert "1.40x" in out, f"expected ratio 1.40x in report:\n{out}"
    print("selftest OK")
    return 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "selftest":
        return run_selftest()
    if len(sys.argv) != 4 or sys.argv[1] not in ("report", "check") or sys.argv[2] not in EXPECTED:
        print(
            "usage: bench_physics_vs_crates.py {report|check} {vs|avian} <raw-file> | selftest",
            file=sys.stderr,
        )
        return 2

    cmd, suite, raw_path = sys.argv[1], sys.argv[2], sys.argv[3]
    try:
        raw_text = open(raw_path, "r", encoding="utf-8", errors="replace").read()
    except OSError as exc:
        print(f"error reading {raw_path}: {exc}", file=sys.stderr)
        return 1 if cmd == "check" else 0

    parsed = parse_results(raw_text)
    if cmd == "report":
        print(format_report(suite, parsed))
        return 0

    missing = check_missing(suite, parsed)
    if missing:
        print("Missing expected benchmark results:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"All expected '{suite}' benchmark results present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
