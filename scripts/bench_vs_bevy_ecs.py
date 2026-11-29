# ============================================================================
# NOTICE: Full documentation, design decisions, and fix history for this file
# live in docs/ecs-vs-bevy-ecs.md, section "bench_vs_bevy_ecs.py"
# ============================================================================
#
# scripts/bench_vs_bevy_ecs.py
# Parses the criterion output of the ecs-vs-bevy-ecs benches and prints a
# markdown summary: one table per group, with a ratio column against each
# baseline engine that has a result in that group.
#
# Inputs (current directory, either may be missing):
#   bench-vs-bevy-ecs-raw.txt   vs_bevy_ecs bench: mid-ecs and bevy_ecs
#   bench-vs-flecs-raw.txt      vs_flecs bench: flecs_ecs and its variants
#
# Both benches use the same group names, so a group's rows from the two
# files end up in one table. Baselines: the `bevy_ecs` variant, and the
# `flecs_ecs` variant (exactly that name, so `flecs_ecs_batched` and
# `flecs_ecs_uncached` are compared against it, not used as a baseline).
#
# Called from .github/workflows/bench-vs-bevy-ecs.yml.
#
# Same parsing and badge thresholds as scripts/bench_vs_mat4_fastest.py.
# This script reports numbers and ratios only and never guesses a cause.

import re
import sys
from collections import OrderedDict

RE_ANSI = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
RE_RESULT = re.compile(
    r'^(\S[^\n]+?)\s+time:\s+\[\s*([\d.]+\s+\S+)\s+([\d.]+\s+\S+)\s+([\d.]+\s+\S+)\s*\]',
    re.MULTILINE,
)

RAW_FILES = ['bench-vs-bevy-ecs-raw.txt', 'bench-vs-flecs-raw.txt']
FLECS_BASELINE = 'flecs_ecs'

texts = []
for path in RAW_FILES:
    try:
        raw = open(path, encoding='utf-8', errors='replace').read()
    except FileNotFoundError:
        continue
    texts.append(RE_ANSI.sub('', raw))

if not texts:
    print("*(no bench raw files found: " + ", ".join(RAW_FILES) + ")*")
    sys.exit(0)


def to_ns(s):
    try:
        val, unit = s.strip().split()
        val = float(val)
        if 'µs' in unit or 'us' in unit:
            return val * 1_000
        if 'ms' in unit:
            return val * 1_000_000
        if unit == 's':
            return val * 1_000_000_000
        return val  # assume ns
    except Exception:
        return None


rows = []
for text in texts:
    for m in RE_RESULT.finditer(text):
        name = m.group(1).strip()
        mean = m.group(3).strip()
        parts = name.split('/')
        group   = '/'.join(parts[:-1]) if len(parts) >= 2 else name
        variant = parts[-1]            if len(parts) >= 2 else ''
        rows.append((group, variant, mean, to_ns(mean)))

groups = OrderedDict()
for g, v, m, ns in rows:
    groups.setdefault(g, []).append((v, m, ns))


def badge(ratio):
    if ratio <= 1.05:
        return "✅ parity"
    if ratio <= 1.5:
        return f"⚠️ {ratio:.2f}×"
    if ratio <= 5.0:
        return f"❌ {ratio:.2f}×"
    return f"🔴 {ratio:.0f}× slower"


def find_ns(variants, match):
    for v, _, ns in variants:
        if match(v.lower()):
            return ns
    return None


mid_vs_bevy = []    # (group, mid_ns, bevy_ns)
mid_vs_flecs = []   # (group, mid_ns, flecs_ns)
flecs_vs_bevy = []  # (group, flecs_ns, bevy_ns)

for group, variants in groups.items():
    bevy_ns  = find_ns(variants, lambda v: 'bevy_ecs' in v)
    flecs_ns = find_ns(variants, lambda v: v == FLECS_BASELINE)
    mid_ns   = find_ns(variants, lambda v: 'mid-ecs' in v)

    # A ratio column only makes sense when the group has something to
    # compare against besides the baseline itself.
    show_bevy  = bool(bevy_ns) and len(variants) > 1
    show_flecs = bool(flecs_ns) and len(variants) > 1

    print(f"#### {group}")
    header = ["Impl", "Mean"]
    if show_bevy:
        header.append("vs bevy_ecs")
    if show_flecs:
        header.append("vs flecs_ecs")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))

    for v, m, ns in variants:
        cells = [v, m]
        if show_bevy:
            if 'bevy_ecs' in v.lower():
                cells.append("baseline")
            else:
                cells.append(badge(ns / bevy_ns) if ns else "")
        if show_flecs:
            if v == FLECS_BASELINE:
                cells.append("baseline")
            else:
                cells.append(badge(ns / flecs_ns) if ns else "")
        print("| " + " | ".join(cells) + " |")
    print()

    if mid_ns and bevy_ns:
        mid_vs_bevy.append((group, mid_ns, bevy_ns))
    if mid_ns and flecs_ns:
        mid_vs_flecs.append((group, mid_ns, flecs_ns))
    if flecs_ns and bevy_ns:
        flecs_vs_bevy.append((group, flecs_ns, bevy_ns))


def recap(title, left, right, pairs):
    if not pairs:
        return
    print(f"> **Recap — {left} vs {right}, {title}:**")
    for group, a_ns, b_ns in pairs:
        print(f"> - `{group}`: **{a_ns / b_ns:.1f}×** ({a_ns:,.0f} ns vs {b_ns:,.0f} ns)")
    print(">")


recap("this run", "mid-ecs", "bevy_ecs", mid_vs_bevy)
recap("this run", "mid-ecs", "flecs_ecs", mid_vs_flecs)
recap("this run", "flecs_ecs", "bevy_ecs", flecs_vs_bevy)

if mid_vs_bevy or mid_vs_flecs or flecs_vs_bevy:
    print("> Large ratios are a real signal to go profile, not an accepted")
    print("> cost — see `benches/ecs-vs-bevy-ecs/benches/vs_bevy_ecs.rs`'s")
    print("> own top doc comment for what each workload actually stresses")
    print("> and the one workload (`spawn`) that isn't perfectly apples-to-")
    print("> apples between the two engines' APIs.")
    if mid_vs_flecs or flecs_vs_bevy:
        print(">")
        print("> flecs rows come from a separate bench binary run after the")
        print("> bevy one on the same runner, with world creation and teardown")
        print("> excluded (see `world_new_and_drop`). Read `docs/ecs-vs-bevy-ecs.md`")
        print("> before drawing conclusions from them.")
