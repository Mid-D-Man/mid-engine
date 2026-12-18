#!/usr/bin/env python3
# scripts/mid_geom_ffi_results.py
#
# NOTICE: Full documentation, design decisions, and fix history for this
# file live in docs/mid-geom.md, section "scripts/mid_geom_ffi_results.py"
#
# Turns the raw logs of .github/workflows/mid-geom-ffi-test.yml into the JSON
# the site's tests page reads (same shape as scripts/parse_test_results.py:
# build/branch/commit/rust_version/crate, summary, suites[{name, passed,
# failed, ignored, duration_s, tests[]}]) and prints a markdown job summary
# from that JSON.
#
#   mid_geom_ffi_results.py parse --out results.json --build 3 ... \
#       --cargo-raw ffi-rust-raw.txt \
#       --expect-suite mid_geom --expect-suite ffi --expect-suite ffi_header \
#       --c-log "Compile (header as C, C++, test.c shared and static)=ffi-compile-raw.txt" \
#       --c-log "C smoke test, libmid_geom.so=ffi-smoke-so-raw.txt" \
#       --c-log "C smoke test, libmid_geom.a=ffi-smoke-a-raw.txt" \
#       --valgrind ffi-valgrind-raw.txt --valgrind-status 0
#   mid_geom_ffi_results.py summary results.json
#
# The C-log and valgrind parsing is scripts/mid_ecs_ffi_results.py's own
# (imported, not copied): one `ok:`/`FAIL:` line of a C program's output is one
# test, and a log without the closing "=== N check(s) failed ===" line
# (compile error, link error, crash) is one failed "program ran to completion"
# check instead of an empty passing suite.
#
# Rust side: --cargo-raw is the output of the three `cargo test` runs the
# workflow makes (the `ffi_mesh::` unit tests, tests/ffi.rs, tests/ffi_header.rs),
# parsed by scripts/parse_test_results.py's parser. Each --expect-suite names a
# cargo test binary that must have produced at least one test; one that did not
# becomes a failed check, so a run that silently skipped a binary cannot pass.

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mid_ecs_ffi_results import parse_c_log, parse_valgrind, suite, test  # noqa: E402
from parse_test_results import parse_file  # noqa: E402


def rust_suites(path, expected):
    """Suites from the cargo log, plus one failed check per expected binary that ran nothing."""
    suites = parse_file(path, 'ffi tests')
    if sum(len(x['tests']) for x in suites) == 0:
        return [suite('mid-geom [ffi tests]', [test(
            'collected at least one test', False,
            'no `test ... ok/FAILED` lines in the cargo log: cargo missing, '
            'compile error, or every filter matched nothing')])]
    # parse_file labels a suite "<binary> [<label>]", turning `_` into `-` in the binary's name.
    norm = lambda n: n.replace('_', '-')  # noqa: E731
    seen = {norm(x['name'].split(' ')[0]) for x in suites if x['tests']}
    missing = [e for e in expected if norm(e) not in seen]
    if missing:
        suites.append(suite('mid-geom [expected test binaries]', [
            test(f'{e} ran at least one test', False,
                 f'no tests from the `{e}` test binary in the cargo log') for e in missing]))
    return suites


def cmd_parse(args):
    suites = []
    if args.cargo_raw:
        suites.extend(rust_suites(args.cargo_raw, args.expect_suite))
    for entry in args.c_log:
        label, _, path = entry.rpartition('=')
        suites.append(parse_c_log(label, path))
    if args.valgrind:
        suites.append(parse_valgrind(args.valgrind, args.valgrind_status))

    total = sum(s['passed'] + s['failed'] + s['ignored'] for s in suites)
    passed = sum(s['passed'] for s in suites)
    failed = sum(s['failed'] for s in suites)
    ignored = sum(s['ignored'] for s in suites)
    result = {
        'build': args.build,
        'branch': args.branch,
        'commit': args.commit[:8],
        'date': args.date,
        'rust_version': args.rust_version,
        'crate': 'mid-geom-ffi',
        'summary': {
            'total': total,
            'passed': passed,
            'failed': failed,
            'ignored': ignored,
            'duration_s': round(sum(s['duration_s'] for s in suites), 3),
        },
        'suites': suites,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"mid-geom-ffi: suites={len(suites)} passed={passed} failed={failed} ignored={ignored}")
    return 0


def cmd_summary(args):
    try:
        result = json.loads(Path(args.json).read_text())
    except FileNotFoundError:
        print("## mid-geom FFI Test Results\n")
        print("`mid-geom-ffi-test-results.json` wasn't produced. The parse step above "
              "likely failed before writing it. Check its log.")
        return 0
    s = result['summary']
    out = [f"## mid-geom FFI Test Results — Build #{result['build']}", '',
           f"Branch: `{result['branch']}` &nbsp;|&nbsp; Commit: `{result['commit']}` "
           f"&nbsp;|&nbsp; Rust: `{result['rust_version']}`", '']
    if s['total'] == 0:
        out.append("### ⚠️ No checks were collected. Check the raw logs")
    elif s['failed'] == 0:
        out.append(f"### ✅ All {s['total']} checks passed")
    else:
        out.append(f"### ❌ {s['failed']} of {s['total']} checks failed")
    out.append('')
    failing = [(x['name'], t) for x in result['suites'] for t in x['tests']
               if t['status'] == 'failed']
    if failing:
        out += ['### Failures', '']
        for sname, t in failing:
            out.append(f"- **{sname} :: {t['name']}**")
            detail = (t.get('output') or '').strip().splitlines()
            if detail:
                out.append(f"  - `{detail[0]}`")
        out.append('')
    out += ['| Suite | Passed | Failed |', '|---|---|---|']
    for x in result['suites']:
        mark = '✅' if x['failed'] == 0 else '❌'
        out.append(f"| {mark} {x['name']} | {x['passed']} | {x['failed']} |")
    out.append('')
    for x in result['suites']:
        out.append(f"<details><summary>{x['name']} — {len(x['tests'])} checks</summary>")
        out += ['', '| Check | Status |', '|---|---|']
        for t in x['tests']:
            out.append(f"| {t['name']} | {'✅' if t['status'] == 'passed' else '❌'} |")
        out += ['', '</details>', '']
    # GitHub drops a step summary over 1024 KiB; this one is a few tens of KiB, the cap is a guard.
    text = '\n'.join(out)
    print(text[:900_000])
    return 0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    pp = sub.add_parser('parse')
    pp.add_argument('--out', required=True)
    pp.add_argument('--build', default='0')
    pp.add_argument('--branch', default='unknown')
    pp.add_argument('--commit', default='unknown')
    pp.add_argument('--date', default='')
    pp.add_argument('--rust-version', default='stable')
    pp.add_argument('--cargo-raw')
    pp.add_argument('--expect-suite', action='append', default=[],
                    help='a cargo test binary that must have run at least one test')
    pp.add_argument('--c-log', action='append', default=[],
                    help='"suite label=path" for one raw C log')
    pp.add_argument('--valgrind')
    pp.add_argument('--valgrind-status', type=int, default=0)
    pp.set_defaults(fn=cmd_parse)

    ps = sub.add_parser('summary')
    ps.add_argument('json')
    ps.set_defaults(fn=cmd_summary)

    args = p.parse_args()
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
