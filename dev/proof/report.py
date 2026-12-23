#!/usr/bin/env python3
"""List the smoke and extended machine-code proofs materialized by ./build."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import targets
else:
    import targets

HERE = Path(__file__).resolve().parent


def results(path):
    if not path.is_file():
        return []
    return [json.loads(line[7:]) for line in path.read_text().splitlines() if line.startswith('RESULT ')]


def extended():
    for spec, funcs in targets.FUNCS.items():
        for config, func in funcs.items():
            yield targets.name(spec, config), func, spec, targets.SPLIT.get((spec, config), 1)
    for name, func, spec in targets.SIZE_CLASS:
        yield name, func, spec, 1
    for name, func, spec, _ in targets.SUBSTRING:
        yield name, func, spec, 1
    for spec, func in targets.DERIVED.items():
        yield spec, func, spec, targets.DERIVED_CASES.get(spec, 1)


def size_class_ci():
    for name, func, spec in targets.SIZE_CLASS_CI:
        yield name, func, spec, 1


def substring_all():
    for name, func, spec, _ in targets.SUBSTRING:
        yield name, func, spec, 1


def ci_incremental():
    yield from size_class_ci()
    yield from substring_all()


def smoke_complete(rows, flags):
    def option(key, default=None):
        return flags[flags.index(key) + 1] if key in flags else default

    classes = int(option('--classes', rows[0].get('classes') or 0))
    align = option('--align', 'all')
    expected = set(range(classes)) if align == 'all' else set(map(int, align.split(',')))
    limit = 'induct' if '--induct' in flags else int(option('--max', 256))
    bounds = dict(classes=classes, max=limit)
    for key, flag in [('class_lo', '--class-lo'), ('class_hi', '--class-hi')]:
        bounds[key] = int(option(flag)) if flag in flags else None
    return (len(rows) == len(expected) and {r.get('align') for r in rows} == expected
            and all(r.get(k) == v for r in rows for k, v in bounds.items()))


def extended_complete(rows, classes):
    return (len(rows) == 1 and rows[0].get('classes') == classes and rows[0].get('max') == 'induct'
            and (classes == 1 or 'align' not in rows[0]))


def report(title, out, cases, summary, complete):
    done, missing, cached_n = [], [], 0
    for name, func, spec, expected in cases:
        rows = results(out / (name + '.txt'))
        ok = rows and all((r.get('func'), r.get('spec'), r.get('result')) == (func, spec, 'proved') and not r.get('prefix') for r in rows)
        if ok and complete(rows, expected):
            paths = sum(r['paths'] for r in rows)
            seconds = sum(r['seconds'] for r in rows)
            is_cached = all(r.get('cached') for r in rows)
            if is_cached:
                cached_n += 1
            tag = ' [cached]' if is_cached else ''
            done.append(f'{name:28} {func:42} {paths:6} paths {seconds:9.1f} s{tag}')
        else:
            missing.append(f'{name:28} {func}')
    cache_note = f' ({cached_n} cached, {len(done) - cached_n} proved)' if cached_n else ''
    print(f'{title} proved {len(done)} of {len(done) + len(missing)}{cache_note}')
    if not summary:
        for line in done:
            print('  ' + line)
        if missing:
            print(f'Missing or out of date ({len(missing)})')
            for line in missing:
                print('  ' + line)
    return not missing


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, default=HERE.parent.parent / '.build')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--check-smoke', action='store_true', help='report only the smoke suite and fail if it is incomplete')
    ap.add_argument('--check-sc', action='store_true', help='verify CI incremental size-class proofs')
    ap.add_argument('--check-substring', action='store_true', help='verify all 24 memmem/strstr substring proofs')
    ap.add_argument('--check-ci', action='store_true', help='verify smoke + CI incremental size-class + all 24 substring proofs')
    args = ap.parse_args()
    out = args.build / 'proof'
    if args.check_sc or args.check_substring:
        ok = True
        if args.check_smoke:
            ok = report('Smoke', out / 'asm', targets.SMOKE, args.summary, smoke_complete) and ok
        if args.check_sc:
            ok = report('CI incremental size-class', out, size_class_ci(), args.summary, extended_complete) and ok
        if args.check_substring:
            ok = report('Substring (memmem/strstr)', out, substring_all(), args.summary, extended_complete) and ok
        raise SystemExit(0 if ok else 1)
    ok = report('Smoke', out / 'asm', targets.SMOKE, args.summary, smoke_complete)
    if args.check_smoke:
        raise SystemExit(0 if ok else 1)
    if args.check_ci:
        ok_inc = report('CI incremental (size-class + substring)', out, ci_incremental(), args.summary, extended_complete)
        raise SystemExit(0 if (ok and ok_inc) else 1)
    report('Extended', out, extended(), args.summary, extended_complete)


if __name__ == '__main__':
    main()
