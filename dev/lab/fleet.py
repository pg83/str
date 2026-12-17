#!/usr/bin/env python3
"""Manage fleet training measurements in dev/lab/fleet/.

Examples:
    dev/lab/fleet.py status
    dev/lab/fleet.py import path/to/run.txt.xz --slug amd-epyc-9654-cfarm
    dev/lab/fleet.py import path/to/probes/ --apply
    dev/lab/fleet.py import-gha latest
    dev/lab/fleet.py import-gha 50177816831 --apply
"""
import argparse
import collections
import json
import lzma
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FLEET = HERE / 'fleet'
sys.path.insert(0, str(ROOT / 'dev'))
sys.path.insert(0, str(HERE))
import objective  # noqa: E402
import rules  # noqa: E402

SLUG_RE = re.compile(r'^[a-z0-9][a-z0-9_-]*$')
TAG_RE = re.compile(r'^[A-Za-z0-9_-]+$')
HW_KEYS = ('vendor', 'eax1', 'l1d_kb', 'l2_kb', 'l3_kb', 'l3_sharing', 'fsrm', 'fsrs', 'fzrm', 'l3_incl')
SHOW_BITS = ('AMD', 'AVX2', 'AVX512', 'ZMM', 'JCC', 'ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL')


def clean_slug(raw):
    """Normalize a raw host/CPU slug into canonical lowercase [a-z0-9_-]+."""
    s = raw.strip().lower()
    s = re.sub(r'[^a-z0-9_-]+', '-', s)
    s = re.sub(r'\b(intel|xeon|core|amd|epyc|ryzen)-(?:r|tm)(?=-|$)', r'\1', s)
    s = re.sub(r'-\d+-core(?=-|$)', '', s)
    s = re.sub(r'-(?:cpu|processor)(?=-|$)', '', s)
    s = re.sub(r'-{2,}', '-', s).strip('-')
    return s


def strip_run_ext(name):
    stem = name
    for ext in ('.xz', '.gz', '.txt'):
        if stem.endswith(ext):
            stem = stem[:-len(ext)]
    return stem


def is_bench_file(path):
    name = path.name
    return name.endswith('.txt.xz') or name.endswith('.txt.gz') or name.endswith('.txt')


def discover_inputs(paths):
    """Expand file/directory arguments into sorted bench output paths."""
    found = []
    seen = set()
    for raw in paths:
        p = Path(raw).resolve()
        if not p.exists():
            raise SystemExit('input path does not exist: %s' % raw)
        if p.is_file():
            if not is_bench_file(p):
                raise SystemExit('unsupported file extension: %s (expected .txt, .txt.gz, or .txt.xz)' % p.name)
            if p not in seen:
                seen.add(p)
                found.append(p)
        elif p.is_dir():
            for f in sorted(p.rglob('*')):
                if not f.is_file() or not is_bench_file(f):
                    continue
                if f.name == 'err.txt' or f.name.startswith('err.'):
                    continue
                if f not in seen:
                    seen.add(f)
                    found.append(f)
        else:
            raise SystemExit('not a regular file or directory: %s' % raw)
    if not found:
        raise SystemExit('no bench output files (.txt, .txt.gz, .txt.xz) found in inputs')
    return found


def derive_slug_and_tag(path, forced_slug=None):
    """Derive (slug, tag_or_None) from filename or sibling run.json."""
    stem = strip_run_ext(path.name)
    tag = None
    slug = forced_slug

    if '.' in stem:
        parts = stem.split('.', 1)
        base, raw_tag = parts[0], parts[1]
        if TAG_RE.match(raw_tag):
            tag = raw_tag
            stem = base
    else:
        m = re.match(r'^(.+-gha)-(s\d+|r\d+)$', stem)
        if m:
            stem, tag = m.group(1), m.group(2)

    if stem == 'out':
        rj = path.parent / 'run.json'
        if rj.exists():
            try:
                info = json.loads(rj.read_text())
            except json.JSONDecodeError:
                info = {}
            if not slug and info.get('slug'):
                slug = clean_slug(str(info['slug']))
            if not tag and re.match(r'^r\d+$', path.parent.name):
                tag = path.parent.name

    if not slug:
        if stem == 'out':
            raise SystemExit('cannot infer slug from %s (pass --slug SLUG)' % path)
        slug = clean_slug(stem)
    else:
        slug = clean_slug(slug)

    if not SLUG_RE.match(slug):
        raise SystemExit('invalid machine slug %r (from %s)' % (slug, path))
    if tag is not None and not TAG_RE.match(tag):
        tag = re.sub(r'[^A-Za-z0-9_-]+', '-', tag).strip('-') or None
    return slug, tag


def read_raw_bytes(path):
    if path.name.endswith('.xz'):
        return lzma.decompress(path.read_bytes())
    if path.name.endswith('.gz'):
        return objective.gzip.decompress(path.read_bytes())
    return path.read_bytes()


def write_fleet_xz(src_path, dst_path):
    if src_path.name.endswith('.xz'):
        shutil.copy2(src_path, dst_path)
    else:
        dst_path.write_bytes(lzma.compress(read_raw_bytes(src_path), preset=6))


def hw_signature(run):
    return (run.facts,) + tuple(run.meta.get(k) for k in HW_KEYS)


def format_status(src, runs, hosts, wls, fleet_dir):
    by_m = collections.defaultdict(list)
    for r in runs:
        by_m[r.machine].append(r)

    lines = [
        'Fleet: %s (%d machines, %d files, %.1f KiB)' % (
            fleet_dir, len(hosts), len(runs),
            sum(r.path.stat().st_size for r in runs) / 1024.0,
        ),
        '',
        '%-30s %4s  %-9s %5s %6s  %-36s %4s  %8s' % (
            'Machine', 'Runs', 'Arch', 'L2', 'L3sh', 'Bits', 'Vbad', 'geomean',
        ),
        '-' * 112,
    ]
    for m in sorted(hosts):
        h = hosts[m]
        mruns = by_m[m]
        arch = '%x/%x' % (h['family'], h['model'])
        bits = ','.join(b for b in SHOW_BITS if b in h['bits'])
        vbads = [r.validate_done for r in mruns]
        vbad = str(sum(v for v in vbads if v is not None)) if all(v is not None for v in vbads) else '?'
        gms = [
            int(r.accept[k]['ratio_ppm']) / 1e4
            for r in mruns
            for k in (('geomean',) if 'geomean' in r.accept else ('cut',) if 'cut' in r.accept else ())
        ]
        gm_s = ('%+7.2f%%' % statistics.median(gms)) if gms else '     n/a'
        lines.append('%-30s %4d  %-9s %4dK %5dK  %-36s %4s  %8s' % (
            m[:30], h['nruns'], arch, h['l2_kb'], h['l3_share_kb'], bits[:36], vbad, gm_s,
        ))
    return '\n'.join(lines) + '\n'


def cmd_status(args):
    fdir = Path(args.fleet).resolve()
    src = rules.Sources(ROOT)
    runs = objective.load_fleet(fdir)
    hosts, wls = objective.machine_wls(runs, src.bits)
    rules.validate_fleet(src, runs, hosts, wls)
    sys.stdout.write(format_status(src, runs, hosts, wls, fdir))
    return 0


def import_paths(input_paths, fleet_dir, forced_slug=None, apply=False):
    fdir = Path(fleet_dir).resolve()
    files = discover_inputs(input_paths)
    src = rules.Sources(ROOT)

    grouped = collections.defaultdict(list)
    errors = []
    for f in files:
        slug, tag = derive_slug_and_tag(f, forced_slug=forced_slug)
        run = objective.Run(f)
        verrs = rules.validate_run(src, run)
        if verrs:
            errors.extend(verrs)
            continue
        grouped[slug].append((f, tag, run))

    if errors:
        raise SystemExit('validation failed for imported run(s):\n  ' + '\n  '.join(errors))

    # Check hardware consistency within each imported machine slug and plan target filenames.
    planned = {}  # slug -> [(src_path, dst_name)]
    for slug, items in sorted(grouped.items()):
        sig0 = hw_signature(items[0][2])
        for f, _, run in items[1:]:
            sig = hw_signature(run)
            if sig != sig0:
                diffs = []
                if run.facts != items[0][2].facts:
                    diffs.append('facts %#x vs %#x' % (items[0][2].facts, run.facts))
                for k in HW_KEYS:
                    if run.meta.get(k) != items[0][2].meta.get(k):
                        diffs.append('%s %s vs %s' % (k, items[0][2].meta.get(k), run.meta.get(k)))
                raise SystemExit(
                    'hardware mismatch within slug %s (%s vs %s): %s\n'
                    'Use --slug to separate distinct hardware configurations.'
                    % (slug, items[0][0].name, f.name, ', '.join(diffs))
                )

        if len(items) == 1:
            planned[slug] = [(items[0][0], '%s.txt.xz' % slug)]
        else:
            used_tags = set()
            out_items = []
            for idx, (f, tag, _) in enumerate(items):
                t = tag or ('r%d' % idx)
                while t in used_tags:
                    t = '%s_%d' % (t, idx)
                used_tags.add(t)
                out_items.append((f, '%s.%s.txt.xz' % (slug, t)))
            planned[slug] = out_items

    # Load existing fleet (if non-empty) to compute before/after prediction diffs.
    old_state = None
    if fdir.exists() and any(fdir.iterdir()):
        old_state = rules.decide(ROOT, fdir)

    replaced = collections.defaultdict(list)
    with tempfile.TemporaryDirectory(prefix='str-fleet-stage-') as tmp:
        stage = Path(tmp)
        if fdir.exists():
            for existing in sorted(fdir.iterdir()):
                if not existing.is_file():
                    continue
                em = objective.machine_of(strip_run_ext(existing.name))
                if em in planned:
                    replaced[em].append(existing.name)
                    continue
                shutil.copy2(existing, stage / existing.name)

        for slug, items in sorted(planned.items()):
            for src_path, dst_name in items:
                write_fleet_xz(src_path, stage / dst_name)

        new_src, new_hosts, new_wls, new_model, new_bundles, _ = rules.decide(ROOT, stage)
        for m, h in sorted(new_hosts.items()):
            rules.predict_regimes(new_src, new_model, h)
        staged_runs = objective.load_fleet(stage)

        print('Planned import into %s:' % fdir)
        for slug, items in sorted(planned.items()):
            h = new_hosts[slug]
            action = 'replace %d file(s)' % len(replaced[slug]) if replaced[slug] else 'add'
            names = ', '.join(dst for _, dst in items)
            print('  %-28s [%s -> %d run(s)] arch=%x/%x l2=%dK l3sh=%dK (%s)' % (
                slug, action, len(items), h['family'], h['model'], h['l2_kb'], h['l3_share_kb'], names,
            ))

        print('')
        print('Full staged fleet: %d machines, %d files, %d bundles (%s)' % (
            len(new_hosts), len(staged_runs), len(new_bundles),
            ', '.join(b['name'] for b in new_bundles),
        ))

        if old_state is not None:
            old_src, old_hosts, _, old_model, _, _ = old_state
            print('')
            print('Dispatch diff on existing hosts:')
            any_diff = False
            for m in sorted(old_hosts):
                diffs = rules.diff_predictions(
                    rules.predict_host(old_src, old_model, old_hosts[m]),
                    rules.predict_host(new_src, new_model, old_hosts[m]),
                )
                if diffs:
                    any_diff = True
                    print('  %s:' % m)
                    for d in diffs:
                        print('    %s' % d)
            if not any_diff:
                print('  (no changes on existing hosts)')

        if not apply:
            print('')
            print('Dry run OK. Re-run with --apply to write into %s.' % fdir)
            return 0

        fdir.mkdir(parents=True, exist_ok=True)
        for slug, items in sorted(planned.items()):
            new_names = {dst for _, dst in items}
            for src_path, dst_name in items:
                tmp_dst = fdir / ('.%s.tmp.%d' % (dst_name, os.getpid()))
                shutil.copy2(stage / dst_name, tmp_dst)
                os.replace(tmp_dst, fdir / dst_name)
            for old_name in replaced.get(slug, ()):
                if old_name not in new_names:
                    old_path = fdir / old_name
                    if old_path.exists():
                        old_path.unlink()

    # Final strict validation against the live fleet directory.
    rules.decide(ROOT, fdir)
    print('')
    print('Applied and validated %s.' % fdir)
    return 0


def cmd_import(args):
    return import_paths(args.paths, args.fleet, forced_slug=args.slug or None, apply=args.apply)


def resolve_gha_run_id(run_id, workflow):
    if run_id and run_id != 'latest':
        return run_id
    out = subprocess.check_output(
        ['gh', 'run', 'list', '--workflow', workflow, '--status', 'completed', '--limit', '1', '--json', 'databaseId'],
        cwd=ROOT, text=True,
    )
    items = json.loads(out)
    if not items:
        raise SystemExit('no completed runs found for workflow %s' % workflow)
    return str(items[0]['databaseId'])


def cmd_import_gha(args):
    rid = resolve_gha_run_id(args.run_id, args.workflow)
    print('Downloading probe artifacts from GitHub Actions run %s...' % rid, flush=True)
    with tempfile.TemporaryDirectory(prefix='str-gha-probes-') as tmp:
        subprocess.run(
            ['gh', 'run', 'download', rid, '-p', 'probe-*', '-D', tmp],
            cwd=ROOT, check=True,
        )
        return import_paths([tmp], args.fleet, forced_slug=args.slug or None, apply=args.apply)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    sp_st = sub.add_parser('status', help='validate and summarize fleet measurements')
    sp_st.add_argument('--fleet', default=str(FLEET), help='fleet directory (default dev/lab/fleet)')
    sp_st.set_defaults(func=cmd_status)

    sp_im = sub.add_parser('import', help='validate and import local bench output file(s) or directory')
    sp_im.add_argument('paths', nargs='+', help='bench output file(s) or directory containing them')
    sp_im.add_argument('--slug', default='', help='override machine slug (only for a single hardware type)')
    sp_im.add_argument('--fleet', default=str(FLEET), help='target fleet directory (default dev/lab/fleet)')
    sp_im.add_argument('--apply', action='store_true', help='write files into fleet directory (default dry-run)')
    sp_im.set_defaults(func=cmd_import)

    sp_gh = sub.add_parser('import-gha', help='download and import GitHub Actions fleet probe artifacts via gh')
    sp_gh.add_argument('run_id', nargs='?', default='latest', help='workflow run ID or "latest" (default)')
    sp_gh.add_argument('--workflow', default='fleet.yml', help='workflow filename (default fleet.yml)')
    sp_gh.add_argument('--slug', default='', help='override machine slug')
    sp_gh.add_argument('--fleet', default=str(FLEET), help='target fleet directory (default dev/lab/fleet)')
    sp_gh.add_argument('--apply', action='store_true', help='write files into fleet directory (default dry-run)')
    sp_gh.set_defaults(func=cmd_import_gha)

    args = ap.parse_args()
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
