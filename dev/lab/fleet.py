#!/usr/bin/env python3
"""Manage fleet training measurements in dev/lab/fleet.json + view.homelab.cam.

Examples:
    dev/lab/fleet.py status
    dev/lab/fleet.py fetch --url URL --sha256 SHA OUT
    dev/lab/fleet.py import path/to/run.txt.xz --slug amd-epyc-9654-cfarm
    dev/lab/fleet.py import path/to/probes/ --apply
    dev/lab/fleet.py import-gha latest --apply
"""
import argparse
import collections
import concurrent.futures
import hashlib
import http.client
import io
import json
import lzma
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MANIFEST = HERE / 'fleet.json'
FLEET_CACHE = ROOT / '.build/fleet_cache'
DEFAULT_UPLOAD_URL = os.environ.get('STR_VIEW_UPLOAD_URL', 'https://upload.view.lab.mesh/api/artifacts')

SLUG_RE = re.compile(r'^[a-z0-9][a-z0-9_-]*$')
TAG_RE = re.compile(r'^[A-Za-z0-9_-]+$')
HW_KEYS = ('vendor', 'eax1', 'eax1a', 'l1d_kb', 'l2_kb', 'l3_kb', 'l3_sharing', 'fsrm', 'fsrs', 'fzrm', 'l3_incl')
SHOW_BITS = ('AMD', 'ZEN5', 'ECORE', 'HV', 'AVX2', 'AVX512', 'ZMM', 'JCC', 'ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL')


def _imports():
    if str(ROOT / 'dev') not in sys.path:
        sys.path.insert(0, str(ROOT / 'dev'))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import objective  # noqa: E402
    import rules  # noqa: E402
    return objective, rules


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path=MANIFEST):
    p = Path(manifest_path)
    if not p.exists():
        raise ValueError('fleet manifest does not exist: %s' % p)
    data = json.loads(p.read_text())
    if not isinstance(data, dict):
        raise ValueError('invalid fleet manifest (expected JSON object): %s' % p)
    return data


def save_manifest(manifest, manifest_path=MANIFEST):
    p = Path(manifest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name('.%s.%d.tmp' % (p.name, os.getpid()))
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, p)


def _local_candidates(name, extra_dirs=()):
    cands = []
    if os.environ.get('STR_FLEET_CACHE'):
        cands.append(Path(os.environ['STR_FLEET_CACHE']) / name)
    for d in extra_dirs:
        cands.append(Path(d) / name)
    cands.append(FLEET_CACHE / name)
    return cands


def _mirror_to_cache(src_path, name, want_sha, cache_dir=FLEET_CACHE):
    if not cache_dir:
        return
    try:
        dst = Path(cache_dir) / name
        if dst.resolve() == Path(src_path).resolve():
            return
        if dst.is_file() and sha256_file(dst) == want_sha:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name('.%s.%d.tmp' % (dst.name, os.getpid()))
        shutil.copyfile(src_path, tmp)
        os.replace(tmp, dst)
    except OSError:
        pass


def fetch_file(url, want_sha, out_path, local_dirs=(), cache_dir=FLEET_CACHE):
    """Fetch one immutable fleet file by URL and verify its SHA-256."""
    out_path = Path(out_path)
    if out_path.is_file() and sha256_file(out_path) == want_sha:
        _mirror_to_cache(out_path, out_path.name, want_sha, cache_dir=cache_dir)
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name('.%s.%d.tmp' % (out_path.name, os.getpid()))

    for cand in _local_candidates(out_path.name, extra_dirs=local_dirs):
        if cand.is_file() and sha256_file(cand) == want_sha:
            shutil.copyfile(cand, tmp)
            os.replace(tmp, out_path)
            _mirror_to_cache(out_path, out_path.name, want_sha, cache_dir=cache_dir)
            return out_path

    errors = []
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'str-lab/1.0'})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            got_sha = hashlib.sha256(data).hexdigest()
            if got_sha != want_sha:
                errors.append('%s: sha256 %s != %s' % (url, got_sha, want_sha))
            else:
                tmp.write_bytes(data)
                os.replace(tmp, out_path)
                _mirror_to_cache(out_path, out_path.name, want_sha, cache_dir=cache_dir)
                return out_path
        except OSError as exc:
            errors.append('%s: %s' % (url, exc))
        time.sleep(2 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    raise SystemExit('cannot fetch %s (%s):\n  %s' % (out_path.name, want_sha, '\n  '.join(errors)))


def ensure_manifest_files(root=ROOT, manifest_path=None, cache_dir=None):
    """Materialize all files declared in dev/lab/fleet.json into local cache and return sorted Paths."""
    root = Path(root).resolve()
    mpath = Path(manifest_path).resolve() if manifest_path else (root / 'dev/lab/fleet.json')
    cdir = Path(cache_dir).resolve() if cache_dir else (root / '.build/fleet_cache')
    manifest = load_manifest(mpath)
    if not manifest:
        raise ValueError('fleet manifest is empty: %s' % mpath)
    cdir.mkdir(parents=True, exist_ok=True)

    missing = []
    out_paths = []
    for name in sorted(manifest):
        entry = manifest[name]
        dst = cdir / name
        out_paths.append(dst)
        if not (dst.is_file() and sha256_file(dst) == entry['sha256']):
            missing.append((entry['url'], entry['sha256'], dst))

    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(missing))) as ex:
            futs = [
                ex.submit(fetch_file, url, sha, dst, local_dirs=(root / 'dev/lab/fleet',), cache_dir=None)
                for url, sha, dst in missing
            ]
            for fut in futs:
                fut.result()
    return out_paths


def upload_to_view(src_path, name, upload_url=DEFAULT_UPLOAD_URL, verify_public=True):
    """Wrap one .txt.xz file in a deterministic ZIP and publish it to view.homelab.cam CAS."""
    raw = Path(src_path).read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_STORED) as zf:
        zi_idx = zipfile.ZipInfo('index.html', date_time=(1980, 1, 1, 0, 0, 0))
        zf.writestr(zi_idx, '<!doctype html><meta charset=utf-8><a href="%s">%s</a>\n' % (name, name))
        zi_dat = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        zf.writestr(zi_dat, raw)
    zdata = buf.getvalue()

    ctx = ssl._create_unverified_context() if upload_url.startswith('https://') and '.mesh' in upload_url else None

    def _fetch(req, **kw):
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60, **kw) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError):
                if attempt == 3:
                    raise
            time.sleep(1.5 * (2 ** attempt))

    req = urllib.request.Request(
        upload_url,
        data=zdata,
        headers={
            'X-Artifact-Upload': '1',
            'Content-Type': 'application/zip',
            'Content-Length': str(len(zdata)),
        },
        method='POST',
    )
    info = json.loads(_fetch(req, context=ctx).decode())
    pub_url = info['url'].rstrip('/') + '/' + name

    if verify_public:
        got = _fetch(urllib.request.Request(pub_url, headers={'User-Agent': 'str-lab/1.0'}))
        got_sha = hashlib.sha256(got).hexdigest()
        if got_sha != raw_sha:
            raise RuntimeError('public verify failed for %s: %s != %s' % (pub_url, got_sha, raw_sha))

    return {'url': pub_url, 'sha256': raw_sha, 'bytes': len(raw)}


def clean_slug(raw):
    """Normalize a raw host/CPU slug into canonical lowercase [a-z0-9_-]+."""
    s = raw.strip().lower()
    s = re.sub(r'[^a-z0-9_-]+', '-', s)
    s = re.sub(r'\b(intel|xeon|core|amd|epyc|ryzen)-(?:r|tm)(?=-|$)', r'\1', s)
    s = re.sub(r'-\d+-core(?=-|$)', '', s)
    s = re.sub(r'-\d+(?:-\d+)?ghz(?=-|$)', '', s)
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
    objective, _ = _imports()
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


def _hw_key_val(meta, k):
    v = meta.get(k)
    if k == 'eax1' and v:
        return int(v, 0) & ~0xf
    return v


def hw_signature(run):
    return (run.facts,) + tuple(_hw_key_val(run.meta, k) for k in HW_KEYS)


def format_status(runs, hosts, label, gap=None):
    by_m = collections.defaultdict(list)
    for r in runs:
        by_m[r.machine].append(r)

    code_sig = runs[0].meta.get('code_sig', '?')[:12] if runs else '?'
    wl_sig = runs[0].meta.get('workload_sig', '?')[:12] if runs else '?'
    lines = [
        'Fleet: %s (%d machines, %d files, %.1f KiB, code_sig=%s, wl=%s)' % (
            label, len(hosts), len(runs),
            sum(r.path.stat().st_size for r in runs) / 1024.0,
            code_sig, wl_sig,
        ),
        '',
        '%-30s %4s  %-9s %5s %6s  %-34s %4s  %8s  %8s' % (
            'Machine', 'Runs', 'Arch', 'L2', 'L3sh', 'Bits', 'Vbad', 'all!=our', 'max_lcb',
        ),
        '-' * 120,
    ]
    for m in sorted(hosts):
        h = hosts[m]
        mruns = by_m[m]
        arch = '%x/%x' % (h['family'], h['model'])
        bits = ','.join(b for b in SHOW_BITS if b in h['bits'])
        vbads = [r.validate_done for r in mruns]
        vbad = str(sum(v for v in vbads if v is not None)) if all(v is not None for v in vbads) else '?'
        if gap and m in gap['per_host']:
            ph = gap['per_host'][m]
            diff_s = '%3d/%-4d' % (len(ph['mode_diffs']), ph['mode_total'])
            lag_s = '%+7.2f%%' % ph['max_lcb']
        else:
            diff_s = '     n/a'
            lag_s = '     n/a'
        lines.append('%-30s %4d  %-9s %4dK %5dK  %-34s %4s  %8s  %8s' % (
            m[:30], h['nruns'], arch, h['l2_kb'], h['l3_share_kb'], bits[:34], vbad, diff_s, lag_s,
        ))
    if gap:
        lines.append('-' * 120)
        lines.append('Target (all == ours): diffs=%d/%d (glibc_picks=%d), fleet max_lcb vs glibc=%+.2f%% (slower=%d/%d)' % (
            gap['mode_diffs'], gap['mode_total'], gap['glibc_picks'], gap['max_lcb'], gap['lag_slower'], gap['lag_total'],
        ))
    return '\n'.join(lines) + '\n'


def cmd_fetch(args):
    if args.url and args.sha256:
        url, sha = args.url, args.sha256
    else:
        manifest = load_manifest(args.manifest)
        key = args.name or Path(args.out).name
        if key not in manifest:
            raise SystemExit('unknown fleet entry %r in %s' % (key, args.manifest))
        url, sha = manifest[key]['url'], manifest[key]['sha256']
    fetch_file(url, sha, args.out)
    return 0


def cmd_status(args):
    objective, rules = _imports()
    src = rules.Sources(ROOT)
    if args.fleet:
        fdir = Path(args.fleet).resolve()
        runs = objective.load_fleet(fdir)
        label = str(fdir)
        gap = rules.evaluate_fleet_gap(ROOT, fleet_dir=fdir)
    else:
        mpath = Path(args.manifest).resolve()
        paths = ensure_manifest_files(ROOT, manifest_path=mpath)
        runs = objective.load_fleet_files(paths, label=str(mpath))
        label = str(mpath)
        gap = rules.evaluate_fleet_gap(ROOT, fleet_files=paths)
    sys.stdout.write(format_status(runs, gap['hosts'], label, gap=gap))
    return 0


def import_paths(input_paths, fleet_dir=None, forced_slug=None, apply=False,
                 manifest_path=None, upload_url=DEFAULT_UPLOAD_URL, cache_dir=None,
                 verify_public=True, append=False, tag_prefix=''):
    objective, rules = _imports()
    dir_mode = fleet_dir is not None
    fdir = Path(fleet_dir).resolve() if dir_mode else None
    mpath = Path(manifest_path).resolve() if manifest_path else MANIFEST
    cdir = Path(cache_dir).resolve() if cache_dir else FLEET_CACHE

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

    # Load existing fleet files early so --append can check hardware consistency and tags.
    old_state = None
    existing_files = []
    old_manifest = {}
    if dir_mode:
        if fdir.exists() and any(fdir.iterdir()):
            existing_files = [p for p in sorted(fdir.iterdir()) if p.is_file()]
            old_state = rules.decide(ROOT, fleet_dir=fdir)
    else:
        if mpath.exists():
            old_manifest = load_manifest(mpath)
            if old_manifest:
                existing_files = ensure_manifest_files(ROOT, manifest_path=mpath, cache_dir=cdir)
                old_state = rules.decide(ROOT, fleet_files=existing_files)

    existing_by_slug = collections.defaultdict(list)
    for ef in existing_files:
        em = objective.machine_of(strip_run_ext(ef.name))
        existing_by_slug[em].append(ef)

    planned = {}  # slug -> [(src_path, dst_name)]
    kept_existing = collections.defaultdict(list)
    skipped_dups = collections.defaultdict(int)
    for slug, items in sorted(grouped.items()):
        ref_run = items[0][2]
        ref_name = items[0][0].name
        if append and existing_by_slug.get(slug):
            ef0 = existing_by_slug[slug][0]
            ref_run = objective.Run(ef0)
            ref_name = ef0.name
            kept_existing[slug] = list(existing_by_slug[slug])

        sig0 = hw_signature(ref_run)
        for f, _, run in items:
            sig = hw_signature(run)
            if sig != sig0:
                diffs = []
                if run.facts != ref_run.facts:
                    diffs.append('facts %#x vs %#x' % (ref_run.facts, run.facts))
                for k in HW_KEYS:
                    if _hw_key_val(run.meta, k) != _hw_key_val(ref_run.meta, k):
                        diffs.append('%s %s vs %s' % (k, ref_run.meta.get(k), run.meta.get(k)))
                raise SystemExit(
                    'hardware mismatch within slug %s (%s vs %s): %s\n'
                    'Use --slug to separate distinct hardware configurations.'
                    % (slug, ref_name, f.name, ', '.join(diffs))
                )

        existing_shas = set()
        used_names = set()
        if append and existing_by_slug.get(slug):
            for ef in existing_by_slug[slug]:
                used_names.add(ef.name)
                existing_shas.add(sha256_file(ef))

        total_runs = len(kept_existing[slug]) + len(items)
        if total_runs == 1:
            planned[slug] = [(items[0][0], '%s.txt.xz' % slug)]
        else:
            out_items = []
            for idx, (f, tag, _) in enumerate(items):
                if append and f.name.endswith('.xz') and sha256_file(f) in existing_shas:
                    skipped_dups[slug] += 1
                    continue
                base_tag = tag or ('r%d' % idx)
                t = ('%s-%s' % (tag_prefix, base_tag)) if tag_prefix else base_tag
                dst_name = '%s.%s.txt.xz' % (slug, t)
                suffix = 1
                while dst_name in used_names:
                    dst_name = '%s.%s_%d.txt.xz' % (slug, t, suffix)
                    suffix += 1
                used_names.add(dst_name)
                out_items.append((f, dst_name))
            planned[slug] = out_items

    replaced = collections.defaultdict(list)
    target_label = str(fdir if dir_mode else mpath)
    with tempfile.TemporaryDirectory(prefix='str-fleet-stage-') as tmp:
        stage = Path(tmp)
        for existing in existing_files:
            em = objective.machine_of(strip_run_ext(existing.name))
            if em in planned and not append:
                replaced[em].append(existing.name)
                continue
            shutil.copy2(existing, stage / existing.name)

        for slug, items in sorted(planned.items()):
            for src_path, dst_name in items:
                write_fleet_xz(src_path, stage / dst_name)

        new_src, new_hosts, new_wls, new_model, new_bundles, _ = rules.decide(ROOT, fleet_dir=stage)
        for _, h in sorted(new_hosts.items()):
            rules.predict_regimes(new_src, new_model, h)
        staged_runs = objective.load_fleet(stage)

        print('Planned import into %s:' % target_label)
        for slug, items in sorted(planned.items()):
            h = new_hosts[slug]
            if append and kept_existing[slug]:
                action = 'append +%d -> %d run(s)' % (len(items), len(kept_existing[slug]) + len(items))
            elif replaced[slug]:
                action = 'replace %d -> %d run(s)' % (len(replaced[slug]), len(items))
            else:
                action = 'add -> %d run(s)' % len(items)
            dup_note = (' (skipped %d identical)' % skipped_dups[slug]) if skipped_dups[slug] else ''
            names = ', '.join(dst for _, dst in items) or '(none)'
            print('  %-28s [%s%s] arch=%x/%x l2=%dK l3sh=%dK (%s)' % (
                slug, action, dup_note, h['family'], h['model'], h['l2_kb'], h['l3_share_kb'], names,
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
            print('Dry run OK. Re-run with --apply to %s %s.' % (
                'write into' if dir_mode else 'upload to view.homelab.cam and update',
                target_label,
            ))
            return 0

        if dir_mode:
            fdir.mkdir(parents=True, exist_ok=True)
            for slug, items in sorted(planned.items()):
                new_names = {dst for _, dst in items}
                for _, dst_name in items:
                    tmp_dst = fdir / ('.%s.tmp.%d' % (dst_name, os.getpid()))
                    shutil.copy2(stage / dst_name, tmp_dst)
                    os.replace(tmp_dst, fdir / dst_name)
                for old_name in replaced.get(slug, ()):
                    if old_name not in new_names:
                        old_path = fdir / old_name
                        if old_path.exists():
                            old_path.unlink()
            rules.decide(ROOT, fleet_dir=fdir)
        else:
            new_manifest = dict(old_manifest)
            for slug in planned:
                for old_name in replaced.get(slug, ()):
                    new_manifest.pop(old_name, None)

            to_upload = [(stage / dst_name, dst_name) for items in planned.values() for _, dst_name in items]
            print('')
            print('Uploading %d file(s) to %s...' % (len(to_upload), upload_url), flush=True)
            cdir.mkdir(parents=True, exist_ok=True)
            for local_path, dst_name in to_upload:
                entry = upload_to_view(local_path, dst_name, upload_url=upload_url, verify_public=verify_public)
                new_manifest[dst_name] = entry
                shutil.copy2(local_path, cdir / dst_name)
                print('  uploaded %-36s -> %s' % (dst_name, entry['url']), flush=True)

            save_manifest(new_manifest, mpath)
            live_paths = ensure_manifest_files(ROOT, manifest_path=mpath, cache_dir=cdir)
            rules.decide(ROOT, fleet_files=live_paths)

    print('')
    print('Applied and validated %s.' % target_label)
    return 0


def cmd_import(args):
    return import_paths(
        args.paths,
        fleet_dir=args.fleet or None,
        forced_slug=args.slug or None,
        apply=args.apply,
        manifest_path=args.manifest,
        upload_url=args.upload_url,
        append=args.append,
        tag_prefix=args.tag_prefix,
    )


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
        prefix = args.tag_prefix or (rid if args.append else '')
        return import_paths(
            [tmp],
            fleet_dir=args.fleet or None,
            forced_slug=args.slug or None,
            apply=args.apply,
            manifest_path=args.manifest,
            upload_url=args.upload_url,
            append=args.append,
            tag_prefix=prefix,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    sp_fe = sub.add_parser('fetch', help='fetch one fleet file from view.homelab.cam and verify SHA-256')
    sp_fe.add_argument('--url', default='', help='direct URL to fetch')
    sp_fe.add_argument('--sha256', default='', help='expected SHA-256 hex digest')
    sp_fe.add_argument('--name', default='', help='manifest key (when --url/--sha256 omitted)')
    sp_fe.add_argument('--manifest', default=str(MANIFEST), help='fleet manifest JSON (default dev/lab/fleet.json)')
    sp_fe.add_argument('out', help='output file path')
    sp_fe.set_defaults(func=cmd_fetch)

    sp_st = sub.add_parser('status', help='validate and summarize fleet measurements')
    sp_st.add_argument('--manifest', default=str(MANIFEST), help='fleet manifest JSON (default dev/lab/fleet.json)')
    sp_st.add_argument('--fleet', default='', help='read from a local fleet directory instead of manifest')
    sp_st.set_defaults(func=cmd_status)

    sp_im = sub.add_parser('import', help='validate and import local bench output file(s) or directory')
    sp_im.add_argument('paths', nargs='+', help='bench output file(s) or directory containing them')
    sp_im.add_argument('--slug', default='', help='override machine slug (only for a single hardware type)')
    sp_im.add_argument('--manifest', default=str(MANIFEST), help='fleet manifest JSON (default dev/lab/fleet.json)')
    sp_im.add_argument('--fleet', default='', help='write into a local fleet directory instead of view.homelab.cam + manifest')
    sp_im.add_argument('--upload-url', default=DEFAULT_UPLOAD_URL, help='artifact CAS upload endpoint')
    sp_im.add_argument('--append', action='store_true', help='append new runs to existing machines instead of replacing')
    sp_im.add_argument('--tag-prefix', default='', help='optional prefix for run tags (useful with --append)')
    sp_im.add_argument('--apply', action='store_true', help='upload and update manifest (default dry-run)')
    sp_im.set_defaults(func=cmd_import)

    sp_gh = sub.add_parser('import-gha', help='download and import GitHub Actions fleet probe artifacts via gh')
    sp_gh.add_argument('run_id', nargs='?', default='latest', help='workflow run ID or "latest" (default)')
    sp_gh.add_argument('--workflow', default='fleet.yml', help='workflow filename (default fleet.yml)')
    sp_gh.add_argument('--slug', default='', help='override machine slug')
    sp_gh.add_argument('--manifest', default=str(MANIFEST), help='fleet manifest JSON (default dev/lab/fleet.json)')
    sp_gh.add_argument('--fleet', default='', help='write into a local fleet directory instead of view.homelab.cam + manifest')
    sp_gh.add_argument('--upload-url', default=DEFAULT_UPLOAD_URL, help='artifact CAS upload endpoint')
    sp_gh.add_argument('--append', action='store_true', help='append new runs to existing machines instead of replacing')
    sp_gh.add_argument('--tag-prefix', default='', help='optional prefix for run tags (default run ID when --append)')
    sp_gh.add_argument('--apply', action='store_true', help='upload and update manifest (default dry-run)')
    sp_gh.set_defaults(func=cmd_import_gha)

    args = ap.parse_args()
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
