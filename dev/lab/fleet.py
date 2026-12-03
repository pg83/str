#!/usr/bin/env python3
import argparse
import collections
import json
import lzma
import re
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FLEET = HERE / 'fleet'
sys.path.insert(0, str(HERE))
from strbench import Run

BUILDS = json.loads((FLEET / 'builds.json').read_text()) if (FLEET / 'builds.json').exists() else {}

INTEL = {
    'core2': (0x0f, 0x16, 0x17, 0x1d), 'nehalem': (0x1a, 0x1e, 0x1f, 0x2e), 'westmere': (0x25, 0x2c, 0x2f),
    'sandybridge': (0x2a, 0x2d), 'ivybridge': (0x3a, 0x3e), 'haswell': (0x3c, 0x3f, 0x45, 0x46), 'broadwell': (0x3d, 0x47, 0x4f, 0x56),
    'skylake': (0x4e, 0x5e, 0x8e, 0x9e, 0xa5, 0xa6), 'skylake-sp': (0x55,), 'icelake': (0x6a, 0x6c, 0x7d, 0x7e), 'tigerlake': (0x8c, 0x8d),
    'rocketlake': (0xa7,), 'sapphirerapids': (0x8f, 0xcf), 'graniterapids': (0xad, 0xae), 'alderlake': (0x97, 0x9a),
    'raptorlake': (0xb7, 0xba, 0xbf), 'alderlake-n': (0xbe,), 'silvermont': (0x37, 0x4a, 0x4d, 0x5a), 'goldmont': (0x5c, 0x5f, 0x7a),
    'tremont': (0x86, 0x96, 0x9c)}


def uarch(vendor, family, model, brand):
    if brand.startswith('VirtualApple'):
        return 'rosetta'
    if vendor == 'GenuineIntel' and family == 6:
        for name, models in INTEL.items():
            if model in models:
                return name
    if vendor == 'AuthenticAMD':
        if family == 0x17:
            return 'zen1' if model < 0x30 else 'zen2'
        if family == 0x19:
            return 'zen4' if 0x10 <= model <= 0x1f or 0x60 <= model <= 0x7f or 0xa0 <= model <= 0xaf else 'zen3'
        if family == 0x1a:
            return 'zen5'
    return 'unknown:%s-%x-%x' % (vendor.lower(), family, model)


class Unit:

    def __init__(self, name, run, cpu):
        f = run.facts
        self.name, self.run, self.cpu, self.facts = name + ('-second' if cpu == 'second' else ''), run, cpu, f
        self.vendor, self.family, self.model, self.stepping = run.cpu_id()
        self.brand = f.get('brand', '').strip()
        self.core_type = f.get('core_type.second' if cpu == 'second' else 'core_type', '0x0')
        self.uarch = uarch(self.vendor, self.family, self.model, self.brand)
        self.vm = run.hypervisor()
        self.config = f.get('ours.config', '')
        self.table = {k[10:]: v.split('.')[-1] for k, v in f.items() if k.startswith('ours.slot.')}
        for family in ('copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr'):
            for fn, span in (part.split(':') for part in f.get('ours.' + family, '').split(';') if ':' in part):
                for k in range(int(span.split('-')[0]), int(span.split('-')[-1]) + 1):
                    self.table['%s.%d' % (family, k)] = fn
        self.params = dict(kv.split('=') for kv in f.get('ours.params', '').split(';') if '=' in kv)
        self.build = run.build or ''
        self.commit = BUILDS.get(self.build, {}).get('commit', '?')
        self.traces = {}
        for r in run.rows[cpu]:
            if r['regime'] == 'trace' and r['prim'] != 'lib':
                self.traces[(r['prim'], r['scenario'][6:], r['kernel'])] = (float(r['min_ns']), float(r['med_ns']))
        self.trace_paired = getattr(run, 'trace_paired', {}).get(cpu, {})
        self.trace_reach = getattr(run, 'trace_reach', {})
        self.base, self.pre = 'ours/%s.t' % self.config, 'ours/%s.t+' % self.config
        if not any(k == self.base for (_, _, k) in self.traces):
            self.base = 'ours/' + self.config
        self.mix = {}
        for batch in run.mixed.get(cpu, []):
            stand, ref = batch.get('noop', (0.0, 0.0)), batch.get('ours/%s.t' % self.config)
            if ref:
                for k, v in batch.items():
                    if k.startswith(self.pre):
                        self.mix[k] = tuple((v[i] - stand[i]) / (ref[i] - stand[i]) for i in (0, 1))
        self.grid = collections.defaultdict(dict)
        for fam, cls, k, ns in (getattr(run, 'grid', []) if cpu == 'main' else []):
            self.grid[(fam, cls)][k] = ns

    def describe(self):
        vm = ', under %s' % self.vm if self.vm else ''
        core = {'0x20': ', an E core', '0x40': ', a P core'}.get(self.core_type, '')
        return '%s (%s %#x/%#x%s%s)' % (self.brand, self.vendor, self.family, self.model, core, vm)


def load(only=None):
    age = {build: i for i, build in enumerate(BUILDS)}
    runs = []
    for path in sorted(FLEET.glob('*.txt.xz')):
        name = path.name.split('.')[0]
        if only and name not in {o.split('~')[0] for o in only}:
            continue
        run = Run(path)
        runs.append((age.get(run.build or '', len(age)), path.name, name, run))
    newest = collections.defaultdict(int)
    for _, _, name, run in runs:
        newest[name] = max(newest[name], int(run.version or 0))
    runs = [r for r in runs if int(r[3].version or 0) == newest[r[2]]]
    units, seen = [], collections.Counter()
    for _, _, name, run in sorted(runs, key=lambda r: r[:2]):
        seen[name] += 1
        unique = name if seen[name] == 1 else '%s~%d' % (name, seen[name])
        units += [Unit(unique, run, cpu) for cpu in ('main', 'second') if run.rows[cpu]]
    return sorted(units, key=lambda u: u.name)


SSE42, AMD, JCC = 1, 32, 64


def signatures(name):
    text = (ROOT / 'dispatch.c').read_text()
    out = set()
    for s in re.findall(r'0x[0-9a-f]+', re.search(r'\b%s\[\] = \{(.*?)\};' % name, text, re.S).group(1)):
        v = int(s, 16)
        family = (v >> 8) & 15
        out.add((family + ((v >> 20) & 255) if family == 15 else family, ((v >> 4) & 15) | ((v >> 12) & 0xf0), v & 15))
    return out


JCC_ERRATUM = signatures('jcc_erratum')


def facts_of(u):
    host = int(u.facts.get('ours.host', '0'), 16) & ~JCC
    host |= AMD if u.vendor == 'AuthenticAMD' else 0
    host |= JCC if u.vendor == 'GenuineIntel' and (u.family, u.model, u.stepping) in JCC_ERRATUM else 0
    return host & ~SSE42 if u.brand.startswith('VirtualApple') else host


SETTINGS = {'scan_tables': ('strspn_avx2', 'strcspn_avx2', 'strcspn_avx2_flags'), 'fill_probe': ('fill_probe_avx2',), 'copy_probe': ('copy_no_probe_avx2',)}
PLACED = {'fill_probe': 'fill', 'copy_probe': 'copy_no'}
NEVER = 2 ** 64 - 1


def cmd_add(args):
    FLEET.mkdir(exist_ok=True)
    have = {p.name.split('.')[1]: p for p in FLEET.glob('*.txt.xz')}
    bad = 0
    for path in args.files:
        run = Run(path)
        problem = run.check()
        data = Path(path).read_bytes()
        data = lzma.decompress(data) if str(path).endswith('.xz') else data
        crc = run.end[2] if run.end and not problem else '%08x' % zlib.crc32(data)
        if crc in have:
            print('%s: already here, %s' % (path, have[crc].name))
            continue
        if not run.facts.get('brand') or not run.rows['main']:
            print('%s: not an output of strbench (no brand, no rows): left out' % path, file=sys.stderr)
            bad += 1
            continue
        if 'ours.as' in run.facts:
            print('%s: a trial of the plan as another kind of machine (--as %s), no evidence: left out' % (path, run.facts['ours.as']), file=sys.stderr)
            bad += 1
            continue
        name = re.sub(r'[^a-z0-9-]+', '-', (args.name or run.name()).lower()).strip('-')
        out = FLEET / ('%s.%s.txt.xz' % (name, crc))
        out.write_bytes(lzma.compress(data, preset=9))
        have[crc] = out
        print('%s -> %s (%s)' % (path, out.relative_to(ROOT), problem or 'whole'))
    return 1 if bad else 0


def cmd_list(args):
    print('%-34s %-15s %-34s %-8s  %s' % ('run', 'class', 'ran', 'commit', 'machine'))
    for u in load():
        print('%-34s %-15s %-34s %-8s  %s' % (u.name, u.uarch, u.config, u.commit, u.describe()))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)
    a = sub.add_parser('add')
    a.add_argument('files', nargs='+')
    a.add_argument('--name')
    sub.add_parser('list')
    args = ap.parse_args()
    return {'add': cmd_add, 'list': cmd_list}[args.what](args)


if __name__ == '__main__':
    sys.exit(main())
