#!/usr/bin/env python3
"""strbench's output, as it comes back: checked, read into the lab's form, summarized.

    dev/lab/strbench.py check FILE...                      whole? the E line: its lines, bytes and CRC-32
    dev/lab/strbench.py import FILE --tag T [--host NAME]  .lab/T/NAME/{out.csv.gz,meta.json}, as run.py leaves a run
    dev/lab/strbench.py report FILE...                     the host, the libraries on the workload, the tuned table, the large blocks
    dev/lab/strbench.py run --tag T [--hosts local,lab1,lab2,lab3]   the plan on the lab's hosts (run.py's), the clock held
                                                           there; each output in .lab/T/HOST/strbench.txt, imported beside

An output (kbench.c, "--auto") is lines of kinds, the kind first: STRBENCH (the
plan's version and the binary's sources' digests), P (a phase and its second),
F (a fact: key, value), C (a cpuid leaf: leaf, subleaf, eax, ebx, ecx, edx),
K (a kernel: index, primitive, origin, name, needs, validation, why), the CSV
of kbench's traces (its header's extra last field the CPU the rows below come
from: main, or second on a hybrid), TS and T (the tuned table's evidence and
its spec, then its rows on the mixed trace; from plan 2 every candidate on the
mixed trace after it, a batch a phase), MK and M (the matrix: a primitive's
kernels, then per cell their minimum ns a call in that order), SK and SW (the
large copies and fills: the kernels, then per size their minimum ns a call),
from plan 4 R and RT (the reach: for a primitive, a scenario and an alignment
of the by-size phases the sizes run, slot *, and the sizes at which a call of
the table that ran got to each slot; for a trace its records and the calls
each slot took in a pass; from plan 5 a class of a copy or a fill is a slot
there, copy.12) and the thresholds' grid on the mixed trace after the
candidates (plan 5: the classes' grid), E (the end: the lines and bytes
before it and their CRC-32).

The outputs that come back are kept as they are in dev/lab/fleet/ (dev/lab/fleet.py add; .txt.xz,
which Run reads too), and fleet.py decides from them.

import writes what run.py would have (out.csv.gz with the matrix's and the
sweeps' cells as rows of their own, meta.json with the facts and the cpuid
leaves beside kbench's), so report.py, tune.py and libs.py read it as a run
(libs.py's glibc is the island's, the same variants and thresholds). The
second CPU's rows go to NAME-second.
"""
import argparse
import collections
import csv
import gzip
import io
import json
import lzma
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HEADER = 'prim,scenario,regime,n,align,kernel,min_ns,med_ns,iters,ghz,pmu'
MIX = {'memcpy': 25, 'memmove': 5, 'memset': 10, 'memcmp': 10, 'strlen': 20, 'strcpy': 8, 'strcat': 2, 'strcmp': 12, 'strspn': 3, 'strcspn': 5,
       'memchr': 5, 'strnlen': 1}


# the phases of the grid on the mixed trace: plan 4's thresholds, plan 5's classes
GRID = ('the thresholds on the mixed trace', "the classes' grid on the mixed trace")


class Run:
    """One output, parsed."""

    def __init__(self, path):
        self.path = Path(path)
        data = self.path.read_bytes()
        if self.path.suffix == '.xz':  # as dev/lab/fleet/ keeps them
            data = lzma.decompress(data)
        self.text = data.decode('utf-8', 'replace')
        self.facts, self.cpuid, self.kernels, self.phases = {}, [], [], []
        self.rows = {'main': [], 'second': []}  # the CSV rows, by CPU
        self.tuned = {}                          # cpu -> (spec, [TS rows], [rows of its mixed trace])
        self.mixed = {'main': [], 'second': []}  # the candidates on the mixed trace: the batches, {table: (min, med)} each (plan 2)
        self.mixed_settings = {'main': [], 'second': []}  # the thresholds' grid there, the same (plan 4)
        self.reach = {}        # (primitive, scenario, alignment, size) -> the slots a call got to (plan 4); a point not there was not counted
        self.trace_reach = {}  # trace -> {slot: the calls it took in a pass}
        self.matrix, self.sweeps, self.version, self.build, self.end = [], [], None, None, None
        where, phase, kernels_of, sweep_of = 'main', '', {}, {}
        body = data
        for raw in data.splitlines(keepends=True):
            line = raw.decode('utf-8', 'replace').rstrip('\n')
            kind = line.split(',', 1)[0]
            if kind == 'E':
                self.end = [int(line.split(',')[1]), int(line.split(',')[2]), line.split(',')[3]]
                body = data[:data.rfind(raw)]
                break
            if kind == 'STRBENCH':
                _, self.version, self.build = line.split(',', 2)
            elif kind == 'P':
                _, t, phase = line.split(',', 2)
                self.phases.append((int(t), phase))
                if phase.startswith('the candidates on the mixed trace'):
                    self.mixed[where].append({})
                elif phase.startswith(GRID):
                    self.mixed_settings[where].append({})
            elif kind == 'F':
                _, key, value = line.split(',', 2)
                self.facts[key] = value
            elif kind == 'C':
                self.cpuid.append(line.split(',')[1:])
            elif kind == 'K':
                f = line.split(',', 7)
                self.kernels.append({'name': f[4], 'origin': f[3], 'prim': f[2], 'needs': int(f[5], 16), 'status': int(f[6]), 'why': f[7] if len(f) > 7 else ''})
            elif line.startswith(HEADER):
                where = line.split(',')[11] if line.count(',') > 10 else 'main'
            elif kind == 'T':
                self.tuned.setdefault(where, ['', [], []])[0] = line.split(',', 2)[2]
            elif kind == 'TS':
                self.tuned.setdefault(where, ['', [], []])[1].append(line.split(',')[1:])
            elif kind == 'MK':
                f = line.split(',')
                kernels_of[f[1]] = f[3:]
            elif kind == 'M':
                f = line.split(',')
                for k, v in zip(kernels_of.get(f[1], []), f[6:]):
                    self.matrix.append((f[1], f[2], f[3], int(f[4]), f[5], k, float(v)))
            elif kind == 'R':
                _, prim, scen, align, slot, ns = line.split(',', 5)
                for n in ns.split():
                    at = self.reach.setdefault((prim, scen, align, int(n)), set())
                    if slot != '*':
                        at.add(slot)
            elif kind == 'RT':
                _, trace, _, calls = line.split(',', 3)
                self.trace_reach[trace] = {x.split('=')[0]: int(x.split('=')[1]) for x in calls.split(';') if x}
            elif kind == 'SK':
                f = line.split(',')
                sweep_of[(f[1], f[2])] = f[4:]
            elif kind == 'SW':
                f = line.split(',')
                for k, v in zip(sweep_of.get((f[1], f[2]), []), f[4:]):
                    self.sweeps.append((f[1], f[2], int(f[3]), k, float(v)))
            elif line.count(',') >= 10 and not kind.isupper():
                f = next(csv.reader([line]))
                row = dict(zip(HEADER.split(','), f))
                if phase.startswith('the tuned table'):
                    self.tuned.setdefault(where, ['', [], []])[2].append(row)
                elif phase.startswith('the candidates on the mixed trace'):
                    self.mixed[where][-1][row['kernel']] = (float(row['min_ns']), float(row['med_ns']))
                elif phase.startswith(GRID):
                    self.mixed_settings[where][-1][row['kernel']] = (float(row['min_ns']), float(row['med_ns']))
                else:
                    self.rows[where].append(row)
        self.body = body

    def check(self):
        """None when the E line matches what precedes it, else what is wrong."""
        if self.end is None:
            return 'no E line: cut short (%d lines)' % self.text.count('\n')
        lines, size, crc = self.end
        got = (self.body.count(b'\n'), len(self.body), '%08x' % zlib.crc32(self.body))
        if got != (lines, size, crc):
            return 'E says %d lines, %d bytes, crc %s; there are %d, %d, %s' % (lines, size, crc, *got)
        return None

    def name(self):
        brand = self.facts.get('brand', 'host').strip()
        words = re.sub(r'\(R\)|\(TM\)|CPU|Processor|with.*|w/.*|@.*', ' ', brand).split()
        words = [w for w in words if w.lower() not in ('intel', 'amd', 'core', 'ryzen', 'xeon', 'epyc', '-core')] or words
        return re.sub(r'[^a-z0-9]+', '-', '-'.join(words[:3]).lower()).strip('-') or 'host'

    def cpu_id(self):
        """vendor, family, model, stepping from leaf 0 and 1"""
        leaves = {(c[0], c[1]): c[2:] for c in self.cpuid}
        l0, l1 = leaves.get(('0', '0')), leaves.get(('1', '0'))
        if not l0 or not l1:
            return '?', 0, 0, 0
        vendor = b''.join(int(x, 16).to_bytes(4, 'little') for x in (l0[1], l0[3], l0[2])).decode('ascii', 'replace')
        eax = int(l1[0], 16)
        family = (eax >> 8) & 15
        model = (eax >> 4) & 15
        if family in (6, 15):
            model |= ((eax >> 16) & 15) << 4
        if family == 15:
            family += (eax >> 20) & 255
        return vendor, family, model, eax & 15

    def hypervisor(self):
        leaves = {(c[0], c[1]): c[2:] for c in self.cpuid}
        h = leaves.get(('40000000', '0'))
        if not h:
            return None
        return b''.join(int(x, 16).to_bytes(4, 'little') for x in h[1:4]).decode('ascii', 'replace').strip('\0 ')


def cmd_check(args):
    bad = 0
    for path in args.files:
        r = Run(path)
        problem = r.check()
        print('%s: %s' % (path, problem or 'whole, %d lines, %d bytes, plan %s' % (r.end[0], r.end[1], r.version)))
        bad += problem is not None
    return 1 if bad else 0


def cmd_import(args):
    r = Run(args.file)
    problem = r.check()
    if problem:
        print('%s: %s (importing what there is)' % (args.file, problem), file=sys.stderr)
    host = args.host or r.name()
    for where, suffix in (('main', ''), ('second', '-second')):
        if not r.rows[where]:
            continue
        out = ROOT / '.lab' / args.tag / (host + suffix)
        out.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator='\n')
        w.writerow(HEADER.split(','))
        for row in r.rows[where]:
            w.writerow([row[k] for k in HEADER.split(',')])
        for row in r.tuned.get(where, ['', [], []])[2]:
            w.writerow([row[k] if k != 'scenario' else row[k] + '/tuned' for k in HEADER.split(',')])
        if where == 'main':
            for prim, scen, regime, n, align, k, v in r.matrix:
                w.writerow([prim, scen, regime, n, align, k, v, v, 0, 0, ''])
            for prim, mode, n, k, v in r.sweeps:
                w.writerow([prim, 'sweep:' + mode, 'sweep', n, '-', k, v, v, 0, 0, ''])
        with gzip.open(out / 'out.csv.gz', 'wt') as f:
            f.write(buf.getvalue())
        f = r.facts
        clock = [float(f.get('clock_ghz.start' if where == 'main' else 'clock_ghz.second.start', 0)),
                 float(f.get('clock_ghz.end' if where == 'main' else 'clock_ghz.second.end', 0))]
        meta = {'brand': f.get('brand', ''), 'features': int(f.get('features', '0'), 16), 'clock_ghz': clock, 'ours_config': f.get('ours.config', ''),
                'base_rev': '', 'stand': 0, 'glibc': {k[6:]: v for k, v in f.items() if k.startswith('glibc.') and k != 'glibc.facts'},
                'kernels': r.kernels, 'strbench': {'version': r.version, 'build': r.build, 'facts': f, 'cpuid': r.cpuid, 'check': problem or 'whole',
                                                   'cpu': where, 'file': str(Path(args.file).resolve())}}
        (out / 'meta.json').write_text(json.dumps(meta, indent=1) + '\n')
        (out / 'run.json').write_text(json.dumps({'tag': args.tag, 'host': host + suffix, 'note': meta['brand'].strip(), 'source': 'strbench'}, indent=2) + '\n')
        print('%s -> %s' % (args.file, out))
    return 0


def net(rows, trace):
    """{table: ns a call net of the empty stand} on a trace's whole-table rows"""
    t = {r['kernel']: float(r['min_ns']) for r in rows if r['prim'] == 'lib' and r['scenario'] == 'trace:' + trace}
    stand = t.get('noop', 0)
    return {k: max(v - stand, 0.01) for k, v in t.items() if k != 'noop'}


def cmd_report(args):
    for path in args.files:
        r = Run(path)
        f = r.facts
        vendor, family, model, stepping = r.cpu_id()
        print('== %s: %s' % (path, f.get('brand', '?').strip()))
        print('   %s family %#x model %#x stepping %d%s; %s' % (vendor, family, model, stepping,
                                                             '; under %s' % r.hypervisor() if r.hypervisor() else '', f.get('uname', '?')))
        print('   check: %s; plan %s, %s' % (r.check() or 'whole', r.version, r.build))
        print('   measured on cpu %s (core type %s)%s; clock %s..%s GHz; counters: %s' % (
            f.get('cpu'), f.get('core_type'), ', and cpu %s (%s)' % (f['cpu.second'], f.get('core_type.second')) if 'cpu.second' in f else '',
            f.get('clock_ghz.start'), f.get('clock_ghz.end'), f.get('pmu')))
        print('   ours: %s; glibc: %s' % (f.get('ours.config'), ', '.join('%s %s' % (k[6:], v) for k, v in f.items() if k.startswith('glibc.') and k != 'glibc.facts')))
        print('   glibc facts: %s' % f.get('glibc.facts'))
        failed = [k for k in r.kernels if k['status'] == -1]
        print('   validation: %d kernels, %d valid, %d failed%s' % (len(r.kernels), sum(k['status'] == 1 for k in r.kernels), len(failed),
                                                                ''.join('\n      FAILED %s: %s' % (k['name'], k['why']) for k in failed)))
        for where in ('main', 'second'):
            rows = r.rows[where]
            if not rows:
                continue
            mixed = net(rows, 'mixed')
            g = mixed.get('glibc/dispatch')
            print('   -- %s cpu: the mixed trace, ns a call net of the stand, and to glibc' % where)
            for k, v in sorted(mixed.items(), key=lambda kv: kv[1]):
                print('      %-28s %7.3f  %s' % (k, v, '%.3f' % (v / g) if g else '-'))
            spec, ts, trows = r.tuned.get(where, ['', [], []])
            tuned = net(trows, 'mixed')
            g = tuned.get('glibc/dispatch')
            print('   -- the tuned table: %s; the mixed trace again, net, and to glibc' % (spec or 'none'))
            for k, v in sorted(tuned.items(), key=lambda kv: kv[1]):
                print('      %-28s %7.3f  %s' % (k, v, '%.3f' % (v / g) if g else '-'))
        rows = r.rows['main']
        cfg = f.get('ours.config', '')
        own = {(row['prim'], row['kernel']): float(row['med_ns']) for row in rows if row['prim'] != 'lib' and row['scenario'] == 'trace:' + row['prim']}
        alts = sorted({k.split('/')[1] for (_, k) in own if k.startswith('alt/')}, key=lambda a: int(a[1:]) if a[1:].isdigit() else 0)
        if alts:
            print("   -- the entries' places in their lines: each primitive's trace, the shipped build (dev/phases.json) and each place")
            print('      %-8s %-32s %8s' % ('', 'function', 'shipped') + ''.join('%8s' % a for a in alts) + '   best')
            for prim in MIX:
                shipped = own.get((prim, 'ours/' + cfg))
                if not shipped:
                    continue
                cells = [own.get((prim, 'alt/%s/%s' % (a, cfg))) for a in alts]
                best_a = min((c, a) for c, a in zip(cells, alts) if c) if any(cells) else (None, None)
                print('      %-8s %-32s %8.3f' % (prim, f.get('ours.slot.' + prim, '?'), shipped) +
                      ''.join('%8s' % ('%.3f' % (c / shipped) if c else '-') for c in cells) + '   %s' % (best_a[1] or '-'))
        best = collections.defaultdict(dict)
        for prim, mode, n, k, v in r.sweeps:
            best[(prim, mode, n)][k] = v
        if best:
            ours = 'ours/' + f.get('ours.config', '')
            print('   -- large blocks, GB/s: ours as dispatched, glibc as dispatched, the best kernel')
            for (prim, mode, n), ks in sorted(best.items()):
                k, v = min(ks.items(), key=lambda kv: kv[1])
                o, g = ks.get(ours), ks.get('glibc/' + f.get('glibc.' + prim, ''))
                print('      %-7s %-9s %9d  ours %6.1f  glibc %6.1f  best %6.1f %s' % (prim, mode, n, n / o if o else 0, n / g if g else 0, n / v, k))
        print()
    return 0


def cmd_run(args):
    """The plan on each host at once, as run.py runs kbench: on the host's one core (run.HOSTS, the
    same every run; the plan's own choice is the idlest core, for the hosts we only hear back from),
    the clock held by freq.py (here through sudo, there in an ssh session kept open for the run: they
    end a session's processes with it); then each output imported as a run of its own."""
    import shlex
    import shutil
    import subprocess
    import threading
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run as lab
    binary = Path(args.binary).resolve()
    failed = {}

    def one(name):
        h = lab.HOSTS[name]
        out = ROOT / '.lab' / args.tag / name
        out.mkdir(parents=True, exist_ok=True)
        try:
            plan = ['--auto', '--cpu', str(h['cpu'])]
            if not h['ssh']:
                state, freq = ROOT / '.lab/freq.state', [sys.executable, str(ROOT / 'dev/lab/freq.py')]
                sudo = ['sudo'] if shutil.which('sudo') else []
                if sudo:
                    log = subprocess.run([*sudo, *freq, 'fix', '--state', str(state)], capture_output=True, text=True)
                    (out / 'freq.log').write_text(log.stdout + log.stderr)
                else:
                    (out / 'freq.log').write_text('no sudo here: the clock free\n')
                try:
                    with open(out / 'strbench.txt', 'w') as o, open(out / 'err.log', 'w') as e:
                        lab.sh([str(binary), *plan], stdout=o, stderr=e)
                finally:
                    if sudo:
                        subprocess.run([*sudo, *freq, 'restore', '--state', str(state)], stdout=open(out / 'freq.log', 'a'), stderr=subprocess.STDOUT)
            else:
                host, remote = h['ssh'], '/root/lab/' + args.tag
                lab.sh(lab.ssh(host) + ['mkdir -p %s' % remote])
                for local, rname in ((binary, remote + '/strbench'), (ROOT / 'dev/lab/freq.py', '/root/lab/freq.py')):
                    with open(local, 'rb') as f:
                        lab.sh(lab.ssh(host) + ['cat > %s' % rname], stdin=f)
                back = 'python3 /root/lab/freq.py restore --state %s >> freq.log 2>&1' % lab.STATE
                inner = ('trap "%s; exit 129" HUP INT TERM; ' % back + 'python3 /root/lab/freq.py fix --state %s > freq.log 2>&1; ' % lab.STATE +
                         'nice -n -5 ./strbench %s > strbench.txt 2> err.log; rc=$?; %s; exit $rc' % (' '.join(plan), back))
                print('%s: running' % name, flush=True)
                rc = subprocess.run(lab.ssh(host) + ['cd %s && chmod +x strbench && sh -c %s' % (remote, shlex.quote(inner))]).returncode
                for rname in ('strbench.txt', 'err.log', 'freq.log'):
                    with open(out / rname, 'wb') as f:
                        lab.sh(lab.ssh(host) + ['cat %s/%s' % (remote, rname)], stdout=f)
                if rc:
                    raise RuntimeError('strbench exited with %s, see %s' % (rc, out / 'err.log'))
            cmd_import(argparse.Namespace(file=str(out / 'strbench.txt'), tag=args.tag, host=name))
            print('%s: done -> %s' % (name, out), flush=True)
        except Exception as e:  # noqa: BLE001
            failed[name] = repr(e)
            print('%s: FAILED %r' % (name, e), flush=True)

    threads = [threading.Thread(target=one, args=(n,)) for n in args.hosts.split(',')]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print('failed: %s' % (failed or 'none'))
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)
    c = sub.add_parser('check')
    c.add_argument('files', nargs='+')
    i = sub.add_parser('import')
    i.add_argument('file')
    i.add_argument('--tag', required=True)
    i.add_argument('--host')
    rp = sub.add_parser('report')
    rp.add_argument('files', nargs='+')
    rn = sub.add_parser('run')
    rn.add_argument('--tag', required=True)
    rn.add_argument('--hosts', default='local,lab1,lab2,lab3')
    rn.add_argument('--binary', default=str(ROOT / '.build/strbench/strbench'))
    args = ap.parse_args()
    return {'check': cmd_check, 'import': cmd_import, 'report': cmd_report, 'run': cmd_run}[args.what](args)


if __name__ == '__main__':
    sys.exit(main())
