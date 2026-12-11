#!/usr/bin/env python3
"""The lab: build the bench, run it, and read the table out of what it printed.

    dev/lab/lab.py build                      # .build/lab/bench and its workload
    dev/lab/lab.py run --tag t1               # the whole plan, .lab/t1/out.txt
    dev/lab/lab.py run --tag t1 --only validate,trace --slots memcpy,strlen
    dev/lab/lab.py run --tag s1 --only trace --selftest --slots memcpy,chr.5
    dev/lab/lab.py report .lab/t1/out.txt     # the host, the validation, the acceptance
    dev/lab/lab.py solve .lab/t1/out.txt      # the slots the run decided, against configs.inc

It is the workstation's bench ("local") and nothing else yet: one host, no ssh,
no fleet, and the clock left as it is. dev/lab/README.md states the method.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / '.build/lab'
RUNS = ROOT / '.lab'

# Debian's libc.a was what the bench that was removed measured against; here it
# is Arch's package of glibc 2.43, which the store this machine builds from
# already holds. Pinned by content: a measurement against another glibc is
# another measurement.
GLIBC_SHA256 = '2c20828b3a571b272697671c90b1e3a8c426d6a7e7fb99a242099373f2710fe1'
GLIBC_NAME = 'glibc-2.43+r22+g8362e8ce10b2-2-x86_64.pkg.tar.zst'
GLIBC_WANTS = ['usr/include', 'usr/lib/libc.a', 'usr/lib/libm-2.43.a', 'usr/lib/libmvec.a', 'usr/lib/crt1.o', 'usr/lib/crti.o',
                'usr/lib/crtn.o']

# Default CPU on local; workers default to 'auto' (every physical core of the
# same cache/core type plus its SMT sibling).
LOCAL_CPU = 2
LOCAL_WORKERS = 'auto'



def shell(cmd, **kw):
    return subprocess.run([str(x) for x in cmd], check=True, **kw)


def clang():
    """The name as it is in PATH: clang is a link to llvm's multicall binary, and
    that binary takes the name it was called by for the tool to be."""
    path = shutil.which('clang') or shutil.which('cc')

    if not path:
        raise SystemExit('no clang in PATH: the bench needs a C compiler, the library does not')
    return Path(path)


def clang_tool(name):
    return shutil.which(name) or str(Path(os.path.realpath(clang())).parent / name)


def clang_includes():
    share = Path(os.path.realpath(clang())).parent.parent / 'share/include'

    if not (share / 'immintrin.h').exists():
        raise SystemExit("%s has no immintrin.h: cannot find clang's own headers" % share)
    return share


def glibc_package():
    named = os.environ.get('STR_GLIBC_PKG')
    found = [Path(named)] if named else sorted(Path('/ix/store').glob('*/' + GLIBC_NAME))

    for path in found:
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == GLIBC_SHA256:
            return path
    raise SystemExit('cannot find %s with sha256 %s; point STR_GLIBC_PKG at it' % (GLIBC_NAME, GLIBC_SHA256))


def unpack_glibc():
    out = BUILD / 'glibc'

    if (out / 'usr/lib/libc.a').exists():
        return out
    package = glibc_package()
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(package) as tar:
        members = [m for m in tar.getmembers() if any(m.name == w or m.name.startswith(w + '/') for w in GLIBC_WANTS)]
        tar.extractall(out, members=members, filter='data')
    print('glibc: %s -> %s' % (package.name, out))
    return out


def linux_headers():
    """glibc's own headers include the kernel's for errno and the like. Which set
    of them is used changes no measurement, unlike which glibc is, so this one
    is taken from the store as it is found and the path goes into run.json."""
    named = os.environ.get('STR_LINUX_HEADERS')
    found = [Path(named)] if named else sorted(Path('/ix/store').glob('*-lib-linux-headers/include'))

    for path in found:
        if (path / 'linux/errno.h').exists() and (path / 'asm/errno.h').exists():
            return path
    raise SystemExit("cannot find the kernel's user headers; point STR_LINUX_HEADERS at an include directory")


def text_symbols(obj):
    """Every function of the object by its offset in the one .text the library
    is. The kernels are local symbols: nothing outside names them, so the bench
    cannot link against them, and this is how it has their names."""
    out = subprocess.run([clang_tool('llvm-readelf'), '--symbols', str(obj)], capture_output=True, text=True, check=True).stdout
    symbols = {}
    for line in out.splitlines():
        parts = line.split()

        if len(parts) >= 8 and parts[3] == 'FUNC' and parts[6] == '1':
            symbols.setdefault(int(parts[1], 16), []).append(parts[7])
    return {at: sorted(names)[0] for at, names in symbols.items()}


def write_names(path, obj):
    """names.inc: the name of every function of the library by its place in
    .text, and the place of str_memcpy to anchor them to the address the
    linker gave it. With them the bench prints what it measured and tells a
    _jcc twin from the kernel it is a twin of."""
    symbols = text_symbols(obj)
    anchor = next((at for at, name in symbols.items() if name == 'str_memcpy'), None)

    if anchor is None:
        raise SystemExit('%s has no str_memcpy to anchor the names to' % obj)
    lines = ['/* generated by dev/lab/lab.py from the symbols of libstr.o; do not edit */', '',
             'static const unsigned long names_anchor = %#x;' % anchor, '', 'static const struct named names[] = {']
    lines += ['    {"%s", %#x},' % (name, at) for at, name in sorted(symbols.items(), key=lambda kv: kv[1])]
    lines += ['};', '']
    path.write_text('\n'.join(lines))
    return len(symbols)


def build(args):
    global BUILD
    BUILD = Path(args.out).resolve() if args.out else BUILD
    BUILD.mkdir(parents=True, exist_ok=True)
    glibc = unpack_glibc()
    archive = BUILD / 'libstr.a'
    print('library: %s' % archive)
    shell([sys.executable, ROOT / 'dev/strcc.py', ROOT, '-D', 'STR_TEST', '-o', archive, '--out', BUILD / 'post'], stdout=subprocess.DEVNULL)
    count = write_names(BUILD / 'names.inc', BUILD / 'post/libstr.o')
    print('names: %d functions of the library' % count)
    workload = BUILD / 'workload.bin'

    if args.workload or not workload.exists():
        shell([sys.executable, HERE / 'workload.py', workload])
    binary = BUILD / 'bench'
    cmd = [clang(), '-O2', '-std=gnu11', '-march=x86-64', '-fno-builtin', '-fno-stack-protector', '-fno-strict-aliasing', '-Wall', '-Wextra',
           '-Wno-unused-parameter', '-Wno-cast-function-type', '-nostdinc', '-isystem', clang_includes(), '-isystem', glibc / 'usr/include', '-isystem', linux_headers(),
           '-I', ROOT, '-I', BUILD, '-D', 'STR_TEST', '-static', '-nostdlib', '-fuse-ld=lld',
           glibc / 'usr/lib/crt1.o', glibc / 'usr/lib/crti.o', HERE / 'bench.c', HERE / 'stubs.c', archive,
           glibc / 'usr/lib/libc.a', glibc / 'usr/lib/libm-2.43.a', glibc / 'usr/lib/crtn.o', '-o', binary]
    shell(cmd)
    print('bench: %s' % binary)
    return 0


def run(args):
    binary = BUILD / 'bench'

    if not binary.exists():
        raise SystemExit('%s is not built: run "dev/lab/lab.py build" first' % binary)
    out = RUNS / args.tag
    out.mkdir(parents=True, exist_ok=True)
    phases = ['--' + x for x in args.only.split(',')] if args.only else []
    cmd = [binary, '--workload', BUILD / 'workload.bin', '--cpu', str(args.cpu), '--workers', args.workers,
           '--smt', '1' if args.smt else '0', '--parallel', '1' if args.parallel else '0', *phases]

    if args.slots:
        cmd += ['--slots', args.slots]

    if args.selftest:
        cmd += ['--selftest']

    if args.verbose:
        cmd += ['--verbose']
    started = time.time()
    (out / 'run.json').write_text(json.dumps({
        'commit': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
        'dirty': bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--short'], capture_output=True, text=True).stdout.strip()),
        'bench': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'workload': hashlib.sha256((BUILD / 'workload.bin').read_bytes()).hexdigest(),
        'glibc': str(glibc_package()),
        'linux_headers': str(linux_headers()),
        'command': [str(x) for x in cmd],
        'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }, indent=2) + '\n')
    print(' '.join(str(x) for x in cmd))
    with open(out / 'out.txt', 'w') as sink, open(out / 'err.txt', 'w') as errors:
        code = subprocess.run([str(x) for x in cmd], stdout=sink, stderr=errors).returncode
    print('%s: %d lines in %.0f s, exit %d' % (out / 'out.txt', sum(1 for _ in open(out / 'out.txt')), time.time() - started, code))
    return code


def parse(path):
    """The output is a line a measurement, the kind first and key=value after."""
    lines = []
    for line in Path(path).read_text().splitlines():
        parts = line.split(' ')

        if not parts or len(parts[0]) != 1:
            continue
        fields = dict(p.split('=', 1) for p in parts[1:] if '=' in p)
        fields['kind'] = parts[0]
        fields['rest'] = ' '.join(p for p in parts[1:] if '=' not in p)
        lines.append(fields)
    return lines


def pct(fields, key):
    return float(fields[key]) / 1e4


def report(args):
    lines = parse(args.out)
    host = next((x for x in lines if x['kind'] == 'H'), None)

    if not host:
        raise SystemExit('%s has no host line' % args.out)
    print('host: facts %s, configuration %s, %s calls a replay, %s replays a run, grid %s MiB a run'
          % (host['facts'], host['config'], host['calls'], host['iters'], int(host['grid_bytes']) // (1 << 20)))
    print('      %s calls in %s blocks drawn for the classes the mixed trace hardly enters' % (host.get('block_calls', '?'), host.get('blocks', '?')))
    print('      measured on CPU %s, %s phys cores, %s SMT loaders (%s total loaders, parallel=%s)'
          % (host['cpu'], host.get('phys', '?'), host.get('smt', '?'), host['loaders'], host.get('parallel', '?')))
    glibc = next((x for x in lines if x['kind'] == 'G'), None)

    if glibc:
        where = ', '.join('%s %s' % (k, v) for k, v in sorted(glibc.items()) if v.startswith('0x'))
        print('glibc: its own startup dispatched it; the bench reaches it through these stubs: %s' % where)
    bad = [x for x in lines if x['kind'] == 'V' and 'WRONG' in x['rest']]
    done = next((x for x in lines if x['kind'] == 'V' and 'bad' in x), None)

    if done:
        print('validation: %s wrong of everything the host can run' % done['bad'])

    for x in bad:
        print('  WRONG: %s %s' % (x.get('slot', x.get('kernel')), x.get('cand', x.get('class'))))
    accepts = [x for x in lines if x['kind'] == 'A']

    if accepts:
        by_what = {}
        for x in accepts:
            by_what.setdefault(x.get('what', 'cut'), []).append(x)
        print('acceptance (ours vs glibc, net of noop stand, under full A/B load):')
        for what, rows in by_what.items():
            last = rows[-1]
            se_str = ' SE=%.3f%%' % pct(last, 'se_ppm') if 'se_ppm' in last else ''
            print('  %-14s %+7.2f%% net (%+7.2f%% raw%s), %-12s after %3s runs (ours %s, glibc %s, stand %s ns)'
                  % (what, pct(last, 'net_ppm'), pct(last, 'ratio_ppm'), se_str, last['verdict'], last['runs'],
                     last['ours_ns'], last['glibc_ns'], last['stand_ns']))
    return 0


def configs_of_inc():
    """The tables configs.sk holds, as {config: {slot: value}}: the scalars, the
    classes of the six arrays, and the thresholds."""
    text = (ROOT / 'configs.sk').read_text()
    start = text.index('const str_configs: []str_config = {')
    body = text[start:text.index('\n@internal\nconst str_kinds:', start)]
    out = {}
    for block in re.finditer(r'\{"(\w+)", ([^,]+), \{(.*?)\n    \}\}', body, re.S):
        name, fields = block.group(1), {}
        inner = block.group(3)

        for array in re.finditer(r'\.(copy_no|copy_of|copy_ob|fill|cmp|chr) = \{(.*?)\}', inner, re.S):
            items = [x.strip() for x in array.group(2).replace('\n', ' ').split(',')]

            for index, item in enumerate(items):
                if item and item not in ('0', 'null'):
                    fields['%s.%d' % (array.group(1), index)] = item
        flat = re.sub(r'\.(copy_no|copy_of|copy_ob|fill|cmp|chr) = \{.*?\}', '', inner, flags=re.S)

        for field in re.finditer(r'\.(\w+) = ([\w()-]+)', flat):
            fields[field.group(1)] = field.group(2)
        out[name] = fields
    return out


def solve(args):
    lines = parse(args.out)
    host = next((x for x in lines if x['kind'] == 'H'), None)
    winners = {x['slot']: x for x in lines if x['kind'] == 'W'}
    plan = {x['slot']: x for x in lines if x['kind'] == 'C'}

    if not host:
        raise SystemExit('%s has no host line' % args.out)
    shipped = configs_of_inc().get(host['config'], {})
    skipped = {x['slot']: x for x in lines if x['kind'] == 'S'}
    groups = {'agree': [], 'differ': [], 'undecided': [], 'undecided-differ': [], 'forced': [], 'dead': [], 'left': []}

    for slot in sorted(plan) or sorted(winners):
        cands = plan.get(slot, {}).get('cands', '').split(',')
        was = shipped.get(slot, '-')
        line = winners.get(slot)
        where = (line or plan.get(slot, {})).get('where', '?')

        if line and line.get('decided') == line.get('challengers'):
            groups['agree' if was == line['winner'] else 'differ'].append((slot, was, line['winner'], where))
        elif line:
            part = '%s/%s' % (line.get('decided', '?'), line.get('challengers', '?'))
            groups['undecided' if was == line['winner'] else 'undecided-differ'].append((slot, was, line['winner'], where + ' ' + part))
        elif slot in skipped:
            groups['dead'].append((slot, was, '-', 'entered %s times by the trace, %s by its block'
                                   % (skipped[slot].get('reach', '?'), skipped[slot].get('focus', '?'))))
        elif len(cands) == 1 and cands[0] not in ('', '-'):
            groups['forced'].append((slot, was, cands[0], where))
        else:
            groups['left'].append((slot, was, '-', where))
    tested = sum(len(groups[k]) for k in ('agree', 'differ', 'undecided', 'undecided-differ'))
    where_count = {}
    for name in ('agree', 'differ', 'undecided', 'undecided-differ'):
        for slot, was, winner, where in groups[name]:
            key = where.split(' ')[0]
            where_count[key] = where_count.get(key, 0) + 1
    print('%s, %s: %d slots measured of %d the plan has' % (args.out, host['config'], tested, len(plan)))
    print('  on the mixed trace %d, boosted %d, focus %d, grid %d'
          % (where_count.get('trace', 0), where_count.get('boost', 0), where_count.get('focus', 0), where_count.get('grid', 0)))
    print('  %d the test settled against every challenger, %d of those as configs.inc has them'
          % (len(groups['agree']) + len(groups['differ']), len(groups['agree'])))
    print('  %d where some candidates were within what the bench resolves, %d of those left elsewhere than configs.inc has them'
          % (len(groups['undecided']) + len(groups['undecided-differ']), len(groups['undecided-differ'])))
    print('  %d no call of this configuration enters, so whatever stands there is never called; %d with one candidate, %d the plan has and this run did not reach'
          % (len(groups['dead']), len(groups['forced']), len(groups['left'])))

    for name in ('differ', 'undecided-differ', 'dead') + (('agree', 'undecided') if args.verbose else ()):
        for slot, was, winner, where in groups[name]:
            print('  %-11s %-14s %-26s configs.inc has %s (%s)' % (name, slot, winner, was, where))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', default='', help='where the bench and its workload go (default .build/lab)')
    b.add_argument('--workload', action='store_true', help='generate the workload again')
    r = sub.add_parser('run')
    r.add_argument('--tag', required=True)
    r.add_argument('--cpu', type=int, default=LOCAL_CPU)
    r.add_argument('--workers', default=LOCAL_WORKERS)
    r.add_argument('--smt', type=int, default=1, help='load SMT siblings too (1=yes, 0=no)')
    r.add_argument('--parallel', type=int, default=1, help='run slots in parallel across physical cores (1=yes, 0=no)')
    r.add_argument('--only', default='', help='phases: list, validate, aa, trace, grid, accept, accept-prims')
    r.add_argument('--slots', default='')
    r.add_argument('--selftest', action='store_true', help="every tournament of the run becomes the slot's own A/A")
    r.add_argument('--verbose', action='store_true')
    p = sub.add_parser('report')
    p.add_argument('out')
    s = sub.add_parser('solve')
    s.add_argument('out')
    s.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    return {'build': build, 'run': run, 'report': report, 'solve': solve}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
