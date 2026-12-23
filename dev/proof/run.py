#!/usr/bin/env python3
import argparse
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FILES = [
    'dev/x86.py', 'dev/elf.py', 'dev/proof/smt.py', 'dev/proof/machine.py', 'dev/proof/prove.py', 'dev/proof/worker.py',
    # table_contract reads the actual str_table offsets from the DSL.
    'common.sk', 'dev/opt/__init__.py', 'dev/opt/lang.py', 'dev/opt/ast.py', 'dev/opt/builtins.py',
    'dev/opt/ctype.py', 'dev/opt/source.py',
]


def ssh(host, cmd, **kw):
    return subprocess.run(['ssh', '-o', 'LogLevel=ERROR', 'root@%s.mesh' % host, cmd], **kw)


def _rip_operand_key(img, at, size):
    """Hash RIP-relative data or symbol reference (including size==0 `lea sym(%rip)`)."""
    sec = img.section_at(at)
    if size > 0:
        if sec is not None and not (sec.flags & 1):
            return ['data', size, [img.byte(at + i) for i in range(size)]]
        # Writable global (e.g. str_table, memmem_fn, str_core_kind): identify by symbol + offset.
        best = None
        for nm, addr in img.symbols.items():
            osz = img.object_sizes.get(nm, 0)
            if osz and addr <= at < addr + osz:
                cand = (at - addr, nm.split('.', 1)[-1])
                if best is None or cand < best:
                    best = cand
        if best is not None:
            return ['global', size, best[1], best[0]]
        return ['data', size, [img.byte(at + i) for i in range(size)]]
    # size == 0 (`lea sym(%rip), reg`): hash the target object's name/offset and read-only bytes.
    best = None
    for nm, addr in img.symbols.items():
        osz = img.object_sizes.get(nm, 0)
        if osz and addr <= at < addr + osz:
            cand = (at - addr, nm, osz)
            if best is None or cand < best:
                best = cand
    if best is not None:
        off, nm, osz = best
        short = nm.split('.', 1)[-1]
        if sec is not None and not (sec.flags & 1):
            raw = bytes(img.byte(at - off + i) for i in range(osz))
            return ['lea_ro', short, off, osz, hashlib.sha256(raw).hexdigest()]
        return ['lea_rw', short, off, osz]
    return ['lea_sym', img.names.get(at, '').split('.', 1)[-1]]


def fingerprint(img, entry, stops=()):
    names = {a: n for n, a in img.symbols.items()}

    def skip_nop(a):
        while a not in stops:
            j = img.decode(a)
            if j['mnemonic'].startswith('nop') or j['mnemonic'] == 'endbr64':
                a += j['len']
            else:
                break
        return a

    order, index, todo = [], {}, [skip_nop(entry)]
    while todo:
        a = skip_nop(todo.pop(0))
        while a not in index and a not in stops:
            index[a] = len(order)
            j = img.decode(a)
            order.append(j)
            if j['mnemonic'] == 'int3':
                break
            if j.get('branch_target') is not None:
                todo.append(skip_nop(j['branch_target']))
            if j['mnemonic'] in ('ret', 'jmp'):
                break
            a = skip_nop(a + j['len'])
    out = []
    for j in order:
        ops = []
        for o in j['ops']:
            if o['kind'] == 'NearBranch':
                tgt = skip_nop(j['branch_target'])
                o = ['to', index.get(tgt, -1), names.get(tgt, '').split('.', 1)[-1]]
            elif o['kind'] == 'Memory' and o['mem'].get('rip_rel'):
                at = j['offset'] + j['len'] + o['mem']['disp']
                o = _rip_operand_key(img, at, o['mem']['size'])
            ops.append(o)
        form = j.get('form')
        wbit = form.get('W') if isinstance(form, dict) else None
        out.append([j['mnemonic'], j['cc'], j['encoding'], j['op_mask'], j['zeroing'], j['bcast'], j['rep'], j['lock'], wbit, ops])
    return hashlib.sha256(json.dumps(out, sort_keys=True, default=str).encode()).hexdigest()


def proof_key(img, spec, func):
    import prove
    import targets
    entry = img.symbols[func]
    return (spec, prove.has_bmi(func), prove.accepts_copied_prefix(func),
            targets.SETMAX.get((spec, func.split('.')[0])), targets.KERNEL_LO.get(func.removeprefix('jcc.')),
            fingerprint(img, entry, prove.contract_stops(spec, img, entry)))


WEIGHT = ['strcmp', 'strcpy', 'strcat', 'memchr', 'memcmp', 'strspn_long', 'strcspn_long', 'strspn', 'strcspn', 'memmove', 'strcpy_long',
          'memcpy', 'memset', 'strlen']


def bundle(elf, z3, bitwuzla=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz', compresslevel=1, dereference=True) as tar:
        for f in FILES:
            tar.add(ROOT / f, arcname=f)
        tar.add(elf, arcname='libstr.elf')
        tar.add(z3, arcname='bin/z3')
        if bitwuzla:
            tar.add(bitwuzla, arcname='bin/bitwuzla')
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hosts', default='local,lab1,lab2,lab3')
    ap.add_argument('--elf', default=str(ROOT / '.build/proof/libstr.elf'))
    ap.add_argument('--z3', required=True, help='the z3 binary (static)')
    ap.add_argument('--bitwuzla', default=os.environ.get('PROVE_BITWUZLA') or shutil.which('bitwuzla'),
                    help='the bitwuzla binary (static; ix build bin/bitwuzla): the queries without lambdas')
    ap.add_argument('--func', required=True, help='comma list, each a function or spec:function')
    ap.add_argument('--spec', help='the spec of the functions given without one')
    ap.add_argument('--max', type=int, default=1024)
    ap.add_argument('--align', default='all')
    ap.add_argument('--induct', action='store_true', help='the loops by induction: every length')
    ap.add_argument('--one-timeout', type=int, default=3 * 3600, help='seconds the one-class try may take (memchr sse2: 3863 s)')
    ap.add_argument('--job-timeout', type=int, default=12 * 3600, help='seconds any other job may take')
    ap.add_argument('--no-one', action='store_true', help='straight to the classes (a run whose one-class tries an earlier run made)')
    ap.add_argument('--one-only', action='store_true', help='the one-class tries alone (beside a run of the classes, for longer than its tries)')
    ap.add_argument('--classes', type=int, help='the classes to split into, not align_of\'s (16: a shuffle by s & 15 fixed in each)')
    ap.add_argument('--job-memory', type=float, default=7, help='GB a job is given: the jobs a host runs at once (PROVE_MEMORY its solvers\' limit)')
    args = ap.parse_args()
    if args.classes is not None and (args.classes < 1 or args.classes & (args.classes - 1)):
        ap.error('--classes must be a positive power of two')
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import machine
    import prove
    img = machine.Image(args.elf)
    import targets
    mode = ['--induct'] if args.induct else ['--max', str(args.max)]
    def job(spec, f, a, classes=None, timeout=None):
        setmax = targets.SETMAX.get((spec, f.split('.')[0]))
        lo = targets.KERNEL_LO.get(f.removeprefix('jcc.'))
        return (['--job-timeout', str(timeout)] if timeout else []) + ['--elf', 'libstr.elf', '--func', f, '--spec', spec, *mode] + \
            (['--classes', str(classes)] if classes else []) + ['--align', str(a)] + (['--setmax', str(setmax)] if setmax else []) + \
            (['--class-lo', str(lo)] if lo is not None else [])

    jobs, same, rep, split = [], {}, {}, {}
    for item in args.func.split(','):
        spec, f = item.split(':') if ':' in item else (args.spec, item)
        key = proof_key(img, spec, f)
        if key in rep:
            same[(spec, f)] = rep[key]
            continue
        rep[key] = f
        n = prove.align_of(img, img.symbols[f])
        k = args.classes or (64 if n == 1 else n)
        if args.align != 'all':
            jobs += [job(spec, f, a, classes=k) for a in args.align.split(',')]
            continue
        classes = [job(spec, f, a, classes=k) for a in range(k)]
        if args.no_one or k == 1:
            jobs += classes
        elif args.one_only:
            jobs.append(job(spec, f, 0, classes=1, timeout=args.one_timeout))
        else:
            jobs.append(job(spec, f, 0, classes=1, timeout=None if n == 1 else args.one_timeout))
            split[(f, spec)] = classes
    for (spec, f), r in sorted(same.items()):
        print('%s %s: the code of %s, proved with it' % (spec, f, r), flush=True)

    def weight(j):
        spec = j[j.index('--spec') + 1]
        return WEIGHT.index(spec) if spec in WEIGHT else len(WEIGHT)
    jobs.sort(key=weight)
    jobs += sorted((j for c in split.values() for j in c), key=weight)
    hosts = args.hosts.split(',')
    data, digest = bundle(args.elf, args.z3, args.bitwuzla)
    threads = {}
    for h in hosts:
        if h == 'local':
            threads[h] = min(os.cpu_count(), int(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / (args.job_memory * (1 << 30))))
            continue
        ssh(h, 'd=$HOME/proof/%s; if [ ! -f $d/.done ]; then rm -rf $d && mkdir -p $d && cd $d && tar xzf - && touch .done; else cat > /dev/null; fi' % digest[:16],
            input=data, check=True)
        cpus, mem = ssh(h, 'nproc; awk \'/MemTotal/ {print $2}\' /proc/meminfo', capture_output=True, text=True, check=True).stdout.split()
        threads[h] = min(int(cpus), int(int(mem) / (1 << 20) / args.job_memory))
    results, tries, lock, t0 = [], {}, threading.Lock(), time.time()
    todo = list(jobs)

    def run(h):
        if not threads[h]:
            return
        if h == 'local':
            env = dict(os.environ, PROVE_Z3=str(Path(args.z3).absolute()))
            if args.bitwuzla:
                env['PROVE_BITWUZLA'] = str(Path(args.bitwuzla).absolute())
            cmd = [sys.executable, str(HERE / 'worker.py'), '--jobs', str(threads[h]), '--stream', '--timeout', str(args.job_timeout)]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env,
                                 cwd=str(Path(args.elf).parent))
        else:
            d = '$HOME/proof/%s' % digest[:16]
            env = ' '.join('%s=%s' % (k, shlex.quote(v)) for k, v in os.environ.items()
                           if k.startswith('PROVE_') and k not in ('PROVE_Z3', 'PROVE_BITWUZLA'))
            cmd = ['ssh', '-o', 'LogLevel=ERROR', 'root@%s.mesh' % h, 'cd %s && %s PATH=%s/bin:$PATH python3 dev/proof/worker.py --jobs %d --stream --timeout %d' % (d, env, d, threads[h], args.job_timeout)]
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        for line in p.stdout:
            line = line.rstrip()
            if line == 'NEXT':
                with lock:
                    j = todo.pop(0) if todo else None
                    word = json.dumps(j) if j else ''
                if j is not None and h == 'local':
                    word = json.dumps([str(Path(args.elf).resolve()) if x == 'libstr.elf' else x for x in j])
                p.stdin.write(word + '\n')
                p.stdin.flush()
            elif line.startswith('RESULT '):
                r = json.loads(line[7:])
                r['host'] = h
                key = (r.get('func'), r.get('spec'))
                detail = r.get('detail', '')
                if r['result'] == 'error' and detail.strip():
                    detail = detail.strip().splitlines()[-1]
                with lock:
                    if key in split and str(r.get('classes')) == '1':
                        tries[key] = r
                        if r['result'] == 'proved':
                            todo[:] = [j for j in todo if j not in split[key]]
                        print('%-5s %s %s: one class %s, %.0f s %s' % (h, r['func'], r['spec'], r['result'], r.get('seconds', 0), detail[:200]), flush=True)
                        continue
                    if tries.get(key, {}).get('result') == 'proved':
                        continue
                    results.append(r)
                    print('%-5s %4d %-28s class %-3s %-6s %5s paths %6.1f s  %s' % (
                        h, len(results), r.get('func', '?'), r.get('align', '?'), r['result'], r.get('paths', ''), r.get('seconds', 0),
                        detail[:200]), flush=True)
            elif line.startswith('FAIL'):
                with lock:
                    print(h, line, flush=True)
        p.wait()

    ts = [threading.Thread(target=run, args=(h,)) for h in hosts]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    want = {}
    for j in jobs:
        key = (j[j.index('--func') + 1], j[j.index('--spec') + 1])
        if key in split and '--classes' in j and j[j.index('--classes') + 1] == '1':
            continue
        want.setdefault(key, []).append(j[j.index('--align') + 1])
    done = {}
    for r in results:
        if r['result'] == 'proved':
            done.setdefault((r['func'], r['spec']), set()).add(str(r['align']))
    proved = [k for k in want if tries.get(k, {}).get('result') == 'proved' or set(want[k]) <= done.get(k, set())]
    for k in sorted(set(want) - set(proved)):
        print('not proved: %s %s (%d of %d classes)' % (k[0], k[1], len(done.get(k, ())), len(want[k])), flush=True)
    bad = [r for r in results if r['result'] != 'proved']
    single = {(r['func'], r['spec']) for r in results + list(tries.values()) if r['result'] == 'proved' and r['classes'] == 1}
    print('%d of %d functions proved (%d in one class); %d jobs failed or broke; %.0f s wall, %.0f s of proving' % (
        len(proved), len(want), len(single), len(bad), time.time() - t0,
        sum(r.get('seconds', 0) for r in results + list(tries.values()))))
    sys.exit(0 if len(proved) == len(want) else 1)


if __name__ == '__main__':
    main()
