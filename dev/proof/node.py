#!/usr/bin/env python3
import argparse
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

PROVER_FILES = (
    'dev/proof/prove.py', 'dev/proof/search.py', 'dev/proof/machine.py', 'dev/proof/smt.py',
    'dev/proof/node.py', 'dev/proof/run.py', 'dev/proof/targets.py', 'dev/x86.py', 'dev/elf.py',
    'common.sk', 'dev/opt/__init__.py', 'dev/opt/lang.py', 'dev/opt/ctype.py', 'dev/opt/ast.py',
    'dev/opt/builtins.py', 'dev/opt/source.py', 'dev/opt/mangle.py',
)
CERT_VERSION = 1


@lru_cache(maxsize=1)
def prover_digest(root=ROOT):
    """Cryptographic SHA-256 of all prover, spec, decoder, and DSL layout sources."""
    h = hashlib.sha256()
    for rel in PROVER_FILES:
        p = Path(root) / rel
        h.update(rel.encode() + b'\0')
        h.update(p.read_bytes() + b'\0')
    return h.hexdigest()


@lru_cache(maxsize=4)
def solver_versions(path_env='', z3_env='', bw_env=''):
    import smt as S
    old = (os.environ.get('PATH'), os.environ.get('PROVE_Z3'), os.environ.get('PROVE_BITWUZLA'))
    try:
        if path_env:
            os.environ['PATH'] = path_env
        if z3_env:
            os.environ['PROVE_Z3'] = z3_env
        if bw_env:
            os.environ['PROVE_BITWUZLA'] = bw_env
        out = []
        for kind in ('z3', 'bitwuzla'):
            cmd = S._find_solver_cmd(kind)
            if not cmd:
                out.append('')
                continue
            try:
                p = subprocess.run([*cmd, '--version'], capture_output=True, text=True, timeout=10)
                out.append((p.stdout or p.stderr).strip().splitlines()[0] if p.returncode == 0 else '')
            except Exception:
                out.append('')
        return tuple(out)
    finally:
        for k, v in zip(('PATH', 'PROVE_Z3', 'PROVE_BITWUZLA'), old):
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def parse_aligns(align_str):
    return [int(x) for x in str(align_str).split(',') if x.strip() != '']


@lru_cache(maxsize=1)
def _proof_run():
    import importlib.util
    spec = importlib.util.spec_from_file_location('_str_proof_run', HERE / 'run.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cert_key(img, spec, func, *, classes=1, align='0', setmax=None, class_lo=None, class_hi=None,
             max_mode='induct', callee_keys=(), prover_sha=None, solvers=()):
    """Compute a position-independent SHA-256 certificate key for a machine-code proof node."""
    import prove
    pk = _proof_run().proof_key(img, spec, func)
    aligns = parse_aligns(align)
    eff_setmax = setmax if setmax is not None else prove.SETMAX
    payload = [
        CERT_VERSION,
        list(pk),
        int(classes),
        aligns,
        eff_setmax,
        class_lo,
        class_hi,
        max_mode,
        sorted(callee_keys),
        prover_sha or prover_digest(),
        list(solvers),
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _cert_path(cache_dir, key):
    return Path(cache_dir) / key[:2] / (key + '.json')


def load_cert(cache_dir, key, *, spec, func, max_mode, classes, aligns, setmax, class_lo, class_hi):
    p = _cert_path(cache_dir, key)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if data.get('version') != CERT_VERSION or data.get('cert_key') != key:
        return None
    rows = data.get('results')
    if not isinstance(rows, list) or len(rows) != len(aligns):
        return None
    if {r.get('align') for r in rows} != set(aligns):
        return None
    for r in rows:
        if (r.get('result') != 'proved' or r.get('spec') != spec or r.get('max') != max_mode
                or r.get('prefix') or r.get('classes') != classes or r.get('setmax') != setmax
                or r.get('class_lo') != class_lo or r.get('class_hi') != class_hi):
            return None
    return [{**r, 'func': func, 'cached': True, 'cert_key': key[:16]} for r in rows]


def save_cert(cache_dir, key, rows):
    p = _cert_path(cache_dir, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f'.{key}.{os.getpid()}.tmp')
    clean = [{k: v for k, v in r.items() if k not in ('cached',)} for r in rows]
    tmp.write_text(json.dumps({'version': CERT_VERSION, 'cert_key': key, 'results': clean}, sort_keys=True) + '\n')
    os.replace(tmp, p)


@lru_cache(maxsize=1)
def records():
    from opt.lang import parse_file
    return parse_file(HERE.parent.parent / 'common.sk', isa='sse2').records


def table_slots():
    out = []
    for fn, fty, offset in records()['str_table'].fields:
        ty = fty.base if fty.kind == 'array' else fty
        if ty.kind == 'ptr' and ty.base.kind == 'function':
            assert offset == 8 * len(out)
            out.extend([fn] * (fty.count if fty.kind == 'array' else 1))
    return out


def slot_implementations(img, slot):
    bundle = records()['str_bundle']
    offset = next(off for name, _, off in bundle.fields if name == slot)
    size = img.object_sizes['str_bundles']
    if not size or size % bundle.size:
        raise ValueError('str_bundles does not match the str_bundle layout')
    for start in range(0, size, bundle.size):
        at = img.symbols['str_bundles'] + start + offset
        target = int.from_bytes(bytes(img.byte(at + i) for i in range(8)), 'little')
        yield img.names[target]


def _slot_at(img, addr):
    j = img.decode(addr)
    o = j['ops'][0] if j['ops'] else None
    if j['mnemonic'] != 'jmp' or o is None or o['kind'] != 'Memory' or not o['mem'].get('rip_rel'):
        return None
    k, r = divmod(j['offset'] + j['len'] + o['mem']['disp'] - img.symbols['str_table'], 8)
    return k if r == 0 else None


def entry_slot(img, addr):
    k = _slot_at(img, addr)
    if k is not None:
        return k
    # Short-prologue entry points (e.g. str_memcpy <= 32B) handle the small
    # baseline SSE2 case inline and tail-jump through one str_table slot.
    seen, found, todo = set(), set(), [addr]
    while todo and len(seen) < 128:
        pc = todo.pop()
        if pc in seen:
            continue
        seen.add(pc)
        k = _slot_at(img, pc)
        if k is not None:
            found.add(k)
            continue
        j = img.decode(pc)
        flow = j['flow']
        if flow == 'Next':
            todo.append(pc + j['len'])
        elif flow == 'ConditionalBranch':
            todo.append(pc + j['len'])
            if j.get('branch_target') is not None:
                todo.append(j['branch_target'])
        elif flow == 'UnconditionalBranch' and j.get('branch_target') is not None:
            todo.append(j['branch_target'])
    return next(iter(found)) if len(found) == 1 else None


def derived_requirements(img, spec, func):
    import prove
    import targets
    slots = table_slots()
    for t in prove.contract_callees(spec, img, img.symbols[func]):
        n = img.names.get(t, hex(t))
        k = entry_slot(img, t)
        if k is None or not 0 <= k < len(slots) or n != 'str_' + slots[k]:
            raise ValueError('%s: not the jump through its slot' % n)
        for impl in slot_implementations(img, slots[k]):
            for requirement in targets.SLOT_SPECS.get(slots[k], (slots[k],)):
                yield impl, requirement


def derived_callees(img, spec, func, callees):
    results = (result_of(o) for o in callees)
    proved = {(r['func'], r['spec']) for r in results if complete(r)}
    return ['%s by %s' % pair for pair in derived_requirements(img, spec, func) if pair not in proved]


def result_of(path):
    for line in Path(path).read_text().splitlines():
        if line.startswith('RESULT '):
            return json.loads(line[7:])
    return None


def complete(r):
    """A bounded run, a path prefix or just one of several classes cannot supply a contract."""
    return (r and r.get('result') == 'proved' and r.get('max') == 'induct' and not r.get('prefix')
            and (r.get('classes') == 1 or 'align' not in r))


def write(out, r, text=''):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    rows = r if isinstance(r, list) else [r]
    body = text + ''.join('RESULT ' + json.dumps(row) + '\n' for row in rows)
    Path(out).write_text(body)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--elf', required=True)
    ap.add_argument('--spec', required=True)
    ap.add_argument('--func', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bin', help='the directory with z3 and bitwuzla')
    ap.add_argument('--classes', type=int)
    ap.add_argument('--align', default='0')
    ap.add_argument('--class-lo', type=int)
    ap.add_argument('--class-hi', type=int)
    ap.add_argument('--max', type=int, help='bounded proof limit (omit for --induct)')
    ap.add_argument('--setmax', type=int, help='strspn and strcspn: the short spec\'s longest set (prove.py --setmax)')
    ap.add_argument('--cert-cache', default=os.environ.get('STR_PROOF_CERT_CACHE'),
                    help='directory for K-hash incremental proof certificates (default: $STR_PROOF_CERT_CACHE)')
    ap.add_argument('--standalone', action='store_true',
                    help='standalone check (e.g. smoke suite): skip --callee dependency verification')
    ap.add_argument('--of', nargs='+', default=[], help="the classes' outputs, or the other copy's")
    ap.add_argument('--same-as', help='the copy whose code this one has')
    ap.add_argument('--callee', nargs='+', default=[], help='the outputs of the proofs of the callees the spec takes by contract')
    args = ap.parse_args()
    import machine as X
    import prove
    import run
    import targets
    img = X.Image(args.elf)

    callee_keys = []
    if not args.standalone and not args.of and args.spec in targets.DERIVED:
        missing = derived_callees(img, args.spec, args.func, args.callee)
        if missing:
            sys.exit('%s: callees without a proof among the dependencies: %s' % (args.func, ', '.join(missing)))
        for o in args.callee:
            r = result_of(o)
            if r:
                callee_keys.append((r['func'], r['spec'], r.get('cert_key', '')))
    elif not args.standalone and (not args.of or args.same_as):
        proved_addrs = set()
        for o in args.callee:
            r = result_of(o)
            if complete(r):
                if r['func'] in img.symbols:
                    proved_addrs.add(img.symbols[r['func']])
                callee_keys.append((r['func'], r['spec'], r.get('cert_key', '')))
        names = {a: n for n, a in img.symbols.items()}
        need = prove.contract_callees(args.spec, img, img.symbols[args.func])
        missing = [names.get(t, hex(t)) for t in need if t not in proved_addrs]
        if missing:
            sys.exit('%s: callees without a proof among the dependencies: %s' % (args.func, ', '.join(missing)))

    if args.same_as:
        if _proof_run().proof_key(img, args.spec, args.func) != _proof_run().proof_key(img, args.spec, args.same_as):
            sys.exit('%s: code or contract differs from %s' % (args.func, args.same_as))
        r = result_of(args.of[0])
        if not complete(r) or (r['func'], r['spec']) != (args.same_as, args.spec):
            sys.exit('%s: %s is not proved' % (args.func, args.same_as))
        write(args.out, {**r, 'func': args.func, 'same_as': args.same_as}, 'the code of %s, proved with it\n' % args.same_as)
        return

    if args.of:
        rs = [result_of(o) for o in args.of]
        bad = [o for o, r in zip(args.of, rs) if not r or r.get('result') != 'proved' or r.get('max') != 'induct'
               or r.get('prefix') or r.get('setmax') != (args.setmax or prove.SETMAX)
               or (r['func'], r['spec'], r['classes']) != (args.func, args.spec, len(rs))]
        if not bad and {r['align'] for r in rs} != set(range(len(rs))):
            sys.exit('%s: duplicate or missing alignment classes' % args.func)
        if bad:
            sys.exit('%s: classes not proved: %s' % (args.func, ', '.join(bad)))
        write(args.out, {'func': args.func, 'spec': args.spec, 'classes': len(rs), 'result': 'proved',
                         'max': 'induct', 'setmax': args.setmax or prove.SETMAX,
                         'paths': sum(r['paths'] for r in rs), 'obligations': sum(r['obligations'] for r in rs),
                         'seconds': round(sum(r['seconds'] for r in rs), 1)})
        return

    env = dict(os.environ, PROVE_TIMEOUT=os.environ.get('STR_PROOF_TIMEOUT', '1800'), PROVE_MEMORY=os.environ.get('STR_PROOF_MEMORY', '3000'))
    status = Path.home() / 'proof-status'
    try:
        status.mkdir(exist_ok=True)
        env['PROVE_STATUS'] = str(status)
    except OSError:
        pass
    if os.environ.get('STR_PROOF_CACHE', '1') != '0':
        try:
            cache = Path.home() / 'proof-cache'
            cache.mkdir(exist_ok=True)
            env['PROVE_CACHE'] = str(cache)
        except OSError:
            pass
    if args.bin:
        env['PATH'] = str(Path(args.bin).resolve()) + os.pathsep + env.get('PATH', '')
        if (Path(args.bin) / 'bitwuzla').exists():
            env['PROVE_BITWUZLA'] = str((Path(args.bin) / 'bitwuzla').resolve())

    if args.classes is not None:
        eff_classes = args.classes
    elif args.standalone:
        eff_classes = prove.align_of(img, img.symbols[args.func])
    else:
        eff_classes = 1
    aligns = parse_aligns(args.align)
    eff_setmax = args.setmax if args.setmax is not None else prove.SETMAX
    lo = args.class_lo if args.class_lo is not None else targets.KERNEL_LO.get(args.func.removeprefix('jcc.'))
    hi = args.class_hi
    max_mode = 'induct' if args.max is None else args.max

    solvers = solver_versions(env.get('PATH', ''), env.get('PROVE_Z3', ''), env.get('PROVE_BITWUZLA', ''))
    ckey = cert_key(
        img, args.spec, args.func,
        classes=eff_classes, align=args.align, setmax=eff_setmax,
        class_lo=lo, class_hi=hi, max_mode=max_mode,
        callee_keys=callee_keys, solvers=solvers,
    )

    if args.cert_cache:
        cached_rows = load_cert(
            args.cert_cache, ckey,
            spec=args.spec, func=args.func, max_mode=max_mode,
            classes=eff_classes, aligns=aligns, setmax=eff_setmax,
            class_lo=lo, class_hi=hi,
        )
        if cached_rows is not None:
            write(args.out, cached_rows, 'cached K-hash certificate %s\n' % ckey[:16])
            print('%s %s class %s/%s: proved [cached %s]' % (args.spec, args.func, args.align, eff_classes, ckey[:12]), flush=True)
            return

    mode_args = ['--induct'] if args.max is None else ['--max', str(args.max)]
    cmd = [sys.executable, str(HERE / 'prove.py'), '--elf', args.elf, '--func', args.func, '--spec', args.spec, *mode_args,
           '--classes', str(eff_classes), '--align', str(args.align), '--workers', os.environ.get('STR_PROOF_WORKERS', '1')] + \
        (['--setmax', str(args.setmax)] if args.setmax else [])
    if lo is not None:
        cmd += ['--class-lo', str(lo)]
    if hi is not None:
        cmd += ['--class-hi', str(hi)]
    limit = int(os.environ.get('STR_PROOF_NODE_TIMEOUT') or 0) or None
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out = p.communicate(timeout=limit)[0]
    except subprocess.TimeoutExpired:
        p.terminate()
        out = p.communicate()[0] + '\nkilled after %d s' % limit
    lines = out.splitlines()
    rows = [json.loads(x[7:]) for x in lines if x.startswith('RESULT ')]
    tail = '\n'.join(x for x in lines[-20:] if not x.startswith('RESULT ')) + '\n'
    if not rows:
        rows = [{'func': args.func, 'spec': args.spec, 'classes': eff_classes, 'align': aligns[0], 'result': 'error',
                 'detail': (lines[-1] if lines else 'rc=%d' % p.returncode)}]
    ok = (len(rows) == len(aligns) and {r.get('align') for r in rows} == set(aligns)
          and all(r.get('result') == 'proved' and not r.get('prefix') for r in rows))
    stamped = [{**r, 'cert_key': ckey[:16]} for r in rows]
    if ok and args.cert_cache:
        try:
            save_cert(args.cert_cache, ckey, stamped)
        except OSError:
            pass
    write(args.out, stamped, tail)
    if ok:
        secs = sum(r.get('seconds', 0) for r in rows)
        print('%s %s class %s/%s: proved [%.1fs %s]' % (args.spec, args.func, args.align, eff_classes, secs, ckey[:12]), flush=True)
    else:
        bad = next((r for r in rows if r.get('result') != 'proved'), rows[0])
        print('%s %s class %s/%s: %s' % (args.spec, args.func, args.align, eff_classes, bad['result']), flush=True)
        sys.exit('%s %s class %s/%s: %s' % (args.spec, args.func, args.align, eff_classes, bad.get('detail', '')[:300]))


if __name__ == '__main__':
    main()
