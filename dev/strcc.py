#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from opt.source import Error


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', type=Path)
    ap.add_argument('-o', dest='output', type=Path)
    ap.add_argument('--out', type=Path, help='where the objects and the report go (default: next to the archive, post/)')
    ap.add_argument('-D', dest='defines', action='append', default=[])
    ap.add_argument('-I', dest='includes', action='append', default=[], type=Path,
                    help='extra module search directory or .sk file')
    ap.add_argument('--isa', default=None, choices=['sse2', 'sse42', 'avx2', 'evex', 'evex512'])
    ap.add_argument('--abi', default='sysv', choices=['sysv', 'wasm2o'], help="the library's calling convention (dev/opt/mir.py)")
    layout = ap.add_mutually_exclusive_group()
    layout.add_argument('--phase', type=int, choices=range(0, 64, 16), metavar='0|16|32|48',
                        help="place every function's entry at this offset in its 64-byte line")
    layout.add_argument('--profiles', type=Path, help='use this file instead of dev/profiles.json')
    ap.add_argument('--variants', type=Path, default=None, help='JSON file mapping func names to extra compiler-profile variants for tuning')
    ap.add_argument('--dump', choices=['ir', 'mir', 'asm'])
    ap.add_argument('--function')
    ap.add_argument('--no-opt', action='store_true', help='dump the IR as lowered, before the passes')
    ap.add_argument('--prove', action='store_true', help='run QF_BV SMT proofs (page safety, translation validation, @spec equivalence)')
    ap.add_argument('--solver', default='auto', choices=['auto', 'bitwuzla', 'z3', 'builtin'], help='SMT solver backend for --prove')
    ap.add_argument('--emit-smt', type=Path, default=None, help='optional directory to write generated .smt2 obligations')
    ap.add_argument('--prove-out', type=Path, default=None, help='optional report file to write proven theorem list and summary')
    args = ap.parse_args()
    defines = dict(d.split('=', 1) if '=' in d else (d, '1') for d in args.defines)
    if args.prove:
        from opt.prove import ProofFailure, prove_library
        try:
            res = prove_library(args.source, includes=args.includes, defines=defines, solver_kind=args.solver, emit_smt=args.emit_smt)
        except ProofFailure as e:
            sys.exit(str(e))
        summary = 'prove (%s, %.2fs): %d Q.E.D. (%d page-safety, %d opt-validation, %d @spec-equivalence)' % (
            res['solver'], res['elapsed_s'], res['total'], len(res['page']), len(res['opt']), len(res['spec']))
        if args.prove_out is not None:
            args.prove_out.parent.mkdir(parents=True, exist_ok=True)
            lines = [summary] + ['  ' + x for group in ('page', 'opt', 'spec') for x in res[group]]
            args.prove_out.write_text('\n'.join(lines) + '\n')
        print(summary)
        return
    if args.source.is_dir():
        if args.output is None:
            ap.error('a library build needs -o ARCHIVE')
        from opt.library import AllAt, compile_library
        from opt.profile import load_profiles
        import json
        variants = json.loads(args.variants.read_text()) if args.variants else None
        if args.profiles is not None and not args.profiles.is_file():
            ap.error('missing profile file %s' % args.profiles)
        phases = load_profiles(args.source, args.profiles) if args.phase is None else AllAt(args.phase)
        result = compile_library(args.source, args.output, args.out, defines, phases=phases, abi=args.abi, variants=variants, includes=args.includes)
        print('%s: %d objects' % (result['archive'], len(result['objects'])))
        return
    from opt import mangle, mir
    from opt.module import Module
    from opt.pipeline import optimize
    mir.use_abi(args.abi)
    isa = args.isa
    if isa is None and args.function:
        for cand in ('evex512', 'evex', 'avx2', 'sse42', 'sse2'):
            if args.function.endswith('_' + cand) or ('_' + cand + '_') in args.function:
                isa = cand
                break
    isa = isa or (args.source.stem if args.source.stem in ('sse42', 'avx2', 'evex', 'evex512') else 'sse2')
    module = Module(args.source, isa, defines, includes=args.includes)
    if not args.no_opt:
        optimize(module)
    if not args.function:
        functions = module.emitted()
    elif args.function in module.functions:
        functions = [module.functions[args.function]]
    else:
        matched = [f for f in module.functions.values() if mangle.logical_name(f.name) == args.function or mangle.base_name(f.name) == args.function]
        if not matched:
            raise ValueError('unknown function %r' % args.function)
        functions = matched
    for fn in functions:
        if args.dump == 'mir' or args.dump == 'asm':
            from opt.codegen import compile_function
            from opt.isel import select
            if args.dump == 'mir':
                print(select(fn, isa).dump())
            else:
                mf, code, relocs = compile_function(fn, isa)
                print(mf.dump())
                import x86
                for j in x86.decode(code, 0):
                    print('%6x: %-28s %s' % (j['offset'], j['bytes'], j['gas']))
                for r in relocs:
                    print('    reloc %#x %s %s%+d' % r)
        else:
            print(fn.dump())
        print()


if __name__ == '__main__':
    try:
        main()
    except (Error, ValueError) as e:
        sys.exit(str(e))
