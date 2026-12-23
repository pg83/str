"""Small regression tests for the compiler, the generated bundles and the lab."""
import contextlib
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

DEV = Path(__file__).resolve().parent
sys.path.insert(0, str(DEV / 'lab'))
import lab
import lomo
import sandbox_probe
import tune
import rules
from opt.lang import SKParser
from opt.library import Config, resolve_phase, verify_codegen
from opt.profile import Profiles, load_profiles, normalize


class CodegenTest(unittest.TestCase):
    def lint(self, code, isa='avx2', start=0, padded=True):
        return verify_codegen([('test', isa, SimpleNamespace(name='test'), padded, start, bytes.fromhex(code))])

    def test_jcc_crossing_and_exact_boundary(self):
        for code in ('7500', 'eb00', 'ffd0', 'ffe0', 'e800000000', 'c3'):
            length = len(bytes.fromhex(code))
            with self.subTest(code=code):
                self.lint(code, start=31 - length)
                self.lint(code, start=31, padded=False)
                with self.assertRaisesRegex(ValueError, 'JCC'):
                    self.lint(code, start=32 - length)
                with self.assertRaisesRegex(ValueError, 'JCC'):
                    self.lint(code, start=31)

    def test_fused_test_and_branch(self):
        self.lint('85c0 7500', start=32)
        with self.assertRaisesRegex(ValueError, 'JCC'):
            self.lint('85c0 7500', start=30)

    def test_vector_tiers(self):
        self.lint('c5f877')
        for isa, code in [('sse2', 'c5f9efc0'), ('sse42', 'c5f9efc0'), ('avx2', '62f17d08efc0'),
                          ('evex', '62f17d28efc0'), ('evex', '62a17d40efc0'),
                          ('evex512', '62f17d28efc0'), ('evex512', '62f17d48efc0'), ('evex512', 'c5f877')]:
            with self.subTest(isa=isa, code=code), self.assertRaisesRegex(ValueError, 'codegen lint'):
                self.lint(code, isa)
        self.lint('62a17d20efc0', 'evex')
        self.lint('62a17d20efc0', 'evex512')
        self.lint('62a17d40efc0', 'evex512')

    def test_auto_phase(self):
        for bundle in ('avx2', 'evex512'):
            self.assertEqual(resolve_phase(normalize(None), bundle)['phase'], 'auto64')
            self.assertEqual(resolve_phase(normalize(16), bundle)['phase'], 16)
        for bundle in ('base', 'avx2_jcc', 'evex', 'evex_jcc'):
            self.assertEqual(resolve_phase(normalize(None), bundle)['phase'], 'auto32')

    def test_ipa_clobber_verification(self):
        from opt.mir import Ins

        # Callee writes %r10 (41 ba 01 00 00 00 = movl $1, %r10d; c3 = ret).
        callee_code = bytes.fromhex('41 ba 01 00 00 00 c3')
        caller_code = bytes.fromhex('e8 00 00 00 00 c3')
        good_call = Ins('call', kind='call', imp_def={'rax', 'r10'}, call_key='callee')
        bad_call = Ins('call', kind='call', imp_def={'rax'}, call_key='callee')
        good_mf = SimpleNamespace(blocks=[SimpleNamespace(ins=[good_call])])
        bad_mf = SimpleNamespace(blocks=[SimpleNamespace(ins=[bad_call])])
        callee_entry = ('u', 'sse2', SimpleNamespace(name='callee'), False, 0x100, callee_code, None, ())
        verify_codegen([
            callee_entry,
            ('u', 'sse2', SimpleNamespace(name='caller'), False, 0x200, caller_code, good_mf, [(1, 'R_X86_64_PC32', 'callee', -4)]),
        ])
        with self.assertRaisesRegex(ValueError, 'clobber|writes'):
            verify_codegen([
                callee_entry,
                ('u', 'sse2', SimpleNamespace(name='caller'), False, 0x200, caller_code, bad_mf, [(1, 'R_X86_64_PC32', 'callee', -4)]),
            ])
        # Unaligned caller (saved=0, frame_size=0) calling a callee with movdqa %xmm0, (%rsp) must fail lint.
        a16_callee = ('u', 'sse2', SimpleNamespace(name='a16'), False, 0x300, bytes.fromhex('66 0f 7f 04 24 c3'), None, ())
        a16_call = Ins('call', kind='call', imp_def={'rax'}, call_key='a16')
        unaligned_mf = SimpleNamespace(blocks=[SimpleNamespace(ins=[a16_call])], saved=[], frame_size=0, slots=[])
        aligned_mf = SimpleNamespace(blocks=[SimpleNamespace(ins=[a16_call])], saved=[], frame_size=8, slots=[])
        verify_codegen([
            a16_callee,
            ('u', 'sse2', SimpleNamespace(name='caller_ok'), False, 0x400, caller_code, aligned_mf, [(1, 'R_X86_64_PC32', 'a16', -4)]),
        ])
        with self.assertRaisesRegex(ValueError, '16B stack alignment'):
            verify_codegen([
                a16_callee,
                ('u', 'sse2', SimpleNamespace(name='caller_bad'), False, 0x500, caller_code, unaligned_mf, [(1, 'R_X86_64_PC32', 'a16', -4)]),
            ])

    def test_collect_slot_targets_includes_resolve_and_skips_direct_calls(self):
        from opt.library import collect_slot_targets

        def make_sym(name, uses):
            v = SimpleNamespace(op=SimpleNamespace(attrs={'name': name}), uses=[])
            for kind, is_callee in uses:
                v.uses.append(SimpleNamespace(kind=kind, args=[v] if is_callee else [None, v]))
            return v

        v_kern = make_sym('jcc.copy_no_nt2_evex512', [('ret', False)])
        v_help = make_sym('tikhonov_prefer_evex', [('call', True)])
        v_data = make_sym('tikhonov_copy_no_w', [('load', False)])
        v_other = make_sym('fill_nt_evex512', [('select', False)])
        fn_res = SimpleNamespace(
            name='_SKN7configs20resolve_copy_no_modeEPK9str_factsj',
            consts={
                ('p', 'sym', 'k'): v_kern,
                ('p', 'sym', 'h'): v_help,
                ('p', 'sym', 'd'): v_data,
            },
        )
        fn_any = SimpleNamespace(
            name='_SKN7configs13custom_pickerEPK9str_facts',
            consts={('p', 'sym', 'o'): v_other},
        )
        dispatch = SimpleNamespace(
            functions={'res': fn_res, 'any': fn_any},
            data=SimpleNamespace(sections={}, symbols=[]),
            ast=SimpleNamespace(records={}),
        )
        table_fields = [
            ('copy_no', SimpleNamespace(size=24), 0),
            ('fill', SimpleNamespace(size=24), 24),
        ]
        _, slot_targets = collect_slot_targets(dispatch, [], table_fields, data_names={'tikhonov_copy_no_w'})
        self.assertEqual(slot_targets['copy_no'], {'jcc.copy_no_nt2_evex512'})
        self.assertEqual(slot_targets['fill'], {'fill_nt_evex512'})


class BuildTest(unittest.TestCase):
    def test_share_only_equal_tables(self):
        src = SimpleNamespace(slots=['fn'], params=['threshold'], unit={'f': 'sse2', 'f_jcc': 'sse2'}, bits={})
        model = {'scalar': {'fn': rules.Node(choice='f')}, 'param': {'threshold': rules.Node(choice='32')}}
        bundles, picker = rules.extract_bundles(src, model)
        self.assertEqual(len(bundles), 2)
        for bits in rules.valid_cpu_bitsets():
            idx = int(picker.predict({'bits': bits}))
            self.assertEqual(bundles[idx]['jcc'], 'JCC' in bits)
        model['param']['threshold'] = rules.Node(('bit', 'AMD'), rules.Node(choice='64'), rules.Node(choice='32'))
        bundles, picker = rules.extract_bundles(src, model)
        self.assertEqual(len(bundles), 3)
        for bits in rules.valid_cpu_bitsets():
            idx = int(picker.predict({'bits': bits}))
            self.assertEqual(bundles[idx]['params']['threshold'], '64' if 'AMD' in bits else '32')

    def test_symlinked_configs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'common.sk').touch()
            (root / 'dispatch.sk').touch()
            (root / 'hash').touch()
            cfg = root / 'out/configs.sk'
            cfg.parent.mkdir()
            cfg.symlink_to(root / 'hash')
            with patch.object(rules, 'make', side_effect=AssertionError('unexpected regeneration')):
                parser = SKParser(root, includes=[cfg, cfg.parent], unit='root')
                sources, _, has_configs = parser._collect_package()
            self.assertTrue(has_configs)
            self.assertEqual([p for p, _ in sources].count(cfg), 1)

    def test_profile_override_keeps_source_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'dev').mkdir()
            (root / 'dev/phases.json').write_text('{"fn": 16}')
            (root / 'dev/profiles.json').write_text('{"fn": {"phase": 32}}')
            override = root / 'override.json'
            override.write_text('{"fn": {"inc_dec": false}}')
            self.assertEqual(load_profiles(root, override).get('fn'), normalize({'inc_dec': False, 'phase': 16}))
            self.assertEqual(load_profiles(root).get('fn'), normalize(32))


class ProofTest(unittest.TestCase):
    def test_search_reference_distinguishes_lengths_from_terminators(self):
        from proof import replay

        base = 0x10000
        data = bytearray(b'ab\0xab\0yab\0y')
        self.assertEqual(replay.search_result(['p0', 'p8'], base, data), base)
        self.assertEqual(replay.search_result(['p0', 'i8', 'p8', 'i4'], base, data), base + 4)
        self.assertEqual(replay.search_result(['p0', 'i7', 'p8', 'i4'], base, data), 0)
        self.assertEqual(replay.search_result(['p1', 'i0', 'p12', 'i0'], base, data), base + 1)

    def test_search_replay_rejects_shared_errors(self):
        from proof import replay

        args = SimpleNamespace(spec='strstr', func='str_strstr', seed=1, n=1)
        data = bytearray(b'abcabc\0bc\0')
        for result, after, bad in [(0x10001, data, 0), (0x10004, data, 1), (0x10001, data.upper(), 1)]:
            oracle = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(f'base 10000\n{result:x} {after.hex()}\n'))
            with self.subTest(result=result, after=after), contextlib.redirect_stdout(io.StringIO()), \
                    patch.dict(replay.GENS, {'strstr': lambda rng: (['p0', 'p7'], data)}), patch.object(replay.X, 'Machine'), \
                    patch.object(replay, 'emulate', return_value=(replay.const(64, result), after)):
                self.assertEqual(replay.replay(args, None, oracle), bad)

    def test_masked_loads_at_page_edges(self):
        from proof import prove

        X, S = prove.X, prove.S
        machine = X.Machine(SimpleNamespace(section_at=lambda a: None))
        st = X.State()
        base = 0x10000
        vec = dict(kind='Register', reg='xmm0')
        mem = dict(kind='Memory', mem=dict(base='rsi', index=None, rip_rel=False, disp=0))
        for width in (1, 2, 4, 8):
            st.cmem = (base, bytearray(range(1, width + 1)))
            for offset in (0, 16 - width):
                with self.subTest(width=width, offset=offset):
                    st.gpr['rsi'] = S.const(64, base - offset)
                    st.k['k1'] = S.const(64, 1 << (offset // width))
                    insn = dict(mnemonic=f'vmovdqu{8 * width}', offset=0, op_mask='k1')
                    for zeroing in (True, False):
                        X.write_vec(st, 'xmm0', [S.const(8, 77)] * 16)
                        machine._vmov(st, dict(insn, zeroing=zeroing), [vec, mem], False)
                        want = bytearray([0 if zeroing else 77]) * 16
                        want[offset:offset + width] = st.cmem[1]
                        self.assertEqual(bytes(x.val for x in X.read_vec(st, 'xmm0')), want)
                    st.k['k1'] = S.const(64, -1)
                    with self.assertRaises(X.Fault):
                        machine._vmov(st, insn, [vec, mem], False)

    def test_masked_load_skips_inactive_bytes_only(self):
        from proof import prove

        X, S = prove.X, prove.S
        st = X.State()
        st.cmem = (0x10000, bytearray(1))
        machine = X.Machine(SimpleNamespace(section_at=lambda a: None))
        addr = S.const(64, 0)
        self.assertEqual(X.load(machine, st, addr, 1, 0, [S.FALSE]), [S.const(8, 0)])
        for mask in ([S.TRUE], None):
            with self.subTest(mask=mask), self.assertRaises(X.Fault):
                X.load(machine, st, addr, 1, 0, mask)
        with self.assertRaisesRegex(X.Fault, 'unknown mask'):
            X.load(machine, st, S.const(64, 0x10000), 1, 0, [S.var('unknown_lane', S.BOOL)])

    def test_masked_comparisons_read_only_active_bytes(self):
        from proof import prove

        X, S = prove.X, prove.S
        st = X.State()
        st.cmem = (0x10000, bytearray([3]))
        st.gpr['rsi'] = S.const(64, 0x10000)
        st.k['k1'] = S.const(64, 1)
        X.write_vec(st, 'xmm0', [S.const(8, 3)] * 16)
        ops = [dict(kind='Register', reg=reg) for reg in ('k2', 'xmm0')]
        ops.append(dict(kind='Memory', mem=dict(base='rsi', index=None, rip_rel=False, disp=0)))
        for mn, expected in [('vpcmpeqb', 1), ('vptestmb', 1), ('vptestnmb', 0)]:
            with self.subTest(mn=mn):
                insn = dict(mnemonic=mn, offset=0, len=1, ops=ops, op_mask='k1')
                machine = X.Machine(SimpleNamespace(section_at=lambda a: None, decode=lambda a: insn))
                machine.step(st)
                self.assertEqual(st.k['k2'].val, expected)

    def test_padded_truffle_contracts(self):
        from proof import prove

        def jump(addr):
            return dict(mnemonic='jmp', branch_target={0: 10, 10: 20}[addr])

        for suffix in ('', '_jcc'):
            with self.subTest(suffix=suffix):
                cfg = 'avx2' + suffix
                symbols = {cfg + '.' + name + suffix: addr for name, addr in [('truffle_scan32', 10), ('truffle_scan', 20)]}
                img = SimpleNamespace(symbols=symbols, decode=jump)
                self.assertEqual(prove.contract_callees('strcspn', img, 0), {10})
                self.assertEqual(prove.contract_callees('truffle_scan32', img, 10), {20})

    def test_contract_dependencies_match_both_ways(self):
        from proof import check_targets

        check = check_targets.check_dependencies
        check('memchr', set(), {'chr_loop_sse2'}, indirect=True)
        with self.assertRaisesRegex(ValueError, 'missing dependencies'):
            check('memchr', {'unexpected'}, set(), indirect=True)
        with self.assertRaisesRegex(ValueError, 'unused dependencies'):
            check('truffle_scan32', set(), {'avx2_jcc.truffle_scan_jcc'})

    def test_smoke_report_requires_both_alignments(self):
        from proof import report

        case = next(c for c in report.targets.SMOKE if c[0] == 'strcpy_evex512')
        name, func, spec, _ = case
        first = dict(func=func, spec=spec, result='proved', classes=64, align=0, max='induct', paths=1, seconds=0)
        last = dict(first, align=63)
        with tempfile.TemporaryDirectory() as tmp, patch.object(report.targets, 'SMOKE', [case]), \
                patch.object(sys, 'argv', ['report.py', '--build', tmp, '--check-smoke']), contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp) / 'proof/asm' / (name + '.txt')
            path.parent.mkdir(parents=True)
            for rows, rc in [([first], 1), ([first, first], 1), ([first, dict(last, prefix='0')], 1),
                             ([first, dict(last, max=256)], 1), ([last, first], 0)]:
                path.write_text(''.join('RESULT ' + json.dumps(row) + '\n' for row in rows))
                with self.subTest(rows=rows), self.assertRaises(SystemExit) as result:
                    report.main()
                self.assertEqual(result.exception.code, rc)
        self.assertFalse(report.extended_complete([first], 64))

    def test_undecided_rewrite_is_not_a_pass(self):
        from proof import check_smt

        smt = check_smt.S
        out = io.StringIO()
        with patch.object(smt, 'INCREMENTAL', False), patch.object(smt, 'TIMEOUT'), patch.object(smt, 'Solver') as solver, \
                patch.object(sys, 'argv', ['check_smt.py', '--n', '10']), contextlib.redirect_stdout(out):
            solver.return_value.check.return_value = 'unknown'
            with self.assertRaises(SystemExit) as result:
                check_smt.main()
            self.assertTrue(smt.INCREMENTAL)
            solver.return_value.close.assert_called_once_with()
            self.assertNotEqual(result.exception.code, 0)
            self.assertIn('undecided', out.getvalue())
            self.assertNotIn('agree', out.getvalue())

    def test_interval_comparisons_bypass_folding(self):
        from proof import check_smt

        smt = check_smt.S
        term = smt.band(smt.var('source', 64), smt.const(64, 63))
        with patch.object(smt, 'interval', side_effect=AssertionError('circular interval check')):
            query = check_smt.outside(term, (0, 0))
        self.assertEqual(query.op, 'or_b')
        self.assertEqual([part.op for part in query.args], ['slt', 'slt'])
        self.assertIs(query.args[0].args[0], term)
        self.assertIs(query.args[1].args[1], term)

    def test_rewrite_retries_with_the_original_alignment(self):
        from proof import check_smt

        smt = check_smt.S
        base = smt.concat(smt.var('aligned_hi', 58), smt.const(6, 0))
        original = check_smt.raw('and', 64, base, smt.const(64, 63))
        free = {base.id: smt.var('free', 64)}
        for answer in ('sat', 'unknown', 'unsat'):
            queries = []

            def check(cond, **kw):
                queries.append(smt.variables(cond))
                return answer if len(queries) == 1 else 'unsat'

            with self.subTest(answer=answer):
                result = check_smt.difference(SimpleNamespace(check=check), smt.const(64, 0), original, free)
                self.assertEqual(result, 'unsat')
                self.assertEqual(queries, [{'free'}] if answer == 'unsat' else [{'free'}, {'aligned_hi'}])

    def test_strcpy_frontier(self):
        from proof import prove

        smt = prove.S

        def accepted(offset, end, kernel='strcpy_long_evex512'):
            checks, copied = prove.strcpy_frontier(smt.const(64, 4096 + offset), smt.const(64, 4096 + end), kernel)
            return all(cond is smt.TRUE for _, cond in checks), copied is smt.TRUE

        for offset in range(64):
            with self.subTest(offset=offset):
                self.assertEqual(accepted(offset, 256), (True, True))
                self.assertEqual(accepted(offset, 256, 'jcc.strcpy_long_evex512'), (True, True))
                self.assertEqual(accepted(offset, 256, 'strcpy_long_avx2'), (False, False))
                for wrong in (192, 224, 240, 272, 320):
                    self.assertEqual(accepted(offset, wrong), (False, False))
        for end in (16, 32, 64, 128):
            self.assertEqual(accepted(0, end), (True, False))
        for end in (0, 15, 17, 48, 144):
            self.assertEqual(accepted(0, end), (False, False))

    def test_loop_load_needs_a_bound_and_every_byte_of_the_block(self):
        from proof import prove

        smt = prove.S
        spec = prove.StrnlenLarge(0, True)
        spec.setup(0, 1)
        f = smt.add(spec.s, smt.const(64, 256))
        matches = [spec.at(smt.const(64, 256 + i)) for i in range(256)]
        recent = smt.not_(matches[0])
        st = SimpleNamespace(front_lo=f, pc=[recent], gen={'step': 256, 'pc': 0})
        bad = smt.var('bad_load', smt.BOOL)
        tail = smt.add(f, smt.zext(spec.byte(f), 64))
        for size, load in [(0, f), (128, smt.add(f, smt.const(64, 128))), (256, smt.add(f, smt.const(64, 256))), (128, tail)]:
            for bound, last in [('unsat', 'unsat'), ('unknown', 'unsat'), ('sat', 'unsat'), ('unsat', 'unknown'), ('unsat', 'sat')]:
                seen, full = set(), []

                def check(*conds, **kw):
                    if kw.get('keep'):
                        full.append(conds)
                        return 'unsat'
                    self.assertTrue(kw['bare'])
                    if conds == (bad,):
                        return 'sat'
                    if conds[-1] is bad:
                        self.assertEqual(conds[:-2], (recent,) if load is tail else ())
                        limit = conds[-2].args
                        stop = smt.add(spec.s, spec.z)
                        self.assertIn(smt.ult(spec.z, smt.const(64, 256)), limit)
                        self.assertIn(smt.ult(stop, spec.s), limit)
                        self.assertIn(smt.ule(smt.add(f, smt.const(64, size)), stop), limit)
                        self.assertEqual(smt.eq(spec.z, spec.n) in limit, bool(size))
                        return bound
                    self.assertIs(conds[0], recent)
                    chunk = conds[1].args
                    self.assertLessEqual(len(chunk), prove.CHUNK)
                    seen.update(chunk)
                    return last if matches[size - 1] in chunk else 'unsat'

                with self.subTest(size=size, tail=load is tail, bound=bound, last=last):
                    p = prove.Prover(SimpleNamespace(), None, spec, SimpleNamespace(check=check, assumed=[]), 0)
                    p.never(st, [bad], 'load', load=load)
                    self.assertEqual(seen, set(matches[:size]) if bound == 'unsat' else set())
                    ok = bound == 'unsat' and (not size or last == 'unsat')
                    self.assertEqual(full, [] if ok else [(recent, bad)])

    def test_stop_bound_requires_every_chunk_of_the_alternative(self):
        from proof import prove

        smt = prove.S
        bits = [smt.var(f'byte_{i}', smt.BOOL) for i in range(2 * prove.CHUNK + 1)]
        slow = smt.var('gap', smt.BOOL)
        span = prove.Alt([[[slow]]], lazy=lambda: [[[smt.or_(*bits)]]])
        spec = SimpleNamespace(z=smt.var('stop', 64), at=None)
        st = SimpleNamespace(front_lo=None, pc=[], rip=42)
        for last in ('unsat', 'unknown', 'sat'):
            seen = set()

            def check(cond, **kw):
                if cond is slow:
                    return 'unknown'
                chunk = cond.args if cond.op == 'or_b' else (cond,)
                self.assertLessEqual(len(chunk), prove.CHUNK)
                seen.update(chunk)
                return last if bits[-1] in chunk else 'unsat'

            with self.subTest(last=last), patch.object(prove, 'span', return_value=span):
                p = prove.Prover(SimpleNamespace(verbose=False), None, spec, SimpleNamespace(check=check), 0)
                lemma = p.no_stop_below(st, smt.const(64, len(bits)))
                self.assertEqual(lemma is not None, last == 'unsat')
                self.assertEqual(seen, set(bits))

    def test_symbolic_str_table_load(self):
        from proof import machine, smt

        sec = SimpleNamespace(flags=3)  # SHF_WRITE | SHF_ALLOC
        tb = 0x404000
        img = SimpleNamespace(
            section_at=lambda a: sec if tb <= a < tb + 408 else None,
            symbols={'str_table': tb},
            object_sizes={'str_table': 408},
            byte=lambda a: (a - tb) & 0xff,
        )
        m = SimpleNamespace(image=img)

        # Symbolic execution: returns read-only symbolic str_table_* bytes without recording caller loads.
        st_sym = SimpleNamespace(cmem=None, loads=[], win=[], regions=[], stack={})
        got_sym = machine.load(m, st_sym, smt.const(64, tb + 0x10), 8, 0x1000)
        self.assertEqual(st_sym.loads, [])
        self.assertEqual([b.op for b in got_sym], ['var'] * 8)
        self.assertEqual([b.args[0] for b in got_sym], ['str_table_%x' % (0x10 + i) for i in range(8)])

        # Concrete replay: still returns the image bytes directly.
        st_conc = SimpleNamespace(cmem=(0x800000, b'\x00' * 16), loads=[], win=[], regions=[], stack={})
        got_conc = machine.load(m, st_conc, smt.const(64, tb + 0x10), 4, 0x1000)
        self.assertEqual([b.val for b in got_conc], [0x10, 0x11, 0x12, 0x13])


class LabTest(unittest.TestCase):
    def test_tuner_preserves_inherited_profiles(self):
        configs = {name: Config(name, (), {'strlen': 'strlen_avx2' + suffix})
                   for name, suffix in [('avx2', ''), ('avx2_jcc', '_jcc')]}
        plain, padded = 'avx2.strlen_avx2', 'avx2_jcc.strlen_avx2'
        fast, old = normalize(48), normalize(16)
        for decisions, expected in [
                ({plain: [fast]}, old),
                ({plain: [fast], padded: [old, fast]}, old),
                ({plain: [fast], padded: [fast]}, fast),
                ({padded: [fast], plain: [fast]}, fast)]:
            with self.subTest(decisions=decisions), contextlib.redirect_stdout(io.StringIO()):
                proposed = {plain: {'phase': 16}}
                profiles = Profiles(proposed)
                tune.update_profiles(configs, profiles, proposed, decisions)
                for result in (profiles, Profiles(proposed)):
                    self.assertEqual(result.get(plain), fast)
                    self.assertEqual(result.get(padded), expected)

        proposed = {}
        tune.update_profiles(configs, Profiles(), proposed, {plain: [fast]})
        self.assertEqual(Profiles(proposed).get(padded), normalize(None))

    def test_failed_phase_sweep_cannot_apply_knobs(self):
        cfg = Config('base', (), {'memcpy': 'memcpy_sse2'})
        inputs = ({'base': cfg}, {'local': 'base'}, ['memcpy'])
        base = 'base.memcpy_sse2'
        run = {'memcpy': {'base': base, 'stage1': {base + '__v__inc': -10000}}}
        with tempfile.TemporaryDirectory() as tmp, patch.object(tune, 'ROOT', Path(tmp)):
            path = Path(tmp) / 'dev/profiles.json'
            path.parent.mkdir()
            path.write_text('{}')
            (Path(tmp) / '.lab/tune1_s1').mkdir(parents=True)
            with patch.object(tune, 'prepare_hosts', return_value=inputs), patch.object(sys, 'argv', ['tune', '--apply']), \
                    patch.object(tune, 'run_variants', side_effect=[{'local': [run, run]}, RuntimeError('stage 2')]), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, 'stage 2'):
                tune.main()
            proposal = Path(tmp) / '.lab/tune1_s1/winners.json'
            self.assertEqual(json.loads(proposal.read_text()), {base: {'inc_dec': False}})
            self.assertEqual(path.read_text(), '{}')

    def test_tuner_demangles_sk_variant_names(self):
        mangled_jcc = '_SKN6memcpy6memcpyIKA4evexJEEPvPKvm'
        mangled_avx2 = '_SKN6memcpy6memcpyIKA4avx2EEPvPKvm'
        configs = {
            'evex_jcc': Config('evex_jcc', (), {'memcpy': mangled_jcc}),
            'avx2': Config('avx2', (), {'memcpy': mangled_avx2}),
        }
        entries = tune.active_entries(configs, {'lab2': 'evex_jcc', 'lab1': 'avx2'}, ['memcpy'])
        slot, full, bench_name, pkey, is_jcc = entries['lab2'][0]
        self.assertEqual(slot, 'memcpy')
        self.assertEqual(full, '_SKN6memcpy6memcpyIKA4evexB8evex_jccJEEPvPKvm')
        self.assertEqual(bench_name, 'evex_jcc.memcpy_evex_jcc')
        self.assertEqual(pkey, 'evex_jcc.memcpy_evex')
        self.assertTrue(is_jcc)

        _, _, bench_avx2, pkey_avx2, is_jcc_avx2 = entries['lab1'][0]
        self.assertEqual(bench_avx2, 'avx2.memcpy_avx2')
        self.assertEqual(pkey_avx2, 'avx2.memcpy_avx2')
        self.assertFalse(is_jcc_avx2)

    def test_compare_local_and_multi_host(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(lab, 'RUNS', Path(tmp)):
            for name in ('before', 'after/local/r0', 'after/local/r1'):
                path = Path(tmp) / name
                path.mkdir(parents=True)
                ratio = 0 if name == 'before' else -100000
                (path / 'out.txt').write_text('A what=full net_ppm=10000 ratio_ppm=10000 se_ppm=0\n'
                                               f'A what=full net_ppm={ratio} ratio_ppm={ratio} se_ppm=100\n')
            args = SimpleNamespace(a='before', b='after', hosts='')
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(lab.compare(args), 0)
            self.assertIn('2 runs', out.getvalue())
            self.assertIn('-9.52%', out.getvalue())
            self.assertIn('FASTER', out.getvalue())
            args.hosts = 'missing'
            with self.assertRaises(SystemExit):
                lab.compare(args)
            args.hosts = 'local'
            (Path(tmp) / 'after/local/r1/out.txt').write_text('V done bad=1\n')
            with self.assertRaisesRegex(SystemExit, 'validation failed'):
                lab.compare(args)

    def test_tuner_skips_an_inconsistent_leader(self):
        runs = [{'strlen': {'base': 'a', 'stage1': {'b': delta, 'c': -7000}}}
                for delta in (-11000, 300, -10000)]
        result = tune.choose_winners(runs, {'strlen': {'b': {}, 'c': {}}})
        self.assertEqual(result['strlen']['chosen'][0], 'c')

    def test_rules_capability_and_tikhonov_guards(self):
        # Tikhonov closed-form solver must shrink collinear/noisy weights and solve well-conditioned systems.
        w = rules.tikhonov_fit([[1.0, 0.0], [1.0, 1.0]], [0.0, 0.10], [1.0, 1.0], alpha=0.01)
        self.assertAlmostEqual(w[0], 0.0, places=2)
        self.assertAlmostEqual(w[1], 0.10, places=2)

        # Unmeasured !ZMM must fall back to evex rather than evex512 on store-heavy kernels.
        z_cands = ['memcpy_sse2', 'memcpy_avx2', 'memcpy_evex', 'memcpy_evex512']
        z_needs = {
            'memcpy_sse2': frozenset(),
            'memcpy_avx2': frozenset({'SSE42', 'AVX2'}),
            'memcpy_evex': frozenset({'SSE42', 'AVX2', 'AVX512'}),
            'memcpy_evex512': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}),
        }
        smod = rules.TikhonovScalarModel('memcpy', z_cands, z_needs, {})
        self.assertEqual(smod.predict({'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'})}), 'memcpy_evex512')
        self.assertEqual(smod.predict({'bits': frozenset({'SSE42', 'AVX2', 'AVX512'})}), 'memcpy_evex')
        self.assertEqual(smod.predict({'bits': frozenset({'SSE42', 'AVX2'})}), 'memcpy_avx2')
        self.assertEqual(smod.predict({'bits': frozenset()}), 'memcpy_sse2')

        diffs = rules.diff_predictions(
            {'memcpy': 'a', 'copy_no.10': 'x', 'copy_no.11': 'x', 'copy_no.12': 'y'},
            {'memcpy': 'b', 'copy_no.10': 'z', 'copy_no.11': 'z', 'copy_no.12': 'y'},
        )
        self.assertEqual(diffs, ['memcpy: a -> b', 'copy_no[10..11]: x -> z'])

    def test_lomo_classify_gap(self):
        self.assertEqual(lomo.classify_gap(15.0, 5.0, 1.0, 3.0, 10.0), 'POOR!')
        self.assertEqual(lomo.classify_gap(5.0, 2.0, 0.5, 3.0, 10.0), 'WEAK')
        self.assertEqual(lomo.classify_gap(12.0, 0.2, 1.5, 3.0, 10.0), 'OK')
        self.assertEqual(lomo.classify_gap(-6.0, -2.5, 0.5, 3.0, 10.0), 'LOO_FASTER')
        # Large between-run jitter must suppress false positives even when within-run SE is tiny.
        an, bn, gap, raw, se_log, se_net, n = lomo.summarize_pair(
            [(-5.5, -2.2, 0.2), (-10.0, -4.1, 0.2), (-8.5, -3.5, 0.2)],
            [(-11.5, -4.8, 0.2), (-3.0, -1.2, 0.2), (-9.0, -3.7, 0.2)],
        )
        self.assertEqual(n, 3)
        self.assertGreater(se_log, 1.0)
        self.assertGreater(se_net, 3.0)
        self.assertEqual(lomo.classify_gap(gap, raw, se_log, 3.0, 10.0, se_net=se_net, n_runs=n), 'OK')
        # Shared drift across interleaved rounds cancels in paired diffs while keeping real gap significant.
        _, _, gap2, raw2, se_log2, se_net2, n2 = lomo.summarize_pair(
            [(-10.0, -4.0, 0.2), (-14.0, -5.6, 0.2), (-12.0, -4.8, 0.2)],
            [(-4.0, -1.6, 0.2), (-8.1, -3.2, 0.2), (-5.9, -2.4, 0.2)],
        )
        self.assertEqual(n2, 3)
        self.assertLess(se_net2, 0.2)
        self.assertEqual(lomo.classify_gap(gap2, raw2, se_log2, 3.0, 10.0, se_net=se_net2, n_runs=n2), 'WEAK')

    def test_tuner_needs_repeated_gains_and_the_right_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'out.txt'
            path.write_text('H config=avx2\nT slot=memcpy leader=a cand=b ratio_ppm=-7000 se_ppm=50\n')
            run = tune.parse_tune_run(path, 'avx2')
            with self.assertRaisesRegex(ValueError, 'expected config'):
                tune.parse_tune_run(path, 'evex')
            variants = {'memcpy': {'b': {'phase': 16}}}
            self.assertEqual(tune.choose_winners([run, run], variants)['memcpy']['chosen'][0], 'b')
            self.assertIsNone(tune.choose_winners([run, {}], variants)['memcpy']['chosen'])
            slower = {'memcpy': {'base': 'a', 'stage1': {'b': 100}}}
            self.assertIsNone(tune.choose_winners([run, run, slower], variants)['memcpy']['chosen'])

    def test_emu_determinism_validity_and_microarch_properties(self):
        import emu
        import workload as wm

        src1, dst1 = wm.Pool(8 << 20), wm.Pool(wm.DST_SIZE)
        recs1 = emu.generate_emu(src1, dst1, wm.SRC_SIZE, wm.DST_SIZE, wm.BIG_POOL, seed=42, total_calls=32768, phase_len=4096)
        src2, dst2 = wm.Pool(8 << 20), wm.Pool(wm.DST_SIZE)
        recs2 = emu.generate_emu(src2, dst2, wm.SRC_SIZE, wm.DST_SIZE, wm.BIG_POOL, seed=42, total_calls=32768, phase_len=4096)
        self.assertEqual(recs1, recs2)
        self.assertEqual(bytes(src1.data[:src1.pos]), bytes(src2.data[:src2.pos]))

        # Every record must pass bench.c's exact contract check in workload.verify()
        wm.verify(src1.data, dst1.data, recs1, full_from=0)

        sig = emu.extract_signature(recs1, bytes(src1.data))
        self.assertGreater(sig['self_trans'], 0.60)
        self.assertGreater(sig['sz_ac'][1], 0.65)
        self.assertGreater(sig['locality'][0], 0.70)
        self.assertGreater(sig['cl_locality'][0], 0.35)
        # Broad diagnostic coverage: core + derived ops present
        ops_present = {r[0] for r in recs1}
        for req in ('memcpy', 'memmove', 'memmove_overlap', 'memset', 'memcmp', 'strlen', 'strcmp', 'memchr', 'strcpy', 'strcspn', 'strstr'):
            self.assertIn(req, ops_present)

    def test_emu_structural_fidelity_beats_iid(self):
        import emu
        import workload as wm

        if not wm.REAL_PACK.exists():
            self.skipTest('real_calls.bin.xz not present')
        src, dst, trace, calls, blocks, _ = wm.generate(seed=1, records=32768)
        seg_map = {name: (first, count) for name, first, count, _, _ in blocks}
        sig_full = emu.extract_signature(trace[seg_map['full'][0]:seg_map['full'][0] + seg_map['full'][1]], src)
        sig_real = emu.extract_signature(trace[seg_map['real'][0]:seg_map['real'][0] + seg_map['real'][1]], src)
        sig_emu = emu.extract_signature(trace[seg_map['emu'][0]:seg_map['emu'][0] + seg_map['emu'][1]], src)
        d_emu = emu.structural_distance(sig_emu, sig_real)
        d_full = emu.structural_distance(sig_full, sig_real)
        self.assertLess(d_emu['total'], 0.25)
        self.assertLess(d_emu['total'] * 1.8, d_full['total'])
        self.assertLess(d_emu['locality'] * 2.5, d_full['locality'])
        self.assertLess(d_emu['markov'] * 2.0, d_full['markov'])

    def test_fleet_strict_validation(self):
        import objective
        import sigs as sigs_mod

        src = rules.Sources(DEV.parent)
        sigs_m = objective.load_kernel_sigs(DEV.parent)
        gl_sig = sigs_m['glibc_sig'] or ('f' * 64)
        gl_sym, gl_info = (next(iter(sorted(sigs_m['glibc'].items())))
                           if sigs_m['glibc'] else ('__glibc_stub', {'size': 64, 'sha256': 'e' * 64}))
        facts = src.bits['SSE42'] | src.bits['AVX2'] | src.bits['ERMS']
        bits = {name for name, val in src.bits.items() if facts & val}
        exp_map = src.expected_slots(bits)

        def render_run(drop_meta=(), drop_val=False, bad_val=False, extra_slots=(), drop_slots=(),
                       extra_cand=None, drop_cand=None, drop_t_cand=None, bad_skip=None,
                       meta_overrides=None, drop_ksigs=(), bad_ksig=None):
            lines = ['H facts=0x%x config=avx2' % facts]
            meta = {
                'format_ver': str(objective.FORMAT_VER),
                'ours_sig': sigs_m['ours_sig'],
                'glibc_sig': gl_sig,
                'code_sig': sigs_mod.combine_code_sig(sigs_m['ours_sig'], gl_sig),
                'workload_sig': 'a' * 64,
                'started': '1700000000',
                'vendor': '0x756e6547:0x49656e69:0x6c65746e',
                'eax1': '0x000406f1',
                'ecx1': '0x7ffefbff',
                'ebx7': '0x021cbfbb',
                'ecx7': '0x00000000',
                'edx7': '0x9c000400',
                'eax7_1': '0x00000000',
                'eax1a': '0x00000000',
                'ecx81': '0x00000121',
                'eax821': '0x00000000',
                'l1d_kb': '32',
                'l2_kb': '256',
                'l3_kb': '16384',
                'l3_sharing': '16',
                'cache_flags': '0x2',
                'fsrm': '0',
                'fsrs': '0',
                'fzrm': '0',
                'l3_incl': '1',
            }
            if meta_overrides:
                meta.update(meta_overrides)
            for k, v in meta.items():
                if k not in drop_meta:
                    lines.append('F key=%s value=%s' % (k, v))
            for cfn, cinfo in sorted(sigs_m['cpuid'].items()):
                if cfn not in drop_ksigs:
                    sha = bad_ksig[1] if (bad_ksig and bad_ksig[0] == cfn) else cinfo['sha256']
                    lines.append('K name=%s sym=%s size=%d sha=%s' % (cfn, cinfo['sym'], cinfo['size'], sha))
            used = sorted({c for sl, exp in exp_map.items() if sl not in src.params for c in exp})
            for c in used:
                if c in drop_ksigs:
                    continue
                if objective.is_glibc(c):
                    sha = bad_ksig[1] if (bad_ksig and bad_ksig[0] == c) else gl_info['sha256']
                    lines.append('K name=%s sym=%s size=%d sha=%s' % (c, gl_sym, gl_info['size'], sha))
                else:
                    oi = sigs_m['ours'][c]
                    sha = bad_ksig[1] if (bad_ksig and bad_ksig[0] == c) else oi['sha256']
                    lines.append('K name=%s sym=%s size=%d sha=%s' % (c, oi['sym'], oi['size'], sha))
            if not drop_val:
                lines.append('V done bad=%d' % (1 if bad_val else 0))
            for slot, exp in sorted(exp_map.items()):
                if slot in drop_slots:
                    continue
                cs = sorted(exp)
                if extra_cand and extra_cand[0] == slot:
                    cs = cs + [extra_cand[1]]
                if drop_cand and drop_cand[0] == slot:
                    cs = [c for c in cs if c != drop_cand[1]]
                lines.append('C slot=%s where=class cands=%s' % (slot, ','.join(cs)))
                if len(cs) < 2:
                    continue
                if bad_skip == slot:
                    lines.append('S slot=%s where=none reach=0 focus=0 under=1000' % slot)
                    continue
                t_cs = [c for c in cs if not (drop_t_cand and drop_t_cand == (slot, c))]
                leader = t_cs[0]
                for c in t_cs[1:]:
                    lines.append('T slot=%s where=class stage=1 cand=%s leader=%s runs=10 ratio_ppm=1000 se_ppm=100 verdict=slower' % (slot, c, leader))
                lines.append('W slot=%s where=class winner=%s best=%s ties=- decided=%d challengers=%d' % (slot, leader, leader, len(t_cs) - 1, len(t_cs) - 1))
            for slot in extra_slots:
                lines.append('C slot=%s where=trace cands=foo_sse2,foo_avx2' % slot)
            return '\n'.join(lines) + '\n'

        def check_ok(text):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                (p / 'test-host.txt').write_text(text)
                rules.decide(DEV.parent, p, expected_slugs={'test-host'})

        def check_fail(setup_fn, pattern, expected_slugs={'test-host'}):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                setup_fn(p)
                with self.assertRaisesRegex(ValueError, pattern):
                    rules.decide(DEV.parent, p, expected_slugs=expected_slugs)

        good = render_run()
        check_ok(good)
        # Adding a valid external host succeeds by default without expected_slugs coupling.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'test-host.txt').write_text(good)
            (p / 'extra-host.txt').write_text(good)
            _, hosts, _, _, _, _ = rules.decide(DEV.parent, p)
            self.assertEqual(sorted(hosts), ['extra-host', 'test-host'])
        # Multi-run files <slug>.<tag>.txt pool cleanly into one machine entry.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'test-host.s01.txt').write_text(good)
            (p / 'test-host.s02.txt').write_text(good)
            _, hosts, _, _, _, _ = rules.decide(DEV.parent, p)
            self.assertEqual(hosts['test-host']['nruns'], 2)
        check_fail(lambda p: None, 'empty')
        check_fail(lambda p: ((p / 'test-host.txt').write_text(good), (p / 'junk.bak').write_text('x')), 'unexpected file')
        check_fail(lambda p: (p / 'test-host.a.b.txt').write_text(good), 'invalid fleet filename')
        check_fail(lambda p: ((p / 'test-host.txt').write_text(good), (p / 'test-host.txt.gz').write_bytes(objective.gzip.compress(good.encode()))), 'duplicate')
        check_fail(lambda p: ((p / 'test-host.s01.txt').write_text(good), (p / 'test-host.s01.txt.gz').write_bytes(objective.gzip.compress(good.encode()))), 'duplicate')
        check_fail(lambda p: (p / 'test-host.txt').write_text(good), 'missing fleet file', expected_slugs={'test-host', 'new-host'})
        check_fail(lambda p: ((p / 'test-host.txt').write_text(good), (p / 'extra-host.txt').write_text(good)), 'extra host', expected_slugs={'test-host'})
        check_fail(
            lambda p: (
                (p / 'test-host.r0.txt').write_text(good),
                (p / 'test-host.r1.txt').write_text(good.replace('F key=l2_kb value=256', 'F key=l2_kb value=512')),
            ),
            'conflicting CPU/cache metadata',
            expected_slugs=None,
        )
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_meta=('l1d_kb',))), 'missing required')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_meta=('code_sig',))), 'missing required')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(meta_overrides={'code_sig': '0' * 64})), 'inconsistent code_sig')
        # A different aggregate ours_sig (e.g. an unrelated EVEX kernel changed) is allowed
        # as long as code_sig matches combine(ours_sig, glibc_sig) and every used K hash matches.
        alt_ours = '0' * 64
        check_ok(render_run(meta_overrides={
            'ours_sig': alt_ours,
            'code_sig': sigs_mod.combine_code_sig(alt_ours, gl_sig),
        }))
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_ksigs=('copy_no_loop_avx2',))), 'missing K kernel hash')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(bad_ksig=('copy_no_loop_avx2', '0' * 64))), 'stale/mismatched kernel ASM hash.*copy_no_loop_avx2')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(meta_overrides={'format_ver': '1'})), 'incompatible format_ver')
        check_fail(
            lambda p: (
                (p / 'test-host.txt').write_text(good),
                (p / 'other-host.txt').write_text(render_run(meta_overrides={'workload_sig': 'b' * 64})),
            ),
            'conflicting workload_sig',
            expected_slugs=None,
        )
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_val=True)), 'missing validation')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(bad_val=True)), 'failed validation')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(extra_slots=('obsolete_slot',))), 'extra/obsolete slot')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_slots=('chr.23',))), 'missing new slot')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(extra_cand=('memcpy', 'memcpy_old'))), 'extra/obsolete candidate')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_cand=('memcpy', 'memcpy_avx2'))), 'missing new candidate')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_cand=('memcpy', 'memcpy_glibc'))), 'missing new candidate')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_cand=('copy_no.12', 'copy_no_glibc'))), 'missing new candidate')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(drop_t_cand=('copy_no.12', 'copy_no_rep_sse2'))), 'disconnected/incomplete T pairs')
        check_fail(lambda p: (p / 'test-host.txt').write_text(render_run(bad_skip='cmp.15')), 'required slot\\(s\\) skipped')

    def test_overdispersed_wls_granite_rapids_and_fleet_cli(self):
        sys.path.insert(0, str(DEV / 'lab'))
        import fleet as fleet_cli
        import objective

        # 1. Agreeing repeated runs shrink SE by 1/sqrt(N); disagreeing runs inflate SE via Birge ratio.
        agree = [('a', 'b', 0.02, 0.01)] * 5
        cost_a, var_a = objective.solve_wls(['a', 'b'], agree, overdisperse=True)
        self.assertAlmostEqual(cost_a['b'] - cost_a['a'], 0.02, places=6)
        self.assertAlmostEqual(math.sqrt(var_a('b', 'a')), 0.01 / math.sqrt(5), places=6)

        disagree = [
            ('a', 'b', 0.05, 0.01), ('a', 'b', 0.05, 0.01),
            ('a', 'b', -0.05, 0.01), ('a', 'b', -0.05, 0.01), ('a', 'b', -0.05, 0.01),
        ]
        cost_d, var_d = objective.solve_wls(['a', 'b'], disagree, overdisperse=True)
        self.assertAlmostEqual(cost_d['b'] - cost_d['a'], -0.01, places=6)
        # Exact sample SE of [0.05, 0.05, -0.05, -0.05, -0.05] is sqrt(0.012 / (4 * 5)) = sqrt(0.0006)
        self.assertAlmostEqual(math.sqrt(var_d('b', 'a')), math.sqrt(0.0006), places=6)

        # Single-run mode (overdisperse=False) does not inflate variance from a 1-dof cycle.
        _, var_no = objective.solve_wls(['a', 'b'], disagree, overdisperse=False)
        self.assertAlmostEqual(math.sqrt(var_no('b', 'a')), 0.01 / math.sqrt(5), places=6)

        # 2. Granite Rapids feature combination (normalized to FSRM=1 by monotonic ERMS in str_host_of) must be covered.
        gnr = frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS', 'FSRM', 'FSRS', 'FZRM'})
        self.assertIn(gnr, set(rules.valid_cpu_bitsets()))

        # 3. fleet.py slug normalization and end-to-end dry-run + --apply import.
        self.assertEqual(
            fleet_cli.derive_slug_and_tag(Path('intel-r-xeon-r-6975p-c-gha-s01.txt.xz')),
            ('intel-xeon-6975p-c-gha', 's01'),
        )
        self.assertEqual(
            fleet_cli.derive_slug_and_tag(Path('amd-epyc-7763-64-core-gha.s07.txt.xz')),
            ('amd-epyc-7763-gha', 's07'),
        )
        self.assertEqual(
            fleet_cli.derive_slug_and_tag(Path('intel-xeon-platinum-8370c-2-80ghz-gha.s06.txt.xz')),
            ('intel-xeon-platinum-8370c-gha', 's06'),
        )

        # Import two copies of a valid run under a new slug into a temp fleet dir (self-contained, no fleet.json dependency).
        import lzma
        import sigs as sigs_mod
        src = rules.Sources(DEV.parent)
        sigs_m = objective.load_kernel_sigs(DEV.parent)
        gl_sig = sigs_m['glibc_sig'] or ('f' * 64)
        gl_sym, gl_info = (next(iter(sorted(sigs_m['glibc'].items())))
                           if sigs_m['glibc'] else ('__glibc_stub', {'size': 64, 'sha256': 'e' * 64}))
        facts = src.bits['SSE42'] | src.bits['AVX2'] | src.bits['ERMS']
        bits = {name for name, val in src.bits.items() if facts & val}
        exp_map = src.expected_slots(bits)
        slines = [
            'H facts=0x%x config=avx2' % facts,
            'F key=format_ver value=%d' % objective.FORMAT_VER,
            'F key=ours_sig value=%s' % sigs_m['ours_sig'],
            'F key=glibc_sig value=%s' % gl_sig,
            'F key=code_sig value=%s' % sigs_mod.combine_code_sig(sigs_m['ours_sig'], gl_sig),
            'F key=workload_sig value=%s' % ('c' * 64),
            'F key=started value=1700000000',
            'F key=vendor value=0x756e6547:0x49656e69:0x6c65746e',
            'F key=eax1 value=0x000406f1',
            'F key=ecx1 value=0x7ffefbff',
            'F key=ebx7 value=0x021cbfbb',
            'F key=ecx7 value=0x00000000',
            'F key=edx7 value=0x9c000400',
            'F key=eax7_1 value=0x00000000',
            'F key=eax1a value=0x00000000',
            'F key=ecx81 value=0x00000121',
            'F key=eax821 value=0x00000000',
            'F key=l1d_kb value=32',
            'F key=l2_kb value=256',
            'F key=l3_kb value=35840',
            'F key=l3_sharing value=32',
            'F key=cache_flags value=0x2',
            'F key=fsrm value=0',
            'F key=fsrs value=0',
            'F key=fzrm value=0',
            'F key=l3_incl value=1',
            'V done bad=0',
        ]
        for cfn, cinfo in sorted(sigs_m['cpuid'].items()):
            slines.append('K name=%s sym=%s size=%d sha=%s' % (cfn, cinfo['sym'], cinfo['size'], cinfo['sha256']))
        for c in sorted({c for sl, exp in exp_map.items() if sl not in src.params for c in exp}):
            if objective.is_glibc(c):
                slines.append('K name=%s sym=%s size=%d sha=%s' % (c, gl_sym, gl_info['size'], gl_info['sha256']))
            else:
                oi = sigs_m['ours'][c]
                slines.append('K name=%s sym=%s size=%d sha=%s' % (c, oi['sym'], oi['size'], oi['sha256']))
        for slot, exp in sorted(exp_map.items()):
            cs = sorted(exp)
            slines.append('C slot=%s where=class cands=%s' % (slot, ','.join(cs)))
            if len(cs) >= 2:
                leader = cs[0]
                for c in cs[1:]:
                    slines.append('T slot=%s where=class stage=1 cand=%s leader=%s runs=10 ratio_ppm=1000 se_ppm=100 verdict=slower' % (slot, c, leader))
                slines.append('W slot=%s where=class winner=%s best=%s ties=- decided=%d challengers=%d' % (slot, leader, leader, len(cs) - 1, len(cs) - 1))
        sample_bytes = lzma.compress(('\n'.join(slines) + '\n').encode())

        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            sample_xz = troot / 'intel-xeon-e5-2690-v4-lab3.txt.xz'
            sample_xz.write_bytes(sample_bytes)
            fdir = troot / 'fleet'
            fdir.mkdir()
            shutil.copy2(sample_xz, fdir / sample_xz.name)
            inbox = troot / 'inbox'
            inbox.mkdir()
            shutil.copy2(sample_xz, inbox / 'new-bdw-gha-s01.txt.xz')
            shutil.copy2(sample_xz, inbox / 'new-bdw-gha-s02.txt.xz')

            # Dry run leaves target fleet untouched.
            rc = fleet_cli.import_paths([inbox], fleet_dir=fdir, apply=False)
            self.assertEqual(rc, 0)
            self.assertEqual([p.name for p in sorted(fdir.iterdir())], [sample_xz.name])

            # Apply writes both dot-tagged runs and validates cleanly.
            rc = fleet_cli.import_paths([inbox], fleet_dir=fdir, apply=True)
            self.assertEqual(rc, 0)
            names = [p.name for p in sorted(fdir.iterdir())]
            self.assertEqual(
                names,
                ['intel-xeon-e5-2690-v4-lab3.txt.xz', 'new-bdw-gha.s01.txt.xz', 'new-bdw-gha.s02.txt.xz'],
            )
            _, hosts, _, _, _, _ = rules.decide(DEV.parent, fdir)
            self.assertEqual(hosts['new-bdw-gha']['nruns'], 2)

            # Replacing with a single run removes the older multi-run dot-tagged files.
            inbox1 = troot / 'inbox1'
            inbox1.mkdir()
            shutil.copy2(sample_xz, inbox1 / 'new-bdw-gha.txt.xz')
            rc = fleet_cli.import_paths([inbox1], fleet_dir=fdir, apply=True)
            self.assertEqual(rc, 0)
            self.assertEqual(
                [p.name for p in sorted(fdir.iterdir())],
                ['intel-xeon-e5-2690-v4-lab3.txt.xz', 'new-bdw-gha.txt.xz'],
            )

            # Manifest mode dry-run + --apply with mocked upload_to_view updates manifest JSON cleanly.
            mpath = troot / 'fleet.json'
            cdir = troot / 'cache'
            cdir.mkdir()
            shutil.copy2(sample_xz, cdir / sample_xz.name)
            sample_sha = fleet_cli.sha256_file(sample_xz)
            fleet_cli.save_manifest({
                sample_xz.name: {'url': 'https://example.invalid/' + sample_xz.name, 'sha256': sample_sha, 'bytes': sample_xz.stat().st_size},
            }, mpath)
            uploaded = []
            def fake_upload(local_path, name, upload_url='', verify_public=True):
                uploaded.append(name)
                return {'url': 'https://view.homelab.cam/view/' + ('0' * 64) + '/' + name, 'sha256': fleet_cli.sha256_file(local_path), 'bytes': Path(local_path).stat().st_size}
            with patch.object(fleet_cli, 'upload_to_view', side_effect=fake_upload):
                self.assertEqual(fleet_cli.import_paths([inbox], manifest_path=mpath, cache_dir=cdir, apply=False), 0)
                self.assertEqual(uploaded, [])
                self.assertEqual(fleet_cli.import_paths([inbox], manifest_path=mpath, cache_dir=cdir, apply=True), 0)
            self.assertEqual(sorted(uploaded), ['new-bdw-gha.s01.txt.xz', 'new-bdw-gha.s02.txt.xz'])
            got_m = fleet_cli.load_manifest(mpath)
            self.assertEqual(
                sorted(got_m),
                ['intel-xeon-e5-2690-v4-lab3.txt.xz', 'new-bdw-gha.s01.txt.xz', 'new-bdw-gha.s02.txt.xz'],
            )

            # --append keeps existing runs, disambiguates tags, and adds new unique runs.
            inbox_app = troot / 'inbox_app'
            inbox_app.mkdir()
            raw_txt = fleet_cli.read_raw_bytes(sample_xz).decode('utf-8')
            # Slightly alter started timestamp (same HW metadata) so SHA-256 differs from existing runs.
            raw_txt2 = raw_txt.replace('F key=started value=', 'F key=started value=1', 1)
            (inbox_app / 'new-bdw-gha.s01.txt').write_text(raw_txt2)
            uploaded.clear()
            with patch.object(fleet_cli, 'upload_to_view', side_effect=fake_upload):
                self.assertEqual(
                    fleet_cli.import_paths([inbox_app], manifest_path=mpath, cache_dir=cdir, apply=True, append=True, tag_prefix='r2'),
                    0,
                )
            self.assertEqual(uploaded, ['new-bdw-gha.r2-s01.txt.xz'])
            got_m2 = fleet_cli.load_manifest(mpath)
            self.assertEqual(
                sorted(got_m2),
                ['intel-xeon-e5-2690-v4-lab3.txt.xz', 'new-bdw-gha.r2-s01.txt.xz', 'new-bdw-gha.s01.txt.xz', 'new-bdw-gha.s02.txt.xz'],
            )

        # 4. Tikhonov EVEX model discovers both AMD and non-AMD hardware bits (e.g. FSRS) purely from data.
        z_hosts = {
            'amd_zmm': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS', 'AMD'}), 'l1_log2': 16, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 21},
            'amd_zmm2': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS', 'AMD'}), 'l1_log2': 16, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 21},
            'intel_zmm': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS'}), 'l1_log2': 16, 'l2_log2': 21, 'l3_log2': 29, 'l3_share_log2': 26},
            'intel_zmm2': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS'}), 'l1_log2': 16, 'l2_log2': 21, 'l3_log2': 29, 'l3_share_log2': 26},
        }
        z_cands = ['copy_no_loop_sse2', 'copy_no_loop_avx2', 'copy_no_loop_evex', 'copy_no_loop_evex512']
        z_needs = {
            'copy_no_loop_sse2': frozenset(),
            'copy_no_loop_avx2': frozenset({'SSE42', 'AVX2'}),
            'copy_no_loop_evex': frozenset({'SSE42', 'AVX2', 'AVX512'}),
            'copy_no_loop_evex512': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}),
        }
        for tag, hmap, y_key, n_key in (
            ('AMD', z_hosts, 'amd_zmm', 'intel_zmm'),
            ('FSRS', {
                'a1': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS', 'FSRS'}), 'l1_log2': 16, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 21},
                'a2': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS', 'FSRS'}), 'l1_log2': 16, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 21},
                'b1': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS'}), 'l1_log2': 16, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 21},
                'b2': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS'}), 'l1_log2': 16, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 21},
            }, 'a1', 'b1'),
        ):
            EX = [[v / float(rules.TIKHONOV_FEAT_SCALE) for v in rules.tikhonov_hw_feat(h)] for h in hmap.values()]
            Ey = [0.04 if tag in h['bits'] else -0.06 for h in hmap.values()]
            ebeta = rules.tikhonov_fit(EX, Ey, [1.0] * len(EX), rules.TIKHONOV_ALPHA_EVEX, penalize_intercept=False)
            fm = rules.TikhonovFamilyModel(
                'copy_no', 9, z_cands, ['loop'], [[0] * rules.TIKHONOV_INTEL_F],
                {'loop': rules.quantize_i16(ebeta)}, rules.TIKHONOV_SEG_PEN, z_needs,
            )
            self.assertEqual(fm.predict(hmap[y_key], 12), 'copy_no_loop_evex')
            self.assertEqual(fm.predict(hmap[n_key], 12), 'copy_no_loop_evex512')

    def test_tikhonov_mode_isa_orthogonality_and_exact_regimes(self):
        # 1. Canonical ISA prior must never downgrade AVX2 -> SSE2 or EVEX -> AVX2 on noise.
        hosts = {
            'bdw1': {'bits': frozenset({'SSE42', 'AVX2', 'ERMS'}), 'l1_log2': 15, 'l2_log2': 18, 'l3_log2': 25, 'l3_share_log2': 20},
            'bdw2': {'bits': frozenset({'SSE42', 'AVX2', 'ERMS'}), 'l1_log2': 15, 'l2_log2': 18, 'l3_log2': 25, 'l3_share_log2': 20},
            'skx': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ERMS'}), 'l1_log2': 15, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 20},
            'zen4': {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS', 'FSRM', 'AMD'}), 'l1_log2': 16, 'l2_log2': 19, 'l3_log2': 24, 'l3_share_log2': 21},
        }
        cands = ['memcpy_sse2', 'memcpy_avx2', 'memcpy_evex', 'memcpy_evex512']
        needs = {
            'memcpy_sse2': frozenset(),
            'memcpy_avx2': frozenset({'SSE42', 'AVX2'}),
            'memcpy_evex': frozenset({'SSE42', 'AVX2', 'AVX512'}),
            'memcpy_evex512': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}),
        }
        wls = {
            'bdw1': {'memcpy': {'memcpy_sse2': (0.0, 0.005, 0.0), 'memcpy_avx2': (0.003, 0.005, 0.0)}},
            'bdw2': {'memcpy': {'memcpy_sse2': (0.0, 0.005, 0.0), 'memcpy_avx2': (0.002, 0.005, 0.0)}},
            'skx': {'memcpy': {'memcpy_avx2': (0.0, 0.005, 0.0), 'memcpy_evex': (0.004, 0.005, 0.0), 'memcpy_sse2': (0.005, 0.005, 0.0)}},
            'zen4': {'memcpy': {'memcpy_avx2': (0.0, 0.005, 0.0), 'memcpy_evex': (0.002, 0.005, 0.0), 'memcpy_evex512': (0.003, 0.005, 0.0), 'memcpy_sse2': (0.004, 0.005, 0.0)}},
        }
        fake_src = SimpleNamespace(
            slots=['memcpy'], params=[], candidates={'memcpy': cands},
            base_needs=needs, family_structure=lambda fam: ([], 9, {'%s_loop_sse2' % fam: (9, 63)}),
        )
        mod = rules.fit_model(fake_src, hosts, wls, sorted(hosts))
        self.assertEqual(mod['scalar']['memcpy'].predict(hosts['bdw1']), 'memcpy_avx2')
        self.assertEqual(mod['scalar']['memcpy'].predict(hosts['skx']), 'memcpy_evex')
        self.assertEqual(mod['scalar']['memcpy'].predict(hosts['zen4']), 'memcpy_evex512')

        # 2. Exact 3-regime solver finds clean 3-segment partition and respects ERMS Tikhonov weights + ISA legal masks.
        w_loop = [0] * rules.TIKHONOV_INTEL_F
        w_rep = [0] * rules.TIKHONOV_INTEL_F
        w_nt = [0] * rules.TIKHONOV_INTEL_F
        # Indices in Intel feature vector: 0=const, 1..5=INTEL_BITS, sb+0=s_small, sb+2=s_l2, sb+3=s_l3, sb+7=s_l3t.
        sb = 1 + len(rules.TIKHONOV_INTEL_BITS)
        erms_idx = 1 + rules.TIKHONOV_INTEL_BITS.index('ERMS')
        w_loop[0] = 1500
        w_loop[sb + 0] = -1500
        w_rep[0] = 6000
        w_rep[erms_idx] = -4000
        w_rep[sb + 2] = -1500
        w_rep[sb + 3] = 2000
        w_nt[0] = 4000
        w_nt[sb + 3] = -4000
        fm = rules.TikhonovFamilyModel(
            'fill', 9,
            ['fill_loop_sse2', 'fill_loop_avx2', 'fill_rep', 'fill_nt_sse2', 'fill_nt_avx2'],
            ['loop', 'rep', 'nt'],
            [w_loop, w_rep, w_nt],
            {},
            rules.TIKHONOV_SEG_PEN,
            {
                'fill_loop_sse2': frozenset(),
                'fill_loop_avx2': frozenset({'SSE42', 'AVX2'}),
                'fill_rep': frozenset(),
                'fill_nt_sse2': frozenset(),
                'fill_nt_avx2': frozenset({'SSE42', 'AVX2'}),
            },
        )
        fns_erms, cuts_erms = fm.predict_regimes(hosts['bdw1'])
        self.assertEqual(fns_erms, ['fill_loop_avx2', 'fill_rep', 'fill_nt_avx2'])
        self.assertEqual(cuts_erms, [1 << 18, 1 << 21])
        no_erms = dict(hosts['bdw1'], bits=frozenset({'SSE42', 'AVX2'}))
        fns_no, cuts_no = fm.predict_regimes(no_erms)
        self.assertEqual(fns_no, ['fill_loop_avx2', 'fill_nt_avx2', 'fill_nt_avx2'])
        self.assertEqual(cuts_no[0], 1 << 21)
        self.assertEqual(cuts_no[1], (1 << 64) - 1)
        # Physical guardrails must block NT at k <= l3_share_log2, rep at k < 13 without FSRM,
        # !ERMS rep on copy_no/fill<17, AMD fill NT at k <= l3-2, and Zen 5 3D V-Cache rep at k=22..l3s.
        w_adv_i = [[32767] + [0] * (rules.TIKHONOV_INTEL_F - 1), [-32767] + [0] * (rules.TIKHONOV_INTEL_F - 1), [-32767] + [0] * (rules.TIKHONOV_INTEL_F - 1)]
        w_adv_a = [[32767] + [0] * (rules.TIKHONOV_AMD_F - 1), [-32767] + [0] * (rules.TIKHONOV_AMD_F - 1), [-32767] + [0] * (rules.TIKHONOV_AMD_F - 1)]
        adv_fm = rules.TikhonovFamilyModel(
            'fill', 9,
            ['fill_loop_avx2', 'fill_rep', 'fill_nt_avx2'],
            ['loop', 'rep', 'nt'],
            w_adv_i,
            {},
            rules.TIKHONOV_SEG_PEN,
            {'fill_loop_avx2': frozenset({'SSE42', 'AVX2'}), 'fill_rep': frozenset(), 'fill_nt_avx2': frozenset({'SSE42', 'AVX2'})},
            mode_weights_amd=w_adv_a,
        )
        fns_adv, cuts_adv = adv_fm.predict_regimes(hosts['bdw1'])
        self.assertEqual(fns_adv[0], 'fill_loop_avx2')
        self.assertGreaterEqual(cuts_adv[0], 1 << rules.TIKHONOV_REP_MIN_NOFSRM)
        self.assertNotIn('fill_nt_avx2', (adv_fm.predict(hosts['bdw1'], k) for k in range(9, 21)))
        # Without ERMS, fill_rep is blocked below k=17 even under adversarial weights.
        self.assertNotIn('fill_rep', (adv_fm.predict(no_erms, k) for k in range(9, rules.TIKHONOV_REP_MIN_NOERMS_FILL)))
        # With FSRM, rep is permitted at small k, while NT stays blocked at k <= l3_share_log2.
        fsrm_host = dict(hosts['bdw1'], bits=hosts['bdw1']['bits'] | {'FSRM'})
        self.assertEqual(adv_fm.predict(fsrm_host, 9), 'fill_rep')
        self.assertNotIn('fill_nt_avx2', (adv_fm.predict(fsrm_host, k) for k in range(9, 21)))
        # AMD fill NT is blocked while k <= l3 - 2 (1/4 CCD L3), and Zen 5 3D V-Cache blocks rep at 22..l3s.
        amd_bg = {'bits': frozenset({'SSE42', 'AVX2', 'ERMS', 'FSRM', 'AMD'}), 'l1_log2': 15, 'l2_log2': 20, 'l3_log2': 24, 'l3_share_log2': 20}
        self.assertNotIn('fill_nt_avx2', (adv_fm.predict(amd_bg, k) for k in range(9, 23)))
        z5_3dv = {'bits': frozenset({'SSE42', 'AVX2', 'ERMS', 'FSRM', 'AMD', 'ZEN5'}), 'l1_log2': 15, 'l2_log2': 20, 'l3_log2': 27, 'l3_share_log2': 23}
        self.assertEqual(adv_fm.predict(z5_3dv, 22), 'fill_loop_avx2')
        # Unknown non-Intel/non-AMD vendor selects the vendor-blind generic model branch.
        self.assertEqual(rules.tikhonov_vendor({'bits': frozenset({'SSE42', 'AVX2'})}), 'generic')
        self.assertEqual(rules.tikhonov_vendor({'bits': frozenset({'SSE42', 'AVX2', 'INTEL'})}), 'intel')
        self.assertEqual(rules.tikhonov_vendor({'bits': frozenset({'SSE42', 'AVX2', 'AMD'})}), 'amd')
        self.assertEqual(len(rules.tikhonov_mode_feat({'bits': frozenset(), 'l1_log2': 15, 'l2_log2': 18, 'l3_log2': 24, 'l3_share_log2': 20}, 12)), rules.TIKHONOV_INTEL_F)
        # AVX512 hard legal_mask gate on w_lo / w256 / w512 modes.
        chr_fm = rules.TikhonovFamilyModel(
            'chr', 7, ['chr_loop_avx2', 'chr_loop_evex', 'chr_loop_evex512'], ['w_lo', 'w256', 'w512'],
            [[1000] + [0] * (rules.TIKHONOV_INTEL_F - 1), [500] + [0] * (rules.TIKHONOV_INTEL_F - 1), [0] * rules.TIKHONOV_INTEL_F],
            {}, rules.TIKHONOV_SEG_PEN,
            {
                'chr_loop_avx2': frozenset({'SSE42', 'AVX2'}),
                'chr_loop_evex': frozenset({'SSE42', 'AVX2', 'AVX512'}),
                'chr_loop_evex512': frozenset({'SSE42', 'AVX2', 'AVX512'}),
            },
        )
        self.assertEqual(chr_fm.legal_mask(frozenset({'SSE42', 'AVX2'})), 1)
        self.assertEqual(chr_fm.legal_mask(frozenset({'SSE42', 'AVX2', 'AVX512'})), 6)

        # 3. Microarch features (ZEN5, HV, s_l3t) and monotonic FSRM in valid_cpu_bitsets().
        bsets = rules.valid_cpu_bitsets()
        self.assertTrue(any('ZEN5' in b for b in bsets))
        self.assertTrue(any('HV' in b for b in bsets))
        for b in bsets:
            if 'FSRS' in b or 'FZRM' in b:
                self.assertIn('FSRM', b)
            if 'ZEN5' in b:
                self.assertIn('AMD', b)
        h_z5 = {'bits': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS', 'FSRM', 'AMD', 'ZEN5', 'HV'}),
                'l1_log2': 16, 'l2_log2': 20, 'l3_log2': 25, 'l3_share_log2': 21}
        f_lo = rules.tikhonov_mode_feat(h_z5, 23)
        f_hi = rules.tikhonov_mode_feat(h_z5, 24)
        sb_a = 1 + len(rules.TIKHONOV_AMD_BITS)
        self.assertEqual(len(f_lo), rules.TIKHONOV_AMD_F)
        self.assertEqual(f_lo[1 + rules.TIKHONOV_AMD_BITS.index('ZEN5')], rules.TIKHONOV_FEAT_SCALE)
        self.assertEqual(f_lo[1 + rules.TIKHONOV_AMD_BITS.index('HV')], rules.TIKHONOV_FEAT_SCALE)
        self.assertEqual(f_lo[sb_a + 7], 0)  # s_l3t: k=23 < l3-1=24
        self.assertEqual(f_hi[sb_a + 7], rules.TIKHONOV_FEAT_SCALE)  # s_l3t: k=24 >= l3-1=24
        # L1d boundary features (s_l1m1, s_l1, ZEN5*s_l1m1) & AMD HV cache-freeze + Intel HV l3_sharing refinement.
        f_k14 = rules.tikhonov_mode_feat(h_z5, 14)
        f_k15 = rules.tikhonov_mode_feat(h_z5, 15)
        f_k16 = rules.tikhonov_mode_feat(h_z5, 16)
        self.assertEqual(f_k14[29:32], [0, 0, 0])
        self.assertEqual(f_k15[29:32], [rules.TIKHONOV_FEAT_SCALE, 0, rules.TIKHONOV_FEAT_SCALE])
        self.assertEqual(f_k16[29:32], [rules.TIKHONOV_FEAT_SCALE, rules.TIKHONOV_FEAT_SCALE, rules.TIKHONOV_FEAT_SCALE])
        d_rep = rules._mode_alpha_diag('amd', 'rep')
        d_nt = rules._mode_alpha_diag('amd', 'nt')
        for idx in (3, 24, 25, 26):
            self.assertEqual(d_rep[idx], rules.TIKHONOV_ALPHA_FREEZE)
            self.assertLess(d_nt[idx], rules.TIKHONOV_ALPHA_FREEZE)
        self.assertLess(d_rep[27], rules.TIKHONOV_ALPHA_FREEZE)
        self.assertLess(d_rep[28], rules.TIKHONOV_ALPHA_FREEZE)
        import objective
        self.assertEqual(objective.l3_share_kb_of(2048, 38400, 32, 1 << 31, is_intel=True), 2048)
        self.assertEqual(objective.l3_share_kb_of(2048, 38400, 32, 1 << 31, is_intel=False), 4800)

    def test_dual_mode_solver_and_max_lag_metrics(self):
        import objective
        import sigs as sigs_mod

        src = rules.Sources(DEV.parent)
        sigs_m = objective.load_kernel_sigs(DEV.parent)
        gl_sig = sigs_m['glibc_sig'] or ('f' * 64)
        gl_sym, gl_info = (next(iter(sorted(sigs_m['glibc'].items())))
                           if sigs_m['glibc'] else ('__glibc_stub', {'size': 64, 'sha256': 'e' * 64}))
        code_sig = sigs_mod.combine_code_sig(sigs_m['ours_sig'], gl_sig)
        wl_sig = 'd' * 64

        def make_run_text(facts, meta_extra, glibc_wins=()):
            bits = {name for name, val in src.bits.items() if facts & val}
            exp_map = src.expected_slots(bits)
            meta = {
                'format_ver': str(objective.FORMAT_VER),
                'ours_sig': sigs_m['ours_sig'],
                'glibc_sig': gl_sig,
                'code_sig': code_sig,
                'workload_sig': wl_sig,
                'started': '1700000000',
                'vendor': '0x756e6547:0x49656e69:0x6c65746e',
                'eax1': '0x000406f1',
                'ecx1': '0x7ffefbff',
                'ebx7': '0x021cbfbb',
                'ecx7': '0x00000000',
                'edx7': '0x9c000400',
                'eax7_1': '0x00000000',
                'eax1a': '0x00000000',
                'ecx81': '0x00000121',
                'eax821': '0x00000000',
                'l1d_kb': '32',
                'l2_kb': '256',
                'l3_kb': '16384',
                'l3_sharing': '16',
                'cache_flags': '0x2',
                'fsrm': '0',
                'fsrs': '0',
                'fzrm': '0',
                'l3_incl': '1',
            }
            meta.update(meta_extra)
            lines = ['H facts=0x%x config=avx2' % facts]
            lines += ['F key=%s value=%s' % (k, v) for k, v in meta.items()]
            for cfn, cinfo in sorted(sigs_m['cpuid'].items()):
                lines.append('K name=%s sym=%s size=%d sha=%s' % (cfn, cinfo['sym'], cinfo['size'], cinfo['sha256']))
            for c in sorted({c for sl, exp in exp_map.items() if sl not in src.params for c in exp}):
                if objective.is_glibc(c):
                    lines.append('K name=%s sym=%s size=%d sha=%s' % (c, gl_sym, gl_info['size'], gl_info['sha256']))
                else:
                    oi = sigs_m['ours'][c]
                    lines.append('K name=%s sym=%s size=%d sha=%s' % (c, oi['sym'], oi['size'], oi['sha256']))
            lines.append('V done bad=0')
            gl_set = set(glibc_wins)
            for slot, exp in sorted(exp_map.items()):
                cs = sorted(exp)
                lines.append('C slot=%s where=class cands=%s' % (slot, ','.join(cs)))
                if len(cs) < 2:
                    continue
                gl_c = next((c for c in cs if objective.is_glibc(c)), None)
                ours_cs = [c for c in cs if not objective.is_glibc(c)]
                canon = min(ours_cs, key=lambda c: rules.canonical_rank(c, bits, is_param=(slot in src.params), param_name=slot))
                if slot in gl_set and gl_c is not None:
                    # Make glibc the tournament leader beating every our kernel by 8% (tests WLS connectedness too!).
                    for c in ours_cs:
                        d = 80000 if c == canon else 90000
                        lines.append('T slot=%s where=class stage=1 cand=%s leader=%s runs=20 ratio_ppm=%d se_ppm=5000 verdict=slower' % (slot, c, gl_c, d))
                    lines.append('W slot=%s where=class winner=%s best=%s ties=- decided=%d challengers=%d' % (slot, gl_c, gl_c, len(ours_cs), len(ours_cs)))
                else:
                    for c in cs:
                        if c == canon:
                            continue
                        d = 60000 if objective.is_glibc(c) else 30000
                        lines.append('T slot=%s where=class stage=1 cand=%s leader=%s runs=20 ratio_ppm=%d se_ppm=5000 verdict=slower' % (slot, c, canon, d))
                    lines.append('W slot=%s where=class winner=%s best=%s ties=- decided=%d challengers=%d' % (slot, canon, canon, len(cs) - 1, len(cs) - 1))
            return '\n'.join(lines) + '\n'

        f_avx2 = src.bits['SSE42'] | src.bits['AVX2'] | src.bits['ERMS']
        f_zmm = src.bits['SSE42'] | src.bits['AVX2'] | src.bits['AVX512'] | src.bits['ZMM'] | src.bits['ERMS'] | src.bits['AMD']

        # Case 1: Our kernels beat glibc everywhere -> mode=all and mode=ours match with 0 diffs and 0% max_lcb.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'h-avx2.txt').write_text(make_run_text(f_avx2, {}))
            (p / 'h-zmm.txt').write_text(make_run_text(f_zmm, {'vendor': '0x68747541:0x69746e65:0x444d4163', 'eax1': '0x00a10f11', 'l1d_kb': '48', 'l2_kb': '1024', 'l3_incl': '0'}))
            gap_ok = rules.evaluate_fleet_gap(DEV.parent, fleet_dir=p)
            self.assertEqual(gap_ok['mode_diffs'], 0)
            self.assertEqual(gap_ok['glibc_picks'], 0)
            self.assertEqual(gap_ok['lag_slower'], 0)
            self.assertEqual(gap_ok['max_lcb'], 0.0)
            audit_txt = rules.audit_view(DEV.parent, fleet_dir=p)
            self.assertIn('FLEET MODE AGREEMENT: diffs=0/', audit_txt)
            self.assertIn('FLEET MAX LAG vs GLIBC:', audit_txt)
            self.assertIn('FLEET MAX SOLVER REGRET:', audit_txt)

        # Case 2: glibc beats us on copy_ob.9..23 and memcpy -> mode=all chooses glibc, mode=ours stays our kernels.
        gl_wins = ['memcpy'] + ['copy_ob.%d' % k for k in range(9, 24)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'h-avx2.txt').write_text(make_run_text(f_avx2, {}, glibc_wins=gl_wins))
            (p / 'h-zmm.txt').write_text(make_run_text(f_zmm, {'vendor': '0x68747541:0x69746e65:0x444d4163', 'eax1': '0x00a10f11', 'l1d_kb': '48', 'l2_kb': '1024', 'l3_incl': '0'}, glibc_wins=gl_wins))
            gap_bad = rules.evaluate_fleet_gap(DEV.parent, fleet_dir=p)
            self.assertGreater(gap_bad['mode_diffs'], 0)
            self.assertGreater(gap_bad['glibc_picks'], 0)
            self.assertGreater(gap_bad['max_lcb'], 5.0)
            self.assertEqual(gap_bad['model_all']['scalar']['memcpy'].predict(gap_bad['hosts']['h-avx2']), 'memcpy_glibc')
            self.assertEqual(gap_bad['model_all']['class']['copy_ob'].predict(gap_bad['hosts']['h-avx2'], 12), 'copy_ob_glibc')
            self.assertFalse(objective.is_glibc(gap_bad['model_ours']['scalar']['memcpy'].predict(gap_bad['hosts']['h-avx2'])))
            self.assertFalse(objective.is_glibc(gap_bad['model_ours']['class']['copy_ob'].predict(gap_bad['hosts']['h-avx2'], 12)))

        # Case 3: lab.cell_lag_stats suppresses noisy between-run swings and excludes rollups.
        m = {
            'geomean': [(5.0, 5.0, 0.1)],         # rollup -> excluded
            'copy_no': [(4.0, 4.0, 0.1)],         # rollup -> excluded
            'copy_no.9': [(10.0, 10.0, 0.5), (10.0, 10.0, 0.5)],
            'prim.strlen': [(18.0, 18.0, 0.5), (-10.0, -10.0, 0.5)],  # huge between-run noise -> NOT slower
            'fill.12': [(-5.0, -5.0, 0.5), (-5.0, -5.0, 0.5)],
        }
        st = lab.cell_lag_stats(m, z=2.0)
        self.assertEqual(st['total'], 3)
        self.assertEqual(st['slower'], 1)
        self.assertEqual(st['worst']['what'], 'copy_no.9')
        self.assertGreater(st['max_lcb'], 9.0)
        st_grid = lab.cell_lag_stats(m, z=2.0, kind='grid')
        self.assertEqual(st_grid['total'], 2)

    def test_stringzilla_baseline_candidates(self):
        import objective
        import rules

        self.assertTrue(objective.is_sz('copy_no_sz'))
        self.assertTrue(objective.is_external('copy_no_sz'))
        self.assertTrue(objective.is_external('copy_no_glibc'))
        self.assertFalse(objective.is_external('copy_no_loop_evex'))
        self.assertEqual(rules.kernel_mode('copy_no', 'copy_no_sz'), 'sz')

        src = rules.Sources(DEV.parent)
        sigs_m = objective.load_kernel_sigs(DEV.parent)
        f_avx2 = src.bits['SSE42'] | src.bits['AVX2'] | src.bits['ERMS']
        bits = {name for name, val in src.bits.items() if f_avx2 & val}
        exp_map = src.expected_slots(bits)
        gl_sym, gl_info = (next(iter(sigs_m['glibc'].items()))
                           if sigs_m['glibc'] else ('__glibc_stub', {'size': 64, 'sha256': 'e' * 64}))
        sz_sym, sz_info = (next(iter(sigs_m['sz'].items()))
                           if sigs_m.get('sz') else ('sz_b_copy_haswell', {'size': 64, 'sha256': 'f' * 64}))

        import sigs as sigs_mod
        gl_sig = sigs_m['glibc_sig'] or ('0' * 64)
        code_sig = sigs_mod.combine_code_sig(sigs_m['ours_sig'], gl_sig)

        lines = [
            'H facts=%#x config=avx2' % f_avx2,
            'F key=format_ver value=%d' % objective.FORMAT_VER,
            'F key=code_sig value=%s' % code_sig,
            'F key=ours_sig value=%s' % sigs_m['ours_sig'],
            'F key=glibc_sig value=%s' % gl_sig,
            'F key=sz_sig value=%s' % (sigs_m.get('sz_sig') or ('1' * 64)),
            'F key=workload_sig value=' + 'b' * 64,
            'F key=started value=1700000001',
            'F key=vendor value=0x756e6547:0x49656e69:0x6c65746e',
            'F key=eax1 value=0x000306c3',
            'F key=ecx1 value=0x7ffafbff',
            'F key=ebx7 value=0x00000229',
            'F key=ecx7 value=0x00000000',
            'F key=edx7 value=0x00000000',
            'F key=eax7_1 value=0x00000000',
            'F key=eax1a value=0x00000000',
            'F key=ecx81 value=0x00000021',
            'F key=eax821 value=0x00000000',
            'F key=l1d_kb value=32',
            'F key=l2_kb value=256',
            'F key=l3_kb value=8192',
            'F key=l3_sharing value=8',
            'F key=cache_flags value=0x2',
            'F key=fsrm value=0',
            'F key=fsrs value=0',
            'F key=fzrm value=0',
            'F key=l3_incl value=1',
            'V done bad=0',
        ]
        for cfn, cinfo in sorted(sigs_m['cpuid'].items()):
            lines.append('K name=%s sym=%s size=%d sha=%s' % (cfn, cinfo['sym'], cinfo['size'], cinfo['sha256']))
        emitted = set()
        for slot, cands in sorted(exp_map.items()):
            cs = list(sorted(cands))
            if slot in rules.SZ_SCALAR_SLOTS:
                cs.append(slot + objective.SZ_SUFFIX)
            elif '.' in slot and slot.split('.', 1)[0] in rules.SZ_FAMILIES:
                cs.append(slot.split('.', 1)[0] + objective.SZ_SUFFIX)
            lines.append('C slot=%s where=grid cands=%s' % (slot, ','.join(cs)))
            if slot not in src.params:
                for c in cs:
                    if c in emitted:
                        continue
                    emitted.add(c)
                    if objective.is_glibc(c):
                        lines.append('K name=%s sym=%s size=%d sha=%s' % (c, gl_sym, gl_info['size'], gl_info['sha256']))
                    elif objective.is_sz(c):
                        lines.append('K name=%s sym=%s size=%d sha=%s' % (c, sz_sym, sz_info['size'], sz_info['sha256']))
                    else:
                        oinfo = sigs_m['ours'][c]
                        lines.append('K name=%s sym=%s size=%d sha=%s' % (c, oinfo['sym'], oinfo['size'], oinfo['sha256']))
            if len(cs) < 2:
                continue
            ref = cs[0]
            lines.append('W slot=%s where=class winner=%s best=%s ties=- decided=%d challengers=%d' % (slot, ref, ref, len(cs) - 1, len(cs) - 1))
            for ch in cs[1:]:
                d = -50000 if objective.is_sz(ch) else (20000 if objective.is_glibc(ch) else 5000)
                lines.append('T slot=%s where=class stage=1 cand=%s leader=%s runs=20 ratio_ppm=%d se_ppm=500 verdict=slower' % (slot, ch, ref, d))

        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / 'sz-host.txt'
            rp.write_text('\n'.join(lines) + '\n')
            run = objective.Run(rp)
            errs = rules.validate_run(src, run, expected_sigs=sigs_m)
            self.assertEqual(errs, [])
            hosts, wls_ours, wls_all, vs_glibc = objective.machine_wls_full([run], src.bits, z=2.0)
            m = 'sz-host'
            # StringZilla must never enter wls_ours, even when faster than our kernels,
            # while remaining available in wls_all and vs_glibc for reporting/dashboards.
            self.assertNotIn('copy_no_sz', wls_ours[m]['copy_no.12'])
            self.assertNotIn('memcpy_sz', wls_ours[m]['memcpy'])
            self.assertIn('copy_no_sz', wls_all[m]['copy_no.12'])
            self.assertIn('copy_no_sz', vs_glibc[m]['copy_no.12'])
            self.assertIn('memcpy_sz', vs_glibc[m]['memcpy'])

    def test_must_tail_enforcement(self):
        from opt import codegen, module as opt_module, pipeline, source as opt_source

        def compile_sk(src_text):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 't.sk'
                p.write_text(src_text)
                m = opt_module.Module(p, 'sse2', {})
                pipeline.optimize(m)
                out = {}
                for fn in m.emitted():
                    mf, code, _ = codegen.compile_function(fn, 'sse2')
                    out[fn.name] = (mf, code)
                return out

        # Valid `tail` on both returning call and void tail call -> emits jmp ('tail'), never call.
        ok = compile_sk("""
@noinline
fn target(x: i32) -> i32:
    return x + 1

@noinline
fn sink(x: i32):
    y = x + 1

@export_c(good_ret)
fn good_ret(x: i32) -> i32:
    tail target(x)

@export_c(good_void)
fn good_void(x: i32):
    tail sink(x)
""")
        for name in ('good_ret', 'good_void'):
            kinds = [i.kind for b in ok[name][0].blocks for i in b.ins]
            self.assertIn('tail', kinds)
            self.assertNotIn('call', kinds)

        # `tail` to `inline` function must fail.
        with self.assertRaisesRegex(ValueError, 'inline'):
            compile_sk("""
inline helper(x: i32) -> i32:
    return x + 1

@export_c(bad_inline)
fn bad_inline(x: i32) -> i32:
    tail helper(x)
""")

        # `tail` with escaping stack slot cannot tail-jump -> must fail.
        with self.assertRaisesRegex(ValueError, 'escaping stack'):
            compile_sk("""
@noinline
fn take_ptr(p: *i32) -> i32:
    return p[0]

@export_c(bad_escape)
fn bad_escape(x: i32) -> i32:
    local = x
    tail take_ptr(&local)
""")

        # `tail` followed by another statement in void fn -> must fail.
        with self.assertRaisesRegex(ValueError, 'could not be lowered to tail jump'):
            compile_sk("""
@noinline
fn sink(x: i32):
    y = x + 1

@export_c(bad_after)
fn bad_after(x: i32):
    tail sink(x)
    sink(x + 1)
""")

        # `tail` on non-call expression or void callee in non-void fn -> syntax/type error.
        with self.assertRaisesRegex(opt_source.Error, 'tail requires a direct or indirect function call'):
            compile_sk("""
@export_c(bad_expr)
fn bad_expr(x: i32) -> i32:
    tail x + 1
""")

        with self.assertRaisesRegex(opt_source.Error, 'cannot (?:convert void to|unify i32 with void)'):
            compile_sk("""
@noinline
fn sink(x: i32):
    y = x + 1

@export_c(bad_nonvoid)
fn bad_nonvoid(x: i32) -> i32:
    tail sink(x)
""")

    def test_comptime(self):
        from opt import codegen, lang as opt_lang, mangle, module as opt_module, pipeline, source as opt_source

        # 1. when / else when / else (top-level + stmt), unroll for, const generic params, isa.*, defined(), pack4().
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'common.sk').write_text('')
            (tdir / 'demo.sk').write_text("""when W == 16:
    type Wide = pack4
else when W == 32:
    type Wide = pack2
else:
    type Wide = vec

inline add_scaled<const factor: usize, const add_bytes: bool>(x: usize) -> usize:
    acc = x * factor
    when add_bytes:
        acc += W
    else:
        acc += 4 * W
    return acc

kernel compute(x: usize) -> usize:
    acc = add_scaled<2, true>(x) + add_scaled<3, false>(x)
    when isa < avx2:
        # Untaken branch under evex can hold arbitrary invalid identifiers without failing.
        acc += 1
    else when isa == evex:
        acc += 10
    else:
        acc += nonexistent_on_evex
    unroll for off in (3, 2, 1):
        delta = off * 10
        acc += delta
    when defined(EXTRA):
        acc += 7
    return acc

when isa == evex:
    kernel pack_sum(p: *u8[128]) -> usize:
        v0 = load<v32>(p)
        v1 = load<v32>(p + 32)
        v2 = load<v32>(p + 64)
        v3 = load<v32>(p + 96)
        pk = pack4(v0, v1, v2, v3)
        out: usize = 0
        unroll for j in 0..4:
            if i = first(pk[j] == 0):
                out += j * 32 + i
        return out
""")
            m_evex = opt_module.Module(tdir, 'evex', {'EXTRA': '1'}, unit='evex')
            pipeline.optimize(m_evex)
            names = {mangle.logical_name(f.name) for f in m_evex.emitted()}
            self.assertIn('compute_evex', names)
            self.assertIn('pack_sum_evex', names)
            # Both comptime specializations inlined cleanly; zero runtime comptime_template decls leaked.
            for fn in m_evex.emitted():
                self.assertTrue(mangle.is_mangled(fn.name))
                mf, code, _ = codegen.compile_function(fn, 'evex')
                verify_codegen([('evex', 'evex', fn, False, 0, code, mf, ())])

            # Under sse2, pack_sum is skipped and isa < avx2 branch compiles cleanly (never typechecks else).
            m_sse2 = opt_module.Module(tdir, 'sse2', {}, unit='sse2')
            pipeline.optimize(m_sse2)
            names2 = {mangle.logical_name(f.name) for f in m_sse2.emitted()}
            self.assertIn('compute_sse2', names2)
            self.assertNotIn('pack_sum_sse2', names2)

        # 2. Lexical scope inside `when`: local declared inside `when` must NOT leak outside.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'scope.sk'
            p.write_text("""fn bad_leak(x: i32) -> i32:
    when isa == sse2:
        inner = x + 1
    return inner
""")
            with self.assertRaisesRegex(opt_source.Error, 'undeclared identifier inner'):
                opt_lang.parse_file(p, isa='sse2')

        # 3. Diagnostics: non-constant generic arg, non-inline generic fn, unknown isa attr, bad ISA comparison, removed pub.
        for name, src, pat in [
            ('bad_arg.sk', """inline f<const k: i32>(x: i32) -> i32:
    return x + k

fn g(x: i32) -> i32:
    return f<x>(x)
""", 'unknown compile-time identifier'),
            ('bad_noinline.sk', """fn f<const k: i32>() -> i32:
    return k
""", 'must be inline'),
            ('bad_attr.sk', """fn g() -> usize:
    return isa.NOPE
""", 'unknown isa attribute'),
            ('bad_cmp.sk', """fn g() -> i32:
    when isa + 1:
        return 1
    return 0
""", 'invalid ISA comparison'),
            ('bad_pub.sk', """pub fn g() -> i32:
    return 0
""", "unexpected token 'pub'"),
        ]:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / name
                p.write_text(src)
                with self.assertRaisesRegex(opt_source.Error, pat):
                    opt_lang.parse_file(p, isa='sse2')

    def test_isa_propagation_and_icf_dedup(self):
        from opt import codegen, library as opt_lib, mangle, module as opt_module, pipeline

        # 1. Virtual directory ISA unit + automatic ISA propagation & _SK mangling + fixed-point ICF dedup.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'common.sk').write_text('')
            (tdir / 'demo.sk').write_text("""@noinline
fn scan_helper(p: *u8) -> usize:
    where in_page(p, W):
        if i = first(load(p) == 0):
            return i
        return W

kernel demo(p: *u8) -> usize:
    tail scan_helper(p)

@kernel(demo)
fn demo_flags(p: *u8) -> usize:
    return scan_helper(p) + 1

kernel universal_inc(x: usize) -> usize:
    return x + 1

kernel twin_a(x: usize) -> usize:
    return x + 7

kernel twin_b(x: usize) -> usize:
    return x + 7

when isa.EVEX:
    kernel bcast128(lo: v16) -> usize:
        w = lo.broadcast256() | lo.widen256()
        if i = first(w == 0):
            return i
        return 32
""")
            # Virtual unit compiles directly from directory without any evex.sk file.
            m_evex = opt_module.Module(tdir, 'evex', {}, unit='evex')
            pipeline.optimize(m_evex)
            emitted_names = {mangle.logical_name(f.name) for f in m_evex.emitted()}
            self.assertIn('demo_evex', emitted_names)
            self.assertIn('demo_evex_flags', emitted_names)
            self.assertIn('scan_helper', emitted_names)
            self.assertIn('bcast128_evex', emitted_names)
            for f in m_evex.emitted():
                self.assertTrue(mangle.is_mangled(f.name))
                self.assertIsNotNone(mangle.demangle(f.name))

            # EVEX broadcast128 + widen_undef must stay strictly in high-bank %ymm16..31.
            bcast_fn = next(f for f in m_evex.functions.values() if mangle.logical_name(f.name) == 'bcast128_evex')
            bmf, bcode, _ = codegen.compile_function(bcast_fn, 'evex')
            verify_codegen([('evex', 'evex', bcast_fn, False, 0, bcode, bmf, ())])

            # Fixed-point dedup across all 5 ISA units:
            # - universal_inc folds identically across all 5 ISAs -> single universal mangled symbol (isa=None) in sse2.
            # - demo & demo_flags: sse42 matches sse2 and is dropped; avx2/evex/evex512 stay distinct.
            # - twin_a & twin_b have distinct base names -> neither is dropped by dedup_isa_modules.
            mods, info = opt_lib.dedup_isa_modules(tdir)
            univ_logical = {mangle.logical_name(k): mangle.logical_name(v) for k, v in info['universal'].items()}
            self.assertEqual(univ_logical.get('universal_inc_sse2'), 'universal_inc')
            exported = {
                u: {mangle.logical_name(f.name) for f in m.functions.values() if not f.attrs.get('static')}
                for u, m in mods.items()
            }
            self.assertIn('universal_inc', exported['sse2'])
            for u in ('sse42', 'avx2', 'evex', 'evex512'):
                self.assertNotIn('universal_inc_' + u, exported[u])
                self.assertNotIn('universal_inc', exported[u])
            self.assertIn('demo_sse2', exported['sse2'])
            self.assertNotIn('demo_sse42', exported['sse42'])
            self.assertIn('demo_avx2', exported['avx2'])
            self.assertIn('demo_evex', exported['evex'])
            self.assertIn('demo_evex512', exported['evex512'])
            self.assertIn('demo_evex_flags', exported['evex'])
            self.assertNotIn('demo_sse42_flags', exported['sse42'])
            # Distinct base names remain intact as universal symbols in sse2.
            self.assertIn('twin_a', exported['sse2'])
            self.assertIn('twin_b', exported['sse2'])

        # 2. text_symbols must prefer canonical global/kernel/non-bundle/non-jcc names on ICF-aliased addresses.
        fake_readelf = '\n'.join([
            '   1: 0000000000001000    64 FUNC    LOCAL  DEFAULT    1 _SKN6strcat6strcatIKA4sse2EEPhPKh',
            '   2: 0000000000001000    64 FUNC    LOCAL  DEFAULT    1 _SKN6strcat6strcatIKA4sse2JEEPhPKh',
            '   3: 0000000000001000    64 FUNC    LOCAL  DEFAULT    1 _SKN6strcat16simd_strcat_longIA7evex512JEEPhPKh',
            '   4: 0000000000001000    64 FUNC    LOCAL  DEFAULT    1 _SKN6strcat16simd_strcat_longIA7evex512EEPhPKh',
            '   5: 0000000000002000    32 FUNC    LOCAL  DEFAULT    1 _SKN6strspn8strspn_2IKA7evex512JEEPKhPKhhh',
            '   6: 0000000000002000    32 FUNC    LOCAL  DEFAULT    1 _SKN6strspn8strspn_2IKA7evex512EEPKhPKhhh',
            '   7: 0000000000003000    16 FUNC    LOCAL  DEFAULT    1 _SKN6memcpy11alias_localEv',
            '   8: 0000000000003000    16 FUNC    GLOBAL DEFAULT    1 str_memcpy',
        ])
        with patch.object(lab.subprocess, 'run', return_value=SimpleNamespace(stdout=fake_readelf)):
            syms = lab.text_symbols(Path('fake.o'))
        self.assertEqual(syms[0x1000], 'strcat_sse2')
        self.assertEqual(syms[0x2000], 'strspn_2_evex512')
        self.assertEqual(syms[0x3000], 'str_memcpy')

    def test_comptime_type_and_algebra(self):
        from opt import codegen, lang as opt_lang, module as opt_module, pipeline, source as opt_source

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'common.sk').write_text("""inline copy_pair<T>(d: *mut u8[n], s: *u8[n], n: usize):
    where n >= T.BYTES:
        h = load<T>(s)
        t = load<T>(s + n - T.BYTES)
        store(d, h)
        store(d + n - T.BYTES, t)

inline load_p4<const aligned: bool>(p: *u8) -> pack4:
    when aligned:
        where aligned(p, W):
            return load_aligned<pack4>(p)
    else:
        where in_page(p, 4 * W):
            return load<pack4>(p)

inline low_m<T>(n: usize) -> mask<T.BYTES>:
    return T.MASK_ALL.keep_low(n)

inline type_tag<T>() -> usize:
    when T == v32:
        return 32
    else when T == v64:
        return 64
    else:
        return T.BYTES
""")
            (tdir / 'alg.sk').write_text("""kernel demo_copy(d: *mut u8, s: *u8, n: usize) -> usize:
    copy_pair<u64>(d, s, min(n, 16usize))
    copy_pair<vec>(d, s, max(n, W))
    return type_tag<vec>() + type_tag<u32>()

kernel demo_pack(a: *u8, b: *u8, c: i8) -> usize:
    when isa < evex:
        eq_ab = load_p4<true>(a).eq(load_p4<false>(b))
        eq_c = load_p4<true>(a).eq(splat(c))
        ma = eq_ab.and_reduce()
        mo = eq_c.or_reduce()
        if i = first((ma == mo).clear()):
            return i
    else:
        x = load_p4<true>(a) ^ load_p4<false>(b)
        ma = x.or_reduce()
        mo = x.min_reduce()
        if i = first((ma == mo).clear()):
            return i
        when isa == evex512:
            k = low_m<v64>(17)
            return usize(k.bits())
    return 0
""")
            for isa in ('sse2', 'avx2', 'evex512'):
                m = opt_module.Module(tdir, isa, {}, unit=isa)
                pipeline.optimize(m)
                for fn in m.emitted():
                    mf, code, _ = codegen.compile_function(fn, isa)
                    verify_codegen([(isa, isa, fn, False, 0, code, mf, ())])

        # Type comparison error diagnostic: < on types must fail cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad_ty_cmp.sk'
            p.write_text("""inline f<T>() -> usize:
    when T < v32:
        return 1
    return 0

fn g() -> usize:
    return f<v16>()
""")
            with self.assertRaisesRegex(opt_source.Error, 'invalid type comparison'):
                opt_lang.parse_file(p, isa='sse2')

    def test_export_c_module_visibility_and_sk_mangling(self):
        from opt import ctype as T, library as opt_lib, mangle, module as opt_module, pipeline

        # 1. Lossless _SK mangle <-> demangle round-trip for data, baseline fns, ISA kernels, bundle/JCC/variant clones.
        data_sym = mangle.mangle_data('strtok', 'strtok_last')
        self.assertEqual(data_sym, '_SKN6strtok11strtok_lastE')
        dm = mangle.demangle(data_sym)
        self.assertEqual((dm.module, dm.name, dm.is_fn, dm.logical(), dm.pretty()),
                         ('strtok', 'strtok_last', False, 'strtok_last', 'strtok::strtok_last'))

        fn_sym = mangle.mangle_fn('memcpy', 'copy_no_loop',
                                  [T.pointer(T.UCHAR), T.pointer(T.UCHAR.qualify('const')), T.ULONG],
                                  kernel=True, isa='avx2')
        self.assertEqual(fn_sym, '_SKN6memcpy12copy_no_loopIKA4avx2EEPhPKhm')
        jcc_sym = mangle.with_variant(fn_sym, jcc=True)
        self.assertEqual(mangle.logical_name(jcc_sym), 'jcc.copy_no_loop_avx2')
        bun_sym = mangle.with_variant(fn_sym, bundle='avx2_jcc', jcc=True)
        self.assertEqual(mangle.logical_name(bun_sym), 'avx2_jcc.copy_no_loop_avx2_jcc')
        self.assertEqual(mangle.demangle(bun_sym).format(), bun_sym)
        var_sym = mangle.with_variant(bun_sym, variant='p16')
        self.assertEqual(mangle.logical_name(var_sym), 'avx2_jcc.copy_no_loop_avx2_jcc__v__p16')
        self.assertEqual(mangle.demangle(var_sym).format(), var_sym)
        self.assertIsNone(mangle.demangle('str_memcpy'))
        self.assertIsNone(mangle.demangle('_SKbroken'))

        # 2. Module-wide default visibility (no pub), @export_c(name[, GUARD]), @kernel, lazy globals, _SK mangling.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'common.sk').write_text('')
            (tdir / 'configs.sk').write_text('')
            (tdir / 'base.sk').write_text("""@export_c(str_base)
fn str_base(x: usize) -> usize:
    return x + 1

@export_c(str_test_only, STR_TEST)
fn str_test_only(x: usize) -> usize:
    return x + 9
""")
            (tdir / 'foo.sk').write_text("""kernel kern(x: usize) -> usize:
    return x + 2

@noinline
fn cross_file_helper(x: usize) -> usize:
    return str_base(x) + 3

@export_c(str_wrap)
fn str_wrap(x: usize) -> usize:
    return cross_file_helper(x) + str_test_only(x)
""")
            (tdir / 'tok.sk').write_text("""var tok_state: usize

@export_c(str_tok_demo)
fn str_tok_demo(x: usize) -> usize:
    tok_state = cross_file_helper(x)
    return tok_state
""")
            # ISA units compile @kernel only; @export_c and baseline helpers/globals stay out.
            isa_mods, _ = opt_lib.dedup_isa_modules(tdir)
            for u, m in isa_mods.items():
                self.assertNotIn('str_wrap', m.functions)
                self.assertNotIn('str_tok_demo', m.functions)
                self.assertEqual(len(m.data.sections), 0)
            self.assertEqual({mangle.logical_name(k) for k in isa_mods['sse2'].functions}, {'kern'})
            self.assertTrue(all(mangle.is_mangled(k) for k in isa_mods['sse2'].functions))

            # Root unit without STR_TEST: str_test_only is internal & _SK-mangled; cross-file helper works without pub.
            m_root = opt_module.Module(tdir, 'sse2', {}, unit='root')
            pipeline.optimize(m_root)
            exported_fns = {f.name for f in m_root.functions.values() if not f.attrs.get('static')}
            local_fns = {f.name for f in m_root.functions.values() if f.attrs.get('static')}
            self.assertEqual(exported_fns, {'str_base', 'str_wrap', 'str_tok_demo'})
            self.assertEqual({mangle.logical_name(n) for n in local_fns}, {'cross_file_helper', 'str_test_only'})
            self.assertTrue(all(mangle.is_mangled(n) for n in local_fns))
            data_syms = {s.name for s in m_root.data.symbols if s.type == 'STT_OBJECT'}
            self.assertEqual(data_syms, {'_SKN3tok9tok_stateE'})

            # Root unit WITH STR_TEST: str_test_only becomes unmangled C export.
            m_test = opt_module.Module(tdir, 'sse2', {'STR_TEST': '1'}, unit='root')
            pipeline.optimize(m_test)
            exported_test = {f.name for f in m_test.functions.values() if not f.attrs.get('static')}
            self.assertEqual(exported_test, {'str_base', 'str_wrap', 'str_tok_demo', 'str_test_only'})

    def test_v2_capabilities_and_step_loops(self):
        from opt import lang as opt_lang, module as opt_module, pipeline, source as opt_source

        # 1. Valid v2 capability-checked kernel using step, first(), ?i32 option, span, and cstr.
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'ok.sk').write_text("""inline align_down(p: *void, a: usize) -> *u8:
    return (*u8)(usize(p) & ~(a - 1))

inline maybe_diff(a: *u8[n], b: *u8[n], n: usize) -> ?i32:
    where n >= 16:
        if i = first(load<v16>(a) != load<v16>(b)):
            return some(i32(a[i]) - i32(b[i]))
        return none

kernel scan_demo(s: cstr) -> usize:
    a = align_down(s, W)
    if i = first((load_aligned(a) == 0) >> (s - a)):
        return i
    a += W
    until aligned(a, 4 * W):
        step a += W:
            if i = first(load_aligned(a) == 0):
                return (a - s) + i
    loop:
        step a += 4 * W:
            g = load_aligned<pack4>(a)
            if i = first(g == 0):
                return (a - s) + i

@export_c(do_step_demo)
fn do_step_demo(p: *u8[n], n: usize) -> usize:
    where n >= 16:
        q = p
        rem = n / 16
        acc: usize = 0
        if rem:
            do:
                step q += 16, rem -= 1:
                    acc += usize(q[0])
            while rem
        return acc

@export_c(contract_where_demo)
fn contract_where_demo(d: *mut u8[n], s: *u8[n], n: usize):
    where nonoverlap(d, s), aligned(d, 32), n >= 32:
        store_aligned(d, load<v32>(s))

@export_c(scoped_where_demo)
fn scoped_where_demo(p: *u8) -> usize:
    res: usize = 0
    where in_page(p, 32):
        res = (load<v32>(p) == 0).first()
    return res

@export_c(use_opt)
fn use_opt(a: *u8[n], b: *u8[n], n: usize) -> i32:
    if n >= 16:
        if d = maybe_diff(a, b, n):
            return d
    return 0

@export_c(ptr_diff_signed)
fn ptr_diff_signed(a: *u8, b: *u8) -> bool:
    return (a - b) >= 15
""")
            m = opt_module.Module(tdir, 'avx2', {}, unit='avx2')
            pipeline.optimize(m)
            self.assertTrue(len(m.emitted()) >= 1)
            # Pointer difference must remain signed (ptrdiff_t / isize), emitting `sge` rather than `uge`.
            m_root = opt_module.Module(tdir, 'avx2', {}, unit='root')
            pipeline.optimize(m_root)
            pdiff_fn = next(f for f in m_root.functions.values() if f.name == 'ptr_diff_signed')
            preds = [o.attrs.get('pred') for b in pdiff_fn.blocks for o in b.ops if o.kind == 'icmp']
            self.assertEqual(preds, ['sge'])
            # Sole-block `where` lifts disjoint & param alignment into the function contract.
            cw_fn = next(f for f in m_root.functions.values() if f.name == 'contract_where_demo')
            self.assertIn((0, 1), cw_fn.attrs.get('disjoint', ()))
            self.assertEqual(cw_fn.params[0].op.attrs.get('align'), 32)

        # 2. Strict compile-time rejections for every capability violation.
        neg_cases = [
            ('readonly_write', 'fn f(p: *u8):\n    p[0] = 1\n', 'modifiable lvalue'),
            ('nullable_index', 'fn f(p: ?*u8) -> u8:\n    return p[0]\n', 'nullable pointer'),
            ('unaligned_load', 'fn f(p: *u8[64]) -> usize:\n    return (load_aligned(p) == 0).first()\n', 'load_aligned requires'),
            ('unaligned_stream', 'fn f(p: *mut u8[64]):\n    stream(p, zero())\n', 'aligned/stream store requires'),
            ('unguarded_load', 'fn f(p: *u8) -> usize:\n    return (load(p) == 0).first()\n', 'unaligned load of'),
            ('oob_span_write', 'fn f(p: *mut u8[n], n: usize):\n    p[n] = 0\n', 'within buffer span'),
            ('mutate_step_var', 'fn f(p: *u8[64]) -> usize:\n    a = p\n    unroll for _ in 0..2:\n        step a += 16:\n            a += 1\n    return a - p\n', 'step variable'),
            ('mutate_do_step_var', 'fn f(n: usize) -> usize:\n    i = n\n    do:\n        step i -= 1:\n            i = 0\n    while i\n    return i\n', 'step variable'),
            ('step_outside_loop', 'fn f(x: usize) -> usize:\n    i = x\n    step i += 1:\n        i = x\n    return i\n', 'sole block of a loop'),
            ('step_sibling_before', 'fn f(n: usize) -> usize:\n    i: usize = 0\n    while i < n:\n        x = i\n        step i += 1:\n            y = x\n    return i\n', 'sole block of a loop'),
            ('step_sibling_after', 'fn f(n: usize) -> usize:\n    i: usize = 0\n    while i < n:\n        step i += 1:\n            x = i\n        y = i\n    return i\n', 'sole block of a loop'),
            ('where_no_leak', 'fn f(p: *u8) -> usize:\n    r: usize = 0\n    where in_page(p, 32):\n        r = (load<v32>(p) == 0).first()\n    return r + (load<v32>(p) == 0).first()\n', 'unaligned load of'),
            ('where_aligned_no_leak', 'fn f(p: *u8) -> usize:\n    r: usize = 0\n    where aligned(p, 32):\n        r = (load_aligned<v32>(p) == 0).first()\n    return r + (load_aligned<v32>(p) == 0).first()\n', 'load_aligned requires'),
            ('where_outer_mut_invalidates', 'inline in_page(p: *void, n: usize) -> bool:\n    return (u32(usize(p)) & 4095) <= u32(4096 - n)\nfn f(p: *u8, q: *u8) -> usize:\n    r = p\n    if in_page(r, 32):\n        where in_page(q, 32):\n            r += 16\n        return (load<v32>(r) == 0).first()\n    return 0\n', 'unaligned load of'),
            ('assume_removed', 'fn f(p: *u8) -> usize:\n    assume(in_page(p, 32))\n    return (load<v32>(p) == 0).first()\n', 'undeclared identifier assume'),
            ('cstr_skip_nul', 'inline in_page(p: *void, n: usize) -> bool:\n    return (u32(usize(p)) & 4095) <= u32(4096 - n)\nfn f(s: cstr) -> usize:\n    if in_page(s, 64):\n        return (load(s + 16) == 0).first()\n    return 0\n', 'proven live position'),
            ('tabs_rejected', 'fn f() -> i32:\n\treturn 0\n', 'tabs are not allowed'),
        ]
        for case, src, pat in neg_cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / (case + '.sk')
                p.write_text(src)
                with self.assertRaisesRegex(opt_source.Error, pat):
                    opt_lang.parse_file(p, isa='avx2')

    def test_hindley_milner_inference(self):
        from opt import lang as opt_lang, module as opt_module, pipeline, source as opt_source

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / 'hm.sk').write_text("""inline id(x):
    return x

inline pick_min(a, b):
    return select(a < b, a, b)

@noinline
fn write_i64(out: *mut i64, v: i64):
    *out = v

@export_c(hm_pair_ret)
fn hm_pair_ret(flag: bool) -> (usize, usize):
    a = 0
    b = 1
    if a < b and flag:
        a += 2
    return (a, b)

@export_c(hm_addr_infer)
fn hm_addr_infer(n: u32) -> i64:
    acc = 0
    for i in 0..n:
        tmp = 0
        write_i64(&tmp, i64(i))
        acc += tmp
    return acc

@export_c(hm_swapped_var)
fn hm_swapped_var(p: *u8, flag: bool) -> u32:
    where in_page(p, 16):
        var x
        if flag:
            x = zero()
        else:
            x = load<v16>(p)
        return x.movemask()

@export_c(hm_bidir_mask)
fn hm_bidir_mask(p: *u8) -> mask<16>:
    where in_page(p, 16):
        return load(p) == 0

@export_c(hm_ret_tuple_load)
fn hm_ret_tuple_load(p: *u8) -> (v16, usize):
    where in_page(p, 16):
        return (load(p), 16)

@export_c(hm_poly_inline)
fn hm_poly_inline(a: u32, b: u32, x: usize, y: usize, p: *u8) -> usize:
    u = pick_min(a, b)
    v = pick_min(x, y)
    q = id(p)
    return usize(u) + id(v) + usize(q[0])

@export_c(hm_shift64)
fn hm_shift64(m: u64, k: usize) -> u64:
    return m | (1 << k) | (1 << 63)
""")
            m_root = opt_module.Module(tdir, 'avx2', {}, unit='root')
            pipeline.optimize(m_root)
            # 1. `a = 0; b = 1; a < b; return (a, b)` must infer 64-bit unsigned `ult` (NOT 32-bit `slt`).
            pair_fn = next(f for f in m_root.functions.values() if f.name == 'hm_pair_ret')
            self.assertEqual(pair_fn.ret_ty.bits, 64)
            # 2. `load(p) == 0` returning `mask<16>` under avx2 (W=32) must infer a 16-byte vector load!
            bm_fn = next(f for f in m_root.functions.values() if f.name == 'hm_bidir_mask')
            load_widths = [o.ty.bits for b in bm_fn.blocks for o in b.ops if o.kind == 'load']
            self.assertEqual(load_widths, [128])
            # 3. `var x; if flag: x = zero() else: x = load<v16>(p)` under avx2 must infer 128-bit load & movemask!
            sw_fn = next(f for f in m_root.functions.values() if f.name == 'hm_swapped_var')
            sw_loads = [o.ty.bits for b in sw_fn.blocks for o in b.ops if o.kind == 'load']
            self.assertEqual(sw_loads, [128])

        neg_hm = [
            ('unconstrained_var', 'fn f() -> i32:\n    var x\n    return 0\n', 'cannot infer type of variable'),
            ('branch_mismatch', 'fn f(p: *u8, c: bool) -> u32:\n    where in_page(p, 32):\n        var x\n        if c:\n            x = load<v16>(p)\n        else:\n            x = load<v32>(p)\n        return x.movemask()\n', 'cannot unify v128 with v256'),
            ('invariant_ptr_mismatch', 'fn g1(p: *mut i64):\n    *p = 1\nfn g2(p: *mut u32):\n    *p = 1\nfn f():\n    x = 0\n    g1(&x)\n    g2(&x)\n', 'cannot unify i64 with u32'),
            ('occurs_check', 'fn f():\n    var p\n    p = &p\n', 'infinite recursive type'),
            ('const_to_mut_ptr', 'fn g(p: *mut u8):\n    *p = 0\nfn f(p: *u8):\n    g(p)\n', 'read-only pointer'),
        ]
        for case, src, pat in neg_hm:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / (case + '.sk')
                p.write_text(src)
                with self.assertRaisesRegex(opt_source.Error, pat):
                    opt_lang.parse_file(p, isa='avx2')

    def test_block_expressions(self):
        from opt import lang as opt_lang, module as opt_module, pipeline, source as opt_source

        src = """inline abs_diff(a, b):
    if a >= b:
        return a - b
    return b - a

inline make_pair(p: *u8) -> (v16, usize):
    where in_page(p, 16):
        return (load(p), 16)

@export_c(blk_hm_if)
fn blk_hm_if(p: *u8, flag: bool) -> u32:
    where in_page(p, 16):
        x = block:
            if flag:
                break zero()
            break load<v16>(p)
        return x.movemask()

@export_c(blk_pat_diverge)
fn blk_pat_diverge(src: ?*mut u8, last: *mut ?*mut u8) -> u8:
    s = block:
        if p = src:
            break p
        if p = *last:
            break p
        return 0
    return *s

@export_c(blk_when_and_tuple)
fn blk_when_and_tuple(a: *u8, b: *u8, flag: bool) -> usize:
    where in_page(a, 64), in_page(b, 64):
        m = block when isa.EVEX:
            break load(a) != load(b)
        else:
            break (load(a) == load(b)).clear()
        v, tag = block when isa.EVEX:
            break (zero<v16>(), 1)
        else:
            break (splat<v16>(1), 0)
        x = usize(tag)
        y: usize = block if flag:
            break 10
        else:
            break 20
        x, y = block:
            if flag:
                break (y, x)
            break (x, y)
        v2, _ = block:
            if flag:
                break make_pair(a)
            break (v, 0)
        x = block if flag:
            break x + 1
        else:
            break x + 2
        return usize(m.any()) + x + y + usize(v2.movemask()) + abs_diff(x, y)

@export_c(blk_where_expr)
fn blk_where_expr(p: *u8, q: *u8) -> u32:
    v = block where span(p, 16):
        break load<v16>(p)
    m = block where in_page(p, 16), in_page(q, 16):
        break (load<v16>(p).eq(load<v16>(q))).movemask()
    return v.movemask() ^ m

@export_c(blk_opt)
fn blk_opt(x: u32, flag: bool) -> ?u32:
    r: ?u32 = block:
        if flag:
            break x
        break none
    return r

@export_c(blk_opt2)
fn blk_opt2(x: u32, flag: bool) -> ?u32:
    r: ?u32 = block:
        if flag:
            break none
        break some(x)
    return r

@export_c(blk_nested)
fn blk_nested(p: *u8, a: bool, b: bool) -> u32:
    v = block:
        if a:
            if b:
                where span(p, 16):
                    break load<v16>(p)
            break zero()
        break splat<v16>(1)
    return v.movemask()
"""
        for isa in ('avx2', 'evex512'):
            with self.subTest(isa=isa), tempfile.TemporaryDirectory() as tmp:
                tdir = Path(tmp)
                (tdir / 'blk.sk').write_text(src)
                m_root = opt_module.Module(tdir, isa, {}, unit='root')
                pipeline.optimize(m_root)
                hm_fn = next(f for f in m_root.functions.values() if f.name == 'blk_hm_if')
                loads = [o.ty.bits for b in hm_fn.blocks for o in b.ops if o.kind == 'load']
                self.assertEqual(loads, [128])
                nst_fn = next(f for f in m_root.functions.values() if f.name == 'blk_nested')
                n_loads = [o.ty.bits for b in nst_fn.blocks for o in b.ops if o.kind == 'load']
                self.assertEqual(n_loads, [128])

        neg_blk = [
            ('if_expr_removed', 'fn f(c: bool) -> i32:\n    x = if c:\n        1\n    else:\n        2\n    return x\n', 'cannot be used as an expression'),
            ('when_expr_removed', 'fn f() -> i32:\n    x = when isa.EVEX:\n        1\n    else:\n        2\n    return x\n', 'cannot be used as an expression'),
            ('where_expr_removed', 'fn f(p: *u8) -> u32:\n    v = where in_page(p, 16):\n        load<v16>(p)\n    return v.movemask()\n', 'cannot be used as an expression'),
            ('return_if_removed', 'fn f(c: bool) -> i32:\n    return if c:\n        1\n    else:\n        2\n', 'cannot be used as an expression'),
            ('return_block_removed', 'fn f() -> i32:\n    return block:\n        break 1\n', 'cannot be used as an expression'),
            ('stmt_block_needs_label', 'fn f() -> i32:\n    block:\n        return 1\n', 'statement block requires a label'),
            ('missing_break_fallthrough', 'fn f(c: bool) -> i32:\n    x = block:\n        if c:\n            break 1\n    return x\n', 'must exit via break or diverge'),
            ('implicit_tail_rejected', 'fn f(c: bool) -> i32:\n    x = block:\n        if c:\n            break 1\n        2\n    return x\n', 'must exit via break or diverge'),
            ('empty_when_block', 'fn f() -> i32:\n    x = block when isa == sse2:\n        break 1\n    return x\n', 'must exit via break or diverge'),
            ('no_break_all_return', 'fn f() -> i32:\n    x = block:\n        return 1\n    return x\n', 'must break with a value on at least one path'),
            ('bare_break_rejected', 'fn f(c: bool) -> i32:\n    loop:\n        if c:\n            break\n    return 0\n', 'break requires a block label or value'),
            ('continue_removed', 'fn f(n: u32) -> u32:\n    for i in 0..n:\n        if i == 1:\n            continue\n    return 0\n', 'undeclared identifier continue'),
            ('void_break', 'fn g():\n    return\nfn f() -> i32:\n    x = block:\n        break g()\n    return x\n', 'yield a value'),
            ('assign_break', 'fn f() -> i32:\n    y = 0\n    x = block:\n        break y = 1\n    return x\n', 'cannot end with an assignment'),
            ('branch_type_mismatch', 'fn f(p: *u8, c: bool) -> u32:\n    where in_page(p, 32):\n        x = block:\n            if c:\n                break load<v16>(p)\n            break load<v32>(p)\n        return x.movemask()\n', 'cannot unify v128 with v256'),
            ('where_no_leak', 'fn f(q: *u8) -> u32:\n    p = block where in_page(q, 32):\n        break q\n    return load<v32>(p).movemask()\n', 'page|span|aligned|unaligned|bounds'),
            ('step_frozen_reassign', 'fn f(n: usize) -> usize:\n    i = 0\n    while i < n step i += 1:\n        i = block if n > 1:\n            break 2\n        else:\n            break 3\n    return i\n', 'step variable.*cannot be modified'),
            ('elif_removed', 'fn f(x: i32) -> i32:\n    if x == 1:\n        return 1\n    elif x == 2:\n        return 2\n    return 0\n', 'undeclared identifier elif'),
            ('no_single_line_colon', 'fn f(x: i32) -> i32:\n    if x == 1: return 1\n    return 0\n', 'expected newline'),
            ('no_single_line_return', 'fn f(x: i32) -> i32:\n    if x == 1 return 1\n    return 0\n', "expected ':' or chained block"),
        ]
        for case, bad_src, pat in neg_blk:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / (case + '.sk')
                p.write_text(bad_src)
                with self.assertRaisesRegex(opt_source.Error, pat):
                    opt_lang.parse_file(p, isa='avx2')

        # Positive chained-header cases: fn..where, while..step..where, when..fn, when false if..else, else if/when.
        chain_src = """when isa == avx2 fn chain_top(p: *u8[n], n: usize) -> usize where n >= 32:
    a = p
    end = p + n
    while a + 32 <= end step a += 32 where in_page(a, 32):
        v = load<v32>(a)
        if v.movemask():
            return a - p
    when false if n > 0:
        return nonexistent_sym
    else:
        return nonexistent_sym2
    when false where in_page(p, 16):
        return nonexistent_sym3
    else:
        return n
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'chain.sk'
            p.write_text(chain_src)
            m_chain = opt_module.Module(p, 'avx2', {})
            pipeline.optimize(m_chain)
            self.assertTrue(any('chain_top' in fn.name for fn in m_chain.functions.values()))

    def test_frontend_and_caps_cleanup_regressions(self):
        from opt import lang as opt_lang, source as opt_source

        # 1. @export_c("custom_name") string literal must not crash literal().
        exp_src = """@export_c("custom_c_sym")
export fn my_fn(x: u32) -> u32:
    return x + 1
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'exp.sk'
            p.write_text(exp_src)
            tu = opt_lang.parse_file(p, isa='sse2')
            fn = next(d for d in tu.functions if d.name == 'custom_c_sym')
            self.assertEqual(fn.attrs['export_c'], ('custom_c_sym', None))

        # 2. Positive cases: constant-stride loop preserves alignment, in-range const & u8 |= u8 allowed.
        align_helper = 'inline align_down(p: *u8, a: usize) -> *u8:\n    return (*u8)(usize(p) & ~(a - 1))\n'
        ok_src = align_helper + """fn ok_cases(s: *u8, n: usize) -> u8:
    a = align_down(s, 16)
    acc: u8 = 255
    b: u8 = 1
    acc |= b
    cnt: u32 = u32(n)
    block done while cnt > 0:
        v = load_aligned<v16>(a)
        a += 16
        cnt -= 1
        if v.movemask():
            break done
    return acc
"""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'ok.sk'
            p.write_text(ok_src)
            tu = opt_lang.parse_file(p, isa='sse2')
            self.assertTrue(any('ok_cases' in d.name for d in tu.functions))

        # 3. Negative cases for caps.py and implicit narrowing integer conversions.
        neg_cases = [
            ('nullable_plus_zero',
             'fn f(p: ?*u8) -> u8:\n    q = p + 0\n    return *q\n',
             'nullable pointer'),
            ('address_in_where_invalidates',
             align_helper + 'fn touch(pp: *mut *u8):\n    return\nfn f(s: *u8) -> u32:\n    a = align_down(s, 16)\n    where in_page(a, 16):\n        touch(&a)\n    return load_aligned<v16>(a).movemask()\n',
             'load_aligned requires 16-byte alignment'),
            ('while_unaligned_stride_invalidates',
             align_helper + 'fn f(s: *u8, n: usize) -> u32:\n    a = align_down(s, 16)\n    i = n\n    while i > 0:\n        v = load_aligned<v16>(a)\n        a += 1\n        i -= 1\n        if v.movemask():\n            return 1\n    return 0\n',
             'load_aligned requires 16-byte alignment'),
            ('while_post_loop_invalidated',
             align_helper + 'fn f(s: *u8, n: usize) -> u32:\n    a = align_down(s, 16)\n    i = n\n    while i > 0:\n        a += 1\n        i -= 1\n    return load_aligned<v16>(a).movemask()\n',
             'load_aligned requires 16-byte alignment'),
            ('narrow_init',
             'fn f(n: usize) -> u32:\n    x: u32 = n\n    return x\n',
             'implicit narrowing conversion'),
            ('narrow_return',
             'fn f(n: usize) -> u32:\n    return n\n',
             'implicit narrowing conversion'),
            ('narrow_call_arg',
             'fn g(x: u32) -> u32:\n    return x\nfn f(n: usize) -> u32:\n    return g(n)\n',
             'implicit narrowing conversion'),
            ('narrow_compound_assign',
             'fn f(x: u32, n: usize) -> u32:\n    r = x\n    r += n\n    return r\n',
             'implicit narrowing conversion'),
            ('narrow_oob_const',
             'fn f() -> u8:\n    x: u8 = 300\n    return x\n',
             'does not fit in u8'),
            ('goto_removed',
             'fn f() -> u32:\n    goto end\n    return 1\n',
             'undeclared identifier|expected'),
            ('label_removed',
             'fn f() -> u32:\n    label end:\n    return 1\n',
             'undeclared identifier|expected'),
            ('break_unknown_label',
             'fn f() -> u32:\n    block a:\n        break b\n    return 0\n',
             "unknown block label 'b'"),
            ('break_stmt_with_value',
             'fn f() -> u32:\n    block a:\n        break a 1\n    return 0\n',
             'cannot carry a value'),
            ('break_expr_without_value',
             'fn f() -> u32:\n    x = block a:\n        break a\n    return x\n',
             'requires a value'),
            ('break_duplicate_label',
             'fn f() -> u32:\n    block a:\n        block a:\n            break a\n    return 0\n',
             "duplicate active block label 'a'"),
            ('block_caps_join_rejects_unaligned',
             align_helper + 'fn f(s: *u8, c: bool) -> u32:\n    p = block pick:\n        if c:\n            break pick align_down(s, 16)\n        break pick s\n    return load_aligned<v16>(p).movemask()\n',
             'load_aligned requires 16-byte alignment'),
        ]
        for case, bad_src, pat in neg_cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / (case + '.sk')
                p.write_text(bad_src)
                with self.assertRaisesRegex(opt_source.Error, pat):
                    opt_lang.parse_file(p, isa='sse2')

        # 4. Positive named block, value-loop, outer/inner loop block, bits() iteration, and global tuple assign tests.
        blk_ok_src = align_helper + """var g_a: u32
var g_b: u32

fn blk_val(s: *u8, c: bool) -> u32:
    p = block pick:
        if c:
            break pick align_down(s, 16)
        break pick align_down(s, 16) + 16
    return load_aligned<v16>(p).movemask()

fn blk_tup(x: u32, y: u32) -> u32:
    a, b = block pair:
        if x > y:
            break pair (x, y)
        break pair (y, x)
    g_a, g_b = block:
        if a > 0:
            break (b, a)
        break (a, b)
    g_a, g_b = (g_b, g_a)
    return g_a - g_b

fn blk_loops_and_bits(s: *u8, m32: u32, m64: u64) -> usize:
    acc = usize(0)
    block done for i in bits(m32) block next:
        if i == 1:
            break next
        if i > 10:
            break done
        acc += i
    for j in bits(m64):
        acc += j
    v = load_aligned<v16>(align_down(s, 16))
    for k in bits(v == 0):
        acc += k
    res = block loop:
        acc += 1
        if acc >= 4:
            break acc
    return res
"""
        from opt import codegen, module as opt_module, pipeline
        for isa in ('sse2', 'avx2', 'evex', 'evex512'):
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / 'blk_ok.sk'
                p.write_text(blk_ok_src)
                m = opt_module.Module(p, isa, {}, includes=[], unit='blk_ok')
                pipeline.optimize(m)
                fns = [f for f in m.functions.values() if any(k in f.name for k in ('blk_val', 'blk_tup', 'blk_loops_and_bits'))]
                self.assertEqual(len(fns), 3)
                for f in fns:
                    codegen.compile_function(f, isa)

    def test_rdpid_and_ecore_encoding(self):
        import encode
        import x86
        from opt import asm as opt_asm, codegen, module as opt_module, pipeline

        for reg, exp in (('rax', 'f30fc7f8'), ('rcx', 'f30fc7f9'), ('r8', 'f3410fc7f8'), ('r15', 'f3410fc7ff')):
            raw = encode.encode({'mnemonic': 'rdpid', 'ops': [{'kind': 'Register', 'reg': reg}]})[0]
            self.assertEqual(raw.hex(), exp)
            dec = x86.decode_one(raw, 0, 0)
            self.assertEqual(dec['mnemonic'], 'rdpid')
            self.assertEqual(dec['gas'], 'rdpid %%%s' % reg)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'rdp.sk'
            p.write_text('export fn cpu_id() -> u64:\n    return rdpid() & 0xfff\n')
            m = opt_module.Module(p, 'sse2', {})
            pipeline.optimize(m)
            fn = next(f for f in m.functions.values() if 'cpu_id' in f.name)
            mf = codegen.compile_function(fn, 'sse2')[0]
            code = opt_asm.assemble(mf)[0]
            insns = x86.decode(code, 0)
            self.assertTrue(any(i['mnemonic'] == 'rdpid' for i in insns))

        # STR_ECORE is wired in both rules.py and dispatch.sk.
        src = rules.Sources(lab.ROOT)
        self.assertIn('ECORE', src.bits)
        self.assertIn('ECORE', rules.TIKHONOV_HW_BITS)
        h_e = {'bits': frozenset({'SSE42', 'AVX2', 'ERMS', 'FSRM', 'ECORE'}), 'l1_log2': 15, 'l2_log2': 22, 'l3_log2': 25, 'l3_share_log2': 22}
        h_p = {'bits': frozenset({'SSE42', 'AVX2', 'ERMS', 'FSRM'}), 'l1_log2': 16, 'l2_log2': 21, 'l3_log2': 25, 'l3_share_log2': 21}
        fe = rules.tikhonov_mode_feat(h_e, 14)
        fp = rules.tikhonov_mode_feat(h_p, 14)
        self.assertEqual(len(fe), rules.TIKHONOV_INTEL_F)
        ec_idx = 1 + rules.TIKHONOV_INTEL_BITS.index('ECORE')
        self.assertEqual(fe[ec_idx], rules.TIKHONOV_FEAT_SCALE)
        self.assertEqual(fp[ec_idx], 0)

        # sigs.py normalizes intra-section call rel32 targets (layout shifts do not alter caller hash).
        import sigs
        probe_a = lab.ROOT / '.build/lab_probe/libstr.a'
        with tempfile.TemporaryDirectory() as tmp:
            if not probe_a.is_file():
                probe_a = Path(tmp) / 'libstr.a'
                subprocess.run(
                    [sys.executable, str(lab.ROOT / 'dev/strcc.py'), str(lab.ROOT),
                     '-D', 'STR_TEST', '-I', str(lab.ROOT / 'dev/configs.sk'),
                     '-o', str(probe_a), '--out', str(Path(tmp) / 'post')],
                    check=True, stdout=subprocess.DEVNULL,
                )
            m_probe = sigs.build_manifest(probe_a)[0]
            self.assertIn('str_cpuid_read', m_probe['cpuid'])
            o, ar = sigs._load_libstr_obj(probe_a)
            sym = next(s for s in o.symbols if s.name == 'str_cpuid_read' and s.size > 0)
            sec = o.sections[sym.shndx]
            # Shift a copy of the object's call rel32 displacement target: verify call_intra is used on read_caches.
            rel_offs = {r.offset - sym.value for r in o.relocs.get(sec.index, ()) if sym.value <= r.offset < sym.value + sym.size}
            insns = x86.decode(sec.data[sym.value:sym.value + sym.size], sym.value)
            intra_calls = [
                i for i in insns
                if len(i['ops']) == 1 and i['ops'][0]['kind'] == 'NearBranch' and i['ops'][0]['size'] == 32
                and not (sym.value <= i['ops'][0]['branch'] < sym.value + sym.size)
                and (i['offset'] - sym.value + i['ops'][0]['field_pos']) not in rel_offs
            ]
            self.assertTrue(intra_calls, 'expected intra-section call rel32 in str_cpuid_read')

        # phi CSE + loop-depth coalescing keep hot loops free of redundant scalar mov copies.
        for unit, fn_pat, isa in (
            ('memchr.sk', 'chr_loop', 'avx2'),
            ('memchr.sk', 'chr_loop', 'sse2'),
            ('memcmp.sk', 'cmp_loop', 'avx2'),
            ('memcmp.sk', 'cmp_loop', 'evex'),
        ):
            m = opt_module.Module(lab.ROOT / unit, isa, {}, includes=[lab.ROOT], unit=Path(unit).stem)
            pipeline.optimize(m)
            fn = next(f for f in m.functions.values() if fn_pat in f.name)
            mf = codegen.compile_function(fn, isa)[0]
            code = opt_asm.assemble(mf)[0]
            insns = x86.decode(code, 0)
            hot = None
            for ins in insns:
                if ins['flow'] == 'ConditionalBranch' and ins.get('branch_target', 1 << 60) < ins['offset']:
                    tgt = ins['branch_target']
                    body = [x for x in insns if tgt <= x['offset'] <= ins['offset']]
                    if len(body) >= 6 and all(x['mnemonic'] != 'ret' for x in body):
                        hot = body
                        break
            self.assertIsNotNone(hot, (unit, fn_pat, isa))
            scalar_movs = [x['gas'] for x in hot if x['mnemonic'] == 'mov']
            self.assertEqual(scalar_movs, [], f'{unit}[{isa}] {fn_pat} has scalar mov in hot loop: {scalar_movs}')
            # Compact hot loops (<= 128B) are 64B-aligned so <=64B loops stay in one L1I cache line.
            self.assertEqual(hot[0]['offset'] % 64, 0, f'{unit}[{isa}] {fn_pat} loop not 64B-aligned: {hot[0]["offset"]:#x}')

    def test_mir_zero_ones_no_spurious_use(self):
        from opt import mir, regalloc

        # Self-zeroing and all-ones idioms must not report the destination reg as a use,
        # otherwise liveness leaks the live range backwards across calls and entry blocks.
        mf = mir.MFunction('zero_after_call', 'avx2')
        b = mf.block('entry')
        mf.entry = b
        v_gpr = mf.vreg('gpr')
        v_zero = mf.vreg('vec')
        v_ones = mf.vreg('vec')
        z_gpr = mir.Ins('xor', [mir.Reg(v_gpr, 32), mir.Reg(v_gpr, 32)], 'w r', kind='zero')
        z_vec = mir.Ins('vpxor', [mir.Reg(v_zero, 128), mir.Reg(v_zero, 128), mir.Reg(v_zero, 128)], 'w r r', kind='zero')
        o_vec = mir.Ins('vpcmpeqd', [mir.Reg(v_ones, 256), mir.Reg(v_ones, 256), mir.Reg(v_ones, 256)], 'w r r', kind='ones')
        self.assertEqual(z_gpr.uses(), [])
        self.assertEqual(z_vec.uses(), [])
        self.assertEqual(o_vec.uses(), [])
        b.ins.extend([
            mir.Ins('call', [mir.Sym('callee')], '', imp_def=set(mir.abi.caller_saved) | set(mir.VEC), kind='call'),
            z_gpr,
            z_vec,
            o_vec,
            mir.Ins('vpand', [mir.Reg(v_zero, 256), mir.Reg(v_zero, 256), mir.Reg(v_ones, 256)], 'w r r'),
            mir.Ins('vpmovmskb', [mir.Reg('rax', 32), mir.Reg(v_zero, 256)], 'w r'),
            mir.Ins('add', [mir.Reg('rax', 32), mir.Reg(v_gpr, 32)], 'rw r'),
            mir.Ins('ret', [], '', imp_use={'rax'}, kind='ret'),
        ])
        live_in, _ = regalloc.liveness(mf)
        self.assertNotIn(v_gpr, live_in[b])
        self.assertNotIn(v_zero, live_in[b])
        self.assertNotIn(v_ones, live_in[b])
        regalloc.allocate(mf)
        self.assertEqual(mf.slots, [], 'zero/ones idioms after a call must not force spills')
        self.assertFalse(mf.used & set(mir.abi.callee_saved), 'zero/ones idioms after a call must not force callee-saved GPRs')

    def test_frame_call_align_with_odd_8b_slots(self):
        from opt import frame as opt_frame, mir

        for n_saved in (0, 1, 2, 3, 5, 6):
            mf = mir.MFunction('f_%d' % n_saved, 'sse2')
            b = mf.block('entry')
            mf.entry = b
            # 256B align-1 buffer + 8B align-8 spill slot => total = 264 (8 mod 16).
            mf.slot(256, 1)
            mf.slot(8, 8)
            b.ins.append(mir.Ins('call', [mir.Sym('callee')], '', kind='call'))
            b.ins.append(mir.Ins('ret', [], '', kind='ret'))
            mf.used = set(mir.abi.callee_saved[:n_saved])
            opt_frame.frame(mf, align_call=True)
            self.assertEqual(
                (8 + 8 * len(mf.saved) + mf.frame_size) % 16,
                0,
                f'n_saved={n_saved}, frame_size={mf.frame_size}',
            )


class SandboxProbeTest(unittest.TestCase):
    def test_epyc_memory_request_accounts_for_visible_workers(self):
        host = sandbox_probe.Platform('AMD7713', ncpu=255, multi=1)
        spec = sandbox_probe.task_spec(1, 'test', 1, 'AMD_7713', 'owner', host)
        self.assertEqual(spec['requirements']['cores'], 4)
        self.assertEqual(spec['requirements']['ram'], 57 << 30)

    def test_select_models_and_only_force_single_slot_when_needed(self):
        hosts = [
            dict(cpu='E5-2660 v4', ncpu=16, tags=['INTEL_E5_2660', 'INTEL_E5_2660V4', 'MULTISLOT']),
            dict(cpu='E5-2660 v4', ncpu=16, tags=['INTEL_E5_2660V4']),
            dict(cpu='E5645', ncpu=24, tags=['INTEL_E5645']),
            dict(cpu='AMD7713', ncpu=2, tags=['AMD_7713']),
        ]
        pages = [dict(items=hosts[:2], total=4), dict(items=hosts[2:], total=4)]
        args = ['probe', 'run', '--all-cpus', '--tag', 'test', '--runs', '2', '--dry-run']
        with patch.object(sandbox_probe, 'api', side_effect=pages) as api, patch.object(sys, 'argv', args), \
                contextlib.redirect_stdout(io.StringIO()) as buf:
            sandbox_probe.main()
        self.assertEqual(api.call_args.kwargs['offset'], 2)
        specs = [json.loads(line) for line in buf.getvalue().splitlines()]
        self.assertEqual(len(specs), 4)
        tags = [s['requirements']['client_tags'] for s in specs]
        self.assertEqual(tags.count('GENERIC & LINUX & INTEL_E5_2660V4'), 2)
        self.assertEqual(tags.count('GENERIC & LINUX & ~MULTISLOT & INTEL_E5645'), 2)
        for spec in specs:
            self.assertEqual(spec['requirements']['cores'], 4)
            fields = {f['name']: f['value'] for f in spec['custom_fields']}
            self.assertIn('--workers auto --smt 1 --parallel 1 --validate --trace', fields['cmdline'])
            self.assertNotIn('--cpu 0', fields['cmdline'])

    def test_submit_saves_drafts_and_reports_partial_start_failure(self):
        replies = [{'login': 'test-owner'}, {'id': 42}, {'id': 43},
                   [{'id': 42, 'status': 'SUCCESS'}, {'id': 43, 'status': 'ERROR'}]]
        args = ['probe', 'run', '--tag', 'series', '--runs', '2', '--detach']
        fake_sigs = {'code_sig': 'c' * 64, 'ours_sig': 'o' * 64, 'glibc_sig': 'g' * 64}
        with tempfile.TemporaryDirectory() as tmp, patch.object(lab, 'RUNS', Path(tmp)), \
                patch.object(sandbox_probe, 'api', side_effect=replies) as api, \
                patch.object(sandbox_probe, 'upload', return_value=123) as upload, \
                patch.object(sandbox_probe.objective, 'load_kernel_sigs', return_value=fake_sigs), \
                patch.object(sandbox_probe.fleet, 'sha256_file', return_value='a' * 64), \
                patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(sandbox_probe.main(), 1)
            upload.assert_called_once_with('test-owner')
            self.assertEqual(api.call_args_list[1].args[2]['owner'], 'test-owner')
            api.assert_called_with('batch/tasks/start', 'PUT', {'id': [42, 43]})
            state = json.loads((Path(tmp) / 'series/sandbox.json').read_text())
            self.assertEqual([t['id'] for t in state['tasks']], [42, 43])
            self.assertEqual(state['code_sig'], 'c' * 64)
            with self.assertRaisesRegex(SystemExit, 'already exists'):
                sandbox_probe.main()

    def test_collect_validates_before_install_and_can_resume(self):
        state = dict(code_sig='a' * 64, ours_sig='d' * 64, glibc_sig='e' * 64,
                     workload_sig='b' * 64, tasks=[dict(cpu='AMD_7702', id=12)])
        task = {'id': 12, 'status': 'SUCCESS', 'execution.client': {'id': 'worker'}}
        resource = dict(type='OTHER_RESOURCE', file_name='script/str-probe.txt', state='READY', id=301)
        data = ('model name : AMD EPYC 7702 64-Core Processor\nH facts=0x23 config=avx2\n'
                'F key=code_sig value=%s\nF key=ours_sig value=%s\nF key=glibc_sig value=%s\n'
                'F key=workload_sig value=%s\nV done bad=0\n' %
                (state['code_sig'], state['ours_sig'], state['glibc_sig'], state['workload_sig'])).encode()
        replies = [dict(items=[task]), dict(items=[resource])] * 3
        with tempfile.TemporaryDirectory() as tmp, patch.object(sandbox_probe, 'api', side_effect=replies), \
                patch.object(sandbox_probe, 'request', side_effect=[data.replace(b'b' * 64, b'c' * 64), data, data]), \
                patch.object(rules, 'Sources'), patch.object(rules, 'validate_run', return_value=[]) as validate, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            path = Path(tmp) / 'sandbox.json'
            path.write_text(json.dumps(state))
            self.assertEqual(sandbox_probe.collect(path, wait=False), 1)
            self.assertFalse(list((path.parent / 'probes').iterdir()))
            self.assertEqual(sandbox_probe.collect(path, wait=False), 0)
            self.assertEqual(sandbox_probe.collect(path, wait=False), 0)
            validate.assert_called_once()
            result = json.loads(path.read_text())['tasks'][0]
            self.assertEqual(result['host'], 'worker')
            self.assertEqual(result['output'], 'amd-epyc-7702-sb.12.txt.xz')
            self.assertIn('AMD EPYC 7702', (path.parent / 'summary.tsv').read_text())
            output = path.parent / 'probes' / result['output']
            output.write_bytes(b'truncated')
            self.assertEqual(sandbox_probe.collect(path, wait=False), 0)
            self.assertEqual(sandbox_probe.fleet.read_raw_bytes(output), data.split(b'\n', 1)[1])

    def test_waves_and_contention_guard(self):
        # 1. --runs 2 without --detach submits wave 1, waits for collect, then submits wave 2.
        events = []

        def fake_api(endpoint, method='GET', body=None, **params):
            if endpoint == 'user/current':
                return {'login': 'owner'}
            if endpoint == 'task' and method == 'POST':
                tid = 100 + len([e for e in events if e[0] == 'post'])
                events.append(('post', tid))
                return {'id': tid}
            if endpoint == 'batch/tasks/start':
                events.append(('start', list(body['id'])))
                return [{'id': i, 'status': 'SUCCESS'} for i in body['id']]
            raise AssertionError(f'unexpected api call {endpoint}')

        def fake_collect(path, wait):
            st = json.loads(path.read_text())
            events.append(('collect', [t['id'] for t in st['tasks'] if 'id' in t]))
            return 0

        args = ['probe', 'run', '--tag', 'waves', '--runs', '2']
        fake_sigs = {'code_sig': 'c' * 64, 'ours_sig': 'o' * 64, 'glibc_sig': 'g' * 64}
        with tempfile.TemporaryDirectory() as tmp, patch.object(lab, 'RUNS', Path(tmp)), \
                patch.object(sandbox_probe, 'api', side_effect=fake_api), \
                patch.object(sandbox_probe, 'upload', return_value=7), \
                patch.object(sandbox_probe, 'collect', side_effect=fake_collect), \
                patch.object(sandbox_probe.objective, 'load_kernel_sigs', return_value=fake_sigs), \
                patch.object(sandbox_probe.fleet, 'sha256_file', return_value='a' * 64), \
                patch.object(sys, 'argv', args), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(sandbox_probe.main(), 0)
        self.assertEqual(events, [
            ('post', 100), ('start', [100]), ('collect', [100]),
            ('post', 101), ('start', [101]), ('collect', [100, 101]),
        ])

        # 2. Contended probes (mean_stolen > MAX_STOLEN) are rejected before install.
        noisy = (b'PB phase=mix cpu=1 stolen_ppm=650000\n'
                 b'PB phase=copy_no.16 cpu=2 stolen_ppm=600000\n'
                 b'PB phase=all cpu=1 stolen_ppm=999000\n')
        clean = (b'PB phase=mix cpu=1 stolen_ppm=40000\n'
                 b'PB phase=copy_no.16 cpu=2 stolen_ppm=60000\n'
                 b'PB phase=all cpu=1 stolen_ppm=999000\n')
        self.assertAlmostEqual(sandbox_probe.mean_stolen_of(noisy), 0.625)
        self.assertAlmostEqual(sandbox_probe.mean_stolen_of(clean), 0.050)
        state = dict(code_sig='a' * 64, ours_sig='d' * 64, glibc_sig='e' * 64,
                     workload_sig='b' * 64, tasks=[dict(cpu='AMD_7702', id=12)])
        task = {'id': 12, 'status': 'SUCCESS', 'execution.client': {'id': 'worker'}}
        resource = dict(type='OTHER_RESOURCE', file_name='script/str-probe.txt', state='READY', id=301)
        base_data = ('model name : AMD EPYC 7702 64-Core Processor\nH facts=0x23 config=avx2\n'
                     'F key=code_sig value=%s\nF key=ours_sig value=%s\nF key=glibc_sig value=%s\n'
                     'F key=workload_sig value=%s\nV done bad=0\n' %
                     (state['code_sig'], state['ours_sig'], state['glibc_sig'], state['workload_sig'])).encode()
        replies = [dict(items=[task]), dict(items=[resource])] * 2
        with tempfile.TemporaryDirectory() as tmp, patch.object(sandbox_probe, 'api', side_effect=replies), \
                patch.object(sandbox_probe, 'request', side_effect=[base_data + noisy, base_data + clean]), \
                patch.object(rules, 'Sources'), patch.object(rules, 'validate_run', return_value=[]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            path = Path(tmp) / 'sandbox.json'
            path.write_text(json.dumps(state))
            self.assertEqual(sandbox_probe.collect(path, wait=False), 1)
            self.assertEqual(sandbox_probe.collect(path, wait=False), 0)
            res = json.loads(path.read_text())['tasks'][0]
            self.assertAlmostEqual(res['mean_stolen'], 0.05)


class BenchBinaryTest(unittest.TestCase):
    @staticmethod
    def _bench_dir():
        root = DEV.parent
        cands = [root / '.build/lab', root / '.build/lab_probe']
        for d in cands:
            ns = d / 'sigs.c'
            if (d / 'bench').exists() and ns.exists() and 'bench_code_sig' in ns.read_text():
                return d
        return None

    def test_table_replacements_can_clobber_caller_saved_registers(self):
        bdir = self._bench_dir()
        sysroot = DEV.parent / '.build/lab/sysroot'
        if bdir is None or not sysroot.exists():
            self.skipTest('lab sysroot/archive not built yet')
        # Exercise the actual pre-AVX2 glibc targets even on a modern build host.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'replace.c'
            source.write_text(r"""#include <string.h>
#include "str_abi.h"

extern size_t __strlen_sse2(const char *);
extern size_t __strnlen_sse2(const char *, size_t);

int main(void) {
    char dst[160];
    memset(dst, 'x', 80);
    dst[80] = 0;
    str_table.strlen = __strlen_sse2;
    str_strncat(dst, "abcd", 2);
    if (strcmp(dst + 80, "ab") != 0)
        return 1;
    str_table.strnlen = __strnlen_sse2;
    if (str_strlcat(dst, "ef", sizeof dst) != 84 || strcmp(dst + 80, "abef") != 0)
        return 2;
    return 0;
}
""")
            binary = Path(tmp) / 'replace'
            lab.link_static(sysroot, binary, source, bdir / 'libstr.a')
            subprocess.run([binary], check=True, cwd=tmp)

    def test_bench_binary_layout_and_jcc_invariants(self):
        bdir = self._bench_dir()
        if bdir is None:
            self.skipTest('lab bench not built yet')
        info = lab.verify_bench_binary(bdir / 'bench')
        secs, syms = info['sections'], info['symbols']
        # .text.libc must be pinned ahead of .text on a 4 KiB page.
        self.assertEqual(secs['.text.libc'][0] % 4096, 0)
        self.assertLessEqual(secs['.text.libc'][0] + secs['.text.libc'][2], secs['.text'][0])
        self.assertEqual(syms['str_memcpy'][0] % 4096, 0)
        self.assertEqual(syms['str_table'][0] % 64, 0)
        for name in lab.BENCH_HOT_FNS:
            self.assertEqual(syms[name][0] % 64, 0)
        for name in lab.GLIBC_HOT_FNS:
            self.assertEqual(syms[name][0] % 64, 0)

    def test_bench_binary_shift_invariance(self):
        root = DEV.parent
        bdir = self._bench_dir()
        sysroot = root / '.build/lab/sysroot'
        if bdir is None or not sysroot.exists():
            self.skipTest('lab sysroot/archive/sigs.c not built yet')
        archive = bdir / 'libstr.a'
        names_src = bdir / 'sigs.c'
        libsz = bdir / 'libsz.a'
        if not libsz.exists():
            libsz = root / '.build/lab/libsz.a'
        if not libsz.exists():
            self.skipTest('libsz.a not built yet')
        extra_archives = (libsz,)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            flags = ['-I', root, '-I', bdir, '-D', 'STR_TEST']
            bench_c = DEV / 'lab/bench.c'

            # 1. Baseline link.
            b_orig = tdir / 'bench_orig'
            lab.link_static(sysroot, b_orig, bench_c, archive, flags, extra_sources=(names_src,), extra_archives=extra_archives)
            orig = lab.verify_bench_binary(b_orig)['symbols']

            # 2. Add 2 dummy entries to names.c (reproduces the 376 -> 378 unroll shift bug).
            names_txt = names_src.read_text()
            n_cur = int(names_txt.split('names_count = ')[1].split(';')[0])
            names_plus2 = tdir / 'names_plus2.c'
            names_plus2.write_text(
                names_txt.replace(
                    '};\n\nconst unsigned names_count = %d;' % n_cur,
                    '    {"dummy_shift_a", 0x10},\n    {"dummy_shift_b", 0x20},\n};\n\n'
                    'const unsigned names_count = %d;' % (n_cur + 2),
                )
            )
            b_names = tdir / 'bench_plus2_names'
            lab.link_static(sysroot, b_names, bench_c, archive, flags, extra_sources=(names_plus2,), extra_archives=extra_archives)
            plus2 = lab.verify_bench_binary(b_names)['symbols']

            for name in ('main', *lab.BENCH_HOT_FNS, *lab.GLIBC_HOT_FNS):
                self.assertEqual(plus2[name][0], orig[name][0],
                                 '%s shifted by %+#x when names_count changed' % (name, plus2[name][0] - orig[name][0]))
            self.assertEqual(plus2['str_memcpy'][0] % 4096, 0)
            self.assertEqual(plus2['str_table'][0] % 64, 0)

            # 3. Grow bench.c itself by +256B before replay(): glibc addresses must stay bit-for-bit identical.
            bench_txt = bench_c.read_text()
            marker = 'static uint64_t class_run_arm_body('
            self.assertIn(marker, bench_txt)
            pad_fn = ('__attribute__((noinline, used)) static void __test_bench_pad(void) '
                      '{ __asm__ volatile(".rept 256\\n\\tnop\\n\\t.endr" ::: "memory"); }\n\n')
            grown_c = tdir / 'bench_grown.c'
            grown_c.write_text(bench_txt.replace(marker, pad_fn + marker, 1))
            b_grown = tdir / 'bench_grown'
            lab.link_static(sysroot, b_grown, grown_c, archive, flags, extra_sources=(names_src,), extra_archives=extra_archives)
            grown = lab.verify_bench_binary(b_grown)['symbols']

            for name in lab.GLIBC_HOT_FNS:
                self.assertEqual(grown[name][0], orig[name][0],
                                 'glibc %s shifted by %+#x when bench.c grew' % (name, grown[name][0] - orig[name][0]))
            self.assertEqual(grown['str_memcpy'][0] % 4096, 0)
            self.assertEqual(grown['str_table'][0] % 64, 0)


class CriticalFactorizationAxiomTest(unittest.TestCase):
    """Exhaustively validate the Crochemore-Perrin (1991) CFT axiom used by dev/proof/search.py."""

    @staticmethod
    def maximal_suffix(n, rev):
        l = len(n)
        a, b, k, p = 0, 1, 1, 1
        while b + k <= l:
            x, y = n[a + k - 1], n[b + k - 1]
            if x == y:
                if k == p:
                    b += p
                    k = 1
                else:
                    k += 1
            elif (rev and x < y) or (not rev and x > y):
                b += k
                k = 1
                p = b - a
            else:
                a = b
                b = a + 1
                k = 1
                p = 1
        return a, p

    def check_string(self, n):
        l = len(n)
        ms1, p1 = self.maximal_suffix(n, False)
        ms2, p2 = self.maximal_suffix(n, True)
        ms, p_orig = (ms2, p2) if ms2 > ms1 else (ms1, p1)
        # Property 1: bounds & right-half periodicity (also machine-proved by MaximalSuffix).
        self.assertTrue(0 <= ms < l and 1 <= p_orig and ms + p_orig <= l, (n, ms, p_orig))
        for j in range(ms, l - p_orig):
            self.assertEqual(n[j], n[j + p_orig], (n, ms, p_orig, j))
        # Property 2: CFT right-half mismatch shift (_cft_right_axiom).
        for k in range(ms, l):
            for d in range(1, k - ms + 1):
                if n[k - d] != n[k]:
                    self.assertTrue(any(n[tc - d] != n[tc] for tc in range(max(ms, d), k)),
                                    ('CFT-right failed', n, ms, p_orig, k, d))
        # Property 3 & 4: CFT left-half mismatch shift (_cft_left_axiom, periodic & non-periodic).
        periodic = n[:ms] == n[p_orig:p_orig + ms]
        if periodic:
            self.assertLessEqual(ms, p_orig, ('periodic ms <= p_orig failed', n, ms, p_orig))
            for j in range(l - p_orig):
                self.assertEqual(n[j], n[j + p_orig], ('global period failed', n, ms, p_orig, j))
            hi = p_orig
        else:
            hi = ms if ms > l - ms else l - ms + 1
        for d in range(1, hi):
            self.assertTrue(any(n[tc - d] != n[tc] for tc in range(max(ms, d), l)),
                            ('CFT-left failed', n, ms, p_orig, periodic, d))

    def test_cft_exhaustive_small_alphabets_and_random(self):
        import itertools
        import random

        # All binary strings up to length 12, ternary up to 8, quaternary up to 6.
        for alpha, max_len in (((0, 1), 12), ((0, 1, 2), 8), ((0, 1, 2, 3), 6)):
            for length in range(1, max_len + 1):
                for s in itertools.product(alpha, repeat=length):
                    self.check_string(s)
        # Edge case that distinguishes non-periodic ms > l - ms (hi = ms, not ms + 1).
        self.check_string(tuple(b'abcab'))
        # Random longer strings across varying alphabet sizes.
        rng = random.Random(2026)
        for _ in range(1500):
            alpha = rng.choice((2, 3, 4, 8, 256))
            length = rng.randint(2, 48)
            self.check_string(tuple(rng.randrange(alpha) for _ in range(length)))


class X86DifferentialCheckTest(unittest.TestCase):
    """Validate dev/proof/check_x86.py and ensure mutants are rejected."""

    @staticmethod
    def _load_modules():
        proof_dir = str(DEV / 'proof')
        if proof_dir not in sys.path:
            sys.path.insert(0, proof_dir)
        import check_x86
        import x86
        return check_x86, x86

    def test_prefetch_group16_decode(self):
        _, x86 = self._load_modules()
        cases = (
            ('0f188100010000', 'prefetchnta'),
            ('0f188900010000', 'prefetcht0'),
            ('0f189100010000', 'prefetcht1'),
            ('0f189900010000', 'prefetcht2'),
            ('0f18a100010000', 'nop'),
        )
        for raw, expected in cases:
            insns = x86.decode(bytes.fromhex(raw), 0x1000)
            self.assertEqual(len(insns), 1)
            self.assertEqual(insns[0]['mnemonic'], expected)

    def test_compare_valid_and_mutants(self):
        import copy
        check_x86, x86 = self._load_modules()
        samples = (
            (0x20302a, 'ff25905c0200', 'jmp\tqword ptr [rip + 0x25c90] # 0x228cc0 <str_table>'),
            (0x20305a, '662e0f1f840000000000', 'nop\tword ptr cs:[rax + rax]'),
            (0x204401, '48b80101010101010101', 'movabs\trax, 0x101010101010101'),
            (0x204474, '48d1e8', 'shr\trax'),
            (0x20b3be, '62f17d217406', 'vpcmpeqb\tk0 {k1}, ymm16, ymmword ptr [rsi]'),
            (0x20b419, '62e17faa6f0f', 'vmovdqu8\tymm17 {k2} {z}, ymmword ptr [rdi]'),
            (0x210bca, 'f3a4', 'rep\t\tmovsb\tbyte ptr es:[rdi], byte ptr [rsi]'),
            (0x210fa0, '0f188900010000', 'prefetcht0\tbyte ptr [rcx + 0x100]'),
            (0x210b8a, '7254', 'jb\t0x210be0 <target>'),
            (0x224a06, 'f30fc7f9', 'rdpid\trcx'),
        )
        decoded = []
        llvm_map = {}
        for addr, raw, asm in samples:
            ins = x86.decode(bytes.fromhex(raw), addr)
            self.assertEqual(len(ins), 1, raw)
            decoded.append(ins[0])
            llvm_map[addr] = (addr, raw, asm)
        count, errs = check_x86.compare_instructions(decoded, llvm_map)
        self.assertEqual(count, len(samples))
        self.assertEqual(errs, [])

        # Also verify explicit shift-by-1 operand is accepted.
        shr_insn = x86.decode(bytes.fromhex('48d1e8'), 0x204474)[0]
        self.assertIsNone(check_x86.compare_one(shr_insn, '48d1e8', 'shr\trax, 1'))
        self.assertIsNotNone(check_x86.compare_one(shr_insn, '48d1e8', 'shr\trax, 2'))

        # Inject targeted decoder/table bugs and assert every single one is caught.
        def check_mutated(idx, mutator):
            mut = copy.deepcopy(decoded[idx])
            mutator(mut)
            addr, raw, asm = samples[idx]
            err = check_x86.compare_one(mut, raw, asm)
            self.assertIsNotNone(err, f'mutant at {addr:#x} escaped check_x86')

        # Wrong mnemonic.
        check_mutated(9, lambda j: j.__setitem__('mnemonic', 'rdrand'))
        # Wrong register.
        check_mutated(5, lambda j: j['ops'][0].__setitem__('reg', 'ymm18'))
        # Wrong EVEX opmask.
        check_mutated(5, lambda j: j.__setitem__('op_mask', 'k3'))
        # Missing EVEX zeroing.
        check_mutated(5, lambda j: j.__setitem__('zeroing', False))
        # Wrong memory displacement.
        check_mutated(7, lambda j: j['ops'][0]['mem'].__setitem__('disp', 0x200))
        # Wrong memory size.
        check_mutated(4, lambda j: j['ops'][2]['mem'].__setitem__('size', 64))
        # Wrong immediate value.
        check_mutated(2, lambda j: j['ops'][1].__setitem__('imm', 0x202020202020202))
        # Wrong branch target.
        check_mutated(8, lambda j: j['ops'][0].__setitem__('branch', 0x210be2))
        # Wrong raw byte length.
        check_mutated(0, lambda j: j.__setitem__('bytes', j['bytes'][:-2]))
        # Missing rep prefix.
        check_mutated(6, lambda j: j.__setitem__('rep', None))
        # Bad rep movsb operand on LLVM side.
        self.assertIsNotNone(check_x86.compare_one(decoded[6], 'f3a4', 'rep\tmovsb\tbyte ptr es:[rsi], byte ptr [rdi]'))
        # Address mismatch.
        _, errs = check_x86.compare_instructions(decoded[:-1], llvm_map)
        self.assertTrue(errs)


class ReplayHostSuiteTest(unittest.TestCase):
    """Validate host ISA tier filtering for dev/proof/replay.py."""

    def test_host_suite_tiers(self):
        proof_dir = str(DEV / 'proof')
        if proof_dir not in sys.path:
            sys.path.insert(0, proof_dir)
        import replay

        self.assertEqual(replay.func_isa_tier('base.strlen_sse2'), 'base')
        self.assertEqual(replay.func_isa_tier('sse42.strspn_sse42'), 'sse42')
        self.assertEqual(replay.func_isa_tier('avx2_jcc.strcspn_avx2_jcc'), 'avx2')
        self.assertEqual(replay.func_isa_tier('evex512.memset_evex512'), 'evex')
        self.assertEqual(replay.func_isa_tier('str_memmem'), 'base')

        base_cases = dict(replay.host_suite_cases({'base'}))
        self.assertEqual(set(base_cases), set(replay.GENS))
        self.assertTrue(all(replay.func_isa_tier(fn) == 'base' for fns in base_cases.values() for fn in fns))

        avx2_cases = dict(replay.host_suite_cases({'base', 'sse42', 'avx2'}))
        self.assertIn('avx2.strlen_avx2', avx2_cases['strlen'])
        self.assertNotIn('evex512.strlen_evex512', avx2_cases['strlen'])

        full_cases = dict(replay.host_suite_cases({'base', 'sse42', 'avx2', 'evex'}))
        self.assertIn('evex512.strlen_evex512', full_cases['strlen'])


class DispatchProofTest(unittest.TestCase):
    """Unit and soundness checks for dev/proof/dispatch.py and machine.py extensions."""

    def test_smt_udiv_urem_and_machine_div_faults(self):
        proof_dir = str(DEV / 'proof')
        if proof_dir not in sys.path:
            sys.path.insert(0, proof_dir)
        import machine as X
        import smt as S

        # Constant folding for udiv / urem.
        self.assertEqual(S.udiv(S.const(32, 100), S.const(32, 7)).val, 14)
        self.assertEqual(S.urem(S.const(32, 100), S.const(32, 7)).val, 2)
        x = S.var('test_div_x', 32)
        self.assertIs(S.udiv(x, S.const(32, 1)), x)
        self.assertEqual(S.urem(x, S.const(32, 1)).val, 0)

        # i_div must record both divide-by-zero and quotient-overflow (#DE) fault obligations.
        m = X.Machine(None)
        st = X.State()
        for r in X.x86.R64:
            st.gpr[r] = S.const(64, 0)
        d = S.var('test_div_d', 32)
        hi = S.var('test_div_hi', 32)
        lo = S.var('test_div_lo', 32)
        X.write_reg(st, 'ecx', d)
        X.write_reg(st, 'edx', hi)
        X.write_reg(st, 'eax', lo)
        m.i_div(st, {'offset': 0x100}, [{'kind': 'Register', 'reg': 'ecx', 'size': 32}])
        msgs = [msg for _, msg, _ in st.requires]
        self.assertIn('division by zero', msgs)
        self.assertIn('division quotient overflow', msgs)

    def test_kernel_isa_fail_closed_on_unknown_mnemonic(self):
        proof_dir = str(DEV / 'proof')
        if proof_dir not in sys.path:
            sys.path.insert(0, proof_dir)
        import dispatch as D

        class FakeSec:
            addr = 0x1000
            size = 16

        class FakeImg:
            text = FakeSec()

            def decode(self, pc):
                return {'mnemonic': 'rdrand', 'encoding': 'Legacy', 'gas': 'rdrand %rax', 'ops': [], 'len': 3}

        with self.assertRaises(D.ProofError):
            D.kernel_isa(FakeImg(), 0x1000)

    def test_dispatch_mutants_refuted(self):
        elf_path = DEV.parent / '.build/proof/libstr.elf'
        proof_dir = str(DEV / 'proof')
        if proof_dir not in sys.path:
            sys.path.insert(0, proof_dir)
        import smt as S
        z3_cmd = S._find_solver_cmd('z3')
        if not elf_path.exists() or not z3_cmd or not (Path(z3_cmd[0]).exists() or shutil.which(z3_cmd[0])):
            self.skipTest('requires .build/proof/libstr.elf and z3')
        import dispatch as D
        self.assertEqual(D.run_mutant_checks(elf_path), 4)


class CftAndCertCacheTest(unittest.TestCase):
    """Unit tests for Lean 4 CFT axiom verification and K-hash proof certificate cache."""

    def test_cft_source_clean_and_axiom_gate(self):
        proof_dir = str(DEV / 'proof')
        if proof_dir not in sys.path:
            sys.path.insert(0, proof_dir)
        import check_cft

        # Committed dev/proof/cft.lean must be free of `sorry` and custom `axiom`.
        check_cft.verify_source_clean(DEV / 'proof/cft.lean')

        good_out = '\n'.join(
            f"'{thm}' depends on axioms: [propext, Classical.choice, Quot.sound]"
            for thm in check_cft.REQUIRED_THEOREMS
        )
        check_cft.verify_axioms(check_cft.parse_axioms(good_out))

        # Reject sorryAx.
        bad_sorry = good_out.replace('Quot.sound', 'sorryAx, Quot.sound', 1)
        with self.assertRaises(RuntimeError):
            check_cft.verify_axioms(check_cft.parse_axioms(bad_sorry))

        # Reject custom axiom.
        bad_custom = good_out.replace('propext', 'StrCFT.fake_axiom', 1)
        with self.assertRaises(RuntimeError):
            check_cft.verify_axioms(check_cft.parse_axioms(bad_custom))

        # Reject missing theorem.
        missing = '\n'.join(good_out.splitlines()[:-1])
        with self.assertRaises(RuntimeError):
            check_cft.verify_axioms(check_cft.parse_axioms(missing))

    def test_cert_cache_roundtrip_and_invalidation(self):
        proof_dir = str(DEV / 'proof')
        if proof_dir not in sys.path:
            sys.path.insert(0, proof_dir)
        import node

        # Prover digest is deterministic 64-hex SHA-256.
        d1 = node.prover_digest()
        self.assertEqual(len(d1), 64)
        self.assertEqual(d1, node.prover_digest())

        with tempfile.TemporaryDirectory() as tmp:
            key = 'a' * 64
            rows = [{
                'func': 'copy_no_rep_avx2', 'spec': 'copy_no', 'max': 'induct',
                'classes': 1, 'align': 0, 'prefix': '', 'setmax': 32,
                'class_lo': None, 'class_hi': None, 'result': 'proved',
                'paths': 3, 'obligations': 12, 'seconds': 1.1, 'cert_key': key[:16],
            }]
            node.save_cert(tmp, key, rows)
            # Hit under a JCC twin name sharing the same K-hash key rewrites func and sets cached=True.
            hit = node.load_cert(
                tmp, key, spec='copy_no', func='jcc.copy_no_rep_avx2',
                max_mode='induct', classes=1, aligns=[0], setmax=32, class_lo=None, class_hi=None,
            )
            self.assertIsNotNone(hit)
            self.assertEqual(hit[0]['func'], 'jcc.copy_no_rep_avx2')
            self.assertTrue(hit[0]['cached'])

            # Parameter mismatch (e.g. different spec or classes or class_lo) MUST miss.
            self.assertIsNone(node.load_cert(
                tmp, key, spec='copy_of', func='copy_no_rep_avx2',
                max_mode='induct', classes=1, aligns=[0], setmax=32, class_lo=None, class_hi=None,
            ))
            self.assertIsNone(node.load_cert(
                tmp, key, spec='copy_no', func='copy_no_rep_avx2',
                max_mode='induct', classes=1, aligns=[0], setmax=32, class_lo=9, class_hi=None,
            ))
            # Different cert key MUST miss.
            self.assertIsNone(node.load_cert(
                tmp, 'b' * 64, spec='copy_no', func='copy_no_rep_avx2',
                max_mode='induct', classes=1, aligns=[0], setmax=32, class_lo=None, class_hi=None,
            ))

        # On a built ELF, verify JCC twins share semantic K-hash and mutated code changes cert_key.
        elf_path = DEV.parent / '.build/proof/libstr.elf'
        if elf_path.exists():
            import dispatch as D
            import machine as X
            img = X.Image(str(elf_path))
            k_base = node.cert_key(img, 'copy_no', 'copy_no_rep_avx2', classes=1, align='0', prover_sha='0' * 64)
            k_jcc = node.cert_key(img, 'copy_no', 'jcc.copy_no_rep_avx2', classes=1, align='0', prover_sha='0' * 64)
            self.assertEqual(k_base, k_jcc, 'JCC twin should share semantic K-hash')
            k_prover = node.cert_key(img, 'copy_no', 'copy_no_rep_avx2', classes=1, align='0', prover_sha='1' * 64)
            self.assertNotEqual(k_base, k_prover, 'prover edit must invalidate cert_key')
            # Patch a real non-nop instruction -> cert_key MUST change!
            addr = img.symbols['copy_no_rep_avx2']
            mut = D._patch_text(img, addr, b'\x90')
            k_mut = node.cert_key(mut, 'copy_no', 'copy_no_rep_avx2', classes=1, align='0', prover_sha='0' * 64)
            self.assertNotEqual(k_base, k_mut, 'code mutation must invalidate cert_key')


if __name__ == '__main__':
    unittest.main()
