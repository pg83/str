#!/usr/bin/env python3
"""Differential check of dev/x86.py against independent llvm-objdump.

Decodes every executable section of the linked ELF(s) with dev/x86.py and
compares every instruction's address, raw bytes, prefixes, mnemonic, EVEX
decorators, registers, memory expressions, memory sizes, immediates, and
branch targets against llvm-objdump -d -M intel --print-imm-hex.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
import elf
import x86

SIZE_WORDS = {
    'byte': 1, 'word': 2, 'dword': 4, 'qword': 8,
    'xmmword': 16, 'ymmword': 32, 'zmmword': 64,
}

# Pure AT&T-to-Intel mnemonic aliases (same opcode and semantics).
MNEM_ALIASES = {
    'movslq': 'movsxd',
    'movzb': 'movzx',
    'movzw': 'movzx',
    'cbtw': 'cbw',
    'cwtl': 'cwde',
    'cltq': 'cdqe',
    'cwtd': 'cwd',
    'cltd': 'cdq',
    'cqto': 'cqo',
    'sal': 'shl',
}

# Canonical Intel condition-code aliases (normalized on both sides).
CC_ALIASES = {
    'jz': 'je', 'jnz': 'jne', 'jc': 'jb', 'jnc': 'jae',
    'jnae': 'jb', 'jnb': 'jae', 'jna': 'jbe', 'jnbe': 'ja',
    'jnge': 'jl', 'jnl': 'jge', 'jng': 'jle', 'jnle': 'jg',
    'jpe': 'jp', 'jpo': 'jnp',
    'cmovz': 'cmove', 'cmovnz': 'cmovne', 'cmovc': 'cmovb', 'cmovnc': 'cmovae',
    'cmovnae': 'cmovb', 'cmovnb': 'cmovae', 'cmovna': 'cmovbe', 'cmovnbe': 'cmova',
    'cmovnge': 'cmovl', 'cmovnl': 'cmovge', 'cmovng': 'cmovle', 'cmovnle': 'cmovg',
    'cmovpe': 'cmovp', 'cmovpo': 'cmovnp',
    'setz': 'sete', 'setnz': 'setne', 'setc': 'setb', 'setnc': 'setae',
    'setnae': 'setb', 'setnb': 'setae', 'setna': 'setbe', 'setnbe': 'seta',
    'setnge': 'setl', 'setnl': 'setge', 'setng': 'setle', 'setnle': 'setg',
    'setpe': 'setp', 'setpo': 'setnp',
}

STRING_OPS = {
    'movsb': (1, None), 'movsw': (2, None), 'movsl': (4, None), 'movsq': (8, None),
    'stosb': (1, 'al'), 'stosw': (2, 'ax'), 'stosl': (4, 'eax'), 'stosq': (8, 'rax'),
}

LINE_RE = re.compile(r'^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s+)+)\s*(.*)$')
PREFIX_MAP = {
    'rep': 'rep', 'repe': 'rep', 'repz': 'rep',
    'repne': 'repne', 'repnz': 'repne',
    'lock': 'lock', 'notrack': 'notrack',
}


def find_objdump(explicit=''):
    cands = []
    if explicit:
        cands.append(explicit)
    env_tool = os.environ.get('LLVM_OBJDUMP', '').strip()
    if env_tool:
        cands.append(env_tool)
    cands.append('llvm-objdump')
    for ver in range(25, 13, -1):
        cands.append(f'llvm-objdump-{ver}')
    for name in cands:
        found = shutil.which(name)
        if found:
            return found
        if Path(name).is_file():
            return name
    for cc_name in ('clang', 'cc'):
        cc = shutil.which(cc_name)
        if cc:
            sibling = Path(os.path.realpath(cc)).parent / 'llvm-objdump'
            if sibling.is_file():
                return str(sibling)
    raise SystemExit('llvm-objdump not found (install llvm or pass --objdump)')


def disassemble_llvm(elf_path, objdump):
    out = subprocess.run(
        [objdump, '-d', '-M', 'intel', '--print-imm-hex', str(elf_path)],
        capture_output=True, text=True, check=True,
    ).stdout
    by_addr = {}
    cur = None
    for line in out.splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        addr = int(m.group(1), 16)
        raw = ''.join(m.group(2).split()).lower()
        asm = m.group(3).strip()
        if asm == '' and cur is not None:
            a0, r0, s0 = by_addr[cur]
            by_addr[cur] = (a0, r0 + raw, s0)
        else:
            if addr in by_addr:
                raise ValueError(f'duplicate llvm-objdump address {addr:#x}')
            by_addr[addr] = (addr, raw, asm)
            cur = addr
    return by_addr


def parse_mem_expr(expr):
    tokens = re.findall(r'[+-]|[^+-]+', expr.replace(' ', ''))
    sign = 1
    base = None
    index = None
    scale = 1
    disp = 0
    rip_rel = False
    for tok in tokens:
        if tok == '+':
            sign = 1
            continue
        if tok == '-':
            sign = -1
            continue
        if '*' in tok:
            a, b = tok.split('*', 1)
            if a.isdigit():
                s, r = int(a), b
            else:
                r, s = a, int(b)
            if sign != 1 or index is not None:
                raise ValueError(f'invalid scaled index in {expr!r}')
            index, scale = r, s
        elif re.match(r'^(?:0x[0-9a-fA-F]+|\d+)$', tok):
            disp += sign * int(tok, 0)
        elif tok == 'rip':
            if sign != 1 or base is not None:
                raise ValueError(f'invalid rip base in {expr!r}')
            rip_rel = True
            base = 'rip'
        elif re.match(r'^[a-z][a-z0-9]*$', tok):
            if sign != 1:
                raise ValueError(f'negative register in {expr!r}')
            if base is None:
                base = tok
            elif index is None:
                index, scale = tok, 1
            else:
                raise ValueError(f'too many registers in {expr!r}')
        else:
            raise ValueError(f'unexpected memory token {tok!r} in {expr!r}')
    return {
        'base': base or 'none',
        'index': index or 'none',
        'scale': scale,
        'disp': disp,
        'rip_rel': rip_rel,
    }


def parse_llvm_op(text):
    s = text.strip()
    mask = 'none'
    zero = False
    bcast = None
    while True:
        m = re.search(r'\s*\{([^}]+)\}$', s)
        if not m:
            break
        tag = m.group(1).strip()
        s = s[:m.start()].strip()
        if tag == 'z':
            zero = True
        elif tag.startswith('k') and tag[1:].isdigit():
            mask = tag
        elif tag.startswith('1to') and tag[3:].isdigit():
            bcast = tag
        else:
            raise ValueError(f'unknown decorator {{{tag}}} in {text!r}')
    m = re.match(r'^(?:(\w+)\s+ptr\s+)?(?:(\w+):)?\[([^\]]+)\]$', s)
    if m:
        sz_word, seg, inner = m.groups()
        if sz_word and sz_word not in SIZE_WORDS:
            raise ValueError(f'unknown pointer size {sz_word!r} in {text!r}')
        mem = parse_mem_expr(inner)
        mem['size'] = SIZE_WORDS[sz_word] if sz_word else 0
        mem['seg'] = seg
        return {'kind': 'mem', 'mem': mem, 'mask': mask, 'zero': zero, 'bcast': bcast}
    if re.match(r'^-?(?:0x[0-9a-fA-F]+|\d+)$', s):
        return {'kind': 'imm', 'val': int(s, 0), 'mask': mask, 'zero': zero, 'bcast': bcast}
    if re.match(r'^[a-z][a-z0-9]*$', s):
        return {'kind': 'reg', 'reg': s, 'mask': mask, 'zero': zero, 'bcast': bcast}
    raise ValueError(f'cannot parse operand {text!r}')


def parse_llvm_asm(asm):
    clean = asm.split('#', 1)[0].strip()
    clean = re.sub(r'\s+<[^>]+>$', '', clean).strip()
    if not clean or clean.startswith(('.byte', '<unknown>', 'bad')):
        raise ValueError(f'invalid disassembly {asm!r}')
    parts = clean.split(None, 1)
    pfx = []
    while parts and parts[0] in PREFIX_MAP:
        pfx.append(PREFIX_MAP[parts[0]])
        rest = parts[1].strip() if len(parts) > 1 else ''
        parts = rest.split(None, 1) if rest else []
    if not parts:
        raise ValueError(f'missing mnemonic in {asm!r}')
    mnem = CC_ALIASES.get(parts[0], parts[0])
    ops_text = parts[1].strip() if len(parts) > 1 else ''
    ops = [parse_llvm_op(p) for p in ops_text.split(',')] if ops_text else []
    return tuple(pfx), mnem, ops


def canon_mem(mem):
    base, index, scale = mem['base'], mem['index'], mem['scale']
    if mem['rip_rel'] and base == 'rip':
        base = 'none'
    if scale == 1 and base != 'none' and index != 'none' and base > index:
        base, index = index, base
    if scale == 1 and base == 'none' and index != 'none':
        base, index = index, 'none'
    return (base, index, scale, mem['disp'], mem['rip_rel'], mem.get('seg') or None)


def x86_canonical(j):
    mnem = j['mnemonic']
    ops = list(j['ops'])
    if (mnem.startswith('vpcmp') and len(ops) == 4 and ops[-1]['kind'] == 'Immediate'
            and 0 <= ops[-1]['imm'] < 8 and mnem[5:] in ('b', 'ub', 'w', 'uw', 'd', 'ud', 'q', 'uq')):
        mnem = 'vpcmp' + x86.PRED[ops[-1]['imm']] + mnem[5:]
        ops = ops[:-1]
    if mnem in ('movsb', 'movsw') and len(ops) == 2:
        mnem = 'movsx'
    else:
        mnem = MNEM_ALIASES.get(mnem, mnem)
    mnem = CC_ALIASES.get(mnem, mnem)
    pfx = tuple(p for p in (j.get('lock') and 'lock', j.get('notrack') and 'notrack', j.get('rep')) if p)
    return pfx, mnem, ops


def check_string_ops(mnem, lops):
    sz, acc = STRING_OPS[mnem]
    if len(lops) != 2:
        return f'{mnem} expected 2 llvm operands, got {len(lops)}'
    dst, src = lops
    if dst['kind'] != 'mem' or dst['mem']['size'] != sz or canon_mem(dst['mem']) != ('rdi', 'none', 1, 0, False, 'es'):
        return f'{mnem} bad dst {dst}'
    if acc is None:
        if src['kind'] != 'mem' or src['mem']['size'] != sz or canon_mem(src['mem']) != ('rsi', 'none', 1, 0, False, None):
            return f'{mnem} bad src {src}'
    else:
        if src['kind'] != 'reg' or src['reg'] != acc:
            return f'{mnem} bad src {src}'
    return None


def compare_one(j, llvm_raw, llvm_asm):
    if j['bytes'].lower() != llvm_raw:
        return f"raw bytes {j['bytes']} != {llvm_raw}"
    try:
        lpfx, lmnem, lops = parse_llvm_asm(llvm_asm)
    except ValueError as exc:
        return str(exc)
    xpfx, xmnem, xops = x86_canonical(j)
    if xpfx != lpfx:
        return f'prefixes {xpfx} != {lpfx}'
    if xmnem != lmnem:
        return f'mnemonic {xmnem!r} != {lmnem!r}'
    # Check EVEX mask, zeroing, and broadcast placement and values.
    exp_mask = j['op_mask']
    exp_zero = j['zeroing']
    exp_bcast = j['bcast']
    for idx, lo in enumerate(lops):
        want_mask = exp_mask if idx == 0 else 'none'
        want_zero = exp_zero if idx == 0 else False
        if lo['mask'] != want_mask or lo['zero'] != want_zero:
            return f"evex op{idx} ({want_mask},{want_zero}) != ({lo['mask']},{lo['zero']})"
    if not lops and (exp_mask != 'none' or exp_zero):
        return f'missing evex mask {exp_mask} on 0-op instruction'
    bcasts = [(idx, lo['bcast']) for idx, lo in enumerate(lops) if lo['bcast'] is not None]
    if exp_bcast:
        if len(bcasts) != 1:
            return f'expected 1 broadcast operand, got {bcasts}'
    elif bcasts:
        return f'unexpected broadcast {bcasts}'
    # String instructions encode es:[rdi], [rsi]/acc implicitly in dev/x86.py.
    if xmnem in STRING_OPS and not xops:
        return check_string_ops(xmnem, lops)
    # Shift-by-1 (0xd0/0xd1) marks the immediate 1 as implicit in dev/x86.py;
    # llvm-objdump Intel syntax may omit it or print 1.
    if (len(xops) == 2 and xops[1]['kind'] == 'Immediate' and xops[1].get('implicit')
            and xops[1]['imm'] == 1 and len(lops) == 1):
        xops = xops[:1]
    if len(xops) != len(lops):
        return f'operand count {len(xops)} != {len(lops)}'
    for k, (xo, lo) in enumerate(zip(xops, lops)):
        kind = xo['kind']
        if kind == 'Register':
            if lo['kind'] != 'reg' or xo['reg'] != lo['reg']:
                return f"op{k} reg {xo['reg']!r} != {lo}"
        elif kind == 'Memory':
            if lo['kind'] != 'mem':
                return f'op{k} expected mem, got {lo}'
            xm = canon_mem(xo['mem'])
            lm = canon_mem(lo['mem'])
            if xm != lm:
                return f'op{k} mem {xm} != {lm}'
            if xmnem == 'lea':
                want_sz = 0
            elif xmnem.startswith('prefetch'):
                want_sz = 1
            else:
                want_sz = xo['mem']['size']
            if lo['mem']['size'] != want_sz:
                return f"op{k} mem size {want_sz} != {lo['mem']['size']}"
            if exp_bcast:
                elem_bits = 64 if j['form']['W'] else 32
                want_bcast = '1to%d' % (xo['mem']['size'] * 8 // elem_bits)
                if lo['bcast'] != want_bcast:
                    return f"op{k} bcast {want_bcast!r} != {lo['bcast']!r}"
        elif kind == 'Immediate':
            if lo['kind'] != 'imm':
                return f'op{k} expected imm, got {lo}'
            xv, xsz = xo['imm'], xo['size']
            lv = lo['val']
            mask = (1 << 64) - 1 if xo.get('signed') else (1 << xsz) - 1
            if (xv & mask) != (lv & mask):
                return f'op{k} imm {xv:#x} (sz={xsz},signed={xo.get("signed")}) != {lv:#x}'
            if not xo.get('signed') and not (-(1 << (xsz - 1)) <= lv < (1 << xsz)):
                return f'op{k} imm {lv:#x} out of {xsz}-bit range'
        elif kind == 'NearBranch':
            if lo['kind'] != 'imm' or xo['branch'] != lo['val']:
                return f"op{k} branch {xo['branch']:#x} != {lo}"
        else:
            return f'op{k} unsupported kind {kind!r}'
    return None


def compare_instructions(x86_insns, llvm_by_addr):
    errors = []
    x_by_addr = {}
    for j in x86_insns:
        a = j['offset']
        if a in x_by_addr:
            errors.append(f'{a:#x}: duplicate x86.decode offset')
        x_by_addr[a] = j
    only_x = sorted(set(x_by_addr) - set(llvm_by_addr))
    only_l = sorted(set(llvm_by_addr) - set(x_by_addr))
    for a in only_x[:10]:
        errors.append(f"{a:#x}: only in dev/x86.py ({x_by_addr[a]['bytes']} {x_by_addr[a]['gas']})")
    for a in only_l[:10]:
        errors.append(f'{a:#x}: only in llvm-objdump ({llvm_by_addr[a][1]} {llvm_by_addr[a][2]})')
    if len(only_x) > 10 or len(only_l) > 10:
        errors.append(f'address mismatch totals: {len(only_x)} only in dev/x86.py, {len(only_l)} only in llvm-objdump')
    for a in sorted(set(x_by_addr) & set(llvm_by_addr)):
        j = x_by_addr[a]
        _, lraw, lasm = llvm_by_addr[a]
        err = compare_one(j, lraw, lasm)
        if err:
            errors.append(f"{a:#x} ({j['bytes']}): {err} | x86={j['gas']!r} | llvm={lasm!r}")
    return len(x_by_addr), errors


def verify_elf(elf_path, objdump=''):
    tool = find_objdump(objdump)
    img = elf.read(str(elf_path), executable=True)
    insns = []
    sec_names = []
    total_bytes = 0
    for sec in img.sections:
        if (sec.flags & 4) and sec.size > 0:
            sec_names.append(sec.name)
            total_bytes += sec.size
            insns.extend(x86.decode(sec.data, sec.addr))
    if not insns:
        raise RuntimeError(f'{elf_path}: no executable sections decoded')
    llvm_by_addr = disassemble_llvm(elf_path, tool)
    count, errors = compare_instructions(insns, llvm_by_addr)
    if errors:
        head = '\n'.join(errors[:20])
        more = f'\n... and {len(errors) - 20} more' if len(errors) > 20 else ''
        raise RuntimeError(f'{elf_path}: {len(errors)} x86/llvm-objdump mismatches:\n{head}{more}')
    return {
        'elf': str(elf_path),
        'objdump': tool,
        'sections': sec_names,
        'bytes': total_bytes,
        'insns': count,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('elfs', nargs='+', help='linked ELF file(s) to check')
    ap.add_argument('--objdump', default='', help='path to llvm-objdump')
    args = ap.parse_args()
    total_insns = 0
    total_bytes = 0
    for path in args.elfs:
        res = verify_elf(path, objdump=args.objdump)
        total_insns += res['insns']
        total_bytes += res['bytes']
        secs = ','.join(res['sections'])
        print(f"{Path(path).name}: verified {res['insns']} instructions ({res['bytes']} bytes across {secs}) against llvm-objdump")
    if len(args.elfs) > 1:
        print(f'total: {total_insns} instructions ({total_bytes} bytes), 0 mismatches')


if __name__ == '__main__':
    main()
