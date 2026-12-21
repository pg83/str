#!/usr/bin/env python3
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTROL = re.compile(r'^(\s*)(\}\s*else\s+if|else\s+if|if|for|while|\}\s*else|else)\b')
STARTS_CONTROL = re.compile(r'^\s*(if|for|while|do|switch)\b')
ATTACHED = re.compile(r'^\s*(/\*|//|\*|NO_UNROLL\b|\w+:;?$)')
ONE_LINE_FUNCTION = re.compile(r'^(?P<sig>[A-Za-z_][^;{}=]*\))\s*\{(?P<body>[^{}]*;)\s*\}\s*$')


TOP_BLOCK_SK = re.compile(r'^(?:fn|inline|kernel|spec|export|struct|enum|when)\b')
FN_DEF_SK = re.compile(r'^\s*(?:fn|inline|kernel|spec|export)\b')
STARTS_CONTROL_SK = re.compile(
    r'^\s*(?:[^#\s=][^=#]*=\s+block\b'
    r'|(?:(?:likely|unlikely)\s+)?if\b|when\b|where\b|block\b'
    r'|for\b|while\b|until\b|loop\b|do\b|step\b|unroll\s+for\b)'
)
ATTACHED_SK = re.compile(r'^\s*(?:#|@\w+)')
CONT_CHAIN_SK = re.compile(r'^\s*else\b')


SUPPORTED_SUFFIXES = frozenset({'.c', '.h', '.sk'})


def tracked_sources(arguments):
    if arguments:
        paths = [Path(a).resolve() for a in arguments]
        bad = [p for p in paths if p.suffix not in SUPPORTED_SUFFIXES]
        if bad:
            raise SystemExit('style.py only formats .c/.h/.sk files, got: ' + ', '.join(str(p) for p in bad))
        return paths
    out = subprocess.check_output(
        ['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', '*.c', '*.h', '*.sk'],
        cwd=ROOT,
    )
    return [ROOT / name for name in sorted(set(out.decode().split('\0'))) if name and (ROOT / name).exists()]


def split_statements(body):
    out, depth, cur, quote = [], 0, '', None
    for ch in body:
        cur += ch
        if quote:
            if ch == quote and not cur.endswith('\\' + quote):
                quote = None
            continue
        if ch in '"\'':
            quote = ch
        elif ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        elif ch == ';' and depth == 0:
            out.append(cur.strip())
            cur = ''
    if cur.strip():
        out.append(cur.strip())
    return out


def spread_functions(lines):
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = ONE_LINE_FUNCTION.match(line)
        if m and not line.startswith('#') and not line.lstrip().startswith(('if', 'for', 'while', 'else', 'do', 'switch', 'return')):
            indent = line[:len(line) - len(line.lstrip())]
            out.append(indent + m.group('sig').strip() + ' {')
            for stmt in split_statements(m.group('body')):
                out.append(indent + '    ' + stmt)
            out.append(indent + '}')
        elif re.match(r'^[A-Za-z_].*\)\s*$', line) and i + 1 < len(lines) and lines[i + 1] == '{':
            out.append(line.rstrip() + ' {')
            i += 1
        else:
            out.append(line)
        i += 1
    return out


def block_end(lines, i):
    depth = 0
    for k in range(i, len(lines)):
        depth += lines[k].count('{') - lines[k].count('}')
        if depth <= 0 and k > i or depth == 0 and lines[k].rstrip().endswith('}'):
            return k
    raise ValueError('block at line %d has no end' % (i + 1))


def condition_end(lines, i, col):
    depth = 0
    k, c = i, col
    while k < len(lines):
        line = lines[k]
        while c < len(line):
            ch = line[c]
            if ch == '(':
                depth += 1
            elif ch == ')':
                depth -= 1
                if depth == 0:
                    return k, c + 1
            c += 1
        k += 1
        c = 0
    raise ValueError('unbalanced condition at line %d' % (i + 1))


def code_of(line):
    return re.sub(r'\s*(/\*.*?\*/|//.*)\s*$', '', line)


def statement_end(lines, i):
    depth = 0
    k = i
    while k < len(lines):
        code = code_of(lines[k])
        depth += code.count('(') - code.count(')')
        if depth <= 0 and code.rstrip().endswith(';'):
            return k
        k += 1
    raise ValueError('statement at line %d has no end' % (i + 1))


def brace_bodies(lines):
    for i, line in enumerate(lines):
        m = CONTROL.match(line)
        if not m or line.lstrip().startswith(('#', '/*', '//', '*')):
            continue
        indent, head = m.group(1), m.group(2)
        kind = re.sub(r'\s+', ' ', head.strip())
        if kind in ('else', '} else'):
            rest = line[m.end():].strip()
            cond_line, after = i, line[m.end():]
        else:
            paren = line.index('(', m.end() - 1) if '(' in line[m.end() - 1:] else None
            if paren is None:
                continue
            cond_line, col = condition_end(lines, i, paren)
            after = lines[cond_line][col:]
            rest = after.strip()
        if rest.startswith('{') or rest == '' and cond_line + 1 < len(lines) and lines[cond_line + 1].strip().startswith('{'):
            continue
        if rest == '':
            body_start = cond_line + 1
            nested = STARTS_CONTROL.match(lines[body_start]) or lines[body_start].lstrip().startswith('else')
            if nested and not lines[body_start].rstrip().endswith('{'):
                continue
            if nested:
                body_end = block_end(lines, body_start)
                shift = len(lines[body_start]) - len(lines[body_start].lstrip())
                body = [l[shift:] if l.startswith(' ' * shift) else l.lstrip() for l in lines[body_start:body_end + 1]]
            else:
                body_end = statement_end(lines, body_start)
                body = [l.strip() for l in lines[body_start:body_end + 1]]
            head_lines = lines[i:cond_line + 1]
            head_lines[-1] = lines[cond_line][:col].rstrip() if kind not in ('else', '} else') else line.rstrip()
            tail = body_end + 1
        else:
            if STARTS_CONTROL.match(rest) or rest.startswith('else'):
                continue
            if not code_of(rest).endswith(';'):
                continue
            body = [rest]
            head_lines = lines[i:cond_line + 1]
            head_lines[-1] = (lines[cond_line][:col] if kind not in ('else', '} else') else line[:m.end()]).rstrip()
            tail = cond_line + 1
        new = head_lines[:-1] + [head_lines[-1] + ' {'] + [indent + '    ' + b for b in body] + [indent + '}']
        if tail < len(lines) and re.match(r'^\s*else\b', lines[tail]) and lines[tail].strip() != '':
            new[-1] = indent + '} ' + lines[tail].strip()
            tail += 1
        return lines[:i] + new + lines[tail:], True
    return lines, False


def blank_lines(lines):
    out = []
    for i, line in enumerate(lines):
        if line.strip() == '':
            if not out or out[-1].strip() == '' or out[-1].rstrip().endswith('{'):
                continue
            nxt = next((l for l in lines[i + 1:] if l.strip() != ''), '')
            if nxt.lstrip().startswith('}'):
                continue
        out.append(line)
    lines, out = out, []
    for i, line in enumerate(lines):
        stripped = line.strip()
        prev = out[-1] if out else ''
        if STARTS_CONTROL.match(line) and not stripped.startswith('}') and out and prev.strip() != '' \
                and not prev.rstrip().endswith('{') and not prev.lstrip().startswith('#'):
            k = len(out)
            while k > 0 and ATTACHED.match(out[k - 1]) and not out[k - 1].lstrip().startswith('*/'):
                k -= 1
            if k > 0 and out[k - 1].strip() != '' and not out[k - 1].rstrip().endswith('{') and not out[k - 1].lstrip().startswith('#'):
                out.insert(k, '')
        out.append(line)
        if re.match(r'^\s+\}(\s*while\s*\(.*\)\s*;)?\s*$', line) and i + 1 < len(lines):
            nxt = lines[i + 1]
            if nxt.strip() != '' and not nxt.lstrip().startswith(('}', 'else', '#')):
                out.append('')
        if line.startswith('}') and i + 1 < len(lines) and lines[i + 1].strip() != '' and not lines[i + 1].startswith(('}', '#')):
            out.append('')
    return out


def _sk_paren_delta(line):
    delta = 0
    quote = None
    esc = False
    for ch in line:
        if quote:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch == '#':
            break
        if ch in '"\'':
            quote = ch
        elif ch in '([{':
            delta += 1
        elif ch in ')]}':
            delta -= 1
    return delta


def _sk_indent(line):
    return len(line) - len(line.lstrip(' '))


def _is_do_while_tail(line):
    s = line.lstrip(' ')
    return bool(re.match(r'^while\b', s)) and not s.rstrip().endswith(':')


def format_sk(text):
    raw_lines = [line.expandtabs(4).rstrip() for line in text.split('\n')]

    # Pass 1: collapse blank runs to 1, strip leading/trailing blanks,
    # strip blanks right after `:` (block opener) or right before `else`/do-`while`.
    out = []
    for i, line in enumerate(raw_lines):
        if line == '':
            if not out or out[-1] == '' or out[-1].endswith(':'):
                continue
            nxt = next((l for l in raw_lines[i + 1:] if l != ''), '')
            if CONT_CHAIN_SK.match(nxt) or _is_do_while_tail(nxt):
                continue
        out.append(line)
    while out and out[-1] == '':
        out.pop()

    # Pass 2: insert 2 blank lines around top-level definitions and function defs,
    # and 1 blank line around nested control blocks / after dedents.
    lines, out = out, []
    pdepth = 0
    prev_code_indent = 0
    prev_was_do_while = False
    for line in lines:
        if line == '':
            if out and out[-1] != '' and not out[-1].endswith(':'):
                out.append('')
            continue

        cur_ind = _sk_indent(line)
        in_parens = (pdepth > 0)
        is_cont = bool(CONT_CHAIN_SK.match(line)) or _is_do_while_tail(line)

        if not in_parens and out:
            n_blanks = 0
            if TOP_BLOCK_SK.match(line) or FN_DEF_SK.match(line):
                n_blanks = 2
            elif cur_ind == 0 and prev_code_indent > 0 and not is_cont:
                n_blanks = 2
            elif cur_ind < prev_code_indent and not is_cont:
                n_blanks = 1
            elif prev_was_do_while and not is_cont:
                n_blanks = 1
            elif cur_ind > 0 and STARTS_CONTROL_SK.match(line) and not _is_do_while_tail(line):
                n_blanks = 1

            if n_blanks:
                k = len(out)
                # Keep attached decorators and comments glued to the block they introduce.
                while k > 0 and out[k - 1] != '' and _sk_indent(out[k - 1]) == cur_ind and ATTACHED_SK.match(out[k - 1]):
                    k -= 1
                # Count existing blank lines immediately before k.
                b = k
                while b > 0 and out[b - 1] == '':
                    b -= 1
                if b > 0 and not out[b - 1].endswith(':'):
                    have = k - b
                    if have < n_blanks:
                        for _ in range(n_blanks - have):
                            out.insert(k, '')

        out.append(line)
        pdepth = max(0, pdepth + _sk_paren_delta(line))
        if pdepth == 0:
            prev_code_indent = cur_ind
            prev_was_do_while = _is_do_while_tail(line)

    # Final cleanup: no trailing/leading blanks, no blank right after `:` or before chain continuations,
    # cap blank runs at 2 (before functions/top-level blocks) or 1 (elsewhere).
    final = []
    i = 0
    while i < len(out):
        if out[i] != '':
            final.append(out[i])
            i += 1
            continue
        j = i
        while j < len(out) and out[j] == '':
            j += 1
        if final and j < len(out) and not final[-1].endswith(':'):
            nxt = out[j]
            if not CONT_CHAIN_SK.match(nxt) and not _is_do_while_tail(nxt):
                # Allow 2 blank lines when the run precedes a top-level/function definition (or its attached @/#).
                m = j
                nxt_ind = _sk_indent(nxt)
                while m < len(out) and out[m] != '' and _sk_indent(out[m]) == nxt_ind and ATTACHED_SK.match(out[m]):
                    m += 1
                want_two = (
                    (m < len(out) and (TOP_BLOCK_SK.match(out[m]) or FN_DEF_SK.match(out[m])))
                    or (nxt_ind == 0 and _sk_indent(final[-1]) > 0)
                )
                keep = min(j - i, 2 if want_two else 1)
                final.extend([''] * keep)
        i = j
    result = '\n'.join(final)
    return result + '\n' if result else '\n'


def format_source(text, suffix='.c'):
    if suffix == '.sk':
        return format_sk(text)
    lines = text.split('\n')
    lines = spread_functions(lines)
    changed = True
    rounds = 0
    while changed and rounds < 1000:
        lines, changed = brace_bodies(lines)
        rounds += 1
    lines = blank_lines(lines)
    result = '\n'.join(lines)
    return result if result.endswith('\n') else result + '\n'


def main():
    check = '--check' in sys.argv
    files = tracked_sources([a for a in sys.argv[1:] if a != '--check'])
    differ = []
    for path in files:
        before = path.read_text()
        after = format_source(before, path.suffix)
        if after != before:
            differ.append(path)
            if not check:
                path.write_text(after)
    if check and differ:
        print('would change: ' + ', '.join(str(p.relative_to(ROOT)) for p in differ))
        sys.exit(1)


if __name__ == '__main__':
    main()
