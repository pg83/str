"""Kernel DSL (.sk v2) frontend: indentation-based syntax, type inference, and capability checking."""
import re
import sys
from dataclasses import replace
from pathlib import Path

from . import caps, ctype as T, infer, mangle
from .ast import Decl, Expr, Init, Stmt, Unit, cast, const, decay
from .builtins import BUILTINS
from .source import Error, Token, literal

_LINE_TOKEN = re.compile(
    r'(?P<space>[^\S\n]+)|'
    r'(?P<comment>#[^\n]*)|'
    r'(?P<ident>[A-Za-z_][A-Za-z_0-9]*)|'
    r'(?P<number>0[xX][0-9a-fA-F_]+(?:[uUiI](?:8|16|32|64|size)?|[uUlL]+)?|'
    r'0[bB][01_]+(?:[uUiI](?:8|16|32|64|size)?|[uUlL]+)?|'
    r'[0-9][0-9_]*(?:[uUiI](?:8|16|32|64|size)?|[uUlL]+)?)|'
    r'(?P<string>"(?:[^"\\\n]|\\[^\n])*")|'
    r"(?P<char>'(?:[^'\\\n]|\\[^\n])*')|"
    r'(?P<punct>>>=|<<=|\.\.|->|<=|>=|==|!=|<<|>>|'
    r'\+=|-=|\*=|/=|%=|&=|\|=|\^=|[{}\[\]();,:?~!+*/%&|^<>=.@\-])'
)

PRIMITIVES = {
    'void': T.VOID, 'bool': T.BOOL,
    'i8': T.CHAR, 'u8': T.UCHAR, 'i16': T.SHORT, 'u16': T.USHORT,
    'i32': T.INT, 'u32': T.UINT, 'i64': T.LONG, 'u64': T.ULONG,
    'isize': T.LONG, 'usize': T.ULONG,
    'v16': T.V128, 'v32': T.V256, 'v64': T.V512,
    'm8': T.UCHAR, 'm16': T.USHORT, 'm32': T.UINT, 'm64': T.ULLONG,
}

CONSTANTS = {
    'SIZE_MAX': (T.ULONG, 0xffffffffffffffff),
    'PTRDIFF_MAX': (T.ULONG, 0x7fffffffffffffff),
    'true': (T.BOOL, 1),
    'false': (T.BOOL, 0),
    'null': (T.pointer(T.VOID), 0),
}

_ASSIGN = {'=', '+=', '-=', '*=', '/=', '%=', '<<=', '>>=', '&=', '|=', '^='}
_PREC = {
    **{s: 2 for s in _ASSIGN},
    'or': 4, 'and': 5, '|': 6, '^': 7, '&': 8,
    '==': 9, '!=': 9, '<': 10, '>': 10, '<=': 10, '>=': 10,
    '<<': 11, '>>': 11, '+': 12, '-': 12, '*': 13, '/': 13, '%': 13,
}

VEC_PFX = {128: ('_mm', 'si128'), 256: ('_mm256', 'si256'), 512: ('_mm512', 'si512')}
ISA_CONF = {
    'sse2': (T.V128, 16, False),
    'sse42': (T.V128, 16, False),
    'avx2': (T.V256, 32, False),
    'evex': (T.V256, 32, True),
    'evex512': (T.V512, 64, True),
}
ISA_UNITS = ('sse2', 'sse42', 'avx2', 'evex', 'evex512')
ISA_RANK = {name: idx for idx, name in enumerate(ISA_UNITS)}

_KEYWORDS = {
    'fn', 'inline', 'kernel', 'spec', 'export', 'struct', 'enum', 'type', 'const', 'var', 'extern',
    'if', 'else', 'likely', 'unlikely', 'when', 'unroll', 'for', 'in', 'while', 'until',
    'loop', 'do', 'step', 'return', 'tail', 'break', 'continue', 'block', 'where',
    'and', 'or', 'not', 'mut', 'noalias', 'cstr', 'some', 'none', 'true', 'false', 'null',
    'sizeof', 'comptime',
}


class _IsaRank(int):
    """Sentinel int subtype for ISA tier comparisons (isa < avx2, isa == evex512)."""


def lex_sk(text, path='<string>'):
    """Indentation-sensitive lexer producing NEWLINE, INDENT, DEDENT tokens outside brackets."""
    tokens = []
    path = str(path)
    indent_stack = [0]
    paren_depth = 0
    lines = text.splitlines()
    for lineno, raw in enumerate(lines, 1):
        # Measure leading whitespace when outside brackets.
        i = 0
        n = len(raw)
        while i < n and raw[i] in (' ', '\t'):
            if raw[i] == '\t':
                Token('', '\t', path, lineno, i + 1).error('tabs are not allowed for indentation')
            i += 1
        # Skip blank and comment-only lines.
        if i == n or raw[i] == '#':
            continue
        if paren_depth == 0:
            indent = i
            if indent > indent_stack[-1]:
                indent_stack.append(indent)
                tokens.append(Token('indent', '<INDENT>', path, lineno, 1))
            elif indent < indent_stack[-1]:
                while indent < indent_stack[-1]:
                    indent_stack.pop()
                    tokens.append(Token('dedent', '<DEDENT>', path, lineno, 1))
                if indent != indent_stack[-1]:
                    Token('', raw[:i], path, lineno, 1).error('inconsistent indentation')
        pos = i
        emitted = False
        while pos < n:
            m = _LINE_TOKEN.match(raw, pos)
            if m is None:
                Token('', raw[pos], path, lineno, pos + 1).error('unrecognized character %r' % raw[pos])
            kind, value = m.lastgroup, m.group()
            if kind not in ('space', 'comment'):
                if kind == 'punct':
                    if value in '([{':
                        paren_depth += 1
                    elif value in ')]}':
                        paren_depth -= 1
                        if paren_depth < 0:
                            Token(kind, value, path, lineno, pos + 1).error('unmatched %r' % value)
                tokens.append(Token(kind, value, path, lineno, pos + 1))
                emitted = True
            pos = m.end()
        if emitted and paren_depth == 0:
            tokens.append(Token('newline', '\n', path, lineno, n + 1))
    if paren_depth != 0:
        Token('eof', '', path, len(lines) + 1, 1).error('unclosed bracket/parenthesis at EOF')
    end_line = len(lines) + 1
    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(Token('dedent', '<DEDENT>', path, end_line, 1))
    return tokens


def parse_number(token):
    text = token.text.replace('_', '')
    m = re.match(r'^(0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)(.*)$', text)
    digits, suffix = m.group(1), m.group(2)
    base = 16 if digits.lower().startswith('0x') else 2 if digits.lower().startswith('0b') else 10
    val = int(digits, base)
    if suffix in PRIMITIVES:
        return val, PRIMITIVES[suffix], False
    if suffix:
        return val, T.integer_type(digits + suffix, val), False
    return val, T.integer_type(digits, val), True


def coerce_untyped(expr, target_ty, explicit=False):
    """Coerce a polymorphic untyped integer literal to target_ty if possible."""
    if not expr.untyped or target_ty.kind != 'int':
        return expr
    if expr.kind == 'int':
        val = T.convert_integer(expr.value, target_ty)
        if not explicit and not target_ty.is_bool and val != expr.value:
            expr.token.error('integer literal %d does not fit in %s (use explicit %s(...))' % (expr.value, target_ty, target_ty))
        return Expr('int', target_ty, expr.token, value=val)
    return cast(expr, target_ty, explicit=explicit)


def builtin_expr(name, tok, args):
    b = BUILTINS[name]
    params = b.params
    if len(args) != len(params):
        tok.error('%s expects %d arguments, got %d' % (name, len(params), len(args)))
    args = [cast(coerce_untyped(a, p), p) if p is not None else decay(a) for a, p in zip(args, params)]
    for i, lo, hi in b.immediates:
        v = const(args[i])
        if v is None or not lo <= v <= hi:
            args[i].token.error('intrinsic argument %d must be constant in [%d, %d]' % (i + 1, lo, hi))
    res = args[0].type if b.result == 'arg0' else b.result
    fn_ty = T.pointer(T.function(res, [a.type for a in args]))
    callee = Expr('var', fn_ty, tok, value=Decl(name, fn_ty.base, tok, builtin=b))
    return Expr('call', res, tok, (callee, *args), b)


def is_option_type(ty):
    return ty.kind == 'tuple' and 'option' in ty.qualifiers and len(ty.params) == 2 and ty.params[0] == T.BOOL


def option_type(inner):
    return T.tuple_type([T.BOOL, inner]).qualify('option')


def unify_types(pattern, actual, mapping):
    """Unify parametric type pattern with actual argument type to infer generic type parameters."""
    if pattern.kind == 'tparam':
        name = pattern.base
        if name in mapping:
            return T.compatible(mapping[name], actual)
        mapping[name] = actual
        return True
    if pattern.kind == 'ptr' and actual.kind == 'ptr':
        return unify_types(pattern.base.plain, actual.base.plain, mapping)
    if pattern.kind == 'function' and actual.kind == 'function':
        if len(pattern.params) != len(actual.params):
            return False
        if not unify_types(pattern.base, actual.base, mapping):
            return False
        return all(unify_types(p, a, mapping) for p, a in zip(pattern.params, actual.params))
    if pattern.kind == 'array' and actual.kind == 'array':
        return unify_types(pattern.base, actual.base, mapping)
    if pattern.kind == 'tuple' and actual.kind == 'tuple' and len(pattern.params) == len(actual.params):
        return all(unify_types(p, a, mapping) for p, a in zip(pattern.params, actual.params))
    return True


def _subst_tparams(ty, mapping):
    if ty is None:
        return None
    if ty.kind == 'tparam':
        return mapping.get(ty.base, ty)
    if ty.kind == 'ptr':
        nb = _subst_tparams(ty.base, mapping)
        return replace(ty, base=nb) if nb is not ty.base else ty
    if ty.kind == 'array':
        nb = _subst_tparams(ty.base, mapping)
        return replace(ty, base=nb) if nb is not ty.base else ty
    if ty.kind == 'pack':
        nb = _subst_tparams(ty.base, mapping)
        return T.pack_type(nb, ty.count) if nb is not ty.base else ty
    if ty.kind == 'tuple':
        nps = tuple(_subst_tparams(p, mapping) for p in ty.params)
        return replace(ty, params=nps) if nps != ty.params else ty
    if ty.kind == 'function':
        nb = _subst_tparams(ty.base, mapping)
        nps = tuple(_subst_tparams(p, mapping) for p in ty.params)
        return replace(ty, base=nb, params=nps) if (nb is not ty.base or nps != ty.params) else ty
    return ty


class SKParser:
    def __init__(self, path, defines=None, includes=None, isa='sse2', unit=None):
        self.path = Path(path).resolve()
        self.is_pkg = self.path.is_dir()
        self.unit_name = unit or (isa if self.is_pkg else self.path.stem)
        self.unit_isa = isa if isa in ISA_CONF else 'sse2'
        self._raw_defines = dict(defines or {})
        self.defines = set(k for k, v in self._raw_defines.items() if str(v) not in ('0', ''))
        self.includes = [Path(p).absolute() for p in (includes or ())]
        self.dependencies = set() if self.is_pkg else {self.path}
        self.current_file = self.path
        self.records = {}
        self.types = dict(PRIMITIVES)
        self.active_isa = self.unit_isa
        self.active_vec = T.V128
        self.active_w = 16
        self.active_evex = False
        self.set_active_isa(self.unit_isa)
        self.declarations = []
        self.definitions = []
        self.scopes = [{}]
        self.spec_scope = {}
        self.comptime_env = []
        self.comptime_specs = {}
        self.lazy_bodies = {}
        self.lazy_globals = {}
        self.parsed_bodies = set()
        self.work_bodies = []
        self.func = None
        self.loops = 0
        self.named_blocks = {}
        self.frozen_step_vars = set()
        self.hm = None
        self.hm_ret = None
        self.hm_solved = {}
        self._hm_iter_stack = []
        self._hm_saw_ret_val = False
        self._eager_stack = set()
        self._tmp_id = 0
        self.tokens = []
        self.i = 0

    def _hm_key(self, tok):
        return (id(tok), tuple(self._hm_iter_stack))

    def set_active_isa(self, isa_name, width_override=None):
        vty, w, evex = ISA_CONF[isa_name]
        if width_override is not None:
            w = width_override
            vty = {16: T.V128, 32: T.V256, 64: T.V512}[w]
        self.active_isa = isa_name
        self.active_vec = vty
        self.active_w = w
        self.active_evex = evex
        self.types['vec'] = vty
        self.types['mask'] = T.mask_type(w, evex)
        self.types['mask16'] = T.mask_type(16, evex)
        self.types['mask32'] = T.mask_type(32, evex)
        self.types['mask64'] = T.mask_type(64, True)
        self.types['pack4'] = T.pack_type(vty, 4)
        self.types['pack2'] = T.pack_type(vty, 2)

    @property
    def token(self):
        return self.tokens[self.i]

    def prev(self):
        return self.tokens[self.i - 1] if self.i > 0 else self.tokens[0]

    def peek(self, offset=1):
        k = self.i + offset
        return self.tokens[k] if k < len(self.tokens) else self.tokens[-1]

    def take(self, text):
        if self.token.text == text:
            t = self.token
            self.i += 1
            return t
        return None

    def take_kind(self, kind):
        if self.token.kind == kind:
            t = self.token
            self.i += 1
            return t
        return None

    def skip_newlines(self):
        while self.token.kind == 'newline':
            self.i += 1

    def expect(self, text):
        t = self.take(text)
        if t is None:
            self.token.error('expected %r, got %r' % (text, self.token.text))
        return t

    def expect_kind(self, kind):
        t = self.take_kind(kind)
        if t is None:
            self.token.error('expected %s, got %r' % (kind, self.token.text))
        return t

    def expect_eol(self):
        if self.token.kind in ('newline', 'dedent', 'eof'):
            if self.token.kind == 'newline':
                self.i += 1
            return
        self.token.error('expected end of line, got %r' % self.token.text)

    def ident(self):
        t = self.token
        if t.kind != 'ident':
            t.error('expected identifier, got %r' % t.text)
        self.i += 1
        return t

    def _fresh(self, prefix):
        self._tmp_id += 1
        return '__%s_%d' % (prefix, self._tmp_id)

    def _demand(self, decl):
        if decl in self.lazy_bodies and decl not in self.parsed_bodies:
            fpath, toks, body_idx = self.lazy_bodies[decl]
            self.parsed_bodies.add(decl)
            self.work_bodies.append((fpath, toks, body_idx, decl, self.unit_isa, None, None, None))
        elif decl in self.lazy_globals:
            fpath, toks, start, storage, attrs, readonly, sym_name = self.lazy_globals.pop(decl)
            saved = (self.current_file, self.tokens, self.i, self.scopes, self.hm, self.hm_ret, self.hm_solved, self._hm_iter_stack)
            try:
                self.current_file, self.tokens, self.i = fpath, toks, start
                self.scopes = [self.scopes[0]]
                self.hm, self.hm_ret, self.hm_solved, self._hm_iter_stack = None, None, {}, []
                self.parse_global(storage, attrs, readonly, scope=self.scopes[0], sym_name=sym_name)
            finally:
                self.current_file, self.tokens, self.i, self.scopes, self.hm, self.hm_ret, self.hm_solved, self._hm_iter_stack = saved

    def _export_c_name(self, decl_name, attrs):
        spec = attrs.get('export_c')
        if spec is None:
            return None
        cname, guard = spec
        if guard is not None and guard not in self.defines:
            return None
        return decl_name if cname is True else cname

    def lookup_comptime(self, name):
        for env in reversed(self.comptime_env):
            if name in env:
                return env[name]
        return None

    def isa_attr(self, attr_tok):
        _, w, evex = ISA_CONF[self.active_isa]
        rank = ISA_RANK[self.active_isa]
        table = {
            'BYTES': (w, T.ULONG),
            'PACK2_BYTES': (2 * w, T.ULONG),
            'PACK4_BYTES': (4 * w, T.ULONG),
            'EVEX': (evex, T.BOOL),
            'AVX512': (evex, T.BOOL),
            'AVX2': (rank >= 2, T.BOOL),
            'SSE42': (rank >= 1, T.BOOL),
            'RANK': (rank, T.INT),
        }
        res = table.get(attr_tok.text)
        if res is None:
            attr_tok.error('unknown isa attribute .' + attr_tok.text)
        return res

    def eval_comptime(self, prec=1, stop_gt=False):
        t = self.token
        self.i += 1
        if t.kind == 'number':
            val, _, _ = parse_number(t)
            lhs = val
        elif t.text == 'true':
            lhs = True
        elif t.text == 'false':
            lhs = False
        elif t.text == 'W':
            lhs = self.active_w
        elif t.text == '(':
            lhs = self.eval_comptime()
            self.expect(')')
        elif t.text in ('not', '!', '~', '+', '-'):
            v = self.eval_comptime(15)
            if isinstance(v, _IsaRank):
                t.error('cannot apply %r to ISA value' % t.text)
            if t.text in ('not', '!'):
                lhs = not bool(v)
            elif t.text == '~':
                lhs = ~int(v)
            elif t.text == '+':
                lhs = +int(v)
            else:
                lhs = -int(v)
        elif t.text == 'defined' and self.token.text == '(':
            self.expect('(')
            flag = self.ident().text
            self.expect(')')
            lhs = flag in self.defines
        elif t.text == 'isa':
            if self.take('.'):
                lhs, _ = self.isa_attr(self.ident())
            else:
                lhs = _IsaRank(ISA_RANK[self.active_isa])
        elif t.text in ISA_RANK:
            lhs = _IsaRank(ISA_RANK[t.text])
        elif t.text in self.types and self.types[t.text].kind in ('vector', 'pack', 'int', 'tparam') and self.token.text == '.':
            e = self.type_assoc(t)
            v = const(e)
            if v is None:
                t.error('non-constant compile-time expression')
            lhs = bool(v) if e.type == T.BOOL else v
        elif t.text in self.types:
            lhs = self.types[t.text]
        elif t.kind == 'ident':
            ct = self.lookup_comptime(t.text)
            if ct is not None:
                lhs = ct[0]
            else:
                d = self.lookup(t.text)
                if d is not None and ('const_val' in d.storage or 'enum' in d.storage):
                    lhs = bool(d.init) if d.type == T.BOOL else d.init
                else:
                    t.error('unknown compile-time identifier %r' % t.text)
        else:
            t.error('expected compile-time expression, got %r' % t.text)

        ct_prec = {
            'or': 4, 'and': 5, '|': 6, '^': 7, '&': 8,
            '==': 9, '!=': 9, '<': 10, '>': 10, '<=': 10, '>=': 10,
            '<<': 11, '>>': 11, '+': 12, '-': 12, '*': 13, '/': 13, '%': 13,
        }
        while True:
            op = self.token
            if stop_gt and op.text == '>':
                break
            p = ct_prec.get(op.text, -1)
            if p < prec:
                break
            self.i += 1
            rhs = self.eval_comptime(p + 1, stop_gt=stop_gt)
            is_isa_l, is_isa_r = isinstance(lhs, _IsaRank), isinstance(rhs, _IsaRank)
            if is_isa_l or is_isa_r:
                if not (is_isa_l and is_isa_r) or op.text not in ('==', '!=', '<', '<=', '>', '>='):
                    op.error('invalid ISA comparison %r' % op.text)
            is_ty_l, is_ty_r = isinstance(lhs, T.Type), isinstance(rhs, T.Type)
            if is_ty_l or is_ty_r:
                if not (is_ty_l and is_ty_r) or op.text not in ('==', '!='):
                    op.error('invalid type comparison %r' % op.text)
            if op.text == 'or':
                lhs = bool(lhs) or bool(rhs)
            elif op.text == 'and':
                lhs = bool(lhs) and bool(rhs)
            elif op.text == '==':
                lhs = (lhs == rhs)
            elif op.text == '!=':
                lhs = (lhs != rhs)
            elif op.text == '<':
                lhs = (lhs < rhs)
            elif op.text == '<=':
                lhs = (lhs <= rhs)
            elif op.text == '>':
                lhs = (lhs > rhs)
            elif op.text == '>=':
                lhs = (lhs >= rhs)
            elif op.text == '|':
                lhs = int(lhs) | int(rhs)
            elif op.text == '^':
                lhs = int(lhs) ^ int(rhs)
            elif op.text == '&':
                lhs = int(lhs) & int(rhs)
            elif op.text == '<<':
                lhs = int(lhs) << int(rhs)
            elif op.text == '>>':
                lhs = int(lhs) >> int(rhs)
            elif op.text == '+':
                lhs = int(lhs) + int(rhs)
            elif op.text == '-':
                lhs = int(lhs) - int(rhs)
            elif op.text == '*':
                lhs = int(lhs) * int(rhs)
            elif op.text == '/':
                if int(rhs) == 0:
                    op.error('compile-time division by zero')
                lhs = int(lhs) // int(rhs)
            elif op.text == '%':
                if int(rhs) == 0:
                    op.error('compile-time modulo by zero')
                lhs = int(lhs) % int(rhs)
        return lhs

    def lookup_local(self, name):
        for s in reversed(self.scopes[1:]):
            if name in s:
                return s[name]
        return None

    def lookup(self, name):
        d = self.lookup_local(name)
        if d is not None:
            return d
        d = self.scopes[0].get(name)
        if d is not None:
            self._demand(d)
            return d
        if name.endswith('_jcc'):
            base = self.scopes[0].get(name[:-4])
            if base is not None and base.type.kind == 'function' and mangle.is_mangled(base.name):
                jname = mangle.with_variant(base.name, jcc=True)
                d = Decl(jname, base.type, base.token, frozenset({'extern'}), dict(base.attrs), base.params)
                self.scopes[0][name] = d
                self.declarations.append(d)
                return d
        return None

    def bind(self, d, replace_ok=False, scope=None, key=None):
        scope = self.scopes[-1] if scope is None else scope
        k = d.name if key is None else key
        old = scope.get(k)
        if old is not None:
            in_local = (scope is self.scopes[-1] and len(self.scopes) != 1)
            if in_local or not T.compatible(old.type, d.type) or (old.body is not None and d.body is not None and not replace_ok):
                d.token.error('conflicting declaration of ' + k)
            if d.type.kind == 'array' and d.type.count is not None:
                old.type = d.type
            if 'static' not in d.storage and 'static' in old.storage:
                old.storage = old.storage - {'static'}
            if 'extern' not in d.storage and 'extern' in old.storage:
                old.storage = old.storage - {'extern'}
            if d.init is not None:
                if old.init is not None:
                    d.token.error('redefinition of ' + k)
                old.init = d.init
            old.attrs.update(d.attrs)
            return old
        scope[k] = d
        return d

    def _collect_package(self):
        pkg_dir = self.path if self.is_pkg else self.path.parent
        paths = []
        seen = set()

        def add(p):
            rp = p.resolve()
            if rp not in seen and p.is_file() and p.suffix == '.sk':
                seen.add(rp)
                paths.append(p)

        for p in sorted(pkg_dir.glob('*.sk')):
            add(p)
        for inc in self.includes:
            if inc.is_file():
                add(inc)
            elif inc.is_dir():
                for p in sorted(inc.glob('*.sk')):
                    add(p)
        if not self.is_pkg:
            add(self.path)

        def rank(p):
            if p.stem == 'common':
                return (0, p.name)
            if p.stem == 'configs':
                return (2, p.name)
            return (1, p.name)

        paths.sort(key=rank)
        for p in paths:
            self.dependencies.add(p)

        def load_tokens(p, text=None):
            src_text = p.read_text() if text is None else text
            return [*lex_sk(src_text, path=str(p)), Token('eof', '', str(p))]

        sources = [(p, load_tokens(p)) for p in paths]
        has_configs = any(p.stem == 'configs' for p, _ in sources)
        owned = set() if self.is_pkg else {self.path}
        if self.unit_name == 'root' and not has_configs and any(p.stem == 'common' for p, _ in sources):
            dev_dir = str(Path(__file__).resolve().parent.parent)
            if dev_dir not in sys.path:
                sys.path.insert(0, dev_dir)
            import rules
            cfg_path = (pkg_dir / 'configs.sk').resolve()
            text = rules.make(pkg_dir)
            sources.append((cfg_path, load_tokens(cfg_path, text)))
            has_configs = True
        extern_kernel_sources = []
        if self.unit_name == 'root':
            for p, toks in sources:
                if p.stem != 'configs':
                    for u in ISA_UNITS:
                        extern_kernel_sources.append((p, u, toks))
        self._extern_kernel_sources = extern_kernel_sources
        return sources, owned, has_configs

    def _is_chain_stmt(self):
        t = self.token.text
        if t in ('if', 'when', 'where', 'while', 'until', 'loop', 'do', 'for', 'block'):
            return True
        if t in ('likely', 'unlikely') and self.peek().text == 'if':
            return True
        if t == 'unroll' and self.peek().text == 'for':
            return True
        return False

    def _is_top_chain(self):
        return self.token.text in ('when', 'fn', 'inline', 'kernel', 'spec', 'export', 'struct', 'enum')

    def skip_indented_block(self):
        has_else_owner = False
        has_do_tail = False
        if not self.take(':'):
            if not (self._is_chain_stmt() or self._is_top_chain() or self.token.text == 'step'):
                self.token.error("expected ':' or chained block header, got %r" % self.token.text)
            depth_p = 0
            while self.token.kind not in ('newline', 'dedent', 'eof'):
                if self.token.text in '([{':
                    depth_p += 1
                elif self.token.text in ')]}':
                    depth_p -= 1
                elif depth_p == 0:
                    if self.token.text in ('if', 'when'):
                        has_else_owner = True
                    elif self.token.text == 'do':
                        has_do_tail = True
                if self.token.text == ':' and depth_p == 0 and self.peek().kind == 'newline':
                    self.i += 1
                    break
                self.i += 1
            else:
                self.token.error("expected ':' before end of chained block header")
        self.expect_kind('newline')
        self.expect_kind('indent')
        depth = 1
        while self.token.kind != 'eof' and depth > 0:
            if self.token.kind == 'indent':
                depth += 1
            elif self.token.kind == 'dedent':
                depth -= 1
            self.i += 1
        if has_do_tail:
            self.skip_newlines()
            if self.take('while'):
                while self.token.kind not in ('newline', 'dedent', 'eof'):
                    self.i += 1
                self.take_kind('newline')
        if has_else_owner:
            while True:
                self.skip_newlines()
                if not self.take('else'):
                    break
                self.skip_indented_block()

    def _scan_when(self, walk, walk_one):
        taken = False
        while True:
            cond = bool(self.eval_comptime())
            if not taken and cond:
                taken = True
                if self.take(':'):
                    self.expect_kind('newline')
                    self.expect_kind('indent')
                    walk()
                    self.expect_kind('dedent')
                elif self._is_top_chain():
                    walk_one()
                else:
                    self.token.error("expected ':' or chained declaration after when condition, got %r" % self.token.text)
            else:
                self.skip_indented_block()
            self.skip_newlines()
            if self.take('else'):
                if self.take('when'):
                    continue
                if not taken:
                    if self.take(':'):
                        self.expect_kind('newline')
                        self.expect_kind('indent')
                        walk()
                        self.expect_kind('dedent')
                    elif self._is_top_chain():
                        walk_one()
                    else:
                        self.token.error("expected ':' or chained declaration after else, got %r" % self.token.text)
                else:
                    self.skip_indented_block()
            break

    def _scan_file(self, fpath, toks):
        self.current_file, self.tokens, self.i = fpath, toks, 0
        items = []

        def walk_one():
            if self.take('when'):
                self._scan_when(walk, walk_one)
                return
            attrs = self.parse_attrs()
            self.skip_newlines()
            is_ext = bool(self.take('extern'))
            kind = self.token.text
            if kind in ('inline', 'kernel', 'spec', 'export'):
                self.i += 1
                if kind == 'inline':
                    attrs['always_inline'] = True
                elif kind == 'kernel':
                    attrs.setdefault('kernel_root', True)
                elif kind == 'spec':
                    attrs['spec_kw'] = True
                elif kind == 'export':
                    attrs.setdefault('export_c', (True, None))
                self.take('fn')
                kind = 'fn'
            elif kind in ('struct', 'enum', 'type', 'fn', 'const', 'var'):
                self.i += 1
            else:
                self.token.error('unexpected token %r at top level' % self.token.text)
            start = self.i
            items.append((fpath, toks, attrs, is_ext, kind, start))
            self.skip_item()

        def walk():
            while self.token.kind not in ('eof', 'dedent'):
                if self.take_kind('newline'):
                    continue
                walk_one()

        walk()
        return items

    def skip_item(self):
        while self.token.kind not in ('eof', 'dedent'):
            if self.token.kind == 'newline':
                self.i += 1
                if self.token.kind == 'indent':
                    depth = 1
                    self.i += 1
                    while self.token.kind != 'eof' and depth > 0:
                        if self.token.kind == 'indent':
                            depth += 1
                        elif self.token.kind == 'dedent':
                            depth -= 1
                        self.i += 1
                return
            self.i += 1

    def parse_file(self):
        sources, owned, has_configs = self._collect_package()
        extern_kernel_sources = self._extern_kernel_sources
        items = []
        for fpath, toks in sources:
            items.extend(self._scan_file(fpath, toks))

        # Pass 1A: forward struct names, enums, type aliases, scalar consts, struct layouts.
        pending_structs = []
        pending_consts = []
        for idx, (fpath, toks, attrs, is_ext, kind, start) in enumerate(items):
            if kind == 'struct':
                self.current_file, self.tokens, self.i = fpath, toks, start
                sname = self.ident()
                self.records.setdefault(sname.text, T.Record(sname.text))
                if self.token.text == ':':
                    pending_structs.append((fpath, toks, start))
        for idx, (fpath, toks, attrs, is_ext, kind, start) in enumerate(items):
            self.current_file, self.tokens, self.i = fpath, toks, start
            if kind == 'enum':
                self.parse_enum()
            elif kind == 'type':
                name = self.ident()
                self.expect('=')
                ty, _ = self.parse_type_with_cap()
                self.types[name.text] = ty
                self.expect_eol()
            elif kind == 'const' and not is_ext and self._export_c_name('', attrs) is None:
                pending_consts.append((idx, fpath, toks, start))

        handled_consts = set()
        while pending_consts:
            remaining = []
            progressed = False
            for idx, fpath, toks, start in pending_consts:
                self.current_file, self.tokens, self.i = fpath, toks, start
                try:
                    cname = self.ident()
                    ty = self.parse_type() if self.take(':') else None
                    if not self.take('=') or self.token.text in ('{', '['):
                        continue
                    init = self.initializer()
                    if init.expr is not None and (ty is None or ty.kind in ('int', 'ptr')):
                        val = const(init.expr)
                        if val is not None:
                            cty = ty if ty is not None else init.expr.type
                            val = T.convert_integer(val, cty) if cty.kind == 'int' else val
                            self.bind(Decl(cname.text, cty, cname, frozenset({'const_val'}), init=val))
                            handled_consts.add(idx)
                            progressed = True
                            continue
                except Error:
                    remaining.append((idx, fpath, toks, start))
            if not progressed:
                break
            pending_consts = remaining

        while pending_structs:
            remaining = []
            progressed = False
            last_err = None
            for fpath, toks, start in pending_structs:
                self.current_file, self.tokens, self.i = fpath, toks, start
                try:
                    self.parse_struct()
                    progressed = True
                except Error as e:
                    last_err = e
                    remaining.append((fpath, toks, start))
            if not progressed:
                raise last_err
            pending_structs = remaining

        # Pass 1B: function signatures & global declarations.
        pending_globals = []
        self.set_active_isa(self.unit_isa)
        for fpath, target_isa, toks in extern_kernel_sources:
            self.set_active_isa(target_isa)
            for _, _, attrs, is_ext, kind, start in self._scan_file(fpath, toks):
                if kind != 'fn' or not attrs.get('kernel_root') or attrs.get('always_inline') or attrs.get('spec') or attrs.get('spec_kw'):
                    continue
                self.current_file, self.tokens, self.i = fpath, toks, start
                fn_name, fn_ty, name, params, fn_attrs, _, ct_params = self._parse_fn_sig(dict(attrs))
                if ct_params:
                    continue
                sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params], kernel=True, isa=target_isa)
                alias = mangle.logical_isa_name(fn_name, target_isa)
                d = self.bind(Decl(sym, fn_ty, name, frozenset({'extern'}), fn_attrs, params), scope=self.scopes[0], key=alias)
                if d not in self.declarations:
                    self.declarations.append(d)
                if fn_name not in self.scopes[0]:
                    usym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params], kernel=True, isa=None)
                    du = self.bind(Decl(usym, fn_ty, name, frozenset({'extern'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
                    if du not in self.declarations:
                        self.declarations.append(du)
        self.set_active_isa(self.unit_isa)
        for idx, (fpath, toks, attrs, is_ext, kind, start) in enumerate(items):
            if idx in handled_consts or kind in ('enum', 'type', 'struct'):
                continue
            self.current_file, self.tokens, self.i = fpath, toks, start
            is_owned = fpath in owned
            if kind == 'fn':
                self._pass1_fn(fpath, toks, start, dict(attrs), is_ext, is_owned)
            elif kind in ('const', 'var'):
                readonly = (kind == 'const')
                gname = self.ident()
                cname = self._export_c_name(gname.text, attrs)
                if cname is not None:
                    g_attrs = {**attrs, 'export_c_active': cname}
                    if self.unit_name == 'root' or is_owned:
                        pending_globals.append((fpath, toks, start, frozenset(), g_attrs, readonly, cname))
                    else:
                        if self.take(':'):
                            ty = self.parse_type()
                            if readonly:
                                ty = self.qualify_const(ty)
                            d = self.bind(Decl(cname, ty, gname, frozenset({'extern'}), g_attrs), scope=self.scopes[0], key=gname.text)
                            if d not in self.declarations:
                                self.declarations.append(d)
                elif is_ext:
                    if self.take(':'):
                        ty = self.parse_type()
                        if readonly:
                            ty = self.qualify_const(ty)
                        d = self.bind(Decl(gname.text, ty, gname, frozenset({'extern'}), dict(attrs)), scope=self.scopes[0], key=gname.text)
                        if d not in self.declarations:
                            self.declarations.append(d)
                else:
                    sym_name = mangle.mangle_data(fpath.stem, gname.text)
                    if is_owned and self.unit_name not in ISA_UNITS and self.unit_name != 'root':
                        pending_globals.append((fpath, toks, start, frozenset({'static'}), dict(attrs), readonly, sym_name))
                    elif self.take(':'):
                        ty = self.parse_type()
                        if readonly:
                            ty = self.qualify_const(ty)
                        d = self.bind(Decl(sym_name, ty, gname, frozenset({'static'}), dict(attrs)), scope=self.scopes[0], key=gname.text)
                        self.lazy_globals[d] = (fpath, toks, start, frozenset({'static'}), dict(attrs), readonly, sym_name)

        if not has_configs and self.unit_name != 'root' and 'str_table' in self.records and 'str_table' not in self.scopes[0]:
            ty = T.Type('struct', base=self.records['str_table'])
            d = self.bind(Decl('str_table', ty, Token('ident', 'str_table', str(self.path)), frozenset({'extern'})), scope=self.scopes[0], key='str_table')
            if d not in self.declarations:
                self.declarations.append(d)

        pending_globals.sort(key=lambda g: (0 if g[0].stem == 'configs' else 1))
        for fpath, toks, start, storage, attrs, readonly, sym_name in pending_globals:
            self.current_file, self.tokens, self.i = fpath, toks, start
            self.parse_global(storage, attrs, readonly, scope=self.scopes[0], sym_name=sym_name)

        while self.work_bodies:
            fpath, toks, body_idx, decl, target_isa, opt_w, ct_env, ct_types = self.work_bodies.pop(0)
            self.current_file, self.tokens, self.i = fpath, toks, body_idx
            self.set_active_isa(target_isa, opt_w)
            saved_types = {}
            if ct_types:
                for k, v in ct_types.items():
                    saved_types[k] = self.types.get(k)
                    self.types[k] = v
            if ct_env:
                self.comptime_env.append(ct_env)
            try:
                self._parse_fn_body(decl)
            finally:
                if ct_env:
                    self.comptime_env.pop()
                for k, old in saved_types.items():
                    if old is None:
                        self.types.pop(k, None)
                    else:
                        self.types[k] = old
        self.set_active_isa(self.unit_isa)
        self.current_file = self.path
        return Unit(str(self.path), self.declarations, self.records, self.dependencies, self.definitions)

    def parse_attrs(self):
        attrs = {}
        while True:
            self.skip_newlines()
            if not self.take('@'):
                break
            name = self.ident()
            if name.text in ('inline', 'always_inline'):
                attrs['always_inline'] = True
            elif name.text == 'noinline':
                attrs['noinline'] = True
            elif name.text == 'ctor':
                attrs['constructor'] = True
            elif name.text == 'export_c':
                cname = True
                guard = None
                if self.take('('):
                    if self.token.kind == 'string':
                        cname = literal(self.token).decode()
                        self.i += 1
                    else:
                        cname = self.ident().text
                    if self.take(','):
                        guard = self.ident().text
                    self.expect(')')
                attrs['export_c'] = (cname, guard)
            elif name.text == 'cold':
                attrs['cold'] = True
            elif name.text == 'aligned':
                self.expect('(')
                e = self.expr()
                v = const(e)
                if v is None or v <= 0 or v & (v - 1):
                    e.token.error('alignment must be a positive power of two')
                self.expect(')')
                attrs['aligned'] = v
            elif name.text == 'unroll':
                self.expect('(')
                e = self.expr()
                v = const(e)
                self.expect(')')
                attrs['nounroll'] = (v == 1)
            elif name.text == 'kernel':
                attrs['kernel_root'] = True
                if self.take('('):
                    fam = self.ident().text
                    if self.take(','):
                        lo = const(self.expr())
                        self.expect('..')
                        hi = const(self.expr())
                        attrs['kernel'] = (fam, lo, hi)
                    attrs['kernel_root'] = fam
                    self.expect(')')
            elif name.text == 'returns':
                self.expect('(')
                attrs['returns_name'] = self.ident().text
                self.expect(')')
            elif name.text == 'iv':
                self.expect('(')
                mode = self.ident()
                if mode.text not in ('separate', 'merged'):
                    mode.error('@iv expects separate or merged')
                self.expect(')')
                attrs['separate_ivs'] = (mode.text == 'separate')
            elif name.text == 'spec':
                spec_slot = True
                if self.take('('):
                    spec_slot = self.ident().text
                    self.expect(')')
                attrs['spec'] = spec_slot
            else:
                name.error('unknown attribute @' + name.text)
            self.take_kind('newline')
        return attrs

    def _scan_bracket_tokens(self):
        """Capture tokens inside [...] without evaluating them yet (for pointer span bounds)."""
        start = self.i
        depth = 1
        while self.token.kind != 'eof' and depth > 0:
            if self.token.text == '[':
                depth += 1
            elif self.token.text == ']':
                depth -= 1
                if depth == 0:
                    break
            self.i += 1
        end = self.i
        self.expect(']')
        return self.tokens[start:end]

    def parse_type(self, auto_tparams=None):
        ty, _ = self.parse_type_with_cap(auto_tparams=auto_tparams)
        return ty

    def expect_gt(self):
        if self.token.text == '>>':
            t = self.token
            t1 = replace(t, text='>')
            t2 = replace(t, text='>', column=t.column + 1)
            self.tokens = [*self.tokens[:self.i], t1, t2, *self.tokens[self.i + 1:]]
        return self.expect('>')

    def take_gt(self):
        if self.token.text == '>>':
            t = self.token
            t1 = replace(t, text='>')
            t2 = replace(t, text='>', column=t.column + 1)
            self.tokens = [*self.tokens[:self.i], t1, t2, *self.tokens[self.i + 1:]]
        return self.take('>')

    def parse_type_with_cap(self, auto_tparams=None):
        """Parse a v2 type and optional pointer capability descriptor."""
        if self.take('?'):
            inner, cap = self.parse_type_with_cap(auto_tparams=auto_tparams)
            if inner.kind == 'ptr':
                ncap = dict(cap or {'kind': 'ptr'})
                ncap['nullable'] = True
                return inner, ncap
            return option_type(inner), None
        if self.take('('):
            first = self.parse_type(auto_tparams=auto_tparams)
            if not self.take(','):
                self.expect(')')
                return first, None
            items = [first]
            if not self.take(')'):
                while True:
                    items.append(self.parse_type(auto_tparams=auto_tparams))
                    if self.take(')'):
                        break
                    self.expect(',')
            return T.tuple_type(items), None
        if self.take('*'):
            is_mut = False
            is_noalias = False
            while self.token.text in ('mut', 'const', 'noalias'):
                if self.take('mut'):
                    is_mut = True
                elif self.take('const'):
                    is_mut = False
                elif self.take('noalias'):
                    is_noalias = True
            inner = self.parse_type(auto_tparams=auto_tparams)
            ptr = T.pointer(inner if is_mut else inner.qualify('const'))
            if is_noalias:
                ptr = ptr.qualify('noalias')
            cap = {'kind': 'ptr', 'writable': is_mut}
            if self.take('['):
                len_toks = self._scan_bracket_tokens()
                cap = {'kind': 'span', 'len_toks': len_toks, 'writable': is_mut}
            return ptr, cap
        if self.take('['):
            if self.take(']'):
                count = None
            else:
                e = self.expr()
                count = const(e)
                if count is None or count <= 0:
                    e.token.error('array bound must be a positive integer constant')
                self.expect(']')
            return T.array(self.parse_type(auto_tparams=auto_tparams), count), None
        if self.take('fn'):
            self.expect('(')
            params = []
            if not self.take(')'):
                while True:
                    if self.token.kind == 'ident' and self.peek().text == ':':
                        self.i += 2
                    params.append(self.parse_type(auto_tparams=auto_tparams).decay())
                    if self.take(')'):
                        break
                    self.expect(',')
            ret = self.parse_type(auto_tparams=auto_tparams) if self.take('->') else T.VOID
            return T.pointer(T.function(ret, params)), None
        if self.take('cstr'):
            ty = T.pointer(T.UCHAR.qualify('const'))
            if self.take('['):
                self.expect('..')
                len_toks = self._scan_bracket_tokens()
                return ty, {'kind': 'bounded', 'len_toks': len_toks, 'writable': False}
            return ty, {'kind': 'cstr', 'writable': False}
        t = self.ident()
        if t.text in ('vec', 'mask') and self.take('<'):
            we = self.eval_comptime(stop_gt=True)
            w = int(we) if isinstance(we, int) and not isinstance(we, (_IsaRank, bool)) else None
            if w not in (16, 32, 64):
                t.error('%s<W> expects W in 16, 32, 64' % t.text)
            self.expect_gt()
            if t.text == 'vec':
                return {16: T.V128, 32: T.V256, 64: T.V512}[w], None
            return T.mask_type(w, self.active_evex or w == 64), None
        if t.text == 'pack' and self.take('<'):
            ke = self.eval_comptime(stop_gt=True)
            k = int(ke) if isinstance(ke, int) and not isinstance(ke, (_IsaRank, bool)) else None
            if k is None or k <= 0:
                t.error('pack<K, V> expects positive K')
            vty = self.active_vec
            if self.take(','):
                vty = self.parse_type(auto_tparams=auto_tparams)
            self.expect_gt()
            if vty.kind != 'vector':
                t.error('pack element must be a vector type')
            return T.pack_type(vty, k), None
        if t.text in self.types:
            return self.types[t.text], None
        if t.text in self.records:
            return T.Type('struct', base=self.records[t.text]), None
        if auto_tparams is not None and len(t.text) == 1 and 'A' <= t.text <= 'Z' and t.text != 'W':
            auto_tparams.setdefault(t.text, t)
            return T.Type('tparam', base=t.text), None
        t.error('unknown type ' + t.text)

    def parse_struct(self):
        name = self.ident()
        rec = self.records.setdefault(name.text, T.Record(name.text))
        if not self.take(':'):
            self.expect_eol()
            return
        self.expect_kind('newline')
        self.expect_kind('indent')
        fields = []
        while not self.take_kind('dedent'):
            if self.take_kind('newline'):
                continue
            fname = self.ident()
            self.expect(':')
            ftype = self.parse_type()
            fields.append((fname.text, ftype))
            self.expect_eol()
        try:
            rec.complete(fields)
        except ValueError as e:
            name.error(str(e))

    def parse_enum(self):
        if self.token.kind == 'ident':
            self.i += 1
        self.expect(':')
        self.expect_kind('newline')
        self.expect_kind('indent')
        val = 0
        while not self.take_kind('dedent'):
            if self.take_kind('newline'):
                continue
            name = self.ident()
            if self.take('='):
                e = self.expr()
                val = const(e)
                if val is None:
                    name.error('enum value is not constant')
            self.bind(Decl(name.text, T.INT, name, frozenset({'enum'}), init=val))
            val += 1
            self.expect_eol()

    def _parse_requires_list(self, req_exprs, params):
        pnames = {p.name: idx for idx, p in enumerate(params) if p.name}
        conds = []
        disjoint = []
        param_aligns = {}
        cap_reqs = []
        for e in req_exprs:
            if e.kind == 'domain_disjoint':
                a, b = e.args
                if a.kind == 'var' and b.kind == 'var' and a.value.name in pnames and b.value.name in pnames:
                    disjoint.append((pnames[a.value.name], pnames[b.value.name]))
                continue
            if e.kind == 'domain_aligned':
                p_expr, al = e.args[0], e.value
                if p_expr.kind == 'var' and p_expr.value.name in pnames:
                    idx = pnames[p_expr.value.name]
                    param_aligns[idx] = max(param_aligns.get(idx, 1), al)
                else:
                    cap_reqs.append(('aligned_expr', p_expr, al))
                conds.append(e.args[1])
                continue
            if e.kind == 'cap_only':
                cap_reqs.append(e.value)
                continue
            conds.append(e)
        return conds, disjoint, param_aligns, cap_reqs

    def _pass1_fn(self, fpath, toks, start, attrs, is_ext, is_owned):
        is_spec_kw = attrs.pop('spec_kw', False)
        if is_spec_kw or attrs.get('spec'):
            if self.unit_name != 'sse2' and not is_owned:
                return
            fn_name, fn_ty, name, params, fn_attrs, has_body, _ = self._parse_fn_sig(attrs)
            if is_spec_kw:
                fn_attrs['spec'] = fn_name
                spec_key = 'spec_' + fn_name
            else:
                spec_key = fn_name
            if has_body:
                sym = mangle.mangle_fn(fpath.stem, spec_key, [p.type for p in params])
                d = self.bind(Decl(sym, fn_ty, name, frozenset({'static'}), fn_attrs, params), scope=self.spec_scope, key=spec_key)
                if d not in self.declarations:
                    self.declarations.append(d)
                d.params = params
                self.parsed_bodies.add(d)
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, None, None))
            return

        sig_idx = self.i
        fn_name, fn_ty, name, params, fn_attrs, has_body, ct_params = self._parse_fn_sig(attrs)
        if ct_params:
            if not has_body:
                name.error('generic/comptime function %s must have a body' % fn_name)
            if not fn_attrs.get('always_inline'):
                name.error('generic/comptime function %s must be inline' % fn_name)
            fn_attrs['comptime_template'] = (fpath, toks, sig_idx, self.i, params, fn_ty.base, dict(fn_attrs), ct_params)
            self.bind(Decl(fn_name, fn_ty, name, frozenset({'static', 'inline'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
            return

        if not has_body or is_ext:
            cname = self._export_c_name(fn_name, fn_attrs) or fn_name
            d = self.bind(Decl(cname, fn_ty, name, frozenset({'extern'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
            if d not in self.declarations:
                self.declarations.append(d)
            return

        if fn_attrs.get('always_inline'):
            sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params],
                                   isa=self.unit_isa if self.unit_name in ISA_UNITS else None)
            d = self.bind(Decl(sym, fn_ty, name, frozenset({'static', 'inline'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
            if d not in self.declarations:
                self.declarations.append(d)
            d.params = params
            self.lazy_bodies[d] = (fpath, toks, self.i)
            return

        cname = self._export_c_name(fn_name, fn_attrs)
        if cname is not None:
            fn_attrs['export_c_active'] = cname
            if self.unit_name == 'root' or is_owned:
                d = self.bind(Decl(cname, fn_ty, name, frozenset(), fn_attrs, params), scope=self.scopes[0], key=fn_name)
                if d not in self.declarations:
                    self.declarations.append(d)
                d.params = params
                self.parsed_bodies.add(d)
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, None, None))
            else:
                d = self.bind(Decl(cname, fn_ty, name, frozenset({'extern'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
                if d not in self.declarations:
                    self.declarations.append(d)
            return

        if fn_attrs.get('constructor'):
            sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params])
            if self.unit_name == 'root' or is_owned:
                d = self.bind(Decl(sym, fn_ty, name, frozenset({'static'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
                if d not in self.declarations:
                    self.declarations.append(d)
                d.params = params
                self.parsed_bodies.add(d)
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, None, None))
            return

        if fn_attrs.get('kernel_root'):
            if self.unit_name in ISA_UNITS or is_owned:
                sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params], kernel=True, isa=self.unit_isa)
                d = self.bind(Decl(sym, fn_ty, name, frozenset(), fn_attrs, params), scope=self.scopes[0], key=fn_name)
                if d not in self.declarations:
                    self.declarations.append(d)
                d.params = params
                self.parsed_bodies.add(d)
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, None, None))
            return

        sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params],
                               isa=self.unit_isa if self.unit_name in ISA_UNITS else None)
        d = self.bind(Decl(sym, fn_ty, name, frozenset({'static'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
        if d not in self.declarations:
            self.declarations.append(d)
        d.params = params
        if is_owned and self.unit_name not in ISA_UNITS and self.unit_name != 'root':
            self.parsed_bodies.add(d)
            self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, None, None))
        else:
            self.lazy_bodies[d] = (fpath, toks, self.i)

    def _parse_fn_sig(self, attrs, ct_types=None):
        saved_tparams = {}
        ct_params = []  # list of (kind: 'type'|'val', name, ty_or_None)
        auto_tparams = {} if (ct_types is None and attrs.get('always_inline')) else None
        try:
            if ct_types:
                for k, v in ct_types.items():
                    saved_tparams[k] = self.types.get(k)
                    self.types[k] = v
            name = self.ident()
            fn_name = name.text
            # Optional explicit generic / comptime parameter list: fn foo<T, const nt: bool>(...)
            if self.take('<'):
                while True:
                    if self.take('const'):
                        cname = self.ident()
                        self.expect(':')
                        cty = self.parse_type()
                        ct_params.append(('val', cname.text, cty))
                    else:
                        tname = self.ident()
                        ct_params.append(('type', tname.text, None))
                        if ct_types is None:
                            if tname.text not in saved_tparams:
                                saved_tparams[tname.text] = self.types.get(tname.text)
                            self.types[tname.text] = T.Type('tparam', base=tname.text)
                    if self.take('>'):
                        break
                    self.expect(',')
            self.expect('(')
            params = []
            if not self.take(')'):
                while True:
                    ptok = self.token
                    if self.token.kind == 'ident' and self.peek().text == ':':
                        pname = self.ident().text
                        self.expect(':')
                        raw_pty, cap = self.parse_type_with_cap(auto_tparams=auto_tparams)
                    elif self.token.kind == 'ident' and self.peek().text in (',', ')') and attrs.get('always_inline'):
                        pname = self.ident().text
                        tp_name = '__P_' + pname
                        if ct_types and tp_name in ct_types:
                            raw_pty, cap = ct_types[tp_name], None
                        else:
                            tp = T.Type('tparam', base=tp_name)
                            if auto_tparams is not None:
                                auto_tparams[tp_name] = tp
                            raw_pty, cap = tp, None
                    else:
                        pname = ''
                        raw_pty, cap = self.parse_type_with_cap(auto_tparams=auto_tparams)
                    p_attrs = {'noalias': True} if 'noalias' in raw_pty.qualifiers else {}
                    pty = raw_pty.decay()
                    params.append(Decl(pname, pty, ptok, attrs=p_attrs, cap=cap))
                    if self.take(')'):
                        break
                    self.expect(',')
            ret = T.VOID
            ret_cap = None
            has_explicit_ret = False
            if self.take('->'):
                has_explicit_ret = True
                p_by_name = {p.name: (idx, p) for idx, p in enumerate(params) if p.name}
                if self.token.kind == 'ident' and self.token.text in p_by_name and self.token.text not in self.types and self.token.text not in self.records:
                    rtok = self.ident()
                    idx, pdecl = p_by_name[rtok.text]
                    ret = pdecl.type
                    attrs['returns_param'] = idx
                else:
                    ret, ret_cap = self.parse_type_with_cap(auto_tparams=auto_tparams)
            elif attrs.get('always_inline') and (self.token.text == ':' or self._is_chain_stmt()) and self._body_has_return_expr(self.i):
                attrs['infer_ret'] = True
            if ret_cap is not None:
                attrs['ret_cap'] = ret_cap
            if 'returns_name' in attrs:
                rname = attrs.pop('returns_name')
                for idx, p in enumerate(params):
                    if p.name == rname:
                        attrs['returns_param'] = idx
                        break
                else:
                    name.error('@returns(%s): no parameter named %s' % (rname, rname))
            # Auto-inferred generic type parameters (e.g. A, B, R in call_regime, or untyped inline params).
            if auto_tparams:
                for tp in auto_tparams:
                    if not any(n == tp for _, n, _ in ct_params):
                        ct_params.append(('auto_type', tp, None))
            fn_ty = T.function(ret, [p.type for p in params])
            has_body = (self.token.text == ':' or self._is_chain_stmt())
            if not has_body:
                self.expect_eol()
            return fn_name, fn_ty, name, params, attrs, has_body, ct_params
        finally:
            for k, old in saved_tparams.items():
                if old is None:
                    self.types.pop(k, None)
                else:
                    self.types[k] = old

    def _eval_cap_tokens(self, toks):
        saved = (self.tokens, self.i)
        try:
            self.tokens = [*toks, Token('eof', '', str(self.current_file))]
            self.i = 0
            return self.expr()
        finally:
            self.tokens, self.i = saved

    def _body_has_return_expr(self, start_idx):
        """Return True if the indented suite starting at start_idx (':' or chained header) contains `return <expr>` or `tail`."""
        k = start_idx
        n = len(self.tokens)
        depth_p = 0
        while k < n and self.tokens[k].kind not in ('newline', 'dedent', 'eof'):
            txt = self.tokens[k].text
            if txt in '([{':
                depth_p += 1
            elif txt in ')]}':
                depth_p -= 1
            elif txt == ':' and depth_p == 0 and k + 1 < n and self.tokens[k + 1].kind == 'newline':
                k += 1
                break
            k += 1
        if k >= n or self.tokens[k].kind != 'newline':
            return False
        k += 1
        if k >= n or self.tokens[k].kind != 'indent':
            return False
        depth = 1
        k += 1
        while k < n and depth > 0:
            tk = self.tokens[k]
            if tk.kind == 'indent':
                depth += 1
            elif tk.kind == 'dedent':
                depth -= 1
            elif tk.text == 'return' and k + 1 < n and self.tokens[k + 1].kind not in ('newline', 'dedent', 'eof'):
                return True
            elif tk.text == 'tail':
                return True
            k += 1
        return False

    def _parse_body_eager(self, decl, fpath, toks, body_idx, ct_env=None, ct_types=None):
        """Parse a callee function body immediately to resolve an inferred return type."""
        if decl in self.parsed_bodies:
            return
        if decl in self._eager_stack:
            decl.token.error('recursive inline function %s requires explicit -> return type' % decl.name)
        self._eager_stack.add(decl)
        saved = (
            self.current_file, self.tokens, self.i, self.func, self.named_blocks,
            self.scopes, self.hm, self.hm_ret, self.hm_solved, self._hm_iter_stack,
            self._hm_saw_ret_val, self.frozen_step_vars, self.loops,
        )
        saved_types = {}
        try:
            self.current_file, self.tokens, self.i = fpath, toks, body_idx
            self.scopes = [self.scopes[0]]
            self.hm, self.hm_ret, self.hm_solved = None, None, {}
            self._hm_iter_stack = []
            self._hm_saw_ret_val = False
            self.frozen_step_vars = set()
            self.loops = 0
            if ct_types:
                for k, v in ct_types.items():
                    saved_types[k] = self.types.get(k)
                    self.types[k] = v
            if ct_env:
                self.comptime_env.append(ct_env)
            try:
                self.parsed_bodies.add(decl)
                self._parse_fn_body(decl)
            finally:
                if ct_env:
                    self.comptime_env.pop()
        finally:
            for k, old in saved_types.items():
                if old is None:
                    self.types.pop(k, None)
                else:
                    self.types[k] = old
            (
                self.current_file, self.tokens, self.i, self.func, self.named_blocks,
                self.scopes, self.hm, self.hm_ret, self.hm_solved, self._hm_iter_stack,
                self._hm_saw_ret_val, self.frozen_step_vars, self.loops,
            ) = saved
            self._eager_stack.discard(decl)

    def _parse_fn_body(self, d):
        params = d.params
        self.func, self.named_blocks = d, {}
        self.frozen_step_vars = set()
        self.scopes.append({})
        for p in params:
            if not p.name:
                p.token.error('function definition needs named parameters')
            self.bind(p)
        # Resolve symbolic span/bounded length expressions inside parameter capabilities.
        for p in params:
            if p.cap and 'len_toks' in p.cap:
                le = self._eval_cap_tokens(p.cap['len_toks'])
                cv = const(le)
                if cv is not None:
                    p.cap['len'] = cv
                elif le.kind == 'var':
                    p.cap['len'] = le.value.name
                else:
                    p.cap['len'] = le

        body_start = self.i
        saved_tmp = self._tmp_id

        # Pass 1: Constraint-based Hindley-Milner type inference over the function body.
        hm = infer.InferContext(self.active_vec, self.active_evex)
        infer_ret = bool(d.attrs.get('infer_ret'))
        ret_key = ('__ret__', id(d))
        if infer_ret:
            hm_ret = hm.fresh_any(d.token, 'return type of ' + d.name)
            hm.bind_decl(ret_key, hm_ret)
        else:
            hm_ret = d.type.base
        self.hm = hm
        self.hm_ret = hm_ret
        self.hm_solved = {}
        self._hm_iter_stack = []
        self._hm_saw_ret_val = False
        try:
            if self.take(':'):
                self.expect_kind('newline')
                self.expect_kind('indent')
                while not self.take_kind('dedent'):
                    if self.token.kind == 'eof':
                        self.token.error('unfinished block')
                    if self.take_kind('newline'):
                        continue
                    self.stmt()
            elif self._is_chain_stmt():
                self.stmt()
            else:
                self.token.error("expected ':' or chained block header, got %r" % self.token.text)
            if infer_ret and not self._hm_saw_ret_val:
                hm.unify(hm_ret, T.VOID, d.token)
            solved = hm.solve()
        finally:
            self.hm = None
            self.hm_ret = None
            self._hm_iter_stack = []

        if infer_ret:
            inferred_ret = solved[ret_key]
            d.type = T.function(inferred_ret, [p.type for p in params])

        # Pass 2: Concrete elaboration using solved HM types.
        self.i = body_start
        self._tmp_id = saved_tmp
        self.named_blocks = {}
        self.frozen_step_vars = set()
        self.scopes.pop()
        self.scopes.append({})
        for p in params:
            self.bind(p)
        self.hm_solved = solved
        try:
            body = []
            if self.take(':'):
                tok = self.prev()
                self.expect_kind('newline')
                self.expect_kind('indent')
                while not self.take_kind('dedent'):
                    if self.token.kind == 'eof':
                        self.token.error('unfinished block')
                    if self.take_kind('newline'):
                        continue
                    s = self.stmt()
                    if isinstance(s, list):
                        body.extend(s)
                    else:
                        body.append(s)
            elif self._is_chain_stmt():
                tok = self.token
                s = self.stmt()
                if isinstance(s, list):
                    body.extend(s)
                else:
                    body.append(s)
            else:
                self.token.error("expected ':' or chained block header, got %r" % self.token.text)
        finally:
            self.hm_solved = {}
            self._hm_iter_stack = []

        # A `where ...:` block that wraps the entire function body lifts into the function contract.
        cur = Stmt('block', tok, tuple(body))
        req_exprs = []
        while True:
            if cur.kind == 'block' and len(cur.args) == 1 and cur.args[0].kind in ('block', 'where'):
                cur = cur.args[0]
                continue
            if cur.kind == 'where':
                req_exprs.extend(cur.value)
                cur = cur.args[1]
                continue
            break
        if req_exprs:
            conds, disj, p_aligns, cap_reqs = self._parse_requires_list(req_exprs, params)
            if disj:
                d.attrs['disjoint'] = list(d.attrs.get('disjoint', ())) + disj
            for idx, al in p_aligns.items():
                params[idx].attrs['aligned'] = max(params[idx].attrs.get('aligned', 1), al)
            if conds:
                d.attrs['requires'] = conds
            if cap_reqs:
                d.attrs['cap_requires'] = cap_reqs
        d.body = cur if cur.kind == 'block' else Stmt('block', tok, (cur,))
        # Run flow-sensitive capability checker before accepting the function!
        caps.CapabilityChecker(d, active_w=self.active_w, strict=True).check()
        self.definitions.append(d)
        self.scopes.pop()
        self.func = None

    def _parse_where_pred(self):
        """Parse a single `where` clause predicate (boolean expr, nonoverlap, in_page, span, skip <= len(s))."""
        t = self.token
        if t.text == 'nonoverlap' and self.peek().text == '(':
            self.i += 1
            args = self.arg_list()
            if len(args) not in (2, 3):
                t.error('nonoverlap expects (d, s[, n])')
            return Expr('domain_disjoint', T.BOOL, t, (args[0], args[1]))
        if t.text == 'span' and self.peek().text == '(':
            self.i += 1
            args = self.arg_list()
            if len(args) != 2 or args[0].kind != 'var':
                t.error('span expects (ptr_var, len)')
            return Expr('cap_only', T.BOOL, t, value=('span', args[0].value.name, args[1]))
        if t.text == 'in_page' and self.peek().text == '(':
            self.i += 1
            args = self.arg_list()
            if len(args) == 2 and const(args[1]) is not None:
                if args[0].kind == 'var':
                    return Expr('cap_only', T.BOOL, t, value=('in_page', args[0].value.name, const(args[1])))
                return Expr('cap_only', T.BOOL, t, value=('in_page_expr', args[0], const(args[1])))
            t.error('in_page predicate expects (ptr, const_bytes)')
        if t.text == 'both_in_page' and self.peek().text == '(':
            self.i += 1
            args = self.arg_list()
            if len(args) == 3 and const(args[2]) is not None:
                return Expr('cap_only', T.BOOL, t, value=('both_in_page_expr', args[0], args[1], const(args[2])))
            t.error('both_in_page predicate expects (ptr_a, ptr_b, const_bytes)')
        # Handle `skip <= len(s)` or `len(s) >= k` where `s` is a cstr parameter.
        save = self.i
        try:
            e = self.expr()
            return e
        except Error:
            self.i = save
            lhs = self.expr(11)
            op = self.token.text
            if op in ('<=', '<', '>=', '>') and self.peek().text == 'len' and self.peek(2).text == '(':
                self.i += 2
                self.expect('(')
                svar = self.ident()
                self.expect(')')
                if op == '<=' and lhs.kind == 'var':
                    return Expr('cap_only', T.BOOL, t, value=('len_ge', svar.text, lhs.value.name))
                if op == '<=' and const(lhs) is not None:
                    return Expr('cap_only', T.BOOL, t, value=('len_ge', svar.text, const(lhs)))
            self.i = save
            return self.expr()

    def qualify_const(self, ty):
        if ty.kind == 'array':
            return T.array(self.qualify_const(ty.base), ty.count)
        return ty.qualify('const')

    def parse_global(self, storage, attrs, readonly, scope=None, sym_name=None):
        name = self.ident()
        ty = self.parse_type() if self.take(':') else None
        init = None
        if self.take('='):
            init = self.initializer()
        if readonly and 'static' in storage and 'extern' not in storage and init is not None and init.expr is not None:
            if ty is None or ty.kind in ('int', 'ptr'):
                val = const(init.expr)
                if val is not None:
                    cty = ty if ty is not None else init.expr.type
                    val = T.convert_integer(val, cty) if cty.kind == 'int' else val
                    self.bind(Decl(name.text, cty, name, frozenset({'const_val'}), init=val), scope=scope, key=name.text)
                    self.expect_eol()
                    return
        if ty is None:
            if init is None or init.expr is None:
                name.error('global %s needs an explicit type' % name.text)
            ty = init.expr.type
        if readonly:
            ty = self.qualify_const(ty)
        if init is not None:
            ty = self.check_init(ty, init)
        d = self.bind(Decl(sym_name or name.text, ty, name, storage, attrs, init=init), scope=scope, key=name.text)
        if d not in self.declarations:
            self.declarations.append(d)
        if 'extern' not in storage and d not in self.definitions:
            self.definitions.append(d)
        self.expect_eol()

    def initializer(self):
        tok = self.token
        if self.take('['):
            entries = []
            while not self.take(']'):
                entries.append(((), self.initializer()))
                self.take(',')
            return Init(tok, entries=entries)
        if not self.take('{'):
            return Init(tok, expr=self.expr())
        entries = []
        while not self.take('}'):
            path = []
            while self.token.text in ('.', '['):
                if self.take('.'):
                    path.append(self.ident().text)
                else:
                    self.expect('[')
                    e = self.expr()
                    idx = const(e)
                    if idx is None or idx < 0:
                        e.token.error('initializer index must be a nonnegative constant')
                    path.append(idx)
                    self.expect(']')
            if path:
                self.expect('=')
            entries.append((tuple(path), self.initializer()))
            self.take(',')
        return Init(tok, entries=entries)

    def check_init(self, type_, init):
        if init.expr is not None:
            if type_.kind == 'array' and type_.base.bits == 8 and init.expr.kind == 'string':
                n = len(init.expr.value) + 1
                if type_.count is None:
                    type_ = T.array(type_.base, n)
                elif type_.count < n - 1:
                    init.token.error('string initializer is too long')
            else:
                init.expr = cast(coerce_untyped(init.expr, type_.plain), type_.plain)
        elif type_.kind in ('array', 'struct'):
            cursor, count = 0, type_.count or 0
            for path, value in init.entries:
                current = type_
                if not path:
                    if type_.kind == 'array':
                        path = (cursor,)
                    else:
                        if cursor >= len(type_.base.fields):
                            value.token.error('too many struct initializers')
                        path = (type_.base.fields[cursor][0],)
                for designator in path:
                    if current.kind == 'array' and isinstance(designator, int):
                        if current.count is not None and designator >= current.count:
                            value.token.error('initializer index outside array')
                        current = current.base
                    elif current.kind == 'struct' and isinstance(designator, str):
                        try:
                            current = current.base.member(designator)[1]
                        except ValueError as e:
                            value.token.error(str(e))
                    else:
                        value.token.error('designator does not match ' + str(current))
                self.check_init(current, value)
                if type_.kind == 'array':
                    cursor = path[0] + 1
                    count = max(count, cursor)
                else:
                    cursor = next(i for i, f in enumerate(type_.base.fields) if f[0] == path[0]) + 1
            if type_.kind == 'array' and type_.count is None:
                type_ = T.array(type_.base, count)
        elif len(init.entries) == 1 and not init.entries[0][0]:
            self.check_init(type_, init.entries[0][1])
        else:
            init.token.error('expected a scalar initializer')
        init.type = type_
        return type_

    def block(self, new_scope=True):
        if new_scope:
            self.scopes.append({})
        body = []
        try:
            if self.take(':'):
                tok = self.prev()
                self.expect_kind('newline')
                self.expect_kind('indent')
                while not self.take_kind('dedent'):
                    if self.token.kind == 'eof':
                        self.token.error('unfinished block')
                    if self.take_kind('newline'):
                        continue
                    s = self.stmt()
                    if isinstance(s, list):
                        body.extend(s)
                    else:
                        body.append(s)
            elif self._is_chain_stmt():
                tok = self.token
                s = self.stmt()
                if isinstance(s, list):
                    body.extend(s)
                else:
                    body.append(s)
            else:
                self.token.error("expected ':' or chained block header, got %r" % self.token.text)
        finally:
            if new_scope:
                self.scopes.pop()
        return Stmt('block', tok, tuple(body))

    def parse_cond(self):
        e = self.expr()
        if self.hm is not None:
            return e
        if e.type.plain.kind == 'mask':
            b = self.mask_bits_expr(e, e.token)
            return Expr('binary', T.BOOL, e.token, (b, Expr('int', e.type.plain.mask_repr, e.token, value=0)), '!=')
        if not e.type.decay().scalar:
            e.token.error('condition must be scalar')
        return e

    def loop_body(self):
        self.loops += 1
        s = self.block()
        self.loops -= 1
        return s

    def _is_pattern_if(self):
        """Check for `if name = expr:` (not `==`)."""
        return self.token.kind == 'ident' and self.peek().text == '='

    def _parse_pattern_if(self, tok, hint):
        bname = self.ident()
        self.expect('=')
        rhs = self.expr()
        if self.hm is not None:
            self.scopes.append({})
            rty = self.hm.resolve(rhs.type)
            if rhs.kind in ('opt_first', 'opt_pack_first'):
                val_ty = T.ULONG
            elif infer.is_option_type(rty):
                val_ty = rty.params[1]
            elif rty.decay().kind == 'ptr':
                val_ty = rty.decay()
            else:
                val_ty = self.hm.fresh_any(bname, bname.text)
            bind_decl = self.bind(Decl(bname.text, val_ty, bname))
            yes_blk = self.block(new_scope=False)
            self.scopes.pop()
            no = self._parse_else_chain()
            return Stmt('if', tok, (rhs, yes_blk, no), value=hint)
        self.scopes.append({})
        pre = []
        if rhs.kind == 'opt_first':
            m_expr = rhs.args[0]
            m_decl = Decl(self._fresh('m'), m_expr.type.plain, tok, init=Init(tok, expr=m_expr))
            pre.append(Stmt('decl', tok, value=[m_decl]))
            m_var = Expr('var', m_decl.type, tok, value=m_decl)
            b = self.mask_bits_expr(m_var, tok)
            cond = Expr('binary', T.BOOL, tok, (b, Expr('int', m_decl.type.mask_repr, tok, value=0)), '!=')
            fn = '__builtin_ctzll' if m_decl.type.mask_repr.bits == 64 else '__builtin_ctz'
            val_expr = cast(builtin_expr(fn, tok, [b]), T.ULONG, explicit=True)
            val_ty = T.ULONG
        elif rhs.kind == 'opt_pack_first':
            p_expr, is_ne = rhs.args[0], rhs.value
            p_decl = Decl(self._fresh('p'), p_expr.type.plain, tok, init=Init(tok, expr=p_expr))
            pre.append(Stmt('decl', tok, value=[p_decl]))
            p_var = Expr('var', p_decl.type, tok, value=p_decl)
            vty = p_decl.type.base
            if is_ne:
                red = Expr('pack_reduce', vty, tok, (p_var,), 'or_reduce')
                if self.active_isa == 'avx2' and vty == T.V256:
                    tz = builtin_expr('_mm256_testz_si256', tok, [red, red])
                    cond = Expr('binary', T.BOOL, tok, (tz, Expr('int', T.INT, tok, value=0)), '==')
                else:
                    cm = self.make_vec_cmp(red, Expr('int', T.INT, tok, value=0), True, tok)
                    cond = Expr('binary', T.BOOL, tok, (self.mask_bits_expr(cm, tok), Expr('int', cm.type.mask_repr, tok, value=0)), '!=')
            else:
                red = Expr('pack_reduce', vty, tok, (p_var,), 'min_reduce')
                cm = self.make_vec_cmp(red, Expr('int', T.INT, tok, value=0), False, tok)
                cond = Expr('binary', T.BOOL, tok, (self.mask_bits_expr(cm, tok), Expr('int', cm.type.mask_repr, tok, value=0)), '!=')
            val_expr = Expr('pack_first', T.ULONG, tok, (p_var,), (is_ne, self.active_evex or vty == T.V512))
            val_ty = T.ULONG
        elif is_option_type(rhs.type):
            o_decl = Decl(self._fresh('opt'), rhs.type.plain, tok, init=Init(tok, expr=rhs))
            pre.append(Stmt('decl', tok, value=[o_decl]))
            o_var = Expr('var', o_decl.type, tok, value=o_decl)
            cond = Expr('tuple_get', T.BOOL, tok, (o_var,), 0)
            val_ty = rhs.type.params[1]
            val_expr = Expr('tuple_get', val_ty, tok, (o_var,), 1)
        elif rhs.type.decay().kind == 'ptr':
            p_ty = rhs.type.decay()
            p_decl = Decl(self._fresh('ptr'), p_ty, tok, init=Init(tok, expr=decay(rhs)))
            pre.append(Stmt('decl', tok, value=[p_decl]))
            p_var = Expr('var', p_ty, tok, value=p_decl)
            cond = Expr('binary', T.BOOL, tok, (p_var, Expr('int', p_ty, tok, value=0)), '!=')
            val_ty = p_ty
            val_expr = p_var
        else:
            rhs.token.error('if-binding requires first(...), ?T option, or nullable pointer, got %s' % rhs.type)
        bind_decl = self.bind(Decl(bname.text, val_ty, bname, init=Init(bname, expr=val_expr)))
        yes_blk = self.block(new_scope=False)
        self.scopes.pop()
        yes = Stmt('block', tok, (Stmt('decl', bname, value=[bind_decl]), *yes_blk.args))
        no = self._parse_else_chain()
        if_stmt = Stmt('if', tok, (cond, yes, no), value=hint)
        return [*pre, if_stmt] if pre else if_stmt

    def _parse_else_chain(self):
        self.skip_newlines()
        if self.take('else'):
            return self.block()
        return None

    def _parse_step_clause(self):
        """Parse `v1 += d1, v2 -= d2, ...` after `step` keyword."""
        steps = []
        while True:
            vtok = self.ident()
            d = self.lookup_local(vtok.text)
            if d is None:
                vtok.error('step variable %r must be declared before step' % vtok.text)
            if self.token.text not in ('+=', '-='):
                self.token.error("expected '+=' or '-=' in step header, got %r" % self.token.text)
            op_tok = self.token
            self.i += 1
            delta = self.expr(11)
            steps.append((d, vtok, op_tok, delta))
            if not self.take(','):
                break
        exprs = []
        for d, vtok, op_tok, delta in steps:
            vref = Expr('var', d.type, vtok, value=d)
            sub_op = replace(op_tok, text=op_tok.text[:-1])
            rhs = self.binary(sub_op, vref, delta)
            if self.hm is not None:
                self.hm.constrain_assign(d.type, rhs.type, op_tok)
                exprs.append(Expr('compound_assign', d.type.plain, op_tok, (vref, rhs)))
            else:
                if d.type.plain.kind == 'int':
                    cast(coerce_untyped(delta, d.type.plain), d.type.plain)
                exprs.append(Expr('compound_assign', d.type.plain, op_tok, (vref, cast(rhs, d.type.plain, explicit=True))))
        return steps, exprs

    def _combine_step_exprs(self, tok, exprs):
        comb = exprs[0]
        for se in exprs[1:]:
            comb = Expr('binary', se.type, tok, (comb, se), ',')
        return comb

    def _parse_step_block(self, in_loop):
        steps, step_exprs = self._parse_step_clause()
        step_names = {d.name for d, _, _, _ in steps}
        saved_frozen = set(self.frozen_step_vars)
        self.frozen_step_vars |= step_names
        if in_loop:
            self.loops += 1
        try:
            body = self.block(new_scope=True)
        finally:
            if in_loop:
                self.loops -= 1
            self.frozen_step_vars = saved_frozen
        step_meta = [(d, op_tok.text, delta) for d, _, op_tok, delta in steps]
        return body, step_meta, step_exprs

    def _parse_loop_body(self, in_loop=True):
        """Parse a loop body, optionally containing or chained with a sole `step ...:` block.

        Returns (body_stmt, step_meta_or_None, step_exprs_or_None).
        """
        if self.take('step'):
            return self._parse_step_block(in_loop)
        if self._is_chain_stmt():
            tok = self.token
            self.scopes.append({})
            if in_loop:
                self.loops += 1
            try:
                s = self.stmt()
            finally:
                if in_loop:
                    self.loops -= 1
                self.scopes.pop()
            stmts = tuple(s) if isinstance(s, list) else (s,)
            return Stmt('block', tok, stmts), None, None
        tok = self.expect(':')
        self.expect_kind('newline')
        self.expect_kind('indent')
        self.skip_newlines()
        if self.take('step'):
            body, step_meta, step_exprs = self._parse_step_block(in_loop)
            self.skip_newlines()
            if not self.take_kind('dedent'):
                self.token.error('step must be the sole block of a loop (no sibling statements allowed)')
            return body, step_meta, step_exprs
        self.scopes.append({})
        if in_loop:
            self.loops += 1
        body = []
        try:
            while not self.take_kind('dedent'):
                if self.token.kind == 'eof':
                    self.token.error('unfinished block')
                if self.take_kind('newline'):
                    continue
                s = self.stmt()
                if isinstance(s, list):
                    body.extend(s)
                else:
                    body.append(s)
        finally:
            if in_loop:
                self.loops -= 1
            self.scopes.pop()
        return Stmt('block', tok, tuple(body)), None, None

    def _is_block_expr_at(self, offset=0):
        t = self.peek(offset)
        return t.text in ('if', 'when', 'where', 'block') or (t.text in ('likely', 'unlikely') and self.peek(offset + 1).text == 'if')

    def _is_block_expr_start(self):
        return self._is_block_expr_at(0)

    def _parse_where_stmt(self, t):
        preds = []
        while self.token.kind not in ('eof', 'newline', 'dedent') and self.token.text != ':' and not self._is_chain_stmt():
            preds.append(self._parse_where_pred())
            if not self.take(','):
                break
        if not preds:
            t.error('where requires at least one predicate')
        body = self.block(new_scope=True)
        stmts = []
        for a in preds:
            if a.kind == 'domain_aligned':
                p_e, al = a.args[0], a.value
                cap_v = ('aligned', p_e.value.name, al) if p_e.kind == 'var' else ('aligned_expr', p_e, al)
                stmts.append(Stmt('assume', t, (a.args[1],), value=cap_v))
            elif a.kind == 'cap_only':
                stmts.append(Stmt('assume', t, (Expr('int', T.BOOL, t, value=1),), value=a.value))
            elif a.kind != 'domain_disjoint':
                stmts.append(Stmt('assume', t, (a,)))
        return Stmt('where', t, (Stmt('block', t, tuple(stmts)), body), value=tuple(preds))

    def _parse_named_block_stmt(self, t, sink=None):
        ltok = self.ident()
        name = ltok.text
        if name in self.named_blocks:
            ltok.error('duplicate active block label %r' % name)
        had_break = [False]
        self.named_blocks[name] = (sink, had_break)
        try:
            body = self.block(new_scope=True)
        finally:
            self.named_blocks.pop(name, None)
        if sink is not None and not self._is_diverging_stmt(body):
            body = self._emit_into_sink(body, sink, t)
        diverges = self._is_diverging_stmt(body) and not had_break[0]
        return Stmt('named_block', t, (body,), value=(name, diverges))

    def _parse_block_expr_stmt(self, sink=None):
        t = self.token
        if self.take('block'):
            return self._parse_named_block_stmt(t, sink=sink)
        if self.take('when'):
            return self._parse_when_stmt(t)
        if self.take('where'):
            return self._parse_where_stmt(t)
        hint = None
        if t.text in ('likely', 'unlikely') and self.peek().text == 'if':
            hint = t.text
            self.i += 1
            t = self.token
        if self.take('if'):
            if self._is_pattern_if():
                return self._parse_pattern_if(t, hint)
            cond = self.parse_cond()
            yes = self.block()
            no = self._parse_else_chain()
            return Stmt('if', t, (cond, yes, no), value=hint)
        t.error('expected if, when, where, or block expression')

    def _is_diverging_stmt(self, s):
        if isinstance(s, list):
            return bool(s) and self._is_diverging_stmt(s[-1])
        if s is None:
            return False
        k = s.kind
        if k in ('return', 'break', 'continue'):
            return True
        if k == 'named_block':
            return bool(s.value[1])
        if k == 'expr' and s.value is not None:
            return True
        if k == 'while' and s.args[0] is None:
            return True
        if k == 'for' and s.args[1] is None:
            return True
        if k == 'where':
            return self._is_diverging_stmt(s.args[1])
        if k == 'if':
            return s.args[2] is not None and self._is_diverging_stmt(s.args[1]) and self._is_diverging_stmt(s.args[2])
        if k == 'block':
            for child in reversed(s.args):
                if child.kind != 'empty':
                    return self._is_diverging_stmt(child)
        return False

    def _coerce_for_target(self, e, ty, tok):
        if e.kind == 'opt_none':
            if is_option_type(ty):
                return self._make_none(ty, e.token)
            e.token.error('none requires an optional type ?T, got %s' % ty)
        if is_option_type(ty) and not is_option_type(e.type):
            inner = ty.params[1]
            return Expr('tuple', ty, tok, (Expr('int', T.BOOL, tok, value=1), cast(coerce_untyped(e, inner), inner)))
        if e.kind == 'tuple' and ty.kind == 'tuple' and len(e.args) == len(ty.params):
            return Expr('tuple', ty, e.token, tuple(self._coerce_for_target(a, p, a.token) for a, p in zip(e.args, ty.params)))
        return cast(coerce_untyped(e, ty.plain), ty.plain)

    def _emit_expr_into_sink(self, e, sink, tok):
        if e.kind in ('assign', 'compound_assign', 'tuple_assign'):
            e.token.error('expression branch cannot end with an assignment; yield a value explicitly')
        if e.kind != 'opt_none' and e.type.kind == 'void':
            e.token.error('expression branch must yield a value (got void)')
        skind = sink[0]
        if skind == 'single':
            decl = sink[1]
            if self.hm is not None:
                self.hm.constrain_assign(decl.type, infer.decay_ty(e.type), e.token)
                return Stmt('expr', e.token, (e,))
            rhs = self._coerce_for_target(e, decl.type, e.token)
            lhs = Expr('var', decl.type, e.token, value=decl)
            return Stmt('expr', e.token, (Expr('assign', decl.type.plain, e.token, (lhs, rhs)),))
        if skind == 'return':
            ret_ty = sink[1]
            if self.hm is not None:
                self._hm_saw_ret_val = True
                self.hm.constrain_assign(self.hm_ret, infer.decay_ty(e.type), e.token)
                return Stmt('return', e.token, (e,))
            if ret_ty.kind == 'void':
                e.token.error('cannot return a value from void function')
            val = self._coerce_for_target(e, ret_ty, e.token)
            return Stmt('return', e.token, (val,))
        if skind == 'tuple':
            _, decls, is_new = sink
            if self.hm is not None:
                rty = self.hm.resolve(e.type)
                if e.kind == 'tuple' and len(e.args) == len(decls):
                    for d, a in zip(decls, e.args):
                        if d is not None:
                            self.hm.constrain_assign(d.type, infer.decay_ty(a.type), a.token)
                elif infer.is_tvar(rty):
                    ftys = [d.type if d is not None else self.hm.fresh_any(e.token, '_') for d in decls]
                    self.hm.unify(rty, T.tuple_type(ftys), e.token)
                elif rty.kind == 'tuple' and len(rty.params) == len(decls):
                    for d, fty in zip(decls, rty.params):
                        if d is not None:
                            self.hm.constrain_assign(d.type, infer.decay_ty(fty), e.token)
                else:
                    e.token.error('cannot destructure %s into %d bindings' % (rty, len(decls)))
                return Stmt('expr', e.token, (e,))
            if e.kind == 'tuple' and len(e.args) == len(decls):
                if is_new:
                    stmts = []
                    for d, a in zip(decls, e.args):
                        if d is None:
                            stmts.append(Stmt('expr', a.token, (a,)))
                        else:
                            rhs = self._coerce_for_target(a, d.type, a.token)
                            lhs = Expr('var', d.type, a.token, value=d)
                            stmts.append(Stmt('expr', a.token, (Expr('assign', d.type.plain, a.token, (lhs, rhs)),)))
                    return Stmt('block', e.token, tuple(stmts))
                if all(d is not None for d in decls):
                    lhs_items = [Expr('var', d.type, e.token, value=d) for d in decls]
                    rhs_items = [self._coerce_for_target(a, d.type, a.token) for d, a in zip(decls, e.args)]
                    tup_ty = T.tuple_type([d.type.plain for d in decls])
                    lhs_tup = Expr('tuple', tup_ty, e.token, tuple(lhs_items))
                    rhs_tup = Expr('tuple', tup_ty, e.token, tuple(rhs_items))
                    return Stmt('expr', e.token, (Expr('tuple_assign', tup_ty, e.token, (lhs_tup, rhs_tup)),))
                stmts, tmps = [], []
                for d, a in zip(decls, e.args):
                    if d is None:
                        stmts.append(Stmt('expr', a.token, (a,)))
                    else:
                        rhs = self._coerce_for_target(a, d.type, a.token)
                        td = Decl(self._fresh('t'), d.type.plain, a.token, init=Init(a.token, expr=rhs))
                        stmts.append(Stmt('decl', a.token, value=[td]))
                        tmps.append((d, td, a.token))
                for d, td, atok in tmps:
                    lhs = Expr('var', d.type, atok, value=d)
                    stmts.append(Stmt('expr', atok, (Expr('assign', d.type.plain, atok, (lhs, Expr('var', td.type, atok, value=td))),)))
                return Stmt('block', e.token, tuple(stmts))
            if e.type.kind != 'tuple' or len(e.type.params) != len(decls):
                e.token.error('cannot destructure %s into %d bindings' % (e.type, len(decls)))
            if all(d is not None for d in decls):
                lhs_items = [Expr('var', d.type, e.token, value=d) for d in decls]
                tup_ty = T.tuple_type([d.type.plain for d in decls])
                lhs_tup = Expr('tuple', tup_ty, e.token, tuple(lhs_items))
                return Stmt('expr', e.token, (Expr('tuple_assign', tup_ty, e.token, (lhs_tup, e)),))
            td = Decl(self._fresh('tup'), e.type.plain, e.token, init=Init(e.token, expr=e))
            stmts = [Stmt('decl', e.token, value=[td])]
            tvar = Expr('var', td.type, e.token, value=td)
            for idx, (d, pty) in enumerate(zip(decls, e.type.params)):
                if d is not None:
                    get_e = Expr('tuple_get', pty, e.token, (tvar,), idx)
                    rhs = self._coerce_for_target(get_e, d.type, e.token)
                    lhs = Expr('var', d.type, e.token, value=d)
                    stmts.append(Stmt('expr', e.token, (Expr('assign', d.type.plain, e.token, (lhs, rhs)),)))
            return Stmt('block', e.token, tuple(stmts))
        tok.error('internal error: unknown expression sink %r' % (skind,))

    def _emit_into_sink(self, s, sink, tok):
        if isinstance(s, list):
            if not s:
                tok.error('expression block cannot be empty')
            return [*s[:-1], self._emit_into_sink(s[-1], sink, tok)]
        if s is None or s.kind == 'empty':
            tok.error('expression block must have an active branch yielding a value')
        if self._is_diverging_stmt(s):
            return s
        if s.kind == 'expr':
            return self._emit_expr_into_sink(s.args[0], sink, tok)
        if s.kind == 'if':
            cond, yes, no = s.args
            if no is None:
                s.token.error('if expression requires an else branch')
            yes2 = self._emit_into_sink(yes, sink, s.token)
            no2 = self._emit_into_sink(no, sink, s.token)
            return Stmt('if', s.token, (cond, yes2, no2), value=s.value)
        if s.kind == 'where':
            pre_stmts, body = s.args
            body2 = self._emit_into_sink(body, sink, s.token)
            return Stmt('where', s.token, (pre_stmts, body2), value=s.value)
        if s.kind == 'named_block':
            return s
        if s.kind == 'block':
            idx = len(s.args) - 1
            while idx >= 0 and s.args[idx].kind == 'empty':
                idx -= 1
            if idx < 0:
                s.token.error('expression branch cannot be empty')
            last = self._emit_into_sink(s.args[idx], sink, s.token)
            new_args = (*s.args[:idx], last, *s.args[idx + 1:])
            return Stmt('block', s.token, new_args, value=s.value)
        s.token.error('expression branch must yield a value or diverge')

    def stmt(self):
        self.skip_newlines()
        t = self.token
        attrs = self.parse_attrs() if t.text == '@' else {}
        self.skip_newlines()
        t = self.token
        pragmas = []
        if attrs.get('nounroll'):
            pragmas.append(Stmt('pragma', t, value='unroll'))
        if attrs.get('separate_ivs'):
            pragmas.append(Stmt('pragma', t, value='separate_ivs'))
        if pragmas:
            inner = self.stmt()
            return [*pragmas, *(inner if isinstance(inner, list) else [inner])]

        if self.take('when'):
            return self._parse_when_stmt(t)
        if self.take('unroll'):
            self.expect('for')
            return self._parse_unroll_for_stmt(t)
        hint = None
        if t.text in ('likely', 'unlikely') and self.peek().text == 'if':
            hint = t.text
            self.i += 1
            t = self.token
        if self.take('if'):
            if self._is_pattern_if():
                return self._parse_pattern_if(t, hint)
            cond = self.parse_cond()
            yes = self.block()
            no = self._parse_else_chain()
            return Stmt('if', t, (cond, yes, no), value=hint)
        if self.take('step'):
            t.error('step must be the sole block of a loop')
        if self.take('while'):
            cond = self.parse_cond()
            body, step_meta, step_exprs = self._parse_loop_body()
            if step_meta is not None:
                return Stmt('for', t, (None, cond, self._combine_step_exprs(t, step_exprs), body),
                            value={'step_vars': step_meta})
            return Stmt('while', t, (cond, body))
        if self.take('until'):
            rc = self.parse_cond()
            until_aligned = None
            if rc.kind == 'domain_aligned':
                if rc.args[0].kind == 'var':
                    until_aligned = (rc.args[0].value.name, rc.value)
                rc = rc.args[1]
            cond = Expr('unary', T.BOOL, t, (rc,), '!')
            body, step_meta, step_exprs = self._parse_loop_body()
            if step_meta is not None or until_aligned is not None:
                step_comb = self._combine_step_exprs(t, step_exprs) if step_exprs else None
                return Stmt('for', t, (None, cond, step_comb, body),
                            value={'step_vars': step_meta or (), 'until_aligned': until_aligned})
            return Stmt('while', t, (cond, body))
        if self.take('loop'):
            body, step_meta, step_exprs = self._parse_loop_body()
            if step_meta is not None:
                return Stmt('for', t, (None, None, self._combine_step_exprs(t, step_exprs), body),
                            value={'step_vars': step_meta})
            return Stmt('while', t, (None, body))
        if self.take('do'):
            body, step_meta, step_exprs = self._parse_loop_body()
            self.skip_newlines()
            self.expect('while')
            cond = self.parse_cond()
            self.expect_eol()
            if step_meta is not None:
                return Stmt('do', t, (body, cond, self._combine_step_exprs(t, step_exprs)),
                            value={'step_vars': step_meta})
            return Stmt('do', t, (body, cond))
        if self.take('for'):
            return self.parse_for(t)
        if self.take('tail'):
            if self.func is None:
                t.error('tail outside a function')
            val = self.expr()
            if self.hm is not None:
                self.expect_eol()
                if self.hm_ret.kind != 'void':
                    self.hm.constrain_assign(self.hm_ret, infer.decay_ty(val.type), t)
                    self._hm_saw_ret_val = True
                return Stmt('return', t, (val,), value=t)
            inner = val
            while inner.kind == 'cast':
                inner = inner.args[0]
            if inner.kind != 'call' or inner.value is not None:
                t.error('tail requires a direct or indirect function call')
            if inner.type.plain.kind == 'tuple':
                t.error('tail cannot be used with tuple return')
            self.expect_eol()
            result = self.func.type.base
            if result.kind == 'void':
                return Stmt('expr', t, (val,), value=t)
            return Stmt('return', t, (cast(val, result),), value=t)
        if self.take('return'):
            if self.func is None:
                t.error('return outside a function')
            if self._is_block_expr_start():
                ret_ty = self.hm_ret if self.hm is not None else self.func.type.base
                sink = ('return', ret_ty)
                blk = self._parse_block_expr_stmt(sink)
                return self._emit_into_sink(blk, sink, t)
            if self.hm is not None:
                if self.token.kind in ('newline', 'dedent', 'eof'):
                    val = None
                else:
                    val = self.expr()
                    self._hm_saw_ret_val = True
                    self.hm.constrain_assign(self.hm_ret, infer.decay_ty(val.type), t)
                self.expect_eol()
                return Stmt('return', t, (val,))
            result = self.func.type.base
            if self.token.kind in ('newline', 'dedent', 'eof'):
                val = None
                if result.kind != 'void' and 'returns_param' in self.func.attrs:
                    pdecl = self.func.params[self.func.attrs['returns_param']]
                    val = Expr('var', pdecl.type, t, value=pdecl)
            elif self.token.text == 'none' and is_option_type(result):
                self.i += 1
                val = self._make_none(result, t)
            else:
                val = self.expr()
                if val.kind == 'opt_none' and is_option_type(result):
                    val = self._make_none(result, t)
                elif is_option_type(result) and not is_option_type(val.type):
                    val = Expr('tuple', result, t, (Expr('int', T.BOOL, t, value=1), cast(coerce_untyped(val, result.params[1]), result.params[1])))
                elif val.kind == 'tuple' and result.kind == 'tuple' and len(val.args) == len(result.params):
                    val = Expr('tuple', result, val.token, tuple(cast(coerce_untyped(a, p), p) for a, p in zip(val.args, result.params)))
            if val is not None:
                val = cast(coerce_untyped(val, result), result)
            elif result.kind != 'void':
                t.error('return needs a value')
            self.expect_eol()
            return Stmt('return', t, (val,))
        if self.take('where'):
            return self._parse_where_stmt(t)
        if self.take('block'):
            return self._parse_named_block_stmt(t)
        if self.take('continue'):
            if not self.loops:
                t.error('continue outside a loop')
            self.expect_eol()
            return Stmt('continue', t)
        if self.take('break'):
            if self.token.kind in ('newline', 'dedent', 'eof'):
                if not self.loops:
                    t.error('break outside a loop')
                self.expect_eol()
                return Stmt('break', t)
            ltok = self.ident()
            name = ltok.text
            if name not in self.named_blocks:
                ltok.error('unknown block label %r' % name)
            sink, had_break = self.named_blocks[name]
            had_break[0] = True
            if sink is None:
                if self.token.kind not in ('newline', 'dedent', 'eof'):
                    self.token.error('break %s cannot carry a value inside a statement block' % name)
                self.expect_eol()
                return Stmt('break', t, value=name)
            if self.token.kind in ('newline', 'dedent', 'eof'):
                t.error('break %s requires a value inside an expression block' % name)
            val = self.expr()
            self.expect_eol()
            assign = self._emit_expr_into_sink(val, sink, t)
            if sink[0] == 'return':
                return assign
            return Stmt('block', t, (assign, Stmt('break', t, value=name)))
        if t.text == 'pin' and self.peek().text == '(':
            save = self.i
            self.i += 2
            stmts = []
            ok = True
            while True:
                e = self.expr()
                if e.lvalue and 'const' not in e.type.qualifiers:
                    stmts.append(Stmt('expr', t, (Expr('assign', e.type.plain, t, (e, Expr('pin', e.type.plain, t, (e,)))),)))
                else:
                    ok = False
                    break
                if self.take(')'):
                    break
                if not self.take(','):
                    ok = False
                    break
            if ok and self.token.kind in ('newline', 'dedent', 'eof'):
                self.expect_eol()
                return stmts if len(stmts) > 1 else stmts[0]
            self.i = save

        # Local declaration / auto-mutable binding / tuple destructuring:
        # 0) Uninitialized type-inferred local: `var x[, y, ...]`
        if self.take('var'):
            decls = []
            while True:
                name = self.ident()
                init_expr = self.expr() if self.take('=') else None
                key = self._hm_key(name)
                if self.hm is not None:
                    tv = self.hm.fresh_any(name, 'variable %r' % name.text)
                    if init_expr is not None:
                        self.hm.constrain_assign(tv, infer.decay_ty(init_expr.type), name)
                    self.hm.bind_decl(key, tv)
                    d = self.bind(Decl(name.text, tv, name, frozenset(), attrs))
                else:
                    ty = self.hm_solved[key]
                    init_obj = Init(name, expr=cast(coerce_untyped(init_expr, ty), ty)) if init_expr is not None else None
                    d = self.bind(Decl(name.text, ty, name, frozenset(), attrs, init=init_obj))
                decls.append(d)
                if not self.take(','):
                    break
            self.expect_eol()
            return Stmt('decl', t, value=decls)

        # 1) Typed local decl: `x: Type [= init]`
        if t.kind == 'ident' and self.peek().text == ':':
            name = self.ident()
            self.expect(':')
            ty, cap = self.parse_type_with_cap()
            if self.take('='):
                if self._is_block_expr_start():
                    d = Decl(name.text, ty, name, frozenset(), attrs, cap=cap)
                    sink = ('single', d)
                    blk = self._parse_block_expr_stmt(sink)
                    blk = self._emit_into_sink(blk, sink, name)
                    self.bind(d)
                    blk_list = blk if isinstance(blk, list) else [blk]
                    return [Stmt('decl', t, value=[d]), *blk_list]
                init = self.initializer()
            else:
                init = None
            if init is not None:
                if self.hm is not None:
                    if init.expr is not None:
                        self.hm.constrain_assign(ty, infer.decay_ty(init.expr.type), name)
                else:
                    ty = self.check_init(ty, init)
            d = self.bind(Decl(name.text, ty, name, frozenset(), attrs, init=init, cap=cap))
            self.expect_eol()
            return Stmt('decl', t, value=[d])

        # 2) Tuple destructuring without parens: `a, b = expr` (or `(a, b) = expr`)
        if self._is_tuple_destructure():
            return self._parse_tuple_destructure(attrs)

        # 3) Untyped binding `x = expr`: creates local if not already declared in local scope or mutable global.
        if t.kind == 'ident' and self.peek().text == '=':
            existing_local = self.lookup_local(t.text)
            existing_global = self.scopes[0].get(t.text) if existing_local is None else None
            is_mut_global = (
                existing_global is not None
                and existing_global.type.kind not in ('function',)
                and 'const_val' not in existing_global.storage
                and 'enum' not in existing_global.storage
                and 'const' not in existing_global.type.qualifiers
            )
            if existing_local is None and not is_mut_global:
                name = self.ident()
                self.expect('=')
                key = self._hm_key(name)
                if self._is_block_expr_start():
                    if self.hm is not None:
                        tv = self.hm.fresh_any(name, 'variable %r' % name.text)
                        self.hm.bind_decl(key, tv)
                        d = Decl(name.text, tv, name, frozenset(), attrs)
                    else:
                        ty = self.hm_solved[key].plain
                        d = Decl(name.text, ty, name, frozenset(), attrs)
                    sink = ('single', d)
                    blk = self._parse_block_expr_stmt(sink)
                    blk = self._emit_into_sink(blk, sink, name)
                    self.bind(d)
                    blk_list = blk if isinstance(blk, list) else [blk]
                    return [Stmt('decl', t, value=[d]), *blk_list]
                rhs = self.expr()
                if self.hm is not None:
                    tv = self.hm.fresh_any(name, 'variable %r' % name.text)
                    self.hm.constrain_assign(tv, infer.decay_ty(rhs.type), name)
                    self.hm.bind_decl(key, tv)
                    d = self.bind(Decl(name.text, tv, name, frozenset(), attrs, init=Init(name, expr=rhs)))
                else:
                    solved_ty = self.hm_solved.get(key)
                    if solved_ty is not None:
                        ty = solved_ty.plain
                        rhs = cast(coerce_untyped(rhs, ty), ty)
                    else:
                        ty = rhs.type.decay().plain
                    d = self.bind(Decl(name.text, ty, name, frozenset(), attrs, init=Init(name, expr=rhs)))
                self.expect_eol()
                return Stmt('decl', t, value=[d])
            if self._is_block_expr_at(2):
                name = self.ident()
                self.expect('=')
                target = existing_local if existing_local is not None else existing_global
                if existing_local is not None and name.text in self.frozen_step_vars:
                    name.error('step variable %r cannot be modified inside step body' % name.text)
                if 'const' in target.type.qualifiers:
                    name.error('cannot assign to const variable %r' % name.text)
                sink = ('single', target)
                blk = self._parse_block_expr_stmt(sink)
                return self._emit_into_sink(blk, sink, name)

        e = self.expr()
        self.expect_eol()
        return Stmt('expr', t, (e,))

    def _is_tuple_destructure(self):
        k = self.i
        paren = (self.tokens[k].text == '(')
        if paren:
            k += 1
        cnt = 0
        while k < len(self.tokens) and self.tokens[k].kind == 'ident':
            cnt += 1
            k += 1
            if k < len(self.tokens) and self.tokens[k].text == ',':
                k += 1
                continue
            break
        if cnt < 2:
            return False
        if paren:
            if k >= len(self.tokens) or self.tokens[k].text != ')':
                return False
            k += 1
        return k < len(self.tokens) and self.tokens[k].text == '='

    def _parse_tuple_destructure(self, attrs):
        t = self.token
        paren = bool(self.take('('))
        names = []
        while True:
            names.append(self.ident())
            if not self.take(','):
                break
        if paren:
            self.expect(')')
        self.expect('=')
        if self._is_block_expr_start():
            all_existing = all(nt.text != '_' and self.lookup_local(nt.text) is not None for nt in names)
            if all_existing:
                decls = []
                for nt in names:
                    if nt.text in self.frozen_step_vars:
                        nt.error('step variable %r cannot be modified inside step body' % nt.text)
                    d = self.lookup_local(nt.text)
                    if 'const' in d.type.qualifiers:
                        nt.error('cannot assign to const variable %r' % nt.text)
                    decls.append(d)
                sink = ('tuple', decls, False)
                blk = self._parse_block_expr_stmt(sink)
                return self._emit_into_sink(blk, sink, t)
            decls = []
            for ntok in names:
                if ntok.text == '_':
                    decls.append(None)
                    continue
                if self.hm is not None:
                    tv = self.hm.fresh_any(ntok, ntok.text)
                    self.hm.bind_decl(self._hm_key(ntok), tv)
                    decls.append(Decl(ntok.text, tv, ntok, frozenset(), attrs))
                else:
                    ty = self.hm_solved[self._hm_key(ntok)].plain
                    decls.append(Decl(ntok.text, ty, ntok, frozenset(), attrs))
            sink = ('tuple', decls, True)
            blk = self._parse_block_expr_stmt(sink)
            blk = self._emit_into_sink(blk, sink, t)
            for d in decls:
                if d is not None:
                    self.bind(d)
            real_decls = [d for d in decls if d is not None]
            blk_list = blk if isinstance(blk, list) else [blk]
            return ([Stmt('decl', t, value=real_decls), *blk_list] if real_decls else blk)
        rhs = self.expr()
        if self.hm is not None:
            rty = self.hm.resolve(rhs.type)
            if infer.is_tvar(rty):
                ftys = [self.hm.fresh_any(nt, nt.text) for nt in names]
                self.hm.unify(rty, T.tuple_type(ftys), t)
            elif rty.kind == 'tuple' and len(rty.params) == len(names):
                ftys = list(rty.params)
            else:
                t.error('cannot destructure %s into %d bindings' % (rty, len(names)))
            if all(nt.text != '_' and self.lookup_local(nt.text) is not None for nt in names):
                for nt, fty in zip(names, ftys):
                    d = self.lookup_local(nt.text)
                    self.hm.constrain_assign(d.type, fty, nt)
                self.expect_eol()
                return Stmt('empty', t)
            decls = []
            for ntok, fty in zip(names, ftys):
                if ntok.text == '_':
                    decls.append(None)
                    continue
                tv = self.hm.fresh_any(ntok, ntok.text)
                self.hm.constrain_assign(tv, fty, ntok)
                self.hm.bind_decl(self._hm_key(ntok), tv)
                decls.append(self.bind(Decl(ntok.text, tv, ntok, frozenset(), attrs)))
            self.expect_eol()
            return Stmt('tuple_decl', t, (rhs,), value=decls)
        if rhs.type.kind != 'tuple' or len(rhs.type.params) != len(names):
            t.error('cannot destructure %s into %d bindings' % (rhs.type, len(names)))
        # If all non-'_' bindings already exist locally, emit tuple_assign; otherwise bind new ones.
        if all(nt.text != '_' and self.lookup_local(nt.text) is not None for nt in names):
            lhs_items = []
            for nt in names:
                if nt.text in self.frozen_step_vars:
                    nt.error('step variable %r cannot be modified inside step body' % nt.text)
                d = self.lookup_local(nt.text)
                lhs_items.append(Expr('var', d.type, nt, value=d))
            lhs_tup = Expr('tuple', T.tuple_type([x.type for x in lhs_items]), t, tuple(lhs_items))
            self.expect_eol()
            return Stmt('expr', t, (Expr('tuple_assign', lhs_tup.type, t, (lhs_tup, rhs)),))
        decls = []
        for ntok, fty in zip(names, rhs.type.params):
            if ntok.text == '_':
                decls.append(None)
                continue
            d = self.bind(Decl(ntok.text, fty.plain, ntok, frozenset(), attrs))
            decls.append(d)
        self.expect_eol()
        return Stmt('tuple_decl', t, (rhs,), value=decls)

    def _make_none(self, opt_ty, tok):
        inner = opt_ty.params[1]
        if inner.kind == 'vector':
            pfx, sfx = VEC_PFX[inner.bits]
            z = builtin_expr(pfx + '_setzero_' + sfx, tok, [])
        else:
            z = Expr('int', inner, tok, value=0)
        return Expr('tuple', opt_ty, tok, (Expr('int', T.BOOL, tok, value=0), z))

    def _parse_when_stmt(self, t):
        result = None
        while True:
            cond = bool(self.eval_comptime())
            if result is None and cond:
                result = self.block(new_scope=True)
            else:
                self.skip_indented_block()
            self.skip_newlines()
            if self.take('else'):
                if self.take('when'):
                    continue
                if result is None:
                    result = self.block(new_scope=True)
                else:
                    self.skip_indented_block()
            break
        return result if result is not None else Stmt('empty', t)

    def _parse_comptime_item(self):
        if self.take('('):
            tup = []
            if not self.take(')'):
                while True:
                    tup.append(self._parse_comptime_item())
                    if self.take(')'):
                        break
                    self.expect(',')
                    if self.take(')'):
                        break
            return tuple(tup)
        v = self.eval_comptime()
        if isinstance(v, _IsaRank):
            self.prev().error('cannot iterate over ISA rank values')
        return v

    def _parse_unroll_for_stmt(self, t):
        vars_ = [self.ident()]
        while self.take(','):
            vars_.append(self.ident())
        self.expect('in')
        if self.take('(') or self.take('['):
            close = ')' if self.prev().text == '(' else ']'
            items = []
            if not self.take(close):
                while True:
                    items.append(self._parse_comptime_item())
                    if self.take(close):
                        break
                    self.expect(',')
                    if self.take(close):
                        break
        else:
            lo = self.eval_comptime()
            self.expect('..')
            hi = self.eval_comptime()
            if isinstance(lo, (_IsaRank, bool)) or isinstance(hi, (_IsaRank, bool)):
                t.error('unroll for range bounds must be integers')
            items = list(range(int(lo), int(hi)))
        body_start = self.i
        self.skip_indented_block()
        body_end = self.i
        blocks = []
        for iter_idx, item in enumerate(items):
            env = {}
            if len(vars_) == 1:
                vals = (item,)
            else:
                if not isinstance(item, tuple) or len(item) != len(vars_):
                    t.error('unroll for destructuring mismatch: expected %d values' % len(vars_))
                vals = item
            for vt, val in zip(vars_, vals):
                if vt.text == '_':
                    continue
                if isinstance(val, tuple):
                    vt.error('nested tuple binding not supported in unroll for')
                vty = T.BOOL if isinstance(val, bool) else T.integer_type(str(val), int(val))
                env[vt.text] = (val, vty)
            self.i = body_start
            self.comptime_env.append(env)
            self._hm_iter_stack.append(iter_idx)
            try:
                blk, step_meta, step_exprs = self._parse_loop_body(in_loop=False)
            finally:
                self._hm_iter_stack.pop()
                self.comptime_env.pop()
            blocks.append(blk)
            if step_exprs:
                for se in step_exprs:
                    blocks.append(Stmt('expr', t, (se,)))
        self.i = body_end
        return Stmt('block', t, tuple(blocks)) if blocks else Stmt('empty', t)

    def _call_generic_fn(self, tmpl_decl, op, explicit_ct_args=None):
        tfpath, ttoks, tsig_idx, tbody_idx, all_params, ret_ty, tattrs, ct_params = tmpl_decl.attrs['comptime_template']
        raw_rt_args = self.arg_list()
        if len(raw_rt_args) != len(all_params):
            op.error('expected %d arguments, got %d' % (len(all_params), len(raw_rt_args)))
        ct_vals = []
        ct_env = {}
        ct_types = {}
        explicit_params = [cp for cp in ct_params if cp[0] in ('type', 'val')]
        auto_params = [cp for cp in ct_params if cp[0] == 'auto_type']
        if explicit_ct_args is not None:
            if len(explicit_ct_args) != len(explicit_params):
                op.error('expected %d type/const arguments in <...>, got %d' % (len(explicit_params), len(explicit_ct_args)))
            for (kind, pname, pty), arg in zip(explicit_params, explicit_ct_args):
                if kind == 'type':
                    if not isinstance(arg, T.Type):
                        op.error('expected type argument for %s' % pname)
                    ct_types[pname] = arg
                    ct_vals.append((pname, arg))
                else:
                    if isinstance(arg, (_IsaRank, T.Type)):
                        op.error('const parameter %s cannot receive an ISA or type value' % pname)
                    val = bool(arg) if pty == T.BOOL else T.convert_integer(int(arg), pty)
                    ct_env[pname] = (val, pty)
                    ct_vals.append((pname, val))
        elif explicit_params:
            # Try inferring explicit type-only params from runtime arguments!
            if any(k == 'val' for k, _, _ in explicit_params):
                op.error('call to %s requires explicit <...> arguments' % tmpl_decl.name)
            auto_params = explicit_params + auto_params
        if self.hm is not None:
            # Pass 1: unify template type parameters as fresh HM type variables without instantiating specs.
            hm_tmap = dict(ct_types)
            for _, pname, _ in auto_params:
                if pname not in hm_tmap:
                    tv = self.hm.fresh_any(op, 'generic parameter %s of %s' % (pname, tmpl_decl.name))
                    hm_tmap[pname] = tv
                    self.hm.bind_site((self._hm_key(op), pname), tv)
            # Re-parse template signature if concrete ct_types are provided (resolves mask<V.BYTES>, etc.).
            if ct_types:
                saved_stream = (self.current_file, self.tokens, self.i)
                self.current_file, self.tokens, self.i = tfpath, ttoks, tsig_idx
                try:
                    _, inst_fn_ty, _, inst_params, _, _, _ = self._parse_fn_sig(dict(tattrs), ct_types=ct_types)
                    sig_params = [_subst_tparams(p.type, hm_tmap) for p in inst_params]
                    sig_ret = _subst_tparams(inst_fn_ty.base, hm_tmap)
                finally:
                    self.current_file, self.tokens, self.i = saved_stream
            else:
                sig_params = [_subst_tparams(p.type, hm_tmap) for p in all_params]
                sig_ret = _subst_tparams(ret_ty, hm_tmap)
            for a, pt in zip(raw_rt_args, sig_params):
                self.hm.constrain_arg(a.type, pt, op)
            if tattrs.get('infer_ret'):
                # If all type args are already concrete, instantiate eagerly to know exact return type.
                concrete_ct = {k: self.hm.zonk(v) for k, v in hm_tmap.items()}
                if all(not infer.has_tvar(v) for v in concrete_ct.values()) and not any(infer.has_tvar(self.hm.zonk(a.type)) for a in raw_rt_args):
                    ct_vals_c = [*ct_vals, *((k, concrete_ct[k]) for _, k, _ in auto_params)]
                    spec_decl = self._get_or_create_spec(tmpl_decl, tfpath, ttoks, tsig_idx, tbody_idx, tattrs, concrete_ct, ct_env, ct_vals_c)
                    self._parse_body_eager(spec_decl, tfpath, ttoks, tbody_idx, ct_env or None, concrete_ct or None)
                    sig_ret = spec_decl.type.base
                else:
                    sig_ret = self.hm.fresh_any(op, 'return of ' + tmpl_decl.name)
            return Expr('call', sig_ret, op, (Expr('var', T.pointer(T.function(sig_ret, sig_params)), op, value=tmpl_decl), *raw_rt_args), None)

        if auto_params:
            inferred = dict(ct_types)
            for p, a in zip(all_params, raw_rt_args):
                unify_types(p.type, a.type.decay(), inferred)
            for _, pname, _ in auto_params:
                if pname not in inferred:
                    hm_ty = self.hm_solved.get((self._hm_key(op), pname))
                    if hm_ty is not None:
                        inferred[pname] = hm_ty
                if pname not in inferred:
                    op.error('could not infer generic type parameter %s in call to %s' % (pname, tmpl_decl.name))
                ct_types[pname] = inferred[pname]
                ct_vals.append((pname, inferred[pname]))

        spec_decl = self._get_or_create_spec(tmpl_decl, tfpath, ttoks, tsig_idx, tbody_idx, tattrs, ct_types, ct_env, ct_vals)
        if spec_decl.attrs.get('infer_ret') and spec_decl not in self.parsed_bodies:
            self._parse_body_eager(spec_decl, tfpath, ttoks, tbody_idx, ct_env or None, ct_types or None)
        rt_args = [cast(coerce_untyped(a, p.type), p.type) for a, p in zip(raw_rt_args, spec_decl.params)]
        callee = decay(Expr('var', spec_decl.type, op, value=spec_decl))
        return Expr('call', spec_decl.type.base, op, (callee, *rt_args), None)

    def _get_or_create_spec(self, tmpl_decl, tfpath, ttoks, tsig_idx, tbody_idx, tattrs, ct_types, ct_env, ct_vals):
        spec_key = (tmpl_decl, tuple(ct_vals), self.active_isa, self.active_w)
        spec_decl = self.comptime_specs.get(spec_key)
        if spec_decl is None:
            saved_stream = (self.current_file, self.tokens, self.i)
            self.current_file, self.tokens, self.i = tfpath, ttoks, tsig_idx
            try:
                _, inst_fn_ty, _, inst_params, inst_attrs, _, _ = self._parse_fn_sig(dict(tattrs), ct_types=ct_types)
                inst_ret_ty = inst_fn_ty.base
            finally:
                self.current_file, self.tokens, self.i = saved_stream
            rt_params = [Decl(p.name, p.type, p.token, attrs=dict(p.attrs), cap=dict(p.cap) if p.cap else None) for p in inst_params]
            spec_attrs = {k: v for k, v in inst_attrs.items() if k != 'comptime_template'}
            spec_name = mangle.mangle_fn(tfpath.stem, '%s_ct%d' % (tmpl_decl.name, len(self.comptime_specs)),
                                         [p.type for p in rt_params], isa=self.active_isa)
            spec_ty = T.function(inst_ret_ty, [p.type for p in rt_params])
            spec_decl = Decl(spec_name, spec_ty, tmpl_decl.token, frozenset({'static', 'inline'}), spec_attrs, rt_params)
            self.declarations.append(spec_decl)
            self.comptime_specs[spec_key] = spec_decl
            if not spec_attrs.get('infer_ret'):
                self.work_bodies.append((tfpath, ttoks, tbody_idx, spec_decl, self.active_isa, self.active_w, ct_env or None, ct_types or None))
        return spec_decl

    def _parse_generic_args(self):
        """Parse `<T, true, 16>` generic/const call arguments after `<` has been consumed."""
        args = []
        while True:
            save = self.i
            try:
                ty = self.parse_type()
                if self.token.text in (',', '>', '>>'):
                    args.append(ty)
                else:
                    raise Error('not a pure type')
            except Error:
                self.i = save
                args.append(self.eval_comptime(stop_gt=True))
            if self.take_gt():
                break
            self.expect(',')
        return args

    def parse_for(self, t):
        self.scopes.append({})
        vtok = self.ident()
        self.expect('in')
        lo = self.expr()
        self.expect('..')
        hi = self.expr()
        key = self._hm_key(vtok)
        if self.hm is not None:
            vty = self.hm.fresh_int(vtok, desc='loop variable %r' % vtok.text)
            self.hm.constrain_int_peer(vty, lo.type, vtok)
            self.hm.constrain_int_peer(vty, hi.type, vtok)
            self.hm.bind_decl(key, vty)
            d = self.bind(Decl(vtok.text, vty, vtok))
            body, _, _ = self._parse_loop_body()
            self.scopes.pop()
            return Stmt('for', t, (Stmt('decl', vtok, value=[d]), None, None, body))
        solved_ty = self.hm_solved.get(key)
        if solved_ty is not None:
            vty = solved_ty.plain
            lo = coerce_untyped(lo, vty)
            hi = coerce_untyped(hi, vty)
        elif lo.untyped and not hi.untyped and hi.type.kind == 'int':
            vty = hi.type
            lo = coerce_untyped(lo, vty)
        elif hi.untyped and not lo.untyped and lo.type.kind == 'int':
            vty = lo.type
            hi = coerce_untyped(hi, vty)
        else:
            vty = T.arithmetic(lo.type, hi.type)
        d = self.bind(Decl(vtok.text, vty, vtok, init=Init(lo.token, expr=cast(lo, vty))))
        vref = Expr('var', vty, vtok, value=d)
        init = Stmt('decl', vtok, value=[d])
        cond = Expr('binary', T.BOOL, vtok, (vref, cast(hi, vty)), '<')
        step = Expr('assign', vty, vtok, (vref, Expr('binary', vty, vtok, (vref, Expr('int', vty, vtok, value=1)), '+')))
        body, step_meta, step_exprs = self._parse_loop_body()
        self.scopes.pop()
        if step_meta is not None:
            comb = self._combine_step_exprs(vtok, [step, *step_exprs])
            return Stmt('for', t, (init, cond, comb, body), value={'step_vars': step_meta})
        return Stmt('for', t, (init, cond, step, body))

    def string(self):
        t, data = self.token, bytearray()
        if t.kind != 'string':
            t.error('expected string literal')
        while self.token.kind == 'string':
            data += literal(self.token)
            self.i += 1
        return Expr('string', T.array(T.CHAR, len(data) + 1), t, value=bytes(data))

    def arg_list(self):
        self.expect('(')
        args = []
        if not self.take(')'):
            while True:
                args.append(self.expr())
                if self.take(')'):
                    break
                self.expect(',')
        return args

    def mask_bits_expr(self, m, tok=None):
        tok = tok or m.token
        mty = m.type.plain
        rty = mty.mask_repr
        if m.kind == 'kmask':
            return cast(m.args[0], rty, explicit=True)
        if m.kind == 'bmask':
            return cast(m.args[0], rty, explicit=True)
        if m.kind == 'vmask':
            v = m.args[0]
            pfx, _ = VEC_PFX[v.type.bits]
            mm = cast(builtin_expr(pfx + '_movemask_epi8', tok, [v]), rty, explicit=True)
            if m.value:
                all_m = Expr('int', rty, tok, value=(1 << mty.bits) - 1)
                return Expr('binary', rty, tok, (mm, all_m), '^')
            return mm
        return Expr('mask_val', rty, tok, (m,))

    def make_vec_cmp(self, a, b, ne, tok):
        vty = a.type.plain
        lanes = vty.size
        evex = self.active_evex or lanes == 64
        mty = T.mask_type(lanes, evex)
        pfx, sfx = VEC_PFX[vty.bits]
        is_zero = b.kind == 'int' and const(b) == 0
        rhs = builtin_expr(pfx + '_setzero_' + sfx, tok, []) if is_zero else b
        if evex:
            if is_zero and ne:
                k = builtin_expr(pfx + '_test_epi8_mask', tok, [a, a])
            elif ne:
                k = builtin_expr(pfx + '_cmpneq_epu8_mask', tok, [a, rhs])
            else:
                k = builtin_expr(pfx + '_cmpeq_epi8_mask', tok, [a, rhs])
            return Expr('kmask', mty, tok, (k,))
        eq_v = builtin_expr(pfx + '_cmpeq_epi8', tok, [a, rhs])
        return Expr('vmask', mty, tok, (eq_v,), bool(ne))

    def mask_method(self, lhs, m):
        args = self.arg_list()
        mty = lhs.type.plain
        rty = mty.mask_repr
        lanes = mty.bits
        all_val = (1 << lanes) - 1
        name = m.text
        b = self.mask_bits_expr(lhs, m)
        if name == 'bits':
            return b
        if name == 'any':
            return Expr('binary', T.BOOL, m, (b, Expr('int', rty, m, value=0)), '!=')
        if name == 'none':
            return Expr('binary', T.BOOL, m, (b, Expr('int', rty, m, value=0)), '==')
        if name == 'all':
            if rty.bits == lanes and lanes >= 32:
                inc = Expr('binary', rty, m, (b, Expr('int', rty, m, value=1)), '+')
                return Expr('binary', T.BOOL, m, (inc, Expr('int', rty, m, value=0)), '==')
            inv = Expr('binary', rty, m, (b, Expr('int', rty, m, value=all_val)), '^')
            return Expr('binary', T.BOOL, m, (inv, Expr('int', rty, m, value=0)), '==')
        if name == 'first':
            fn = '__builtin_ctzll' if rty.bits == 64 else '__builtin_ctz'
            return cast(builtin_expr(fn, m, [b]), T.ULONG, explicit=True)
        if name == 'clear':
            if rty.bits == lanes and lanes >= 32:
                inv = Expr('binary', rty, m, (b, Expr('int', rty, m, value=1)), '+')
            else:
                inv = Expr('binary', rty, m, (b, Expr('int', rty, m, value=all_val)), '^')
            return Expr('bmask', mty, m, (inv,))
        if name in ('first_zero', 'first_clear'):
            if rty.bits == lanes and lanes >= 32:
                inv = Expr('binary', rty, m, (b, Expr('int', rty, m, value=1)), '+')
            else:
                inv = Expr('binary', rty, m, (b, Expr('int', rty, m, value=all_val)), '^')
            fn = '__builtin_ctzll' if rty.bits == 64 else '__builtin_ctz'
            return cast(builtin_expr(fn, m, [inv]), T.ULONG, explicit=True)
        if name == 'after':
            if len(args) != 1:
                m.error('mask.after expects 1 argument')
            sh = cast(args[0], T.promote(rty), explicit=True)
            shifted = Expr('binary', T.promote(rty), m, (cast(b, T.promote(rty), explicit=True), sh), '>>')
            return Expr('bmask', mty, m, (cast(shifted, rty, explicit=True),))
        if name == 'clear_low':
            if len(args) != 1:
                m.error('mask.clear_low expects 1 argument')
            wp = T.promote(rty)
            sh = cast(args[0], wp, explicit=True)
            hi = Expr('binary', wp, m, (Expr('int', wp, m, value=all_val), sh), '<<')
            masked = Expr('binary', wp, m, (cast(b, wp, explicit=True), hi), '&')
            return Expr('bmask', mty, m, (cast(masked, rty, explicit=True),))
        if name == 'keep_low':
            if len(args) != 1:
                m.error('mask.keep_low expects 1 argument')
            cnt = cast(args[0], T.UINT, explicit=True)
            if self.active_isa in ('avx2', 'evex', 'evex512'):
                wty = T.ULLONG if rty.bits == 64 else T.UINT
                bz = builtin_expr('_bzhi_u64' if rty.bits == 64 else '_bzhi_u32', m, [cast(b, wty, explicit=True), cnt])
                return Expr('bmask', mty, m, (cast(bz, rty, explicit=True),))
            wp = T.promote(rty)
            one_sh = Expr('binary', wp, m, (Expr('int', wp, m, value=1), cast(cnt, wp, explicit=True)), '<<')
            lo_m = Expr('binary', wp, m, (one_sh, Expr('int', wp, m, value=1)), '-')
            res = Expr('binary', wp, m, (cast(b, wp, explicit=True), lo_m), '&')
            return Expr('bmask', mty, m, (cast(res, rty, explicit=True),))
        if name == 'through_first':
            wp = T.promote(rty)
            bw = cast(b, wp, explicit=True)
            bm1 = Expr('binary', wp, m, (bw, Expr('int', wp, m, value=1)), '-')
            res = Expr('binary', wp, m, (bw, bm1), '^')
            return Expr('bmask', mty, m, (cast(res, rty, explicit=True),))
        m.error('unknown mask method .' + name)

    def pack_method(self, lhs, m):
        args = self.arg_list()
        pty = lhs.type.plain
        vty = pty.base
        name = m.text
        if name in ('store', 'storea', 'store_aligned', 'stream'):
            if len(args) != 1:
                m.error('pack.%s expects (dst)' % name)
            mode = 'stream' if name == 'stream' else ('aligned' if name in ('storea', 'store_aligned') else 'unaligned')
            return Expr('pack_store', T.VOID, m, (cast(args[0], T.pointer(T.VOID)), lhs), mode)
        if name in ('min_reduce', 'or_reduce', 'and_reduce'):
            return Expr('pack_reduce', vty, m, (lhs,), name)
        if name == 'eq':
            if len(args) != 1:
                m.error('pack.eq expects 1 argument')
            if vty == T.V512:
                m.error('pack.eq is not supported on 512-bit vectors')
            rhs = args[0]
            if rhs.type.plain != pty and rhs.type.plain != vty:
                if rhs.kind == 'int' and const(rhs) == 0:
                    pfx, sfx = VEC_PFX[vty.bits]
                    rhs = builtin_expr(pfx + '_setzero_' + sfx, m, [])
                else:
                    rhs = cast(rhs, vty)
            return Expr('pack_op', pty, m, (lhs, rhs), 'eq')
        if name == 'any_zero':
            red = Expr('pack_reduce', vty, m, (lhs,), 'min_reduce')
            cm = self.make_vec_cmp(red, Expr('int', T.INT, m, value=0), False, m)
            return Expr('binary', T.BOOL, m, (self.mask_bits_expr(cm, m), Expr('int', cm.type.mask_repr, m, value=0)), '!=')
        if name == 'any_nonzero':
            red = Expr('pack_reduce', vty, m, (lhs,), 'or_reduce')
            if self.active_isa == 'avx2' and vty == T.V256:
                tz = builtin_expr('_mm256_testz_si256', m, [red, red])
                return Expr('binary', T.BOOL, m, (tz, Expr('int', T.INT, m, value=0)), '==')
            cm = self.make_vec_cmp(red, Expr('int', T.INT, m, value=0), True, m)
            return Expr('binary', T.BOOL, m, (self.mask_bits_expr(cm, m), Expr('int', cm.type.mask_repr, m, value=0)), '!=')
        if name in ('first_zero', 'first_nonzero'):
            return Expr('pack_first', T.ULONG, m, (lhs,), (name == 'first_nonzero', self.active_evex or vty == T.V512))
        m.error('unknown pack method .' + name)

    def _typed_load_store_op(self, name, ty, tok, args):
        if name in ('load', 'load_aligned'):
            if len(args) != 1:
                tok.error('%s expects 1 argument' % name)
            if ty.kind == 'pack':
                align = ty.base.size if name == 'load_aligned' else 1
                return Expr('pack_load', ty, tok, (cast(args[0], T.pointer(T.VOID.qualify('const'))),), align)
            align = ty.size if name == 'load_aligned' else 1
            return Expr('memload', ty, tok, (cast(args[0], T.pointer(T.VOID.qualify('const'))),), align)
        if name == 'mload':
            if len(args) != 2 or ty.kind != 'vector':
                tok.error('mload<vec> expects (ptr, mask)')
            pfx, _ = VEC_PFX[ty.bits]
            return builtin_expr(pfx + '_maskz_loadu_epi8', tok, [args[1], args[0]])
        if name == 'splat':
            if len(args) != 1:
                tok.error('splat expects 1 argument')
            if ty.kind == 'pack':
                v = cast(args[0], ty.base) if args[0].type.plain == ty.base else builtin_expr(VEC_PFX[ty.base.bits][0] + '_set1_epi8', tok, args)
                return Expr('pack_splat', ty, tok, (v,))
            if ty.kind == 'vector':
                if args[0].type.plain == ty:
                    return args[0]
                return builtin_expr(VEC_PFX[ty.bits][0] + '_set1_epi8', tok, args)
            tok.error('splat requires vector or pack type')
        if name == 'zero':
            if len(args) != 0 or ty.kind != 'vector':
                tok.error('zero<vec> expects 0 arguments')
            pfx, sfx = VEC_PFX[ty.bits]
            return builtin_expr(pfx + '_setzero_' + sfx, tok, [])
        if name in ('store', 'store_aligned'):
            if len(args) != 2:
                tok.error('%s expects (dst, val)' % name)
            p, v = args
            if v.type.plain == T.V128 and ty.kind == 'int' and ty.bits in (32, 64):
                return builtin_expr('_mm_storeu_si32' if ty.bits == 32 else '_mm_storel_epi64', tok, [p, v])
            align = ty.size if name == 'store_aligned' else 1
            return Expr('memstore', T.VOID, tok, (cast(p, T.pointer(T.VOID)), cast(coerce_untyped(v, ty), ty)), align)
        tok.error('unsupported generic op ' + name)

    def type_assoc(self, ttok):
        ty = self.types[ttok.text]
        self.expect('.')
        m = self.ident()
        if self.token.text != '(':
            if ty.kind == 'vector':
                if m.text == 'BYTES':
                    return Expr('int', T.ULONG, m, value=ty.size)
                if m.text == 'BITS':
                    return Expr('int', T.ULONG, m, value=ty.bits)
                if m.text == 'EVEX':
                    return Expr('int', T.BOOL, m, value=int(self.active_evex or ty == T.V512))
                if m.text == 'MASK_ALL':
                    mty = T.mask_type(ty.size, self.active_evex or ty == T.V512)
                    return Expr('bmask', mty, m, (Expr('int', mty.mask_repr, m, value=(1 << ty.size) - 1),))
            if ty.kind == 'tparam' and m.text == 'BYTES':
                return Expr('int', T.ULONG, m, value=16)
            if ty.kind in ('pack', 'int') and m.text == 'BYTES':
                return Expr('int', T.ULONG, m, value=ty.size)
            m.error('unknown associated constant %s.%s' % (ttok.text, m.text))
        args = self.arg_list()
        if m.text in ('load', 'loada', 'load_aligned'):
            return self._typed_load_store_op('load_aligned' if m.text in ('loada', 'load_aligned') else 'load', ty, m, args)
        if m.text in ('store', 'storea', 'store_aligned'):
            return self._typed_load_store_op('store_aligned' if m.text in ('storea', 'store_aligned') else 'store', ty, m, args)
        if m.text in ('mload', 'splat', 'zero'):
            return self._typed_load_store_op(m.text, ty, m, args)
        if ty.kind == 'vector':
            pfx, _ = VEC_PFX[ty.bits]
            if m.text == 'bytes':
                return builtin_expr(pfx + '_setr_epi8', m, args)
            if m.text == 'from_u64' and ty is T.V128:
                if len(args) != 2:
                    m.error('v16.from_u64 expects (lo, hi)')
                return builtin_expr('_mm_set_epi64x', m, [args[1], args[0]])
            if m.text == 'from_u32' and ty is T.V128:
                return builtin_expr('_mm_cvtsi32_si128', m, args)
        m.error('unknown associated function %s.%s' % (ttok.text, m.text))

    def vec_method(self, lhs, m):
        vty = lhs.type
        bits = vty.bits
        pfx, sfx = VEC_PFX[bits]
        args = self.arg_list()
        z = lambda: builtin_expr(pfx + '_setzero_' + sfx, m, [])
        norm_vec = lambda e: z() if e.kind == 'int' and e.value == 0 else e
        name = m.text
        if name == 'andnot':
            return builtin_expr(pfx + '_andnot_' + sfx, m, [lhs, args[0]])
        if name in ('eq', 'gt', 'min_u8', 'add_u8', 'sub_u8', 'shuffle'):
            opmap = {'eq': 'cmpeq_epi8', 'gt': 'cmpgt_epi8', 'min_u8': 'min_epu8',
                     'add_u8': 'add_epi8', 'sub_u8': 'sub_epi8', 'shuffle': 'shuffle_epi8'}
            return builtin_expr(pfx + '_' + opmap[name], m, [lhs, norm_vec(args[0])])
        if name == 'srli16':
            return builtin_expr(pfx + '_srli_epi16', m, [lhs, args[0]])
        if name == 'movemask':
            return cast(builtin_expr(pfx + '_movemask_epi8', m, [lhs]), T.UINT, explicit=True)
        if name == 'eq_mask':
            if len(args) == 2:
                return builtin_expr(pfx + '_mask_cmpeq_epi8_mask', m, [args[1], lhs, norm_vec(args[0])])
            return builtin_expr(pfx + '_cmpeq_epi8_mask', m, [lhs, norm_vec(args[0])])
        if name == 'ne_mask':
            if len(args) == 2:
                return builtin_expr(pfx + '_mask_cmpneq_epu8_mask', m, [args[1], lhs, norm_vec(args[0])])
            return builtin_expr(pfx + '_cmpneq_epu8_mask', m, [lhs, norm_vec(args[0])])
        if name == 'test_mask':
            if len(args) == 2:
                return builtin_expr(pfx + '_mask_test_epi8_mask', m, [args[1], lhs, args[0]])
            return builtin_expr(pfx + '_test_epi8_mask', m, [lhs, args[0]])
        if name == 'testn_mask':
            if len(args) == 2:
                return builtin_expr(pfx + '_mask_testn_epi8_mask', m, [args[1], lhs, args[0]])
            return builtin_expr(pfx + '_testn_epi8_mask', m, [lhs, args[0]])
        if name == 'zero_mask':
            if len(args) == 1:
                return builtin_expr(pfx + '_mask_testn_epi8_mask', m, [args[0], lhs, lhs])
            return builtin_expr(pfx + '_cmpeq_epi8_mask', m, [lhs, z()])
        if name == 'nonzero_mask':
            if len(args) == 1:
                return builtin_expr(pfx + '_mask_test_epi8_mask', m, [args[0], lhs, lhs])
            return builtin_expr(pfx + '_test_epi8_mask', m, [lhs, lhs])
        if name == 'zero':
            return self.make_vec_cmp(lhs, Expr('int', T.INT, m, value=0), False, m)
        if name == 'nonzero':
            return self.make_vec_cmp(lhs, Expr('int', T.INT, m, value=0), True, m)
        if bits == 128:
            if name == 'low32':
                return cast(builtin_expr('_mm_cvtsi128_si32', m, [lhs]), T.UINT, explicit=True)
            if name == 'insert64':
                return builtin_expr('_mm_insert_epi64', m, [lhs, args[0], args[1]])
            if name == 'broadcast256':
                return builtin_expr('_mm256_broadcastsi128_si256', m, [lhs])
            if name == 'widen256':
                return builtin_expr('_mm256_castsi128_si256', m, [lhs])
            if name in ('cmpistri', 'cmpistra', 'cmpistrc', 'cmpistrz', 'cmpistrm'):
                r = builtin_expr('_mm_' + name, m, [lhs, args[0], args[1]])
                return cast(r, T.UINT, explicit=True) if name == 'cmpistri' else r
        if bits == 256:
            if name == 'lo128':
                return builtin_expr('_mm256_castsi256_si128', m, [lhs])
            if name == 'extract128':
                return builtin_expr('_mm256_extracti128_si256', m, [lhs, args[0]])
            if name == 'insert128':
                return builtin_expr('_mm256_inserti128_si256', m, [lhs, args[0], args[1]])
            if name == 'testz':
                return builtin_expr('_mm256_testz_si256', m, [lhs, args[0]])
        m.error('unknown vector method .%s on %s' % (name, vty))

    def _hm_method(self, lhs, lt, m, args):
        """Constraint generation for method calls during HM Pass 1."""
        hm = self.hm
        name = m.text
        lt = hm.resolve(lt)
        # Mask methods
        if name == 'bits':
            r = hm.fresh_int(m, desc='.bits()')
            hm.add_deferred('mask_bits', lt, r, m)
            return Expr('hm_op', r, m)
        if name in ('any', 'none', 'all'):
            return Expr('hm_op', T.BOOL, m)
        if name in ('first', 'first_clear'):
            return Expr('hm_op', T.ULONG, m)
        if name in ('after', 'clear_low', 'keep_low', 'clear', 'through_first'):
            return Expr('hm_op', lt, m)
        # Pack methods
        if name in ('store', 'storea', 'store_aligned', 'stream'):
            return Expr('hm_op', T.VOID, m)
        if name in ('min_reduce', 'or_reduce', 'and_reduce'):
            if lt.plain.kind == 'pack':
                return Expr('hm_op', lt.plain.base, m)
            v = hm.fresh_vec(m, '.' + name)
            hm.unify(lt, T.pack_type(v, 4), m)
            return Expr('hm_op', v, m)
        if name in ('any_zero', 'any_nonzero'):
            return Expr('hm_op', T.BOOL, m)
        if name in ('first_zero', 'first_nonzero'):
            return Expr('hm_op', T.ULONG, m)
        # Shared pack/vector .eq()
        if name == 'eq':
            if lt.plain.kind == 'pack':
                if args and not (args[0].kind == 'int' and const(args[0]) == 0):
                    at = hm.resolve(args[0].type)
                    if infer.is_tvar(at) and at.base in ('any', 'load', 'simd'):
                        hm.unify(at, lt, m)
                return Expr('hm_op', lt, m)
            if args and not (args[0].kind == 'int' and const(args[0]) == 0):
                at = hm.resolve(args[0].type)
                if at.plain.kind == 'pack':
                    hm.unify(lt, at, m)
                    return Expr('hm_op', at, m)
                lt = hm.unify(lt, at, m)
            return Expr('hm_op', lt, m)
        # Vector methods
        if name in ('andnot', 'gt', 'min_u8', 'add_u8', 'sub_u8', 'shuffle'):
            v = hm.constrain_vec(lt, m)
            if args and not (args[0].kind == 'int' and const(args[0]) == 0):
                v = hm.unify(v, args[0].type, m)
            return Expr('hm_op', v, m)
        if name == 'srli16':
            return Expr('hm_op', hm.constrain_vec(lt, m), m)
        if name == 'movemask':
            hm.constrain_vec(lt, m)
            return Expr('hm_op', T.UINT, m)
        if name in ('eq_mask', 'ne_mask', 'test_mask', 'testn_mask'):
            v = hm.constrain_vec(lt, m)
            if args and not (args[0].kind == 'int' and const(args[0]) == 0):
                v = hm.unify(v, args[0].type, m)
            r = hm.fresh_int(m, desc='.' + name)
            hm.add_deferred('vec_kmask', v, r, m)
            return Expr('hm_op', r, m)
        if name in ('zero_mask', 'nonzero_mask'):
            v = hm.constrain_vec(lt, m)
            r = hm.fresh_int(m, desc='.' + name)
            hm.add_deferred('vec_kmask', v, r, m)
            return Expr('hm_op', r, m)
        if name in ('zero', 'nonzero'):
            v = hm.constrain_vec(lt, m)
            return Expr('hm_op', hm.mask_of(v), m)
        if name in ('low32', 'cmpistri'):
            hm.unify(lt, T.V128, m)
            return Expr('hm_op', T.UINT, m)
        if name in ('cmpistra', 'cmpistrc', 'cmpistrz'):
            hm.unify(lt, T.V128, m)
            return Expr('hm_op', T.INT, m)
        if name in ('insert64', 'cmpistrm'):
            hm.unify(lt, T.V128, m)
            return Expr('hm_op', T.V128, m)
        if name in ('broadcast256', 'widen256'):
            hm.unify(lt, T.V128, m)
            return Expr('hm_op', T.V256, m)
        if name in ('lo128', 'extract128'):
            hm.unify(lt, T.V256, m)
            return Expr('hm_op', T.V128, m)
        if name == 'insert128':
            hm.unify(lt, T.V256, m)
            return Expr('hm_op', T.V256, m)
        if name == 'testz':
            hm.unify(lt, T.V256, m)
            return Expr('hm_op', T.INT, m)
        m.error('unknown method .%s on %s' % (name, lt))

    def parse_special_call(self, tok, explicit_ty=None):
        name = tok.text
        args = self.arg_list()
        if self.hm is not None:
            hm = self.hm
            key = self._hm_key(tok)
            if name in ('load', 'load_aligned'):
                if explicit_ty is not None:
                    return Expr('hm_op', explicit_ty, tok)
                tv = hm.fresh_load(tok, name + '()')
                hm.bind_site(key, tv)
                return Expr('hm_op', tv, tok)
            if name == 'zero':
                if explicit_ty is not None:
                    return Expr('hm_op', explicit_ty, tok)
                tv = hm.fresh_vec(tok, 'zero()')
                hm.bind_site(key, tv)
                return Expr('hm_op', tv, tok)
            if name == 'splat':
                if explicit_ty is not None:
                    return Expr('hm_op', explicit_ty, tok)
                tv = hm.fresh_simd(tok, 'splat()')
                hm.bind_site(key, tv)
                return Expr('hm_op', tv, tok)
            if name == 'mload':
                if explicit_ty is not None:
                    return Expr('hm_op', explicit_ty, tok)
                tv = hm.fresh_vec(tok, 'mload()')
                hm.bind_site(key, tv)
                if len(args) >= 2:
                    kt = hm.resolve(args[1].type)
                    if kt.plain.kind in ('mask', 'mask_of'):
                        hm.unify(hm.mask_of(tv), kt, tok)
                return Expr('hm_op', tv, tok)
            if name in ('store', 'storea', 'store_aligned', 'stream'):
                if explicit_ty is not None and len(args) >= 2:
                    if not (args[1].type.plain == T.V128 and explicit_ty.kind == 'int' and explicit_ty.bits in (32, 64)):
                        hm.constrain_assign(explicit_ty, args[1].type, tok)
                return Expr('hm_op', T.VOID, tok)
            if name == 'mstore':
                if len(args) >= 3:
                    kt, vt = hm.resolve(args[1].type), hm.resolve(args[2].type)
                    if kt.plain.kind in ('mask', 'mask_of') and infer.is_tvar(vt):
                        hm.unify(hm.mask_of(vt), kt, tok)
                return Expr('hm_op', T.VOID, tok)
            if name == 'first':
                return Expr('opt_first', infer.option_type(T.ULONG), tok, tuple(args))
            if name == 'some':
                v = args[0] if args else Expr('int', T.INT, tok, value=0)
                return Expr('tuple', infer.option_type(infer.decay_ty(v.type)), tok, (Expr('int', T.BOOL, tok, value=1), v))
            if name in ('min', 'max'):
                a, b = hm.resolve(infer.decay_ty(args[0].type)), hm.resolve(infer.decay_ty(args[1].type))
                if a.plain.kind == 'ptr' or b.plain.kind == 'ptr':
                    ty = hm.unify(a, b, tok, pin=False, allow_void_ptr=True)
                else:
                    ty = hm.constrain_int_peer(a, b, tok)
                return Expr('minmax', ty, tok, tuple(args), name)
            if name == 'select':
                yt, nt = hm.resolve(infer.decay_ty(args[1].type)), hm.resolve(infer.decay_ty(args[2].type))
                if (yt.plain.kind == 'int' or (infer.is_tvar(yt) and yt.base == 'int')) and (nt.plain.kind == 'int' or (infer.is_tvar(nt) and nt.base == 'int')):
                    ty = hm.constrain_int_peer(yt, nt, tok)
                else:
                    ty = hm.unify(yt, nt, tok, pin=False, allow_int_conv=True, allow_void_ptr=True)
                return Expr('select', ty, tok, tuple(args))
            if name == 'pin':
                return Expr('pin', args[0].type.plain, tok, (args[0],))
            if name in ('ctz', 'clz'):
                return Expr('hm_op', T.UINT, tok)
            if name == 'tzcnt':
                at = hm.resolve(args[0].type)
                return Expr('hm_op', T.ULLONG if at.bits == 64 else T.UINT, tok)
            if name == 'bzhi':
                at = hm.resolve(args[0].type)
                return Expr('hm_op', T.ULLONG if at.bits == 64 else T.UINT, tok)
            if name in ('blsmsk', 'blsr', 'blsi'):
                return Expr('hm_op', args[0].type, tok)
            if name == 'aligned':
                al = const(args[1]) if len(args) >= 2 else 1
                return Expr('domain_aligned', T.BOOL, tok, (args[0], Expr('int', T.BOOL, tok, value=1)), al)
            if name == 'disjoint':
                return Expr('domain_disjoint', T.BOOL, tok, (args[0], args[1]))
            if name == 'len':
                cnt = args[0].type.count if args[0].type.kind == 'array' else 0
                return Expr('int', T.ULONG, tok, value=cnt or 0)
            if name in ('rdtsc', 'rdpid'):
                return Expr('hm_op', T.ULLONG, tok)
            if name == 'xgetbv':
                return Expr('hm_op', T.UINT, tok)
            if name == 'cpuid':
                if len(args) == 3:
                    hm.constrain_arg(args[0].type, T.UINT, tok)
                    hm.constrain_arg(args[1].type, T.UINT, tok)
                    hm.constrain_arg(args[2].type, T.pointer(T.UINT), tok)
                return Expr('hm_op', T.VOID, tok)
            if name in ('rep_movsb', 'rep_stosb', 'sfence', 'mfence', 'lfence', 'prefetcht0'):
                return Expr('hm_op', T.VOID, tok)
            tok.error('unknown intrinsic ' + name)
        if name in ('load', 'load_aligned', 'mload', 'splat', 'zero'):
            ty = explicit_ty if explicit_ty is not None else self.hm_solved.get(self._hm_key(tok), self.active_vec)
            return self._typed_load_store_op(name, ty, tok, args)
        if name in ('store', 'storea', 'store_aligned'):
            if explicit_ty is not None:
                return self._typed_load_store_op('store_aligned' if name != 'store' else 'store', explicit_ty, tok, args)
            if len(args) != 2:
                tok.error(name + ' expects (dst, val)')
            p, v = args
            ty = v.type.plain
            if ty.kind == 'pack':
                mode = 'aligned' if name != 'store' else 'unaligned'
                return Expr('pack_store', T.VOID, tok, (cast(p, T.pointer(T.VOID)), v), mode)
            if ty.kind not in ('int', 'vector', 'ptr'):
                tok.error('%s value must be scalar or vector, got %s' % (name, ty))
            align = ty.size if name != 'store' else 1
            return Expr('memstore', T.VOID, tok, (cast(p, T.pointer(T.VOID)), cast(v, ty)), align)
        if name == 'first':
            if len(args) != 1:
                tok.error('first expects 1 argument')
            a = args[0]
            if a.kind == 'pack_cmp':
                return Expr('opt_pack_first', option_type(T.ULONG), tok, (a.args[0],), a.value)
            if a.type.plain.kind == 'mask':
                return Expr('opt_first', option_type(T.ULONG), tok, (a,))
            tok.error('first() expects a mask or pack == 0 comparison, got %s' % a.type)
        if name == 'some':
            if len(args) != 1:
                tok.error('some expects 1 argument')
            v = decay(args[0])
            return Expr('tuple', option_type(v.type.plain), tok, (Expr('int', T.BOOL, tok, value=1), v))
        if name == 'stream':
            if len(args) != 2:
                tok.error('stream expects (dst, val)')
            p, v = args
            vty = v.type.plain
            if vty.kind == 'pack':
                return Expr('pack_store', T.VOID, tok, (cast(p, T.pointer(T.VOID)), v), 'stream')
            if vty == T.V512:
                return builtin_expr('_mm512_stream_si512', tok, [p, v])
            if vty == T.V256:
                return builtin_expr('_mm256_stream_si256', tok, [p, v])
            if vty == T.V128:
                return builtin_expr('_mm_stream_si128', tok, [p, v])
            tok.error('stream expects v16, v32, v64, or pack value, got %s' % v.type)
        if name == 'mstore':
            if len(args) != 3:
                tok.error('mstore expects (dst, mask, val)')
            p, k, v = args
            vty = v.type.plain
            if vty.kind != 'vector':
                tok.error('mstore expects a vector value, got %s' % v.type)
            pfx, _ = VEC_PFX[vty.bits]
            return builtin_expr(pfx + '_mask_storeu_epi8', tok, [p, k, v])
        if name in ('min', 'max'):
            if len(args) != 2:
                tok.error(name + ' expects (a, b)')
            lhs, rhs = args
            if lhs.untyped and not rhs.untyped and rhs.type.kind == 'int':
                lhs = coerce_untyped(lhs, rhs.type)
            elif rhs.untyped and not lhs.untyped and lhs.type.kind == 'int':
                rhs = coerce_untyped(rhs, lhs.type)
            a, b = lhs.type.decay(), rhs.type.decay()
            if a.kind == b.kind == 'int':
                ty = T.arithmetic(a, b)
            elif a.kind == b.kind == 'ptr' and T.compatible(a.base, b.base):
                ty = a
            else:
                tok.error('incompatible %s arms: %s and %s' % (name, a, b))
            return Expr('minmax', ty, tok, (cast(lhs, ty), cast(rhs, ty)), name)
        if name == 'select':
            if len(args) != 3:
                tok.error('select expects (cond, a, b)')
            c, yes, no = args
            if not c.type.decay().scalar:
                c.token.error('select condition must be scalar')
            if yes.untyped and not no.untyped and no.type.kind == 'int':
                yes = coerce_untyped(yes, no.type)
            elif no.untyped and not yes.untyped and yes.type.kind == 'int':
                no = coerce_untyped(no, yes.type)
            a, b = yes.type.decay(), no.type.decay()
            if a.is_bool and b.is_bool:
                ty = T.BOOL
            elif a.kind == b.kind == 'int':
                ty = T.arithmetic(a, b)
            elif a == b or a.kind == 'ptr' and (b.kind == 'ptr' or const(no) == 0):
                ty = a
            elif b.kind == 'ptr' and const(yes) == 0:
                ty = b
            else:
                tok.error('incompatible select arms: %s and %s' % (a, b))
            return Expr('select', ty, tok, (c, cast(yes, ty), cast(no, ty)))
        if name == 'pin':
            if len(args) != 1:
                tok.error('pin expects 1 argument')
            v = decay(args[0])
            return Expr('pin', v.type.plain, tok, (v,))
        if name == 'ctz':
            if len(args) != 1:
                tok.error('ctz expects 1 argument')
            a = args[0]
            if a.type.bits == 64:
                return cast(builtin_expr('__builtin_ctzll', tok, [a]), T.UINT, explicit=True)
            return cast(builtin_expr('__builtin_ctz', tok, [a]), T.UINT, explicit=True)
        if name == 'tzcnt':
            if len(args) != 1:
                tok.error('tzcnt expects 1 argument')
            a = args[0]
            if a.type.bits == 64:
                return builtin_expr('_tzcnt_u64', tok, [a])
            return builtin_expr('_tzcnt_u32', tok, [a])
        if name == 'clz':
            if len(args) != 1:
                tok.error('clz expects 1 argument')
            return cast(builtin_expr('__builtin_clzll', tok, [args[0]]), T.UINT, explicit=True)
        if name == 'bzhi':
            if len(args) != 2:
                tok.error('bzhi expects 2 arguments')
            if args[0].type.bits == 64:
                return builtin_expr('_bzhi_u64', tok, args)
            return builtin_expr('_bzhi_u32', tok, args)
        if name in ('blsmsk', 'blsr', 'blsi'):
            if len(args) != 1:
                tok.error(name + ' expects 1 argument')
            x = args[0]
            if x.type.plain.kind == 'mask':
                x = self.mask_bits_expr(x, tok)
            ty = T.promote(x.type.plain)
            xw = cast(x, ty, explicit=True)
            if name in ('blsmsk', 'blsr'):
                xm1 = Expr('binary', ty, tok, (xw, Expr('int', ty, tok, value=1)), '-')
                return Expr('binary', ty, tok, (xw, xm1), '^' if name == 'blsmsk' else '&')
            neg = Expr('unary', ty, tok, (xw,), '-')
            return Expr('binary', ty, tok, (xw, neg), '&')
        if name == 'aligned':
            if len(args) != 2:
                tok.error('aligned expects (ptr_or_int, alignment)')
            al = const(args[1])
            if al is None or al <= 0 or al & (al - 1):
                args[1].token.error('aligned requires a power-of-two constant alignment')
            pu = cast(args[0], T.ULONG, explicit=True)
            masked = Expr('binary', T.ULONG, tok, (pu, Expr('int', T.ULONG, tok, value=al - 1)), '&')
            cond = Expr('binary', T.BOOL, tok, (masked, Expr('int', T.ULONG, tok, value=0)), '==')
            return Expr('domain_aligned', T.BOOL, tok, (args[0], cond), al)
        if name == 'disjoint':
            if len(args) not in (2, 3):
                tok.error('disjoint expects (a, b[, len])')
            return Expr('domain_disjoint', T.BOOL, tok, (args[0], args[1]))
        if name == 'len':
            if len(args) != 1 or args[0].type.kind != 'array' or args[0].type.count is None:
                tok.error('len expects a sized array')
            return Expr('int', T.ULONG, tok, value=args[0].type.count)
        if name == 'rep_movsb':
            return Expr('mach', T.VOID, tok, (cast(args[0], T.pointer(T.UCHAR)), cast(args[1], T.pointer(T.UCHAR.qualify('const'))), cast(args[2], T.ULONG)), 'rep movsb')
        if name == 'rep_stosb':
            return Expr('mach', T.VOID, tok, (cast(args[0], T.pointer(T.UCHAR)), cast(args[1], T.INT), cast(args[2], T.ULONG)), 'rep stosb')
        if name in ('sfence', 'mfence', 'lfence'):
            return Expr('mach', T.VOID, tok, (), name)
        if name == 'prefetcht0':
            if len(args) != 1:
                tok.error('prefetcht0 expects (ptr)')
            return Expr('mach', T.VOID, tok, (cast(args[0], T.pointer(T.VOID)),), 'prefetcht0')
        if name in ('rdtsc', 'rdpid'):
            return Expr('mach', T.ULLONG, tok, (), name)
        if name == 'xgetbv':
            return Expr('mach', T.UINT, tok, (cast(args[0], T.UINT),), 'xgetbv')
        if name == 'cpuid':
            return Expr('mach', T.VOID, tok, (cast(args[0], T.UINT), cast(args[1], T.UINT), cast(args[2], T.pointer(T.UINT))), 'cpuid')
        tok.error('unknown intrinsic ' + name)

    def is_ptr_cast(self):
        k = self.i
        if k >= len(self.tokens) or self.tokens[k].text != '*':
            return False
        while k < len(self.tokens) and self.tokens[k].text == '*':
            k += 1
            while k < len(self.tokens) and self.tokens[k].text in ('mut', 'const', 'noalias'):
                k += 1
        return (k + 2 < len(self.tokens)
                and self.tokens[k].text in self.types
                and self.tokens[k + 1].text == ')'
                and self.tokens[k + 2].text == '(')

    def _looks_like_generic_call(self):
        """Look ahead past `<...>` to see if `(` follows `>`."""
        if self.token.text != '<':
            return False
        k = self.i + 1
        depth = 1
        while k < len(self.tokens) and depth > 0:
            txt = self.tokens[k].text
            if txt == '<':
                depth += 1
            elif txt == '>':
                depth -= 1
                if depth == 0:
                    return k + 1 < len(self.tokens) and self.tokens[k + 1].text == '('
            elif txt == '>>':
                depth -= 2
                if depth <= 0:
                    return depth == 0 and k + 1 < len(self.tokens) and self.tokens[k + 1].text == '('
            elif txt in ('\n', '<INDENT>', '<DEDENT>', ':'):
                return False
            k += 1
        return False

    def expr(self, prec=1):
        t = self.token
        self.i += 1
        if t.kind == 'number':
            val, ty, untyped = parse_number(t)
            key = self._hm_key(t)
            if self.hm is not None and untyped:
                tv = self.hm.fresh_int(t, default_ty=ty, desc='literal %s' % t.text)
                self.hm.bind_site(key, tv)
                lhs = Expr('int', tv, t, value=val, untyped=True)
            elif self.hm is None and untyped and key in self.hm_solved:
                solved_ty = self.hm_solved[key].plain
                if solved_ty.kind == 'int':
                    if not solved_ty.is_bool and T.convert_integer(val, solved_ty) != val:
                        t.error('integer literal %d does not fit in %s (use explicit %s(...))' % (val, solved_ty, solved_ty))
                    lhs = Expr('int', solved_ty, t, value=val, untyped=False)
                else:
                    lhs = Expr('int', ty, t, value=val, untyped=True)
            else:
                lhs = Expr('int', ty, t, value=val, untyped=untyped)
        elif t.kind == 'char':
            data = literal(t)
            if len(data) != 1:
                t.error('expected one-byte char literal')
            if self.hm is not None:
                tv = self.hm.fresh_int(t, default_ty=T.INT, desc='char literal')
                self.hm.bind_site(self._hm_key(t), tv)
                lhs = Expr('int', tv, t, value=data[0], untyped=True)
            else:
                lhs = Expr('int', T.INT, t, value=data[0], untyped=True)
        elif t.kind == 'string':
            self.i -= 1
            lhs = self.string()
        elif t.text == 'W':
            if self.hm is not None:
                tv = self.hm.fresh_int(t, default_ty=T.ULONG, desc='W')
                self.hm.bind_site(self._hm_key(t), tv)
                lhs = Expr('int', tv, t, value=self.active_w, untyped=True)
            else:
                lhs = Expr('int', T.ULONG, t, value=self.active_w, untyped=True)
        elif t.text == 'none':
            if self.hm is not None:
                lhs = Expr('opt_none', infer.option_type(self.hm.fresh_any(t, 'none')), t)
            else:
                lhs = Expr('opt_none', T.VOID, t)
        elif t.text == 'sizeof':
            self.expect('(')
            ty = self.parse_type()
            self.expect(')')
            lhs = Expr('int', T.ULONG, t, value=ty.size)
        elif t.text == '(':
            if self.is_ptr_cast():
                ty = self.parse_type()
                self.expect(')')
                args = self.arg_list()
                if len(args) != 1:
                    t.error('pointer cast expects 1 argument')
                lhs = Expr('cast', ty, t, (args[0],)) if self.hm is not None else cast(args[0], ty, explicit=True)
            else:
                first = self.expr()
                if self.take(','):
                    items = [first]
                    if not self.take(')'):
                        while True:
                            items.append(self.expr())
                            if self.take(')'):
                                break
                            self.expect(',')
                    lhs = Expr('tuple', T.tuple_type([x.type.decay() for x in items]), t, tuple(items))
                else:
                    self.expect(')')
                    lhs = first
        elif t.text in ('+', '-', '~', '!', 'not', '*', '&'):
            val = self.expr(15)
            if self.hm is not None:
                hm = self.hm
                vt = hm.resolve(val.type)
                if t.text == '&':
                    lhs = Expr('address', T.pointer(val.type), t, (val,))
                elif t.text == '*':
                    vd = hm.resolve(val.type.decay())
                    if vd.kind == 'ptr':
                        lhs = Expr('deref', vd.base, t, (val,))
                    else:
                        inner = hm.fresh_any(t, 'dereference')
                        hm.unify(vd, T.pointer(inner), t)
                        lhs = Expr('deref', inner, t, (val,))
                elif t.text in ('!', 'not'):
                    lhs = Expr('unary', T.BOOL, t, (val,), '!')
                elif t.text == '~' and vt.plain.kind in ('mask', 'mask_of'):
                    lhs = Expr('bmask', vt.plain, t, (val,))
                elif val.untyped and val.kind == 'int':
                    nv = {'+': lambda: +val.value, '-': lambda: -val.value, '~': lambda: ~val.value}[t.text]()
                    dty = T.integer_type(str(nv), nv) if nv >= 0 else T.LONG
                    lhs = Expr('int', hm.fresh_int(t, default_ty=dty), t, value=nv, untyped=True)
                else:
                    lhs = Expr('unary', hm.constrain_int(vt, t), t, (val,), t.text)
            elif t.text == '&':
                if not val.lvalue and val.type.kind != 'function':
                    t.error('address needs an lvalue or function')
                lhs = Expr('address', T.pointer(val.type), t, (val,))
            elif t.text == '*':
                val = decay(val)
                if val.type.kind != 'ptr':
                    t.error('dereference needs a pointer')
                lhs = Expr('deref', val.type.base, t, (val,))
            elif t.text in ('!', 'not'):
                if val.type.plain.kind == 'mask':
                    b = self.mask_bits_expr(val, t)
                    lhs = Expr('binary', T.BOOL, t, (b, Expr('int', val.type.plain.mask_repr, t, value=0)), '==')
                else:
                    val = decay(val)
                    if not val.type.scalar:
                        t.error('not needs a scalar')
                    lhs = Expr('unary', T.BOOL, t, (val,), '!')
            elif t.text == '~' and val.type.plain.kind == 'mask':
                mty = val.type.plain
                if val.kind == 'vmask':
                    lhs = Expr('vmask', mty, t, val.args, not val.value)
                else:
                    rty = mty.mask_repr
                    b = self.mask_bits_expr(val, t)
                    inv = Expr('binary', rty, t, (b, Expr('int', rty, t, value=(1 << mty.bits) - 1)), '^')
                    lhs = Expr('bmask', mty, t, (inv,))
            else:
                if val.type.kind != 'int':
                    t.error('unary arithmetic needs an integer')
                if val.untyped and val.kind == 'int':
                    nv = {'+': lambda: +val.value, '-': lambda: -val.value, '~': lambda: ~val.value}[t.text]()
                    lhs = Expr('int', T.integer_type(str(nv), nv) if nv >= 0 else T.LONG, t, value=nv, untyped=True)
                else:
                    ty = T.promote(val.type)
                    lhs = Expr('unary', ty, t, (cast(val, ty),), t.text)
        elif t.text in ('load', 'load_aligned', 'mload', 'splat', 'zero', 'store', 'store_aligned') and (self.token.text == '(' or self._looks_like_generic_call()):
            explicit_ty = None
            if self.take('<'):
                explicit_ty = self.parse_type()
                self.expect_gt()
            lhs = self.parse_special_call(t, explicit_ty=explicit_ty)
        elif t.text in self.types and self.types[t.text].kind in ('int', 'vector', 'mask', 'pack', 'tparam') and self.token.text == '.':
            lhs = self.type_assoc(t)
        elif t.text in self.types and self.types[t.text].kind in ('int', 'mask') and self.token.text == '(':
            args = self.arg_list()
            if len(args) != 1:
                t.error('%s(...) cast expects 1 argument' % t.text)
            lhs = Expr('cast', self.types[t.text], t, (args[0],)) if self.hm is not None else cast(coerce_untyped(args[0], self.types[t.text], explicit=True), self.types[t.text], explicit=True)
        elif t.text in self.types and self.types[t.text].kind == 'pack' and self.token.text == '(':
            pty = self.types[t.text]
            args = self.arg_list()
            if len(args) != pty.count:
                t.error('%s(...) expects %d arguments' % (t.text, pty.count))
            if self.hm is not None:
                for a in args:
                    self.hm.constrain_arg(a.type, pty.base, t)
                lhs = Expr('pack_make', pty, t, tuple(args))
            else:
                lhs = Expr('pack_make', pty, t, tuple(cast(a, pty.base) for a in args))
        elif t.text == 'isa' and self.token.text == '.':
            self.i += 1
            attr = self.ident()
            val, ty = self.isa_attr(attr)
            lhs = Expr('int', ty, attr, value=int(val))
        elif t.text in ('first', 'some', 'stream', 'mstore', 'storea',
                        'select', 'min', 'max', 'pin', 'ctz', 'tzcnt', 'clz', 'bzhi', 'blsmsk', 'blsr', 'blsi',
                        'aligned', 'disjoint', 'len',
                        'rep_movsb', 'rep_stosb', 'sfence', 'mfence', 'lfence', 'prefetcht0', 'rdtsc', 'rdpid', 'xgetbv', 'cpuid') and self.token.text == '(':
            lhs = self.parse_special_call(t)
        elif t.text in CONSTANTS:
            ty, val = CONSTANTS[t.text]
            if self.hm is not None and t.text == 'null':
                lhs = Expr('int', self.hm.fresh_null(t), t, value=0)
            else:
                lhs = Expr('int', ty, t, value=val)
        elif t.kind == 'ident':
            ct = self.lookup_comptime(t.text)
            if ct is not None:
                val, ty = ct
                if self.hm is not None and ty != T.BOOL:
                    tv = self.hm.fresh_int(t, default_ty=ty, desc=t.text)
                    self.hm.bind_site(self._hm_key(t), tv)
                    lhs = Expr('int', tv, t, value=int(val), untyped=True)
                else:
                    lhs = Expr('int', ty, t, value=int(val), untyped=(ty != T.BOOL))
            else:
                d = self.lookup(t.text)
                if d is None:
                    t.error('undeclared identifier ' + t.text)
                if d.attrs.get('comptime_template') and self.token.text not in ('(', '<'):
                    t.error('generic/comptime function %s must be called directly' % t.text)
                if 'enum' in d.storage or 'const_val' in d.storage:
                    if self.hm is not None and d.type.kind == 'int' and not d.type.is_bool:
                        tv = self.hm.fresh_int(t, default_ty=d.type, desc=t.text)
                        self.hm.bind_site(self._hm_key(t), tv)
                        lhs = Expr('int', tv, t, value=d.init, untyped=True)
                    else:
                        lhs = Expr('int', d.type, t, value=d.init, untyped=(d.type.kind == 'int' and not d.type.is_bool))
                else:
                    if d.attrs.get('infer_ret') and d in self.lazy_bodies and d not in self.parsed_bodies:
                        lfpath, ltoks, lidx = self.lazy_bodies[d]
                        self._parse_body_eager(d, lfpath, ltoks, lidx)
                    lhs = Expr('var', d.type, t, value=d)
        else:
            t.error('expected expression, got %r' % t.text)

        while True:
            op = self.token
            if op.text == '[':
                self.i += 1
                idx = self.expr()
                self.expect(']')
                if self.hm is not None:
                    lt = self.hm.resolve(lhs.type)
                    if lt.plain.kind in ('ptr', 'array', 'pack'):
                        elem = lt.plain.base
                    else:
                        elem = self.hm.fresh_any(op, 'index')
                        self.hm.add_deferred('index_elem', lt, elem, op)
                    lhs = Expr('index', elem, op, (lhs, idx))
                    continue
                if lhs.type.plain.kind == 'pack':
                    ci = const(idx)
                    if ci is None or not 0 <= ci < lhs.type.plain.count:
                        op.error('pack index must be a constant in 0..%d' % lhs.type.plain.count)
                    lhs = Expr('pack_get', lhs.type.plain.base, op, (lhs,), ci)
                    continue
                base = decay(lhs)
                if base.type.kind != 'ptr' or idx.type.kind != 'int':
                    op.error('index needs a pointer and integer')
                lhs = Expr('index', base.type.base, op, (base, cast(idx, T.promote(idx.type))))
            elif op.text == '<' and lhs.kind == 'var' and lhs.value.attrs.get('comptime_template') and self._looks_like_generic_call():
                self.i += 1
                gargs = self._parse_generic_args()
                lhs = self._call_generic_fn(lhs.value, op, explicit_ct_args=gargs)
            elif op.text == '(':
                if lhs.kind == 'var' and lhs.value.attrs.get('comptime_template'):
                    lhs = self._call_generic_fn(lhs.value, op)
                    continue
                args = self.arg_list()
                callee = decay(lhs)
                cty = self.hm.resolve(callee.type) if self.hm is not None else callee.type
                if cty.kind != 'ptr' or cty.base.kind != 'function':
                    op.error('call needs a function')
                params = cty.base.params
                if len(args) != len(params):
                    op.error('expected %d arguments, got %d' % (len(params), len(args)))
                if self.hm is not None:
                    for a, p in zip(args, params):
                        self.hm.constrain_arg(a.type, p, op)
                    lhs = Expr('call', cty.base.base, op, (callee, *args), None)
                    continue
                args = [cast(coerce_untyped(a, p), p) for a, p in zip(args, params)]
                lhs = Expr('call', callee.type.base.base, op, (callee, *args), None)
            elif op.text == '.':
                self.i += 1
                lt = self.hm.resolve(lhs.type) if self.hm is not None else lhs.type
                if lt.plain.kind == 'tuple' and self.token.kind == 'number':
                    ntok = self.token
                    self.i += 1
                    idx, _, _ = parse_number(ntok)
                    if not 0 <= idx < len(lt.plain.params):
                        ntok.error('tuple index %d out of range' % idx)
                    lhs = Expr('tuple_get', lt.plain.params[idx], op, (lhs,), idx)
                    continue
                name = self.ident()
                if self.hm is not None:
                    slt = self.hm.resolve(lt.base) if lt.kind == 'ptr' else lt
                    if slt.kind == 'struct':
                        member = slt.base.member(name.text)
                        lhs = Expr('member', member[1].qualify(*slt.qualifiers), op, (lhs,), member)
                        continue
                    if self.token.text == '(':
                        margs = self.arg_list()
                        lhs = self._hm_method(lhs, lt, name, margs)
                        continue
                    op.error('member access needs a struct, tuple, vector, mask, or pack, got %s' % lt)
                if lhs.type.plain.kind == 'vector':
                    lhs = self.vec_method(lhs, name)
                    continue
                if lhs.type.plain.kind == 'mask':
                    lhs = self.mask_method(lhs, name)
                    continue
                if lhs.type.plain.kind == 'pack':
                    lhs = self.pack_method(lhs, name)
                    continue
                if lhs.type.kind == 'ptr' and lhs.type.base.kind == 'struct':
                    lhs = Expr('deref', lhs.type.base, op, (lhs,))
                if lhs.type.kind != 'struct':
                    op.error('member access needs a struct, tuple, vector, mask, or pack, got %s' % lhs.type)
                try:
                    member = lhs.type.base.member(name.text)
                except ValueError as e:
                    name.error(str(e))
                lhs = Expr('member', member[1].qualify(*lhs.type.qualifiers), op, (lhs,), member)
            elif _PREC.get(op.text, -1) >= prec:
                self.i += 1
                rhs = self.expr(_PREC[op.text] + (0 if op.text in _ASSIGN else 1))
                lhs = self.binary(op, lhs, rhs)
            else:
                break
        return lhs

    def modifiable(self, e):
        if e.kind == 'var' and e.value.name in self.frozen_step_vars:
            e.token.error('step variable %r cannot be modified inside step body' % e.value.name)
        if not e.lvalue or 'const' in e.type.qualifiers or e.type.kind == 'array':
            e.token.error('expected a modifiable lvalue')

    def binary(self, op, lhs, rhs):
        if self.hm is not None:
            return self._hm_binary(op, lhs, rhs)
        if op.text == '=' and lhs.kind == 'tuple':
            if rhs.type.plain.kind != 'tuple' or len(lhs.args) != len(rhs.type.plain.params):
                op.error('incompatible tuple assignment')
            for item in lhs.args:
                self.modifiable(item)
            return Expr('tuple_assign', lhs.type.plain, op, (lhs, rhs))
        if op.text in _ASSIGN:
            self.modifiable(lhs)
            if op.text != '=':
                if op.text not in ('<<=', '>>=') and lhs.type.plain.kind == 'int':
                    cast(coerce_untyped(rhs, lhs.type.plain), lhs.type.plain)
                rhs = self.binary(replace(op, text=op.text[:-1]), lhs, rhs)
                return Expr('compound_assign', lhs.type.plain, op, (lhs, cast(coerce_untyped(rhs, lhs.type.plain), lhs.type.plain, explicit=True)))
            return Expr('assign', lhs.type.plain, op, (lhs, cast(coerce_untyped(rhs, lhs.type.plain), lhs.type.plain)))
        lhs, rhs = decay(lhs), decay(rhs)
        a, b = lhs.type.plain, rhs.type.plain
        if a.kind == 'vector' and op.text in ('==', '!=') and (b == a or (rhs.kind == 'int' and const(rhs) == 0)):
            return self.make_vec_cmp(lhs, rhs, op.text == '!=', op)
        if a.kind == 'pack' and op.text in ('==', '!=') and rhs.kind == 'int' and const(rhs) == 0:
            return Expr('pack_cmp', T.BOOL, op, (lhs,), op.text == '!=')
        if a.kind == 'vector' and b.kind == 'vector' and a == b:
            pfx, sfx = VEC_PFX[a.bits]
            vops = {'&': 'and_' + sfx, '|': 'or_' + sfx, '^': 'xor_' + sfx, '+': 'add_epi8', '-': 'sub_epi8'}
            if op.text not in vops:
                op.error('unsupported vector operator ' + op.text)
            return builtin_expr(pfx + '_' + vops[op.text], op, [lhs, rhs])
        if a.kind == 'pack' and op.text in ('&', '|', '^') and (b == a or b == a.base):
            return Expr('pack_op', a, op, (lhs, rhs), op.text)
        if a.kind == 'mask' and b.kind == 'mask' and a == b and op.text in ('&', '|', '^'):
            if lhs.kind == 'vmask' and rhs.kind == 'vmask':
                pfx, sfx = VEC_PFX[lhs.args[0].type.bits]
                if not lhs.value and not rhs.value and op.text in ('&', '|'):
                    comb = builtin_expr(pfx + '_' + ('and_' if op.text == '&' else 'or_') + sfx, op, [lhs.args[0], rhs.args[0]])
                    return Expr('vmask', a, op, (comb,), False)
                if op.text == '&' and lhs.value and not rhs.value:
                    comb = builtin_expr(pfx + '_andnot_' + sfx, op, [lhs.args[0], rhs.args[0]])
                    return Expr('vmask', a, op, (comb,), False)
                if op.text == '&' and not lhs.value and rhs.value:
                    comb = builtin_expr(pfx + '_andnot_' + sfx, op, [rhs.args[0], lhs.args[0]])
                    return Expr('vmask', a, op, (comb,), False)
            rty = a.mask_repr
            wp = T.promote(rty)
            comb = Expr('binary', wp, op, (cast(self.mask_bits_expr(lhs, op), wp, explicit=True), cast(self.mask_bits_expr(rhs, op), wp, explicit=True)), op.text)
            return Expr('bmask', a, op, (cast(comb, rty, explicit=True),))
        if a.kind == 'mask' and b.kind == 'int' and op.text in ('<<', '>>'):
            rty = a.mask_repr
            wp = T.promote(rty)
            sh = Expr('binary', wp, op, (cast(self.mask_bits_expr(lhs, op), wp, explicit=True), cast(rhs, wp, explicit=True)), op.text)
            return Expr('bmask', a, op, (cast(sh, rty, explicit=True),))
        if a.kind == 'mask' or b.kind == 'mask':
            if a.kind == 'mask':
                lhs = self.mask_bits_expr(lhs, op)
                a = lhs.type.plain
            if b.kind == 'mask':
                rhs = self.mask_bits_expr(rhs, op)
                b = rhs.type.plain
        if op.text in ('and', 'or'):
            if not a.scalar or not b.scalar:
                op.error('logical operands must be scalar')
            return Expr('binary', T.BOOL, op, (lhs, rhs), '&&' if op.text == 'and' else '||')
        if op.text in ('+', '-') and (a.kind == 'ptr' or b.kind == 'ptr'):
            if a.kind == 'ptr' and b.kind == 'int':
                return Expr('binary', a, op, (lhs, cast(rhs, T.LONG)), op.text)
            if op.text == '+' and a.kind == 'int' and b.kind == 'ptr':
                return Expr('binary', b, op, (cast(lhs, T.LONG), rhs), op.text)
            if op.text == '-' and a.kind == b.kind == 'ptr' and T.compatible(a.base, b.base):
                return Expr('binary', T.LONG, op, (lhs, rhs), op.text)
            op.error('invalid pointer arithmetic')
        if op.text in ('==', '!=', '<', '>', '<=', '>=') and (a.kind == 'ptr' or b.kind == 'ptr'):
            if a.kind == 'ptr':
                rhs = cast(rhs, a)
            else:
                lhs = cast(lhs, b)
            return Expr('binary', T.BOOL, op, (lhs, rhs), op.text)
        # Coerce polymorphic untyped integer literals to the peer's concrete integer type!
        if lhs.untyped and not rhs.untyped and b.kind == 'int':
            lhs = coerce_untyped(lhs, b)
            a = b
        elif rhs.untyped and not lhs.untyped and a.kind == 'int':
            rhs = coerce_untyped(rhs, a)
            b = a
        try:
            ty = T.arithmetic(a, b)
        except ValueError as e:
            op.error(str(e))
        if op.text in ('<<', '>>'):
            res = T.promote(a)
            lhs, rhs = cast(lhs, res), cast(rhs, T.promote(b))
        else:
            lhs, rhs = cast(lhs, ty), cast(rhs, ty)
            res = T.BOOL if op.text in ('==', '!=', '<', '>', '<=', '>=') else ty
        return Expr('binary', res, op, (lhs, rhs), op.text, untyped=(lhs.untyped and rhs.untyped and res.kind == 'int' and not res.is_bool))

    def _hm_binary(self, op, lhs, rhs):
        """Constraint generation for binary operators during HM Pass 1."""
        hm = self.hm
        if op.text == '=' and lhs.kind == 'tuple':
            rt = hm.resolve(rhs.type)
            if rt.plain.kind == 'tuple' and len(rt.plain.params) == len(lhs.args):
                for item, fty in zip(lhs.args, rt.plain.params):
                    hm.constrain_assign(item.type, fty, op)
            return Expr('tuple_assign', lhs.type.plain, op, (lhs, rhs))
        if op.text in _ASSIGN:
            if op.text != '=':
                rhs = self._hm_binary(replace(op, text=op.text[:-1]), lhs, rhs)
            ty = hm.constrain_assign(lhs.type, infer.decay_ty(rhs.type), op)
            return Expr('assign', ty, op, (lhs, rhs))
        a = hm.resolve(lhs.type.decay()).plain
        b = hm.resolve(rhs.type.decay()).plain
        if op.text in ('and', 'or'):
            return Expr('binary', T.BOOL, op, (lhs, rhs), '&&' if op.text == 'and' else '||')
        # Pack / vector comparisons
        if op.text in ('==', '!='):
            if a.kind == 'pack' and rhs.kind == 'int' and const(rhs) == 0:
                return Expr('pack_cmp', T.BOOL, op, (lhs,), op.text == '!=')
            if a.kind == 'vector' or (infer.is_tvar(a) and a.base in ('vec', 'simd', 'load')):
                if rhs.kind == 'int' and const(rhs) == 0:
                    v = hm.constrain_vec(a, op)
                    return Expr('hm_cmp', hm.mask_of(v), op)
                if b.kind == 'vector' or (infer.is_tvar(b) and b.base in ('vec', 'simd', 'load', 'any')):
                    v = hm.constrain_vec(hm.unify(a, b, op), op)
                    return Expr('hm_cmp', hm.mask_of(v), op)
            if b.kind == 'vector' and infer.is_tvar(a):
                v = hm.unify(a, b, op)
                return Expr('hm_cmp', hm.mask_of(v), op)
        # Vector / pack bitwise & arithmetic ops
        if op.text in ('&', '|', '^', '+', '-'):
            if a.kind == 'pack' and op.text in ('&', '|', '^'):
                if infer.is_tvar(b):
                    if b.base == 'vec':
                        hm.unify(b, a.base, op)
                    elif b.base == 'load':
                        hm.unify(b, a, op)
                return Expr('pack_op', a, op, (lhs, rhs), op.text)
            if b.kind == 'pack' and op.text in ('&', '|', '^'):
                if infer.is_tvar(a):
                    if a.base == 'vec':
                        hm.unify(a, b.base, op)
                    elif a.base == 'load':
                        hm.unify(a, b, op)
                return Expr('pack_op', b, op, (lhs, rhs), op.text)
            if a.kind == 'vector' or b.kind == 'vector' or (infer.is_tvar(a) and a.base == 'vec') or (infer.is_tvar(b) and b.base == 'vec'):
                v = hm.unify(a, b, op)
                return Expr('binary', v, op, (lhs, rhs), op.text)
        # Mask ops
        if a.kind in ('mask', 'mask_of') and op.text in ('<<', '>>'):
            return Expr('bmask', a, op, (lhs,))
        if a.kind in ('mask', 'mask_of') and b.kind in ('mask', 'mask_of') and op.text in ('&', '|', '^'):
            m = hm.unify(a, b, op)
            return Expr('bmask', m, op, (lhs, rhs))
        # Pointer arithmetic and comparisons
        if op.text in ('+', '-') and (a.kind == 'ptr' or b.kind == 'ptr'):
            if a.kind == 'ptr' and b.kind == 'ptr':
                return Expr('binary', T.LONG, op, (lhs, rhs), op.text)
            if a.kind == 'ptr':
                hm.constrain_int(b, op)
                return Expr('binary', a, op, (lhs, rhs), op.text)
            hm.constrain_int(a, op)
            return Expr('binary', b, op, (lhs, rhs), op.text)
        if op.text in ('==', '!=', '<', '>', '<=', '>=') and (a.kind == 'ptr' or b.kind == 'ptr'):
            if a.kind == 'ptr' and b.kind == 'ptr':
                hm.unify(a, b, op, pin=False, allow_void_ptr=True)
            return Expr('binary', T.BOOL, op, (lhs, rhs), op.text)
        # Shifts: do NOT unify lhs and rhs types!
        if op.text in ('<<', '>>'):
            la = hm.constrain_int(a, op)
            hm.constrain_int(b, op)
            res = la if infer.is_tvar(la) else T.promote(la)
            return Expr('binary', res, op, (lhs, rhs), op.text)
        # Integer arithmetic and comparisons
        ty = hm.constrain_int_peer(a, b, op)
        res = T.BOOL if op.text in ('==', '!=', '<', '>', '<=', '>=') else ty
        return Expr('binary', res, op, (lhs, rhs), op.text)


def parse_file(path, defines=None, includes=None, isa='sse2', unit=None):
    return SKParser(path, defines, includes, isa=isa, unit=unit).parse_file()
