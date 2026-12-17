"""Kernel DSL (.sk) frontend producing the shared Unit/Decl/Stmt/Expr AST."""
import re
import sys
from dataclasses import replace
from pathlib import Path

from . import ctype as T, mangle
from .builtins import BUILTINS
from .ast import Decl, Expr, Init, Stmt, Unit, cast, const, decay
from .source import Error, Token, literal

_TOKEN = re.compile(
    r'(?P<space>[^\S\n]+)|(?P<newline>\n)|'
    r'(?P<comment>/\*[\s\S]*?\*/|//[^\n]*)|'
    r'(?P<ident>[A-Za-z_][A-Za-z_0-9]*)|'
    r'(?P<number>0[xX][0-9a-fA-F_]+(?:[uUiI](?:8|16|32|64|size)?|[uUlL]+)?|'
    r'0[bB][01_]+(?:[uUiI](?:8|16|32|64|size)?|[uUlL]+)?|'
    r'[0-9][0-9_]*(?:[uUiI](?:8|16|32|64|size)?|[uUlL]+)?)|'
    r'(?P<string>"(?:[^"\\\n]|\\[^\n])*")|'
    r"(?P<char>'(?:[^'\\\n]|\\[^\n])*')|"
    r'(?P<punct>>>=|<<=|\.\.|->|&&|\|\||<=|>=|==|!=|<<|>>|'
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
    '||': 4, '&&': 5, '|': 6, '^': 7, '&': 8,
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


class _IsaRank(int):
    """Sentinel int subtype for ISA tier comparisons (isa < avx2, isa == evex512)."""


def lex_sk(text, path='<string>'):
    tokens = []
    line, col, pos = 1, 1, 0
    path = str(path)
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            Token('', text[pos], path, line, col).error('unrecognized character %r' % text[pos])
        kind, value = m.lastgroup, m.group()
        if kind not in ('space', 'newline', 'comment'):
            tokens.append(Token(kind, value, path, line, col))
        count = value.count('\n')
        line += count
        col = len(value.rsplit('\n', 1)[-1]) + 1 if count else col + len(value)
        pos = m.end()
    return tokens


def parse_number(token):
    text = token.text.replace('_', '')
    m = re.match(r'^(0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)(.*)$', text)
    digits, suffix = m.group(1), m.group(2)
    base = 16 if digits.lower().startswith('0x') else 2 if digits.lower().startswith('0b') else 10
    val = int(digits, base)
    if suffix in PRIMITIVES:
        ty = PRIMITIVES[suffix]
        return val, ty
    if suffix:
        return val, T.integer_type(digits + suffix, val)
    return val, T.integer_type(digits, val)


def builtin_expr(name, tok, args):
    b = BUILTINS[name]
    params = b.params
    if len(args) != len(params):
        tok.error('%s expects %d arguments, got %d' % (name, len(params), len(args)))
    args = [cast(a, p) if p is not None else decay(a) for a, p in zip(args, params)]
    for i, lo, hi in b.immediates:
        v = const(args[i])
        if v is None or not lo <= v <= hi:
            args[i].token.error('intrinsic argument %d must be constant in [%d, %d]' % (i + 1, lo, hi))
    res = args[0].type if b.result == 'arg0' else b.result
    fn_ty = T.pointer(T.function(res, [a.type for a in args]))
    callee = Expr('var', fn_ty, tok, value=Decl(name, fn_ty.base, tok, builtin=b))
    return Expr('call', res, tok, (callee, *args), b)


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
        self.labels = set()
        self.gotos = []
        self.tokens = []
        self.i = 0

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

    def take(self, text):
        if self.token.text == text:
            t = self.token
            self.i += 1
            return t
        return None

    def expect(self, text):
        t = self.take(text)
        if t is None:
            self.token.error('expected %r, got %r' % (text, self.token.text))
        return t

    def ident(self):
        t = self.token
        if t.kind != 'ident':
            t.error('expected identifier, got %r' % t.text)
        self.i += 1
        return t

    def _demand(self, decl):
        if decl in self.lazy_bodies and decl not in self.parsed_bodies:
            fpath, toks, body_idx, req_tok_groups = self.lazy_bodies[decl]
            self.parsed_bodies.add(decl)
            self.work_bodies.append((fpath, toks, body_idx, decl, self.unit_isa, None, req_tok_groups, None, None))
        elif decl in self.lazy_globals:
            fpath, toks, start, storage, attrs, readonly, sym_name = self.lazy_globals.pop(decl)
            saved = (self.current_file, self.tokens, self.i, self.scopes)
            try:
                self.current_file, self.tokens, self.i = fpath, toks, start
                self.scopes = [self.scopes[0]]
                self.parse_global(storage, attrs, readonly, scope=self.scopes[0], sym_name=sym_name)
            finally:
                self.current_file, self.tokens, self.i, self.scopes = saved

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

    def eval_comptime(self, prec=1):
        t = self.token
        self.i += 1
        if t.kind == 'number':
            val, _ = parse_number(t)
            lhs = val
        elif t.text == 'true':
            lhs = True
        elif t.text == 'false':
            lhs = False
        elif t.text == '(':
            lhs = self.eval_comptime()
            self.expect(')')
        elif t.text in ('!', '~', '+', '-'):
            v = self.eval_comptime(15)
            if isinstance(v, _IsaRank):
                t.error('cannot apply %r to ISA value' % t.text)
            if t.text == '!':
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
        elif t.text in self.types and self.types[t.text].kind in ('vector', 'pack', 'int') and self.token.text == '.':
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
            '||': 4, '&&': 5, '|': 6, '^': 7, '&': 8,
            '==': 9, '!=': 9, '<': 10, '>': 10, '<=': 10, '>=': 10,
            '<<': 11, '>>': 11, '+': 12, '-': 12, '*': 13, '/': 13, '%': 13,
        }
        while True:
            op = self.token
            p = ct_prec.get(op.text, -1)
            if p < prec:
                break
            self.i += 1
            rhs = self.eval_comptime(p + 1)
            is_isa_l, is_isa_r = isinstance(lhs, _IsaRank), isinstance(rhs, _IsaRank)
            if is_isa_l or is_isa_r:
                if not (is_isa_l and is_isa_r) or op.text not in ('==', '!=', '<', '<=', '>', '>='):
                    op.error('invalid ISA comparison %r' % op.text)
            is_ty_l, is_ty_r = isinstance(lhs, T.Type), isinstance(rhs, T.Type)
            if is_ty_l or is_ty_r:
                if not (is_ty_l and is_ty_r) or op.text not in ('==', '!='):
                    op.error('invalid type comparison %r' % op.text)
            if op.text == '||':
                lhs = bool(lhs) or bool(rhs)
            elif op.text == '&&':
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

    def lookup(self, name):
        for s in reversed(self.scopes[1:]):
            if name in s:
                return s[name]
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
            # Build outputs may be symlinks to extensionless content hashes.
            # Keep the logical package filename but deduplicate by real path.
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

        # common.sk first, configs.sk last, everything else alphabetically.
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

    def _scan_comptime_if(self, walk):
        taken = False
        while True:
            cond = bool(self.eval_comptime())
            if not taken and cond:
                taken = True
                self.expect('{')
                walk()
                self.expect('}')
            else:
                self.skip_balanced('{', '}')
            if not self.take('else'):
                break
            self.take('comptime')
            if self.take('if'):
                continue
            if not taken:
                self.expect('{')
                walk()
                self.expect('}')
            else:
                self.skip_balanced('{', '}')
            break

    def _scan_file(self, fpath, toks):
        self.current_file, self.tokens, self.i = fpath, toks, 0
        items = []

        def walk():
            while self.token.kind != 'eof' and self.token.text != '}':
                if self.take(';'):
                    continue
                if self.take('comptime'):
                    self.expect('if')
                    self._scan_comptime_if(walk)
                    continue
                attrs = self.parse_attrs()
                is_ext = bool(self.take('extern'))
                if self.token.text not in ('struct', 'enum', 'type', 'fn', 'const', 'var'):
                    self.token.error('unexpected token %r at top level' % self.token.text)
                kind = self.token.text
                self.i += 1
                start = self.i
                items.append((fpath, toks, attrs, is_ext, kind, start))
                self.skip_item()

        walk()
        return items

    def parse_file(self):
        sources, owned, has_configs = self._collect_package()
        extern_kernel_sources = self._extern_kernel_sources
        items = []
        for fpath, toks in sources:
            items.extend(self._scan_file(fpath, toks))

        # Pass 1A: forward struct names, enums, type aliases, compile-time scalar consts, and struct layouts.
        pending_structs = []
        pending_consts = []
        for idx, (fpath, toks, attrs, is_ext, kind, start) in enumerate(items):
            if kind == 'struct':
                self.current_file, self.tokens, self.i = fpath, toks, start
                sname = self.ident()
                self.records.setdefault(sname.text, T.Record(sname.text))
                if self.token.text == '{':
                    pending_structs.append((fpath, toks, start))
        for idx, (fpath, toks, attrs, is_ext, kind, start) in enumerate(items):
            self.current_file, self.tokens, self.i = fpath, toks, start
            if kind == 'enum':
                self.parse_enum()
            elif kind == 'type':
                name = self.ident()
                self.expect('=')
                self.types[name.text] = self.parse_type()
                self.take(';')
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
                    if not self.take('=') or self.token.text == '{':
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
        # Register extern prototypes for polymorphic @kernel roots across all ISA units (for root/configs).
        for fpath, target_isa, toks in extern_kernel_sources:
            self.set_active_isa(target_isa)
            for _, _, attrs, is_ext, kind, start in self._scan_file(fpath, toks):
                if kind != 'fn' or not attrs.get('kernel_root') or attrs.get('always_inline') or attrs.get('spec'):
                    continue
                self.current_file, self.tokens, self.i = fpath, toks, start
                fn_name, fn_ty, name, params, fn_attrs, _, _ = self._parse_fn_sig(attrs)
                if any(p.attrs.get('comptime') for p in params):
                    continue
                sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params], kernel=True, isa=target_isa)
                alias = mangle.logical_isa_name(fn_name, target_isa)
                d = self.bind(Decl(sym, fn_ty, name, frozenset({'extern'}), fn_attrs, params), scope=self.scopes[0], key=alias)
                if d not in self.declarations:
                    self.declarations.append(d)
                # Also expose universal alias for 5-ISA ICF-deduped kernels (e.g. copy_of_rep, fill_rep).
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

        # Standalone compilation / dev/rules.py before configs.sk exists.
        if not has_configs and self.unit_name != 'root' and 'str_table' in self.records and 'str_table' not in self.scopes[0]:
            ty = T.Type('struct', base=self.records['str_table'])
            d = self.bind(Decl('str_table', ty, Token('ident', 'str_table', str(self.path)), frozenset({'extern'})), scope=self.scopes[0], key='str_table')
            if d not in self.declarations:
                self.declarations.append(d)

        # Pass 2A: owned exported global initializers (configs.sk first so section order is deterministic).
        pending_globals.sort(key=lambda g: (0 if g[0].stem == 'configs' else 1))
        for fpath, toks, start, storage, attrs, readonly, sym_name in pending_globals:
            self.current_file, self.tokens, self.i = fpath, toks, start
            self.parse_global(storage, attrs, readonly, scope=self.scopes[0], sym_name=sym_name)

        # Pass 2B: owned function bodies + demand-loaded shared helpers + comptime specializations.
        while self.work_bodies:
            fpath, toks, body_idx, decl, target_isa, opt_w, req_tok_groups, ct_env, ct_types = self.work_bodies.pop(0)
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
                self._parse_fn_body(decl, req_tok_groups)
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
        while self.take('@'):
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
                        cname = literal(self.token.text, self.token).decode()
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
            elif name.text == 'requires':
                self.expect('(')
                start = self.i
                depth = 1
                while self.token.kind != 'eof' and depth > 0:
                    if self.token.text == '(':
                        depth += 1
                    elif self.token.text == ')':
                        depth -= 1
                        if depth == 0:
                            break
                    self.i += 1
                end = self.i
                self.expect(')')
                attrs.setdefault('requires_toks', []).append(self.tokens[start:end])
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
            elif name.text == 'tail':
                attrs['must_tail'] = name
            elif name.text == 'spec':
                spec_slot = True
                if self.take('('):
                    spec_slot = self.ident().text
                    self.expect(')')
                attrs['spec'] = spec_slot
            else:
                name.error('unknown attribute @' + name.text)
        return attrs

    def skip_balanced(self, open_tok, close_tok):
        if self.token.text != open_tok:
            self.token.error('expected %r, got %r' % (open_tok, self.token.text))
        depth = 0
        while self.token.kind != 'eof':
            if self.token.text == open_tok:
                depth += 1
            elif self.token.text == close_tok:
                depth -= 1
                self.i += 1
                if depth == 0:
                    return
                continue
            self.i += 1
        self.token.error('unterminated ' + open_tok)

    def skip_item(self):
        start_i = self.i
        while self.token.kind != 'eof':
            t = self.token.text
            if t == '}':
                return
            if t == '{':
                self.skip_balanced('{', '}')
                self.take(';')
                return
            if t == '(':
                self.skip_balanced('(', ')')
                continue
            if t == '[':
                self.skip_balanced('[', ']')
                continue
            if self.take(';'):
                return
            if self.i > start_i and t in ('fn', 'extern', 'var', 'const', 'struct', 'enum', 'type', 'comptime', '@') and self.token.line != self.prev().line:
                return
            self.i += 1

    def parse_type(self):
        if self.take('('):
            first = self.parse_type()
            if not self.take(','):
                self.expect(')')
                return first
            items = [first]
            if not self.take(')'):
                while True:
                    items.append(self.parse_type())
                    if self.take(')'):
                        break
                    self.expect(',')
            return T.tuple_type(items)
        if self.take('*'):
            is_const = False
            is_noalias = False
            while self.token.text in ('const', 'noalias'):
                if self.take('const'):
                    is_const = True
                elif self.take('noalias'):
                    is_noalias = True
            inner = self.parse_type()
            ptr = T.pointer(inner.qualify('const') if is_const else inner)
            return ptr.qualify('noalias') if is_noalias else ptr
        if self.take('['):
            if self.take(']'):
                count = None
            else:
                e = self.expr()
                count = const(e)
                if count is None or count <= 0:
                    e.token.error('array bound must be a positive integer constant')
                self.expect(']')
            return T.array(self.parse_type(), count)
        if self.take('fn'):
            self.expect('(')
            params = []
            if not self.take(')'):
                while True:
                    if self.token.kind == 'ident' and self.tokens[self.i + 1].text == ':':
                        self.i += 2
                    params.append(self.parse_type().decay())
                    if self.take(')'):
                        break
                    self.expect(',')
            ret = self.parse_type() if self.take('->') else T.VOID
            return T.pointer(T.function(ret, params))
        t = self.ident()
        if t.text in ('vec', 'mask') and self.take('<'):
            we = self.expr(11)
            w = const(we)
            if w not in (16, 32, 64):
                we.token.error('%s<W> expects W in 16, 32, 64' % t.text)
            self.expect('>')
            if t.text == 'vec':
                return {16: T.V128, 32: T.V256, 64: T.V512}[w]
            return T.mask_type(w, self.active_evex or w == 64)
        if t.text == 'pack' and self.take('<'):
            ke = self.expr(11)
            k = const(ke)
            if k is None or k <= 0:
                ke.token.error('pack<K, V> expects positive K')
            vty = self.active_vec
            if self.take(','):
                vty = self.parse_type()
            self.expect('>')
            if vty.kind != 'vector':
                t.error('pack element must be a vector type')
            return T.pack_type(vty, k)
        if t.text in self.types:
            return self.types[t.text]
        if t.text in self.records:
            return T.Type('struct', base=self.records[t.text])
        t.error('unknown type ' + t.text)

    def parse_struct(self):
        name = self.ident()
        rec = self.records.setdefault(name.text, T.Record(name.text))
        if not self.take('{'):
            self.take(';')
            return
        fields = []
        while not self.take('}'):
            fname = self.ident()
            self.expect(':')
            ftype = self.parse_type()
            fields.append((fname.text, ftype))
            self.take(',')
            self.take(';')
        try:
            rec.complete(fields)
        except ValueError as e:
            name.error(str(e))

    def parse_enum(self):
        if self.token.kind == 'ident':
            self.i += 1
        self.expect('{')
        val = 0
        while not self.take('}'):
            name = self.ident()
            if self.take('='):
                e = self.expr()
                val = const(e)
                if val is None:
                    name.error('enum value is not constant')
            self.bind(Decl(name.text, T.INT, name, frozenset({'enum'}), init=val))
            val += 1
            self.take(',')
        self.take(';')

    def _parse_requires_list(self, req_exprs, params):
        pnames = {p.name: idx for idx, p in enumerate(params) if p.name}
        conds = []
        disjoint = []
        param_aligns = {}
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
                conds.append(e.args[1])
                continue
            conds.append(e)
        return conds, disjoint, param_aligns

    def _pass1_fn(self, fpath, toks, start, attrs, is_ext, is_owned):
        if attrs.get('spec'):
            if self.unit_name != 'sse2' and not is_owned:
                return
            fn_name, fn_ty, name, params, fn_attrs, req_tok_groups, has_body = self._parse_fn_sig(attrs)
            if has_body:
                sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params])
                d = self.bind(Decl(sym, fn_ty, name, frozenset({'static'}), fn_attrs, params), scope=self.spec_scope, key=fn_name)
                if d not in self.declarations:
                    self.declarations.append(d)
                d.params = params
                self.parsed_bodies.add(d)
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, req_tok_groups, None, None))
            return

        sig_idx = self.i
        fn_name, fn_ty, name, params, fn_attrs, req_tok_groups, has_body = self._parse_fn_sig(attrs)
        if any(p.attrs.get('comptime') for p in params):
            if not has_body:
                name.error('comptime function %s must have a body' % fn_name)
            if not fn_attrs.get('always_inline'):
                name.error('comptime function %s must be @inline' % fn_name)
            fn_attrs['comptime_template'] = (fpath, toks, sig_idx, self.i, params, fn_ty.base, dict(fn_attrs), req_tok_groups)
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
            self.lazy_bodies[d] = (fpath, toks, self.i, req_tok_groups)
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
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, req_tok_groups, None, None))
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
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, req_tok_groups, None, None))
            return

        if fn_attrs.get('kernel_root'):
            if self.unit_name in ISA_UNITS or is_owned:
                sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params], kernel=True, isa=self.unit_isa)
                d = self.bind(Decl(sym, fn_ty, name, frozenset(), fn_attrs, params), scope=self.scopes[0], key=fn_name)
                if d not in self.declarations:
                    self.declarations.append(d)
                d.params = params
                self.parsed_bodies.add(d)
                self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, req_tok_groups, None, None))
            return

        # Internal module-visible function: _SK-mangled, demand-loaded in caller's ISA.
        sym = mangle.mangle_fn(fpath.stem, fn_name, [p.type for p in params],
                               isa=self.unit_isa if self.unit_name in ISA_UNITS else None)
        d = self.bind(Decl(sym, fn_ty, name, frozenset({'static'}), fn_attrs, params), scope=self.scopes[0], key=fn_name)
        if d not in self.declarations:
            self.declarations.append(d)
        d.params = params
        if is_owned and self.unit_name not in ISA_UNITS and self.unit_name != 'root':
            self.parsed_bodies.add(d)
            self.work_bodies.append((fpath, toks, self.i, d, self.unit_isa, None, req_tok_groups, None, None))
        else:
            self.lazy_bodies[d] = (fpath, toks, self.i, req_tok_groups)

    def _parse_fn_sig(self, attrs, ct_types=None):
        saved_tparams = {}
        try:
            if ct_types:
                for k, v in ct_types.items():
                    saved_tparams[k] = self.types.get(k)
                    self.types[k] = v
            name = self.ident()
            fn_name = name.text
            self.expect('(')
            params = []
            if not self.take(')'):
                while True:
                    is_ct = bool(self.take('comptime'))
                    ptok = self.token
                    if self.token.kind == 'ident' and self.tokens[self.i + 1].text == ':':
                        pname = self.ident().text
                        self.expect(':')
                    else:
                        pname = ''
                    if is_ct and self.take('type'):
                        if not pname:
                            ptok.error('comptime type parameter must be named')
                        p_attrs = {'comptime': 'type'}
                        pty = T.VOID
                        if ct_types is None:
                            if pname not in saved_tparams:
                                saved_tparams[pname] = self.types.get(pname)
                            self.types[pname] = T.Type('tparam', base=pname)
                    else:
                        raw_pty = self.parse_type()
                        p_attrs = {'noalias': True} if 'noalias' in raw_pty.qualifiers else {}
                        pty = raw_pty.decay()
                        if is_ct:
                            if not pname:
                                ptok.error('comptime parameter must be named')
                            if pty.kind != 'int':
                                ptok.error('comptime parameter %s must have integer, bool, or type' % pname)
                            p_attrs['comptime'] = True
                    params.append(Decl(pname, pty, ptok, attrs=p_attrs))
                    if self.take(')'):
                        break
                    self.expect(',')
            ret = T.VOID
            if self.take('->'):
                p_by_name = {p.name: (idx, p) for idx, p in enumerate(params) if p.name}
                if self.token.kind == 'ident' and self.token.text in p_by_name and self.token.text not in self.types and self.token.text not in self.records:
                    rtok = self.ident()
                    idx, pdecl = p_by_name[rtok.text]
                    ret = pdecl.type
                    attrs['returns_param'] = idx
                else:
                    ret = self.parse_type()
            if 'returns_name' in attrs:
                rname = attrs.pop('returns_name')
                for idx, p in enumerate(params):
                    if p.name == rname:
                        attrs['returns_param'] = idx
                        break
                else:
                    name.error('@returns(%s): no parameter named %s' % (rname, rname))
            inline_req_toks = []
            if self.take('requires'):
                start = self.i
                while self.token.kind != 'eof' and self.token.text not in ('{', ';'):
                    self.i += 1
                inline_req_toks.append(self.tokens[start:self.i])
            req_tok_groups = attrs.pop('requires_toks', []) + inline_req_toks
            fn_ty = T.function(ret, [p.type for p in params])
            has_body = (self.token.text == '{')
            if not has_body:
                self.take(';')
            return fn_name, fn_ty, name, params, attrs, req_tok_groups, has_body
        finally:
            for k, old in saved_tparams.items():
                if old is None:
                    self.types.pop(k, None)
                else:
                    self.types[k] = old

    def _parse_fn_body(self, d, req_tok_groups):
        params = d.params
        self.func, self.labels, self.gotos = d, set(), []
        self.scopes.append({})
        for p in params:
            if not p.name:
                p.token.error('function definition needs named parameters')
            self.bind(p)
        req_exprs = []
        for tgroup in req_tok_groups:
            if not tgroup:
                continue
            saved_stream = (self.tokens, self.i)
            self.tokens = [*tgroup, Token('eof', '', str(self.current_file))]
            self.i = 0
            while self.token.kind != 'eof':
                req_exprs.append(self.expr())
                if not self.take(','):
                    break
            self.tokens, self.i = saved_stream
        if req_exprs:
            conds, disj, p_aligns = self._parse_requires_list(req_exprs, params)
            if disj:
                d.attrs['disjoint'] = list(d.attrs.get('disjoint', ())) + disj
            for idx, al in p_aligns.items():
                params[idx].attrs['aligned'] = max(params[idx].attrs.get('aligned', 1), al)
            d.attrs['requires'] = conds
        d.body = self.block(new_scope=False)
        self.definitions.append(d)
        for g in self.gotos:
            if g.text not in self.labels:
                g.error('undefined label ' + g.text)
        self.scopes.pop()
        self.func = None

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
                    self.take(';')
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
        self.take(';')

    def initializer(self):
        tok = self.token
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
                init.expr = cast(init.expr, type_.plain)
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
        tok = self.expect('{')
        if new_scope:
            self.scopes.append({})
        body = []
        while not self.take('}'):
            if self.token.kind == 'eof':
                self.token.error('unfinished block')
            s = self.stmt()
            if isinstance(s, list):
                body.extend(s)
            else:
                body.append(s)
        if new_scope:
            self.scopes.pop()
        return Stmt('block', tok, tuple(body))

    def parse_cond(self):
        e = self.expr()
        if not e.type.decay().scalar:
            e.token.error('condition must be scalar')
        return e

    def loop_body(self):
        self.loops += 1
        s = self.block()
        self.loops -= 1
        return s

    def parse_local_decl(self, attrs, mutable):
        t = self.token
        if self.take('('):
            names = []
            while True:
                ntok = self.ident()
                names.append(ntok)
                if self.take(')'):
                    break
                self.expect(',')
            self.expect('=')
            rhs = self.expr()
            if rhs.type.kind != 'tuple' or len(rhs.type.params) != len(names):
                t.error('cannot destructure %s into %d bindings' % (rhs.type, len(names)))
            decls = []
            for ntok, fty in zip(names, rhs.type.params):
                if ntok.text == '_':
                    decls.append(None)
                    continue
                ety = fty.qualify('const') if (not mutable and fty.kind not in ('array', 'struct')) else fty
                d = self.bind(Decl(ntok.text, ety, ntok, frozenset(), attrs))
                decls.append(d)
            self.take(';')
            return Stmt('tuple_decl', t, (rhs,), value=decls)
        decls = []
        while True:
            name = self.ident()
            ty = self.parse_type() if self.take(':') else None
            init = self.initializer() if self.take('=') else None
            if ty is None:
                if init is None or init.expr is None:
                    name.error('local %s needs a type or initializer' % name.text)
                ty = init.expr.type.decay()
            if init is not None:
                ty = self.check_init(ty, init)
            if not mutable and ty.kind not in ('array', 'struct'):
                ty = ty.qualify('const')
            d = self.bind(Decl(name.text, ty, name, frozenset(), attrs, init=init))
            decls.append(d)
            if not self.take(','):
                break
        self.take(';')
        return Stmt('decl', t, value=decls)

    def stmt(self):
        t = self.token
        if t.text == '{':
            return self.block()
        if self.take(';'):
            return Stmt('empty', t)
        attrs = self.parse_attrs() if t.text == '@' else {}
        t = self.token
        pragmas = []
        if attrs.get('nounroll'):
            pragmas.append(Stmt('pragma', t, value='unroll'))
        if attrs.get('separate_ivs'):
            pragmas.append(Stmt('pragma', t, value='separate_ivs'))
        if pragmas:
            inner = self.stmt()
            return [*pragmas, *(inner if isinstance(inner, list) else [inner])]
        must_tail = attrs.pop('must_tail', None)
        if must_tail is not None and (
            t.text in ('if', 'while', 'loop', 'do', 'for', 'comptime', 'let', 'var', 'break', 'continue', 'goto', 'likely', 'unlikely')
            or (t.text in ('assume', 'pin') and self.tokens[self.i + 1].text == '(')
            or (t.kind == 'ident' and self.tokens[self.i + 1].text == ':')
        ):
            must_tail.error('@tail only applies to return or call statement')
        if self.take('comptime'):
            if self.take('if'):
                return self._parse_comptime_if_stmt(t)
            if self.take('for'):
                return self._parse_comptime_for_stmt(t)
            t.error("expected 'if' or 'for' after 'comptime'")
        hint = None
        if t.text in ('likely', 'unlikely') and self.tokens[self.i + 1].text == 'if':
            hint = t.text
            self.i += 1
            t = self.token
        if self.take('if'):
            cond = self.parse_cond()
            yes = self.block()
            no = None
            if self.take('else'):
                if self.token.text in ('if', 'likely', 'unlikely'):
                    no = self.stmt()
                else:
                    no = self.block()
            return Stmt('if', t, (cond, yes, no), value=hint)
        if self.take('while'):
            return Stmt('while', t, (self.parse_cond(), self.loop_body()))
        if self.take('loop'):
            return Stmt('while', t, (None, self.loop_body()))
        if self.take('do'):
            body = self.loop_body()
            self.expect('while')
            cond = self.parse_cond()
            self.take(';')
            return Stmt('do', t, (body, cond))
        if self.take('for'):
            return self.parse_for(t)
        if self.take('let'):
            return self.parse_local_decl(attrs, mutable=False)
        if self.take('var'):
            return self.parse_local_decl(attrs, mutable=True)
        if self.take('return'):
            if self.func is None:
                t.error('return outside a function')
            result = self.func.type.base
            if self.token.text in ('}', ';') or self.token.line != t.line:
                val = None
                if result.kind != 'void' and 'returns_param' in self.func.attrs:
                    pdecl = self.func.params[self.func.attrs['returns_param']]
                    val = Expr('var', pdecl.type, t, value=pdecl)
            else:
                val = self.expr()
            if must_tail is not None:
                inner = val
                while inner is not None and inner.kind == 'cast':
                    inner = inner.args[0]
                if inner is None or inner.kind != 'call' or inner.value is not None:
                    must_tail.error('@tail requires a function call')
                if inner.type.plain.kind == 'tuple':
                    must_tail.error('@tail cannot be used with tuple return')
            if val is not None:
                val = cast(val, result)
            elif result.kind != 'void':
                t.error('return needs a value')
            self.take(';')
            return Stmt('return', t, (val,), value=must_tail)
        if t.text == 'assume' and self.tokens[self.i + 1].text == '(':
            self.i += 1
            args = self.arg_list()
            self.take(';')
            stmts = [Stmt('assume', t, (a,)) for a in args if a.kind != 'domain_disjoint']
            return stmts if len(stmts) != 1 else stmts[0]
        if t.text in ('break', 'continue'):
            self.i += 1
            if not self.loops:
                t.error(t.text + ' outside a loop')
            self.take(';')
            return Stmt(t.text, t)
        if self.take('goto'):
            label = self.ident()
            self.gotos.append(label)
            self.take(';')
            return Stmt('goto', t, value=label.text)
        if t.kind == 'ident' and self.tokens[self.i + 1].text == ':':
            self.i += 2
            if t.text in self.labels:
                t.error('duplicate label ' + t.text)
            self.labels.add(t.text)
            nxt = Stmt('empty', t) if self.token.text == '}' else self.stmt()
            return Stmt('label', t, (nxt,), t.text)
        if t.text == 'pin' and self.tokens[self.i + 1].text == '(':
            # Statement form: pin(a, b, ...) pins each lvalue variable in place.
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
            if ok and (self.token.text in (';', '}') or self.token.line != self.prev().line):
                self.take(';')
                return stmts if len(stmts) > 1 else stmts[0]
            self.i = save
        e = self.expr()
        if must_tail is not None:
            if self.func is None or self.func.type.base.kind != 'void':
                must_tail.error('@tail on bare call requires a void function (use @tail before return)')
            if e.kind != 'call' or e.value is not None:
                must_tail.error('@tail requires a function call')
            if e.type.plain.kind == 'tuple':
                must_tail.error('@tail cannot be used with tuple return')
        self.take(';')
        return Stmt('expr', t, (e,), value=must_tail)

    def _parse_comptime_if_stmt(self, t):
        result = None
        while True:
            cond = bool(self.eval_comptime())
            if result is None and cond:
                result = self.block(new_scope=True)
            else:
                self.skip_balanced('{', '}')
            if not self.take('else'):
                break
            self.take('comptime')
            if self.take('if'):
                continue
            if result is None:
                result = self.block(new_scope=True)
            else:
                self.skip_balanced('{', '}')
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

    def _parse_comptime_for_stmt(self, t):
        vars_ = [self.ident()]
        while self.take(','):
            vars_.append(self.ident())
        self.expect('in')
        if self.take('('):
            items = []
            if not self.take(')'):
                while True:
                    items.append(self._parse_comptime_item())
                    if self.take(')'):
                        break
                    self.expect(',')
                    if self.take(')'):
                        break
        else:
            lo = self.eval_comptime()
            self.expect('..')
            hi = self.eval_comptime()
            if isinstance(lo, (_IsaRank, bool)) or isinstance(hi, (_IsaRank, bool)):
                t.error('comptime for range bounds must be integers')
            items = list(range(int(lo), int(hi)))
        body_start = self.i
        self.skip_balanced('{', '}')
        body_end = self.i
        blocks = []
        for item in items:
            env = {}
            if len(vars_) == 1:
                vals = (item,)
            else:
                if not isinstance(item, tuple) or len(item) != len(vars_):
                    t.error('comptime for destructuring mismatch: expected %d values' % len(vars_))
                vals = item
            for vt, val in zip(vars_, vals):
                if isinstance(val, tuple):
                    vt.error('nested tuple binding not supported in comptime for')
                vty = T.BOOL if isinstance(val, bool) else T.integer_type(str(val), int(val))
                env[vt.text] = (val, vty)
            self.i = body_start
            self.comptime_env.append(env)
            blocks.append(self.block(new_scope=True))
            self.comptime_env.pop()
        self.i = body_end
        return Stmt('block', t, tuple(blocks)) if blocks else Stmt('empty', t)

    def _call_comptime_fn(self, tmpl_decl, op):
        tfpath, ttoks, tsig_idx, tbody_idx, all_params, ret_ty, tattrs, treq_toks = tmpl_decl.attrs['comptime_template']
        self.expect('(')
        raw_rt_args = []
        ct_vals = []
        ct_env = {}
        ct_types = {}
        idx = 0
        if not self.take(')'):
            while True:
                if idx >= len(all_params):
                    op.error('expected %d arguments, got more' % len(all_params))
                p = all_params[idx]
                ct_kind = p.attrs.get('comptime')
                if ct_kind == 'type':
                    ty = self.parse_type()
                    ct_vals.append((p.name, ty))
                    ct_types[p.name] = ty
                elif ct_kind:
                    val = self.eval_comptime()
                    if isinstance(val, (_IsaRank, T.Type)):
                        self.prev().error('comptime parameter %s cannot receive an ISA or type value' % p.name)
                    if p.type == T.BOOL:
                        val = bool(val)
                    else:
                        if isinstance(val, bool):
                            self.prev().error('comptime parameter %s expects integer, got bool' % p.name)
                        val = T.convert_integer(int(val), p.type)
                    ct_vals.append((p.name, val))
                    ct_env[p.name] = (val, p.type)
                else:
                    raw_rt_args.append(self.expr())
                idx += 1
                if self.take(')'):
                    break
                self.expect(',')
        if idx != len(all_params):
            op.error('expected %d arguments, got %d' % (len(all_params), idx))
        spec_key = (tmpl_decl, tuple(ct_vals), self.active_isa, self.active_w)
        spec_decl = self.comptime_specs.get(spec_key)
        if spec_decl is None:
            inst_params, inst_ret_ty, inst_attrs = all_params, ret_ty, tattrs
            if ct_types:
                saved_stream = (self.current_file, self.tokens, self.i)
                self.current_file, self.tokens, self.i = tfpath, ttoks, tsig_idx
                try:
                    _, inst_fn_ty, _, inst_params, inst_attrs, _, _ = self._parse_fn_sig(dict(tattrs), ct_types=ct_types)
                    inst_ret_ty = inst_fn_ty.base
                finally:
                    self.current_file, self.tokens, self.i = saved_stream
            rt_params = []
            old_to_new = {}
            for pidx, p in enumerate(inst_params):
                if not p.attrs.get('comptime'):
                    old_to_new[pidx] = len(rt_params)
                    rt_params.append(Decl(p.name, p.type, p.token, attrs=dict(p.attrs)))
            spec_attrs = {k: v for k, v in inst_attrs.items() if k != 'comptime_template'}
            if 'returns_param' in spec_attrs:
                old_rp = spec_attrs['returns_param']
                if old_rp not in old_to_new:
                    op.error('@returns cannot refer to a comptime parameter')
                spec_attrs['returns_param'] = old_to_new[old_rp]
            spec_name = mangle.mangle_fn(tfpath.stem, '%s_ct%d' % (tmpl_decl.name, len(self.comptime_specs)),
                                         [p.type for p in rt_params], isa=self.active_isa)
            spec_ty = T.function(inst_ret_ty, [p.type for p in rt_params])
            spec_decl = Decl(spec_name, spec_ty, tmpl_decl.token, frozenset({'static', 'inline'}), spec_attrs, rt_params)
            self.declarations.append(spec_decl)
            self.comptime_specs[spec_key] = spec_decl
            self.work_bodies.append((tfpath, ttoks, tbody_idx, spec_decl, self.active_isa, self.active_w, treq_toks, ct_env or None, ct_types or None))
        rt_args = [cast(a, p.type) for a, p in zip(raw_rt_args, spec_decl.params)]
        callee = decay(Expr('var', spec_decl.type, op, value=spec_decl))
        return Expr('call', spec_decl.type.base, op, (callee, *rt_args), None)

    def parse_for(self, t):
        self.scopes.append({})
        # Range form: for k in lo..hi { ... }
        if self.token.kind == 'ident' and self.tokens[self.i + 1].text == 'in':
            vtok = self.ident()
            self.expect('in')
            lo = self.expr()
            self.expect('..')
            hi = self.expr()
            vty = T.arithmetic(lo.type, hi.type)
            d = self.bind(Decl(vtok.text, vty, vtok, init=Init(lo.token, expr=cast(lo, vty))))
            vref = Expr('var', vty, vtok, value=d)
            init = Stmt('decl', vtok, value=[d])
            cond = Expr('binary', T.INT, vtok, (vref, cast(hi, vty)), '<')
            step = Expr('assign', vty, vtok, (vref, Expr('binary', vty, vtok, (vref, Expr('int', vty, vtok, value=1)), '+')))
            body = self.loop_body()
            self.scopes.pop()
            return Stmt('for', t, (init, cond, step, body))
        paren = bool(self.take('('))
        if self.take('var'):
            init = self.parse_local_decl({}, mutable=True)
        elif self.token.text != ';':
            init = Stmt('expr', self.token, (self.expr(),))
            self.expect(';')
        else:
            init = None
            self.expect(';')
        cond = self.expr() if self.token.text != ';' else None
        self.expect(';')
        end_tok = ')' if paren else '{'
        step = self.expr() if self.token.text != end_tok else None
        if paren:
            self.expect(')')
        body = self.loop_body()
        self.scopes.pop()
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
        if name == 'first_zero' or name == 'first_clear':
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
        if name in ('store', 'storea', 'stream'):
            if len(args) != 1:
                m.error('pack.%s expects (dst)' % name)
            mode = 'stream' if name == 'stream' else ('aligned' if name == 'storea' else 'unaligned')
            return Expr('pack_store', T.VOID, m, (cast(args[0], T.pointer(T.VOID)), lhs), mode)
        if name in ('min_reduce', 'or_reduce', 'and_reduce'):
            return Expr('pack_reduce', vty, m, (lhs,), name)
        if name == 'eq':
            if len(args) != 1:
                m.error('pack.eq expects 1 argument')
            if vty == T.V512:
                m.error('pack.eq is not supported on 512-bit vectors (use ^ or mask comparisons)')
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
                    return Expr('int', mty.mask_repr, m, value=(1 << ty.size) - 1)
            if ty.kind == 'tparam' and m.text == 'BYTES':
                return Expr('int', T.ULONG, m, value=16)
            if ty.kind in ('pack', 'int') and m.text == 'BYTES':
                return Expr('int', T.ULONG, m, value=ty.size)
            m.error('unknown associated constant %s.%s' % (ttok.text, m.text))
        args = self.arg_list()
        if ty.kind == 'pack':
            if m.text in ('load', 'loada'):
                if len(args) != 1:
                    m.error('%s.%s expects 1 argument' % (ttok.text, m.text))
                align = ty.base.size if m.text == 'loada' else 1
                return Expr('pack_load', ty, m, (cast(args[0], T.pointer(T.VOID.qualify('const'))),), align)
            if m.text == 'splat':
                if len(args) != 1:
                    m.error('%s.splat expects 1 argument' % ttok.text)
                v = cast(args[0], ty.base) if args[0].type.plain == ty.base else builtin_expr(VEC_PFX[ty.base.bits][0] + '_set1_epi8', m, args)
                return Expr('pack_splat', ty, m, (v,))
            m.error('unknown pack function %s.%s' % (ttok.text, m.text))
        if m.text in ('load', 'loada'):
            if len(args) != 1:
                m.error('%s.%s expects 1 argument' % (ttok.text, m.text))
            align = ty.size if m.text == 'loada' else 1
            return Expr('memload', ty, m, (cast(args[0], T.pointer(T.VOID.qualify('const'))),), align)
        if m.text in ('load4', 'loada4', 'load2', 'loada2') and ty.kind == 'vector':
            if len(args) != 1:
                m.error('%s.%s expects 1 argument' % (ttok.text, m.text))
            cnt = 4 if '4' in m.text else 2
            align = ty.size if 'loada' in m.text else 1
            return Expr('pack_load', T.pack_type(ty, cnt), m, (cast(args[0], T.pointer(T.VOID.qualify('const'))),), align)
        if m.text in ('store', 'storea'):
            if len(args) != 2:
                m.error('%s.%s expects 2 arguments' % (ttok.text, m.text))
            p, v = args
            if v.type.plain == T.V128 and ty.kind == 'int' and ty.bits in (32, 64):
                return builtin_expr('_mm_storeu_si32' if ty.bits == 32 else '_mm_storel_epi64', m, [p, v])
            align = ty.size if m.text == 'storea' else 1
            return Expr('memstore', T.VOID, m, (cast(p, T.pointer(T.VOID)), cast(v, ty)), align)
        if ty.kind == 'vector':
            pfx, sfx = VEC_PFX[ty.bits]
            if m.text == 'mload':
                if len(args) != 2:
                    m.error('%s.mload expects (ptr, mask)' % ttok.text)
                return builtin_expr(pfx + '_maskz_loadu_epi8', m, [args[1], args[0]])
            if m.text == 'zero':
                return builtin_expr(pfx + '_setzero_' + sfx, m, args)
            if m.text == 'splat':
                if len(args) == 1 and args[0].type.plain == ty:
                    return args[0]
                return builtin_expr(pfx + '_set1_epi8', m, args)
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

    def parse_special_call(self, tok):
        name = tok.text
        args = self.arg_list()
        if name in ('store', 'storea'):
            if len(args) != 2:
                tok.error(name + ' expects (dst, val)')
            p, v = args
            ty = v.type.plain
            if ty.kind == 'pack':
                mode = 'aligned' if name == 'storea' else 'unaligned'
                return Expr('pack_store', T.VOID, tok, (cast(p, T.pointer(T.VOID)), v), mode)
            if ty.kind not in ('int', 'vector', 'ptr'):
                tok.error('%s value must be scalar or vector, got %s' % (name, ty))
            align = ty.size if name == 'storea' else 1
            return Expr('memstore', T.VOID, tok, (cast(p, T.pointer(T.VOID)), cast(v, ty)), align)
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
            a, b = args[0].type.decay(), args[1].type.decay()
            if a.kind == b.kind == 'int':
                ty = T.arithmetic(a, b)
            elif a.kind == b.kind == 'ptr' and T.compatible(a.base, b.base):
                ty = a
            else:
                tok.error('incompatible %s arms: %s and %s' % (name, a, b))
            return Expr('minmax', ty, tok, (cast(args[0], ty), cast(args[1], ty)), name)
        if name == 'select':
            if len(args) != 3:
                tok.error('select expects (cond, a, b)')
            c, yes, no = args
            if not c.type.decay().scalar:
                c.token.error('select condition must be scalar')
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
        if name == 'rdtsc':
            return Expr('mach', T.ULLONG, tok, (), 'rdtsc')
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
            if k < len(self.tokens) and self.tokens[k].text == 'const':
                k += 1
        return (k + 2 < len(self.tokens)
                and self.tokens[k].text in self.types
                and self.tokens[k + 1].text == ')'
                and self.tokens[k + 2].text == '(')

    def expr(self, prec=1):
        t = self.token
        self.i += 1
        if t.kind == 'number':
            val, ty = parse_number(t)
            lhs = Expr('int', ty, t, value=val)
        elif t.kind == 'char':
            data = literal(t)
            if len(data) != 1:
                t.error('expected one-byte char literal')
            lhs = Expr('int', T.INT, t, value=data[0])
        elif t.kind == 'string':
            self.i -= 1
            lhs = self.string()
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
                lhs = cast(args[0], ty, explicit=True)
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
        elif t.text in ('+', '-', '~', '!', '*', '&'):
            val = self.expr(15)
            if t.text == '&':
                if not val.lvalue and val.type.kind != 'function':
                    t.error('address needs an lvalue or function')
                lhs = Expr('address', T.pointer(val.type), t, (val,))
            elif t.text == '*':
                val = decay(val)
                if val.type.kind != 'ptr':
                    t.error('dereference needs a pointer')
                lhs = Expr('deref', val.type.base, t, (val,))
            elif t.text == '!':
                val = decay(val)
                if not val.type.scalar:
                    t.error('! needs a scalar')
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
                ty = T.promote(val.type)
                lhs = Expr('unary', ty, t, (cast(val, ty),), t.text)
        elif t.text in self.types and self.types[t.text].kind in ('int', 'vector', 'mask', 'pack', 'tparam') and self.token.text == '.':
            lhs = self.type_assoc(t)
        elif t.text in self.types and self.types[t.text].kind in ('int', 'mask') and self.token.text == '(':
            args = self.arg_list()
            if len(args) != 1:
                t.error('%s(...) cast expects 1 argument' % t.text)
            lhs = cast(args[0], self.types[t.text], explicit=True)
        elif t.text in self.types and self.types[t.text].kind == 'pack' and self.token.text == '(':
            pty = self.types[t.text]
            args = self.arg_list()
            if len(args) != pty.count:
                t.error('%s(...) expects %d arguments' % (t.text, pty.count))
            lhs = Expr('pack_make', pty, t, tuple(cast(a, pty.base) for a in args))
        elif t.text == 'isa' and self.token.text == '.':
            self.i += 1
            attr = self.ident()
            val, ty = self.isa_attr(attr)
            lhs = Expr('int', ty, attr, value=int(val))
        elif t.text in ('store', 'storea', 'stream', 'mstore',
                        'select', 'min', 'max', 'pin', 'ctz', 'tzcnt', 'clz', 'bzhi', 'blsmsk', 'blsr', 'blsi',
                        'aligned', 'disjoint', 'len',
                        'rep_movsb', 'rep_stosb', 'sfence', 'mfence', 'lfence', 'prefetcht0', 'rdtsc', 'xgetbv', 'cpuid') and self.token.text == '(':
            lhs = self.parse_special_call(t)
        elif t.text in CONSTANTS:
            ty, val = CONSTANTS[t.text]
            lhs = Expr('int', ty, t, value=val)
        elif t.kind == 'ident':
            ct = self.lookup_comptime(t.text)
            if ct is not None:
                val, ty = ct
                lhs = Expr('int', ty, t, value=int(val))
            else:
                d = self.lookup(t.text)
                if d is None:
                    t.error('undeclared identifier ' + t.text)
                if d.attrs.get('comptime_template') and self.token.text != '(':
                    t.error('comptime function %s must be called directly' % t.text)
                if 'enum' in d.storage or 'const_val' in d.storage:
                    lhs = Expr('int', d.type, t, value=d.init)
                else:
                    lhs = Expr('var', d.type, t, value=d)
        else:
            t.error('expected expression, got %r' % t.text)

        while True:
            op = self.token
            same_line = (op.line == self.prev().line)
            if op.text == '[' and same_line:
                self.i += 1
                idx = self.expr()
                self.expect(']')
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
            elif op.text == '(' and same_line:
                if lhs.kind == 'var' and lhs.value.attrs.get('comptime_template'):
                    lhs = self._call_comptime_fn(lhs.value, op)
                    continue
                args = self.arg_list()
                callee = decay(lhs)
                if callee.type.kind != 'ptr' or callee.type.base.kind != 'function':
                    op.error('call needs a function')
                params = callee.type.base.params
                if len(args) != len(params):
                    op.error('expected %d arguments, got %d' % (len(params), len(args)))
                args = [cast(a, p) for a, p in zip(args, params)]
                lhs = Expr('call', callee.type.base.base, op, (callee, *args), None)
            elif op.text == '.':
                self.i += 1
                if lhs.type.plain.kind == 'tuple' and self.token.kind == 'number':
                    ntok = self.token
                    self.i += 1
                    idx, _ = parse_number(ntok)
                    if not 0 <= idx < len(lhs.type.plain.params):
                        ntok.error('tuple index %d out of range' % idx)
                    lhs = Expr('tuple_get', lhs.type.plain.params[idx], op, (lhs,), idx)
                    continue
                name = self.ident()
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
                if op.text in ('+', '-', '*', '&') and not same_line:
                    break
                self.i += 1
                rhs = self.expr(_PREC[op.text] + (0 if op.text in _ASSIGN else 1))
                lhs = self.binary(op, lhs, rhs)
            else:
                break
        return lhs

    def modifiable(self, e):
        if not e.lvalue or 'const' in e.type.qualifiers or e.type.kind == 'array':
            e.token.error('expected a modifiable lvalue')

    def binary(self, op, lhs, rhs):
        if op.text == '=' and lhs.kind == 'tuple':
            if rhs.type.plain.kind != 'tuple' or len(lhs.args) != len(rhs.type.plain.params):
                op.error('incompatible tuple assignment')
            for item, rty in zip(lhs.args, rhs.type.plain.params):
                self.modifiable(item)
            return Expr('tuple_assign', lhs.type.plain, op, (lhs, rhs))
        if op.text in _ASSIGN:
            self.modifiable(lhs)
            if op.text != '=':
                rhs = self.binary(replace(op, text=op.text[:-1]), lhs, rhs)
                return Expr('compound_assign', lhs.type.plain, op, (lhs, cast(rhs, lhs.type.plain)))
            return Expr('assign', lhs.type.plain, op, (lhs, cast(rhs, lhs.type.plain)))
        lhs, rhs = decay(lhs), decay(rhs)
        a, b = lhs.type.plain, rhs.type.plain
        if a.kind == 'vector' and op.text in ('==', '!=') and (b == a or (rhs.kind == 'int' and const(rhs) == 0)):
            return self.make_vec_cmp(lhs, rhs, op.text == '!=', op)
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
        if op.text in ('&&', '||'):
            if not a.scalar or not b.scalar:
                op.error('logical operands must be scalar')
            return Expr('binary', T.BOOL, op, (lhs, rhs), op.text)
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
        return Expr('binary', res, op, (lhs, rhs), op.text)


def parse_file(path, defines=None, includes=None, isa='sse2', unit=None):
    return SKParser(path, defines, includes, isa=isa, unit=unit).parse_file()
