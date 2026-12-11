"""Kernel DSL (.sk) frontend producing the shared Unit/Decl/Stmt/Expr AST."""
import re
from dataclasses import replace
from pathlib import Path

from . import ctype as T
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
    'void': T.VOID, 'bool': T.INT,
    'i8': T.CHAR, 'u8': T.UCHAR, 'i16': T.SHORT, 'u16': T.USHORT,
    'i32': T.INT, 'u32': T.UINT, 'i64': T.LONG, 'u64': T.ULONG,
    'isize': T.LONG, 'usize': T.ULONG,
    'v16': T.V128, 'v32': T.V256, 'v64': T.V512,
    'm8': T.UCHAR, 'm16': T.USHORT, 'm32': T.UINT, 'm64': T.ULLONG,
}

CONSTANTS = {
    'SIZE_MAX': (T.ULONG, 0xffffffffffffffff),
    'PTRDIFF_MAX': (T.ULONG, 0x7fffffffffffffff),
    'true': (T.INT, 1),
    'false': (T.INT, 0),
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


def lex_sk(text, path='<string>'):
    tokens = []
    line, col, pos = 1, 1, 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            Token('', text[pos], str(path), line, col).error('unrecognized character %r' % text[pos])
        kind, value = m.lastgroup, m.group()
        if kind not in ('space', 'newline', 'comment'):
            tokens.append(Token(kind, value, str(path), line, col))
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
    def __init__(self, path, defines=None):
        self.path = Path(path).resolve()
        self.defines = set(k for k, v in (defines or {}).items() if str(v) not in ('0', ''))
        self.dependencies = {self.path}
        self.imported = {self.path}
        self.records = {}
        self.types = dict(PRIMITIVES)
        self.declarations = []
        self.definitions = []
        self.scopes = [{}]
        self.func = None
        self.loops = 0
        self.labels = set()
        self.gotos = []
        self.tokens = []
        self.i = 0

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

    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        return None

    def bind(self, d, replace_ok=False):
        scope = self.scopes[-1]
        old = scope.get(d.name)
        if old is not None:
            if len(self.scopes) != 1 or not T.compatible(old.type, d.type) or (old.body is not None and d.body is not None and not replace_ok):
                d.token.error('conflicting declaration of ' + d.name)
            if d.type.kind == 'array' and d.type.count is not None:
                old.type = d.type
            if 'static' not in d.storage and 'static' in old.storage:
                old.storage = old.storage - {'static'}
            if 'extern' not in d.storage and 'extern' in old.storage:
                old.storage = old.storage - {'extern'}
            if d.init is not None:
                if old.init is not None:
                    d.token.error('redefinition of ' + d.name)
                old.init = d.init
            old.attrs.update(d.attrs)
            return old
        scope[d.name] = d
        return d

    def parse_file(self):
        self.load_tokens(self.path)
        self.parse_items()
        return Unit(str(self.path), self.declarations, self.records, self.dependencies, self.definitions)

    def load_tokens(self, path):
        toks = lex_sk(path.read_text(), str(path))
        self.tokens = [*toks, Token('eof', '', str(path))]
        self.i = 0

    def import_module(self, name_tok, base_dir):
        target = (base_dir / (name_tok.text + '.sk')).resolve()
        if not target.exists():
            name_tok.error('cannot find module %s.sk' % name_tok.text)
        self.dependencies.add(target)
        if target in self.imported:
            return
        self.imported.add(target)
        saved = (self.tokens, self.i)
        self.load_tokens(target)
        self.parse_items(base_dir=target.parent)
        self.tokens, self.i = saved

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
            elif name.text == 'internal':
                attrs['internal'] = True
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
            elif name.text == 'when':
                self.expect('(')
                neg = bool(self.take('!'))
                flag = self.ident().text
                self.expect(')')
                attrs['when'] = (flag, neg)
            elif name.text == 'kernel':
                self.expect('(')
                fam = self.ident().text
                self.expect(',')
                lo = const(self.expr())
                self.expect('..')
                hi = const(self.expr())
                self.expect(')')
                attrs['kernel'] = (fam, lo, hi)
            else:
                name.error('unknown attribute @' + name.text)
        return attrs

    def eval_when(self, when):
        if when is None:
            return True
        flag, neg = when
        have = flag in self.defines
        return (not have) if neg else have

    def skip_balanced(self, open_tok, close_tok):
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
        while self.token.kind != 'eof':
            if self.token.text == '{':
                self.skip_balanced('{', '}')
                return
            if self.take(';'):
                return
            if self.token.text in ('fn', 'pub', 'extern', 'var', 'const', 'struct', 'enum', 'type', 'import', 'when', '@') and self.token.line != self.prev().line:
                return
            self.i += 1

    def parse_type(self):
        if self.take('*'):
            is_const = bool(self.take('const'))
            inner = self.parse_type()
            return T.pointer(inner.qualify('const') if is_const else inner)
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
        if t.text in self.types:
            return self.types[t.text]
        if t.text in self.records:
            return T.Type('struct', base=self.records[t.text])
        t.error('unknown type ' + t.text)

    def parse_items(self, base_dir=None):
        base_dir = base_dir or self.path.parent
        while self.token.kind != 'eof' and self.token.text != '}':
            if self.take(';'):
                continue
            if self.take('import'):
                self.import_module(self.ident(), base_dir)
                self.take(';')
                continue
            if self.take('when'):
                neg = bool(self.take('!'))
                flag = self.ident().text
                active = (flag not in self.defines) if neg else (flag in self.defines)
                if not active:
                    self.skip_balanced('{', '}')
                else:
                    self.expect('{')
                    self.parse_items(base_dir)
                    self.expect('}')
                continue
            attrs = self.parse_attrs()
            when = attrs.pop('when', None)
            if not self.eval_when(when):
                self.skip_item()
                continue
            is_pub = bool(self.take('pub'))
            is_ext = bool(self.take('extern'))
            is_internal = attrs.pop('internal', False)
            if is_internal and 'STR_TEST' in self.defines:
                is_pub = True
            storage = set()
            if not is_pub and not is_ext:
                storage.add('static')
            if is_ext:
                storage.add('extern')
            if attrs.get('always_inline'):
                storage.add('inline')
            if self.take('struct'):
                self.parse_struct()
            elif self.take('enum'):
                self.parse_enum()
            elif self.take('type'):
                name = self.ident()
                self.expect('=')
                self.types[name.text] = self.parse_type()
                self.take(';')
            elif self.take('fn'):
                self.parse_fn(frozenset(storage), attrs)
            elif self.take('const'):
                self.parse_global(frozenset(storage), attrs, readonly=True)
            elif self.take('var'):
                self.parse_global(frozenset(storage), attrs, readonly=False)
            else:
                self.token.error('unexpected token %r at top level' % self.token.text)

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

    def parse_fn(self, storage, attrs):
        name = self.ident()
        self.expect('(')
        params = []
        if not self.take(')'):
            while True:
                ptok = self.token
                if self.token.kind == 'ident' and self.tokens[self.i + 1].text == ':':
                    pname = self.ident().text
                    self.expect(':')
                else:
                    pname = ''
                pty = self.parse_type().decay()
                params.append(Decl(pname, pty, ptok))
                if self.take(')'):
                    break
                self.expect(',')
        ret = self.parse_type() if self.take('->') else T.VOID
        fn_ty = T.function(ret, [p.type for p in params])
        if self.token.text != '{':
            d = self.bind(Decl(name.text, fn_ty, name, storage | {'extern'}, attrs, params))
            if d not in self.declarations:
                self.declarations.append(d)
            self.take(';')
            return
        d = self.bind(Decl(name.text, fn_ty, name, storage, attrs, params))
        if d not in self.declarations:
            self.declarations.append(d)
        d.params = params
        self.func, self.labels, self.gotos = d, set(), []
        self.scopes.append({})
        for p in params:
            if not p.name:
                p.token.error('function definition needs named parameters')
            self.bind(p)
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

    def parse_global(self, storage, attrs, readonly):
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
                    self.bind(Decl(name.text, cty, name, frozenset({'const_val'}), init=val))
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
        d = self.bind(Decl(name.text, ty, name, storage, attrs, init=init))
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
        if attrs.get('nounroll'):
            inner = self.stmt()
            return [Stmt('pragma', t, value='unroll'), inner]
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
            else:
                val = self.expr()
            if val is not None:
                val = cast(val, result)
            elif result.kind != 'void':
                t.error('return needs a value')
            self.take(';')
            return Stmt('return', t, (val,))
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
        self.take(';')
        return Stmt('expr', t, (e,))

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

    def vec_ctor(self, vtok):
        vty = PRIMITIVES[vtok.text]
        pfx, sfx = VEC_PFX[vty.bits]
        self.expect('.')
        m = self.ident()
        args = self.arg_list()
        if m.text == 'zero':
            return builtin_expr(pfx + '_setzero_' + sfx, m, args)
        if m.text == 'splat':
            return builtin_expr(pfx + '_set1_epi8', m, args)
        if m.text == 'bytes':
            return builtin_expr(pfx + '_setr_epi8', m, args)
        if m.text == 'from_u64' and vty is T.V128:
            if len(args) != 2:
                m.error('v16.from_u64 expects (lo, hi)')
            return builtin_expr('_mm_set_epi64x', m, [args[1], args[0]])
        if m.text == 'from_u32' and vty is T.V128:
            return builtin_expr('_mm_cvtsi32_si128', m, args)
        m.error('unknown vector constructor %s.%s' % (vtok.text, m.text))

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
        if name == 'ternlog':
            return builtin_expr(pfx + '_ternarylogic_epi32', m, [lhs, args[0], args[1], args[2]])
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

    def parse_memop(self, tok):
        self.expect('<')
        ty = self.parse_type()
        self.expect('>')
        args = self.arg_list()
        op = tok.text
        if op in ('load', 'loada'):
            if len(args) != 1:
                tok.error(op + ' expects 1 argument')
            align = ty.size if op == 'loada' else 1
            return Expr('memload', ty, tok, (cast(args[0], T.pointer(T.VOID.qualify('const'))),), align)
        if op in ('store', 'storea'):
            if len(args) != 2:
                tok.error(op + ' expects 2 arguments')
            p, v = args
            if v.type is T.V128 and ty.kind == 'int' and ty.bits in (32, 64):
                return builtin_expr('_mm_storeu_si32' if ty.bits == 32 else '_mm_storel_epi64', tok, [p, v])
            align = ty.size if op == 'storea' else 1
            return Expr('memstore', T.VOID, tok, (cast(p, T.pointer(T.VOID)), cast(v, ty)), align)
        if op == 'stream':
            if ty is T.V256:
                return builtin_expr('_mm256_stream_si256', tok, args)
            if ty is T.V128:
                return builtin_expr('_mm_stream_si128', tok, args)
            tok.error('stream supports v16 and v32')
        if op == 'mload':
            pfx, _ = VEC_PFX[ty.bits]
            return builtin_expr(pfx + '_maskz_loadu_epi8', tok, args)
        if op == 'mstore':
            pfx, _ = VEC_PFX[ty.bits]
            return builtin_expr(pfx + '_mask_storeu_epi8', tok, args)
        tok.error('unknown memop ' + op)

    def parse_special_call(self, tok):
        name = tok.text
        args = self.arg_list()
        if name == 'select':
            if len(args) != 3:
                tok.error('select expects (cond, a, b)')
            c, yes, no = args
            if not c.type.decay().scalar:
                c.token.error('select condition must be scalar')
            a, b = yes.type.decay(), no.type.decay()
            if a.kind == b.kind == 'int':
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
        if name == 'rdtsc':
            return Expr('mach', T.ULLONG, tok, (), 'rdtsc')
        if name == 'xgetbv':
            return Expr('mach', T.UINT, tok, (cast(args[0], T.UINT),), 'xgetbv')
        if name == 'cpuid':
            return Expr('mach', T.VOID, tok, (cast(args[0], T.UINT), cast(args[1], T.UINT), cast(args[2], T.pointer(T.UINT))), 'cpuid')
        tok.error('unknown intrinsic ' + name)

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
            lhs = self.expr()
            self.expect(')')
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
                lhs = Expr('unary', T.INT, t, (val,), '!')
            else:
                if val.type.kind != 'int':
                    t.error('unary arithmetic needs an integer')
                ty = T.promote(val.type)
                lhs = Expr('unary', ty, t, (cast(val, ty),), t.text)
        elif t.text in ('v16', 'v32', 'v64') and self.token.text == '.':
            lhs = self.vec_ctor(t)
        elif t.text in ('load', 'loada', 'store', 'storea', 'stream', 'mload', 'mstore') and self.token.text == '<':
            lhs = self.parse_memop(t)
        elif t.text in ('select', 'pin', 'ctz', 'tzcnt', 'clz', 'bzhi', 'len',
                        'rep_movsb', 'rep_stosb', 'sfence', 'mfence', 'lfence', 'rdtsc', 'xgetbv', 'cpuid') and self.token.text == '(':
            lhs = self.parse_special_call(t)
        elif t.text in CONSTANTS:
            ty, val = CONSTANTS[t.text]
            lhs = Expr('int', ty, t, value=val)
        elif t.kind == 'ident':
            d = self.lookup(t.text)
            if d is None:
                t.error('undeclared identifier ' + t.text)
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
                base = decay(lhs)
                if base.type.kind != 'ptr' or idx.type.kind != 'int':
                    op.error('index needs a pointer and integer')
                lhs = Expr('index', base.type.base, op, (base, cast(idx, T.promote(idx.type))))
            elif op.text == '(' and same_line:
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
                name = self.ident()
                if lhs.type.kind == 'vector':
                    lhs = self.vec_method(lhs, name)
                    continue
                if lhs.type.kind == 'ptr' and lhs.type.base.kind == 'struct':
                    lhs = Expr('deref', lhs.type.base, op, (lhs,))
                if lhs.type.kind != 'struct':
                    op.error('member access needs a struct or vector, got %s' % lhs.type)
                try:
                    member = lhs.type.base.member(name.text)
                except ValueError as e:
                    name.error(str(e))
                lhs = Expr('member', member[1].qualify(*lhs.type.qualifiers), op, (lhs,), member)
            elif op.text == 'as' and 14 >= prec:
                self.i += 1
                ty = self.parse_type()
                lhs = cast(lhs, ty, explicit=True)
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
        if op.text in _ASSIGN:
            self.modifiable(lhs)
            if op.text != '=':
                rhs = self.binary(replace(op, text=op.text[:-1]), lhs, rhs)
                return Expr('compound_assign', lhs.type.plain, op, (lhs, cast(rhs, lhs.type.plain)))
            return Expr('assign', lhs.type.plain, op, (lhs, cast(rhs, lhs.type.plain)))
        lhs, rhs = decay(lhs), decay(rhs)
        a, b = lhs.type.plain, rhs.type.plain
        if a.kind == 'vector' and b.kind == 'vector' and a == b:
            pfx, sfx = VEC_PFX[a.bits]
            vops = {'&': 'and_' + sfx, '|': 'or_' + sfx, '^': 'xor_' + sfx, '+': 'add_epi8', '-': 'sub_epi8'}
            if op.text not in vops:
                op.error('unsupported vector operator ' + op.text)
            return builtin_expr(pfx + '_' + vops[op.text], op, [lhs, rhs])
        if op.text in ('&&', '||'):
            if not a.scalar or not b.scalar:
                op.error('logical operands must be scalar')
            return Expr('binary', T.INT, op, (lhs, rhs), op.text)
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
            return Expr('binary', T.INT, op, (lhs, rhs), op.text)
        try:
            ty = T.arithmetic(a, b)
        except ValueError as e:
            op.error(str(e))
        if op.text in ('<<', '>>'):
            res = T.promote(a)
            lhs, rhs = cast(lhs, res), cast(rhs, T.promote(b))
        else:
            lhs, rhs = cast(lhs, ty), cast(rhs, ty)
            res = T.INT if op.text in ('==', '!=', '<', '>', '<=', '>=') else ty
        return Expr('binary', res, op, (lhs, rhs), op.text)


def parse_file(path, defines=None):
    return SKParser(path, defines).parse_file()
