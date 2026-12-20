from dataclasses import dataclass, field

from . import ctype as T
from .source import Token


@dataclass(eq=False)
class Decl:
    name: str
    type: T.Type
    token: Token
    storage: frozenset = frozenset()
    attrs: dict = field(default_factory=dict)
    params: list = field(default_factory=list)
    init: object = None
    body: object = None
    builtin: object = None
    cap: object = None


@dataclass
class Expr:
    kind: str
    type: T.Type
    token: Token
    args: tuple = ()
    value: object = None
    untyped: bool = False

    @property
    def lvalue(self):
        return self.kind in ('var', 'deref', 'member', 'index') and self.type.kind != 'function'


@dataclass
class Stmt:
    kind: str
    token: Token
    args: tuple = ()
    value: object = None


@dataclass
class Init:
    token: Token
    expr: Expr | None = None
    entries: list | None = None
    type: T.Type | None = None


@dataclass
class Unit:
    path: str
    declarations: list
    records: dict
    dependencies: set = field(default_factory=set)
    definitions: list = field(default_factory=list)

    @property
    def functions(self):
        return [d for d in self.definitions if d.body is not None]


def const(expr):
    if expr.kind == 'int':
        return expr.value
    if expr.kind == 'cast':
        v = const(expr.args[0])
        return T.convert_integer(v, expr.type) if v is not None and expr.type.kind in ('int', 'ptr') else None
    if expr.kind == 'unary':
        v = const(expr.args[0])
        if v is None:
            return None
        r = {'+': lambda: v, '-': lambda: -v, '~': lambda: ~v, '!': lambda: int(not v)}[expr.value]()
        return T.convert_integer(r, expr.type)
    if expr.kind in ('conditional', 'select'):
        c = const(expr.args[0])
        return const(expr.args[1] if c else expr.args[2]) if c is not None else None
    if expr.kind == 'binary':
        a = const(expr.args[0])
        if a is None:
            return None
        if expr.value == '&&' and not a:
            return 0
        if expr.value == '||' and a:
            return 1
        b = const(expr.args[1])
        if b is None:
            return None
        op = expr.value
        if op in ('/', '%') and b == 0:
            expr.token.error('division by zero in a constant expression')
        if op in ('<<', '>>') and not 0 <= b < expr.args[0].type.bits:
            expr.token.error('shift count outside the type width')
        div = lambda: (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
        r = {'+': lambda: a + b, '-': lambda: a - b, '*': lambda: a * b, '/': div, '%': lambda: a - div() * b,
             '&': lambda: a & b, '|': lambda: a | b, '^': lambda: a ^ b, '<<': lambda: a << b, '>>': lambda: a >> b,
             '==': lambda: int(a == b), '!=': lambda: int(a != b), '<': lambda: int(a < b), '>': lambda: int(a > b),
             '<=': lambda: int(a <= b), '>=': lambda: int(a >= b), '&&': lambda: int(bool(a) and bool(b)),
             '||': lambda: int(bool(a) or bool(b)), ',': lambda: b}[op]()
        return T.convert_integer(r, expr.type)
    return None


def cast(expr, type_, explicit=False):
    if expr.type == type_:
        return decay(expr)
    source = expr.type.decay()
    if source == type_:
        return decay(expr)
    if (
        not explicit
        and source.kind == 'int'
        and type_.kind == 'int'
        and not type_.is_bool
        and not source.is_bool
        and source.bits > type_.bits
    ):
        val = const(expr)
        if val is None or T.convert_integer(val, type_) != val:
            expr.token.error('implicit narrowing conversion from %s to %s (use explicit %s(...))' % (source, type_, type_))
    ok = source.kind == type_.kind == 'int' or T.compatible(source, type_)
    if source.kind == 'mask' and type_.kind == 'int' or source.kind == 'int' and type_.kind == 'mask':
        ok = True
    if type_.is_bool:
        ok |= source.scalar
    if type_.kind == 'ptr':
        ok |= source.kind == 'ptr' and (explicit or source.base.kind == 'void' or type_.base.kind == 'void' or T.compatible(source.base, type_.base))
        ok |= source.kind == 'int' and (explicit or const(expr) == 0)
    if explicit:
        ok |= type_.kind == 'void' or source.scalar and type_.scalar
    if not ok:
        expr.token.error('cannot convert %s to %s' % (source, type_))
    return Expr('cast', type_, expr.token, (decay(expr),))


def decay(expr):
    type_ = expr.type.decay()
    return Expr('decay', type_, expr.token, (expr,)) if expr.type.kind in ('array', 'function') else expr
