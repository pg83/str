"""Itanium-inspired bijective name mangler/demangler for .sk internal symbols.

Every symbol without an active @export_c(...) attribute is mangled under the
`_SK` prefix (analogous to C++ Itanium ABI `_Z`), guaranteeing globally unique
valid ELF/C/gas identifiers `[A-Za-z0-9_]+` with lossless demangling:

  Data / global object:
    _SKN <len><module> <len><name> E

  Function:
    _SKN <len><module> <len><name> [I <spec>+ E] E <param-types>

  where <spec> encodes compile-time instantiations / codegen clones:
    K                polymorphic @kernel root
    A <len><isa>     ISA tier (sse2, sse42, avx2, evex, evex512)
    B <len><bundle>  devirtualized bundle clone (base, avx2_jcc, evex512, ...)
    J                JCC-erratum 32-byte branch-padded clone
    V <len><var>     tuner compiler-profile variant

  and <param-types> uses Itanium C++ ABI type codes ('v' for zero params).
"""
from dataclasses import dataclass
import re
import sys

PREFIX = '_SK'

_INT_CODES = {
    (8, True): 'a',
    (8, False): 'h',
    (16, True): 's',
    (16, False): 't',
    (32, True): 'i',
    (32, False): 'j',
    (64, True): 'l',
    (64, False): 'm',
}
_CODE_TO_TYPE = {
    'v': 'void',
    'b': 'bool',
    'a': 'i8',
    'h': 'u8',
    's': 'i16',
    't': 'u16',
    'i': 'i32',
    'j': 'u32',
    'l': 'i64',
    'm': 'usize',
}


def _ident(name):
    return '%d%s' % (len(name), name)


def mangle_type(ty):
    if 'const' in ty.qualifiers:
        return 'K' + mangle_type(ty.plain)
    if ty.kind == 'void':
        return 'v'
    if ty.is_bool:
        return 'b'
    if ty.kind == 'int':
        code = _INT_CODES.get((ty.bits, ty.signed))
        if code is None:
            raise ValueError('cannot mangle integer type %s' % ty)
        return code
    if ty.kind == 'ptr':
        return 'P' + mangle_type(ty.base)
    if ty.kind == 'array':
        cnt = '' if ty.count is None else str(ty.count)
        return 'A%s_%s' % (cnt, mangle_type(ty.base))
    if ty.kind == 'function':
        params = ''.join(mangle_type(p) for p in ty.params) if ty.params else 'v'
        return 'F%s%sE' % (mangle_type(ty.base), params)
    if ty.kind == 'struct':
        return _ident(ty.base.name)
    if ty.kind == 'vector':
        vname = 'v%d' % (ty.bits // 8)
        return 'u' + _ident(vname)
    if ty.kind == 'mask':
        mname = ('km' if ty.base else 'vm') + str(ty.bits)
        return 'u' + _ident(mname)
    if ty.kind == 'pack':
        pname = 'p%dv%d' % (ty.count, ty.base.bits // 8)
        return 'u' + _ident(pname)
    if ty.kind == 'tuple':
        return 'T%sE' % ''.join(mangle_type(p) for p in ty.params)
    raise ValueError('cannot mangle type %s' % ty)


def _format_specs(kernel=False, isa=None, bundle=None, jcc=False, variant=None):
    specs = []
    if kernel:
        specs.append('K')
    if isa:
        specs.append('A' + _ident(isa))
    if bundle:
        specs.append('B' + _ident(bundle))
    if jcc:
        specs.append('J')
    if variant:
        specs.append('V' + _ident(variant))
    return ('I' + ''.join(specs) + 'E') if specs else ''


def mangle_data(module, name):
    return '%sN%s%sE' % (PREFIX, _ident(module), _ident(name))


def mangle_fn(module, name, param_types, *, kernel=False, isa=None, bundle=None, jcc=False, variant=None):
    specs = _format_specs(kernel=kernel, isa=isa, bundle=bundle, jcc=jcc, variant=variant)
    sig = ''.join(mangle_type(p) for p in param_types) if param_types else 'v'
    return '%sN%s%s%sE%s' % (PREFIX, _ident(module), _ident(name), specs, sig)


def is_mangled(sym):
    return sym.startswith(PREFIX)


def logical_isa_name(name, isa):
    """Logical <name>_<isa>[_flags] identifier used in fleet/rules/proof."""
    if not isa:
        return name
    if name.endswith('_' + isa) or ('_' + isa + '_') in name:
        return name
    if name.endswith('_flags'):
        return name[:-6] + '_' + isa + '_flags'
    return name + '_' + isa


@dataclass(frozen=True)
class Mangled:
    module: str
    name: str
    is_fn: bool
    kernel: bool = False
    isa: str | None = None
    bundle: str | None = None
    jcc: bool = False
    variant: str | None = None
    params: tuple = ()
    raw_params: str = ''

    def pretty(self):
        tags = []
        if self.kernel:
            tags.append('kernel')
        if self.isa:
            tags.append(self.isa)
        if self.bundle:
            tags.append(self.bundle)
        if self.jcc:
            tags.append('jcc')
        if self.variant:
            tags.append('variant=' + self.variant)
        tstr = '<%s>' % ', '.join(tags) if tags else ''
        head = '%s::%s%s' % (self.module, self.name, tstr)
        if not self.is_fn:
            return head
        return '%s(%s)' % (head, ', '.join(self.params))

    def logical(self):
        """Canonical logical symbol name for rules/fleet/bench/proof tooling."""
        if not self.is_fn:
            return self.name
        base = logical_isa_name(self.name, self.isa) if self.kernel else self.name
        if self.bundle:
            out = '%s.%s%s' % (self.bundle, base, '_jcc' if self.jcc else '')
        elif self.jcc:
            out = 'jcc.' + base
        else:
            out = base
        if self.variant:
            out = '%s__v__%s' % (out, self.variant)
        return out

    def format(self):
        if not self.is_fn:
            return mangle_data(self.module, self.name)
        specs = _format_specs(kernel=self.kernel, isa=self.isa, bundle=self.bundle, jcc=self.jcc, variant=self.variant)
        return '%sN%s%s%sE%s' % (PREFIX, _ident(self.module), _ident(self.name), specs, self.raw_params)


class _Reader:
    def __init__(self, s):
        self.s = s
        self.i = 0

    def eof(self):
        return self.i >= len(self.s)

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else ''

    def take(self, ch):
        if self.peek() == ch:
            self.i += 1
            return True
        return False

    def ident(self):
        j = self.i
        while j < len(self.s) and self.s[j].isdigit():
            j += 1
        if j == self.i:
            raise ValueError('expected length')
        n = int(self.s[self.i:j])
        if j + n > len(self.s):
            raise ValueError('truncated identifier')
        out = self.s[j:j + n]
        self.i = j + n
        return out

    def parse_type(self):
        ch = self.peek()
        if not ch:
            raise ValueError('unexpected end of type')
        if ch in _CODE_TO_TYPE:
            self.i += 1
            return _CODE_TO_TYPE[ch]
        if ch == 'P':
            self.i += 1
            return '*' + self.parse_type()
        if ch == 'K':
            self.i += 1
            return 'const ' + self.parse_type()
        if ch == 'A':
            self.i += 1
            j = self.i
            while j < len(self.s) and self.s[j].isdigit():
                j += 1
            cnt = self.s[self.i:j]
            self.i = j
            if not self.take('_'):
                raise ValueError('expected _ in array type')
            return '[%s]%s' % (cnt, self.parse_type())
        if ch == 'F':
            self.i += 1
            ret = self.parse_type()
            ps = []
            while not self.take('E'):
                if self.eof():
                    raise ValueError('unterminated function type')
                ps.append(self.parse_type())
            if ps == ['void']:
                ps = []
            return 'fn(%s) -> %s' % (', '.join(ps), ret)
        if ch == 'T':
            self.i += 1
            items = []
            while not self.take('E'):
                if self.eof():
                    raise ValueError('unterminated tuple type')
                items.append(self.parse_type())
            return '(%s)' % ', '.join(items)
        if ch == 'u':
            self.i += 1
            return self.ident()
        if ch.isdigit():
            return self.ident()
        raise ValueError('unknown type code %r' % ch)


def demangle(sym):
    """Parse a `_SK...` mangled symbol into Mangled, or return None if invalid / unmangled."""
    if not sym.startswith(PREFIX + 'N'):
        return None
    r = _Reader(sym)
    r.i = len(PREFIX) + 1
    try:
        module = r.ident()
        name = r.ident()
        kernel, isa, bundle, jcc, variant = False, None, None, False, None
        if r.take('I'):
            while not r.take('E'):
                if r.eof():
                    return None
                tag = r.peek()
                r.i += 1
                if tag == 'K':
                    kernel = True
                elif tag == 'A':
                    isa = r.ident()
                elif tag == 'B':
                    bundle = r.ident()
                elif tag == 'J':
                    jcc = True
                elif tag == 'V':
                    variant = r.ident()
                else:
                    return None
        if not r.take('E'):
            return None
        if r.eof():
            return Mangled(module, name, is_fn=False)
        raw_params = sym[r.i:]
        params = []
        while not r.eof():
            params.append(r.parse_type())
        if params == ['void']:
            params = []
        return Mangled(module, name, is_fn=True, kernel=kernel, isa=isa, bundle=bundle,
                       jcc=jcc, variant=variant, params=tuple(params), raw_params=raw_params)
    except ValueError:
        return None


_UNSET = object()


def with_variant(sym, *, kernel=_UNSET, isa=_UNSET, bundle=_UNSET, jcc=_UNSET, variant=_UNSET):
    """Return a copy of a mangled `_SK` function symbol with updated specialization tags."""
    m = demangle(sym)
    if m is None or not m.is_fn:
        raise ValueError('not a mangled function symbol: %r' % sym)
    return Mangled(
        m.module,
        m.name,
        is_fn=True,
        kernel=m.kernel if kernel is _UNSET else bool(kernel),
        isa=m.isa if isa is _UNSET else isa,
        bundle=m.bundle if bundle is _UNSET else bundle,
        jcc=m.jcc if jcc is _UNSET else bool(jcc),
        variant=m.variant if variant is _UNSET else variant,
        params=m.params,
        raw_params=m.raw_params,
    ).format()


def logical_name(sym):
    m = demangle(sym)
    return m.logical() if m is not None else sym


def base_name(sym):
    m = demangle(sym)
    return m.name if m is not None else sym


def is_jcc(sym):
    m = demangle(sym)
    if m is not None:
        return m.jcc
    return sym.endswith('_jcc') or sym.startswith('jcc.')


def is_bundle_clone(sym):
    m = demangle(sym)
    if m is not None:
        return m.bundle is not None
    return '.' in sym


def pretty(sym):
    m = demangle(sym)
    return m.pretty() if m is not None else sym


_SYM_RE = re.compile(r'\b_SK[A-Za-z0-9_]+\b')


def demangle_text(text):
    return _SYM_RE.sub(lambda m: pretty(m.group(0)), text)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            print(pretty(arg))
    else:
        for line in sys.stdin:
            sys.stdout.write(demangle_text(line))
