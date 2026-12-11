from dataclasses import dataclass


class Error(Exception):
    def __init__(self, token, message):
        self.token, self.message = token, message
        super().__init__('%s:%d:%d: %s' % (token.path, token.line, token.column, message))


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    path: str = '<builtin>'
    line: int = 1
    column: int = 1

    def error(self, message):
        raise Error(self, message)


def literal(token):
    text, out, i = token.text[1:-1], bytearray(), 0
    escapes = {'a': 7, 'b': 8, 'f': 12, 'n': 10, 'r': 13, 't': 9, 'v': 11, '\\': 92, "'": 39, '"': 34, '?': 63}
    while i < len(text):
        ch = text[i]
        i += 1
        if ch != '\\':
            out.extend(ch.encode('utf-8'))
            continue
        if i == len(text):
            token.error('unfinished escape')
        ch = text[i]
        i += 1
        if ch in escapes:
            out.append(escapes[ch])
        elif ch in '01234567':
            end = i
            while end < min(i + 2, len(text)) and text[end] in '01234567':
                end += 1
            value = int(ch + text[i:end], 8)
            if value > 255:
                token.error('escape does not fit in one byte')
            out.append(value)
            i = end
        elif ch == 'x':
            end = i
            while end < len(text) and text[end] in '0123456789abcdefABCDEF':
                end += 1
            if end == i:
                token.error('hex escape needs a digit')
            value = int(text[i:end], 16)
            if value > 255:
                token.error('escape does not fit in one byte')
            out.append(value)
            i = end
        else:
            token.error('unsupported escape \\' + ch)
    return bytes(out)
