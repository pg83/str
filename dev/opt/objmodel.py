from dataclasses import dataclass, field


@dataclass
class Symbol:
    name: str
    value: int
    size: int
    type: str
    bind: str
    section: str


@dataclass
class Reloc:
    offset: int
    type: str
    symbol: str
    addend: int
    symbol_is_section: bool = False


@dataclass
class Section:
    name: str
    type: str
    flags: int
    align: int
    data: bytes = b''
    nobits_size: int = 0
    relocs: list = field(default_factory=list)
    entsize: int = 0


class Object:
    def __init__(self):
        self.sections = {}
        self.symbols = []

    def add_section(self, section):
        self.sections[section.name] = section
        return section
