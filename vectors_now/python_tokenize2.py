from dataclasses import dataclass
from typing import Literal, Self

PythonKind = Literal[
    "name",
    "punctuation",
    "keyword",
]

@dataclass
class PythonToken:
    string: bytes
    kind: PythonKind

class TokensReader:
    def __init__(self, token_bytes: list[bytes]):
        self.token_bytes = token_bytes
        self.index = 0
        self.subindex = 0

    def at_end(self) -> bool:
        return self.index >= len(self.token_bytes)

    def take(self, candidate: bytes) -> bool:
        index = self.index
        subindex = self.subindex
        for ch in candidate:
            if index >= len(self.token_bytes):
                return False
            if self.token_bytes[index][subindex] != ch:
                return False
            subindex += 1
            if subindex >= len(self.token_bytes[index]):
                index += 1
                subindex = 0

        self.index = index
        self.subindex = subindex
        return True
    
    def take_byte(self) -> int:
        assert not self.at_end()
        ch = self.token_bytes[self.index][self.subindex]
        self.subindex += 1
        if self.subindex >= len(self.token_bytes[self.index]):
            self.index += 1
            self.subindex = 0
        return ch
    
    def take_name_starting(self, start: bytes) -> bytes:
        result = [*start]
        while self.can_continue_name():
            result.append(self.take_byte())
        return bytes(result)
    
    def can_continue_name(self) -> bool:
        if self.at_end():
            return False
        ch = self.token_bytes[self.index][self.subindex]
        return (ch >= ord('a') and ch <= ord('z')) or (ch >= ord('A') and ch <= ord('Z')) or (ch == ord('_')) or (ch >= ord('0') and ch <= ord('9'))

    def take_keyword(self, keywords: list[bytes]) -> PythonToken | None:
        for kw in keywords:
            if not self.take(kw):
                continue
            if self.can_continue_name():
                # it's a longer name starting with kw
                name = self.take_name_starting(kw)
                return PythonToken(name, "name")
            else:
                return PythonToken(kw, "keyword")
        return None

def is_name_start(ch: int) -> bool:
    return (ch >= ord('a') and ch <= ord('z')) or (ch >= ord('A') and ch <= ord('Z')) or (ch == ord('_'))

def is_digit(ch: int) -> bool:
    return ch >= ord('0') and ch <= ord('9')

KEYWORDS = {b"False",b"None",b"True",b"and",b"as",b"assert",b"async",b"await",b"break",b"class",b"continue",b"def",b"del",b"elif",b"else",b"except",b"finally",b"for",b"from",b"global",b"if",b"import",b"in",b"is",b"lambda",b"nonlocal",b"not",b"or",b"pass",b"raise",b"return",b"try",b"while",b"with",b"yield"}

@dataclass
class SplitToken:
    can_continue_name: bool
    events: tuple[bytes]

    @classmethod
    def from_bytes(cls, b: bytes) -> Self:
        can_continue_name = False
        events = []
        name_start = None
        for i, ch in enumerate(b):
            if is_name_start(ch):
                if i == 0:
                    can_continue_name = True
                if name_start is None:
                    name_start = i
            elif is_digit(ch):
                if i == 0:
                    can_continue_name = True
                if name_start is None:
                    name_start = i
            else:
                if name_start is not None:
                    events.append(b[name_start:i])
                    name_start = None
                if ch != ord(b" "):
                    x=2-3
                    events.append(bytes([ch]))

        return cls(can_continue_name, tuple(events))

def parse_python(r: TokensReader) -> list[PythonToken]:
    result = []
    while not r.at_end():
        kw = r.take_keyword([b"False",b"None",b"True",b"and",b"as",b"assert",b"async",b"await",b"break",b"class",b"continue",b"def",b"del",b"elif",b"else",b"except",b"finally",b"for",b"from",b"global",b"if",b"import",b"in",b"is",b"lambda",b"nonlocal",b"not",b"or",b"pass",b"raise",b"return",b"try",b"while",b"with",b"yield"])
        if kw is not None:
            result.append(kw)
            continue