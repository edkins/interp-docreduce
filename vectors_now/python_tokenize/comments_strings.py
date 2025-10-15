from dataclasses import dataclass

@dataclass
class StringType:
    quoting: int
    f: bool
    r: bool
    b: bool
    u: bool
    curlies: int = 0

    @property
    def prefix_len(self) -> int:
        count = 0
        if self.f:
            count += 1
        if self.r:
            count += 1
        if self.b:
            count += 1
        if self.u:
            count += 1
        return count

@dataclass
class SyntacticEvent:
    pos: int
    kind: str
    string_type: StringType | None = None

def pretty_print(code: bytes) -> None:
    events = just_comments_and_strings(code)
    colors = {
        "comment_start": "\033[32m",
        "comment_end": "\033[32m",
        "string_prefix": "\033[32;44m",
        "string_start": "\033[33;44m",
        "string_end": "\033[37;44m",
        "backslash": "\033[33m",
        "escaped_curly": "\033[33m",
        "fstring_code_start": "\033[35m",
        "fstring_code_end": "\033[35m",
        "curly_open": "\033[36m",
        "curly_close": "\033[36m",
        "error": "\033[37;41m",
        "warning": "\033[33;41m",
    }
    reset = "\033[m"
    for i, ch in enumerate(code):
        if len(events) > 0 and events[0].pos == i:
            event = events.pop(0)
            if event.kind in colors:
                print(colors[event.kind], end="")
        if ch == 10:
            print("⤶", end="")
            print(reset, end="")
        print(chr(ch), end="")
        print(reset, end="")
    print()

def just_comments_and_strings(code: bytes) -> list[SyntacticEvent]:
    interesting = [(i,bytes([ch])) for i,ch in enumerate(code) if ch in b"\'\"#\\{}\nN"]
    string_stack = []
    state = "code"
    result = []
    skip_to = None
    for i,(pos,ch) in enumerate(interesting):
        # Apologies for the nested function
        def get_string_type(quoting: int) -> StringType:
            f = False
            r = False
            b = False
            u = False
            j = pos - 1
            while j >= 0 and j >= pos - 3:
                if code[j:j+1] in b"fF":
                    f = True
                elif code[j:j+1] in b"rR":
                    r = True
                elif code[j:j+1] in b"bB":
                    b = True
                elif code[j:j+1] in b"uU":
                    u = True
                else:
                    break
                j -= 1
            return StringType(quoting=quoting, f=f, r=r, b=b, u=u)
        if pos + 1 < len(code):
            next = code[pos+1:pos+2]
        else:
            next = b""
        if pos + 2 < len(code):
            next2 = code[pos+2:pos+3]
        else:
            next2 = b""
        if skip_to is not None:
            if pos > skip_to:
                skip_to = None
            else:
                continue
        match ch:
            case b"#" if state == "code":
                state = "comment"
                result.append(SyntacticEvent(pos=pos, kind="comment_start"))
            case b"\n" if state == "comment":
                state = "code"
                result.append(SyntacticEvent(pos=pos, kind="comment_end"))
            case b"\n" if state == "string" and string_stack[-1].quoting in [1,2]:
                state = "code"
                result.append(SyntacticEvent(pos=pos, kind="error"))
            case b"\\" if state == "string":
                if not string_stack[-1].r and next not in b"\n\\'\"abfnrtv01234567xNuU":
                    result.append(SyntacticEvent(pos=pos, kind="warning", string_type=string_stack[-1]))
                elif string_stack[-1].r:
                    if next in b"'\"\\":
                        result.append(SyntacticEvent(pos=pos, kind="backslash"))  # ?
                        skip_to = pos + 1
                    else:
                        # Mustn't skip curly brackets in f-strings at this point
                        # Don't really need to skip anything else either
                        pass
                else:
                    if next == b"N":
                        # \N{...} might otherwise get confused with fstring curlies
                        skip_to = pos + 2
                        state = "named_unicode"
                    else:
                        skip_to = pos + 1
                    result.append(SyntacticEvent(pos=pos, kind="backslash"))
            case b"{" if state == "string" and string_stack[-1].f:
                if next == b"{":
                    skip_to = pos + 1
                    result.append(SyntacticEvent(pos=pos, kind="escaped_curly"))
                else:
                    state = "code"
                    result.append(SyntacticEvent(pos=pos, kind="fstring_code_start"))
            case b"{" if state == "code":
                if len(string_stack) > 0:
                    assert string_stack[-1].f
                    string_stack[-1].curlies += 1
                    # Still track curly brackets outside of f-strings, since we'll need them later anyway
                result.append(SyntacticEvent(pos=pos, kind="curly_open"))
            case b"}" if state == "code":
                if len(string_stack) > 0:
                    assert string_stack[-1].f
                    if string_stack[-1].curlies >= 1:
                        string_stack[-1].curlies -= 1
                        result.append(SyntacticEvent(pos=pos, kind="curly_close"))
                    elif string_stack[-1].curlies == 0:
                        state = "string"
                        result.append(SyntacticEvent(pos=pos, kind="fstring_code_end"))
                else:
                    result.append(SyntacticEvent(pos=pos, kind="curly_close"))
            case b"}" if state == "string" and string_stack[-1].f:
                if next == b"}":
                    skip_to = pos + 1
                    result.append(SyntacticEvent(pos=pos, kind="escaped_curly"))
                else:
                    result.append(SyntacticEvent(pos=pos, kind="error"))
            case b"}" if state == "named_unicode":
                state = "string"
            case b"'" if state == "code":
                if next == b"'" and next2 == b"'":
                    string_stack.append(get_string_type(quoting=3))
                    skip_to = pos + 2
                else:
                    string_stack.append(get_string_type(quoting=1))
                state = "string"
                if string_stack[-1].prefix_len > 0:
                    result.append(SyntacticEvent(pos=pos - string_stack[-1].prefix_len, kind="string_prefix", string_type=string_stack[-1]))
                result.append(SyntacticEvent(pos=pos, kind="string_start", string_type=string_stack[-1]))
            case b"'" if state == "string" and string_stack[-1].quoting == 1:
                state = "code"
                string_type = string_stack.pop()
                result.append(SyntacticEvent(pos=pos, kind="string_end", string_type=string_type))
            case b"'" if state == "string" and string_stack[-1].quoting == 3 and next == b"'" and next2 == b"'":
                state = "code"
                skip_to = pos + 2
                string_type = string_stack.pop()
                result.append(SyntacticEvent(pos=pos+2, kind="string_end", string_type=string_type))
            case b'"' if state == "code":
                if next == b'"' and next2 == b'"':
                    skip_to = pos + 2
                    string_stack.append(get_string_type(quoting=6))
                else:
                    string_stack.append(get_string_type(quoting=2))
                state = "string"
                if string_stack[-1].prefix_len > 0:
                    result.append(SyntacticEvent(pos=pos - string_stack[-1].prefix_len, kind="string_prefix", string_type=string_stack[-1]))
                result.append(SyntacticEvent(pos=pos, kind="string_start", string_type=string_stack[-1]))
            case b'"' if state == "string" and string_stack[-1].quoting == 2:
                state = "code"
                string_type = string_stack.pop()
                result.append(SyntacticEvent(pos=pos, kind="string_end", string_type=string_type))
            case b'"' if state == "string" and string_stack[-1].quoting == 6 and next == b'"' and next2 == b'"':
                state = "code"
                skip_to = pos + 2
                string_type = string_stack.pop()
                result.append(SyntacticEvent(pos=pos+2, kind="string_end", string_type=string_type))
    return result

if __name__ == "__main__":
    with open("vectors_now/examples.txt", "rb") as f:
        code = f.read()
    pretty_print(code)