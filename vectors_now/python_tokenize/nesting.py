from vectors_now.python_tokenize.comments_strings import SyntacticEvent, just_comments_and_strings

def pretty_print_brackets(code: bytes) -> None:
    events = just_nesting(code)
    colors = {
        "comment_start": "\033[32m",
        "comment_end": "\033[32m",
        "string_prefix": "\033[30;41m",
        "string_start": "\033[31m",
        "string_end": "\033[31m",
        "backslash": "\033[33m",
        "escaped_curly": "\033[33m",
        "fstring_code_start": "\033[37;45m",
        "fstring_code_end": "\033[37;45m",
        "curly_open": "\033[37;46m",
        "curly_close": "\033[37;46m",
        "error": "\033[37;41m",
        "warning": "\033[37;41m",
        "error_bracket": "\033[37;41m",

        "paren_open": "\033[34m",
        "paren_close": "\033[34m",
        "square_open": "\033[35m",
        "square_close": "\033[35m",
        "indent_open": "\033[32m",
        "indent_close": "\033[32m",
    }
    reset = "\033[m"
    for i, ch in enumerate(code):
        should_reset = False
        while len(events) > 0 and events[0].pos == i:
            event = events.pop(0)
            assert event.kind in colors, f"Unknown event kind: {event.kind}"
            print(colors[event.kind], end="")
            if event.kind == "indent_open":
                print("⇨", end="")
            elif event.kind == "indent_close":
                print("⇦", end="")
            should_reset = event.kind not in ["comment_start", "string_start"]

        if ch == 10:
            print("⤶", end="")
            if should_reset:
                print(reset, end="")
        print(chr(ch), end="")
        if should_reset:
            print(reset, end="")
    print()

def just_nesting(code: bytes) -> list[SyntacticEvent]:
    bracket_events = [SyntacticEvent(pos=i, kind="unknown") for i,ch in enumerate(code) if ch in b"()[]\n "]
    comment_string_events = just_comments_and_strings(code)
    results = []

    events = list(sorted(bracket_events + comment_string_events, key=lambda e: e.pos))
    bracket_stack = []
    curly_nesting = 0
    in_code = True
    line_indent = 0
    start_of_line = code.startswith(b" ")
    block_indent_stack = [0]
    for event in events:
        events_out = [event]
        if event.pos + 1 < len(code):
            next = code[event.pos+1:event.pos+2]
        else:
            next = b""
        ch = code[event.pos:event.pos+1]
        match event.kind:
            case "comment_start" | "string_start":
                in_code = False
            case "comment_end" | "string_end":
                in_code = True
            case "fstring_code_start" | "curly_open":
                curly_nesting += 1
            case "fstring_code_end" | "curly_close":
                assert curly_nesting > 0
                curly_nesting -= 1
            case "unknown" if not in_code:
                if ch == b"\n":
                    line_indent = 0
                    start_of_line = (next == b" ")
                events_out = []
            case "unknown" if in_code:
                events_out = []
                match ch:
                    case b"(":
                        bracket_stack.append(("paren", event.pos))
                        events_out = [SyntacticEvent(pos=event.pos, kind="paren_open")]
                    case b")":
                        if len(bracket_stack) > 0 and bracket_stack[-1][0] == "paren":
                            bracket_stack.pop()
                            events_out = [SyntacticEvent(pos=event.pos, kind="paren_close")]
                        else:
                            events_out = [SyntacticEvent(pos=event.pos, kind="error_bracket")]
                    case b"[":
                        bracket_stack.append(("square", event.pos))
                        events_out = [SyntacticEvent(pos=event.pos, kind="square_open")]
                    case b"]":
                        if len(bracket_stack) > 0 and bracket_stack[-1][0] == "square":
                            bracket_stack.pop()
                            events_out = [SyntacticEvent(pos=event.pos, kind="square_close")]
                        else:
                            events_out = [SyntacticEvent(pos=event.pos, kind="error_bracket")]
                    case b"\n" | b" ":
                        if ch == b"\n":
                            line_indent = 0
                            start_of_line = True
                            next_start_of_line = (next == b" ")
                        elif start_of_line:
                            line_indent += 1
                            next_start_of_line = (next == b" ")
                        else:
                            next_start_of_line = False

                        # Indentation is irrelevant if we're inside brackets, curly braces or f-strings
                        # Check indentation level when the next character is not a space or newline
                        # Indentation check is only relevant at the start of a line
                        # Assuming no tabs
                        if start_of_line and next not in b"\n #":
                            if len(bracket_stack) == 0 and curly_nesting == 0:
                                if line_indent > block_indent_stack[-1]:
                                    # we've indented
                                    block_indent_stack.append(line_indent)
                                    events_out = [SyntacticEvent(pos=event.pos+1, kind="indent_open")]
                                elif line_indent < block_indent_stack[-1]:
                                    # we've dedented
                                    events_out = []
                                    while line_indent < block_indent_stack[-1]:
                                        block_indent_stack.pop()
                                        events_out.append(SyntacticEvent(pos=event.pos+1, kind="indent_close"))
                        start_of_line = next_start_of_line
        results += events_out
    # Don't deal with end-of-file indentation termination or unclosed brackets
    # Reason: we're dealing with truncated files anyway
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=str, nargs="?", default="vectors_now/examples.txt")
    args = parser.parse_args()
    with open(args.file, "rb") as f:
        code = f.read()
    pretty_print_brackets(code)