from typing import Literal
import torch

TT_COMMENT = 1  # doesn't include the leading # or the terminating newline
TT_STRING = 2   # doesn't include the start and end quotes, doesn't include the expression parts of f-strings. Does include backslashes.
TT_ERROR = 3    # syntax errors, such as line breaks in strings
TT_OTHER = 0    # anything else

def get_python_char_types(code: str) -> torch.Tensor:
    char_types = torch.full((len(code),), TT_OTHER, dtype=torch.int8)
    stack = []
    skip = 0
    for i, ch in enumerate(code):
        if skip > 0:
            skip -= 1
        elif stack and stack[-1] == "backslash":
            char_types[i] = TT_STRING
            stack.pop()
        elif stack and stack[-1] in ("single", "double", "triple_single", "triple_double", "f_single", "f_double", "f_triple_single", "f_triple_double"):
            if stack[-1] in ("single","f_single") and ch == "'":
                stack.pop()
            elif stack[-1] in ("double","f_double") and ch == '"':
                stack.pop()
            elif stack[-1] in ("triple_single","f_triple_single") and ch == "'" and i >= 2 and code[i:i+3] == "'''":
                stack.pop()
                skip = 2
            elif stack[-1] in ("triple_double","f_triple_double") and ch == '"' and i >= 2 and code[i:i+3] == '"""':
                stack.pop()
                skip = 2
            elif ch == "\\":
                stack.append("backslash")
                char_types[i] = TT_STRING
            elif ch == "{" and stack[-1] in ("f_single", "f_double", "f_triple_single", "f_triple_double") and i < len(code) - 1 and code[i+1] == "{":
                char_types[i:i+2] = TT_STRING
                skip = 1
            elif ch == "}" and stack[-1] in ("f_single", "f_double", "f_triple_single", "f_triple_double") and i < len(code) - 1 and code[i+1] == "}":
                char_types[i:i+2] = TT_STRING
                skip = 1
            elif ch == "{" and stack[-1] in ("f_single", "f_double", "f_triple_single", "f_triple_double"):
                stack.append("fcurly")
            elif ch == "}" and stack[-1] in ("f_single", "f_double", "f_triple_single", "f_triple_double"):
                char_types[i] = TT_ERROR
            elif ch == "\n" and stack and stack[-1] in ("single", "double", "f_single", "f_double"):
                char_types[i] = TT_ERROR
                stack.pop()
            else:
                char_types[i] = TT_STRING
        elif stack and stack[-1] == "comment":
            if ch == "\n":
                stack.pop()
            else:
                char_types[i] = TT_COMMENT
        elif ch == "'":
            if i > 0 and code[i-1] in ("f", "F"):
                f = "f_"
            elif i > 1 and code[i-2:i] in ("fR", "Fr", "FR", "rf", "rF", "Rf"):
                f = "f_"
            else:
                f = ""
            if i + 2 < len(code) and code[i:i+3] == "'''":
                stack.append(f"{f}triple_single")
                skip = 2
            else:
                stack.append(f"{f}single")
        elif ch == '"':
            if i > 0 and code[i-1] in ("f", "F"):
                f = "f_"
            elif i > 1 and code[i-2:i] in ("fR", "Fr", "FR", "rf", "rF", "Rf"):
                f = "f_"
            else:
                f = ""
            if i + 2 < len(code) and code[i:i+3] == '"""':
                stack.append(f"{f}triple_double")
                skip = 2
            else:
                stack.append(f"{f}double")
        elif ch == "#":
            stack.append("comment")
        elif stack and stack[-1] == "fcurly" and ch == "}":
            stack.pop()

    return char_types

def get_python_token_types(request: list[Literal["comment", "string"]], token_strings: list[str]) -> torch.Tensor:
    """Returns a tensor of shape (len(request), len(token_strings)) with bool values. Set to true if the token contains the requested type. (Overlaps between two different types may be possible).
    """
    if token_strings[0] == "<bos>":
        actual_token_strings = [""] + token_strings[1:]
    else:
        actual_token_strings = token_strings
    token_types = torch.zeros((len(request), len(actual_token_strings)), dtype=torch.bool)
    char_types = get_python_char_types("".join(actual_token_strings))
    for i, req in enumerate(request):
        req_type = {
            "comment": TT_COMMENT,
            "string": TT_STRING,
        }[req]
        pos = 0
        for j, token in enumerate(actual_token_strings):
            if (char_types[pos:pos+len(token)] == req_type).any():
                token_types[i, j] = True
            pos += len(token)
    return token_types