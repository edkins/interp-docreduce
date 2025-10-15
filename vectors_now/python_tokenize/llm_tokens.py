import torch

from vectors_now.python_tokenize.nesting import just_nesting


COMMENT = 0
STRING1 = 1
STRING2 = 2
STRING3 = 3
STRING6 = 4
FSTRING_CURLY = 5
CURLY = 6
PAREN = 7
SQUARE = 8
INDENT = 9

MAX = 10

def pretty_print_llm_tokens(token_bytes: list[bytes], columns: list[int], begin_end: bool=True, comments: bool=True) -> None:
    step_up = "\33[31m"
    step_down = "\33[32m"
    colors = ["\33[m", "\33[33m", "\33[34m", "\33[35m", "\33[36m"]
    llm_tokens = parse_llm_tokens(token_bytes)
    level = 0
    for tok, levels in zip(token_bytes, llm_tokens):
        new_level = levels[columns].sum().item()
        assert isinstance(new_level, int)
        if comments and levels[COMMENT] > 0:
            print("\33[30;42m", end="")
        elif begin_end and new_level > level:
            print(step_up, end="")
        elif begin_end and new_level < level:
            print(step_down, end="")
        else:
            print(colors[new_level % len(colors)], end="")
        level = new_level
        strtok = tok.decode("utf-8", errors="replace")
        if "\n" in strtok:
            print("\33[m", end="")
        print(strtok, end="")
    print("\33[m")

@torch.no_grad()
def parse_llm_tokens(token_bytes: list[bytes]) -> torch.Tensor:
    """
    Parse LLM tokens from code tokens.

    Args:
        token_bytes (list[bytes]): List of byte strings representing code tokens.

    Returns:
        torch.Tensor: Tensor of shape (seq_len, MAX) containing parsed LLM tokens.

        Each column in the output tensor corresponds to a specific nesting type (COMMENT, STRING1, STRING2, STRING3, STRING6, FSTRING_CURLY, CURLY, PAREN, SQUARE, INDENT).
    """
    seq_len = len(token_bytes)
    llm_tokens = torch.zeros((seq_len, MAX), dtype=torch.int8)
    levels = torch.zeros((MAX,), dtype=torch.int8)

    events = just_nesting(b"".join(token_bytes))
    pos = 0
    for i, tok in enumerate(token_bytes):
        end = pos + len(tok)
        while events and events[0].pos < end:
            event = events.pop(0)
            match event.kind:
                case "comment_start":
                    levels[COMMENT] += 1
                case "comment_end":
                    levels[COMMENT] -= 1
                case "string_start":
                    assert event.string_type is not None
                    match event.string_type.quoting:
                        case 1:
                            levels[STRING1] += 1
                        case 2:
                            levels[STRING2] += 1
                        case 3:
                            levels[STRING3] += 1
                        case 6:
                            levels[STRING6] += 1
                case "string_end":
                    assert event.string_type is not None
                    match event.string_type.quoting:
                        case 1:
                            levels[STRING1] -= 1
                        case 2:
                            levels[STRING2] -= 1
                        case 3:
                            levels[STRING3] -= 1
                        case 6:
                            levels[STRING6] -= 1
                case "fstring_code_start":
                    levels[FSTRING_CURLY] += 1
                case "fstring_code_end":
                    levels[FSTRING_CURLY] -= 1
                case "curly_open":
                    levels[CURLY] += 1
                case "curly_close":
                    levels[CURLY] -= 1
                case "paren_open":
                    levels[PAREN] += 1
                case "paren_close":
                    levels[PAREN] -= 1
                case "square_open":
                    levels[SQUARE] += 1
                case "square_close":
                    levels[SQUARE] -= 1
                case "indent_open":
                    levels[INDENT] += 1
                case "indent_close":
                    levels[INDENT] -= 1
                case "backslash" | "escaped_curly" | "error" | "warning" | "error_bracket" | "string_prefix":
                    pass
                case _:
                    raise ValueError(f"Unknown event kind: {event.kind}")
        llm_tokens[i,:] = levels
        pos = end
    return llm_tokens

if __name__ == "__main__":
    import argparse
    import transformers
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=str, help="File to tokenize")
    args = parser.parse_args()
    with open(args.file, "r") as f:
        code = f.read()
    tokenizer = transformers.AutoTokenizer.from_pretrained("google/gemma-3-1b-pt", use_fast=False)
    token_ids = tokenizer(code, return_tensors="pt", add_special_tokens=False).input_ids[0]
    token_bytes = tokenizer.sp_model._DecodeIdsAsBytesBatch([[t] for t in token_ids.tolist()], 1)
    pretty_print_llm_tokens(token_bytes, [SQUARE, PAREN, CURLY, STRING1, STRING2, STRING3, STRING6, FSTRING_CURLY])
    # pretty_print_llm_tokens(token_bytes, [INDENT], begin_end=False, comments=True)