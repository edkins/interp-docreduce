import torch

BOS=-1
SPACE=0
NAME=1
KEYWORD=2
NAME_UNDERSCORE=3
PUNCT=4
PUNCT2=5
PUNCT3=6
NUMBER=7
NUMBER_UNDERSCORE=8
NUMBER_POINT=9
NUMBER_DECIMAL=10
NUMBER_DECIMAL_UNDERSCORE=11
NUMBER_E=12
NUMBER_E_SIGN=13
NUMBER_E_NUMBER=14
NUMBER_E_UNDERSCORE=15
SQ1=16
SQ2=17
SQ3=18
CSQ=19
CSQ1=20
CSQ2=21
CSQ3=22
SQUOTED=23
SQUOTED_BACKSLASH=24
SQUOTED_BACKSLASHED=25
TSQUOTED=26
TSQUOTED_BACKSLASH=27
TSQUOTED_BACKSLASHED=28

KEYWORDS = [b"False",b"None",b"True",b"and",b"as",b"assert",b"async",b"await",b"break",b"class",b"continue",b"def",b"del",b"elif",b"else",b"except",b"finally",b"for",b"from",b"global",b"if",b"import",b"in",b"is",b"lambda",b"nonlocal",b"not",b"or",b"pass",b"raise",b"return",b"try",b"while",b"with",b"yield"]
KEYWORDS_BY_LENGTH = {
    length: {kw for kw in KEYWORDS if len(kw) == length}
    for length in range(1, max(len(kw) for kw in KEYWORDS)+1)
}

MULTIPUNCT = {
    2: {b"==", b"!=", b"<=", b">=", b":=", b"**", b"//", b"<<", b">>", b"+=", b"-=", b"*=", b"/=", b"%=", b"&=", b"|=", b"^=", b"@=", b"->"},
    3: {b"**=", b"//=", b"<<=", b">>="}
}

def parse_python(code: bytes) -> torch.Tensor:
    result = torch.zeros(len(code), dtype=torch.int8)
    marker = 0
    r = BOS
    for i, ch in enumerate(code):
        is_letter = (ch >= ord('a') and ch <= ord('z')) or (ch >= ord('A') and ch <= ord('Z'))
        is_digit = (ch >= ord('0') and ch <= ord('9'))
        is_punct = ch in b"+-*/%<>=!&|^~@,:;()[]{}"

        match ch:
            case 32: # space
                r = SPACE
            case 39 if r == SQ1: # '
                r = SQ2
            case 39 if r == SQ2:
                r = SQ3
            case 39 if r == SQ3:
                r = SQUOTED
            case 39 if r in [SQUOTED, SQUOTED_BACKSLASHED]:
                r = CSQ
            case 39:
                r = SQ1
            case 92 if r in [SQ1, SQUOTED, SQUOTED_BACKSLASHED]: # backslash
                r = SQUOTED_BACKSLASH
            case 92 if r in [SQ3, TSQUOTED, TSQUOTED_BACKSLASHED]: # backslash
                r = TSQUOTED_BACKSLASH
            case _ if r == SQUOTED_BACKSLASH:
                # TODO: not all backslashed chars are valid
                # TODO: multi-char backslash sequences
                r = SQUOTED_BACKSLASHED
            case _ if r == TSQUOTED_BACKSLASH:
                r = TSQUOTED_BACKSLASHED
            case _ if r == SQ1:
                r = SQUOTED
            case _ if r == SQ3:
                r = TSQUOTED
            case _ if is_letter:
                if r not in [NAME, NAME_UNDERSCORE, KEYWORD]:
                    marker = i
                length = i - marker + 1
                if length in KEYWORDS_BY_LENGTH and code[:i+1] in KEYWORDS_BY_LENGTH[length]:
                    r = KEYWORD
                else:
                    r = NAME
            case _ if is_digit:
                if r in [NUMBER, NUMBER_UNDERSCORE]:
                    r = NUMBER
                elif r in [NUMBER_DECIMAL, NUMBER_DECIMAL_UNDERSCORE]
                result[i] = NUMBER
            case 95: # _
                if r in [NUMBER, NUMBER_DECIMAL, NUMBER_E_NUMBER]:
                    r = NUMBER_UNDERSCORE
                else:
                    r = NAME_UNDERSCORE
            case 46: # .
                if r == NUMBER:
                    r = NUMBER_POINT
                else:
                    r = PUNCT
            case 43 | 45 if r == NUMBER_E: # +-
                r = NUMBER_E_SIGN
            case _ if is_punct:
                punct_len += 1
                if punct_len >= 3 and code[i-2:i+1] in MULTIPUNCT[3]:
                    result[i-2:i+1] = PUNCT3
                elif punct_len >= 2 and code[i-1:i+1] in MULTIPUNCT[2]:
                    result[i-1:i+1] = PUNCT2
                else:
                    result[i] = PUNCT