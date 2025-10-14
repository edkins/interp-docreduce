from collections import Counter
import random
import re
import numpy as np
import transformers

re_xml = re.compile(rb"^<\/?[a-z0-9_]+>$")
re_word = re.compile(rb"^[a-zA-Z]+$")
re_space_word = re.compile(rb"^ [a-zA-Z]+$")
def classify(token: bytes) -> str:
    if len(token) == 0:
        return "empty"
    elif b'"' in token:
        return "doublequote"
    elif len(token) == 1:
        if 32 <= token[0] <= 126 or token == b"\n" or token == b"\t":
            return "ascii_printable"
        elif token[0] < 128:
            return "ascii_control"
        else:
            return "byte"
    elif all(b >= 128 for b in token):
        token.decode("utf-8", errors="strict")  # ensure valid utf8
        return "utf8"
    elif token[0] == 32 and all(b >= 128 for b in token[1:]):
        return "space_unicode"
    elif re_space_word.match(token):
        return "space_word"
    elif re_word.match(token):
        return "word"
    elif re_xml.match(token):
        return "xml"
    elif token.strip() == b"":
        return "whitespace"
    return "other"


def main():
    tokenizer = transformers.AutoTokenizer.from_pretrained("google/gemma-3-1b-pt", use_fast=False)
    decodes = tokenizer.sp_model._DecodeIdsAsBytesBatch([[i] for i in range(tokenizer.vocab_size)], 1)
    counts = Counter(classify(t) for t in decodes)
    unique_counts = Counter(t for t in decodes)
    uniques = len(unique_counts)
    # for k, v in unique_counts.items():
    #     if v >= 2:
    #         print(f"{k}: {v}")
    unknowns = [t for t in decodes if classify(t) == "doublequote"]
    print(list(np.random.choice(unknowns, 100, replace=False)))

    print(tokenizer.vocab_size, uniques, counts)

if __name__ == "__main__":
    main()
