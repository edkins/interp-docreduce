import os
from typing import Literal
from nnsight import LanguageModel
import torch
import numpy as np

from token_types import get_python_token_types

DIRECTORY = "documents/codeparrot_python"
CLASSIFICATION = f"activations/codeparrot_python_classification.npz"

@torch.no_grad()
def main():
    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto")
    os.makedirs(os.path.dirname(CLASSIFICATION), exist_ok=True)
    paths:list[str] = []
    with os.scandir(DIRECTORY) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(".txt"):
                paths.append(entry.path)
    
    doc_starts = []
    doc_lens = []
    comments = []
    commented_code = []
    strings = []
    tokenss = []
    token_pos = []
    token_doc = []
    tokens_so_far = 0
    for i, path in enumerate(sorted(paths)):
        assert path.endswith(f"{i:06}.txt")
        with open(path, "r") as f:
            text = f.read()
        tokens = model.tokenizer(text, return_tensors="pt").input_ids[0,:]
        token_strings = [model.tokenizer.decode(t.item()) for t in tokens]
        classified = get_python_token_types(["comment","string","commented_code"], token_strings).cpu().numpy()

        doc_starts.append(tokens_so_far)
        doc_lens.append(tokens.shape[0])
        assert classified.shape[1] == tokens.shape[0]
        comments.append(classified[0])
        commented_code.append(classified[2])
        strings.append(classified[1])
        tokenss.append(tokens.cpu().numpy())
        token_pos.append(np.arange(tokens.shape[0]))
        token_doc.append(np.full(tokens.shape[0], i))

        tokens_so_far += tokens.shape[0]
        if i % 20 == 0:
            print(i)

    np.savez_compressed(CLASSIFICATION,
                        doc_starts=np.array(doc_starts, dtype=np.int32),
                        doc_lens=np.array(doc_lens, dtype=np.int32),
                        comments=np.concatenate(comments),
                        commented_code=np.concatenate(commented_code),
                        strings=np.concatenate(strings),
                        tokens=np.concatenate(tokenss),
                        token_pos=np.concatenate(token_pos),
                        token_doc=np.concatenate(token_doc))

if __name__ == "__main__":
    main()