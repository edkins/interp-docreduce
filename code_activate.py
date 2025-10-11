import os
from typing import Literal
from nnsight import LanguageModel
import torch
import numpy as np

DIRECTORY = "documents/codeparrot_python"
LAYER = 13
ACTIVATIONS = f"activations/codeparrot_python_ffinp{LAYER}"

@torch.no_grad()
def main():
    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto")
    os.makedirs(ACTIVATIONS, exist_ok=True)
    paths = []
    with os.scandir(DIRECTORY) as entries:
        for entry in entries:
            if entry.is_file() and entry.name.endswith(".txt"):
                paths.append(entry.path)
    ff_inps = {}
    for i, path in enumerate(sorted(paths)):
        with open(path, "r") as f:
            text = f.read()
        tokens = model.tokenizer(text, return_tensors="pt")
        with model.trace(tokens):
            ff_inp = model.model.layers[LAYER].pre_feedforward_layernorm.output.save()
        assert ff_inp.shape[0] == 1
        name = path.split("/")[-1].replace(".txt", "")
        ff_inps[name] = ff_inp[0].cpu().numpy()
        if i % 20 == 19 or i == len(paths) - 1:
            filename = f"{min(ff_inps.keys())}-{max(ff_inps.keys())}.npz"
            np.savez_compressed(f"{ACTIVATIONS}/{filename}", **ff_inps, allow_pickle=False)
            print(f"Saved {filename} with {len(ff_inps)} entries")
            ff_inps = {}

if __name__ == "__main__":
    main()