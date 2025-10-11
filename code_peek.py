import argparse
from nnsight import LanguageModel
import torch

from token_types import get_python_token_types

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input text file")
    args = parser.parse_args()
    with open(args.input_file, "r") as f:
        text = f.read()

    model = LanguageModel("google/gemma-3-1b-pt", device_map="auto")
    tokens = model.tokenizer(text, return_tensors="pt").input_ids[0,:]
    token_strings = [model.tokenizer.decode(t.item()) for t in tokens]

    comments, strings, commented_code = get_python_token_types(["comment","string","commented_code"], token_strings).cpu().numpy()

    prev_color = "0"
    for i, token in enumerate(token_strings):
        if comments[i]:
            if commented_code[i]:
                color = "34"  # Blue for commented-out code
            else:
                color = "32"  # Green for comments
        elif strings[i]:
            color = "33"  # Yellow for strings
        else:
            color = "0"
        if color != prev_color:
            print(f"\33[{color}m", end="")
            prev_color = color
        print(token, end="")
    print("\33[m")

if __name__ == "__main__":
    main()