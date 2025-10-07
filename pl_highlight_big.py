import argparse
import torch

from pseudo_linear import PseudoLinearGemma3

# Interesting tokens in documents/stackoverflow.txt:
# 381
# 519
# 769

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("--layer", type=int, default=10, help="Layer number to analyze")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    norms = pseudo.resid[args.layer,:,:].norm(dim=1)
    for i, token in enumerate(pseudo.token_strings):
        if norms[i].item() > 20_000:
            print(f"\33[37;41m{token}\33[m", end="")
        else:
            print(token, end="")
    print()

if __name__ == "__main__":
    main()