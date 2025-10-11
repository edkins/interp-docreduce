import argparse
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3
from token_types import get_python_token_types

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

    comments, commented_code = get_python_token_types(["comment","commented_code"], pseudo.token_strings)
    n_comments = comments.sum().item()

    # gate = pseudo.gate[2:-2,:,:].permute(1,0,2).reshape(pseudo.n_tokens, -1)
    gate = pseudo.gate[args.layer,:,:]
    argsort = gate.argsort(dim=0)
    is_comment = comments[argsort]

    truepos = is_comment.cumsum(dim=0)
    trueneg = pseudo.n_tokens - torch.arange(pseudo.n_tokens).unsqueeze(1) + truepos - n_comments
    accuracy = (1.5 * truepos + 0.5 * trueneg) / pseudo.n_tokens
    accumax = accuracy.max(dim=0).values

    accuracy = accuracy[:, accumax.argsort()]

    plt.imshow(accuracy, aspect="auto", interpolation="nearest")
    plt.ylabel("Token index (sorted by gate value)")
    plt.xlabel("Gate number")
    plt.title(f"Layer {args.layer}")
    plt.show()

    prev_color = "0"
    for i, token in enumerate(pseudo.token_strings):
        if comments[i]:
            if commented_code[i]:
                color = "34"  # Blue for commented-out code
            else:
                color = "32"  # Green for comments
        else:
            color = "0"
        if color != prev_color:
            print(f"\33[{color}m", end="")
            prev_color = color
        print(token, end="")
    print("\33[m")

if __name__ == "__main__":
    main()