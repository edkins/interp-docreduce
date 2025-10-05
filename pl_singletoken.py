import argparse
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("tokens", nargs="+", type=int, help="Token indices to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    fig, ax = plt.subplots(4, len(args.tokens), squeeze=False, figsize=(20, 20))
    for i, token in enumerate(args.tokens):
        ax[0, i].set_title(f"residual stream at token {token}")
        ax[0, i].imshow(pseudo.resid[:, token, :], aspect=5, vmin=-1000, vmax=1000)
        ax[1, i].set_title("mlp input")
        ax[1, i].imshow(pseudo.mlp_inp[:, token, :], aspect=5, vmin=-1, vmax=1)
        ax[2, i].set_title("gate")
        ax[2, i].imshow(pseudo.gate[:, token, :].reshape(pseudo.n_layers * 8, pseudo.intermediate_size // 8), vmin=-1, vmax=1)
        ax[3, i].set_title("down")
        ax[3, i].imshow(pseudo.down[:, token, :], vmin=-0.1, vmax=0.1, aspect=5)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()