import argparse
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("token0", type=int, help="Token index to visualize")
    parser.add_argument("token1", type=int, help="Token index to visualize")
    parser.add_argument("--layer", type=int, default=10, help="Layer to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    layer = args.layer
    tx = args.token0
    ty = args.token1

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(30, 20))
    # ax[0, 0].scatter(pseudo.post_attn_resid[layer, tx, :], pseudo.post_attn_resid[layer, ty, :], label="post_attn_resid", alpha=0.1)
    # ax[0, 0].scatter(pseudo.post_attn_resid[layer, tx, 1038], pseudo.post_attn_resid[layer, ty, 1038], label="1038", color="red")
    ax[0, 0].scatter(pseudo.mlp_inp[layer, tx, :], pseudo.mlp_inp[layer, ty, :], label="mlp_inp")
    ax[0, 0].scatter(pseudo.mlp_inp[layer, tx, 1038], pseudo.gate[layer, ty, 1038], label="1038", color="red")

    # ax[0, 0].scatter(pseudo.gate[layer, tx, :], pseudo.gate[layer, ty, :], label="gate")
    # ax[0, 0].scatter(pseudo.activated[layer, tx, :], pseudo.activated[layer, ty, :], label="activated")
    # ax[0, 0].scatter(pseudo.down[layer, tx, :], pseudo.down[layer, ty, :], label="down")

    ax[0,0].legend(loc="lower right")
    # ax[0,0].set_xlim(-2,2)
    # ax[0,0].set_ylim(-2,2)
    plt.show()

if __name__ == "__main__":
    main()