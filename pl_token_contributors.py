import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

# Interesting tokens in documents/stackoverflow.txt:
# 381
# 519
# 769

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str, help="Path to the input file")
    parser.add_argument("tokens", nargs="+", type=int, help="Token index to visualize")
    parser.add_argument("--layer", type=int, default=10, help="Layer to visualize")
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()
    layer = args.layer

    pseudo = PseudoLinearGemma3.from_document(document)

    # fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20), subplot_kw={"projection": "3d"})
    fig, ax = plt.subplots(len(args.tokens), 1, squeeze=False, figsize=(30, 20))

    for i, token in enumerate(args.tokens):
        activated = pseudo.activated[layer, token, :]
        contribution = activated * pseudo.down_weight[layer, :, 1038]  # contribution to neuron 1038
        order = contribution.abs().argsort()
        ax[i,0].plot(contribution[order].cumsum(0))
        ax[i,0].set_title(f"Layer {layer} Token {token} Contributions to Neuron 1038")

        down = pseudo.down[layer, token, 1038].item()
        for ix in order[-5:]:
            print(f"Token {token} Layer {layer} Neuron 1038 Contribution to {down:.5f} from activation {ix}: {contribution[ix].item():8.5f}   {contribution[ix].item()/down:6.2%}")
        print()

        rsqrt = pseudo.post_ff_layernorm_rsqrt[layer, token].item()
        weight = pseudo.post_ff_layernorm_weight[layer, 1038].item()
        post_ff = pseudo.resid[layer+1, token, 1038].item() - pseudo.post_attn_resid[layer, token, 1038].item()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()