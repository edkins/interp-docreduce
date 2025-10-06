import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt

from pseudo_linear import PseudoLinearGemma3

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

    intervention_values = torch.exp(torch.linspace(-5.0, 5.0, 40))

    for i, token in enumerate(args.tokens):
        resid_post_attn = pseudo.post_attn_resid[layer,token,:].repeat(len(intervention_values), 1)
        resid_post_attn[:,1038] *= intervention_values
        mlp_result = pseudo.mlp_forward(layer, resid_post_attn)
        ax[i,0].set_title(f"MLP forward pass at token {token}, layer {layer}, varying component 1038")
        ax[i,0].imshow(mlp_result.post_ff, aspect=5, norm="symlog", cmap="coolwarm", vmin=-1000, vmax=1000)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()