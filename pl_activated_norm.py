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
    args = parser.parse_args()
    input_file = args.input_file
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document)

    # fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20), subplot_kw={"projection": "3d"})
    fig, ax = plt.subplots(3, 1, squeeze=False, figsize=(30, 20))

    norms = pseudo.activated.norm(dim=-1)
    ax[0,0].set_title("Activation norms")
    ax[0,0].imshow(norms, aspect=5, vmin=0, vmax=100, interpolation="nearest")
    ax[1,0].set_title("Post-FF LayerNorm (RSqrt)")
    ax[1,0].imshow(pseudo.post_ff_layernorm_rsqrt, aspect=5, vmin=0, vmax=100, interpolation="nearest")
    ax[2,0].set_title("Post-FF LayerNorm (RSqrt) * Activation Norms")
    ax[2,0].imshow(pseudo.post_ff_layernorm_rsqrt * norms, aspect=5, vmin=0, vmax=1000, interpolation="nearest")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()