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

    pseudo = PseudoLinearGemma3.from_document(document, dump=True)

    # fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20), subplot_kw={"projection": "3d"})
    fig, ax = plt.subplots(6, 1, squeeze=False, figsize=(30, 20))

    for i,layer in enumerate(range(12, 18)):
        X = pseudo.activated[layer]
        topk = X.abs().topk(10, dim=1).values
        ax[i,0].set_title(f"Layer {layer} Activations - top 10 components")
        ax[i,0].imshow(topk.T, aspect=5, vmin=0, vmax=10, interpolation="nearest")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()