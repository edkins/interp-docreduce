import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.manifold import TSNE
from umap import UMAP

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

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20))

    gate = pseudo.gate[args.layer,:,:]

    reducer = TSNE(n_components=2, perplexity=30, verbose=2, max_iter=2000)
    # reducer = UMAP(n_components=2, verbose=True)
    gate_2d = reducer.fit_transform(gate.numpy())

    ax[0,0].scatter(gate_2d[:, 0], gate_2d[:, 1])
    ax[0,0].set_title(f"Layer {args.layer} token Gate dimensionality reduction")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()