import argparse
import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans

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

    fig, ax = plt.subplots(3, 1, squeeze=False, figsize=(20, 20))

    gate = pseudo.gate[args.layer,:,:].reshape(pseudo.n_tokens * pseudo.intermediate_size)
    up = pseudo.up[args.layer,:,:].reshape(pseudo.n_tokens * pseudo.intermediate_size)
    hist = np.histogram2d(gate, up, bins=100, range=[[-1, 1], [-1, 1]])[0]
    ax[0,0].imshow(hist, aspect=1, interpolation="nearest", extent=[-1, 1, -1, 1])
    ax[0,0].set_title(f"Layer {args.layer} Up vs Gate")
    ax[0,0].set_xlabel("Gate")
    ax[0,0].set_ylabel("Up")

    print(f"n_tokens = {pseudo.n_tokens}")

    xs = np.arange(0, pseudo.n_tokens).reshape(-1, 1).repeat(pseudo.intermediate_size, axis=1).reshape(-1).astype(np.float32)
    hists = np.histogram2d(gate, xs, bins=(100, pseudo.n_tokens), range=[[-1, 1], [0, pseudo.n_tokens]])[0]
    ax[1,0].imshow(hists, aspect="auto", interpolation="nearest", extent=[0, pseudo.n_tokens, -1, 1])
    ax[1,0].set_title(f"Layer {args.layer} Gate Histogram")
    ax[1,0].set_xlabel("Gate")
    ax[1,0].set_ylabel("Count")

    clusters = KMeans(n_clusters=20).fit_predict(pseudo.gate[args.layer].T)
    print(clusters)
    cluster_ordering = np.argsort(clusters)
    xs = np.arange(0, pseudo.intermediate_size).reshape(1, -1).repeat(pseudo.n_tokens, axis=0).reshape(-1).astype(np.float32)
    hists = np.histogram2d(gate, xs, bins=(100, pseudo.intermediate_size), range=[[-1, 1], [0, pseudo.intermediate_size]])[0]
    ax[2,0].imshow(hists[:, cluster_ordering], aspect="auto", interpolation="nearest", extent=[0, pseudo.intermediate_size, -1, 1])
    ax[2,0].set_title(f"Layer {args.layer} Gate Histogram")
    ax[2,0].set_xlabel("Gate")
    ax[2,0].set_ylabel("Count")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()