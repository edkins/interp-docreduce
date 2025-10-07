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

    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20))

    gate = pseudo.gate[args.layer,:,:]

    clusters = KMeans(n_clusters=20).fit_predict(gate.T)
    cluster_ordering = np.argsort(clusters)
    ax[0,0].imshow(gate[:, cluster_ordering], aspect="auto", interpolation="nearest", extent=[0, pseudo.intermediate_size, 0, pseudo.n_tokens])
    ax[0,0].set_title(f"Layer {args.layer} Gate Clustering")
    ax[0,0].set_xlabel("Gate")
    ax[0,0].set_ylabel("Token")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()