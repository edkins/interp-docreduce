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
    parser.add_argument("--n_clusters", "-k", type=int, default=10, help="Number of clusters for KMeans")
    args = parser.parse_args()
    input_file = args.input_file
    n_clusters = args.n_clusters
    with open(input_file, "r") as f:
        document = f.read()

    pseudo = PseudoLinearGemma3.from_document(document, dump=True)

    # fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(20, 20), subplot_kw={"projection": "3d"})
    fig, ax = plt.subplots(1, 1, squeeze=False, figsize=(30, 20))

    im = np.zeros((26, pseudo.n_tokens))
    for i,layer in enumerate(range(26)):
        print(f"Layer {layer}")
        X = pseudo.activated[layer]
        kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init="auto").fit(X.numpy())
        im[i,:] = kmeans.labels_
    ax[0,0].imshow(im, aspect=5, vmin=0, vmax=10, interpolation="nearest", cmap="tab10")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()